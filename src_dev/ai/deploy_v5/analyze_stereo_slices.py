"""
analyze_stereo_slices.py — Was hat die Slice-Reduktion des Stereo-Heads (Lauf B) gelernt?

Version 1.0 (06.12.2026)          Environment: stereo_wsl (torch, numpy; matplotlib optional)

Liest nur Gewichte, braucht keine Daten. Je Disparitätsstufe d gibt es slice_reduce[d]: 1×1-Conv 32→4 auf
cat[L, shift_d(R)] (je 16 Kanäle, L2-normiert), danach ReLU6. Gewicht w_d = [W_L | W_R], je 4×16.

Fragen und Kennzahlen:
  A) Vergleicht die Stufe L mit R (gelernter SAD) oder summiert sie nur?
     sym  = ‖W_L + W_R‖ / (‖W_L‖ + ‖W_R‖) je Ausgangskanal:  0 = reine Differenz W_R = −W_L,
            1 = reine Summe W_R = W_L, ~0.7 = unkorreliert.
     Paare: Kanäle k, j mit w_k ≈ −w_j (cos < −0.8) ergeben zusammen |w·(L−R)| (Betrag über 2 ReLUs).
  B) Nutzen alle Stufen dieselbe Vergleichsfunktion (→ geteilte Gewichte möglich) oder lernt das Netz
     je d etwas anderes (Vorwissen über die Disparitätsverteilung)?
     cos(d, d') nach bester Zuordnung der 4 Ausgangskanäle (Reihenfolge ist frei, cv_reduction mischt sie),
     Restfehler rel_res_d = ‖w_d − w_shared‖ / ‖w_d‖ gegen den Mittelwert nach Zuordnung.
     Alternative Lesart: nur W_R gleich, W_L verschieden → W_L·L wirkt als d-abhängiger "Bias aus L".
  C) Wie stark nutzt cv_reduction[0] (96→96) jede Stufe? Spaltennorm je 4er-Gruppe.

Grenzen: reine Gewichtsanalyse. Die Merkmale sind L2-normiert, aber nicht dekorreliert; eine Richtung mit
kleinem Gewicht kann trotzdem wichtig sein. Eine Aussage über die Genauigkeit liefert erst die Abnahme
(Schritt 3/Pi), oder ein Nachtraining mit geteilten Gewichten im Vergleich.

Usage:
    python analyze_stereo_slices.py ~/jupyter/checkpoints/checkpoint_v5_0_swa_prefold.pth [--png out.png] [--json out.json]
    mehrere Checkpoints (z. B. Verlauf über Trainingsschritte) möglich, dann kurze Tabelle je Datei.
"""

import argparse
import itertools
import json
import os
import re

import numpy as np
import torch

KEY = re.compile(r'(?:^|\.)stereo_head\.slice_reduce\.(\d+)\.weight$')
KEY_CV0 = re.compile(r'(?:^|\.)stereo_head\.cv_reduction\.0\.weight$')


def state_dict_of(path):
    sd = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(sd, dict):
        for k in ('model_state_dict', 'model_state', 'state_dict'):
            if k in sd and isinstance(sd[k], dict):
                return sd[k]
    return sd


def slice_weights(sd):
    """→ W [D, 4, 32] (float64), cv0 [96, 96] oder None"""
    found = {}
    cv0 = None
    for k, v in sd.items():
        m = KEY.search(k)
        if m:
            found[int(m.group(1))] = v.detach().double().reshape(v.shape[0], v.shape[1]).numpy()
        elif KEY_CV0.search(k):
            cv0 = v.detach().double().reshape(v.shape[0], v.shape[1]).numpy()
    if not found:
        raise SystemExit("❌ keine stereo_head.slice_reduce.* im Checkpoint – kein Lauf-B-Stand?")
    D = max(found) + 1
    return np.stack([found[d] for d in range(D)]), cv0


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def best_perm(wa, wb):
    """Beste Zuordnung der Ausgangskanäle von wb zu wa (max. mittlere cos). wa, wb: [k, 32]"""
    k = wa.shape[0]
    best = (-2.0, None)
    for p in itertools.permutations(range(k)):
        c = np.mean([cos(wa[i], wb[p[i]]) for i in range(k)])
        if c > best[0]:
            best = (c, p)
    return best


def analyze(W, cv0):
    D, k, c2 = W.shape
    C = c2 // 2
    WL, WR = W[:, :, :C], W[:, :, C:]
    res = {'D': D, 'k': k, 'C_in': C}

    # A) Differenz oder Summe
    sym = np.linalg.norm(WL + WR, axis=2) / (np.linalg.norm(WL, axis=2) + np.linalg.norm(WR, axis=2) + 1e-12)
    cos_lr = np.array([[cos(WL[d, i], -WR[d, i]) for i in range(k)] for d in range(D)])
    pairs = []
    for d in range(D):
        n = 0
        for i, j in itertools.combinations(range(k), 2):
            if cos(W[d, i], W[d, j]) < -0.8:
                n += 1
        pairs.append(n)
    res['A'] = {'sym_mean': float(sym.mean()), 'sym_per_d': sym.mean(1).round(3).tolist(),
                'cos_WL_negWR_mean': float(cos_lr.mean()), 'abs_pairs_per_d': pairs,
                'norm_L_over_R': float(np.linalg.norm(WL) / (np.linalg.norm(WR) + 1e-12))}

    # B) gleiche Funktion über d?  Referenz: Stufe mit größter Norm, alle anderen danach ausrichten
    ref = int(np.argmax(np.linalg.norm(W.reshape(D, -1), axis=1)))
    aligned = np.empty_like(W)
    for d in range(D):
        _, p = best_perm(W[ref], W[d])
        aligned[d] = W[d][list(p)]
    M = np.zeros((D, D))
    MR = np.zeros((D, D))
    for a in range(D):
        for b in range(D):
            M[a, b] = np.mean([cos(aligned[a, i], aligned[b, i]) for i in range(k)])
            MR[a, b] = np.mean([cos(aligned[a, i, C:], aligned[b, i, C:]) for i in range(k)])
    off = ~np.eye(D, dtype=bool)
    shared = aligned.mean(0)
    rel_res = [float(np.linalg.norm(aligned[d] - shared) / (np.linalg.norm(aligned[d]) + 1e-12)) for d in range(D)]
    res['B'] = {'ref_d': ref, 'cos_offdiag_mean': float(M[off].mean()), 'cos_offdiag_min': float(M[off].min()),
                'cos_WR_only_offdiag_mean': float(MR[off].mean()),
                'cos_neighbors_mean': float(np.mean([M[d, d + 1] for d in range(D - 1)])),
                'rel_res_shared': [round(r, 3) for r in rel_res], 'rel_res_mean': float(np.mean(rel_res)),
                'norm_per_d': np.linalg.norm(W.reshape(D, -1), axis=1).round(3).tolist()}
    res['_M'] = M
    res['_MR'] = MR

    # C) Nutzung in cv_reduction[0]
    if cv0 is not None and cv0.shape[1] == D * k:
        use = np.array([np.linalg.norm(cv0[:, d * k:(d + 1) * k]) for d in range(D)])
        res['C'] = {'col_norm_per_d': (use / use.max()).round(3).tolist()}
    return res


def verdict(r):
    A, B = r['A'], r['B']
    out = []
    if A['sym_mean'] < 0.35:
        out.append(f"A: überwiegend Differenz (sym {A['sym_mean']:.2f}) → Stufen vergleichen L mit R (gelernter SAD)")
    elif A['sym_mean'] > 0.85:
        out.append(f"A: überwiegend Summe (sym {A['sym_mean']:.2f}) → kaum Vergleich, eher Merkmalsmischung")
    elif 0.6 <= A['sym_mean'] <= 0.8 and abs(A['cos_WL_negWR_mean']) < 0.2:
        out.append(f"A: keine Struktur zwischen W_L und W_R (sym {A['sym_mean']:.2f} ≈ unkorreliert) "
                   f"→ kein erkennbarer Vergleich in der Stufe selbst")
    else:
        out.append(f"A: gemischt (sym {A['sym_mean']:.2f}, unkorreliert ≈ 0.7) → teils Vergleich, teils Mischung")
    out.append(f"   Betragspaare (w_i ≈ −w_j) je Stufe: Mittel {np.mean(A['abs_pairs_per_d']):.1f} von max. 2")
    if B['cos_offdiag_mean'] > 0.9 and B['rel_res_mean'] < 0.3:
        out.append(f"B: Stufen fast gleich (cos {B['cos_offdiag_mean']:.2f}, Rest {B['rel_res_mean']:.2f}) "
                   f"→ geteilte Gewichte vermutlich ohne Verlust")
    elif B['cos_offdiag_mean'] < 0.5:
        out.append(f"B: Stufen deutlich verschieden (cos {B['cos_offdiag_mean']:.2f}, Rest {B['rel_res_mean']:.2f}) "
                   f"→ d-spezifische Funktionen / Disparitäts-Vorwissen")
    else:
        out.append(f"B: teilweise ähnlich (cos {B['cos_offdiag_mean']:.2f}, Nachbarn {B['cos_neighbors_mean']:.2f}, "
                   f"Rest {B['rel_res_mean']:.2f})")
    out.append(f"   nur W_R über d: cos {B['cos_WR_only_offdiag_mean']:.2f} "
               f"(hoch bei niedrigem Gesamt-cos → Unterschiede stecken in W_L, d. h. 'Bias aus L')")
    return out


def plot(r, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    im = ax[0].imshow(r['_M'], vmin=-1, vmax=1, cmap='RdBu_r')
    ax[0].set_title('cos(w_d, w_d\') nach Kanalzuordnung')
    ax[0].set_xlabel('d\''); ax[0].set_ylabel('d')
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    d = np.arange(r['D'])
    ax[1].plot(d, r['A']['sym_per_d'], 'o-', label='sym (0 = L−R, 1 = L+R)')
    ax[1].plot(d, r['B']['rel_res_shared'], 's-', label='Rest gegen geteilte Gewichte')
    ax[1].axhline(0.7, color='gray', lw=0.8, ls=':')
    ax[1].set_xlabel('Disparitätsstufe d'); ax[1].set_ylim(0, 1.3); ax[1].legend(fontsize=8)
    ax[1].set_title('Vergleich je Stufe')
    ax[2].bar(d, r['B']['norm_per_d'], color='C0', alpha=0.6, label='‖w_d‖')
    if 'C' in r:
        a2 = ax[2].twinx()
        a2.plot(d, r['C']['col_norm_per_d'], 'o-', color='C3', label='Nutzung in cv_reduction[0]')
        a2.set_ylim(0, 1.05); a2.legend(loc='upper right', fontsize=8)
    ax[2].set_xlabel('Disparitätsstufe d'); ax[2].legend(loc='upper left', fontsize=8)
    ax[2].set_title('Gewichtsnorm / Nutzung')
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(f"   Bild: {path}")


def main():
    ap = argparse.ArgumentParser(description='Gewichtsanalyse der Slice-Reduktion (Stereo-Head Lauf B)')
    ap.add_argument('checkpoints', nargs='+')
    ap.add_argument('--png', help='Abbildung (nur für den ersten Checkpoint)')
    ap.add_argument('--json', help='Kennzahlen als JSON')
    args = ap.parse_args()

    allres = {}
    for i, p in enumerate(args.checkpoints):
        W, cv0 = slice_weights(state_dict_of(p))
        r = analyze(W, cv0)
        print(f"\n== {p}\n   D={r['D']} Stufen, je {r['k']} Kanäle aus 2×{r['C_in']}")
        A, B = r['A'], r['B']
        print(f"   A  sym Mittel {A['sym_mean']:.3f}   cos(W_L, −W_R) {A['cos_WL_negWR_mean']:.3f}   "
              f"‖W_L‖/‖W_R‖ {A['norm_L_over_R']:.2f}")
        print(f"      sym je d   {A['sym_per_d']}")
        print(f"      Betragspaare je d {A['abs_pairs_per_d']}")
        print(f"   B  cos über d: Mittel {B['cos_offdiag_mean']:.3f}  Min {B['cos_offdiag_min']:.3f}  "
              f"Nachbarn {B['cos_neighbors_mean']:.3f}  nur W_R {B['cos_WR_only_offdiag_mean']:.3f}")
        print(f"      Rest gegen geteilte Gewichte je d {B['rel_res_shared']}")
        print(f"      ‖w_d‖ {B['norm_per_d']}")
        if 'C' in r:
            print(f"   C  Nutzung in cv_reduction[0] (rel.) {r['C']['col_norm_per_d']}")
        print("   Bewertung:")
        for line in verdict(r):
            print("   " + line)
        if args.png and i == 0:
            try:
                plot(r, args.png, os.path.basename(p))
            except ImportError:
                print("   (matplotlib fehlt, kein Bild)")
        allres[p] = {k: v for k, v in r.items() if not k.startswith('_')}
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(allres, f, indent=2)
        print(f"\nJSON: {args.json}")


if __name__ == '__main__':
    main()
