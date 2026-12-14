"""
noise_analysis.py — Rauschanalyse je Schicht einer quantisierten HAR (Hailo Layer Noise Analysis)

Version 1.0 (14.12.2026)          Environment: hailo8_dfc (hailo_sdk_client, onnxruntime; GPU empfohlen)

Anlass (14.12.2026): Nach dem Proxy-Training (px_r18, px_mnv2, beide mit convex_up_s4) kostet die Quantisierung
der Geometry 7–8 Punkte bad3 statt 2 wie bei V5.3C (compare_hef_fp32, geo_q), bei beiden Backbones gleich.
Verdacht: das konvexe Hochskalieren s8 → s4 im Refiner. Dieses Skript zeigt, in welcher Schicht das Rauschen
entsteht.

Ablauf: quantisierte HAR aus step3 (--quantize-only genügt) laden, Eingangsdaten wie bei der Kalibrierung
erzeugen (step3.calib_feed, FP32-Merkmale über onnxruntime), runner.analyze_noise(), danach die SNR-Werte je
Schicht aus den Statistiken der HAR lesen und sortiert ausgeben. Die analysierte HAR wird zusätzlich
gespeichert; `hailo profiler <…>_noise.har` zeigt dieselben Werte als HTML (Reiter Accuracy), falls das
Auslesen hier nichts findet.

Hinweis: Die Hailo-Analyse misst je Schicht den SNR am Netzausgang, wenn nur diese Schicht quantisiert ist
(übrige float). Kleine Werte = diese Schicht verursacht viel Rauschen. Datensatz = die ersten N
Kalibrierbilder (leicht optimistisch, für die Lokalisierung unkritisch).

Aufruf:
    conda activate hailo8_dfc
    python noise_analysis.py --dir ~/slarc_models/px_mnv2 --part geometry
    python noise_analysis.py --dir ~/slarc_models/V5.3C  --part geometry      # Referenz ohne convex_up_s4
Ausgabe: <dir>/noise_<part>.json, <dir>/hexapod_v5_<part>_noise.har
"""

import argparse
import inspect
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import step3_quantize_compile as s3          # noqa: E402
import hef_layout as hl                      # noqa: E402


def call_kw(fn, *args, **kw):
    """Nur die Schlüsselwörter übergeben, die die DFC-Version kennt."""
    try:
        params = inspect.signature(fn).parameters
        if not any(p.kind == p.VAR_KEYWORD for p in params.values()):
            kw = {k: v for k, v in kw.items() if k in params}
    except (TypeError, ValueError):
        pass
    return fn(*args, **kw)


def to_dict(stats):
    """Statistik-Objekt der HAR → {Schlüssel: np.ndarray}."""
    if stats is None:
        return {}
    if hasattr(stats, 'items'):
        items = stats.items()
    elif hasattr(stats, 'keys'):
        items = ((k, stats[k]) for k in stats.keys())
    else:
        return {}
    out = {}
    for k, v in items:
        try:
            out[str(k)] = np.asarray(v)
        except Exception:
            pass
    return out


def output_names(hn):
    """Ausgangsschicht → ONNX-Name (original_names)."""
    res = {}
    for name, layer in hn['layers'].items():
        if str(layer.get('type', '')).lower() == 'output_layer':
            src = layer.get('input', [''])[0]
            orig = (hn['layers'].get(src, {}).get('original_names') or layer.get('original_names') or ['?'])
            res[hl.short(name)] = f"{hl.short(src)} ({', '.join(orig[-1:])})"
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dir', required=True, help='Modellordner (ONNX, calib_*.npy, quantisierte HAR aus step3)')
    ap.add_argument('--part', default='geometry', choices=['backbone', 'geometry', 'detection'])
    ap.add_argument('--har', help='HAR statt <dir>/hexapod_v5_<part>.har')
    ap.add_argument('--n', type=int, default=32, help='Bilder für die Analyse')
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--top', type=int, default=30, help='so viele Schichten mit dem kleinsten SNR ausgeben')
    args = ap.parse_args()
    d = os.path.expanduser(args.dir)
    from hailo_sdk_client import ClientRunner

    har = args.har or os.path.join(d, f'hexapod_v5_{args.part}.har')
    if not os.path.exists(har):
        sys.exit(f"{har} fehlt – erst step3 (--quantize-only genügt)")
    t0 = time.time()
    runner = ClientRunner(har=har, hw_arch='hailo8')
    har_inputs, hn = s3.input_map(runner, args.part, strict=False)
    print(f"HAR {har}\n   Eingänge: {', '.join(f'{k} → {hl.short(v)}' for k, v in har_inputs.items())}")
    for k, v in output_names(hn).items():
        print(f"   Ausgang {k:15} ← {v}")

    feats = s3.OnnxFeatures(d) if args.part != 'backbone' else None
    feed, n = s3.calib_feed(args.part, d, feats, args.n)
    data = {har_inputs[k]: np.ascontiguousarray(v, dtype=np.float32) for k, v in feed.items()}
    print(f"   {n} Bilder, Analyse läuft …")

    call_kw(runner.analyze_noise, data, batch_size=args.batch, data_count=n, analyze_mode='simple')
    noise_har = os.path.join(d, f'hexapod_v5_{args.part}_noise.har')
    runner.save_har(noise_har)
    print(f"   analysierte HAR: {noise_har} ({(time.time() - t0) / 60:.1f} min)")

    stats = {}
    for getter in ('get_params_statistics', 'get_statistics'):
        if hasattr(runner, getter):
            try:
                stats = to_dict(getattr(runner, getter)())
            except Exception as e:
                print(f"   {getter}: {e!r}")
            if stats:
                break
    keys = [k for k in stats if 'snr' in k.lower() or 'noise' in k.lower()]
    rows = []
    for k in keys:
        a = stats[k].astype(np.float64).ravel() if stats[k].dtype != object else None
        if a is None or a.size == 0:
            continue
        rows.append({'key': k, 'min': float(np.min(a)), 'mean': float(np.mean(a)), 'values': a.tolist()[:16]})
    rows.sort(key=lambda r: r['min'])
    snr_rows = [r for r in rows if 'snr' in r['key'].lower()]
    with open(os.path.join(d, f'noise_{args.part}.json'), 'w') as f:
        json.dump({'har': har, 'n': n, 'outputs': output_names(hn), 'rows': rows,
                   'all_keys_sample': sorted(stats)[:200]}, f, indent=2)
    if not snr_rows:
        print(f"⚠️ Keine SNR-Werte in den Statistiken gefunden ({len(stats)} Schlüssel, Auszug in noise_{args.part}.json).\n"
              f"   Werte im Browser: hailo profiler {noise_har}")
        return
    print(f"\nSchichten mit dem kleinsten SNR (dB; je Ausgang, falls mehrere Werte):")
    for r in snr_rows[:args.top]:
        vals = ' / '.join(f'{v:.1f}' for v in r['values'][:6])
        print(f"   {r['min']:6.1f}  {r['key']:70}  [{vals}]")
    print(f"\n→ noise_{args.part}.json; Details: hailo profiler {noise_har}")


if __name__ == '__main__':
    main()
