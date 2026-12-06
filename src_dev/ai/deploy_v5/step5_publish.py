"""
step5_publish.py — Schritt 5: geprüfte HEFs ins Repo übernehmen

Version 1.0 (06.12.2026)          Environment: beliebig (nur Standardbibliothek)

Kopiert aus --dir die drei HEFs und die Nachweise (manifest_step1.json, report_step3_*.json,
*_script.alls, calib_sources.txt) nach src_dev/ai/models/<Version>/ und schreibt dort eine README
mit md5-Summen. ONNX und HAR bleiben außerhalb des Repos (groß, aus den Nachweisen reproduzierbar).
Danach: Branch, Commit, PR (siehe README.md in diesem Ordner).

Usage:
    python step5_publish.py --dir ~/slarc_models/V5.3 --version V5.3
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = ('backbone', 'geometry', 'detection')


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description='Schritt 5: HEFs und Nachweise ins Repo übernehmen')
    ap.add_argument('--dir', default=os.path.expanduser('~/slarc_models/V5.3'))
    ap.add_argument('--version', default='V5.3')
    ap.add_argument('--note', default='', help='Kurzbeschreibung für die README (z. B. Prüfergebnis)')
    args = ap.parse_args()

    dst = os.path.join(HERE, '..', 'models', args.version)
    files = [f'hexapod_v5_{p}.hef' for p in PARTS]
    missing = [f for f in files if not os.path.exists(os.path.join(args.dir, f))]
    if missing:
        sys.exit(f"Fehlt in {args.dir}: {missing} – erst Schritt 3")
    extra = ['manifest_step1.json', 'calib_sources.txt'] + \
            [f'report_step3_{p}.json' for p in PARTS] + [f'{p}_script.alls' for p in PARTS]
    os.makedirs(dst, exist_ok=True)
    rows = []
    for f in files + [e for e in extra if os.path.exists(os.path.join(args.dir, e))]:
        shutil.copy2(os.path.join(args.dir, f), os.path.join(dst, f))
        rows.append((f, os.path.getsize(os.path.join(dst, f)), md5(os.path.join(dst, f))))

    man = {}
    p = os.path.join(args.dir, 'manifest_step1.json')
    if os.path.exists(p):
        man = json.load(open(p))
    src = man.get('weights', {}).get('source', {})
    lines = [f"# Modell {args.version}", "",
             f"Übernommen {time.strftime('%d.%m.%Y %H:%M')} mit `deploy_v5/step5_publish.py` aus `{args.dir}`.", "",
             f"Gewichte: {src.get('type', '?')} – " +
             (src.get('path', '') + f" (md5 {src.get('md5', '?')})" if src.get('type') == 'deploy_pth'
              else ', '.join(os.path.basename(c['path']) for c in src.get('checkpoints', []))),
             f"Export: torch {man.get('torch', '?')}, opset {man.get('opset', '?')}, Commit {man.get('git_commit', '?')}", ""]
    if args.note:
        lines += [args.note, ""]
    lines += ["| Datei | Größe | md5 |", "|---|---|---|"]
    lines += [f"| `{f}` | {s / 1024:.0f} KB | `{h}` |" for f, s, h in rows]
    lines += ["", "Auf dem Pi: `benchmark_hailo_V6.py --hef-dir ../models/" + args.version + "`.", ""]
    with open(os.path.join(dst, 'README.md'), 'w') as f:
        f.write("\n".join(lines))
    print(f"✅ {len(rows)} Dateien nach {os.path.abspath(dst)}")
    print("   Weiter: git checkout -b model/" + args.version.lower() + " && git add " +
          os.path.relpath(dst, os.path.join(HERE, '..', '..', '..')) + " && git commit && git push, dann PR.")


if __name__ == '__main__':
    main()
