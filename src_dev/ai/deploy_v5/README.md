# Deploy FusedHexapodModel V5 → Hailo-8 (ab V5.3)

Stand 06.12.2026. Ersetzt den Weg über das Deploy-Notebook V5.2 und `quantizer_split_v5-1.py`
(beides jetzt in `Archive/Models_bis_V5.2/`). Gleiche Gewichte wie V5.2, neue Quantisierung.

## Warum neu

| Befund in V5.1/V5.2 | Folge auf dem Pi | Hier behoben in |
|---|---|---|
| Geometry mit **Zufallsdaten** kalibriert (`run_backbone()` erwartete ein Dict, der DFC liefert eine Liste → stiller Rückfall auf `randn·0,5`, Log: Bereich ±3,2) | Normalen r = 0,51, Disparität r = 0,31 gegen FP32 | Schritt 3: Merkmale aus der FP32-ONNX-Kette, kein Rückfall |
| Kalibrier-Merkmale im DFC-Modus SDK_NATIVE **ohne Normierung** berechnet | Detection-Eingänge ±47 statt ±30 kalibriert | Schritt 3: Normierung (114,495 / 57,63) wie im Training |
| Zuordnung der HEF-Eingänge nach Form/Reihenfolge | Benchmarks hatten s8 links/rechts vertauscht | `../hef_layout.py`, Prüfung gegen `original_names` |

## Dateien

| Datei | Environment | Zweck |
|---|---|---|
| `fused_hexapod_v5.py` | – | Modelldefinition, unverändert aus dem V5.2-Notebook (Config, Architektur, SWA/Folding, Wrapper) |
| `step1_export_onnx.py` | `stereo_wsl` | Gewichte laden → drei ONNX, Prüfung PyTorch gegen ONNX Runtime, `manifest_step1.json` |
| `step2_calib_images.py` | `stereo_wsl` | Kalibrierbilder (TartanAir-Paare + COCO) als Rohbilder |
| `step3_quantize_compile.py` | `hailo8_dfc` | ONNX → HAR → Quantisierung → HEF, Bericht mit Kalibrierbereichen |
| `step5_publish.py` | beliebig | HEFs + Nachweise nach `src_dev/ai/models/<Version>/` |
| `cost_hourglass.py` | – | Hourglass für das Stereo-Kostenvolumen, gemeinsam für Training und Deploy |
| `compile_test_geometry.py` | `stereo_wsl` + `hailo8_dfc` | Geometry-HEF mit Zufallsgewichten je Variante (mit/ohne Hourglass, slices/factored): Kontexte, Größe, Latenz |
| `stereo_eval_gt.py` | `stereo_wsl` | Genauigkeit gegen TartanAir-Tiefe je Disparitätsbereich, Zoom für den Nahbereich, Soft-Argmax voll/lokal, Konfidenz |
| `stereo_shift_test.py` | `stereo_wsl` | Funktionstest Stereo-Head (FP32): folgt die Disparität dem rechten Bild? Für A und B |
| `analyze_stereo_slices.py` | `stereo_wsl` | Nur Lauf B: Gewichtsanalyse der Slice-Reduktion (Vergleich L/R, gleiche Funktion über d?) |

Arbeitsordner außerhalb des Repos: `~/slarc_models/V5.3` (ONNX, HAR, Kalibrierbilder sind groß).

## Ablauf

### 0. Gewichte wählen

Es gibt zwei Trainingsläufe (Stand 06.12.2026, `find ~ -name "checkpoint_v5_0_*.pth"`):

| Lauf | Ordner | Zeitraum | Stereo-Head | Deploy-Stände |
|---|---|---|---|---|
| A | `~/SLARC_resources/FusedHexapodModel_V5/checkpoints/` (Kopie in `~/jupyter/checkpoints/`) | 03.–09.05.2026, bis step 105228 | ein 1×1-Conv 768→96 | `checkpoint_v5_0_deploy.pth` (17.05.) = **V5.2** |
| B | `~/jupyter/checkpoints/` | 22.–28.05.2026, bis step 145636 | „sliced“: je Disparität 32→4, dann 96→96→24 (`FusedHexapodModel_V5_2-Phase-1.py`) | `checkpoint_v5_0_swa_prefold.pth`, `checkpoint_v5_0_deploy_sliced.pth` (28.05.) |

Sonst sind die Architekturen gleich. Schritt 1 erkennt die Variante an den Gewichten (`stereo_head.slice_reduce.*`).
Die HEFs, die bis 06.12.2026 in `src_dev/ai/hefs/` lagen, stammen vermutlich aus Lauf B (Ausgangsnamen `conv45` …,
HailoRT-Log vom 29.05.).

### 1. Export (WSL, `conda activate stereo_wsl`)

```
cd ~/SLARC/src_dev/ai/deploy_v5
# Lauf B (neuestes Training):
python step1_export_onnx.py --checkpoints ~/jupyter/checkpoints/checkpoint_v5_0_swa_prefold.pth \
    --out ~/slarc_models/V5.3 --image ../test_images/coco/000000001584.jpg
# oder gefaltet: --deploy-pth ~/jupyter/checkpoints/checkpoint_v5_0_deploy_sliced.pth
# Lauf A (= V5.2): --deploy-pth ~/SLARC_resources/FusedHexapodModel_V5/checkpoints/checkpoint_v5_0_deploy.pth
```

Prüfen: Zeile „Stereo-Head“ zeigt die erwartete Variante, alle Zeilen ✅, `max_diff` < 1e-3, YOLO-Köpfe `(…, 46)`.
Größen etwa 14,5 / 1,6 (Lauf A) bzw. 1,4 (Lauf B) / 8,1 MB.

**Nur Lauf B: Rechenweg der Slice-Reduktion** (`--stereo-impl`, Gewichte und Ergebnis gleich, nur der Graph ändert sich):

| impl | Graph | ONNX-Knoten Geometry (Test 06.12.) |
|---|---|---|
| `slices` (Standard) | wie im Training: 24 Concats [L, R_d] + 24 Convs 32→4 | 210 (45 Conv, 30 Concat) |
| `grouped` | ein Volumen 768 Kanäle + eine Conv 768→96, `groups=24` | 140 |
| `factored` | W_L·L und W_R·R je einmal (16→96), dann nur 4 Kanäle je Stufe um d verschieben | 166, aber nur 96 statt 768 Kanäle im Volumen |

`factored` ist exakt, weil die 1×1-Conv ohne Bias mit der Verschiebung (Null-Padding) vertauscht. Schritt 1 vergleicht
zusätzlich mit `slices` (Spalte „gegen 'slices'“). Ob der Hailo-Compiler daraus weniger Kontexte oder weniger Latenz macht,
ist offen: je Variante eigener Ordner, nur die Geometry kompilieren und vergleichen.

```
python step1_export_onnx.py --checkpoints <wie oben> --out ~/slarc_models/V5.3_factored --stereo-impl factored
ln -s ~/slarc_models/V5.3/calib_*.npy ~/slarc_models/V5.3_factored/      # Kalibrierbilder aus Schritt 2 mitnutzen
conda activate hailo8_dfc
python step3_quantize_compile.py geometry --dir ~/slarc_models/V5.3_factored
```

Gewichtsanalyse Lauf B (ohne Daten, Sekunden):

```
python analyze_stereo_slices.py ~/jupyter/checkpoints/checkpoint_v5_0_swa_prefold.pth --png slices_B.png --json slices_B.json
```
A) vergleicht jede Stufe L mit R (W_R ≈ −W_L, gelernter SAD) oder mischt sie nur? B) lernen alle Stufen dieselbe
Funktion (dann wären geteilte Gewichte möglich) oder je d etwas anderes (Vorwissen über die Disparitätsverteilung,
überträgt sich schlecht auf andere Basislinie/Brennweite)? C) Nutzung der Stufen in `cv_reduction[0]`.
Mehrere Checkpoints nacheinander zeigen den Verlauf über das Training.

### 2. Kalibrierbilder (WSL, `stereo_wsl`)

```
python step2_calib_images.py --tartan <TartanAir-Wurzel> --mono ~/datasets/coco/train2017 \
    --n-stereo 768 --n-mono 256 --out ~/slarc_models/V5.3
```

Alternativ den alten Satz weiterverwenden: `--calib-npy <calib_left.npy> <calib_right.npy>` (aus dem Arbeitsordner von
`quantizer_split_v5-1.py`). COCO nur aus **train2017** – val2017 bleibt für die Prüfung frei.

### 3. Quantisierung und Compile (WSL, `conda activate hailo8_dfc`)

Zuerst ein schneller Probelauf, dann der finale:

```
python step3_quantize_compile.py --dir ~/slarc_models/V5.3 --opt 0 --n-calib 64     # Probelauf, Minuten
python step3_quantize_compile.py --dir ~/slarc_models/V5.3                           # final, opt 2
```

Prüfen in der Ausgabe ④: Die Bereiche der Geometry-Eingänge müssen zu den Backbone-Merkmalen passen
(V5.2-Log: Ausgänge etwa ±30, die Zufallsdaten waren ±3). Kontexte (V5.2 und alte `hefs/`, `hailortcli parse-hef`, 06.12.2026): Backbone 1, Geometry 3,
Detection 1. Die Zeilen „partition to N contexts“ im DFC-Log zeigen nicht die Zahl der fertigen HEF (V5.2-Detection-Log
endet mit 3, die HEF hat 1) – Kontexte immer mit `hailortcli parse-hef <hef>` prüfen.

Compiler-Einstellungen wie in Marcos letztem Skript `quantizer_split_v5-2.py` (07.12.2026); Faltung wie das
V5.2-Deploy-Notebook, Latenzen und Kontexte V5.2 laut Pi (Benchmark bzw. `hailortcli parse-hef`):

| HEF | RepConv | .alls | Latenz | Kontexte |
|---|---|---|---|---|
| Backbone | – | Level max | 14 ms | 1 |
| Geometry | GeoStem gefaltet | Level 1 + `context_switch_param(mode=enabled)` + `resources_param(max_control_utilization=0.7, max_compute_utilization=0.7)` (map::at-Workaround) | 27 ms | 3 |
| Detection | FPN gefaltet, YOLO ungefaltet | Level max + `context_switch_param(mode=enabled)` | 10 ms | 1 |

V5.1 (FPN ungefaltet) brauchte für die Detection 2 Kontexte, 19,9 ms. `--compiler-level` überschreibt den Level für
alle Teile, nur für Tests; `resources_param` wird dann nur bei Level 0/1 geschrieben. Beobachtung Compile-Test 06./07.12.2026 (Graph Lauf B, Zufallsgewichte): mit max
hing die Geometry `base_slices` > 1,5 h; mit der DFC-Voreinstellung wurde `hg_factored` auf 4 Kontexte verteilt und
scheiterte beim Erzeugen der HEF an `map::at` – beide Läufe noch ohne den Workaround aus `quantizer_split_v5-2.py`. Speicher: Geometry braucht bei `--n-calib 512` etwa 7,5 GB.

### 4. Prüfung

Pi (HEFs per `scp` oder nach Schritt 5 per `git pull`), in `src_dev/ai/hefs`:

```
python benchmark_hailo_V6.py --hef-dir <Ordner mit den neuen HEFs> --pairs ../test_images/tartan \
    --mono ../test_images/coco --configs float:activate,uint8:scheduler --clip-stats --dump dump
```

WSL (`hailo8_dfc`), Dumps vom Pi in `src_dev/ai/dump`:

```
cd ~/SLARC/src_dev/ai
python check_det_decode.py --har-dir ~/slarc_models/V5.3 --mono test_images/coco --pairs test_images/tartan \
    --hailo-dump dump --coco-ann ~/datasets/coco/annotations/instances_val2017.json --out det_check_v53
```

Quantisierungsverlust in px / Grad / Detektionen gegen FP32, aufgeteilt je Teil
(`compare_hef_fp32.py`, ONNX und HAR aus demselben Ordner wie die HEFs):

```
python compare_hef_fp32.py --dump dump --onnx-dir ~/slarc_models/V5.3B --har-dir ~/slarc_models/V5.3B \
    --tartan ~/datasets/TartanAir --json compare_v53b.json
```

Ohne `--har-dir` reicht ein Environment mit onnxruntime (nur HEF gegen FP32).

Versuche zur Quantisierung ohne Pi und ohne Compile (Emulation im DFC trifft die HEF, gemessen 07.12.2026):

```
cd ~/SLARC/src_dev/ai/deploy_v5
python step3_quantize_compile.py --dir ~/slarc_models/V5.3B backbone --quantize-only \
    --out-dir ~/slarc_models/V5.3B_q/clip9999 --calibset-size 512 --clip 99.99
cd .. && python compare_hef_fp32.py --onnx-dir ~/slarc_models/V5.3B --har-dir ~/slarc_models/V5.3B \
    --har backbone=~/slarc_models/V5.3B_q/clip9999/hexapod_v5_backbone.har --tag clip9999 \
    --tartan ~/datasets/TartanAir --holdout-file deploy_v5/holdout_sequences.txt --n-tartan 64 --mono test_images/coco
```

Detection mit getrennten Ausgängen (reg/obj/cls je Skala, eigene 8-Bit-Skala; Schritt 1 1.5 `--split-det`),
Prüfung ohne Pi über die Emulation:

```
cd ~/SLARC/src_dev/ai/deploy_v5
python step1_export_onnx.py --checkpoints ~/jupyter/checkpoints/checkpoint_v5_0_swa_prefold.pth \
    --out ~/slarc_models/V5.3B_split --split-det
ln -s ~/slarc_models/V5.3B/calib_*.npy ~/slarc_models/V5.3B_split/
python step3_quantize_compile.py --dir ~/slarc_models/V5.3B_split detection --quantize-only --opt 2
cd .. && python det_eval_coco.py --coco ~/datasets/coco --onnx-dir ~/slarc_models/V5.3B \
    --har-dir ~/slarc_models/V5.3B --har detection=$HOME/slarc_models/V5.3B_split/hexapod_v5_detection.har \
    --n 500 --tag split
```

Abnahme (Vorschlag):
- `--clip-stats`: keine Verbindung über 1 %
- Hailo gegen HAR: Normalen und Disparität r > 0,9 (V5.2: 0,51 / 0,31), YOLO/Seg mindestens wie V5.2 (0,85–0,94)
- Detektionen gegen COCO-GT mindestens wie V5.2 (Hailo: Precision 0,36, Recall 0,56)
- Zeiten wie V5.2 (uint8:scheduler etwa 54 ms)

### 5. Übernehmen

```
cd ~/SLARC/src_dev/ai/deploy_v5
python step5_publish.py --dir ~/slarc_models/V5.3 --version V5.3 --note "Prüfung 4: …"
git checkout -b model/v5.3 && git add ../models/V5.3 && git commit -m "Modell V5.3" && git push -u origin model/v5.3
```

Dann PR; Marco merged. Ergebnisse der Prüfung in `Documentation/Stand_und_Entscheidungen.md` (Punkt 15) eintragen.

## Hourglass im Stereo-Head (06./07.12.2026)

`cost_hourglass.py` aggregiert das 24-Kanal-Kostenvolumen über ein größeres Sichtfeld (texturarme Flächen), geführt
von den Merkmalen des linken Bildes. Die letzte Conv startet mit Null, ein Stand von Lauf B bleibt beim Einbau exakt
gleich.

Form (Voreinstellung ab `cost_hourglass.py` 1.4, Compile-Test 07.12.2026 mit DFC 3.33.1): s8 → s16 (Stride 2),
dort Conv + dilatierte Convs d=2 und d=4 **hintereinander ohne Residual**, zurück auf s8 mit Add. Sichtfeld 296 px,
109 k Parameter. Jede Verzweigung auf s16, die wieder zusammenläuft (Add oder Concat), und die ursprüngliche s32-Stufe
scheitern im DFC an `map::at`; auf s8 sind Verzweigungen kein Problem.

| Variante | s16-Verzweigung | s32 | Compile |
|---|---|---|---|
| hg (Original), hg_noguide, hg_deconv, hg_cat | ja | ja | `map::at` |
| hg1d (dilatiert + Residual) | ja | nein | `map::at` |
| hg1 (nur s16) | nein | nein | ✅ (Sichtfeld 104 px) |
| **hg1d_nores = Voreinstellung** | nein | nein | ✅ (296 px) |

Zuerst klären, was es auf dem Hailo kostet (Zufallsgewichte, kein Training nötig):

```
conda activate stereo_wsl
python compile_test_geometry.py export --out ~/slarc_models/compile_test
conda activate hailo8_dfc
python compile_test_geometry.py compile --out ~/slarc_models/compile_test
# Pi (venv ai), Ordner kopieren:
for v in base_slices base_factored hg_slices hg_factored; do echo "== $v"; hailortcli parse-hef $v/geometry.hef | grep "Network group"; hailortcli benchmark --time-to-run 15 $v/geometry.hef; done
```

Einbau ins Trainingsskript (`FusedHexapodModel_V5_2-Phase-1.py`), dieselbe Datei importieren statt kopieren:

```python
sys.path.insert(0, os.path.expanduser('~/SLARC/src_dev/ai/deploy_v5'))
from cost_hourglass import CostHourglass

# CorrelationStereoHeadSliced.__init__(..., use_hourglass=False):
self.cost_hourglass = CostHourglass(max_disp_s8, guide_ch=16) if use_hourglass else None   # Voreinstellung 1.4
# forward, direkt nach  corr = self.cv_reduction(reduced):
if self.cost_hourglass is not None:
    corr = self.cost_hourglass(corr, feat_l_s8)       # feat_l_s8 vor der L2-Normierung
# Modellbau: use_hourglass=V5_CONFIG.get('cost_hourglass', False); V5_CONFIG['cost_hourglass'] = True
```

Start aus Lauf B: Checkpoint mit `strict=False` laden, fehlen dürfen nur `stereo_head.cost_hourglass.*`.
Danach liefert das Modell exakt dasselbe wie B. Vorschlag: erst Backbone einfrieren und Stereo-Head + Hourglass
trainieren, dann gemeinsam mit kleiner Lernrate – zusammen mit Zoom-Augmentierung und Verteilungs-Loss
(Stand_und_Entscheidungen Punkt 18). Schritt 1 erkennt das Hourglass an den Gewichten.
