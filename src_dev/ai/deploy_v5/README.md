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
(V5.2-Log: Ausgänge etwa ±30, die Zufallsdaten waren ±3). Kontexte im Compile-Log: Backbone 1, Geometry 3, Detection 1
wie bisher. Speicher: Geometry braucht bei `--n-calib 512` etwa 7,5 GB.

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
