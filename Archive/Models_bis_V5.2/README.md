# Modelldateien bis V5.2 (archiviert 06.12.2026)

Hierher verschoben, bevor Export und Quantisierung neu aufgebaut werden (V5.3, `src_dev/ai/deploy_v5/`).
Nichts davon ist gelöscht; die Pfade unten zeigen, wo die Dateien vorher lagen.

| Ordner hier | vorher | Inhalt |
|---|---|---|
| `varianten/V4.0_baseline`, `varianten/V5.0_*` | `Documentation/Models/FusedHexapodModel/` | Architektur- und Compile-Tests (ONNX, HAR, HEF, `.alls`, Profile). **40 Klassen** (YOLO-Köpfe 45 Kanäle), nicht das trainierte Modell. |
| `deploy/V5.1_corr_stereo_focused_3hef_trained-deploy` | `src_dev/ai/` | Deploy V5.1: Notebook, HEFs, Logs der Quantisierung. |
| `deploy/V5.2_corr_stereo_focused_3hef_trained-deploy` | `src_dev/ai/` | Deploy V5.2: Notebook (Export, SWA über 6 Checkpoints), HAR + HEF, Profile. Zuletzt auf dem Pi gemessen. |
| `hefs_src_dev_ai_hefs/` | `src_dev/ai/hefs/` | HEFs, die die Benchmarks bis 06.12.2026 aus dem Arbeitsordner nahmen (`hexapod_v5_*` ein älterer Compile, md5 ≠ V5.2; `hexapod_*`/`hexapod_combined` noch älter). |
| `hefs_src_dev_ai/` | `src_dev/ai/` | Lose Kopie der V5.2-HEFs. |

Bekannte Mängel (Stand 06.12.2026, `Documentation/Stand_und_Entscheidungen.md`, Punkt 15):
- V5.1/V5.2: Die Geometry-HEF ist mit **Zufallsdaten** kalibriert (`quantizer_split_v5-1.py`, `run_backbone()` erwartet ein Dict, der DFC liefert eine Liste → stiller Rückfall auf `randn·0,5`; Log: Kalibrierbereich ±3,2, echte Merkmale bis ±30). Auf dem Pi: Normalen r = 0,51, Disparität r = 0,31 gegen FP32.
- V5.1/V5.2: Backbone-Merkmale für die Kalibrierung im DFC-Modus SDK_NATIVE ohne Normierung berechnet → Detection-Eingänge zu weit kalibriert (±47 statt ±30).
- Die YOLO-Köpfe dekodiert man mit der Codierung aus dem Loss (`det_decode.py`, Variante `train`), nicht mit σ auf den Offsets.
