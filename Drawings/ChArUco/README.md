# ChArUco-Kalibrierbrett

Stand 31.12.2026. Brett und Rahmen für die Stereo-Kalibrierung (`src_dev/vision/stereo_calib.py`).

- `SLARC_ChArUco_11x7_25mm_A4.pdf`: Druckvorlage, 11 × 7 Felder, Feld 25 mm, Marker 18 mm, `DICT_5X5_100`.
  Drucken mit „Tatsächliche Größe“ (100 %), über 10 Felder nachmessen (soll 250,0 mm) und den Messwert als
  `--square` angeben. Neu erzeugen mit `make_charuco_pdf.py`.
- Rahmen (PLA, einteilig, 285 × 195 mm, ≈ 135 g): geschlossene Klebefläche (0,6 mm Haut über einem 8 mm
  Rippengitter), Griff hinten Ø 30 × 100 mm mit Schlitz für eine 1/4"-20-Mutter (Stativ).
  - `../STL files/AKP_SLARC_ChArUco_Rahmen.3mf` (Kobra Plus, Klebefläche nach unten, ohne Stützen)
  - `../STL files/SLARC_ChArUco_Rahmen.stl`, `../Step files/SLARC_ChArUco_Rahmen.step`
  - `SLARC_ChArUco_Rahmen.part.txt`: Quelltext des Modells (Partdown, Claude 3D Builds)
- Papier mit wiederablösbarem Sprühkleber aufkleben (matt, keine Laminierfolie: Glanz stört die Erkennung).

Nicht geprüft: Ebenheit der gedruckten 0,6-mm-Haut (vor dem Aufkleben mit Lineal prüfen) und ob eine kurze
Stativschraube genug Gewinde in der Mutter findet.
