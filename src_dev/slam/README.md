# SLAM-Kette: Perzeption → Stereo-VO → Karte → Blackboard

Stand 1.1 (02.01.2027). Erste Stufe: eigene Lokalisierung aus dem Stereo-Bild (visuelle Odometrie), 2D-Belegungskarte und Objekt-Tracks im Blackboard (BB 0.2). Zum Testen ohne Kameras speist ein Replay-Ordner (TartanGround) die Kette direkt hinter der GPU-Rektifikation.

## Kette auf dem Pi

```
Kameras → vision_processor (GPU-Rektifikation) ─┐
                     oder vision/replay_feeder ─┴→ out_l/out_r_buffer (640×480 Grau), /slarc_ai_ready
ai/ai_worker.py   V5.4A auf dem Hailo (Backend hef) oder GT-Disparität (gt) → percep_buffer, /slarc_percep_ready
slam/slam_main.py Stereo-VO → Bodenebene → Belegungskarte 10 cm, Detektionen → Tracks, Grenzen → Blackboard
```

`percep_buffer` (Aufbau in `shm_layout.py`): linkes Bild, Disparität (float16, Vollbild-px), Seg 120×160, bis 64 Detektionen. `launch_all.py` 2.9 legt Shared Memory und Semaphoren an und räumt auf.

## Bausteine

| Datei | Aufgabe | läuft |
|---|---|---|
| `tg_export.py` | TartanGround-Trajektorie → Replay-Ordner (Bilder wie im Training: Mitte 568×426 → 640×480, Grau; GT-Disparität; Posen) | WSL |
| `replay.py` | Replay-Ordner lesen, GT-Posen (NED) in den optischen Frame | überall |
| `../vision/replay_feeder.py` | Replay statt Kameras in `out_l/out_r_buffer` | Pi (venv vision) |
| `../ai/ai_worker.py` | Perzeption, Backends `hef` / `gt` / `none`, `--dump` | Pi (venv ai) |
| `stereo_vo.py` | ORB im linken Bild + Tiefe aus der Disparität, PnP-RANSAC gegen Keyframes | Pi (venv slam) |
| `mapper.py` | Bodenebene (RANSAC, erstes Bild), Fächer → `GridMap.integrate_scan`, Detektionen → `ObjectTracker`, Grenzen über `MapLayers` | Pi |
| `core.py`, `slam_main.py` | ein SLAM-Schritt, Aufzeichnung, Viewer; Prozess am Shared Memory | Pi |
| `run_offline.py` | dieselbe Kette in einem Prozess (PC, Tests); Disparität aus GT oder aus `--percep-dir` | überall |
| `synth.py` | synthetische Stereo-Szene als Replay (Tests) | überall |

Welt-Frame: X vorn beim Start, Y links, Z oben (REP-103), Ursprung auf dem Boden unter der Kamera. Markierungen `# PORTABLE` / `# SIM ONLY` wie in der Sim.

## Ablauf

1. **WSL:** Trajektorie wählen und exportieren. Holdout-Umgebungen (`H`) nehmen, die das Netz nie gesehen hat.
   ```
   cd ~/SLARC/src_dev
   python -m slam.tg_export list --tg-root /mnt/h/datasets/TartanGround
   python -m slam.tg_export export --tg-root /mnt/h/datasets/TartanGround --traj <Umgebung>/Data_omni/P0000 \
       --out ~/replay/<name> --count 600
   python -m slam.run_offline --replay ~/replay/<name>            # Obergrenze: VO mit GT-Disparität
   rsync -a ~/replay/<name> admin@slarc:~/replay/
   ```
2. **Pi:** ganze Kette mit dem Hailo, im Gleichschritt (kein Bild geht verloren):
   ```
   cd ~/projects/SLARC
   python3 src_dev/launch_all.py --no-llm --skip motion_control,sensors --replay ~/replay/<name> \
       --backend hef --hef-dir ~/hefs_V5.4A --lockstep --dump ~/replay/<name>/percep_hef
   ```
   Wenn der Feeder „Ende“ meldet: Ctrl+C. slam_main schreibt Kennzahlen und den Viewer nach `src_dev/slam/ergebnisse/<Datum>/`.
   Ohne `--lockstep` läuft der Feeder mit fester Bildrate wie echte Kameras (zeigt, ob die Kette mithält).
3. **Vergleich ohne Pi:** `python -m slam.run_offline --replay ~/replay/<name> --percep-dir ~/replay/<name>/percep_hef` rechnet dieselbe VO auf den gespeicherten Hailo-Ausgaben.

`--pose gt` baut die Karte mit der Wahrheit statt der VO (trennt Kartenfehler von Posenfehlern). `--band 0.1,0.6` setzt die Höhe über dem Boden, die als Hindernis zählt.

## Vergleich Perzeption ↔ Wahrheit (ab 1.1)

Mit `--compare` laufen über denselben Bildstrom drei Läufe, alle in einer HTML-Ansicht:

| Lauf | Tiefe | Pose | zeigt |
|---|---|---|---|
| Perzeption | Hailo (bzw. gewähltes Backend) | eigene VO | was der Roboter sieht und baut |
| GT-Tiefe | Wahrheit | eigene VO | Obergrenze der VO: Abstand zur Perzeption = Anteil der Tiefenfehler |
| Referenz | Wahrheit | Wahrheit | die Karte, gegen die verglichen wird |

Die Ansicht zeigt jede Karte einzeln und als **Abweichung zur Referenz** (rot: Phantomhindernis, Karte belegt, Referenz frei; violett: übersehen, Referenz belegt, Karte frei), die Bahnen aller Läufe über der Wahrheit, den Positionsfehler und den Tiefenfehler (bad3) über die Zeit (Klick springt zum Bild) und alle n Bilder ein Vorschaubild: linkes Bild, Disparität der Perzeption, Wahrheit, Fehler 0–4 px. Kennzahlen je Lauf: ATE, Drift, Drehfehler, verlorene Bilder, Zeiten; Karte gegen Referenz (±1 Zelle): Hindernisse gefunden / treffsicher, Phantom- und übersehene Fläche, IoU der freien Fläche; Tiefe gegen GT: EPE und bad3, ganz und im Kartenbereich.

- Live auf dem Pi: `launch_all.py … --replay DIR --backend hef --lockstep --compare` (rechnet die VO zweimal, daher Gleichschritt).
- Hinterher aus gespeicherten Hailo-Ausgaben: `python -m slam.run_offline --replay DIR --percep-dir DIR/percep_hef --compare` (braucht den Lauf mit `--dump`). Geht auch auf dem PC.
- `--pose gt` gibt dem Lauf Perzeption die GT-Pose: dann bleiben nur die Tiefenfehler in der Karte.

## Gyro (ab 02.01.2027, imu.py)

Die VO nimmt die Drehung seit dem letzten Bild aus dem Gyro: als Startwert für PnP und, wenn die VO verloren ist, zum Weiterdrehen der Pose (der Ort wird gehalten). Beschleunigung noch nicht benutzt.

- Quelle im Replay: `imu.npz` (t, gyro, acc im optischen Frame der linken Kamera, Bildzeiten). `tg_export export` schreibt sie mit, `tg_export imu --out <Replay>` trägt sie in einen fertigen Ordner nach. Gesucht wird `imu/` oder `imu.zip` im Trajektorienordner, unter `--tg-root/_zip/<Trajektorie>/` (Hugging-Face-Download) und unter `--meta-root`.
- TartanGround: 100 Hz, aus den Posen abgeleitet, ideal. Bei omni: Roll und Pitch immer 0, Beschleunigung horizontal Median 3 m/s², Spitzen 46 m/s² (Restaurant P0000) – für Lage oder Weg unbrauchbar. Gyro-Integral gegen Gier-Winkel über 83 s: 0,2° Rest (nach 2 × 360° Umlauf).
- Fehlermodell `--imu icm20948` (Standard): Rauschen 0,015 °/s/√Hz (Datenblatt), Restbias nach Ruhe-Eichung 0,05 °/s und Bias-Drift 0,002 °/s/√s (beides Annahme). `--imu keine` = ideal, `--imu aus` = kein Gyro-Lauf.
- Mit IMU im Replay rechnet die Session zusätzlich den Lauf `imu` („Perzeption + Gyro“), im Viewer pink.
- Synthetisch (80 Bilder, auch ausgedünnt jedes 3./4. Bild, 0,43/0,8 px): Ergebnis mit und ohne Gyro gleich, solange die VO nicht verloren geht – der Startwert ändert an PnP nichts. Bei 120 Bildern (15 verloren, Bahn zu nah an der Wand) Enddrehung 48° ohne, 1,3° mit Gyro; ATE gleich (0,47 m). Der Nutzen liegt also im Überbrücken von Verlusten.

## Was im Blackboard steht (BB 0.2)

Der Lauf Perzeption füllt das Blackboard (`brain/blackboard.py`) so, wie es später das Brain liest:

| Feld | Inhalt | Quelle |
|---|---|---|
| `pose` | x, y, Gierwinkel θ, Zeit; Welt-Frame am Startpunkt | Stereo-VO + Bodenebene |
| `map` | Belegungskarte 10 cm, 40 × 40 m (Log-Odds; frei/belegt/unbekannt) | Fächer aus Disparität (+ Seg) über `integrate_scan` |
| `detections` | Detektionen des aktuellen Bilds: Klasse (deutsch), Weltpunkt x/y, Score, Box im Bild | Detection-Kopf, Tiefe aus der Boxmitte |
| `objects` | Objekt-Tracks: Kennung (z. B. `stuhl-3`), Klasse, Ort, zuerst/zuletzt gesehen, Anzahl, Zustand da/fehlt, verschoben | `ObjectTracker` (Klasse + Ort, „fehlt“ nur wenn der Ort im Blick und frei sichtbar ist) |
| `events` | neu, wieder_da, verschoben, fehlt | Tracker |
| `frontiers` | Grenzen frei/unbekannt: Ort, Größe, erreichbar | `MapLayers.refresh` alle 5 s |
| `home` | Startpunkt (0, 0, 0) = Ausgangspunkt für die Rückkehr | beim Anlegen |
| `t` | Zeit des Bildes | Feeder/Kamera |

Nicht gefüllt (kommt aus anderen Teilen oder fehlt noch): `persons` (Personen laufen als Objekt-Tracks der Klasse „person“), Raumnamen und `areas` (Karte hat noch keine Bereichsnamen), `nav`, `robot` (Akku, Modus – Körper-Interface), Namen aus „Was ist das?“ (VLM). Das Blackboard lebt vorerst im SLAM-Prozess (`bb_latest.json` alle 5 s), eine Verbindung zum Brain-Prozess fehlt.

## Messwerte (synthetisch, 02.01.2027, Stand 1.1)

`synth.py`, 80 Bilder, 6,1 m mit Links- und Rechtsbogen, `run_offline --compare`, Lauf Perzeption = GT-Disparität + unabhängiges Rauschen σ je Pixel (strenger als das Netz, dessen Fehler räumlich zusammenhängen):

| Geometrie | σ | ATE | Drift | Drehfehler | Hindernisse gefunden / treffsicher | Phantom | übersehen | frei IoU |
|---|---|---|---|---|---|---|---|---|
| TartanGround (Basis 0,25 m, Höhe 0,6 m) | 0 | 0,027 m | 0,45 % | 0,98° | 100 / 100 % | 0 | 0 | 99,0 % |
| TartanGround | 0,43 | 0,032 m | 0,44 % | 1,01° | 100 / 100 % | 0 | 0 | 99,1 % |
| TartanGround | 0,8 | 0,048 m | 1,10 % | 1,77° | 99,7 / 100 % | 0 | 0 | 98,4 % |
| SLARC (Basis 0,065 m, Höhe 0,175 m) | 0 | 0,034 m | 0,76 % | 1,17° | 100 / 100 % | 0 | 0 | 99,0 % |
| SLARC | 0,43 | 0,094 m | 1,54 % | 2,11° | 100 / 100 % | 0 | 0 | 97,6 % |
| SLARC | 0,8 | 0,128 m | 2,14 % | 3,28° | 93,4 / 98,4 % | 0,02 m² | 0 | 95,4 % |

VO 11–13 ms je Bild auf dem Entwicklungsrechner (2 Kerne x86), Karte ≈ 2 ms. Zwei Korrekturen aus diesem Vergleich (1.1): Die Kantenprüfung der VO verwarf bei 0,8 px Rauschen fast alle Punkte (VO verloren ab Bild 1) – jetzt müssen 7 von 9 Werten nahe am Median liegen. Ohne Glättung der Disparität wurden verrauschte Bodenpunkte bei SLARC-Basis zu Hindernissen (0,8 px: 56 % gefunden, 1,6 m² Phantom) – jetzt Median 5 × 5 vor dem Punktraster (+1 ms). Die Szene ist ideal (gleichmäßige Textur, kein Licht): Die Zahlen prüfen die Rechnung, nicht die Eignung für echte Bilder.

## Grenzen (Stand 1.1)

- Reine Odometrie: kein Loop-Closing, keine Bündelausgleichung, die Bahn driftet mit der Strecke. Die IMU bringt bisher nur den Gyro ein (siehe oben), keine Fusion mit der Beschleunigung und keine Lage aus der Schwerkraft.
- Bodenebene nur aus dem ersten Bild; sieht das erste Bild keinen Boden, gilt die Annahme `default_height_m`.
- Das Blackboard lebt in slam_main; der Weg zum Brain-Prozess fehlt (bis dahin `bb_latest.json` alle 5 s).
- TartanGround: Kamera 0,5–1,5 m hoch, Basis 0,25 m. SLARC: 0,175 m und 0,065 m – die Tiefe reicht dort nur etwa 2,9 m weit (σz ≤ 15 cm bei σd 0,43 px), gegenüber 5,6 m bei TartanGround.
- Zeiten auf dem Pi und das Verhalten mit der quantisierten Disparität sind noch nicht gemessen.
