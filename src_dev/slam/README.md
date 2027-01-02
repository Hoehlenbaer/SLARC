# SLAM-Kette: Perzeption → Stereo-VO → Karte → Blackboard

Stand 1.0 (02.01.2027). Erste Stufe: eigene Lokalisierung aus dem Stereo-Bild (visuelle Odometrie), 2D-Belegungskarte und Objekt-Tracks im Blackboard (BB 0.2). Zum Testen ohne Kameras speist ein Replay-Ordner (TartanGround) die Kette direkt hinter der GPU-Rektifikation.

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

## Messwerte (synthetisch, 02.01.2027)

`synth.py`, 80 Bilder, 6,1 m mit Links- und Rechtsbogen, `run_offline` mit GT-Disparität (± Rauschen σ in px):

| Geometrie | σ | ATE | ATE ausgerichtet | Drift Ende | Drehfehler Ende | verloren |
|---|---|---|---|---|---|---|
| TartanGround (Basis 0,25 m, Höhe 0,6 m) | 0 | 0,030 m | 0,016 m | 0,64 % | 1,45° | 0 |
| TartanGround | 0,43 | 0,027 m | 0,016 m | 0,45 % | 1,07° | 0 |
| SLARC (Basis 0,065 m, Höhe 0,175 m) | 0 | 0,055 m | 0,022 m | 1,15 % | 1,36° | 0 |
| SLARC | 0,43 | 0,085 m | 0,034 m | 1,13 % | 1,02° | 1 |

VO 9–12 ms je Bild auf dem Entwicklungsrechner (2 Kerne x86), Karte ≈ 1 ms. Belegte Zellen: 100 % innerhalb 15 cm der wahren Wände/Kisten (40 Bilder). Die Szene ist ideal (gleichmäßige Textur, exakte Disparität, kein Licht): Die Zahlen prüfen die Rechnung, nicht die Eignung für echte Bilder. Echt wird es mit der Netz-Disparität aus TartanGround auf dem Pi.

## Grenzen (Stand 1.0)

- Reine Odometrie: kein Loop-Closing, keine Bündelausgleichung, die Bahn driftet mit der Strecke. Die IMU (ICM20948) ist noch nicht eingebunden.
- Bodenebene nur aus dem ersten Bild; sieht das erste Bild keinen Boden, gilt die Annahme `default_height_m`.
- Das Blackboard lebt in slam_main; der Weg zum Brain-Prozess fehlt (bis dahin `bb_latest.json` alle 5 s).
- TartanGround: Kamera 0,5–1,5 m hoch, Basis 0,25 m. SLARC: 0,175 m und 0,065 m – die Tiefe reicht dort nur etwa 2,9 m weit (σz ≤ 15 cm bei σd 0,43 px), gegenüber 5,6 m bei TartanGround.
- Zeiten auf dem Pi und das Verhalten mit der quantisierten Disparität sind noch nicht gemessen.
