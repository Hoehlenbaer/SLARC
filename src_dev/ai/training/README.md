# Training (WSL)

`FusedHexapodModel_V5_3-Tuning.py` – Tuning von Lauf B zu V5.3 (Stand 08.12.2026). Eigene Datei; das
Trainingsskript `FusedHexapodModel_V5_2-Phase-1.py` (Marco, `~/jupyter`) bleibt unverändert.
Was geändert ist und warum: Kopf der Datei (T1–T13) und `Documentation/Stand_und_Entscheidungen.md` Punkt 20.

Modell aus `../deploy_v5/fused_hexapod_v5.py` (≥ 1.7) – dieselbe Definition wie im Export.

Start (Environment `stereo_wsl`, im Ordner mit `checkpoints/`, z. B. `~/jupyter`):

```
python ~/SLARC/src_dev/ai/training/FusedHexapodModel_V5_3-Tuning.py
tensorboard --logdir ./logs        # Model_Progress/Dashboard, Dashboard_TG, Eval_TA/*, Eval_TG/*
```

Pfade und Einstellungen stehen oben in `CONFIG` / `V5`. TartanGround: `tartanground_fetch.py`; fehlt
`CONFIG['tg_root']`, läuft das Tuning nur mit TartanAir.

Export danach:

```
cd ~/SLARC/src_dev/ai/deploy_v5
python step1_export_onnx.py --checkpoints ~/jupyter/checkpoints_v5_3/checkpoint_v5_3_best.pth \
    --out ~/slarc_models/V5.3 --split-det
```
