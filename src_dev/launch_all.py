# launch_all.py
# version 2.12 - Central Resource Manager (Fix Graceful Shutdown)
# V2.12 (02.01.2027): --imu an slam_main (Replay mit imu.npz: Lauf „Perzeption + Gyro“).
# V2.11 (02.01.2027): Replay-Ordner vor dem Start prüfen (meta.json), sonst Abbruch mit Meldung.
# V2.10 (02.01.2027): --compare an slam_main (Perzeption, GT-Tiefe + VO und Referenz in einer Ansicht).
# V2.9 (02.01.2027): SLAM-Kette. "ai" startet ai/ai_worker.py (ai_main.py gab es nie), schreibt percep_buffer
#       (slam/shm_layout.py) und gibt /slarc_percep_ready frei; "slam" startet slam/slam_main.py.
#       --replay DIR: vision/replay_feeder.py statt Kameras (Hook nach der GPU-Rektifikation), dazu
#       replay_id_buffer; --backend hef|gt|none und --hef-dir für ai_worker, --lockstep (Feeder wartet auf
#       slam_main, /slarc_slam_done), --pose vo|gt, --dump DIR. Reste eines abgestürzten Laufs (Shared Memory,
#       Semaphoren) werden vor dem Anlegen entfernt, statt mit Fehler abzubrechen.
# V2.8 (01.01.2027): rektifizierte Bilder einkanalig (out_l/out_r 640 × 480 × 1, vision_processor 1.6).
# V2.7 (01.12.2026): Ohne posix_ipc (System-Python) startet sich der Launcher selbst mit dem
#       Python der venv slarc_base bzw. vision neu; „python3 src_dev/launch_all.py“ reicht.
#       venv-Ordner im Projekt (REPO/venvs) wird zuerst gesucht.
# V2.6 (30.11.2026): Pfade relativ zu dieser Datei statt fest /home/admin/projects/slarc
#       (Ordner auf dem Pi heißt inzwischen SLARC); venv-Ordner gesucht (SLARC_VENVS,
#       ~/projects/slarc/venvs, ~/projects/SLARC/venvs); fehlende venv -> überspringen statt
#       Absturz. Neu: "llm" (llama-server über utilities/llm_server.sh) und "brain"
#       (ai/brain_main.py). llama-server bekommt oom_score_adj +800, damit bei Speichermangel
#       er zuerst geht und nicht Motion oder Vision. Optionen --only, --skip, --no-llm.
#
# Launches all subsystems with proper Shared Memory and Semaphore setup.
# Cleans up resources on shutdown.


import argparse
import subprocess
import os
import signal
import sys
import time
from multiprocessing import shared_memory

# --- 1. CONFIGURATION ---

# Define Paths (V2.6: relativ zu dieser Datei)
SRC_DEV_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SRC_DEV_DIR)
VISION_MAIN_PATH = os.path.join(SRC_DEV_DIR, "vision", "vision_main.py")
AI_MAIN_PATH = os.path.join(SRC_DEV_DIR, "ai", "ai_worker.py")               # [V2.9]
REPLAY_FEEDER_PATH = os.path.join(SRC_DEV_DIR, "vision", "replay_feeder.py")   # [V2.9]
SLAM_MAIN_PATH = os.path.join(SRC_DEV_DIR, "slam", "slam_main.py")
BRAIN_MAIN_PATH = os.path.join(SRC_DEV_DIR, "ai", "brain_main.py")
LLM_SERVER_SH = os.path.join(REPO_DIR, "utilities", "llm_server.sh")


def find_venv_dir():
    """venv-Ordner: SLARC_VENVS, sonst der erste vorhandene Kandidat (Schreibweise slarc/SLARC)."""
    home = os.path.expanduser("~")
    for d in [os.environ.get("SLARC_VENVS"),
              os.path.join(REPO_DIR, "venvs"),                     # [V2.7] zuerst im Projekt
              os.path.join(home, "projects", "slarc", "venvs"),
              os.path.join(home, "projects", "SLARC", "venvs"),
              os.path.join(os.path.dirname(REPO_DIR), "venvs")]:
        if d and os.path.isdir(d):
            return d
    return os.path.join(home, "projects", "slarc", "venvs")


VENV_DIR = find_venv_dir()


def venv_python(name):
    return os.path.join(VENV_DIR, name, "bin", "python")


# [V2.7] posix_ipc gibt es nur in den venvs. Mit System-Python einmal in eine venv wechseln.
try:
    import posix_ipc
except ImportError:
    if not os.environ.get("SLARC_LAUNCH_REEXEC"):
        for _name in ("slarc_base", "vision"):
            _py = venv_python(_name)
            # venv-Python ist meist ein Symlink auf /usr/bin/python3, daher über sys.prefix prüfen
            if os.path.exists(_py) and os.path.realpath(sys.prefix) != os.path.realpath(os.path.join(VENV_DIR, _name)):
                print(f"[launcher] posix_ipc fehlt in {sys.executable}, starte neu mit {_py}")
                os.environ["SLARC_LAUNCH_REEXEC"] = "1"
                os.execv(_py, [_py, os.path.abspath(__file__)] + sys.argv[1:])
    sys.exit(f"[launcher ERROR] posix_ipc fehlt. venvs gesucht in {VENV_DIR}; "
             "anlegen mit utilities/setup_venvs.sh oder SLARC_VENVS setzen.")

# Vision System Shared Memory Constants
IN_WIDTH, IN_HEIGHT = 1440, 1080
RAW_BYTES_PER_FRAME = IN_WIDTH * IN_HEIGHT
OUT_WIDTH, OUT_HEIGHT = 640, 480
OUT_SIZE = OUT_WIDTH * OUT_HEIGHT * 1            # [V2.8] einkanalig (Grau), vorher × 3

# POSIX Semaphore Names (Must be unique across the OS)
FRAME_READY_SEM_NAME = "/slarc_vision_frame" # Camera -> Post-Processor
AI_READY_SEM_NAME = "/slarc_ai_ready" # Post-Processor -> AI
PERCEP_READY_SEM_NAME = "/slarc_percep_ready"   # [V2.9] AI -> SLAM (slam/shm_layout.py)
SLAM_DONE_SEM_NAME = "/slarc_slam_done"         # [V2.9] SLAM -> Replay-Feeder (nur --lockstep)
sys.path.insert(0, SRC_DEV_DIR)
from slam.shm_layout import PERCEP_NAME, PERCEP_SIZE, REPLAY_ID_NAME, REPLAY_ID_SIZE  # noqa: E402  [V2.9]

# Define subprocesses configuration
PROCESS_CONFIG = [
    {
        "name": "llm",
        "venv": "/bin/bash",                      # kein Python: Shell-Skript startet llama-server
        "script": LLM_SERVER_SH,
        "sync_args": [],
        "oom_score_adj": 800                      # bei Speichermangel zuerst opfern
    },
    {
        "name": "vision", 
        "venv": venv_python("vision"),
        "script": VISION_MAIN_PATH,
        "sync_args": [FRAME_READY_SEM_NAME, AI_READY_SEM_NAME]
    },
    {
        "name": "ai", 
        "venv": venv_python("ai"),
        "script": AI_MAIN_PATH,
        "sync_args": [AI_READY_SEM_NAME]
    },
    {
        "name": "brain",
        "venv": venv_python("ai"),
        "script": BRAIN_MAIN_PATH,
        "sync_args": []
    },
    {
        "name": "motion_control",
        "venv": venv_python("motion_control"),
        "script": os.path.join(SRC_DEV_DIR, "motion_control", "motion_control_main.py"),
        "sync_args": []
    },
    {
        "name": "sensors",
        "venv": venv_python("sensors"),
        "script": os.path.join(SRC_DEV_DIR, "sensors", "sensors_main.py"),
        "sync_args": []
    },
    {
        "name": "slam",
        "venv": venv_python("slam"),
        "script": SLAM_MAIN_PATH,
        "sync_args": []
    }
]

# Global lists for cleanup
processes = [] # Stores dicts: [{"name": str, "process": Popen object}]
shm_list = []
sem_names = [FRAME_READY_SEM_NAME, AI_READY_SEM_NAME, PERCEP_READY_SEM_NAME, SLAM_DONE_SEM_NAME]

# --- 2. RESOURCE MANAGEMENT FUNCTIONS ---

def create_global_shm(replay=False):
    """Creates all necessary Shared Memory blocks."""
    global shm_list
    print("[launcher] Creating Global Shared Memory Buffers...")
    
    shm_configs = [
        ("cam0_buffer", RAW_BYTES_PER_FRAME), 
        ("cam1_buffer", RAW_BYTES_PER_FRAME), 
        ("ts_buffer", 16),
        ("out_l_buffer", OUT_SIZE), 
        ("out_r_buffer", OUT_SIZE),
        (PERCEP_NAME, PERCEP_SIZE),                       # [V2.9] Ergebnisse der Perzeption für SLAM
    ]
    if replay:
        shm_configs.append((REPLAY_ID_NAME, REPLAY_ID_SIZE))

    for name, size in shm_configs:
        try:
            try:
                shm = shared_memory.SharedMemory(name=name, create=True, size=size)
            except FileExistsError:                      # [V2.9] Rest eines abgestürzten Laufs
                old = shared_memory.SharedMemory(name=name)
                old.close()
                old.unlink()
                print(f" -> alten Block {name} entfernt")
                shm = shared_memory.SharedMemory(name=name, create=True, size=size)
            shm_list.append(shm)
        except Exception as e:
            print(f"[launcher ERROR] Failed to create SHM '{name}': {e}. Exiting.")
            shutdown_all(None, None)
            sys.exit(1)

def configure_chain(args):
    """[V2.9] Argumente für vision/ai/slam; im Replay ersetzt replay_feeder.py die Kameras."""
    cfg = {c["name"]: c for c in PROCESS_CONFIG}
    replay = os.path.abspath(os.path.expanduser(args.replay)) if args.replay else None
    if replay and not os.path.isfile(os.path.join(replay, "meta.json")):     # [V2.11]
        sys.exit(f"[launcher] {replay} ist kein Replay-Ordner (meta.json fehlt) – Export fertig und rsync gelaufen?")
    if replay:
        cfg["vision"]["script"] = REPLAY_FEEDER_PATH
        cfg["vision"]["sync_args"] = [AI_READY_SEM_NAME, "--replay", replay] + (["--lockstep"] if args.lockstep else [])
    elif args.backend == "gt":
        sys.exit("[launcher] --backend gt braucht --replay (die Wahrheit kommt aus dem Replay-Ordner)")
    ai = ["--backend", args.backend, "--hef-dir", args.hef_dir]
    if replay:
        ai += ["--replay", replay]
    if args.dump:
        ai += ["--dump", os.path.abspath(os.path.expanduser(args.dump))]
    cfg["ai"]["sync_args"] = [AI_READY_SEM_NAME] + ai
    sl = ["--pose", args.pose]
    if replay:
        sl += ["--replay", replay]
    if args.lockstep:
        sl += ["--lockstep"]
    if args.compare:                                     # [V2.10]
        if not replay:
            sys.exit("[launcher] --compare braucht --replay")
        sl += ["--compare"]
    if replay:
        sl += ["--imu", args.imu]                        # [V2.12]
    cfg["slam"]["sync_args"] = sl


def create_posix_semaphores():
    """Creates all necessary POSIX Semaphores."""
    print("[launcher] Creating POSIX Semaphores...")
    for name in sem_names:
        try:
            try:                                         # [V2.9] alte Semaphore mit Restzählerstand entfernen
                posix_ipc.unlink_semaphore(name)
            except posix_ipc.ExistentialError:
                pass
            # Create semaphore with initial value 0
            posix_ipc.Semaphore(name, posix_ipc.O_CREAT, initial_value=0)
            print(f" -> Created semaphore: {name}")
        except Exception as e:
            print(f"[launcher ERROR] Failed to create semaphore {name}: {e}. Exiting.")
            shutdown_all(None, None)
            sys.exit(1)

def launch_all_subsystems(selected=None):
    """Launches all subsystems using subprocess.Popen."""
    print(f"[launcher] Starting all subsystems (Repo {REPO_DIR}, venvs {VENV_DIR})...")
    for config in PROCESS_CONFIG:
        if selected is not None and config["name"] not in selected:
            continue
        script_path = config["script"]
        
        # Check if file exists before launching
        if not os.path.exists(script_path):
            print(f"[launcher WARNING] Subsystem script '{config['name']}' not found at: {script_path}. Skipping launch.")
            continue
        if not os.path.exists(config["venv"]):
            print(f"[launcher WARNING] Interpreter for '{config['name']}' not found: {config['venv']} "
                  f"(utilities/setup_venvs.sh). Skipping launch.")
            continue
            
        print(f"[launcher] Starting {config['name']} with {config['venv']}...")
        
        # Build command: [venv_python_path, script_path, sync_arg1, sync_arg2, ...]
        command = [config["venv"], script_path] + config["sync_args"]
        
        # Use start_new_session=True to ensure children form their own process group.
        # This is necessary for robust signal handling using os.killpg.
        p = subprocess.Popen(command, start_new_session=True)
        
        # V2.6: bei Speichermangel diesen Prozess zuerst beenden (erhöhen geht ohne root)
        if config.get("oom_score_adj"):
            try:
                with open(f"/proc/{p.pid}/oom_score_adj", "w") as f:
                    f.write(str(config["oom_score_adj"]))
            except OSError as e:
                print(f"[launcher WARNING] oom_score_adj für {config['name']} nicht gesetzt: {e}")

        # Store process info for clean shutdown
        processes.append({"name": config["name"], "process": p})

def shutdown_all(sig, frame):
    """
    Terminates all running processes gracefully (using SIGINT on process groups) 
    and cleans up resources (SHM/Semaphores).
    """
    print("\n[launcher] Shutting down all subsystems...")
    
    # 1. Gracefully terminate all children by sending SIGINT to their process groups
    # This allows child processes (like vision) to run cleanup code (e.g., release cameras).
    for item in processes:
        p = item["process"]
        name = item["name"] 
        
        if p.poll() is None: # Check if still running
            print(f" -> Gracefully stopping {name} (PID: {p.pid})...")
            
            try:
                # Send SIGINT to the entire process group (PGID is the PID due to start_new_session=True)
                os.killpg(p.pid, signal.SIGINT)
                
                # Wait for the process to exit gracefully (llama-server gibt ~4 GB frei: länger)
                p.wait(timeout=15 if name == "llm" else 5)
                print(f" -> {name} terminated successfully.")
                
            except ProcessLookupError:
                 # Process already exited before we could send the signal
                 print(f" -> {name} already exited.")
            except subprocess.TimeoutExpired:
                print(f"   -> WARNING: {name} did not terminate gracefully after SIGINT. Sending SIGKILL...")
                # Fallback to hard kill
                p.kill()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                     print(f"   -> CRITICAL: {name} refused to die.")

    # 2. Clean up Shared Memory (Close and Unlink)
    print(" -> Cleaning up Shared Memory...")
    for shm in shm_list:
        try:
            shm.close()
            shm.unlink()
            print(f"   -> Unlinked {shm.name}")
        except Exception:
            print(f"   -> WARNING: Failed to unlink {shm.name}. It may have already been unlinked.")
            # Allow this to fail silently as it may have been cleaned up by a crash
            pass
            
    # 3. Clean up POSIX Semaphores (Unlink)
    print(" -> Cleaning up POSIX Semaphores...")
    for name in sem_names:
        try:
            posix_ipc.unlink_semaphore(name)
            print(f"   -> Unlinked {name}")
        except Exception:
            # Allow this to fail silently if the semaphore was already unlinked
            pass 
            
    sys.exit(0)

# --- 3. MAIN EXECUTION ---

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="SLARC: alle Teilsysteme starten")
    ap.add_argument("--only", default="", help="nur diese, kommagetrennt (z. B. llm,brain)")
    ap.add_argument("--skip", default="", help="diese nicht starten, kommagetrennt")
    ap.add_argument("--no-llm", action="store_true", help="ohne llama-server und Brain (~4,3 GB weniger)")
    # [V2.9] SLAM-Kette / Replay
    ap.add_argument("--replay", help="Replay-Ordner statt Kameras (slam/tg_export.py); Vision = replay_feeder.py")
    ap.add_argument("--backend", choices=("hef", "gt", "none"), default="hef", help="Perzeption in ai_worker.py")
    ap.add_argument("--hef-dir", default="~/hefs_V5.4A")
    ap.add_argument("--lockstep", action="store_true", help="Replay: jedes Bild bis zum SLAM-Ergebnis abwarten")
    ap.add_argument("--pose", choices=("vo", "gt"), default="vo", help="Karte mit VO- oder GT-Pose (Replay)")
    ap.add_argument("--dump", help="ai_worker: Ergebnisse je Bild als .npz in diesen Ordner")
    ap.add_argument("--compare", action="store_true", help="Replay: SLAM zusätzlich mit GT-Tiefe und Referenz")
    ap.add_argument("--imu", choices=("icm20948", "keine", "aus"), default="icm20948",
                    help="Replay mit imu.npz: Gyro-Lauf mit Fehlermodell ICM-20948, ideal (keine) oder aus")
    args = ap.parse_args()
    configure_chain(args)
    names = [c["name"] for c in PROCESS_CONFIG]
    selected = set(x for x in args.only.split(",") if x) or set(names)
    selected -= set(x for x in args.skip.split(",") if x)
    if args.no_llm:
        selected -= {"llm", "brain"}

    # Register the shutdown handler for Ctrl+C
    signal.signal(signal.SIGINT, shutdown_all)
    signal.signal(signal.SIGTERM, shutdown_all)

    # 1. Create all global resources
    create_global_shm(replay=bool(args.replay))
    create_posix_semaphores()
    
    # 2. Launch all systems via Popen
    launch_all_subsystems(selected)
    
    print("\n[launcher] All running subsystems initiated. Press Ctrl+C to stop.")
    
    # Wait indefinitely for a signal
    signal.pause()