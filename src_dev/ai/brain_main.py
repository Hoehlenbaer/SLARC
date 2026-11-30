# src_dev/ai/brain_main.py
# Version 0.1 (30.11.2026) – Startpunkt des High-Level-Brain auf dem Pi (Platzhalter).
#
# Wird von launch_all.py (Eintrag "brain", venv ai) gestartet. Heute:
#   1. wartet auf llama-server (Eintrag "llm", utilities/llm_server.sh), bis zu 5 min,
#   2. wärmt die vier Slots vor (fester Prompt-Teil je Aufgabe, zusammen ~2 min auf dem Pi),
#      damit die erste echte Anfrage nicht 30–70 s braucht (Brain_Konzept Abschnitt 17),
#   3. wartet dann auf Ctrl+C.
# Noch nicht: Blackboard aus Perzeption/SLAM lesen, Arbiter und BT im Echtzeittakt,
# Körperbefehle an den ESP32 (Brain_Konzept Abschnitt 18, offene Punkte).
#
# Speicher: importiert kein llama_cpp und kein torch; spricht llama-server über HTTP.

from __future__ import annotations

import argparse
import signal
import sys
import time

from brain import semantic as S
from brain.llm import ServerBrain, slot_of
from brain.prompt import messages as decision_messages

URL = "http://127.0.0.1:8080"
N_SLOTS = 4


def warmup_messages() -> dict:
    """Je Aufgabe der feste Prompt-Teil mit einer kurzen Beispielanfrage."""
    return {
        "zielwahl": decision_messages("ANLASS: start\nMÖGLICHE ZIELE\n1 Sich umsehen\n2 Stehen bleiben und abwarten"),
        "chat": S._messages(S.CHAT_SYSTEM, S.CHAT_SHOTS, "Marco: Hallo"),
        "objekt": S._messages(S.OBJECT_SYSTEM, S.OBJECT_SHOTS, "GEGENSTAND: tasse\nORT: küche"),
        "suchen": S._messages(S.SEARCH_SYSTEM, S.SEARCH_SHOTS, "GEGENSTAND: tasse\nORTE: küche, flur"),
    }


def warmup(brain: ServerBrain) -> None:
    for task, msgs in warmup_messages().items():
        t0 = time.monotonic()
        g = brain.generate(msgs, None, max_tokens=1, timeout_s=300.0)
        state = f"Fehler: {g.error}" if g.error else f"{g.tokens_in} Tokens"
        print(f"[brain] Slot {slot_of(task, brain.n_slots)} ({task}) vorgewärmt in "
              f"{time.monotonic() - t0:.0f} s, {state}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="SLARC Brain (Platzhalter: llama-server vorwärmen)")
    ap.add_argument("--url", default=URL)
    ap.add_argument("--no-warmup", action="store_true")
    a = ap.parse_args()

    def stop(sig, frame):
        print("[brain] beendet.", flush=True)
        sys.exit(0)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    print(f"[brain] warte auf llama-server unter {a.url} ...", flush=True)
    try:
        brain = ServerBrain(a.url, n_slots=N_SLOTS, wait_s=300.0)
    except ConnectionError as e:
        print(f"[brain] {e}. Ohne LLM entscheidet der Code allein.", flush=True)
        signal.pause()
        return
    print(f"[brain] llama-server bereit: {brain.name}", flush=True)
    if not a.no_warmup:
        warmup(brain)
    print("[brain] bereit (Platzhalter: noch ohne Blackboard und Körper). Ctrl+C beendet.", flush=True)
    signal.pause()


if __name__ == "__main__":
    main()
