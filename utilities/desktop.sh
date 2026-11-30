#!/usr/bin/env bash
# utilities/desktop.sh
# Version 1.0 (30.11.2026) – Desktop (GUI, VNC) auf dem Pi ein- und ausschalten.
#
# Für Läufe mit vollem Stack (Perzeption + Motion + llama-server ~4,2 GB) den Desktop
# abschalten, fürs Entwickeln wieder an. SSH läuft immer weiter.
#
#   bash desktop.sh status      # was läuft jetzt, was beim Booten, Speicher
#   bash desktop.sh off         # sofort ohne Desktop (beendet GUI und VNC-Sitzung!)
#   bash desktop.sh on          # Desktop sofort wieder starten
#   bash desktop.sh boot-off    # künftig ohne Desktop booten
#   bash desktop.sh boot-on     # künftig mit Desktop booten (Standard)
#
# Achtung: "off" aus einem Terminal im Desktop (VNC) heraus beendet dieses Terminal mit.
# Deshalb per SSH aufrufen.

set -u

case "${1:-status}" in
  status)
    echo "jetzt:       $(systemctl is-active graphical.target >/dev/null && echo Desktop || echo 'ohne Desktop')"
    echo "beim Booten: $(systemctl get-default)"
    free -m | sed -n 1,2p
    ;;
  off)       sudo systemctl isolate multi-user.target ;;
  on)        sudo systemctl isolate graphical.target ;;
  boot-off)  sudo systemctl set-default multi-user.target && echo "Ab dem nächsten Boot ohne Desktop." ;;
  boot-on)   sudo systemctl set-default graphical.target && echo "Ab dem nächsten Boot mit Desktop." ;;
  *) echo "Verwendung: bash desktop.sh status|off|on|boot-off|boot-on"; exit 1 ;;
esac
