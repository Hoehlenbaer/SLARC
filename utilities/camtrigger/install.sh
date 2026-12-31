#!/bin/sh
# install.sh — Kamera-Trigger auf dem Pi einrichten (Version 1.0, 31.12.2026). Aufruf: sudo ./install.sh
set -eu
cd "$(dirname "$0")"
install -m 755 slarc-camtrigger /usr/local/sbin/slarc-camtrigger
install -m 644 slarc-camtrigger.service /etc/systemd/system/slarc-camtrigger.service
[ -e /etc/default/slarc-camtrigger ] || install -m 644 slarc-camtrigger.default /etc/default/slarc-camtrigger
install -m 644 imx296.conf /etc/modprobe.d/imx296.conf
install -m 644 99-slarc-pwm.rules /etc/udev/rules.d/99-slarc-pwm.rules
udevadm control --reload
systemctl daemon-reload
systemctl enable --now slarc-camtrigger.service
/usr/local/sbin/slarc-camtrigger status
echo "Fertig. trigger_mode=1 gilt nach dem nächsten Neustart (Moduloption)."
