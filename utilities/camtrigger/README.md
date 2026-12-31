# Kamera-Hardware-Trigger (Pi 5)

Stand 31.12.2026. Schaltet beim Booten den externen Trigger der beiden IMX296 ein: Moduloption `trigger_mode=1`
und PWM an GPIO18 (Stiftleiste Pin 12).

- GPIO18 ist beim Pi 5 **PWM0 Kanal 2**, Pin-Funktion **a3** (`pinctrl funcs 18` → PWM0_CHAN2), sysfs `pwm2`.
  PWM0 ist der RP1-Baustein `1f00098000.pwm` und braucht `dtoverlay=pwm,pin=18,func=3` in `config.txt`
  (setzt `install.sh`). Der ohne Overlay sichtbare `1f0009c000.pwm` ist PWM1 (Lüfter); dessen Kanal 2 liegt
  an keinem Pin (bis 1.1 irrtümlich benutzt).
  Die frühere Anleitung (`Documentation/Setup HW trigger.txt`) schaltete `pwm0` ein (Kanal 0 = GPIO12) und
  setzte den Pin nicht um.
- Die Kamera belichtet, solange der Pegel low ist: Belichtung = Periode − Duty-Cycle.
- Takt und Belichtung: `/etc/default/slarc-camtrigger` (Standard 50 Hz, 8000 µs).

Einrichten (einmal, auf dem Pi):

    cd ~/projects/SLARC/utilities/camtrigger
    sudo ./install.sh        (oder automatisch über utilities/setup_venvs.sh, ab V2.2)
    sudo reboot                      # trigger_mode=1 wirkt ab dem nächsten Laden des Treibers

Prüfen:

    slarc-camtrigger status          # trigger_mode=1, pwm2 enable=1, GPIO18 = PWM0_CHAN2
    sudo systemctl restart slarc-camtrigger   # nach Änderung von Takt/Belichtung

Gegenprobe Trigger wirkt: `sudo slarc-camtrigger stop`, dann liefern die Kameras keine Bilder mehr
(`rpicam-hello` bleibt stehen); `sudo slarc-camtrigger start` und sie laufen im PWM-Takt weiter.

Die udev-Regel gibt der Gruppe `gpio` Schreibrecht auf die PWM-Kanäle, damit ein Programm die Belichtung
später ohne sudo ändern kann (`duty_cycle`).
