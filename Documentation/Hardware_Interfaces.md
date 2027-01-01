# SLARC – Hardware-Schnittstellen

Stand 25.10.2026 (Ein/Aus-Taster mit Deep Sleep ergänzt). Übergabe vom Hardware/Elektronik-Chat an die Chats für ESP32-Software, Pi-Software, Simulation und KI. Hier steht, was die Hardware liefert und was sie von der Software erwartet.

Was nicht hier steht, gilt nach Repo: Mechanik in den Makros unter `Drawings/Macros`, Verkabelung in `Documentation/Wiring`, Protokoll in `Documentation/SLARC Pi↔ESP32 Protokoll v0.1.pdf`.

Kennzeichnung im Text:
- **(fest)**: entschieden, gilt.
- **(Annahme)**: Startwert. Beim Aufbau messen und hier nachtragen.
- **(offen)**: Entscheidung steht noch aus.

---

## 1. Zuständigkeiten

| Chat | Besitzt | Liefert an |
|---|---|---|
| Hardware/Elektronik | CAD-Makros, Stückliste, Verkabelung, Lochraster-Platinen, CAD-URDF-Erzeugung, diese Datei | alle |
| ESP32-Software | Firmware (PlatformIO), Servo-Bus, Fußkontakte, Relais-Sequenz, Balance, Sicherheit | Pi-Software (Protokoll), Hardware (Kalibrierwerte) |
| Pi-Software | Protokoll-Seite Pi, Kameras/Trigger, ICM-20948, Missionsplanung, Inferenz-Pipeline | ESP32 (Befehle), KI (Daten) |
| Simulation | `slarc_sim_V10.py`, Gangarten, Klettern, Aufrichten, CMA-ES | ESP32 (Gait-Parameter, IK-Logik) |
| KI | FusedHexapodModel, Training, Hailo-Deploy | Pi-Software (HEFs, Pre-/Postprocessing) |

**Regeln für alle:**
- Jede Änderung auf einem eigenen Branch mit PR, Marco merged.
- Auf einen Branch nur weiter pushen, solange sein PR nachweislich offen ist.
- Mehrere PRs, die die Stückliste (`.xlsx`) ändern, in einem PR bündeln. Konflikte in Excel-Dateien lassen sich auf GitHub nicht lösen.
- Stückliste nur direkt in `SLARC_Stueckliste.xlsx` ändern. Marco pflegt dort Preise und Status.
- Wer eine Annahme dieser Datei durch eine Messung ersetzt, trägt sie hier ein, mit Datum.

---

## 2. Koordinaten und Konventionen (fest)

- **Körper-Frame:** X vorn, Y links, Z oben (REP-103). Ursprung in der Körpermitte. Z = 0 ist die Oberkante des Hüllmaßes der Coxa-Servos. Die obere Platte liegt bei z −0,9…3,1 mm, die untere bei −39…−35 mm.
- **Beinreihenfolge im Protokoll:** FR, MR, HR, FL, ML, HL. Im CAD und in der Verkabelung heißen die hinteren Beine RR/RL, das sind HR/HL.

**Coxa-Achsen** (x, y in mm, Grundausrichtung des Beins als Gierwinkel):

| Bein | x | y | Gier |
|---|---|---|---|
| FR | 200 | −75 | −30° |
| MR | 0 | −115 | −90° |
| HR | −200 | −75 | −150° |
| FL | 200 | 75 | 30° |
| ML | 0 | 115 | 90° |
| HL | −200 | 75 | 150° |

**Beingeometrie** (wie `LEG_*` in der Sim):

| Größe | Wert |
|---|---|
| Coxa (Coxa-Achse → Femurachse) | 60 mm |
| Femurachse unter der Coxa-Achse | 17,025 mm |
| Femur | 150 mm |
| Tibia als gerade Ersatz-Tibia (Knie → Fußkugelmitte) | 159,2 mm, 29,07° unter Segment 1 |
| Fußkugel | r 16 mm (Ersatz in Sim/IK; der echte Fuß ab Bein V9.12 ist eine TPU-Kappe mit Standfläche 20,6 × 12,6 mm und 45°-Fasen, Spitze in Ruhe unverändert 140 mm ab Knick, 19.12.2026) |

Gelenkwinkel Tibia = IK-Winkel der Ersatz-Tibia − 29,07°.

**Gelenkwinkel:**
- q = 0 heißt: Coxa radial in Grundausrichtung, Femur waagrecht, Tibia-Segment 1 in Verlängerung des Femurs.
- Coxa positiv um +Z, also gegen den Uhrzeigersinn von oben.
- Femur und Tibia: positiv = nach unten.
- Linke Beine sind gespiegelt gebaut. Femur- und Tibia-Servo sitzen dort um 180° gedreht. Die Bedeutung der Gelenkwinkel bleibt gleich, die Drehrichtung des Servos kehrt sich um.

**Gelenkgrenzen** (mechanischer Anschlag / Grenze für Software):

| Gelenk | Anschlag | Software |
|---|---|---|
| Coxa | ±95° | ±90° |
| Femur | ±117° | ±112° |
| Tibia | ±117° | ±112° |

- **Stehpose:** `G_RADIUS` = 0,18 m. Die Servowinkel dazu stehen im Projekt-Dokument, gemittelt etwa Femur −21°, Tibia 89°. Rumpf auf 128 mm.
- **Massen:** laut CAD-URDF 3,79 kg gesamt (`utilities/Motion_development/slarc_sim/urdf/`). Akku, Elektronik und Kabel sind geschätzt (Annahme), bitte wiegen.

---

## 3. Servos ST3215 (für ESP32 und Sim)

- **Bus:** halbduplex an UART1 des ESP32 (TX IO19, RX IO18), auf dem Treiber über SN74LVC1G125/126, DATA an H5. Werksbaudrate der ST3215 laut Feetech 1 Mbit/s (Annahme, am ersten Servo prüfen).
- **Kennwerte:** 12 V, Stall 2,94 Nm / 2,7 A, Leerlauf ~200 mA, 45 U/min. Position 0…4095 auf 360°, 2048 = Mitte.

**IDs** (fest, vergeben vor dem Anschluss an den Bus, jeder Servo einzeln, neue haben ID 1):

| Bein | Coxa | Femur | Tibia |
|---|---|---|---|
| FR | 11 | 12 | 13 |
| MR | 21 | 22 | 23 |
| HR | 31 | 32 | 33 |
| FL | 41 | 42 | 43 |
| ML | 51 | 52 | 53 |
| HL | 61 | 62 | 63 |

Die Zehnerstelle folgt der Protokoll-Reihenfolge.

**Drehrichtung und Nullpunkt** (offen, wird bei der Inbetriebnahme gemessen):
- Erwartet `dir = −1` für Femur und Tibia der linken Beine.
- Für die Coxa ergibt die Montage die Richtung.
- Nullpunkt-Offset je Servo, weil die Hornverzahnung den Winkel nicht exakt trifft.
- Die Firmware braucht eine Tabelle `{id: dir, offset_ticks}` mit einer Kalibrierroutine: Bein in die q = 0-Lehre oder an eine Referenzkante legen, Position speichern.

**Strom:**
- Jedes Bein hängt an einem eigenen Relais (K2…K7, 10 A Kontakt).
- Ein Bein zieht im Mittel ~1,7 A, höchstens 8,1 A.
- Die Bein-Relais nur bei abgeschaltetem Drehmoment schalten.

---

## 4. ESP32 (Waveshare General Driver)

| Pin | Funktion | Hinweis |
|---|---|---|
| IO18 / IO19 | Servo-Bus UART1 | fest |
| IO32 / IO33 | I²C (SDA/SCL laut Waveshare-Belegung prüfen) | Board-IMU, INA219, MCP23017 |
| IO34 | MCP23017 INTA | nur Eingang, kein interner Pull-up; INTA im IOCON als Push-Pull, aktiv low |
| IO16 | K1 (Pi-Versorgung), low = an | **als Open-Drain betreiben**, weil der Pi am selben Eingang über einen Transistor hält |
| IO27 | K2…K7 (alle Beine gemeinsam), low = an | ~12 mA Senke |
| IO4 | WS2812-Daten (optional) | 5 V vom Treiber |
| IO35 | Ein/Aus-Taster, low = gedrückt | 10 kΩ Pull-up auf dem Hub; RTC-fähig, weckt aus dem Deep Sleep (ext0) |
| IO5 | frei, Strapping-Pin | beim Booten nicht low ziehen |

**I²C-Geräte** (Annahme, mit einem I²C-Scan bestätigen und hier eintragen):

| Gerät | Adresse |
|---|---|
| MCP23017 (Hub) | 0x20 (A0–A2 auf GND) |
| QMI8658C (IMU) | 0x6B |
| AK09918C (Magnetometer) | 0x0C |
| INA219 | 0x40–0x45, Waveshare nutzt oft 0x42 |

Das INA219 misst nur den Strom des Treibers. Die Akkuspannung zeigt es trotzdem.

**Fußkontakte** (fest): MCP23017 Port A, Pull-up 10 kΩ nach 3,3 V. Mikroschalter schließt nach GND, also **0 = Kontakt**. Entprellen in der Firmware (Vorschlag 5–10 ms).

| Pin | Bein |
|---|---|
| PA0 | HR |
| PA1 | HL |
| PA2 | MR |
| PA3 | ML |
| PA4 | FR |
| PA5 | FL |

Port B ist frei für Status-LEDs.

**Ein- und Ausschalten** (fest, Deep-Sleep-Lösung):
- Der Akku bleibt eingesteckt. Ein Taster an der rechten Seite (zwischen den Platten bei x −140, seit V2.13; vorher hinten rechts) weckt den ESP32 aus dem Deep Sleep und löst auch das Ausschalten aus.
- Der Ruhestrom im Deep Sleep wird gemessen (Strom in der 12-V-Zuleitung des Treibers, erwartet 5–15 mA). Bei mehr als etwa 5 mA greift die Ausweichlösung: K8 als Selbsthaltung für den Treiber.

Ablauf:
1. Aus: Deep Sleep, alle Relais offen. Wecken über IO35 low.
2. IO16 low: K1 zieht an, der Pi bootet.
3. Der Pi setzt GPIO26 high und hält K1 damit selbst.
4. IO27 low: die Beine bekommen Strom, das Drehmoment ist noch aus.
5. Das Drehmoment einschalten.
6. Aus (Taster kurz oder Befehl vom Pi, z. B. aus einem Webinterface):
   1. Beine ablegen, Drehmoment aus, IO27 high.
   2. Shutdown an den Pi, auf Bestätigung warten (höchstens ~30 s).
   3. IO16 loslassen. K1 fällt, sobald GPIO26 abfällt.
   4. Deep Sleep.
7. Taster 5 s halten: Notaus, sofort alle Relais los, Deep Sleep.

Im Protokoll braucht es dafür einen Befehl „power off“ vom Pi zum ESP32 und eine Meldung „shutdown“ vom ESP32 an den Pi (mit Bestätigung).

Watchdog: Hängt die Firmware mit gezogenen Relais, muss der Task-Watchdog den ESP32 zurücksetzen. Nach einem Reset sind alle Relais offen.

**Sicherheit** (aus README/Protokoll):
- 100-Hz-Regelschleife, Heartbeat vom Pi alle 100 ms. Fehlt er länger als 300 ms während einer Bewegung, geht der ESP32 in `SAFE_STOP`.
- Notaus unabhängig vom Bus: IO27 high nimmt allen Beinen die Spannung. Danach liegt der Roboter auf dem Bauch.

**Akku:** 3S LiPo, 12,6 V voll, 11,1 V nominal. Vorschlag: Warnung bei 3,5 V/Zelle unter Last (10,5 V), Bewegung beenden bei 3,3 V/Zelle (9,9 V). Das BMS schaltet bei etwa 2,5–2,8 V/Zelle ab, das ist zu spät für den Akku.

---

## 5. Raspberry Pi 5

| GPIO (Pin) | Funktion |
|---|---|
| GPIO2 / GPIO3 (3 / 5) | I²C1 → ICM-20948 (Pimoroni, 0x68, alternativ 0x69) |
| GPIO24 (18) | ICM-20948 INT (Data Ready); derzeit nicht verbunden, IMU wird gepollt (31.12.2026), bei Bedarf nachrüsten |
| GPIO18 (12) | PWM Kameratrigger: Pi 5 PWM0 Kanal 2 (RP1 `1f00098000.pwm`, braucht `dtoverlay=pwm,pin=18,func=3`), Pin-Funktion a3, sysfs `pwm2`; Belichtung = Periode − Duty-Cycle. Einrichtung per Dienst `slarc-camtrigger` (`utilities/camtrigger`, 31.12.2026) |
| GPIO23 (16) | Trigger-Rückführung, Flanken-Zeitstempel (libgpiod v2); derzeit nicht verbunden (31.12.2026), Paarbildung über SensorTimestamp der Kameras |
| GPIO26 (37) | K1 halten, high = halten (über BC547) |
| GPIO14 / GPIO15 (8 / 10) | UART zum ESP32, alternativ USB-C (CP2102) am Treiber (offen) |
| 5 V (2, 4), GND (6, 9) | Versorgung vom DC-DC, falls nicht über USB-C |

**Einstellungen:**
- `config.txt`: `POWER_OFF_ON_HALT=0`.
- Bei Versorgung ohne USB-PD in der EEPROM-Konfiguration `PSU_MAX_CURRENT=5000` (`sudo rpi-eeprom-config -e`).
- Kameras: CAM0 = links, CAM1 = rechts in Laufrichtung (fest, so verkabeln; 31.12.2026 war es vertauscht, Flachbandkabel getauscht).
- Fokus (01.01.2027): am 01.01.2027 neu scharf gestellt, Ecken des ChArUco-Bretts bei 1 m noch erkannt. Nach der Kalibrierung darf der Fokusring nicht mehr verstellt werden (ändert fx, fy und die Verzeichnung); Ring vorher sichern, nach jedem Verstellen neu kalibrieren.
- Kameras sind im Halter kopfüber eingebaut (31.12.2026). Der IMX296-Treiber kann nicht spiegeln, `rotation=180` im Overlay wirkt nicht und wird weggelassen. Die Drehung steckt in der Software: `stereo_calib.py capture --rotate 180` (Standard) speichert aufrecht, die Rektifikation (`calibration.json`, `raw_rotation: 180`) dreht das Rohbild ohne Zusatzaufwand im Shader bzw. in den Maps.
- `config.txt` für die Kameras (31.12.2026, nach dem Wechsel auf Trixie nötig, `camera_auto_detect=1` erkennt die IMX296-Module nicht): `camera_auto_detect=0`, `dtoverlay=imx296,cam0`, `dtoverlay=imx296` (CAM1). libcamera-Index 0 = CAM0 (csi@110000), 1 = CAM1 (csi@128000). Sensoren melden sich als IMX296LL, 1456 × 1088, 10 bit mono. Die Meldungen „Fixed dependency cycle(s)“ in `dmesg` sind harmlos.

**Abschalten:**
- Der Pi erkennt das Ende über das Protokoll: ESP32-Heartbeat fehlt oder ein Shutdown-Befehl kommt.
- Er fährt herunter, setzt GPIO26 aber nicht aktiv auf low. GPIO26 fällt mit dem Ausschalten von selbst ab.

---

## 6. Kameras und IMU (für Pi-Software und KI)

**Kameras:**
- 2× IMX296 (Global Shutter, 1440 × 1080) mit M12-Objektiv Richer-R 2,8 mm (CCTV, 3 MP, für 1/2"–1/3"). Korrigiert 08.11.2026: Die frühere Angabe ZH3019-14 (D 148° / H 118°, Verzeichnung < −17 %) gehört zu einem anderen Objektiv.
- **Stereo-Kalibrierung (gemessen 01.01.2027, gilt, zweiter Lauf):** `src_dev/vision/calibration.json` (für `vision_processor.py`, wird dort automatisch geladen) und `src_dev/vision/stereo_calib.json` (alle drei Modelle, Fehlerwerte). Aufnahme mit `stereo_calib.py` 1.3 auf dem Stativ, ChArUco 11 × 7, Feld 25,0 mm (bestätigt, Drucker verzeichnet nicht), 95 Paare davon ~30 deutlich gekippt (30–45°), Rohbilder 1440 × 1080, um 180° gedreht.
  - Modell pinhole (Brown-Conrady k1, k2, p1, p2, k3), automatisch gewählt (bester Zeilenfehler; rational/fisheye kleinerer RMS, aber nicht besser nach der Rektifikation).
  - Rohbild 1440 × 1080: fx ≈ 925,9 / 928,2 px (L/R), cx, cy L 730,2 / 575,8, R 739,1 / 527,9; k1 ≈ −0,39 (starke Tonnenverzeichnung). HFOV 93,8° / 93,7°. Die Bildmitten liegen senkrecht 48 px auseinander (Modul- bzw. Einbautoleranz), die Rektifikation gleicht das aus.
  - Basis 64,80 mm (CAD 65); T = (−64,80; −0,52; +0,30) mm; Kameras zueinander um 0,6° um die Hochachse gedreht.
  - Fehler: RMS L 0,305 px, R 0,286 px, Stereo 0,312 px (3 Paare verworfen); Zeilenfehler nach Rektifikation 0,089 px (p95 0,250).
  - Rektifiziert 640 × 480: **fx_out 360,6 px (festgelegt, wie TartanGround)**, cx 319,5, cy 239,5, alpha 0; gültige Pixel L 99,0 %, R 100 % (schmaler schwarzer Bogen unten Mitte im linken Bild). fB = 23,37 px·m.
  - **Tiefe geprüft** (`depth_check.py`, Brett frontal auf Stativ in 0,50 / 0,75 / 1,00 m, je 30 Paare, Maßband ab Frontlinse): berechnet = 1,0069 · gemessen + 6,5 mm, Rest ≤ 3,3 mm. Maßstab +0,7 % (bei 1 m ≈ 7 mm), Versatz 6,5 mm = Projektionszentrum hinter der Frontlinse. Feldgröße aus 3D 24,97–25,02 mm, Zeilenfehler der Ecken 0,03–0,05 px.
  - Erster Lauf (63 Paare, fast nur frontal) hatte fx 942 / 941 px, also rund 1,5 % zu hoch: Tiefe +2,3 % zu groß. **Lehre: ohne deutlich gekippte Ansichten ist die Brennweite schlecht bestimmt; RMS und Zeilenfehler zeigen das nicht, nur der Tiefentest.**
- Baseline 65 mm, Hardware-Trigger.
- Kamerahöhe über Boden in Stehpose ≈ 175 mm (aus CAD gemessen, 07.12.2026). Verhältnis Basis/Höhe ≈ 0,37 – bestimmt, wie Disparität und Bildzeile auf ebenem Boden zusammenhängen (d = B/h · (v − c_y), unabhängig von f).

**Einbaulage im Körper-Frame** aus dem CAD (Annahme, gilt bis zur Kalibrierung). Seit Baseplates V2.16 (17.12.2026) ist der ganze Kamerahalter um 5° nach unten geneigt (`cam_tilt`). Gedreht wird um die Platinenmitte, die Kameras bleiben also fast an derselben Stelle:

| Größe | Wert |
|---|---|
| Optische Achsen | 5° unter +X geneigt (Drehung um +Y, Nase nach unten), untereinander parallel |
| Sensorebene | x ≈ 177,7 mm |
| Achsen am Sensor | y = ±32,5 mm (links +), z ≈ 37,1 mm |
| Objektivspitze | x ≈ 199,6 mm, z ≈ 35,1 mm (Annahme, aus ZH3019-14 im CAD; Länge des Richer-R messen) |
| ICM-20948 | auf dem Kamerahalter oben mittig, etwa x 175, y 0, z 62 mm, mit dem Halter um 5° geneigt; Achsen noch nicht festgelegt |

- Die Neigung ändert nur die Lage Kamera/IMU → Körper. Stereo-Kalibrierung und Kamera-zu-IMU bleiben gültig, solange am Halter nichts gelöst wird. Im Bild liegt der Horizont bei 640 × 480 etwa 31 px über der Bildmitte (fx ≈ 357 px · tan 5°).
- Kamera-zu-Kamera und Kamera-zu-IMU kalibriert Kalibr. Die CAD-Werte dienen nur als Startwerte.
- Die Mindestdistanz der Stereo-Tiefe liegt bei ~12 cm (fx_out 360,6 px bei 640 × 480, Basis 64,89 mm, 192 px Disparität; 01.01.2027 aus der Kalibrierung).

**Was die Kameras sehen** (gerechnet 17.12.2026: Stehpose aus der Sim, Femur −21°, Tibia 89°, Kamera ≈ 174 mm über dem Boden; senkrechter Bildwinkel ±33,6° aus 2,8 mm und Sensorhöhe 3,73 mm, ohne Verzeichnung und ohne Beschnitt durch die Rektifikation):
- Boden sichtbar ab etwa 22 cm vor dem Sensor (x ≈ 396 mm), also etwa 4 cm vor den Vorderfüßen (x 356). Ohne die 5° Neigung waren es 26 cm (x ≈ 440 mm).
- Die Vorderfüße liegen in Stehpose unterhalb des Bildes. Sie erscheinen erst, wenn der Körper weiter nach vorn geneigt wird oder die Beine weit vorn stehen.
- Eine Dose in Greifnähe (zwischen den Vorderbeinen) sieht SLARC nur, wenn er den Körper zusätzlich um etwa 5–10° nach vorn neigt.
- Die Panzerkante endet bei x 158, hinter dem Halter (hinterste Kante des geneigten Halters x ≈ 161,9).

---

## 7. Für die Simulation

- **CAD-URDF:** `urdf/slarc_cad.urdf` ist die Referenz für Massen und Trägheiten. Neu erzeugen mit `tools/make_urdf.py` (FreeCAD), dann `gen_urdf.py`. Der Hardware-Chat erzeugt sie neu, wenn sich Masse oder Geometrie ändern.
- **Reale Grenzen, an die sich jede Gangart halten muss:**
  - Gelenkgrenzen wie oben.
  - Servo-Stall 2,94 Nm.
  - 45 U/min ≈ 4,7 rad/s.
  - Fußkontakt nur als binäres Signal mit Prellen.
  - IMU-Lage aus dem QMI8658C.
- **Coxa-Freigang:** Die Freischnitte der Platten erlauben ±95°. Darüber stößt die Gabel an die Platte.
- **Offen aus der Sim:**
  - Kletterparameter neu optimieren (V10.17 bleibt an der Stufenkante hängen).
  - Aufrichten aus der Rückenlage über den Panzerfirst (SLARC liegt dort auf First und Knie, etwa 3° gekippt).

---

## 8. Offene Hardware-Punkte, die andere betreffen

| Punkt | Betrifft | Stand |
|---|---|---|
| Pinfolge am Servo-Stecker (GND / 12 V / DATA), DATA-Pin an H5 | ESP32 | vor dem Löten messen |
| Servos sind bei BerryBase nicht lieferbar, ein Bein ist vorhanden | alle | Aufbau zunächst mit einem Bein und Servo-Dummys |
| Drehrichtung und Nullpunkt je Servo | ESP32, Sim | Kalibrierung |
| I²C-Adressen auf dem Treiber | ESP32 | Scan |
| UART Pi ↔ ESP32 über GPIO oder USB | ESP32, Pi | offen |
| Massen wiegen (Akku, Elektronik, Kabel) | Sim | offen |
| Ruhestrom des Treibers im Deep Sleep | ESP32, Hardware | messen, entscheidet Deep Sleep oder K8 |
| Taster beschaffen (12-mm-Einbautaster, Schließer) | Hardware | offen |
| Kabellänge der Servos zu den hinteren Bein-Platinen | Hardware | messen |

---

## 9. Wie man Änderungen an der Schnittstelle meldet

- **Ein Software-Chat braucht etwas von der Hardware**, zum Beispiel einen GPIO, ein Bauteil oder eine Montageänderung: Marco bringt die Anforderung in den Hardware-Chat. Der ändert Verkabelung, CAD oder Stückliste und diese Datei.
- **Ein Software-Chat legt etwas fest, das die Hardware betrifft**, zum Beispiel eine Baudrate, Kalibrierwerte oder eine Pinwahl: Er trägt es hier ein, im selben PR wie die Software.
- **Entscheidungen fürs Projekt** fasst jeder Chat zusätzlich im Projekt-Dokument „SLARC – Stand und Entscheidungen“ zusammen.
