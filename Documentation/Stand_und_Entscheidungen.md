# SLARC – Stand und Entscheidungen (Mechanik, Elektronik, Simulation)

Stand: 25.10.2026, Brain-Punkte 08.11.2026. Zusammenfassung aus dem CAD-, Hardware- und Sim-Chat (Oktober 2026). Quelle der Wahrheit für Code und CAD ist das Repo **Hoehlenbaer/SLARC** (`master`). Dieses Dokument hält Entscheidungen, Begründungen und Messwerte fest, die nicht direkt im Code stehen.

---

## 1. Wo liegt was im Repo

| Inhalt | Pfad |
|---|---|
| FreeCAD-Makros, STEP der Kaufteile, Stückliste, Gesamtmodell `SLARC.FCStd` | `Drawings/Macros/` |
| Bein-Makro (aktuell V9.1) | `Drawings/Macros/slarc_leg_freecad_v9.py` |
| Baseplates (V2.7) | `Drawings/Macros/slarc_baseplates_v2.py` |
| Kamerahalter (V1.5.x, Dateiname bleibt v1_4) | `Drawings/Macros/slarc_stereo_mount_v1_4.py` |
| Rückenpanzer (V1.1) | `Drawings/Macros/slarc_cover_v1.py` |
| Gesamtmodell-Makro | `Drawings/Macros/slarc_assembly_v1.py` (Schalter `LEG_MODE`, `MIRROR_LEFT`, `COVER`, `POSES`) |
| Stückliste | `Drawings/Macros/SLARC_Stueckliste.xlsx` (Marco pflegt Preise/Status – nur direkt in der Datei ändern, nicht neu erzeugen) |
| Verkabelung, Lochraster-Layouts | `Documentation/Wiring/` (README + SVG, Generator `gen_wiring_svg.py`) |
| Simulation (aktuell V10.17) | `utilities/Motion_development/slarc_sim/slarc_sim_V10.py` |
| CAD-URDF + Meshes + Doku | `utilities/Motion_development/slarc_sim/urdf/` |
| STL-Exporte und Cura-Projekte `AKP_*.3mf` | `Drawings/STL files/` |
| Cura-Generator + Vorlagen (Quelle: Stückliste, Blatt Druckteile) | `Drawings/Cura/` |

Arbeitsweise mit Claude: jede Änderung auf eigenem Branch + PR, Marco merged. Nach dem Merge Branch löschen. Zu Beginn einer Sitzung frischen `master` holen. Mehrere offene PRs, die dieselbe Binärdatei (Stückliste) ändern, werden in einem PR zusammengeführt (Konflikte in .xlsx lassen sich auf GitHub nicht lösen). Auf einen Branch nur weiter pushen, solange sein PR nachweislich noch offen ist – sonst neuer Branch/PR vom aktuellen master.

---

## 2. Bein (Makro V9.11)

**Standardparameter (von Marco festgelegt):** Coxa 60 mm, Femur 150 mm, Tibia-Sehne 175 mm (Knieachse → Fußspitze), Knick 38,6° nach unten, Fußsegment 140 mm → Segment 1 (`tib_a`) = 42,2 mm. Standardpose im Makro: q_femur −15°, q_tibia 100°.

**Aufbau / Entscheidungen**
- Doppelte Lagerung: obere Gabelwange auf dem Horn, untere auf der servoeigenen Rückscheibe.
- Servo komplett eingehaust, von oben eingesetzt, unten 2× Blechschraube 2×5 (nur axial belastet).
- Gabelsteg Femur/Tibia 6 mm, Rampen zum Träger.
- **Femur und Tibia sind Rohre** (20 × 28 mm, Wand 2 mm, innen hohl): biegesteif genug (~3 MPa bei 3 Nm), leicht, Hohlraum führt Fußschalterkabel und Kabelbinder. Cura: 5 Wandlinien, Brückeneinstellungen an (Decke 16 mm).
- **Kabelführung:** Kabelbinder-Schlitzpaare (4 × 2 mm, 10 mm Abstand), Binder unter dem 8-mm-Steg durch den Hohlraum. Femur 3 Stellen (Servokabel), Tibia 1 Stelle am Fußsegment. Schalterkabel innen, Austritt hinter dem Knie. Am Gelenk lose Schlaufe.
- TPU-Fuß 95A mit Mikroschalter, Druck mit Öffnung nach unten ohne Stützen.
- **V9.1 (Fase 6 mm):** erste Berührung bei ±117° (vorher ±109°).
- Linke Beine gespiegelt → **Drehrichtung der gespiegelten Femur-/Tibia-Servos in der Firmware umkehren.**
- Schrauben: M3×8 oben (Horn), M3×6 unten (Rückscheibe) – nicht länger.
- **ST3215-Dummy** (`Drawings/STL files/ST3215_Dummy.stl`) für die Coxa-Positionen, seitlich liegend drucken.

**Gelenkgrenzen (mechanisch)**
| Gelenk | Anschlag | Grenze in Sim/IK |
|---|---|---|
| Coxa | ±95° (Freischnitt Baseplate) | ±90° (URDF ±95°) |
| Femur | ±117° (V9.1) | ±112° |
| Tibia | ±117° (V9.1) | ±112° |

---
- **Servo-Tasche (V9.2, 05.11.2026):** Erster Druck (Coxa, PETG): Der Femur-Servo ging nur mit Druck in die Tasche und schwer heraus. Ursache: Die Hüllmaße im Makro waren gerundet (24,7 statt 24,78 mm). Mit fit 0,2 blieben so je Seite nur 0,16 mm Spiel. Jetzt Maße aus dem STEP (24,78 × 45,25) und eigenes Spiel `fit_srv` = 0,3 mm je Seite. Die Schaltertasche behält `fit` = 0,2. Die Gabelpassung zum Horn ist gut (leichtes Spiel). Messung alte Tasche: 24,86 mm statt 25,10 mm im Modell (oben und unten gleich). Der Drucker macht große Taschen in PETG also je Seite etwa 0,12 mm enger; die Lochkorrektur von Cura greift bei großen Öffnungen nicht. Die neue Tasche wird damit etwa 25,14 mm breit, also etwa 0,18 mm Spiel je Seite zum Servo (24,78 laut STEP). Gemessener Servo: 24,6–24,9 mm, am breitesten in der Mitte an der Trennfuge der Gehäuseschalen (fühlbarer Grat). Dort war die alte Tasche (24,86) schon zu eng. Die neue lässt an der Fuge etwa 0,12 mm je Seite.
- **Tropfenbohrungen (V9.3, 05.11.2026):** In der Coxa liegen die Schraubenlöcher der Femur-Servo-Laschen beim Druck waagerecht. Cura setzte Stützen in die Senkungen (Ø4,4, 3,3 tief), die man ausbohren musste. Jetzt als Tropfen mit 45°-Spitze nach oben, unter dem Stützwinkel von 50°. Das ist für das rechte und das gespiegelte Bein geprüft (Schnitt durch die STL). Senkrechte Bohrungen bleiben rund. Laschen: Die Senkung berührte die Laschenkante tangential (Wand 0, in Cura als Fehlerfläche sichtbar, Marco). Jetzt endet die Lasche 0,6 mm weiter vorn (tab_x 29,9) und ist unterhalb des Servos um 3 mm verlängert (tab_ext). Femur gegen Coxa geprüft: frei bis ±115°, wie bisher.
- **Spitzdach im Hohlprofil (V9.4, 06.11.2026):** Die Decke der Hohlräume von Femur und Tibia war eine 16-mm-Brücke. Cura legte die erste Brückenschicht längs, und die Linienrichtung ändert daran nichts, sobald die Brückeneinstellungen an sind. Marco: Eine Deckschicht, die nicht richtig trägt, schwächt das Biegemoment des Glieds. Deshalb jetzt ein 45°-Spitzdach im Hohlraum (8 mm hoch), das ohne Brücke und ohne Stütze druckt. Kosten: Femur +5,3 cm³, Tibia +6,5 cm³, für 6 Beine etwa +71 cm³, rund 50 g bei 40 % Füllung. Für rechtes und gespiegeltes Bein mit Schnitten geprüft.
- **Kabelbinder-Ösen außen (V9.5, 09.11.2026):** Mit den Schlitzpaaren durch die Wand ließ sich der Kabelbinder im Hohlraum nicht zurückführen (Marco, erster Femur). Jetzt sitzen außen auf der Oberseite Ösen: Kanal 4,2 × 2,0 mm, beim Druck senkrecht, also ohne Stützen. Femur 3×, Tibia 1×. Schwenkbereich geprüft: frei bis ±115°, wie bisher. Femur: Die Senkungen der Tibia-Servo-Laschen öffnen nach unten, 2 mm über dem Bett. Cura stützte sie, deshalb jetzt `minimum_support_area=20`, kleine Flächen werden nicht gestützt.
- **PETG-Temperatur (10.11.2026):** Neue Anycubic-PETG-Rolle, Temperaturturm 250→220 °C. Bei 250–240 °C starke Fäden und Tropfen, bei 235 °C grenzwertig, bei 230–220 °C sauber. Die Schichthaftung ist auch bei 220 °C zäh, gebrochen ist der Turm nur an den Kerben zwischen den Stufen. Profil jetzt 230 °C, erste Schicht 235, Ende 225 (vorher 235/240/230). Die Rolle lag vor dem Druck einen Tag offen, und gedruckt wurde aus dem laufenden Trockner.
- **Schaltertasche mit Spitzdach (V9.6, 12.11.2026):** Cura stützte die Decke der Mikroschalter-Tasche durch die Stirnöffnung. Das Stützdach innen ließ sich kaum entfernen (Marco, erste Tibia). Jetzt sitzt über der Tasche ein 45°-Spitzdach, gedruckt ohne Stütze. Der Schalter hält weiter über Haltestifte und seitliche Passung. Für rechtes und gespiegeltes Bein mit Schnitten geprüft.
- **Anschlusskammer hinter dem Mikroschalter (V9.7, 12.11.2026):** Marco hat den D2FC-F-7N gemessen: Pins 3,25 mm lang, Abstand 4,15 mm, mittig in der Dicke. Die Pins stießen auf den Taschenboden, nur der mittlere traf den 4 × 3-Kabelkanal. Jetzt liegt hinter der Tasche eine Kammer, 6 mm tief und 10,8 mm hoch, so breit wie die Tasche, mit 45°-Spitzdach. Platz für Pins, Lötstellen und Litzenbogen. Der Schalter liegt auf zwei Schultern von je 1,2 mm an den Enden, die Stößellage bleibt gleich. Mit Schnitten durch die Tibia-STL geprüft.
- **TPU-Fuß zu eng (13.11.2026):** Der erste Fuß mit slide_c 0,3 gleitet nicht. Marco misst innen ca. 20,2 × 28 statt 20,6 × 28,6 mm (schwer messbar, TPU gibt nach). Neues Makro `slarc_foot_fit_test_v1.py`: 8 kurze Viereck-Ringe mit dem Hülsenquerschnitt und der gestuften Rastlippe, slide_c 0,3–1,0 mm, Wert erhaben auf einer Lasche, alle auf einem Druck (`AKP_SLARC_Foot_Fit_Rings.3mf`). Ergebnis: Marco hat die Ringe getestet und 0,6 mm gewählt. slide_c ist jetzt 0,6 (Bein V9.8), der Fuß ist neu exportiert (17,45 cm³). Nachtrag: 0,6 sitzt zu straff. Auch der 1,0-Ring mit sichtbarem Spalt fällt nicht von allein, der Haftanteil ist bei allen Ringen gleich. Vermutung: Die Lippe ragt unabhängig vom Spiel 0,8 mm über die Tibia, die Nut ist 1,0 mm tief. Mit dem TPU-Übermaß von etwa 0,2–0,3 mm schleift die Lippe am Nutgrund.
- **Fußlippe kürzer, Spiel 0,7 (Bein V9.9, 13.11.2026):** Neuer Parameter lip_p = 0,5 (Überstand der Fußlippe), die Nut bleibt 1,0 tief. Die Tibia muss deshalb nicht neu gedruckt werden. slide_c ist jetzt 0,7. Die Passungsringe V1.1 haben ebenfalls Lippe 0,5 und Spiel 0,5–0,8, erkennbar am Punkt auf der Lasche. Damit lässt sich die Vermutung vor dem Fußdruck prüfen. Ergebnis Ringe V1.1 (Marco, 13.11.2026): 0,7 fällt von allein, 0,6 hängt schon etwas. Die Vermutung zur Lippe ist damit bestätigt, slide_c 0,7 bleibt. Offen: Probedruck des ganzen Fußes, weil die 30-mm-Hülse mehr Reibfläche hat als der 8-mm-Ring.
- **Fuß zweiteilig: PETG-Gleithülse + TPU-Überzug (14.11.2026):** Der Fuß V9.9 hatte zwei Probleme. Die Tibiaspitze schlägt am Innendach an, einer TPU-Brücke mit unregelmäßiger Höhe, und dann gleitet der Fuß nach dem Einrasten nicht mehr. Außerdem war die Kugelkuppe schlecht gedruckt. Entscheidung (Marco): Gleiten und Anschlag übernimmt eine starre PETG-Hülse, das TPU nur noch Griff und Dämpfung. Die Hülse wird mit der Stirnwand auf dem Bett gedruckt, die Anschlagfläche ist damit eben und ohne Brücke. Zwei Federzungen mit starren Haken greifen in die vorhandenen Tibia-Nuten, die Tibia bleibt also. Der Schaltpunkt ist über eine vorhandene Zylinderschraube M3x6 einstellbar. Sie ist direkt ins PETG der 8 mm dicken Stirnwand geschnitten, der Kopf liegt versenkt und nicht auf. Gewindeeinsatz und Madenschraube sind damit nicht nötig. Testmakro `slarc_foot_slider_test_v1.py` mit 3 Hülsen (Spiel 0,2/0,3/0,4 mm). Offen: Testergebnis, Überweg des D2FC-F-7N, danach den TPU-Überzug konstruieren und ins Bein-Makro übernehmen.
- **Gleithülse Test 1 (14.11.2026):** Marcos Testergebnis: Die Hülse mit 0,4 mm Spiel gleitet gut und rastet ein, mit 0,2 und 0,3 nicht. Eingerastet bleibt aber nur ein Weg von weniger als 0,2 mm, geplant waren etwa 1,2 mm. Die Schraube war nicht eingesetzt. Nominal ist die Reserve knapp: Nut 2,9 mm, Haken 1,5 mm. Mögliche Ursachen: Stützreste in der unteren Nut (in der ganzen Tibia liegt das Fußsegment 9 mm über dem Bett, darunter stehen Baumstützen), die durchhängende Rastfläche am Haken, die PETG-Maßabweichung. Außerdem hat Marcos Tibia noch die Schaltertasche von vor V9.7. Nächster Schritt, eine Änderung nach der anderen: Hülse V1.2 mit Spiel 0,4 und Innenlänge 29,6 / 30,0 / 30,4 mm. Dazu ein frisches Tibia-Endstück (`slarc_tibia_stub_test_v1.py`, Bein V9.10), gedruckt mit der Unterseite auf dem Bett, ohne Stützen.
- **Schaltertasche weiter (Bein V9.10, 14.11.2026):** Die Tasche kam beim Druck genau auf Schaltermaß heraus. Neuer Parameter sw_fit = 0,3 (vorher das allgemeine fit = 0,2) für Tasche, Spitzdach und Anschlusskammer. Nachgemessen im Endstück-STL: Tasche 6,4 × 13,4 mm.
- **Stößel D2FC-F-7N außermittig (14.11.2026, Marco gemessen):** Der Stößel ist 1,7 mm breit und liegt 3,8 bzw. 7,6 mm von den Gehäusekanten entfernt. Die Summe ergibt 13,1 statt 12,8 mm, das Maß ist schwer zu messen. Die Stößelmitte liegt damit etwa 1,9 mm außermittig entlang der Schalterlänge (Gelenkachse). Bein-Makro: sw_pw 1,7, sw_po 1,9. Stößelhöhe über dem Gehäuse 0,9 mm (sw_pl, vorher 1,0 angenommen). Die Stößelspitze bleibt damit bei 0,8 mm über der Tibia-Stirn, die Tasche wandert 0,1 mm Richtung Fuß. Festgelegte Einbaulage: Stößel zur Oberseite der Tibia (oben beim Druck). Die Gleithülse V1.2 hat ein Schraubloch bei +1,9 mm, die Kerbe außen zeigt zur Stößelseite. Der Stößel taucht ins Kernloch, die Schraubenspitze darin setzt den Schaltpunkt.
- **Gleithülse Test 2 (15.11.2026):** Die Schaltertasche mit Dach funktioniert, der Schalter lässt sich gut einsetzen. Auch die Hülse mit Innenlänge 30,4 mm klemmt. Entscheidung (Marco): keine Gleitpassung mehr. Stattdessen großes Spiel, Rückstellung durch Federn, Anschlag über Schrauben.
- **Fuß-Federhülse + Pyramidenstumpf (Bein V9.11, 15.11.2026):**
  - Tibia-Spitze: Zu den bisherigen 45°-Fasen auf den 28-mm-Seiten kommen Fasen auf den 20-mm-Seiten ab |z − zc| = 11 (tip_zc), oberhalb des Taschendachs bei 9,9.
  - Langlöcher auf beiden Seitenflächen: Mitte bei 96 mm ab Knick (pin_x), 2,5 mm tief, 4,5 × 3,4 mm, 45°-Decke.
  - Hülse aus PETG (`slarc_foot_spring_test_v1.py`):
    - 1,0 mm Spiel je Seite.
    - Vier Federzungen, 8 mm breit, Wurzel oben, mit 45°-Nocken auf den vier Fasen. Sie stellen zurück und zentrieren. Vorspannung in Ruhe 0,3 mm, am Anschlag 1,8 mm.
    - Zwei Zylinderschrauben M3x10 in Einschmelzbuchsen (Augen auf den 28-mm-Seiten) laufen in den Langlöchern: Verliersicherung und Anschlag, Weg 1,5 mm (pin_trav). Am Anschlag bleibt der Boden 0,5 mm vor der Stirn.
    - Schaltschraube M3x6 bei +1,9 mm.
  - Montage am Modell geprüft: In Ruhe und am Anschlag berühren sich Hülse und Tibia nur an den Nocken, die Stifte liegen jeweils am Langlochende an.
  - Federkraft nur grob überschlagen (Ruhe etwa 0,5 N, Anschlag etwa 3 N bei 0,8 mm Zungendicke), deshalb zwei Varianten: 0,8 und 1,0 mm.
  - Die Druckstege unter den Zungen werden nach dem Druck abgeknipst.
  - Test (16.–22.11.2026): Die Vierfachfeder funktioniert mit beiden Zungendicken. 1,0 mm schaltet auf der Waage bei etwa 400 g, knapp ein Drittel der Standlast je Bein (rund 1,27 kg). Der Schalter schaltet sauber, beim Schließen prellt er 0,5–1 ms, beim Öffnen höchstens 0,1 ms. Entprellen mit 5–10 ms reicht deshalb sicher.
  - Die Hülse kippelt um die Stiftachse: Beide Stifte liegen auf einer Achse, dagegen halten nur die Federzungen der kurzen Seiten. Papier im Spalt (etwa 0,4 mm) half deutlich. Hülse V1.1: je zwei Gleitnasen auf den kurzen Seiten neben der Zunge, 6–11 mm über dem Hülsenboden. Dort ist der Hebel zur Stiftachse am größten (etwa 20 mm), an der Öffnung wären es nur etwa 5 mm, und dort liegt außerdem die alte Nut. Luft 0,3 bzw. 0,5 mm, Zungen 1,0 mm.
  - Oberflächen der Gleitkontakte (22.11.2026, Marco): Die Nockenflanken der Hülse und die Fasen oben und unten an der Tibia-Spitze sind beim Druck 45°-Treppen mit Stufenkanten quer zur Gleitrichtung. Die seitlichen Fasen stehen beim Tibia-Druck senkrecht und sind glatt. Festgelegt: Die Hülse wird mit 0,1-mm-Schichten gedruckt (Stückliste `layer_height=0.1`, Cura V1.10, erste Schicht bleibt 0,2). Die Tibia bleibt bei 0,2 mm, ihre Fasen oben und unten an der Spitze werden nach dem Druck in Gleitrichtung glatt geschliffen (400er). Dazu optional PTFE-Trockenschmierstoff.
  - Offen: Test auf dem neuen Endstück, danach den TPU-Überzug konstruieren und alten Fuß, Nuten und Foot_TPU im Bein-Makro ersetzen. Kaufteile (Buchsen, Schrauben) erst danach in die Stückliste.
- **TPU-Druckqualität Kugelkuppe (14.11.2026):** Der erste Fuß (Cura V1.6) war sauber, der zweite (V1.8) hatte Fäden und Löcher an der Kuppe. Im Projekt unterschieden sich nur Beschleunigung, Ruck und Fahrt (3000/5000 → 500/1000 mm/s², Ruck 20/30 → 5/8, Fahrt 120 → 80). Cura V1.9: Fahrt wieder 120 mm/s, Fahrbeschleunigung 1000 und Ruck 8 bleiben. Dazu Brim 5 mm am Fuß. Nicht getrennt geprüft, welche der beiden Maßnahmen wirkt.
- **Gabelmontage:** Die obere Wange (ohne Bund) kommt auf das Servohorn. Die untere Wange mit dem 1-mm-Distanzbund kommt auf die Rückseitenscheibe (passive Lagerung), Bund zum Servo.

## 3. Baseplates (V2.7)

- Obere Platte: Pi 5 + Hailo-8 (x 115), Waveshare General Driver (x 42,5), Stereo-Kamerahalter vorn (Front x 182). Untere Platte: Akku-Fach, BMS, 8-fach-Relais quer.
- Coxa-Servos zwischen den Platten, Freischnitte ±95°. Platten zweiteilig (Teilung x = −40); hinterer Teil der oberen Platte kopfüber gedruckt → dort nur Bohrungen.
- **DC-DC 12 → 5 V / 5 A (Fulree)** oben hinten bei (−115, −35).
- **Modulplätze** (2× M3, Abstand 42 mm): MCP bei (−115, +35) → Hub-Platine B auf gedrucktem Träger (Eckbohrungen der 5×7 messen); Reserve bei (−115, 0).
- Säulen: an 6 Säulen M3×50 in Gewindeeinsätze der Panzersäulen; bei x = −40 M3×45 + Mutter.
- **Akku (ZEEE 3S 9000 mAh, 100C, 99,9 Wh):** Kabelabgänge seitlich an der Stirnseite (~38 mm auseinander), Stirnseite nach hinten. Tasche 2 mm, Schienen, Anschlag vorn, obere Platte 4,1 mm darüber, 2 Klettgurte, Ausbau nach hinten über 4-mm-Rampe.
- **Akkustecker-Halter (V2.6, verlegt V2.13):** linke Seite bei x −140, Stecköffnungen nach außen, 8 mm hinter der Plattenkante (vorher hinten links). Die Akku-Kabel kommen von außen in die Öffnungen. Deans reicht, der Balancer (~45 mm) braucht eine Verlängerung. Deans (Stifte Robot-Seite) + Balancer-Adapter zum BMS. Daly: erst B−, dann Balancer.
- **Akku-Riegel (V2.7):** ein gedruckter Bajonett-Stift Ø8 mittig (x −171, y 0), von unten bis in die obere Platte, keine Aufbauten auf der unteren Platte. Hochdrücken, 90° drehen (Rille quer = zu). Moosgummi unter dem Kopf. Kein Zukaufteil.
- **Relaismodul und Power-Platine gemessen (V2.15, 08.11.2026):** Das Relaismodul ist 134 × 52 mm groß, Löcher Ø3. Das Lochbild ist laut Herstellerzeichnung leicht trapezförmig, 128,32/128,93 × 46,52/46,62. Im Makro steht jetzt der Mittelwert 128,63 × 46,57 statt 132,2 × 50,8 aus dem STEP. Bei der Power-Platine C (½ 5×7) liegen die Löcher an der langen Kante, 46 mm Abstand. Bisher waren sie fälschlich an der kurzen Kante modelliert. Treiber und Bein-Platine A passen.
- **Servo-Wiege (V2.13, 02.11.2026):** Marco beim Prüfstand-Deckel: Bisher hielten nur die 0,9-mm-Tasche oben und die vier 2x5-Blechschrauben im Servogehäuse das Stall-Moment um die Coxa-Achse (2,94 Nm). Jetzt auf der unteren Platte je eine Wiege: Seitenwangen 5 mm und hinterer Anschlag 4 mm, 0,2 mm Spiel, bis z −4. Die volle Gehäusebreite ±12,4 liegt nur zwischen z −27 und −2 an (aus ST3215.step). Bei Stall drückt das Gehäuse auf eine Wange, etwa 110 N mit Hebel ~27 mm. Biegespannung am Wangenfuß ~22 MPa bei voller Stall-Last. Für PETG quer zu den Schichten ist das knapp, aber im Normalbetrieb deutlich weniger. Die Wangen enden vorn am Freischnitt der Gabel. Bein-Platinen FR/FL dafür nach y ∓21,5. Untere Platte vorn +42 cm³. Für RR/RL wurden Taster und Akkustecker-Halter an die Seiten verlegt (x −140), jetzt haben alle sechs Coxas eine Wiege. Ausgleich: Fenster in der oberen Platte unter Pi und Treiber (−13,5 cm³). Netto +49 cm³, etwa +53 g. Keine Löcher unter dem Akku und unter dem Relaismodul, weil die Bauchseite Bodenkontakt hat (LiPo bzw. offene 12-V-Lötstellen).

---

## 4. Kamerahalter (V1.5.2)

- 2× IMX296 mit M12 2,8 mm, Baseline 65 mm (Trigger-Platine 20 × 22 mm dazwischen). Mindestdistanz ≈ 12 cm.
- **ICM20948** oben mittig, 2 Kernlöcher M2,5 im Abstand 13,6 mm; Bunde hinter der Front, mit Steg bis zur Frontfläche → stehen beim Druck auf dem Bett.
- **V1.5:** obere Rahmenecken R6, Laschenenden halbrund, Kehlen R2,5 (min. Wand 1,76 mm).
- **Objektiv ZH3019-14** als Kontrollkörper (Spitze bei x 199,7). Korrektur 08.11.2026: Verbaut ist ein Richer-R 2,8 mm, kein ZH3019-14. Länge und Bildwinkel des Richer-R sind nicht gemessen; Kontrollkörper im Makro und die Sturzprüfung gelten erst nach der Messung. Sturzprüfung: mit Beinen in Stehpose treffen die Objektive bei keiner ebenen Anprallrichtung zuerst; Restrisiko nur bei schmalen Hindernissen zwischen den Vorderbeinen. Kein Schutzbügel.
- Druck PETG: Front aufs Bett, 0,2 mm, 235/80 °C, 4 Wände, keine Stützen. Gegen hochziehende Ecken: Brim 6–8 mm, Lüfter erst ab Schicht 4 und max. 30–40 %, Bett 85 °C.

---

## 5. Rückenpanzer (V1.2)

- Käferform, Satteldach 40° mit Firstkamm, Wabengitter; ~170 g, Wand 2,4 mm, **PETG**.
- Selbstaufrichten muss über eine Beinbewegung kommen (noch zu entwickeln).
- **V1.2 (02.11.2026):** Marco hat Stellen gefunden, an denen der Drucker ins Leere drucken müsste. Per Schichtanalyse der STL bestätigt: 0,2-mm-Schichten, Überhang bis 50°, Stege unter 0,84 mm zählen nicht. Ursachen und Lösung:
  - Seitenrauten, die die Kabeldurchlässe bei x −95 und 30 anschnitten, ließen dünne Stege stehen. Jetzt mindestens 4 mm Abstand (`notch_gap`).
  - Dachwaben in der hinteren Kuppel (x < ca. −135): Dort fällt das Dach auch in X, die Wabenspitze zeigt nicht mehr bergauf, und die Decke der Wabe hängt frei. Dort jetzt keine Waben mehr (`hex_slope`).
  - Ergebnis: Ohne Stützen druckbar, übrig sind nur die Decken der M3-Querbohrungen im Teilungsspant (Ø3,4, kurze Brücke). Masse +6,6 cm³, etwa +7 g.

---

## 6. Elektronik – Entscheidungen

- **Fußkontakte über MCP23017-E-Modul** (Breakout, ~7,30 €, billiger als der DIP-Chip) auf dem Hub, I²C des ESP32 (IO32/33), Adresse 0x20, 10-kΩ-Pull-ups nach 3,3 V, ITA → **IO34**. Zuordnung: PA0 RR, PA1 RL, PA2 MR, PA3 ML, PA4 FR, PA5 FL. Bank B frei. Fußschalter: NO ist der mittlere Pin (Marco, 18.11.2026), verdrahtet werden COM und NO. Kontakt-LEDs (14.11.2026): je Fuß LED + 1 kΩ von 3,3 V nach PAx parallel zum Pull-up, nicht in Reihe zum Schalter (sonst PAx bei Kontakt auf ~1,8 V, über der Low-Schwelle 0,66 V). Platz im Hub-Layout und Sichtbarkeit offen.
- **LEDs:** WS2812 an **IO4**, 5 V vom Treiber (bis ~10 LEDs) oder DC-DC.
- **GPIOs am Treiber:** IO16 (K1, Open-Drain), IO27 (K2…K7), IO34 (ITA), IO4 (LEDs). Frei: IO35 (nur Eingang), IO5 (Strapping).
- **Puffer SN74LVC1G125 ist bereits auf dem Treiberboard** → H5/H6 am selben Bustreiber.
- **IMU:** Balance auf dem ESP32 mit QMI8658C. ICM20948 für SLAM/VIO auf dem Pi (I²C1, INT → GPIO24), Zeitbezug über Trigger-Rückführung (GPIO23).
- **Magnetometer:** nur im Stillstand als schwache Stütze.
- Firmware ESP32 noch nicht im Repo. `config.h`: Gelenkgrenzen, `JOINT_DIR = −1` für gespiegelte Servos, Fußkontakt-Zuordnung, Relais aktiv-low, IO16 Open-Drain.

### 6a. Verkabelung (Plan in `Documentation/Wiring`, PR #20)

- **Energiepfad:** Akku + → F1 30 A → Power-Board (Platine C, 2 Sammelschienen 1,5 mm² Cu: 12 V, GND). Akku − → BMS B−, P− → GND. AWG14 (oder 3× AWG20) für den Hauptpfad.
- **Ein Relais je Bein (Marcos Einwand):** Relaismodul 8× SRD-05VDC-SL-C (10 A). K1 = 12 V → DC-DC (Pi), **K2…K7 = je ein Bein** (FR MR RR FL ML RL), K8 frei. Ein Bein max. 8,1 A < 10 A; eine Seite (~15 A Spitze) wäre für ein Relais zu viel. Bein-Relais nur bei abgeschaltetem Drehmoment schalten.
- **Relais-Ansteuerung:** Jumper JD-VCC–VCC gezogen: VCC (Optokoppler) 3,3 V, JD-VCC (Spulen) 5 V vom Treiber → Eingänge direkt an 3,3-V-Logik, keine Dioden. IO16 (Open-Drain) → IN1; Pi hält K1 über GPIO26 → 4,7 kΩ → BC547 (direkt ginge nicht: ein ausgeschalteter Pi zöge IN1 herunter). IO27 → IN2…IN7 gemeinsam (~12 mA). Später möglich: Beine einzeln über MCP PB0–5. Relais-Adapter = Platine D.
- **Servo-Strom sternförmig:** je Bein 12 V von Kx NO und GND vom Power-Board (je 1× AWG20) zur Bein-Platine (Platine A, ½ 3×7 cm, 470 µF), dort Servos einzeln.
- **Daten:** H5 → nur DATA + GND → Hub (Platine B) → Datenstern zu 6 Beinen, Signalkabel XH3 GND · DATA · SW.
- **AWG20 passt nicht in XH-/Dupont-Crimps** → gesteckte Signalleitungen AWG24, AWG20 nur gelötet/Strom.
- **Pi 5 V:** je Pol 2× AWG20; bei GPIO-Speisung `PSU_MAX_CURRENT=5000`.
- **Ablauf:** Akku stecken → ESP32 läuft → K1 (Pi bootet) → Pi hält K1 → K2…K7 (Beine) → Drehmoment ein. Akku nach Betrieb abziehen.
- **Inbetriebnahme:** Servo-IDs vorher einzeln vergeben (alle neu = ID 1). Pinfolge Servokabel, H5-DATA-Pin, Relais-Eingangsleiste vor dem Löten messen.

---

## 7. Masse und Lasten

- **Gesamtmasse laut CAD ≈ 3,79 kg**. Rumpf 2,26 kg; je Bein: Coxa-Link 77 g, Femur 102 g, Tibia 58 g, Fuß 17 g.
- **`G_RADIUS` = 0,18 m:** Femur-Last im Tripod −26 %.
- Stehpose bei 0,18 (Servowinkel): FR 0,3/−24,9/90,7 · FL −0,5/−24,4/90,5 · MR 0,8/−21,6/89,3 · ML −0,9/−20,6/89,0 · RR 0,6/−17,8/87,8 · RL −0,3/−17,3/87,5. FreeCAD: q_femur −21, q_tibia 89.

**Tripod auf der Ebene, Femur in der Standphase (`vx` 0,4):**
| G_RADIUS | Femur Median | Femur Mittel | an Stall-Grenze | längste Phase |
|---|---|---|---|---|
| 0,229 | 1,00 Nm | 1,03 Nm | 8,5 % | 25 ms |
| 0,20 | 0,81 Nm | 0,84 Nm | 6,4 % | 17 ms |
| **0,18** | **0,72 Nm** | **0,76 Nm** | **6,0 %** | **17 ms** |
| 0,16 | 0,73 Nm | 0,74 Nm | 5,0 % | 17 ms |

---

## 8. Simulation V10.17

- Geometrie aus dem CAD (`LEG_*`): Coxa 0,060; Femurachse 0,017025 m unter Coxa; Femur 0,150; Ersatz-Tibia 0,1592 m / 29,07°; Fußkugel r 0,016.
- CAD-URDF mit Meshes, Massen, Trägheiten; Fallback Primitiv-URDF.
- Gelenkgrenzen in der IK per Bisektion, Zähler `lim_hits`.
- Klettern bleibt an der Stufenkante hängen – Kletterparameter neu optimieren.
- Headless-Sim in Claude-Sitzungen möglich (PyBullet aus conda-forge).

---

## 9. Perzeption (unverändert)

- FusedHexapodModel V5.0, 3 HEFs, **1+3+1 Kontexte, 16,5 FPS**.
- INT8-Check: EPE FP32 1,134 px / INT8 1,121 px.
- Schwäche Himmel → Nachtraining mit echten SLARC-Bildern.

### 9b. Wiedererkennen von Objekten und Personen (08.11.2026, fest)

Reihenfolge (Marco, Perzeptions-Chat):
1. **Objekt + Ort im Gedächtnis:** Klasse, letzte Position (SLAM), Raum und Kontext. Das ist die Basis, wie bei Tieren.
2. **Veränderungen erkennen:** neu, fehlt, umgestellt. „Verschoben“ nur bei unverwechselbaren Objekten (keine ähnlichen derselben Klasse im Gedächtnis) und nach Gegenprobe am alten Ort: Steht dort noch das alte Objekt, ist das neue ein zweites. Aussagen mit abgestufter Sicherheit.
3. **Gesichter über einen Ausschnitt aus dem Rohbild:** Die volle Auflösung 1440 × 1080 liegt je Frame im Shared Memory (`cam0_buffer`/`cam1_buffer`, unrektifiziert); verkleinert wird erst im Shader. Personen-Box aus dem 640er-Bild ins Rohbild zurückrechnen (Rektifikation rückwärts für die Ecken), Kopf ausschneiden, kleines Gesichtsmodell (z. B. MobileFaceNet) auf der Pi-CPU, nur bei Bedarf. Gesicht in 2 m: ~29 px im 640er-Bild, ~65 px im Rohbild. Setzt Kalibrierung voraus.
4. **Embedding-Head auf dem Hailo** nur, wenn 1–3 im Betrieb nicht reichen. Dann zusammen mit dem Klassen-Refinement (beides ändert nur die Detection-HEF) und mit echten SLARC-Bildern.

Begründung (Erwartung, Messung offen):
- Die Merkmalskarten s16/s32 trennen Klassen, nicht Einzelstücke. Eine Tasse in 1 m ist ~36 px groß, das sind ~2 × 2 Zellen in s16. Muster gehen verloren.
- Die Kameras sind monochrom (wegen Stereo). Farbe fehlt für jedes Verfahren; Unterschiede nur über Helligkeit, Textur und Form.
- Personen sind über s16-Merkmale nur innerhalb einer Sitzung unterscheidbar (Kleidung), nicht dauerhaft.
- Vergleich Katze: geringe Sehschärfe, kaum Farbe, erkennt Menschen vor allem an Geruch und Stimme, bemerkt Veränderungen im Revier sehr gut. Punkte 1 und 2 erreichen dieses Niveau.

Messung (offen): ~5 Gegenstände (darunter zwei ähnliche Tassen) und zwei Personen, je 5–10 Blickwinkel und Abstände; Kosinus-Ähnlichkeit gleich/anders für s8, s16, s32 (ROI-Pooling, auch räumlich 2 × 2) und Rohbild-Ausschnitt mit vortrainiertem kleinen Netz.

### 9a. High-Level-Brain (07.11.2026, Konzept in `Documentation/Brain_Konzept.md`)

- SLARC folgt Bedürfnissen (Energie, Neugier, Nützlichkeit, Gesellschaft, Sicherheit) statt klarer Aufträge. Grund: Aufträge wie "laufe nach Norden" sind im Prinzip eine Sprachfernsteuerung.
- Bedürfnisse und Sicherheitsgrenzen laufen als Code auf dem Pi. Das LLM wählt nur bei Ereignissen ein Ziel aus einem vom Code erzeugten Menü. Grund: Ein 4B-Modell wägt Zahlen nicht zuverlässig ab.
- Akku knapp → Rückkehr zum Ausgangspunkt. Die Schwelle berücksichtigt den Rückweg.
- Denk-Zustand: Während das LLM rechnet, pausieren Perzeption und Motion auf dem Pi. Der ESP32 hält Reflexe aktiv und zeigt eine Denk-Pose.
- Pi 5 hat 8 GB RAM. Modell vorerst Qwen3-4B-Instruct-2507 Q4_K_M über llama.cpp. Qwen3.5-4B/2B und Gemma 4 E2B/E4B werden mit einer eigenen Testsuite auf dem Pi verglichen.
- Erste Umsetzung in `src_dev/ai/brain/` (V0.1): Bedürfnismodell, Sicherheits-Veto, Menü, Arbiter, Prompt mit GBNF, Testsuite.
- Erster Modelltest (07.11.2026, Qwen3-4B Q4, PC/GPU): Als Entscheider schlechter als der Code (36/45 gegen 42/45), Regel "Energie hoch" 0/3 eingehalten. Daher (fest): Handlungswahl beim Code, LLM nur für knappe Fälle und semantische Aufgaben (Chat deuten, Objekte einschätzen, Suchorte, Tagebuch). Energie ab "hoch" ist jetzt eine Regel. Details: `Brain_Konzept.md`, Abschnitt 15.
- Modellvergleich (07.11.2026): Qwen3-4B-2507 und Qwen3.5-4B gleichauf (104/111), Gemma 4 E4B 96/111 bei doppelter Größe. Qwen3.5 und Gemma meldeten den Herd nicht. Vorläufig bleibt Qwen3-4B-2507. Gefahren meldet seitdem immer der Code.
- Pi-Messung (08.11.2026, `Brain_Konzept.md` Abschnitt 17): llama-server ohne BLAS (kein Unterschied) und mit `--cache-ram 0` (Standard 8 GiB füllte den Swap). mmproj Q8_0 statt F16 (gleich genau, Bild-Encoder halb so lang). Qwen3.5-4B: Bildfrage 320 px ~10 s, Zielwahl mit Cache 12 s, nach Aufgabenwechsel 70 s (Q4_0: 53 s). Qwen3.5-2B ist 2,5-mal schneller, aber für Bilder unbrauchbar (Precision 0,37). Offen: Q4_0-Qualität, 2B für Text, Cache je Aufgabe.
- Slot je Aufgabe (08.11.2026): llama-server `-np 4 -c 12288`, `ServerBrain(n_slots=4)`. Aufgabenwechsel auf dem Pi von 23–72 s auf 9–12 s (= Zeit mit Cache), Preis ~1 GB RAM (frei 3,9 → 2,9 GB ohne Perzeption/Motion). Rest der Denkpause ist die Erzeugung (~3 tok/s); nächster Hebel kürzere Ausgabe.
- Start auf dem Pi (30.11.2026): `src_dev/launch_all.py` V2.6 bildet Pfade relativ zur eigenen Datei (Ordner heißt auf dem Pi `SLARC`), sucht den venv-Ordner und startet zusätzlich `llm` (llama-server über `utilities/llm_server.sh`, oom_score_adj +800: bei Speichermangel geht er zuerst) und `brain` (`src_dev/ai/brain_main.py`, Platzhalter: wartet auf den Server und wärmt die vier Slots vor). Eigene venvs kosten keinen RAM; RAM kosten laufende Prozesse und ihre Importe (Vision startet drei Kindprozesse mit spawn, je eigener Interpreter mit picamera2/OpenCV). Gemessen ist der Gesamtbedarf noch nicht. Desktop ein/aus: `utilities/desktop.sh`.
- Speicher auf dem Pi gemessen (01.12.2026, Marco): `launch_all.py` mit llm, brain, vision und Platzhaltern, dazu zwei Prozesse mit den Importen der Kamera-Prozesse (picamera2, cv2, numpy; ohne Kamera) und der Hailo-Benchmark mit allen drei HEFs (V5.2, Zufallsdaten). Desktop lief. PSS je Prozess: llama-server 6,1 GB, davon 3,5 GB eigener Speicher (RssAnon) und 2,6 GB eingeblendete Modelldatei (RssFile, Seitencache, freigebbar); Hailo-Benchmark 80 MB; Vision-Hauptprozess 21 MB und Nachverarbeitung 61 MB; Kamera-Importe je 21 MB; Brain 13 MB; Platzhalter je ~2 MB. Python zusammen ~260 MB. `free`: 4,26 GB belegt, 3,8 GB verfügbar, Swap 0,53 GB (vorher 0,07). Folgerung: Alles außer SLAM braucht ~4,7 GB, gut 3 GB bleiben für SLAM, echte Kamerapuffer und Reserve. Zusätzliche Prozesse kosten kaum Speicher (geteilte Bibliotheken), die Aufteilung richtet sich nach den vier Kernen. Offen: (a) Der Kernel lagert Teile des Servers aus, obwohl genug frei ist – Test mit `vm.swappiness=10`. (b) Ob der Server die Modelldatei nach dem Umpacken noch liest – Test mit `drop_caches` und Chat-Anfrage. Der Hailo-Benchmark belegt allein 58 % eines Kerns, siehe offener Punkt 15. Ohne `posix_ipc` im System-Python startet sich `launch_all.py` (V2.7) selbst mit der venv `slarc_base` neu; venvs liegen im Projektordner (`setup_venvs.sh` V2.1, Alias `slarc-start`).
- Unbekannte Dinge (11.11.2026): nie antasten; „Was ist das?“ mit zwei Blicken ans VLM, bei Widerspruch Rückfrage an den Menschen, „nichts“ verwirft Fehlalarme; benannte Dinge sind suchbar. Blackboard `BB 0.2`. Die YOLO-Klasse „unbekannt“ sind die übrigen 40 COCO-Klassen, keine allgemeine Objekthaftigkeit (Messung mit LVIS offen, Perzeption). Details `Brain_Konzept.md` 18.1.
- Blackboard-Formate festgelegt (11.11.2026, `BB 0.1`, `src_dev/ai/brain/blackboard.py`): Pose, Belegungskarte 10 cm (ROS-Konvention nach außen) mit Bereichsnamen, Detektionen in Weltkoordinaten, Objekt-Tracks mit Zustand da/fehlt und verschoben, Personen, Grenzen, Bereiche, Navigationszustand, Roboterzustand. Das Brain liest nur über `to_observation()`. A* für die Wohnung nach `Pathfinder_V4` in `brain/nav/astar.py` (ohne matplotlib/scipy). Details `Brain_Konzept.md` Abschnitt 18.
- Brain-LLM festgelegt (08.11.2026): Qwen3.5-4B Q4_K_M + mmproj Q8_0, llama-server ohne BLAS, `-np 4 -c 8192 -fa on -ctk q8_0 -ctv q8_0 -ub 256 --cache-ram 0`, ~4,2 GB. KV q8_0 auf dem PC gleich gut (10 Wiederholungen). Bei wechselndem Inhalt rechnet der Server nur den geänderten Teil (Zielwahl 132–144 Tokens, 19 s; Chat ~9–10 s). Details `Brain_Konzept.md` Abschnitt 17.
- Interaktion zunächst ohne Audio: Web-Chat, Handy-Meldungen, Körpersprache, LEDs, Antippen als Lob. Audio später über USB, weil I²S mit dem Kameratrigger an GPIO18 kollidiert.

---

## 10. Offene Punkte

1. Kletterparameter mit V10.17 neu optimieren, dann grafisch prüfen.
2. Aufricht-Bewegung aus der Rückenlage entwickeln.
3. Firmware: Gelenkgrenzen, Drehrichtungen, Fußkontakte, Relais-Sequenz, WS2812.
4. Träger für den Hub am Modulplatz MCP – Eckbohrungen der 5×7-Platine messen.
5. Lage von Bein-Platinen, Power-Board und Relais-Adapter im CAD prüfen, Halter vorsehen.
6. Echte Massen wiegen → URDF/Stückliste.
7. Testdrucke: Kamerahalter V1.5.x, dann Bein und Panzer.
8. Steckermaße und echte Akkulänge messen → `conn`/`lat`.
9. ~~PR #20 (Verkabelung) mergen.~~ Erledigt, gemergt am 25.10.2026.
10. Sprache der Doku (notiert 01.11.2026): Im Moment sind Doku, Kommentare und Stückliste gemischt Deutsch/Englisch. In der finalen Version soll die ganze Doku auf Englisch sein (inkl. Stückliste und Code-Kommentare). Bis dahin gilt die Regel aus `CLAUDE.md` (Deutsch, `README.md` Englisch).
11. Akku-Kabel zum Steckerhalter (linke Seite, x −140), gemessen 02.11.2026: Deans reicht, Balancer nur ~45 mm → Verlängerung JST-XH 4-pol. (3S) 1:1, bleibt am Akku. Mit Schrumpfschlauch oder Klebeband sichern.
12. Brain/Perzeption (07.11.2026): Detektion V5.0 kennt keine Türen, Fenster und Dosen (nur Flasche/Tasse); Meilenstein Dose braucht eine neue Klasse. Idee zum Prüfen: Qwen3.5-4B mit Bildeingabe (mmproj) für seltene Fragen wie „Fenster offen?“. Gemessen 08.11.2026: auf dem Pi ~10 s je Frage bei 320 px (Q8-mmproj), F1 0,78; als seltene Rückfrage nutzbar. Details: `Brain_Konzept.md`, Abschnitt 13.
13. Brain/Perzeption (08.11.2026): Objekte wiedererkennen. Brain gleicht über Klasse + Raum + Position ab (sofort möglich); für Aussehen braucht es ein Embedding je Detektion, falls CLIP-artig als weiterer Head auf dem Hailo (Perzeptions-Chat). Details: `Brain_Konzept.md`, Abschnitt 13, Punkt 13. Festgelegte Reihenfolge (08.11.2026): Abschnitt 9b; Embedding-Head zurückgestellt.
14. Perzeption (16.11.2026): Zeitliche Fusion der Stereo-Tiefe. Heute rechnet das Modell jedes Paar einzeln. Nutzen über die Zeit: weniger Flackern und Rauschen, Lücken bei Verdeckung und schwacher Textur füllen; systematische Fehler (Himmel) behebt das nicht. Stufen: (1) außerhalb des Netzes – vorige Tiefe mit Eigenbewegung (IMU, Beinodometrie, später VIO) ins aktuelle Bild verschieben (Shader-Pass in der bestehenden OpenGL-Pipeline) und gewichtet mitteln, bzw. direkt in die Höhen-/Voxelkarte für die Fußpunktplanung fusionieren; kein Training, keine HEF-Änderung. (2) verschobene Disparität (1/4 Auflösung) + Gültigkeitsmaske als zusätzlicher Eingang der Geometry-HEF, kleiner Fusionsblock im Stereo-Head; Training auf TartanAir-Sequenzen (Posen vorhanden), Prior zufällig weglassen/verrauschen; nur Geometry-HEF neu, ob ein Kontext dazukommt, zeigt der Compile (Erwartung: nein). (3) rekurrente Architektur über Frames – für den Hailo zu aufwendig, nicht verfolgen. Voraussetzungen: Zeitstempel aus `ts_shm` an die AI weitergeben (fehlt heute), Eigenbewegung. Reihenfolge: erst (1) bauen und das zeitliche Flackern mit echten Kamerabildern messen, dann über (2) entscheiden; (2) zusammen mit dem Nachtraining auf echten SLARC-Bildern.
15. Perzeption (01.12.2026): Unnötige Umwandlung zwischen den HEFs. Heute gehen die Merkmalskarten den Weg NPU → CPU (UINT8 → FLOAT32, HailoRT `PostInferElement`) → CPU (FLOAT32 → UINT8 beim Eingang der nächsten HEF) → NPU. Ein Ausgang der Backbone hat 1,2 MB je Frame (hailort.log). Der Hailo-Benchmark mit 3 HEFs belegt so 58 % eines Kerns ohne Kamera, Dekodieren und Tiefe (Vermutung: überwiegend diese Umwandlung, nicht getrennt gemessen). Ziel: Merkmalskarten als UINT8 durchreichen (`FormatType.UINT8` an Ausgang und Eingang), wenn die Quantisierungsparameter von Ausgang und Eingang gleich sind; sonst beim Compile angleichen oder die Grenze zwischen den HEFs verschieben. Nur das Endergebnis (Tiefe, Detektionen) wird in FLOAT32 umgewandelt. Gewinn messen: CPU-Last des Benchmarks vorher/nachher. Perzeptions-Chat. Geprüft 01.12.2026 (Perzeptions-Chat, `benchmark_hailo_V5.py` + `hefs/hailort.log` vom 29.05.2026): bestätigt, an allen Grenzen (Backbone-Ausgänge FLOAT32, Geometry-/Detection-Eingänge FLOAT32, Normalen Geometry → Detection ebenfalls), je Frame ~4,1 MB UINT8 = ~16,6 MB float32. Die Quantisierungsparameter sind **nicht** gleich (z. B. conv7: Ausgang −41,6…33,1, Eingang Geometry −41,5…62,3, Eingang Detection −41,5…32,5), direktes Durchreichen wäre falsch. Entscheidung (Marco): Variante 1 – UINT8 an allen Grenzen, je Verbindung eine Tabelle UINT8 → UINT8 (256 Einträge aus `quant_info`, `cv2.LUT`), kein neuer Compile; Endausgaben bleiben FLOAT32. Nebenbefunde: Wo der Eingangsbereich enger ist, wird schon heute abgeschnitten (Normalen −2,0…3,0 → −2,0…1,8, Normalen-Komponenten sollten aber ≤ 1 sein); V5 baut `activate` + `InferVStreams` je Frame und HEF neu auf, das steckt in den 16,5 FPS. Testskript `src_dev/ai/hefs/benchmark_hailo_V6.py`: Matrix FLOAT32/UINT8 × activate/Scheduler, Zeiten je Schritt, CPU-Last, Ergebnisvergleich in LSB gegen V5 (lokal mit HailoRT-Stub geprüft: Routing wie V5, 0 LSB). Gemessen 06.12.2026 (Pi 5, V5.2-HEFs, echtes Bildpaar `l.png`/`r.png`, 100 Frames, Median): float:activate (= V5) 57,9 ms / 17,3 FPS / CPU 77 % eines Kerns; uint8:activate 52,8 ms / 18,9 FPS / 54 %; uint8:scheduler 53,9 ms / 18,6 FPS / 39 %; float:scheduler 56,6 ms / 17,7 FPS / 60 %. Gewinn vor allem beim Quantisieren der Eingänge: Geometry 24,7 → 19,6 ms, Detection 9,6 → 8,0 ms; Backbone fast unverändert (23,7 → 23,0); LUT kostet 2,0 ms + 0,2 ms Normalen. Schnittstelle und Scheduler senken die CPU-Last jeweils um etwa 20 Prozentpunkte, zusammen 77 → 39 %. Ergebnis: Geometry-Ausgaben (Disparität, Normalen) bitgleich; Detection-Ausgänge weichen um 1–2 LSB ab (concat8 2,6 %, concat9 0,7 %, concat10 1,5 % der Werte). Vermutung: andere Rundung/Rechengenauigkeit in HailoRT (float32) als in der LUT (float64, rint) an Codes nahe .5 – nicht geprüft. Vorschlag Perzeptions-Chat: uint8:scheduler übernehmen (CPU ist auf dem Pi knapper als 1 ms Latenz); vorher Abweichung auf Ebene der Detektionen nach Dekodierung und NMS prüfen. Geprüft 06.12.2026 (`benchmark_hailo_V6.py` V6.2, Pi, 8 TartanAir-Paare + 8 COCO-Bilder aus `src_dev/ai/test_images`): Ursache bestätigt – HailoRT rechnet in float32 mit Rundung zur nächsten Zahl (halbe zur geraden). Die LUT in float32 (`f32`) ist **bitgleich** mit dem FLOAT32-Weg (0 LSB, 2816/2816 Detektionen gleich); die bisherige float64-LUT wich um bis zu 3 LSB ab (4 von 2816 Detektionen anders). Andere Rundungen (aufrunden ab .5, Abschneiden) sind deutlich schlechter. Zeiten bestätigt: 58,0 → 54,1 ms, CPU 77 → 41 %. **Entscheidung (06.12.2026): uint8:scheduler mit LUT `f32` ist der Standard** für den Perzeptions-Prozess (`benchmark_hailo_V6.py` V6.3: Standard `f32`). Auffällig, noch offen: Die Dekodierung (Formel aus der Trainings-Visualisierung) liefert nach NMS bei Score > 0,30 oft 100–350 Detektionen je Bild, auch auf TartanAir. Für den Vergleich egal (gleiche Dekodierung auf beiden Seiten), vor dem Einsatz im Perzeptions-Prozess aber gegen die PyTorch/ONNX-Ausgabe prüfen (Kanalreihenfolge, Dekodierung, Schwelle). Nachtrag 06.12.2026: (a) Die 100–350 Detektionen kamen daher, dass auch die Segmentierung (120×160×6) als Detektion dekodiert wurde; behoben (`det_decode.py`, nur Köpfe mit 46 Kanälen), danach 0–55 je Bild. (b) **Routing-Fehler in `benchmark_hailo_V5.py` und V6 bis 6.4:** Laut HN des Compilers (`original_names`, in allen Varianten V4.0…V5.2 gleich) ist im Geometry-HEF `input_layer2` = `f_s8_l` und `input_layer4` = `f_s8_r`. Das Routing nach Form gab `input_layer4` das linke und `input_layer2` das rechte Merkmal (HailoRT listet input_layer4 zuerst) – auf s8 waren links und rechts vertauscht. Disparität, Normalen und die Dumps dieser Benchmarks sind damit unbrauchbar; Zeiten und der Vergleich float/uint8 bleiben gültig. `hailo_viz_test.py` sortiert die Namen und routet richtig. Behoben mit fester Zuordnung `src_dev/ai/hef_layout.py` (V6.5). (c) Die Formel der Trainings-Visualisierung (σ auf die Box-Offsets, auch in `hailo_viz_test.py`) passt nicht zur Codierung im Loss (`reg_t = gx − nx`, roh, Nachbarzellen ±1); welche stimmt, prüft `check_det_decode.py` (Referenz aus den HAR-Dateien mit dem DFC, SDK_NATIVE; die ONNX in `V5.0_*` haben 40 Klassen und passen nicht). Offen: neuer Dump mit V6.5 auf dem Pi, dann Prüfung in WSL. Lauf 06.12.2026 mit den V5.2-HEFs (`--hef-dir ../V5.2_…`; die HEFs in `src_dev/ai/hefs/` sind ein anderer, älterer Compile, md5 verschieden): Routing richtig, Zeiten wie zuvor (58,0 → 54,5 ms, CPU 75 → 39 %), 0 LSB, 178/178 Detektionen gleich. **Auffällig:** Die Geometry-Eingänge der V5.2-HEF sind auf etwa ±3 kalibriert (z. B. f_s8 links −2,8…2,9), die Backbone-Ausgänge reichen bis −34…29; 217–232 der 256 Quellcodes werden abgeschnitten (bei den älteren HEFs passten die Bereiche). Vermutung: Geometry mit Zufallsdaten statt echten Backbone-Merkmalen kalibriert – nicht geprüft. Messung des Anteils echter Werte: `benchmark_hailo_V6.py --clip-stats` (V6.6); über 1 % → Geometry-HEF mit echten Merkmalen neu quantisieren.
16. Pi (06.12.2026): venvs neu aufbauen. Der Projektordner wurde von `~/projects/slarc` in `~/projects/SLARC` umbenannt; die venvs (`ai`, `motion_control`, `sensors`, `slam`, `slarc_base`, `vision`) wurden nur mitverschoben und haben den alten Pfad fest eingetragen (`VIRTUAL_ENV` in `bin/activate`, Shebangs von `pip` u. a.), ebenso die Aliase in `~/.bashrc`. Übergangslösung: Symlink `~/projects/slarc → SLARC` – nicht löschen, sonst laufen alle venvs still mit dem System-Python. Neubau: `mv venvs venvs_alt`, `bash utilities/setup_venvs.sh` (V2.1 legt unter `<Repo>/venvs` an und ersetzt die Aliase), `source ~/.bashrc`, je venv `which python` und Importe prüfen (`hailo_platform` in `ai`), `slarc-start` testen, dann `venvs_alt` und Symlink entfernen. Dauert wegen des `llama-cpp-python`-Builds.
17. Perzeption (06.12.2026): **Export und Quantisierung neu (V5.3).** Prüfung in WSL (`check_det_decode.py`, Referenz V5.2-HAR mit dem DFC): Dekodierung `train` bestätigt (FP32 Precision 0,33 / Recall 0,60; `viz` 0,11 / 0,54); Hailo INT8 Detection 0,36 / 0,56, Kanalreihenfolge richtig, YOLO/Seg r = 0,85–0,94; **Geometry auf dem Hailo: Normalen r = 0,51, Disparität r = 0,31.** Ursache in `quantizer_split_v5-1.py`: `run_backbone()` erwartet vom DFC ein Dict, bekommt eine Liste → stiller Rückfall auf `randn·0,5` (Log V5.1: Kalibrierbereich ±3,2, echte Merkmale bis ±30); dazu Kalibrier-Merkmale ohne Normierung (SDK_NATIVE). Entscheidung (Marco): Modelldateien bis V5.2 ins Archiv (`Archive/Models_bis_V5.2/`, PR #113); Export und Quantisierung neu als nachvollziehbare Schritte in `src_dev/ai/deploy_v5/` (gleiche Gewichte wie V5.2 = `checkpoint_v5_0_deploy.pth` bzw. SWA über best + step_105228/104720/103488/102256/101024; Kalibrierung mit FP32-Merkmalen aus ONNX; Abnahmekriterien in der README). Gewichte (06.12.2026): zwei Trainingsläufe – A (03.–09.05., bis step 105228, `checkpoint_v5_0_deploy.pth` = V5.2) und B (22.–28.05., bis step 145636, `FusedHexapodModel_V5_2-Phase-1.py`, `checkpoint_v5_0_swa_prefold.pth` / `deploy_sliced.pth`). Einziger funktionaler Unterschied: Stereo-Head „sliced“ in B (je Disparitätsstufe 1×1-Conv 32→4, dann 96→96→24 statt einer 1×1-Conv 768→96); passt zur 0,7 MB kleineren Checkpoint-Größe. Die bisherigen HEFs in `src_dev/ai/hefs/` stammen vermutlich aus B. `deploy_v5` kann beide (Erkennung an den Gewichten). Bewertung sliced (06.12.2026, Code-Analyse; korrigiert am selben Tag): A ist 768→96, ReLU6, 96→24 – jedes Neuron der ersten Schicht sieht alle 24 Stufen (nicht „rein linear“, wie zuerst notiert). B schränkt die erste Schicht auf je eine Stufe ein (24 × 32→4, ReLU6) und mischt danach (96→96, ReLU6, 96→24). Beides ist eine MLP je Pixel auf einem Concat-Volumen (wie PSMNet ohne 3D-Convs), kein Korrelationsmaß. Gewichtsanalyse B (`analyze_stereo_slices.py`, `checkpoint_v5_0_swa_prefold.pth`): kein sauberer gelernter SAD (sym 0,59, unkorreliert 0,7; keine Betragspaare), Stufen lernen verschiedene Funktionen (cos über d 0,09, Rest gegen geteilte Gewichte 0,94). Ob das Netz trotzdem matcht, zeigt nur ein Funktionstest: `stereo_shift_test.py` (FP32, rechtes Bild um s px verschieben → Disparität muss um s/8 steigen; R = L → 0; falsches R → Karte darf nicht gleich bleiben; Testlogik mit SGBM-Orakel geprüft: Steigung 1,00, Attrappe nur-links 0,00). Werkzeuge: `analyze_stereo_slices.py` (Gewichtsanalyse) und `step1 --stereo-impl grouped|factored` (gleiche Rechnung, kleinerer Graph für den Hailo; Wirkung auf Kontexte/Latenz offen). Offen: Verschiebungstest für A und B, danach Lauf der Schritte 1–5.
