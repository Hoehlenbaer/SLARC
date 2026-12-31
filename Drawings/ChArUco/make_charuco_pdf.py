"""
make_charuco_pdf.py — Druckvorlage des SLARC-Kalibrierbretts erzeugen (A4 quer, Maßstab 1:1)

Version 1.0 (31.12.2026)

11 × 7 Felder, Feld 25 mm, Marker 18 mm, DICT_5X5_100 (ungerade Zeilenzahl: kein Legacy-Layout-Problem
zwischen OpenCV-Versionen). Passend zu src_dev/vision/stereo_calib.py. Prüft am Ende, ob OpenCV alle
60 Ecken im eigenen Bild findet. Braucht opencv-python (≥ 4.7) und reportlab.
"""
import cv2, numpy as np  # noqa: E401
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
SX, SY, SQ, MK = 11, 7, 25.0, 18.0            # Felder, Feldgröße mm, Markergröße mm
d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
b = cv2.aruco.CharucoBoard((SX, SY), SQ / 1000, MK / 1000, d)
px_per_mm = 40                                 # 1016 dpi
img = b.generateImage((int(SX * SQ * px_per_mm), int(SY * SQ * px_per_mm)), marginSize=0, borderBits=1)
cv2.imwrite('board.png', img)
# Selbsttest: Board im eigenen Bild erkennen
det = cv2.aruco.CharucoDetector(b)
small = cv2.resize(img, None, fx=0.1, fy=0.1, interpolation=cv2.INTER_AREA)
cc, ci, mc, mi = det.detectBoard(cv2.copyMakeBorder(small, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=255))
print('erkannt: Ecken', 0 if ci is None else len(ci), 'von', (SX - 1) * (SY - 1), 'Marker', 0 if mi is None else len(mi))
W, H = landscape(A4)
c = canvas.Canvas('SLARC_ChArUco_11x7_25mm_A4.pdf', pagesize=(W, H))
bw, bh = SX * SQ * mm, SY * SQ * mm
x0, y0 = (W - bw) / 2, H - 12 * mm - bh
c.drawImage(ImageReader('board.png'), x0, y0, bw, bh)
# Prüfstrecke 100 mm
c.setLineWidth(0.6); yb = y0 - 9 * mm
c.line(x0, yb, x0 + 100 * mm, yb)
for t in range(0, 101, 10):
    c.line(x0 + t * mm, yb, x0 + t * mm, yb + (3 if t % 50 == 0 else 1.5) * mm)
c.setFont('Helvetica', 8)
c.drawString(x0 + 105 * mm, yb, 'Prüfstrecke 100 mm – nachmessen; Feld soll 25,0 mm sein (Druck: "Tatsächliche Größe" / 100 %, nicht "An Seite anpassen")')
c.drawString(x0, yb - 5 * mm, f'SLARC ChArUco: {SX} x {SY} Felder, Feld {SQ:.0f} mm, Marker {MK:.0f} mm, DICT_5X5_100, '
             f'{(SX-1)*(SY-1)} innere Ecken')
c.drawString(x0, yb - 9 * mm, 'OpenCV: cv2.aruco.CharucoBoard((11, 7), 0.025, 0.018, DICT_5X5_100) – ungerade Zeilenzahl, kein Legacy-Problem')
c.showPage(); c.save()
