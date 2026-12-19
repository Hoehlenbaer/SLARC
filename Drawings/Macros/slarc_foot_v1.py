# -*- coding: utf-8 -*-
"""
SLARC – Fuß: PETG-Federhülse + TPU-Kappe (endgültige Form).   V1.1
FreeCAD 0.21 / 1.0 – Makro ausführen oder:
    exec(open(r"PFAD/slarc_foot_v1.py", encoding="utf-8").read())
Das Bein-Makro (ab V9.12) lädt diese Datei mit __name__ = "__slarc_sub__" und nutzt nur sleeve() und cap().

V1.1 (19.12.2026, Greifflächen für die Dose)
- Die Dose wird zwischen zwei Beinen geklemmt, die Kraft kommt aus den Coxa-Servos (Marco). Die Füße drücken
  dabei quer zur Beinebene, also mit den Seiten in Gelenkachsrichtung (±X). Ob die Dose steht oder liegt, ist
  egal. Die 45°-Fasen auf diesen Seiten können eine Dose nur mit der Kante berühren (kein Gelenk stellt sie
  senkrecht).
- Die Kappe geht an den vier Ecken als Pfeiler bis CAP_TOP hoch (Wand CAP_WALL wie unten). Fenster über den
  vier Federzungen (|y| bzw. |x| < WIN, ab CAP_H): Die Zungen gehen beim Einfedern bis 1,2 mm über die
  Hülsenwand nach außen und bleiben innerhalb der TPU-Außenfläche. Eine Dose Ø66 hängt über dem 10,4 mm breiten
  Fenster nur ca. 0,4 mm durch und berührt die Zunge nicht.
- Auf ±X quer verlaufende Rippen (RIB_H hoch, Teilung RIB_P, 45°-Flanken) vom Fasenende bis CAP_TOP. Quer zum
  Fußsegment, also gegen das Abrutschen einer stehenden Dose nach unten.
- Die Pfeiler liegen außerhalb der Augen (|x| < 4,5 auf ±Y, ab Z 24,75).
- Die Dose muss beim Klemmen an der Kappe anliegen (bis CAP_TOP + CAP_BOT = 29 mm über der Fußspitze). Höher
  drückt sie auf die PETG-Hülse bzw. die Zungen.

V1.0 (19.12.2026)
- Hülse aus slarc_foot_spring_test_v1.py V1.1 übernommen und festgelegt (Marco, 19.12.2026): Federzungen 1,0 mm,
  Gleitnasen mit 0,3 mm Luft, Druck mit 0,1-mm-Schichten. Ohne Beschriftung.
- Neu an der Hülse für die Kappe: 45°-Fase FASE_B an den vier Bodenkanten (sonst bliebe unter der Kappenfase
  kaum TPU) und eine umlaufende V-Rille (GRV_Z, GRV_D) für den Rastwulst der Kappe. Beides liegt in der
  massiven Stirnwand (Z < END_T), Zungen und Schlitze beginnen erst bei Z = END_T.
- TPU-Kappe (ersetzt den einteiligen TPU-Fuß):
  - steckt auf der Stirnwand der Hülse, Rand bei Z = CAP_H (1,8 mm unter den Zungenenden, die beim Einfedern
    nach außen gehen), Wand CAP_WALL, Passung CAP_FIT je Seite, Rastwulst CAP_BEAD in der Rille.
  - Boden CAP_BOT dick: Fußspitze in Ruhe wie bisher bei foot_seg = 140 mm ab Knickmitte
    (Hülsenboden außen bei 133). Dämpfung durch das TPU unter der ganzen Bodenfläche.
  - Außen: Standfläche + 45°-Fase CAP_CH an den Bodenkanten, senkrechte Kanten R CAP_RV. Gedruckt mit der
    Standfläche auf dem Bett (Öffnung oben) – ohne Stützen und ohne Brücke; die tragende Innenfläche liegt
    auf vollem TPU. Eine Kugel (alter Fuß, R16) ginge so nicht: ihr Rand liegt am Bett fast waagerecht.
  - Die Schaltschraube sitzt unter der Kappe: Schaltpunkt mit abgenommener Kappe einstellen.
- Annahmen, nicht gemessen: Passung CAP_FIT 0,2 und Wulst 0,5 (TPU kam bei den Ringen ca. 0,2–0,3 je Seite
  enger heraus, also eher straff); Ablösekraft der Kappe.

Hülse (Konzept 15.11.2026, Test V1.0/V1.1 bis 22.11.2026, siehe slarc_foot_spring_test_v1.py)
- Großes Spiel CLEAR je Seite; Kontakt zur Tibia nur an den Federnocken, Gleitnasen und Stiften.
- Vier Federzungen mit Nocken auf den 45°-Fasen der Tibia-Spitze (Rückstellung + Zentrierung).
- Zwei Zylinderschrauben M3x10 in Einschmelzbuchsen (Augen ±Y) laufen in den Langlöchern der Tibia.
- Schaltschraube M3x6 direkt ins PETG über dem Stößel (+X, 1,9 außermittig, Kerbe = Stößelseite).
- Druck: Stirnwand auf dem Bett, ohne Stützen, 0,1-mm-Schichten. Druckstege unter den Zungen nach dem Druck
  mit dem Seitenschneider entfernen.

Koordinaten: Z = Druckrichtung der Hülse (Z = 0 Hülsenboden außen, +Z Richtung Knie), X = Gelenkachsrichtung
der Tibia (28-mm-Seite, Stößel bei +X), Y = 20-mm-Richtung. Die Kappe liegt im selben System (Z < 0 unter der
Hülse). Maße aus slarc_leg_freecad_v9.py (dort ändern, hier nachziehen): link_w, link_h, roof_p, tip_zc, pin_x,
pin_trav, XE (= foot_seg - foot_r - foot_trav).
"""
import FreeCAD as App
import Part

V = App.Vector

# --- Werte aus dem Bein-Makro V9.12 ---
LINK_W = 20.0      # Y
LINK_H = 28.0      # X
ROOF_P = 4.0       # Fasen auf den 28-mm-Seiten ab |y| = ROOF_P
TIP_ZC = 11.0      # Fasen auf den 20-mm-Seiten ab |x| = TIP_ZC
XE = 123.0         # Tibia-Stirn ab Knickmitte
PIN_X = 96.0       # Langloch-Mitte ab Knickmitte
PIN_TRAV = 1.5     # Weg
FOOT_SEG = 140.0   # Fußspitze ab Knickmitte (Ruhe)

# --- Hülse (festgelegt 19.12.2026) ---
TONGUE_T = 1.0     # Zungendicke
PAD_CL = 0.3       # Luft an den Gleitnasen
PAD_Y0, PAD_W = 5.3, 3.0   # Gleitnasen neben der Zunge (|y| 5.3 .. 8.3), kurze Seiten (±X)
PAD_H0, PAD_L = 6.0, 5.0   # über dem Hülsenboden innen
CLEAR = 1.0        # Spiel je Seite
WALL = 1.6
END_T = 8.0        # Stirnwand
INNER_L = 33.0     # Hülsenboden bis Öffnung
GAP_P = 0.5        # Boden vor der Tibia-Stirn am Anschlag
PRE = 0.3          # Vorspannung der Federn in Ruhe
TW = 8.0           # Zungenbreite
TL_Y, TL_X = 15.0, 18.0    # Zungenlänge auf den 28- bzw. 20-mm-Seiten
T_FREE = 0.8       # Spalt unter dem freien Zungenende
SLOT = 0.6         # Schlitzbreite seitlich
POST_W = 1.0       # Druckstege unter dem freien Zungenende (nach dem Druck abknipsen)
NOSE_Y = 7.5       # Nockenspitze |y| (28-mm-Seiten)
NOSE_X = 12.5      # Nockenspitze |x| (20-mm-Seiten)
SCR_X, SCR_D, SCR_WALL, CB_D = 1.9, 2.8, 2.5, 6.5   # Schaltschraube
BOSS_W = 9.0       # Augen für die Stifte
BOSS_Y = 18.0
INS_D, INS_L = 4.0, 6.0    # Einschmelzbuchse M3 Ø4.6 x 5.7
PIN_HOLE = 3.4
# V1.0: Schnittstelle zur Kappe
FASE_B = 2.0       # 45°-Fase an den Bodenkanten
GRV_Z, GRV_D = 4.5, 0.7    # V-Rille: Mitte über dem Boden, Tiefe (Flanken 45°)

# --- TPU-Kappe ---
CAP_FIT = 0.2      # Passung je Seite (Annahme)
CAP_WALL = 1.5     # Seitenwand
CAP_H = 7.0        # Rand über dem Hülsenboden (Zungen ab END_T + T_FREE = 8.8)
CAP_BEAD = 0.5     # Rastwulst (< GRV_D)
CAP_CH = 8.0       # 45°-Fase außen an den Bodenkanten
CAP_RV = 2.5       # Radius der senkrechten Außenkanten
CAP_TOP = 22.0     # V1.1: Eckpfeiler bis hier über dem Hülsenboden (Augen ab 24.75)
WIN = TW / 2 + SLOT + 0.6   # V1.1: halbe Fensterbreite über den Zungen (Schlitz + 0.6 Luft) = 5.2
RIB_H, RIB_P = 0.8, 3.0     # V1.1: Rippen auf ±X: Höhe, Teilung

H_PIN = (XE + GAP_P) - (PIN_X - PIN_TRAV / 2)     # Stiftmitte über dem Boden (Anschlag) = 28.25
X_BOT = XE + GAP_P + PIN_TRAV + END_T            # Hülsenboden außen ab Knickmitte in Ruhe = 133
CAP_BOT = FOOT_SEG - X_BOT                       # Kappenboden = 7
IX, IY = LINK_H / 2 + CLEAR, LINK_W / 2 + CLEAR  # 15, 11 (halbe Innenmaße der Hülse)
OX, OY = IX + WALL, IY + WALL                    # 16.6, 12.6 (halbe Außenmaße)


def box(x0, y0, z0, lx, ly, lz):
    return Part.makeBox(lx, ly, lz, V(x0, y0, z0))


def prism_yz(pts, x0, lx):
    """Polygon in der Y-Z-Ebene, entlang X extrudiert."""
    w = Part.makePolygon([V(x0, y, z) for y, z in pts] + [V(x0, pts[0][0], pts[0][1])])
    return Part.Face(w).extrude(V(lx, 0, 0))


def prism_xz(pts, y0, ly):
    """Polygon in der X-Z-Ebene, entlang Y extrudiert."""
    w = Part.makePolygon([V(x, y0, z) for x, z in pts] + [V(pts[0][0], y0, pts[0][1])])
    return Part.Face(w).extrude(V(0, ly, 0))


def fuse_all(shapes):
    s = shapes[0]
    for t in shapes[1:]:
        s = s.fuse(t)
    return s


def bottom_chamfers(hx, hy, z0, c):
    """Werkzeug: 45°-Fasen der Größe c an allen vier Bodenkanten eines Quaders |x| <= hx, |y| <= hy, Boden z0."""
    tri = [(-c - 1, z0 - 1), (1, z0 - 1), (1, z0 + c + 1)]          # Ecke (0, z0 + c) ... relativ zur Kante
    t = []
    for sg in (1, -1):
        t.append(prism_xz([(sg * (hx + a), z) for a, z in tri], -hy - 2, 2 * hy + 4))
        t.append(prism_yz([(sg * (hy + a), z) for a, z in tri], -hx - 2, 2 * hx + 4))
    return fuse_all(t)


def ring_v(hx, hy, zc, d, outward):
    """Umlaufender V-Ring (45°-Flanken, Tiefe d) an den Seitenflächen |x| = hx, |y| = hy.
    outward=False: Rille in die Fläche hinein (Werkzeug zum Abziehen); True: Wulst nach innen in eine Tasche."""
    t = []
    for sg in (1, -1):
        if outward:     # Wulst ragt von der Taschenwand nach innen
            px = [(hx + 0.01, zc - d), (hx - d, zc), (hx + 0.01, zc + d)]
            py = [(hy + 0.01, zc - d), (hy - d, zc), (hy + 0.01, zc + d)]
        else:           # Rille von der Außenfläche nach innen
            px = [(hx + 0.1, zc - d - 0.1), (hx - d, zc), (hx + 0.1, zc + d + 0.1)]
            py = [(hy + 0.1, zc - d - 0.1), (hy - d, zc), (hy + 0.1, zc + d + 0.1)]
        t.append(prism_xz([(sg * x, z) for x, z in px], -hy - 0.01, 2 * hy + 0.02))
        t.append(prism_yz([(sg * y, z) for y, z in py], -hx - 0.01, 2 * hx + 0.02))
    return fuse_all(t)


def sleeve(t=TONGUE_T, pad_cl=PAD_CL):
    """PETG-Federhülse (Koordinaten siehe Kopf)."""
    ix, iy, ox, oy = IX, IY, OX, OY
    h_open = END_T + INNER_L
    s = box(-ox, -oy, 0, 2 * ox, 2 * oy, h_open).cut(box(-ix, -iy, END_T, 2 * ix, 2 * iy, h_open))
    z0 = END_T                                                # Hülsenboden innen

    # Augen für die Stifte (±Y), Unterseite 45° zur Wand hin
    zp = z0 + H_PIN
    for sy in (1, -1):
        pts = [(iy, zp + BOSS_W / 2), (BOSS_Y, zp + BOSS_W / 2), (BOSS_Y, zp - BOSS_W / 2),
               (iy, zp - BOSS_W / 2 - (BOSS_Y - iy))]
        s = s.fuse(prism_yz([(sy * y, z) for y, z in pts], -BOSS_W / 2, BOSS_W))
    for sy in (1, -1):
        ax = V(0, -sy, 0)
        s = s.cut(Part.makeCylinder(INS_D / 2, INS_L, V(0, sy * BOSS_Y, zp), ax))
        s = s.cut(Part.makeCylinder(PIN_HOLE / 2, BOSS_Y - iy + 1, V(0, sy * BOSS_Y, zp), ax))

    # Federzungen: Wand im Zungenbereich weg, Zunge (Dicke t, innen bündig) wieder rein, Nocke dran
    for side, tl in (("Y", TL_Y), ("X", TL_X)):
        for sg in (1, -1):
            top = z0 + T_FREE + tl
            d = WALL - t                                            # 45°-Übergang an der Wurzel
            if side == "Y":
                s = s.cut(box(-TW / 2 - SLOT, iy - 0.1 if sg > 0 else -oy - 0.1, z0, TW + 2 * SLOT, WALL + 0.2,
                              T_FREE + tl))
                y0 = iy if sg > 0 else -iy - t
                s = s.fuse(box(-TW / 2, y0, z0 + T_FREE, TW, t, tl))
                for px in (-TW / 2, TW / 2 - POST_W):                   # Druckstege
                    s = s.fuse(box(px, y0, z0 - 0.1, POST_W, t, T_FREE + 0.2))
                ramp = [(iy + t, top - d), (iy + WALL + 0.01, top + 0.01), (iy + t, top + 0.01)]
                s = s.fuse(prism_yz([(sg * y, z) for y, z in ramp], -TW / 2, TW))
                k = ROOF_P - GAP_P - PIN_TRAV - PRE
                ht = NOSE_Y - k
                pts = [(iy, z0 + ht - 0.6 - (iy - NOSE_Y)), (NOSE_Y, z0 + ht - 0.6), (NOSE_Y, z0 + ht),
                       (iy, z0 + ht + (iy - NOSE_Y))]
                s = s.fuse(prism_yz([(sg * y, z) for y, z in pts], -TW / 2, TW))
            else:
                s = s.cut(box(ix - 0.1 if sg > 0 else -ox - 0.1, -TW / 2 - SLOT, z0, WALL + 0.2, TW + 2 * SLOT,
                              T_FREE + tl))
                x0 = ix if sg > 0 else -ix - t
                s = s.fuse(box(x0, -TW / 2, z0 + T_FREE, t, TW, tl))
                for py in (-TW / 2, TW / 2 - POST_W):                   # Druckstege
                    s = s.fuse(box(x0, py, z0 - 0.1, t, POST_W, T_FREE + 0.2))
                ramp = [(ix + t, top - d), (ix + WALL + 0.01, top + 0.01), (ix + t, top + 0.01)]
                s = s.fuse(prism_xz([(sg * x, z) for x, z in ramp], -TW / 2, TW))
                k = TIP_ZC - GAP_P - PIN_TRAV - PRE
                ht = NOSE_X - k
                pts = [(ix, z0 + ht - 0.3 - (ix - NOSE_X)), (NOSE_X, z0 + ht - 0.3), (NOSE_X, z0 + ht),
                       (ix, z0 + ht + (ix - NOSE_X))]
                s = s.fuse(prism_xz([(sg * x, z) for x, z in pts], -TW / 2, TW))

    # Schaltschraube über dem Stößel (+X), Kopf versenkt; Kerbe außen auf der +X-Seite unten
    s = s.cut(Part.makeCylinder(SCR_D / 2, END_T + 1, V(SCR_X, 0, -0.5)))
    s = s.cut(Part.makeCylinder(CB_D / 2, END_T - SCR_WALL + 0.5, V(SCR_X, 0, -0.5)))
    s = s.cut(box(ox - 0.5, -0.4 - TW, 1.0, 1.0, 0.8, 6.0))
    # Gleitnasen gegen Kippeln (kurze Seiten ±X)
    pp = CLEAR - pad_cl
    za, zb = z0 + PAD_H0, z0 + PAD_H0 + PAD_L
    pts = [(ix, za - pp), (ix - pp, za), (ix - pp, zb), (ix, zb + pp)]
    for sg in (1, -1):
        for sy in (1, -1):
            y0 = PAD_Y0 if sy > 0 else -PAD_Y0 - PAD_W
            s = s.fuse(prism_xz([(sg * x, z) for x, z in pts], y0, PAD_W))
    # V1.0: Schnittstelle zur Kappe
    s = s.cut(bottom_chamfers(ox, oy, 0.0, FASE_B))
    s = s.cut(ring_v(ox, oy, GRV_Z, GRV_D, outward=False))
    return s.removeSplitter()


def cap():
    """TPU-Kappe im Hülsen-System (Boden bei Z = -CAP_BOT, Rand bei Z = CAP_H)."""
    hx, hy = OX + CAP_FIT, OY + CAP_FIT                       # Tasche
    wx, wy = hx + CAP_WALL, hy + CAP_WALL                     # außen
    zb = -CAP_BOT
    out = box(-wx, -wy, zb, 2 * wx, 2 * wy, CAP_TOP - zb)
    out = out.makeFillet(CAP_RV, [e for e in out.Edges
                                  if abs(e.Vertexes[0].Point.x - e.Vertexes[1].Point.x) < 1e-6
                                  and abs(e.Vertexes[0].Point.y - e.Vertexes[1].Point.y) < 1e-6])
    out = out.cut(bottom_chamfers(wx, wy, zb, CAP_CH))
    # V1.1: Querrippen auf ±X (Greiffläche für die Dose), zwischen den Kantenrundungen
    ribs = []
    z = zb + CAP_CH + RIB_H + 0.2
    while z + RIB_H <= CAP_TOP - 0.3:
        for sg in (1, -1):
            pts = [(wx - 0.01, z - RIB_H), (wx + RIB_H, z), (wx - 0.01, z + RIB_H)]
            ribs.append(prism_xz([(sg * x, zz) for x, zz in pts], -wy + CAP_RV, 2 * (wy - CAP_RV)))
        z += RIB_P
    out = out.fuse(fuse_all(ribs))
    pocket = box(-hx, -hy, 0.0, 2 * hx, 2 * hy, CAP_TOP + 1).cut(bottom_chamfers(hx, hy, 0.0, FASE_B))
    c = out.cut(pocket)
    # V1.1: Fenster über den Federzungen -> vier Eckpfeiler
    big = CAP_TOP + 1
    c = c.cut(box(-wx - 2, -WIN, CAP_H, 2 * wx + 4, 2 * WIN, big)).cut(box(-WIN, -wy - 2, CAP_H, 2 * WIN, 2 * wy + 4, big))
    bead = ring_v(hx, hy, GRV_Z, CAP_BEAD, outward=True).common(box(-wx, -wy, 0.0, 2 * wx, 2 * wy, CAP_H))
    return c.fuse(bead).removeSplitter()


def run():
    doc = App.newDocument("SLARC_Foot")
    sl = sleeve()
    cp = cap()
    o1 = doc.addObject("Part::Feature", "Foot_Sleeve")
    o1.Shape = sl
    o2 = doc.addObject("Part::Feature", "Foot_TPU")
    o2.Shape = cp
    doc.recompute()
    try:
        import FreeCADGui as Gui
        if Gui.ActiveDocument:
            o1.ViewObject.ShapeColor = (0.08, 0.08, 0.08)
            o2.ViewObject.ShapeColor = (0.30, 0.30, 0.33)
            Gui.SendMsgToActiveView("ViewFit")
    except Exception:
        pass
    print("Fuß V1.1: Hülse %.2f cm3, Kappe %.2f cm3, Spitze %.1f mm unter dem Hülsenboden (Ruhe %.1f ab Knick)"
          % (sl.Volume / 1000, cp.Volume / 1000, CAP_BOT, FOOT_SEG))
    return doc


if __name__ != "__slarc_sub__":
    run()
