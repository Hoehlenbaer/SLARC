# -*- coding: utf-8 -*-
"""
SLARC – Tischständer für die Stereo-Kamerahalterung (Aufnahmen für Kalibrierung/Rektifizierung).   V1.0
FreeCAD 0.21 / 1.0 – Makro ausführen. Benötigt slarc_baseplates_v2.py im selben Ordner (Halterung, Sockel,
Lochbild werden von dort übernommen).

V1.0 (31.12.2026)
- Die Halterung (slarc_stereo_mount_v1_4.py) sitzt wie im Roboter auf drei Sockeln (ped_h, Freiraum für die
  FPC-Kabel) und wird mit 2x M3 durch die Laschen geschraubt, Muttern unten in Sechskanttaschen.
- OHNE die 5°-Neigung (cam_tilt = 0): Für die Stereo-Kalibrierung (Intrinsik beider Kameras, Lage der Kameras
  zueinander, Rektifizierung) ist die Lage des Halters zum Tisch egal, nur die Kameras zueinander zählen, und
  die ändert die Neigung nicht (Keil unter dem ganzen Halter). Die 5° zum Körper kommen aus dem CAD bzw.
  später aus einer eigenen Messung im Roboter (Hardware_Interfaces.md, Abschnitt 6).
- Grundplatte endet vorn bündig mit der Frontfläche der Halterung: Ständer an die Tischkante stellen, die
  Objektive ragen darüber hinaus. Sonst sieht die untere Bildhälfte bei 39 mm Achshöhe nur Tischplatte, und
  das Muster kommt nicht in die unteren Bildecken. Hinten lange Auflage für eine Schraubzwinge.
- Optional Stativgewinde: Sechskanttasche für eine 1/4"-20-Mutter (SW 11,11, 5,6 dick) von unten in einem
  Dom auf der Grundplatte, im Schwerpunkt der Grundfläche hinter der Halterung.
- Druck: Unterseite aufs Bett, PLA oder PETG, ohne Stützen (Taschendecken sind kurze Brücken um die Bohrung).

Koordinaten wie in slarc_baseplates_v2.py (X vorn, Y links, Z oben; Plattenoberseite Z_T). Die STL wird mit
der Unterseite auf z = 0 und der Frontfläche bei x = 0 abgelegt.
"""
import os
import FreeCAD as App
import Part

V = App.Vector
HERE = os.path.dirname(os.path.abspath(__file__))
_bp = os.path.join(HERE, "slarc_baseplates_v2.py")
_src = open(_bp, encoding="utf-8").read().replace("\nif FC:\n    run_freecad()", "")
BP = {"__name__": "__slarc_sub__", "__file__": _bp}
exec(compile(_src, _bp, "exec"), BP)
BP["P"]["cam_tilt"] = 0.0                       # Ständer ohne Neigung (siehe Kopf)

S = dict(
    base_t=6.0,        # Grundplatte
    back=95.0,         # Länge hinter der Frontfläche
    side=8.0,          # Überstand seitlich über die Laschen
    front_gap=0.0,     # Grundplatte endet so weit hinter der Frontfläche
    nut_af=5.7, nut_h=2.6,          # M3-Mutter (SW 5,5) von unten
    tri=True, tri_af=11.5, tri_h=5.9, tri_d=6.8, tri_boss=26.0, tri_boss_h=4.0,   # 1/4"-20 Stativmutter
    corner_r=4.0,
)


def hexp(x, y, z0, af, h):
    r = af / 3 ** 0.5
    import math
    pts = [V(x + r * math.cos(math.radians(30 + 60 * i)), y + r * math.sin(math.radians(30 + 60 * i)), z0)
           for i in range(6)]
    return Part.Face(Part.makePolygon(pts + [pts[0]])).extrude(V(0, 0, h))


def build():
    P, Z_T = BP["P"], BP["Z_T"]
    box, cyl, cyly, xform, common = BP["box"], BP["cyl"], BP["cyly"], BP["xform"], BP["common"]
    br, dims = BP["cam_bracket"]()
    cm = BP["cam_matrix"](dims)
    xf = P["cam_x"]                                    # Frontfläche
    yw = dims["ear_y"] + 5.0 + S["side"]               # halbe Breite (Lasche 10 breit um ear_y)
    z0 = Z_T - S["base_t"]
    x0, x1 = xf - S["back"], xf - S["front_gap"]
    r = S["corner_r"]
    base = BP["fuse"]([box(x0 + r, -yw, z0, x1 - x0 - 2 * r, 2 * yw, S["base_t"]),
                       box(x0, -yw + r, z0, x1 - x0, 2 * yw - 2 * r, S["base_t"])]
                      + [cyl(x, y, z0, r, S["base_t"]) for x in (x0 + r, x1 - r) for y in (-yw + r, yw - r)])
    pos = [base]
    clip = box(xf - dims["D"] - 20, -200, Z_T - 0.5, dims["D"] + 40, 400, P["ped_h"] + 30)
    for y0, w in BP["PEDESTALS"](dims):
        blk = box(y0, -dims["H2b"] - P["ped_h"] - 15, dims["ZB"], w, P["ped_h"] + 15, dims["D"])
        pos.append(common(xform(blk, cm), clip))
    # Stativ-Dom in der Mitte der Fläche hinter der Halterung
    xt = (x0 + (xf - dims["D"])) / 2
    if S["tri"]:
        pos.append(cyl(xt, 0, Z_T - 0.5, S["tri_boss"] / 2, S["tri_boss_h"] + 0.5))
    neg = []
    holes = []
    for yc in (dims["ear_y"], -dims["ear_y"]):
        neg.append(xform(cyly(yc, -dims["H2b"] - P["ped_h"] - 20, (dims["ZB"] + dims["ZF"]) / 2, 1.6,
                              P["ped_h"] + 21), cm))
        hx = xf - dims["ZF"] + (dims["ZB"] + dims["ZF"]) / 2   # Lochmitte in X (Bracket-Z -> Welt-X)
        holes.append((hx, yc))
        neg.append(hexp(hx, yc, z0 - 0.01, S["nut_af"], S["nut_h"]))
    if S["tri"]:
        neg.append(hexp(xt, 0, z0 - 0.01, S["tri_af"], S["tri_h"]))
        neg.append(cyl(xt, 0, z0, S["tri_d"] / 2, S["base_t"] + S["tri_boss_h"] + 1))
    s = BP["cut"](BP["fuse"](pos), neg)
    return s.removeSplitter(), br, cm, dims, holes, (x0, x1, yw, xt)


def run():
    stand, br, cm, dims, holes, ext = build()
    doc = App.newDocument("SLARC_Cam_Calib_Stand")
    o = doc.addObject("Part::Feature", "Cam_Calib_Stand"); o.Shape = stand
    b = doc.addObject("Part::Feature", "Stereo_Mount_ref"); b.Shape = BP["xform"](br, cm)
    try:
        for n, sh in BP["lens_shapes"](dims):
            lo = doc.addObject("Part::Feature", n + "_ref"); lo.Shape = sh
    except Exception:
        pass
    doc.recompute()
    try:
        import FreeCADGui as Gui
        if Gui.ActiveDocument:
            b.ViewObject.Transparency = 60
            Gui.SendMsgToActiveView("ViewFit")
    except Exception:
        pass
    print("Kamera-Ständer V1.0: %.2f cm3, Löcher %s" % (stand.Volume / 1000, holes))
    return doc


if __name__ != "__slarc_sub__":
    run()
