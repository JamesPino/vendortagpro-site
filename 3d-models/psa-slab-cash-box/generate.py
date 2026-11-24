"""PSA slab cash box: parametric generator for the multi-part STL set.

Units: millimeters. Assembled frame: X = width (hinge on the left at x=0,
latch on the right), Y = height (slab "top" at high Y), Z = depth (body
bottom at z=0, lid front face at z=TOTAL_H). Each part is moved into its
print orientation before export.

Run:  python3 generate.py [output_dir]
Needs: pip install manifold3d numpy
"""
import math
import os
import struct
import sys
import zipfile

import numpy as np
from manifold3d import CrossSection, Manifold

SEG = 64

# ---------------------------------------------------------------- dimensions
SLAB_W, SLAB_H, SLAB_T = 80.25, 135.75, 6.25
WIN_W, WIN_H = 75.8, 131.2
BILL_L, BILL_W = 156.0, 66.3

W, H = 102.0, 184.0            # outer footprint
CORNER_R = 3.0
WALL = 3.0
FLOOR = 3.0
BODY_H = 22.5
FACE_T = 2.0                   # lid front plate
SLAB_CLR = 0.25                # per side
LIP_T = 1.25                   # retention lip thickness
LID_H = FACE_T + SLAB_T + 0.2 + LIP_T          # 9.7
TOTAL_H = BODY_H + LID_H                        # 32.2
CX, CY = W / 2, H / 2

# hinge (left edge)
HINGE_R = 3.5
PIN_R = 1.65                   # M3 rod / screw clearance
HX, HZ = -HINGE_R, BODY_H
KN_Y0, KN_Y1, KN_N, KN_GAP = 8.0, 176.0, 7, 0.6

# latch (right edge)
PIV_X, PIV_Z = W + 3.5, 13.0
LATCH_W = 15.0

# trays (accordion cash holder)
TRAY_IN_W, TRAY_IN_L = 67.5, 157.5
TRAY_WALL, TRAY_FLOOR, TRAY_HT = 1.6, 1.8, 6.3
TRAY_W = TRAY_IN_W + 2 * TRAY_WALL              # 70.7
BOSS_D = 3.0                                    # boss protrusion past end wall
TRAY_L = TRAY_IN_L + 2 * TRAY_WALL + 2 * BOSS_D # 166.7
STEP_X = 12.0
PIV_A, PIV_B, PIV_H = 9.0, TRAY_W - 9.0, 3.4
LINK_S = math.hypot(STEP_X, TRAY_HT)            # hole spacing on arms
TAP_R = 1.3                                     # M3 self-tap pilot
TRAY_X0 = WALL + 0.65
TRAY_Y0 = CY - TRAY_L / 2


# ----------------------------------------------------------------- helpers
def box(x0, x1, y0, y1, z0, z1):
    return Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def rrect(x0, x1, y0, y1, r):
    pts = [(x0 + r, y0 + r), (x1 - r, y0 + r), (x1 - r, y1 - r), (x0 + r, y1 - r)]
    return CrossSection.batch_hull([CrossSection.circle(r, SEG).translate(p) for p in pts])


def rect2(x0, x1, z0, z1):
    return CrossSection.square([x1 - x0, z1 - z0]).translate([x0, z0])


def poly2(pts):
    area = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]))
    return CrossSection([pts if area > 0 else pts[::-1]])


def prism_xz(cs, y0, y1):
    """Extrude an (x, z) profile along +Y from y0 to y1."""
    return cs.extrude(y1 - y0).rotate([90, 0, 0]).translate([0, y1, 0])


def cyl_y(x, z, r, y0, y1):
    return prism_xz(CrossSection.circle(r, SEG).translate([x, z]), y0, y1)


def cyl_z(x, y, r, z0, z1, r2=None):
    c = Manifold.cylinder(z1 - z0, r, r if r2 is None else r2, SEG)
    return c.translate([x, y, z0])


def knuckle_segments():
    L = (KN_Y1 - KN_Y0 - (KN_N - 1) * KN_GAP) / KN_N
    return [(KN_Y0 + i * (L + KN_GAP), KN_Y0 + i * (L + KN_GAP) + L) for i in range(KN_N)]


def knuckle_profile(side):
    circ = CrossSection.circle(HINGE_R, SEG).translate([HX, HZ])
    if side == "body":
        web = CrossSection.hull(circ + rect2(-1, 1.5, HZ - 8.5, HZ)) ^ rect2(-20, 20, -50, HZ)
    else:
        web = CrossSection.hull(circ + rect2(-1, 1.5, HZ, HZ + 8.5)) ^ rect2(-20, 20, HZ, 99)
    return circ + web


# -------------------------------------------------------------------- body
def make_body():
    outer = rrect(0, W, 0, H, CORNER_R).extrude(BODY_H)
    cavity = rrect(WALL, W - WALL, WALL, H - WALL, 1.0).extrude(BODY_H).translate([0, 0, FLOOR])
    body = outer - cavity

    # multi-knuckle hinge: body owns knuckles 0,2,4,6
    prof = knuckle_profile("body")
    for i, (y0, y1) in enumerate(knuckle_segments()):
        if i % 2 == 0:
            body += prism_xz(prof, y0, y1)

    # latch pivot ears
    ear = CrossSection.hull(CrossSection.circle(3.5, SEG).translate([PIV_X, PIV_Z])
                            + rect2(W - 2, W, 4, 17))
    gap = 0.4
    for y0, y1 in ((CY - LATCH_W / 2 - gap - 3.5, CY - LATCH_W / 2 - gap),
                   (CY + LATCH_W / 2 + gap, CY + LATCH_W / 2 + gap + 3.5)):
        body += prism_xz(ear, y0, y1)

    # four reinforced corner strap lugs (vertical D-ring / strap slot)
    LUG_W, LUG_D, LUG_H = 20.0, 11.0, 12.0
    SLOT_W, SLOT_T = 12.0, 4.5
    for xa in (2.0, W - 2.0 - LUG_W):
        for end in (0, 1):
            if end == 0:
                ya, yb, yslot = -LUG_D, 0.5, -LUG_D / 2
            else:
                ya, yb, yslot = H - 0.5, H + LUG_D, H + LUG_D / 2
            pad = rrect(xa, xa + LUG_W, ya, yb, 2.5).extrude(LUG_H)
            slot = CrossSection.hull(
                CrossSection.circle(SLOT_T / 2, SEG).translate([xa + 4 + SLOT_T / 2, yslot])
                + CrossSection.circle(SLOT_T / 2, SEG).translate([xa + LUG_W - 4 - SLOT_T / 2, yslot])
            ).extrude(LUG_H + 2).translate([0, 0, -1])
            # side gussets tying the lug into the wall (45 deg, support free)
            for gx in (xa, xa + LUG_W - 3.0):
                if end == 0:
                    tri = poly2([(0, LUG_H), (-8, LUG_H), (0, LUG_H + 8)])
                else:
                    tri = poly2([(H, LUG_H), (H + 8, LUG_H), (H, LUG_H + 8)])
                # profile in (y, z), extrude along x
                g = tri.extrude(3.0).rotate([90, 0, 90]).translate([gx, 0, 0])
                body += g
            body += pad - slot

    # hinge pin bore
    body -= cyl_y(HX, HZ, PIN_R, -1, H + 1)
    # latch pivot bore
    body -= cyl_y(PIV_X, PIV_Z, PIN_R, CY - 20, CY + 20)
    # tray-1 anchor pilots (M3 flat head from inside)
    for ty in (45.0, TRAY_L - 45.0):
        body -= cyl_z(TRAY_X0 + TRAY_W / 2, TRAY_Y0 + ty, TAP_R, -1, FLOOR + 1)
    return body


# --------------------------------------------------------------------- lid
def make_lid():
    z0, z1 = BODY_H, TOTAL_H
    lid = rrect(0, W, 0, H, CORNER_R).extrude(LID_H).translate([0, 0, z0])

    pw, ph = SLAB_W + 2 * SLAB_CLR, SLAB_H + 2 * SLAB_CLR
    px0, px1 = CX - pw / 2, CX + pw / 2
    py0, py1 = CY - ph / 2, CY + ph / 2
    face_in = z1 - FACE_T
    lip_top = z0 + LIP_T

    # slab pocket (open to the inside) + front window
    lid -= box(px0, px1, py0, py1, z0 - 1, face_in)
    lid -= box(CX - WIN_W / 2, CX + WIN_W / 2, CY - WIN_H / 2, CY + WIN_H / 2, z0 - 1, z1 + 1)

    # bottom-corner retention pockets: L-shaped lips, 1.3 mm overhang
    OV, LEN = 1.3, 15.0
    for sx in (1, -1):
        xc = px0 if sx == 1 else px1
        xa, xb = sorted((xc, xc + sx * LEN))
        xs0, xs1 = sorted((xc, xc + sx * OV))
        lid += box(xa, xb, py0 - 0.01, py0 + OV, z0, lip_top)
        lid += box(xs0, xs1, py0 - 0.01, py0 + LEN, z0, lip_top)

    # top-center snap tab: cantilever beam in the top rim, 1.0 mm hook
    BEAM_T, SLOT = 1.6, 0.8
    bx0, bx1 = CX - 20.0, CX + 4.5          # root at bx0, hook centered at CX
    lid -= box(bx0, bx1 + SLOT, py1 + BEAM_T, py1 + BEAM_T + SLOT, z0 - 1, z1 + 1)   # back slot
    lid -= box(bx1, bx1 + SLOT, py1 - 0.6, py1 + BEAM_T + SLOT, z0 - 1, z1 + 1)      # tip slot
    lid -= box(bx0, bx1 + SLOT, py1 - 0.6, py1, face_in - 0.01, z1 + 1)              # free from face ledge
    hook = poly2([(py1 + 0.01, z0), (py1 + 0.01, lip_top), (py1 - 1.0, lip_top), (py1 - 0.2, z0)])
    lid += hook.extrude(8.0).rotate([90, 0, 90]).translate([CX - 4.0, 0, 0])

    # hinge knuckles 1,3,5
    prof = knuckle_profile("lid")
    for i, (y0, y1) in enumerate(knuckle_segments()):
        if i % 2 == 1:
            lid += prism_xz(prof, y0, y1)
    lid -= cyl_y(HX, HZ, PIN_R, -1, H + 1)

    # latch keeper: bar bridged between two posts on the right wall
    k0, k1 = CY - 10.0, CY + 10.0
    post = 1.6
    lid += box(W - 0.5, W + 3.0, k0, k0 + post, z0 + 2.5, z1)
    lid += box(W - 0.5, W + 3.0, k1 - post, k1, z0 + 2.5, z1)
    bar = poly2([(W - 0.5, z0 + 2.5), (W + 3.0, z0 + 2.5), (W + 3.0, z0 + 4.5),
                 (W + 2.0, z0 + 5.5), (W - 0.5, z0 + 5.5)])
    groove = rect2(W + 0.2, W + 1.5, z0 + 4.8, z0 + 6)
    lid += prism_xz(bar - groove, k0, k1)
    return lid


# ------------------------------------------------------------------- latch
def make_latch_profile():
    zt = BODY_H + 5.5                       # keeper bar top (28.0)
    pivot = CrossSection.circle(3.2, SEG).translate([PIV_X, PIV_Z])
    arm = rect2(W + 3.8, W + 6.7, PIV_Z, zt + 2.5)
    p = CrossSection.hull(pivot + rect2(W + 3.8, W + 6.7, PIV_Z, PIV_Z + 1))
    p += arm
    p += rect2(W + 0.4, W + 6.7, zt, zt + 2.5)                       # hook
    p += poly2([(W + 0.4, zt + 0.01), (W + 0.4, zt - 0.6), (W + 1.2, zt + 0.01)])  # snap lip
    p += rect2(W + 4.5, W + 9.5, zt + 1.0, zt + 3.0)                 # thumb tab
    p -= CrossSection.circle(1.7, SEG).translate([PIV_X, PIV_Z])
    return p


def make_latch():
    # printed lying on its side: profile on the bed, 15 mm tall
    return make_latch_profile().extrude(LATCH_W)


# ------------------------------------------------------------------- trays
def make_tray(anchored):
    t = box(0, TRAY_W, BOSS_D, TRAY_L - BOSS_D, 0, TRAY_HT)
    t -= box(TRAY_WALL, TRAY_W - TRAY_WALL, BOSS_D + TRAY_WALL, TRAY_L - BOSS_D - TRAY_WALL,
             TRAY_FLOOR, TRAY_HT + 1)
    # finger notch in the long wall
    notch = CrossSection.circle(12.0, SEG).translate([TRAY_L / 2, TRAY_HT + 9.0])
    notch_m = notch.extrude(TRAY_WALL + 2).rotate([90, 0, 90])  # profile in (y,z), along x
    t -= notch_m.translate([TRAY_W - TRAY_WALL - 1, 0, 0])
    # pivot bosses + M3 pilot holes on both ends
    for px in (PIV_A, PIV_B):
        t += box(px - 3.5, px + 3.5, 0, BOSS_D + 0.5, 0, TRAY_HT)
        t += box(px - 3.5, px + 3.5, TRAY_L - BOSS_D - 0.5, TRAY_L, 0, TRAY_HT)
        t -= cyl_y(px, PIV_H, TAP_R, -1, BOSS_D + TRAY_WALL + 0.4)
        t -= cyl_y(px, PIV_H, TAP_R, TRAY_L - BOSS_D - TRAY_WALL - 0.4, TRAY_L + 1)
    if anchored:
        for ty in (45.0, TRAY_L - 45.0):
            x = TRAY_W / 2
            t -= cyl_z(x, ty, 1.7, -1, TRAY_FLOOR + 1)
            t -= cyl_z(x, ty, 1.7, TRAY_FLOOR - 1.7, TRAY_FLOOR + 0.01, 3.2)  # countersink
    return t


def make_arm():
    r = 3.0
    holes = [(i * LINK_S, 0) for i in range(3)]
    a = CrossSection.hull(CrossSection.circle(r, SEG) +
                          CrossSection.circle(r, SEG).translate([2 * LINK_S, 0]))
    for h in holes:
        a -= CrossSection.circle(1.7, SEG).translate(h)
    return a.extrude(2.4)


def make_arm_plate():
    arm = make_arm()
    return Manifold.batch_boolean([arm.translate([0, i * 9.0, 0]) for i in range(4)],
                                  __import__("manifold3d").OpType.Add)


# --------------------------------------------------------------- export
def to_floor(m):
    lo = m.bounding_box()[:3]
    return m.translate([-lo[0], -lo[1], -lo[2]])


def write_stl(m, path, name):
    mesh = m.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3].astype(np.float64)
    f = np.asarray(mesh.tri_verts)
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, ln, out=np.zeros_like(n), where=ln > 0)
    with open(path, "wb") as fh:
        hdr = name.encode()[:80].ljust(80, b" ")
        fh.write(hdr)
        fh.write(struct.pack("<I", len(f)))
        rec = np.zeros(len(f), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        rec["n"] = n
        rec["v"] = tri
        fh.write(rec.tobytes())


def assembled():
    """Assembled (closed) layout, for previews/interference checks."""
    lid = make_lid()
    latch = make_latch_profile().extrude(LATCH_W).rotate([90, 0, 0]).translate([0, CY + LATCH_W / 2, 0])
    trays = []
    for k in range(3):
        t = make_tray(k == 0).translate([TRAY_X0 + k * STEP_X, TRAY_Y0, FLOOR + k * TRAY_HT])
        trays.append(t)
    arms = []
    arm = make_arm().rotate([90, 0, 0])  # lies in XZ, thickness along -Y
    ang = math.degrees(math.atan2(TRAY_HT, STEP_X))
    for px in (PIV_A, PIV_B):
        a = arm.rotate([0, -ang, 0]).translate([TRAY_X0 + px, 0, FLOOR + PIV_H])
        arms.append(a.translate([0, TRAY_Y0 - 0.4, 0]))
        arms.append(a.translate([0, TRAY_Y0 + TRAY_L + 0.4 + 2.4, 0]))
    return {"body": make_body(), "lid": lid, "latch": latch, "trays": trays, "arms": arms}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "stl")
    os.makedirs(out, exist_ok=True)
    parts = {
        "01_main_body.stl": make_body(),
        # lid flipped so the front display face is on the bed
        "02_front_display_lid.stl": make_lid().rotate([180, 0, 0]),
        "03_snap_clasp_latch.stl": make_latch(),
        "04_cash_pocket_bottom_anchored.stl": make_tray(True),
        "05_cash_pocket_upper_print_2x.stl": make_tray(False),
        "06_accordion_side_arms_4x.stl": make_arm_plate(),
    }
    files = []
    for fn, m in parts.items():
        m = to_floor(m)
        assert m.status().name == "NoError", (fn, m.status())
        p = os.path.join(out, fn)
        write_stl(m, p, fn[:-4])
        bb = m.bounding_box()
        print(f"{fn:42s} {bb[3]-bb[0]:7.2f} x {bb[4]-bb[1]:7.2f} x {bb[5]-bb[2]:6.2f} mm  "
              f"genus={m.genus()} tris={m.num_tri()}")
        files.append(p)
    zp = os.path.join(out, "..", "psa_slab_cash_box_stl.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, os.path.basename(p))
    print("zip:", os.path.abspath(zp))


if __name__ == "__main__":
    main()
