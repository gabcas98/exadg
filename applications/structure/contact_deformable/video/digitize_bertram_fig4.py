"""
Digitization of Fig. 4a/b of C. D. Bertram, J. Biomech. 20 (1987) 863-876 (pressure-area relations
at the tube mid-point, all axial loads, collapse and recovery): dark pixels inside the axes frames
of page 4 rendered at 300 dpi, axes calibrated with the tick marks (frames, zero line and tick
positions detected in the image, see the README), panel labels and the zero line removed.

usage: pdftoppm -f 4 -l 4 -r 300 -gray bertram1987.pdf p4
       python3 -I digitize_bertram_fig4.py p4-04.pgm <output directory>
writes exp_thin.dat, exp_thick.dat: A/A_0, -p_TM/P_K (P_K = 10.9 kPa, 26.8 kPa)
"""
import os
import sys

from PIL import Image

image, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
px = Image.open(image).load()
# pixel coordinates at 300 dpi: frame, zero line, pixels per kPa (ticks 50, 0, -50, -100), x of
# area 0 and pixels per unit area (ticks 0.5 and 1.0)
panels = {"thin": dict(x0=1344, x1=1932, top=1138, bottom=1991, zero=1394, ppk=3.954,
                       ax0=1342.0, ppa=513.0, PK=10.9),
          "thick": dict(x0=1346, x1=1933, top=2124, bottom=2886, zero=2348, ppk=3.375,
                        ax0=1311.0, ppa=540.0, PK=26.8)}
for name, P in panels.items():
    pts = []
    for x in range(P["x0"] + 6, P["x1"] - 5):
        y = P["top"] + 5
        while y < P["bottom"] - 4:
            if px[x, y] < 150 and abs(y - P["zero"]) > 3:
                y1 = y
                while y1 < P["bottom"] - 4 and px[x, y1] < 150:
                    y1 += 1
                A = (x - P["ax0"]) / P["ppa"]
                p = (P["zero"] - 0.5 * (y + y1 - 1)) / P["ppk"]
                Pn = -p / P["PK"]
                artefact = (p > 20 and A < 0.7) or (abs(Pn) < 0.06 and 0.3 < A < 0.98) or A < 0.06 \
                    or (name == "thick" and A < 0.11 and 1.5 < Pn < 4.9)
                if not artefact:
                    pts.append((A, Pn))
                y = y1
            y += 1
    with open(os.path.join(out, "exp_%s.dat" % name), "w") as f:
        f.write("A P\n")
        for A, Pn in pts:
            f.write("%.4f %.4f\n" % (A, Pn))
    print(name, len(pts), "points")
