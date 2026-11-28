"""
Validation figure of the ring tests (pgfplots, two rows):
 (a)-(c) ring under external pressure against Flaherty, Keller, Rubinow (1972),
 (d)-(f) ring crushed between rigid plates against Roark and the rigid symmetry plane.

usage: python3 -I validation_figure.py <pressurized runs dir> <crushed runs dir> <output dir>
"""
import math
import os
import subprocess
import sys

PRESS, CRUSH_DIR, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)

E, NU = 1.0, 0.3
R_I, DELTA = 0.95, 1e-3
T, R = 1.0 - R_I, 0.5 * (1.0 + R_I)
D = E * T ** 3 / (12.0 * (1.0 - NU ** 2))
UNIT = D / (1.0 * R * R)


def rows(path):
    return [[float(x) for x in l.split()] for l in open(path) if not l.startswith("#")]


def ring(run):
    return rows(os.path.join(run, "ring_ring.txt"))


def southwell(rr):
    pts = [(r[1] / UNIT, (r[6] - r[5]) / 2) for r in rr if 1.5 <= r[1] / UNIT <= 2.9]
    xs = [a for s, a in pts]
    ys = [a / s for s, a in pts]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return 1.0 / (sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs))


def first_contact(rr):
    g = [(r[1] / UNIT, 2 * (R_I * (1 - DELTA) + r[3])) for r in rr]
    for (s0, g0), (s1, g1) in zip(g, g[1:]):
        if g0 > 0 and g1 <= 1e-4:
            return s0 + (s1 - s0) * g0 / (g0 - g1)


def interp(curve, x):
    for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
        if x0 <= x <= x1:
            w = (x - x0) / (x1 - x0) if x1 > x0 else 0.0
            return (1 - w) * y0 + w * y1
    return None


# ----- (a) load path, (b) convergence, (c) half == quarter ---------------------------------
levels = [2, 3, 4, 5]
n_cells = {L: 128 * 2 ** L for L in levels}   # elements along the full circumference
conv = []
for L in levels:
    rr = ring(os.path.join(PRESS, "fkr_half_L%d" % L))
    with open(os.path.join(OUT, "press_path_L%d.dat" % L), "w") as f:
        f.write("w s\n")
        for r in rr:
            f.write("%.8e %.8e\n" % (-r[3] / (R_I * (1 - DELTA)), r[1] / UNIT))
    conv.append((L, n_cells[L], southwell(rr), first_contact(rr)))
with open(os.path.join(OUT, "press_conv.dat"), "w") as f:
    f.write("L N scr sc\n")
    for L, N, scr, sc in conv:
        f.write("%d %d %.6f %.6f\n" % (L, N, scr, sc))
with open(os.path.join(OUT, "press_half_quarter.dat"), "w") as f:
    f.write("s diff\n")
    for L in (2, 3, 4, 5):
        pass
    h = [(r[1] / UNIT, r[3]) for r in ring(os.path.join(PRESS, "fkr_half_L4"))]
    q = [(r[1] / UNIT, r[3]) for r in ring(os.path.join(PRESS, "fkr_quarter_L4"))]
    qmap = {round(s, 9): u for s, u in q}
    for s, u in h:
        if s > 0 and round(s, 9) in qmap:
            f.write("%.6e %.6e\n" % (s, max(abs(u - qmap[round(s, 9)]) / R_I, 1e-16)))

# ----- (d) linear stiffness, (e) force, (f) half vs quarter --------------------------------
def roark(Ri):
    t, Rm = 1.0 - Ri, 0.5 * (1.0 + Ri)
    Ep, G, I = E / (1 - NU ** 2), E / (2 * (1 + NU)), t ** 3 / 12
    a, b = I / (t * Rm * Rm), 1.2 * Ep * I / (G * t * Rm * Rm)
    thick = 1.0 / ((((1 - a + b) * math.pi / 4) - 2 * (1 - a) ** 2 / math.pi) * Rm ** 3 / (Ep * I))
    return thick


def boundaries(run):
    out = []
    for w in rows(os.path.join(run, "ring_contact_boundaries.txt")):
        b, i = {}, 1
        while i + 3 < len(w):
            b[int(w[i])] = (w[i + 1], w[i + 2], w[i + 3])
            i += 4
        out.append((w[0], b))
    return out


lin = {}
for Ri in (0.9, 0.8):
    with open(os.path.join(OUT, "lin_R%s.dat" % Ri), "w") as f:
        f.write("N k\n")
        for L in (2, 3, 4, 5, 6):
            t, b = boundaries(os.path.join(CRUSH_DIR, "lin_R%s_L%d" % (Ri, L)))[-1]
            k = -2 * b[5][1] / 0.001
            lin[(Ri, L)] = k
            f.write("%d %.8e\n" % (32 * 2 ** L, k))
for name in ("half_al_L4", "quarter_L4"):
    with open(os.path.join(OUT, "crush_%s.dat" % name), "w") as f:
        f.write("d P\n")
        for t, b in boundaries(os.path.join(CRUSH_DIR, name)):
            if t > 0:
                f.write("%.8e %.8e\n" % (1.75 * t, -2 * b[5][1]))
for L in (2, 3, 4):
    h = [(1.75 * t, -2 * b[5][1]) for t, b in boundaries(os.path.join(CRUSH_DIR, "half_al_L%d" % L))]
    q = [(1.75 * t, -2 * b[5][1]) for t, b in boundaries(os.path.join(CRUSH_DIR, "quarter_L%d" % L))]
    Pmax = max(p for _, p in q)
    with open(os.path.join(OUT, "crush_diff_L%d.dat" % L), "w") as f:
        f.write("d diff\n")
        for k in range(2, 176):
            d = 1.75 * k / 175
            a, c = interp(h, d), interp(q, d)
            if a is not None and c is not None:
                f.write("%.6e %.6e\n" % (d, max(abs(a - c) / Pmax, 1e-12)))

k08, k09 = roark(0.8), roark(0.9)
L5 = conv[-1]
tex = r"""\documentclass[border=6pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,bm}
\usepackage{pgfplots}
\pgfplotsset{compat=1.17}
\usepgfplotslibrary{groupplots}
\definecolor{cblue}{HTML}{0072B2}
\definecolor{corange}{HTML}{D55E00}
\definecolor{cred}{HTML}{D90D0D}
\pgfplotsset{every axis/.append style={font=\small, label style={font=\small},
  tick label style={font=\footnotesize}, title style={font=\small\bfseries, align=center},
  legend style={font=\scriptsize, draw=none, fill=white, fill opacity=0.85, text opacity=1,
  legend cell align=left}, grid style={black!12}}}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[group style={group size=3 by 2, horizontal sep=2.0cm, vertical sep=2.3cm},
  width=6.4cm, height=5.2cm, grid=major]
%% (a)
\nextgroupplot[title={(a) Ring under external pressure:\\load path}, xlabel={crown deflection $w/R_i$},
  ylabel={$\sigma = p R_o R^2/D$}, xmin=0, xmax=1.08, ymin=0, ymax=8.3, legend style={at={(0.03,0.97)}, anchor=north west}, legend columns=2,
  ytick={0,2,3,4,5.247,6,8}, yticklabels={0,2,3,4,5.25,6,8}]
\addplot[black!45, densely dashed, domain=0:1.08, samples=2, forget plot] {3};
\addplot[cred, densely dashed, domain=0:1.08, samples=2, forget plot] {5.247};
\addplot[black!30, thick] table[x=w, y=s] {press_path_L2.dat}; \addlegendentry{$L=2$}
\addplot[black!55, thick] table[x=w, y=s] {press_path_L3.dat}; \addlegendentry{$L=3$}
\addplot[black!80, thick] table[x=w, y=s] {press_path_L4.dat}; \addlegendentry{$L=4$}
\addplot[cblue, very thick] table[x=w, y=s] {press_path_L5.dat}; \addlegendentry{$L=5$}
\node[anchor=north west, font=\scriptsize, text=black!60] at (axis cs:0.45,2.95) {buckling, $3D/R^3$};
\node[anchor=south west, font=\scriptsize, text=cred] at (axis cs:0.30,5.30) {first contact, FKR 5.247};
%% (b)
\nextgroupplot[title={(b) Critical pressures:\\mesh convergence}, xlabel={elements along the circumference},
  ylabel={$\sigma$}, xmode=log, log basis x=2, xmin=400, xmax=5000, ymin=2.8, ymax=5.6, legend style={at={(0.97,0.66)}, anchor=east},
  xtick={512,1024,2048,4096}, xticklabels={512,1024,2048,4096}]
\addplot[black!45, densely dashed, domain=400:5000, samples=2, forget plot] {3};
\addplot[cred, densely dashed, domain=400:5000, samples=2, forget plot] {5.247};
\addplot[cred, mark=*, thick] table[x=N, y=sc] {press_conv.dat}; \addlegendentry{first contact $\sigma_{\mathrm{c}}$}
\addplot[black!70, mark=square*, thick] table[x=N, y=scr] {press_conv.dat}; \addlegendentry{buckling $\sigma_{\mathrm{cr}}$ (Southwell)}
\node[anchor=north east, font=\scriptsize, align=right] at (rel axis cs:0.97,0.47) {$L=5$: $\sigma_{\mathrm{c}} = %.3f$ ($%+.1f\,\%%$)\\ $\sigma_{\mathrm{cr}} = %.3f$ ($%+.1f\,\%%$)};
%% (c)
\nextgroupplot[title={(c) Self-contact vs.\ rigid\\symmetry plane ($L=4$)}, xlabel={$\sigma = p R_o R^2/D$},
  ylabel={$|w_{\mathrm{half}} - w_{\mathrm{quarter}}|/R_i$}, ymode=log, xmin=0, xmax=8.2, ymin=1e-14, ymax=1e-4]
\addplot[cblue, thick] table[x=s, y=diff] {press_half_quarter.dat};
\addplot[cred, densely dashed, forget plot] coordinates {(5.247,1e-14) (5.247,1e-2)};
%% (d)
\nextgroupplot[title={(d) Crushed ring: linear stiffness}, xlabel={elements along the circumference},
  ylabel={$P/(E\,d)$}, xmode=log, log basis x=2, ymode=log, xmin=100, xmax=2400, ymin=2.5e-4, ymax=8e-2,
  legend style={at={(0.03,0.97)}, anchor=north west}, legend columns=2, xtick={128,256,512,1024,2048}, xticklabels={128,256,512,1024,2048}]
\addplot[corange, mark=*, thick] table[x=N, y=k] {lin_R0.8.dat}; \addlegendentry{$t/R = 0.22$}
\addplot[corange, densely dashed, domain=100:2400, samples=2] {%.6e}; \addlegendentry{Roark, thick ring}
\addplot[cblue, mark=square*, thick] table[x=N, y=k] {lin_R0.9.dat}; \addlegendentry{$t/R = 0.105$}
\addplot[cblue, densely dashed, domain=100:2400, samples=2] {%.6e}; \addlegendentry{Roark, thick ring}
%% (e)
\nextgroupplot[title={(e) Crushed ring:\\plate force ($L=4$)}, xlabel={plate approach $d$}, ylabel={$P/E$},
  xmode=log, ymode=log, xmin=0.008, xmax=1.8, ymin=3e-5, ymax=5, legend pos=north west]
\addplot[black!60, domain=0.008:0.5, samples=2] {%.6e*x}; \addlegendentry{Roark (linear)}
\addplot[corange, densely dashed, very thick] table[x=d, y=P] {crush_quarter_L4.dat}; \addlegendentry{quarter, rigid plane}
\addplot[cblue, thick] table[x=d, y=P] {crush_half_al_L4.dat}; \addlegendentry{half, self-contact}
%% (f)
\nextgroupplot[title={(f) Crushed ring: self-contact\\vs.\ rigid symmetry plane}, xlabel={plate approach $d$},
  ylabel={$|P_{\mathrm{half}} - P_{\mathrm{quarter}}|/P_{\max}$}, ymode=log, xmin=0, xmax=1.8, ymin=1e-9, ymax=1,
  legend pos=north west]
\addplot[black!35, thick] table[x=d, y=diff] {crush_diff_L2.dat}; \addlegendentry{$L=2$}
\addplot[black!60, thick] table[x=d, y=diff] {crush_diff_L3.dat}; \addlegendentry{$L=3$}
\addplot[cblue, thick] table[x=d, y=diff] {crush_diff_L4.dat}; \addlegendentry{$L=4$}
\end{groupplot}
\end{tikzpicture}
\end{document}
""" % (L5[3], 100 * (L5[3] / 5.247 - 1), L5[2], 100 * (L5[2] / 3 - 1), k08, k09, k08)
open(os.path.join(OUT, "ring_validation.tex"), "w").write(tex)
subprocess.run(["pdflatex", "-interaction=batchmode", "-halt-on-error", "ring_validation.tex"], cwd=OUT, check=True)
subprocess.run(["pdftoppm", "-png", "-r", "170", "-singlefile", "ring_validation.pdf", "ring_validation"], cwd=OUT, check=True)
print("written", os.path.join(OUT, "ring_validation.pdf"))
for L, N, scr, sc in conv:
    print("L=%d N=%d sigma_cr %.4f sigma_c %.4f" % (L, N, scr, sc))
for Ri, k in ((0.8, k08), (0.9, k09)):
    print("Roark R_i=%.1f %.5e, L6 %.5e (%+.2f %%)" % (Ri, k, lin[(Ri, 6)], 100 * (lin[(Ri, 6)] / k - 1)))
