"""
Comparison of the PressurizedRing simulations of the silicone tubes of Bertram (1987) with the
measured salient points of the pressure-area relation (Table 1 of C. D. Bertram, The effects of
wall thickness, axial strain and end proximity on the pressure-area relation of collapsible tubes,
J. Biomech. 20 (1987) 863-876; tube mid-point, axial loads T+0, T+2, T+4).

Normalization as in the paper: P = -p_TM / P_K, P_K = D / R^3, D = E h^3 / (12 (1 - nu^2)), R the
logarithmic mean radius; areas normalized by the area at zero transmural pressure. Buckling point:
intersection of the straight segments of the pressure-area curve on either side of the knee;
contact: first opposite-wall contact.

usage: python3 -I bertram_comparison.py <runs directory> <output directory> [levels, e.g. 3,4,5]
"""
import math
import os
import subprocess
import sys

RUNS, OUT = sys.argv[1:3]
LEVELS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "3,4,5").split(",")]
os.makedirs(OUT, exist_ok=True)

NU = 0.423
TUBES = {
    "thin": dict(ratio=0.737705, delta=0.01887, h_over_R=0.304, E=3.8,
                 exp={0: (0.94, 3.01, 0.173, 3.32), 2: (0.94, 2.90, 0.171, 3.25), 4: (0.94, 2.67, 0.173, 3.16)}),
    "thick": dict(ratio=0.668394, delta=0.01863, h_over_R=0.403, E=4.0,
                  exp={0: (0.90, 2.73, 0.160, 2.76), 2: (0.91, 2.68, 0.160, 2.71), 4: (0.90, 2.58, 0.188, 2.62)}),
}


def p_k(ratio):
    a, b = ratio, 1.0
    h = b - a
    R = h / math.log(b / a)
    return h ** 3 / (12.0 * (1.0 - NU ** 2)) / R ** 3


def rows(path):
    return [[float(x) for x in l.split()] for l in open(path) if not l.startswith("#")]


def linear_fit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    k = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return k, my - k * mx


def analyse(tube, L, run=None):
    t = TUBES[tube]
    PK = p_k(t["ratio"])
    rr = rows(os.path.join(RUNS, run or "%s_L%d" % (tube, L), "ring_ring.txt"))
    A0 = rr[0][-1]
    curve = [(r[-1] / A0, r[1] / PK) for r in rr]           # (A / A0, P)
    # first opposite-wall contact: gap of the inner crowns 2 (R_i (1 - delta) + u_y) = 0
    a_i = t["ratio"] * (1.0 - t["delta"])
    contact = None
    for r0, r1 in zip(rr, rr[1:]):
        g0, g1 = 2 * (a_i + r0[3]), 2 * (a_i + r1[3])
        if g0 > 0 and g1 <= 1e-6:
            w = g0 / (g0 - g1)
            contact = ((1 - w) * r0[-1] / A0 + w * r1[-1] / A0, ((1 - w) * r0[1] + w * r1[1]) / PK)
            break
    # knee: straight prebuckling segment (A as a function of P for P in [0.5, 1.5]) and straight
    # postbuckling segment (P as a function of A between A_c + 0.25 (1 - A_c) and A_c +
    # 0.6 (1 - A_c)), intersection
    pre = [(a, p) for a, p in curve if 0.5 <= p <= 1.5]
    ka, ba = linear_fit([p for _, p in pre], [a for a, _ in pre])       # A = ka P + ba
    A_c = contact[0]
    lo, hi = A_c + 0.25 * (1 - A_c), A_c + 0.6 * (1 - A_c)
    post = [(a, p) for a, p in curve if lo <= a <= hi]
    kp, bp = linear_fit([a for a, _ in post], [p for _, p in post])     # P = kp A + bp
    # A = ka (kp A + bp) + ba
    A_b = (ka * bp + ba) / (1 - ka * kp)
    P_b = kp * A_b + bp
    return curve, (A_b, P_b), contact, (ka, ba, kp, bp, lo, hi)


results = {}
for tube in TUBES:
    for L in LEVELS:
        if os.path.exists(os.path.join(RUNS, "%s_L%d" % (tube, L), "ring_ring.txt")):
            results[(tube, L)] = analyse(tube, L)

print("tube   L   A_b      P_b      A_c      P_c        experiment T+0 (A_b, P_b, A_c, P_c)")
for (tube, L), (curve, knee, contact, fit) in sorted(results.items()):
    e = TUBES[tube]["exp"][0]
    print("%-6s %d   %.4f   %.4f   %.4f   %.4f     %.2f, %.2f, %.3f, %.2f" %
          (tube, L, knee[0], knee[1], contact[0], contact[1], *e))

# ----- figure -----
for (tube, L), (curve, knee, contact, fit) in results.items():
    with open(os.path.join(OUT, "%s_L%d.dat" % (tube, L)), "w") as f:
        f.write("A P\n")
        for a, p in curve:
            f.write("%.8e %.8e\n" % (a, p))
Lf = max(LEVELS)
plots = []
for col, tube in enumerate(("thin", "thick")):
    t = TUBES[tube]
    if (tube, Lf) not in results:
        continue
    curve, knee, contact, (ka, ba, kp, bp, lo, hi) = results[(tube, Lf)]
    exp_b = " ".join("(%.3f,%.3f)" % (v[0], v[1]) for v in t["exp"].values())
    exp_c = " ".join("(%.3f,%.3f)" % (v[2], v[3]) for v in t["exp"].values())
    e0 = t["exp"][0]
    levels_plots = "\n".join(
        r"\addplot[black!%d, thick] table[x=A, y=P] {%s_L%d.dat}; \addlegendentry{FE, $L=%d$}" % (25 + 20 * i, tube, L, L)
        for i, L in enumerate(sorted(L for (tb, L) in results if tb == tube and L != Lf)))
    plots.append(r"""\nextgroupplot[title={(%s) %s wall, $h/R = %.3f$}, xlabel={area $A/A_0$}, ylabel={$-p_{\mathrm{TM}}/P_K$},
  xmin=0, xmax=1.05, ymin=-0.3, ymax=8.3, legend style={at={(0.35,0.03)}, anchor=south west}, grid=major]
%s
\addplot[cblue, very thick] table[x=A, y=P] {%s_L%d.dat}; \addlegendentry{FE, $L=%d$ (plane strain)}
\addplot[black!45, dashed, domain=%.3f:1.03, samples=2, forget plot] {%.6f*x + %.6f};
\addplot[black!45, dashed, domain=0:8, samples=2, variable=\p, forget plot] ({%.6f*\p + %.6f}, {\p});
\addplot[only marks, mark=square*, mark size=2.6pt, black!70] coordinates {(%.4f,%.4f)}; \addlegendentry{FE knee (construction of Bertram)}
\addplot[only marks, mark=*, mark size=2.6pt, cblue] coordinates {(%.4f,%.4f)}; \addlegendentry{FE first contact}
\addplot[only marks, mark=square, mark size=3.4pt, corange, very thick] coordinates {%s}; \addlegendentry{experiment: buckling (T+0, T+2, T+4)}
\addplot[only marks, mark=o, mark size=3.4pt, cred, very thick] coordinates {%s}; \addlegendentry{experiment: first contact}
""" % ("ab"[col], "Thinner" if tube == "thin" else "Thicker", t["h_over_R"], levels_plots, tube, Lf, Lf,
       max(0.0, lo - 0.25), kp, bp, ka, ba, knee[0], knee[1], contact[0], contact[1], exp_b, exp_c))

tex = r"""\documentclass[border=6pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath}
\usepackage{pgfplots}
\pgfplotsset{compat=1.17}
\usepgfplotslibrary{groupplots}
\definecolor{cblue}{HTML}{0072B2}
\definecolor{corange}{HTML}{D55E00}
\definecolor{cred}{HTML}{D90D0D}
\pgfplotsset{every axis/.append style={font=\small, label style={font=\small}, tick label style={font=\footnotesize},
  title style={font=\small\bfseries}, legend style={font=\scriptsize, draw=none, fill=white, fill opacity=0.85,
  text opacity=1, legend cell align=left}, grid style={black!12}}}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1, horizontal sep=2.2cm}, width=8.4cm, height=7.0cm]
""" + "\n".join(plots) + r"""
\end{groupplot}
\end{tikzpicture}
\end{document}
"""
open(os.path.join(OUT, "bertram_comparison.tex"), "w").write(tex)
subprocess.run(["pdflatex", "-interaction=batchmode", "-halt-on-error", "bertram_comparison.tex"], cwd=OUT, check=True)
subprocess.run(["pdftoppm", "-png", "-r", "170", "-singlefile", "bertram_comparison.pdf", "bertram_comparison"], cwd=OUT, check=True)
print("written", os.path.join(OUT, "bertram_comparison.pdf"))
