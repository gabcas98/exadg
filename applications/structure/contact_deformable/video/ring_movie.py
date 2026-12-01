"""
Paper-like videos of the ring validation cases (PressurizedRing, CrushedRing).

VTK renders the deformed ring (full ring: the half-ring model mirrored at x = 0), LaTeX/pgfplots
composes each frame (title, formulas, load path with the theoretical values, contact length,
color bar, validation box), pdftoppm rasterizes it to 1920 x 1080, ffmpeg encodes the video.

usage: python3 -I ring_movie.py <case: pressurized | crushed> <half run directory>
                                <quarter run directory> <work directory> <output .mp4>
                                [n_frames=150]
"""
import glob
import math
import os
import subprocess
import sys

import vtk

CASE, HALF, QUARTER, WORK, OUTPUT = sys.argv[1:6]
N_FRAMES = int(sys.argv[6]) if len(sys.argv) > 6 else 150
os.makedirs(WORK, exist_ok=True)

if CASE == "pressurized":
    R_I, DELTA = 0.95, 1e-3
    T, R = 1.0 - R_I, 0.5 * (1.0 + R_I)
    D = T ** 3 / (12.0 * (1.0 - 0.3 ** 2))
    UNIT = D / (1.0 * R * R)                 # sigma = p R_o R^2 / D
    VIEW = (-1.85, 1.85, -1.18, 1.18)
else:
    R_I, DELTA = 0.8, 0.0
    CRUSH = 1.75
    VIEW = (-1.85, 1.85, -1.18, 1.18)

VIRIDIS = [(0.000, (0.267, 0.005, 0.329)), (0.125, (0.283, 0.141, 0.458)),
           (0.250, (0.254, 0.265, 0.530)), (0.375, (0.207, 0.372, 0.553)),
           (0.500, (0.164, 0.471, 0.558)), (0.625, (0.128, 0.567, 0.551)),
           (0.750, (0.135, 0.659, 0.518)), (0.875, (0.267, 0.749, 0.441)),
           (1.000, (0.993, 0.906, 0.144))]
IMAGE_W, IMAGE_H = 1640, 1045


def rows(path, skip_comment=True):
    out = []
    for line in open(path):
        if skip_comment and line.startswith("#"):
            continue
        out.append([float(x) for x in line.split()])
    return out


def rigid_table(run):
    """time -> {boundary id: (force x, force y, active area)} of the rigid contact boundaries"""
    out = []
    path = os.path.join(run, "ring_contact_boundaries.txt")
    if not os.path.exists(path):
        return out
    for w in rows(path):
        b, i = {}, 1
        while i + 3 < len(w):
            b[int(w[i])] = (w[i + 1], w[i + 2], w[i + 3])
            i += 4
        out.append((w[0], b))
    return out


def rigid_single(run):
    """time -> (force, area) of the only rigid contact boundary (ring_contact.txt)"""
    return [(w[0], w[3]) for w in rows(os.path.join(run, "ring_contact.txt"))]


def deformable(run):
    return [(w[0], w[4]) for w in rows(os.path.join(run, "ring_contact_deformable.txt"))]


# ---------------------------------------------------------------------------------------------
# curves: load parameter, response quantity of panel (b), contact length of panel (c)
# ---------------------------------------------------------------------------------------------
def curves(run, half):
    if CASE == "pressurized":
        # gap between the opposite inner crowns 2 (R_i (1 - delta) + u_y) (symmetry)
        ring = rows(os.path.join(run, "ring_ring.txt"))
        A0 = ring[0][-1]
        return [(r[1] / UNIT, r[-1] / A0, max(2.0 * (R_I * (1.0 - DELTA) + r[3]), 0.0) / R)
                for r in ring]
    table = rigid_table(run)
    if half:
        contact = [a for _, a in deformable(run)]
        inner = None
    out = []
    for k, (t, b) in enumerate(table):
        P = -2.0 * b[5][1]
        c = contact[k] if half else 2.0 * b[21][2]
        out.append((CRUSH * t, P, c / 0.9))
    return out


log = open(HALF.rstrip("/") + ".log").read()
import re
DOFS = re.search(r"Degrees of freedom\s+=\s+(\d+)", log).group(1)
NPROC = re.search(r"Number of MPI processes\s+=\s+(\d+)", log).group(1)
DOFS = "{:,}".format(int(DOFS)).replace(",", r"\,")

half_curve = curves(HALF, True)
quarter_curve = curves(QUARTER, False)
n_states = len(half_curve)

# frames: uniform in the arc length of the normalized curve (smooth motion through the collapse)
if CASE == "pressurized":
    scale = (8.0, 0.8, max(c for _, _, c in half_curve) or 1.0)
else:
    scale = (CRUSH, 1.0, max(c for _, _, c in half_curve) or 1.0)


def coordinate(state):
    load, y, c = state
    if CASE == "crushed":
        y = math.log10(max(y, 1e-5)) / 5.0
    return (load / scale[0], y / scale[1], c / scale[2])


s = [0.0]
for a, b in zip(half_curve, half_curve[1:]):
    pa, pb = coordinate(a), coordinate(b)
    s.append(s[-1] + math.dist(pa, pb))
frames = []
for i in range(N_FRAMES):
    target = s[-1] * i / (N_FRAMES - 1)
    k = min(range(n_states), key=lambda j: abs(s[j] - target))
    frames.append(k)


# ---------------------------------------------------------------------------------------------
# VTK: deformed full ring
# ---------------------------------------------------------------------------------------------
def read_state(k):
    path = sorted(glob.glob(os.path.join(HALF, "vtu", "ring_%04d.pvtu" % k)))[0]
    reader = vtk.vtkXMLPUnstructuredGridReader()
    reader.SetFileName(path)
    reader.Update()
    return reader.GetOutput()


def is_inner(X):
    return abs(math.hypot(X[0] / (1.0 + DELTA), X[1] / (1.0 - DELTA)) - R_I) < 1e-6


def is_outer(X):
    return abs(math.hypot(X[0] / (1.0 + DELTA), X[1] / (1.0 - DELTA)) - 1.0) < 1e-6


def ring_actors(grid, umax, load):
    u = grid.GetPointData().GetArray("displacement")
    points = vtk.vtkPoints()
    scalars = vtk.vtkDoubleArray()
    n = grid.GetNumberOfPoints()
    contact, plate_contact, inner_ref, outer_ref = [], [], [], []
    plate = (1.0 - 0.5 * CRUSH * load) if CASE == "crushed" else None
    for mirror in (1.0, -1.0):
        for i in range(n):
            X = grid.GetPoint(i)
            d = u.GetTuple3(i)
            x, y = X[0] + d[0], X[1] + d[1]
            points.InsertNextPoint(mirror * x, y, 0.0)
            scalars.InsertNextValue(math.hypot(d[0], d[1]))
            if is_inner(X):
                inner_ref.append((mirror * X[0], X[1]))
                # self-contact on the symmetry line y = 0 (gap 2 |y|)
                if abs(X[1]) > 1e-9 and abs(y) < 1e-5:
                    contact.append((mirror * x, y))
            elif is_outer(X):
                outer_ref.append((mirror * X[0], X[1]))
                if plate is not None and abs(y) > plate - 5e-5:
                    plate_contact.append((mirror * x, y))
    cells = vtk.vtkCellArray()
    for mirror_offset in (0, n):
        for c in range(grid.GetNumberOfCells()):
            ids = grid.GetCell(c).GetPointIds()
            cells.InsertNextCell(4)
            for j in range(4):
                cells.InsertCellPoint(ids.GetId(j) + mirror_offset)
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    poly.GetPointData().SetScalars(scalars)
    ctf = vtk.vtkColorTransferFunction()
    for t, rgb in VIRIDIS:
        ctf.AddRGBPoint(t * umax, *rgb)
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    mapper.SetLookupTable(ctf)
    mapper.SetScalarRange(0.0, umax)
    mapper.SetColorModeToMapScalars()
    mapper.InterpolateScalarsBeforeMappingOn()
    body = vtk.vtkActor()
    body.SetMapper(mapper)
    body.GetProperty().SetLighting(False)
    actors = [body]

    def curve(pts, color, width, z):
        pts = sorted(pts, key=lambda p: math.atan2(p[1], p[0]))
        pts.append(pts[0])
        vp = vtk.vtkPoints()
        line = vtk.vtkPolyLine()
        line.GetPointIds().SetNumberOfIds(len(pts))
        for j, (x, y) in enumerate(pts):
            vp.InsertNextPoint(x, y, z)
            line.GetPointIds().SetId(j, j)
        ca = vtk.vtkCellArray()
        ca.InsertNextCell(line)
        pd = vtk.vtkPolyData()
        pd.SetPoints(vp)
        pd.SetLines(ca)
        m = vtk.vtkPolyDataMapper()
        m.SetInputData(pd)
        a = vtk.vtkActor()
        a.SetMapper(m)
        a.GetProperty().SetColor(*color)
        a.GetProperty().SetLineWidth(width)
        a.GetProperty().SetLighting(False)
        return a

    def dedup(pts):
        return list({(round(x, 9), round(y, 9)) for x, y in pts})

    actors.append(curve(dedup(inner_ref), (0.62, 0.62, 0.62), 2.0, -0.1))
    actors.append(curve(dedup(outer_ref), (0.62, 0.62, 0.62), 2.0, -0.1))

    def dots(pts, color, size):
        vp = vtk.vtkPoints()
        verts = vtk.vtkCellArray()
        for x, y in pts:
            verts.InsertNextCell(1)
            verts.InsertCellPoint(vp.InsertNextPoint(x, y, 0.2))
        pd = vtk.vtkPolyData()
        pd.SetPoints(vp)
        pd.SetVerts(verts)
        m = vtk.vtkPolyDataMapper()
        m.SetInputData(pd)
        a = vtk.vtkActor()
        a.SetMapper(m)
        a.GetProperty().SetColor(*color)
        a.GetProperty().SetPointSize(size)
        a.GetProperty().SetRenderPointsAsSpheres(True)
        a.GetProperty().SetLighting(False)
        return a

    if contact:
        actors.append(dots(dedup(contact), (0.85, 0.05, 0.05), 11))
    if plate is not None:
        for sign in (1.0, -1.0):
            src = vtk.vtkPlaneSource()
            y0, y1 = sign * plate, sign * (plate + 0.06)
            src.SetOrigin(-1.8, min(y0, y1), 0.1)
            src.SetPoint1(1.8, min(y0, y1), 0.1)
            src.SetPoint2(-1.8, max(y0, y1), 0.1)
            m = vtk.vtkPolyDataMapper()
            m.SetInputConnection(src.GetOutputPort())
            a = vtk.vtkActor()
            a.SetMapper(m)
            a.GetProperty().SetColor(0.30, 0.30, 0.30)
            a.GetProperty().SetLighting(False)
            actors.append(a)
        if plate_contact:
            actors.append(dots(dedup(plate_contact), (0.84, 0.37, 0.0), 8))
    return actors, len(dedup(contact))


def render_ring(k, umax, load, path):
    grid = read_state(k)
    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetSize(IMAGE_W, IMAGE_H)
    window.SetMultiSamples(8)
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)
    window.AddRenderer(renderer)
    actors, n_contact = ring_actors(grid, umax, load)
    for a in actors:
        renderer.AddActor(a)
    xmin, xmax, ymin, ymax = VIEW
    camera = renderer.GetActiveCamera()
    camera.ParallelProjectionOn()
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    camera.SetFocalPoint(cx, cy, 0.0)
    camera.SetPosition(cx, cy, 5.0)
    camera.SetViewUp(0.0, 1.0, 0.0)
    camera.SetParallelScale(0.5 * max(ymax - ymin, (xmax - xmin) * IMAGE_H / IMAGE_W))
    window.Render()
    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(window)
    w2i.ReadFrontBufferOff()
    w2i.Update()
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(path)
    writer.SetInputConnection(w2i.GetOutputPort())
    writer.Write()
    window.Finalize()
    return n_contact


def max_displacement(k):
    grid = read_state(k)
    u = grid.GetPointData().GetArray("displacement")
    return max(math.hypot(*u.GetTuple3(i)[:2]) for i in range(grid.GetNumberOfPoints()))


# ---------------------------------------------------------------------------------------------
# LaTeX frames
# ---------------------------------------------------------------------------------------------
def write_dat(path, curve):
    with open(path, "w") as f:
        f.write("load y c\n")
        for load, y, c in curve:
            f.write("%.8e %.8e %.8e\n" % (load, max(y, 1e-12), c))


write_dat(os.path.join(WORK, "half.dat"), half_curve)
write_dat(os.path.join(WORK, "quarter.dat"), quarter_curve)

PREAMBLE = r"""\documentclass[border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,bm}
\usepackage{pgfplots}
\pgfplotsset{compat=1.17}
\definecolor{cblue}{HTML}{0072B2}
\definecolor{corange}{HTML}{D55E00}
\definecolor{cred}{HTML}{D90D0D}
\definecolor{cgray}{gray}{0.55}
\pgfplotsset{every axis/.append style={font=\fontsize{12}{14}\selectfont,
  label style={font=\fontsize{13}{15}\selectfont}, tick label style={font=\fontsize{12}{14}\selectfont},
  legend style={font=\fontsize{11.5}{13}\selectfont, draw=none, fill=white, fill opacity=0.85,
  text opacity=1, legend cell align=left}, axis line style={black!80}, tick style={black!80},
  grid style={black!12}}}
\begin{document}
\begin{tikzpicture}[x=1in, y=1in]
\fill[white] (0,0) rectangle (16,9);
"""

if CASE == "pressurized":
    TITLE = r"Collapse of an elastic ring under external pressure"
    SUBTITLE = (r"Thin ring ($t/R = 0.051$, plane strain, neo-Hookean) under a follower pressure $p$; "
                r"self-contact of the inner surface: augmented Lagrangian, smoothed master surface, Verlet search")
    SUBTITLE2 = r"Half-ring model (mirrored), $Q_1$, %s DoFs, %s MPI processes; reference: Flaherty, Keller \& Rubinow, SIAM J. Appl. Math. 23 (1972)"
    LOAD_LABEL = r"$\sigma = p R_o R^2/D$"
else:
    TITLE = r"Self-contact of a ring crushed between rigid plates"
    SUBTITLE = (r"Ring $0.8 \le |\bm X| \le 1$ (plane strain, neo-Hookean), frictionless rigid plates (Nitsche); "
                r"self-contact of the inner surface: augmented Lagrangian, smoothed master surface, Verlet search")
    SUBTITLE2 = r"Half-ring model (mirrored), $Q_1$, %s DoFs, %s MPI process; references: Roark (thick ring, linear range), quarter ring with rigid symmetry plane"


def frame_tex(index, k, umax, png, n_contact):
    load, y, c = half_curve[k]
    t = []
    t.append(PREAMBLE)
    t.append(r"\node[anchor=north west, font=\fontsize{25}{30}\selectfont\bfseries] at (0.35,8.78) {%s};" % TITLE)
    t.append(r"\node[anchor=north west, text width=15.2in, align=left, text=black!62, font=\fontsize{12.5}{15.5}\selectfont] at (0.35,8.26) {%s\\ %s};" % (SUBTITLE, SUBTITLE2 % (DOFS, NPROC)))
    if CASE == "pressurized":
        t.append(r"\node[anchor=north east, font=\fontsize{24}{28}\selectfont] at (15.65,8.78) {$\sigma = %.2f$};" % load)
    else:
        t.append(r"\node[anchor=north east, font=\fontsize{24}{28}\selectfont] at (15.65,8.78) {$d = %.3f$};" % load)
    # panel (a)
    t.append(r"\node[anchor=north west, font=\fontsize{15.5}{18}\selectfont\bfseries] at (0.35,7.48) {(a)\quad Deformed configuration};")
    t.append(r"\node[anchor=north west, inner sep=0] at (0.35,7.12) {\includegraphics[width=7.6in]{%s}};" % png)
    # color bar (vertical, right of the ring)
    t.append(r"""\begin{axis}[at={(8.0in,2.45in)}, anchor=south west, hide axis, scale only axis, width=0.01in, height=4.2in,
  xmin=0, xmax=1, ymin=0, ymax=1, colormap/viridis, point meta min=0, point meta max=%.4f,
  colorbar right, colorbar style={at={(0,0)}, anchor=south west, width=0.17in, height=4.2in,
  ylabel={displacement magnitude $|\bm u|$}, ylabel style={rotate=0}, ytick distance=%.2f,
  /pgf/number format/fixed, /pgf/number format/precision=2}]
\addplot[draw=none] coordinates {(0,0)};
\end{axis}""" % (umax, 0.25 if umax > 0.6 else 0.1))
    # legend row below the ring
    y_leg = 1.86
    t.append(r"\draw[cgray, line width=1.1pt] (0.45,%.2f) -- (0.85,%.2f); \node[anchor=west, font=\fontsize{12}{14}\selectfont] at (0.9,%.2f) {reference configuration};" % (y_leg, y_leg, y_leg))
    t.append(r"\fill[cred] (3.05,%.2f) circle (0.045); \node[anchor=west, font=\fontsize{12}{14}\selectfont] at (3.15,%.2f) {self-contact (%d nodes)};" % (y_leg, y_leg, n_contact))
    if CASE == "crushed":
        t.append(r"\fill[corange] (5.35,%.2f) circle (0.035); \node[anchor=west, font=\fontsize{12}{14}\selectfont] at (5.45,%.2f) {plate contact};" % (y_leg, y_leg))
        t.append(r"\fill[black!70] (6.75,%.2f) rectangle (7.1,%.2f); \node[anchor=west, font=\fontsize{12}{14}\selectfont] at (7.15,%.2f) {rigid plates};" % (y_leg - 0.04, y_leg + 0.04, y_leg))
    else:
        t.append(r"\node[anchor=west, font=\fontsize{12}{14}\selectfont, text=black!62] at (5.6,%.2f) {mirrored half-ring model};" % y_leg)
    # right column: (b) and (c)
    cur = r"\def\cur{%d}" % k
    t.append(cur)
    filt = r"x filter/.code={\ifnum\coordindex>\cur\relax\def\pgfmathresult{nan}\fi}"
    if CASE == "pressurized":
        t.append(r"\node[anchor=north west, font=\fontsize{15.5}{18}\selectfont\bfseries] at (9.0,7.48) {(b)\quad Pressure--area relation};")
        t.append(r"""\begin{axis}[at={(9.75in,4.42in)}, anchor=south west, scale only axis, width=5.75in, height=2.55in,
  xmin=0.15, xmax=1.03, ymin=0, ymax=8.4, xlabel={lumen area $A/A_0$}, ylabel={$\sigma = p R_o R^2/D$},
  ytick={0,2,3,4,5.247,6,8}, yticklabels={0,2,3,4,5.25,6,8}, grid=major, legend pos=north east, unbounded coords=jump]
\addplot[black!45, line width=1pt, densely dashed, domain=0.15:1.03, samples=2] {3};
\addplot[cred, line width=1pt, densely dashed, domain=0.15:1.03, samples=2] {5.247};
\node[anchor=south west, font=\fontsize{11}{13}\selectfont, text=black!60, fill=white, inner sep=1pt] at (axis cs:0.17,3.05) {buckling of the ring, $\sigma_{\mathrm{cr}} = 3$ (classical, $3D/R^3$)};
\node[anchor=south west, font=\fontsize{11}{13}\selectfont, text=cred, fill=white, inner sep=1pt] at (axis cs:0.17,5.30) {first contact, $\sigma_{\mathrm{c}} = 5.247$ (Flaherty et al.)};
\addplot[black!22, line width=2.2pt] table[x=y, y=load] {half.dat};
\addplot[corange, line width=1.2pt, densely dashed] table[x=y, y=load] {quarter.dat};
\addplot[cblue, line width=2.6pt, %s] table[x=y, y=load] {half.dat};
\addplot[only marks, mark=*, mark size=4pt, cred] coordinates {(%.6f,%.6f)};
\end{axis}""" % (filt, y, load))
        t.append(r"\node[anchor=north west, font=\fontsize{15.5}{18}\selectfont\bfseries] at (9.0,3.72) {(c)\quad Gap between the opposite inner crowns};")
        t.append(r"""\begin{axis}[at={(9.75in,0.62in)}, anchor=south west, scale only axis, width=5.75in, height=2.45in,
  xmin=0, xmax=8.2, ymin=0, ymax=%.3f, xlabel={$\sigma = p R_o R^2/D$}, ylabel={inner gap $g/R$},
  xtick={0,2,3,4,5.247,6,8}, xticklabels={0,2,3,4,5.25,6,8}, grid=major, legend pos=north east, unbounded coords=jump]
\addplot[black!22, line width=2.2pt, forget plot] table[x=load, y=c] {half.dat};
\addplot[draw=cred, line width=1.2pt, densely dashed] coordinates {(5.247,0) (5.247,2.2)};
\addlegendentry{first contact (Flaherty et al.)}
\addplot[corange, line width=1.2pt, densely dashed] table[x=load, y=c] {quarter.dat};
\addlegendentry{quarter ring, rigid symmetry plane}
\addplot[cblue, line width=2.6pt, %s] table[x=load, y=c] {half.dat};
\addlegendentry{half ring, self-contact}
\addplot[only marks, mark=*, mark size=4pt, cred, forget plot] coordinates {(%.6f,%.6f)};
\end{axis}""" % (2.05, filt, load, c))
        box = (r"\begin{tabular}{@{}l@{\hspace{1.6em}}l@{\hspace{1.6em}}l@{}}"
               r"\textbf{Validation} & theory & finite elements ($L=5$, 4096 el.)\\[1pt] \hline\rule{0pt}{13pt}"
               r"buckling pressure $\sigma_{\mathrm{cr}}$ & $3$ (classical ring) & $3.082$ \;($+2.7\,\%$, Southwell)\\"
               r"first contact $\sigma_{\mathrm{c}}$ & $5.247$ (Flaherty et al.) & $5.215$ \;($-0.6\,\%$)\\"
               r"linear range & Lam\'e solution & error $< 10^{-4}$\\"
               r"self-contact vs.\ symmetry plane & identical & $|\Delta w|/R < 10^{-6}$"
               r"\end{tabular}")
    else:
        t.append(r"\node[anchor=north west, font=\fontsize{15.5}{18}\selectfont\bfseries] at (9.0,7.48) {(b)\quad Plate force};")
        t.append(r"""\begin{axis}[at={(9.75in,4.42in)}, anchor=south west, scale only axis, width=5.75in, height=2.55in,
  xmode=log, ymode=log, xmin=0.008, xmax=1.8, ymin=3e-5, ymax=5, xlabel={plate approach $d$},
  ylabel={$P/E$ (per unit depth)}, grid=major, legend pos=north west, unbounded coords=jump]
\addplot[black!22, line width=2.2pt, forget plot] table[x=load, y=y] {half.dat};
\addplot[black!60, line width=1.1pt, domain=0.008:0.5, samples=2] {6.2088e-3*x};
\addlegendentry{linear theory (Roark, thick ring)}
\addplot[corange, line width=1.2pt, densely dashed] table[x=load, y=y] {quarter.dat};
\addlegendentry{quarter ring, rigid symmetry plane}
\addplot[cblue, line width=2.6pt, %s] table[x=load, y=y] {half.dat};
\addlegendentry{half ring, self-contact}
\addplot[only marks, mark=*, mark size=4pt, cred, forget plot] coordinates {(%.6f,%.6e)};
\end{axis}""" % (filt, max(load, 0.008), max(y, 3e-5)))
        t.append(r"\node[anchor=north west, font=\fontsize{15.5}{18}\selectfont\bfseries] at (9.0,3.72) {(c)\quad Inner contact length};")
        t.append(r"""\begin{axis}[at={(9.75in,0.62in)}, anchor=south west, scale only axis, width=5.75in, height=2.45in,
  xmin=0, xmax=1.8, ymin=0, ymax=%.3f, xlabel={plate approach $d$}, ylabel={contact length $2a/R$},
  grid=major, legend pos=north west, unbounded coords=jump]
\addplot[black!22, line width=2.2pt, forget plot] table[x=load, y=c] {half.dat};
\addplot[corange, line width=1.2pt, densely dashed] table[x=load, y=c] {quarter.dat};
\addlegendentry{quarter ring, rigid symmetry plane}
\addplot[cblue, line width=2.6pt, %s] table[x=load, y=c] {half.dat};
\addlegendentry{half ring, self-contact}
\addplot[only marks, mark=*, mark size=4pt, cred, forget plot] coordinates {(%.6f,%.6f)};
\end{axis}""" % (1.15 * scale[2], filt, load, c))
        box = (r"\begin{tabular}{@{}l@{\hspace{1.6em}}l@{\hspace{1.6em}}l@{}}"
               r"\textbf{Validation} & reference & finite elements ($L=6$)\\[1pt] \hline\rule{0pt}{13pt}"
               r"linear stiffness, $t/R = 0.22$ & Roark $6.21\cdot10^{-3}$ & $6.16\cdot10^{-3}$ \;($-0.7\,\%$)\\"
               r"linear stiffness, $t/R = 0.105$ & Roark $7.040\cdot10^{-4}$ & $7.039\cdot10^{-4}$ \;($-0.01\,\%$)\\"
               r"self-contact vs.\ symmetry plane & identical & $|\Delta P|/P_{\max} \le 10^{-5}$\\"
               r"& & (outside the snap-through)"
               r"\end{tabular}")
    t.append(r"\node[anchor=north west, draw=black!25, rounded corners=2pt, inner sep=7pt, font=\fontsize{11.5}{14.5}\selectfont] at (0.35,1.58) {%s};" % box)
    t.append(r"\end{tikzpicture}" + "\n" + r"\end{document}" + "\n")
    path = os.path.join(WORK, "frame_%04d.tex" % index)
    open(path, "w").write("\n".join(t))
    return path


umax = max_displacement(n_states - 1)
umax = math.ceil(umax * 20.0) / 20.0
texs = []
for index, k in enumerate(frames):
    png = "ring_%04d.png" % index
    load_factor = half_curve[k][0] / CRUSH if CASE == "crushed" else 0.0
    n_contact = render_ring(k, umax, load_factor, os.path.join(WORK, png))
    texs.append(frame_tex(index, k, umax, png, n_contact))
print("rendered", len(texs), "ring images; umax", umax, flush=True)

# compile and rasterize (6 at a time), 16 in x 9 in at 120 dpi = 1920 x 1080
def compile_frame(tex):
    name = os.path.splitext(os.path.basename(tex))[0]
    subprocess.run(["pdflatex", "-interaction=batchmode", "-halt-on-error", name + ".tex"], cwd=WORK,
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["pdftoppm", "-png", "-r", "120", "-singlefile", name + ".pdf", name], cwd=WORK,
                   check=True)


import concurrent.futures
with concurrent.futures.ThreadPoolExecutor(6) as pool:
    list(pool.map(compile_frame, texs))

# hold the first frame 0.5 s and the last 2.5 s at 15 frames per second
seq = os.path.join(WORK, "seq")
os.makedirs(seq, exist_ok=True)
order = [0] * 8 + list(range(len(texs))) + [len(texs) - 1] * 38
for i, f in enumerate(order):
    target = os.path.join(seq, "s_%04d.png" % i)
    if os.path.lexists(target):
        os.remove(target)
    os.symlink(os.path.abspath(os.path.join(WORK, "frame_%04d.png" % f)), target)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "15", "-i",
                os.path.join(seq, "s_%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf",
                "16", "-movflags", "+faststart", OUTPUT], check=True)
print("written", OUTPUT)
