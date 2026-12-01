"""
Paper-like video of the mechanical analogue of the intestinal tube of Djoumessi et al. (2026):
hollow cylinder with an active outer layer (active strain, circumferential contraction with a
Gaussian profile in z), folded lumen, self-contact of the lumen walls (PressurizedRing, Dim = 3,
FoldNumber, ActiveStrain, ActiveLayerRadius).

VTK renders (a) the deformed half-tube model (mirrored at the mid-plane z = 0, cut-away view onto
the symmetry plane x = 0) and (b) the mid-section (mirrored at x = 0) with the self-contact nodes,
LaTeX/pgfplots composes each frame (title, occlusion versus activation of the main run and of the
comparison runs, comparison with the statements of the paper), pdftoppm rasterizes it to
1920 x 1080, ffmpeg encodes the video.

usage: python3 -I tube_movie.py <work directory> <output .mp4> <main 3d run> <label=run> ...
                                [--frames 150]
       the main run must have been computed with WriteOutput and PostprocessEveryLoadStep; the
       comparison runs need ring_ring.txt and ring_contact_deformable.txt only; labels are LaTeX.
"""
import concurrent.futures
import glob
import json
import math
import os
import re
import subprocess
import sys

import vtk

args = sys.argv[1:]
N_FRAMES = 150
if "--frames" in args:
    i = args.index("--frames")
    N_FRAMES = int(args[i + 1])
    del args[i:i + 2]
WORK, OUTPUT, MAIN = args[:3]
COMPARE = [a.split("=", 1) for a in args[3:]]
os.makedirs(WORK, exist_ok=True)

prm = json.load(open(MAIN.rstrip("/") + ".json"))["Application"]
GAMMA_MAX = float(prm["ActiveStrain"])
R_I = float(prm["RingInnerRadius"])
LENGTH = float(prm["TubeLength"])
N_FOLDS = int(prm.get("FoldNumber", 8))
FOLD_A = float(prm.get("FoldAmplitude", 0.0))
LAYER = float(prm.get("ActiveLayerRadius", 0.0))
WIDTH = float(prm.get("ActiveWidth", 1.0))
CM = 1.5            # outer radius 1 corresponds to 1.5 cm (outer diameter 3 cm of the paper)

VIRIDIS = [(0.000, (0.267, 0.005, 0.329)), (0.125, (0.283, 0.141, 0.458)),
           (0.250, (0.254, 0.265, 0.530)), (0.375, (0.207, 0.372, 0.553)),
           (0.500, (0.164, 0.471, 0.558)), (0.625, (0.128, 0.567, 0.551)),
           (0.750, (0.135, 0.659, 0.518)), (0.875, (0.267, 0.749, 0.441)),
           (1.000, (0.993, 0.906, 0.144))]

# frame layout in inches (16 x 9), images rendered at 2 x 120 dpi
A_BOX = (0.35, 4.05, 9.55, 3.05)       # x, y, width, height of panel (a)
B_BOX = (11.15, 3.95, 4.5, 3.15)       # panel (b)
DPI = 240


def rows(path):
    return [[float(x) for x in line.split()] for line in open(path) if not line.startswith("#")]


def occlusion_curve(run):
    """(gamma, occlusion, number of active contact points) per load step"""
    ring = rows(os.path.join(run, "ring_ring.txt"))
    contact = {round(r[0], 10): int(r[4]) for r in rows(os.path.join(run, "ring_contact_deformable.txt"))}
    A0 = ring[0][-1]
    return [(GAMMA_MAX * r[0], 1.0 - r[-1] / A0, contact.get(round(r[0], 10), 0)) for r in ring]


def first_contact(curve):
    for a, b in zip(curve, curve[1:]):
        if a[2] == 0 and b[2] > 0:
            return b
    return None


main_curve = occlusion_curve(MAIN)
n_states = len(main_curve)
compare_curves = [(label, occlusion_curve(run)) for label, run in COMPARE]

log = open(MAIN.rstrip("/") + ".log").read()
DOFS = "{:,}".format(int(re.search(r"Degrees of freedom\s+=\s+(\d+)", log).group(1))).replace(",", r"\,")
NPROC = re.search(r"Number of MPI processes\s+=\s+(\d+)", log).group(1)
NCELLS = "{:,}".format(int(re.search(r"Number of cells:\s+(\d+)", log).group(1))).replace(",", r"\,")

# frames uniform in the arc length of (gamma, occlusion): smooth motion through the collapse
s = [0.0]
for a, b in zip(main_curve, main_curve[1:]):
    s.append(s[-1] + math.hypot((b[0] - a[0]) / GAMMA_MAX, b[1] - a[1]))
frames = []
for i in range(N_FRAMES):
    target = s[-1] * i / (N_FRAMES - 1)
    frames.append(min(range(n_states), key=lambda j: abs(s[j] - target)))


def read_state(k):
    r = vtk.vtkXMLPUnstructuredGridReader()
    r.SetFileName(os.path.join(MAIN, "vtu", "ring_%04d.pvtu" % k))
    r.Update()
    return r.GetOutput()


def lookup(umax):
    ctf = vtk.vtkColorTransferFunction()
    for t, rgb in VIRIDIS:
        ctf.AddRGBPoint(t * umax, *rgb)
    return ctf


def snapshot(window, path):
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


def magnitude_scalars(poly):
    u = poly.GetPointData().GetArray("displacement")
    a = vtk.vtkDoubleArray()
    for i in range(poly.GetNumberOfPoints()):
        a.InsertNextValue(math.sqrt(sum(c * c for c in u.GetTuple3(i))))
    poly.GetPointData().SetScalars(a)


# ---------------------------------------------------------------------------------------------
# (a) cut-away view of the tube
# ---------------------------------------------------------------------------------------------
def render_tube(grid, umax, path):
    surface = vtk.vtkDataSetSurfaceFilter()
    surface.SetInputData(grid)
    clean = vtk.vtkCleanPolyData()
    clean.SetInputConnection(surface.GetOutputPort())
    clean.SetTolerance(0.0)
    clean.Update()
    merged = clean.GetOutput()
    # faces between the pieces of the parallel output appear twice: remove them
    count = {}
    for c in range(merged.GetNumberOfCells()):
        ids = merged.GetCell(c).GetPointIds()
        key = tuple(sorted(ids.GetId(j) for j in range(ids.GetNumberOfIds())))
        count[key] = count.get(key, 0) + 1
    polys = vtk.vtkCellArray()
    for c in range(merged.GetNumberOfCells()):
        ids = merged.GetCell(c).GetPointIds()
        n = ids.GetNumberOfIds()
        if count[tuple(sorted(ids.GetId(j) for j in range(n)))] == 1:
            polys.InsertNextCell(n)
            for j in range(n):
                polys.InsertCellPoint(ids.GetId(j))
    poly = vtk.vtkPolyData()
    poly.SetPoints(merged.GetPoints())
    poly.SetPolys(polys)
    poly.GetPointData().AddArray(merged.GetPointData().GetArray("displacement"))
    magnitude_scalars(poly)
    poly.GetPointData().SetActiveVectors("displacement")
    warp = vtk.vtkWarpVector()
    warp.SetInputData(poly)
    warp.Update()
    mirror = vtk.vtkTransform()
    mirror.Scale(1.0, 1.0, -1.0)
    flipped = vtk.vtkTransformPolyDataFilter()
    flipped.SetTransform(mirror)
    flipped.SetInputConnection(warp.GetOutputPort())
    # mirroring reverses the orientation of the faces: reorient for the lighting
    reverse = vtk.vtkReverseSense()
    reverse.SetInputConnection(flipped.GetOutputPort())
    append = vtk.vtkAppendPolyData()
    append.AddInputConnection(warp.GetOutputPort())
    append.AddInputConnection(reverse.GetOutputPort())
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(append.GetOutputPort())
    normals.SetFeatureAngle(40.0)
    normals.SplittingOn()
    normals.Update()
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(normals.GetOutputPort())
    mapper.SetLookupTable(lookup(umax))
    mapper.SetScalarRange(0.0, umax)
    mapper.SetColorModeToMapScalars()
    mapper.InterpolateScalarsBeforeMappingOn()
    body = vtk.vtkActor()
    body.SetMapper(mapper)
    p = body.GetProperty()
    p.SetAmbient(0.35)
    p.SetDiffuse(0.75)
    p.SetSpecular(0.12)
    p.SetSpecularPower(25)
    actors = [body]

    w, h = int(A_BOX[2] * DPI), int(A_BOX[3] * DPI)
    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetSize(w, h)
    window.SetMultiSamples(8)
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)
    window.AddRenderer(renderer)
    for a in actors:
        renderer.AddActor(a)
    light = vtk.vtkLight()
    light.SetLightTypeToCameraLight()
    light.SetPosition(-0.3, 0.6, 1.0)
    light.SetIntensity(1.0)
    renderer.AddLight(light)
    camera = renderer.GetActiveCamera()
    camera.SetFocalPoint(0.0, 0.0, 0.0)
    # view from the cut (x < 0), slightly from above and from the side
    d = 30.0
    az, el = math.radians(float(os.environ.get("AZ", "68"))), math.radians(float(os.environ.get("EL", "28")))
    camera.SetPosition(-d * math.sin(az) * math.cos(el), d * math.sin(el), d * math.cos(az) * math.cos(el))
    camera.SetViewUp(0.0, 1.0, 0.0)
    camera.SetViewAngle(22.0)
    renderer.ResetCamera()
    camera.Zoom(float(os.environ.get("ZOOM", "2.5")))
    snapshot(window, path)


# ---------------------------------------------------------------------------------------------
# (b) mid-section
# ---------------------------------------------------------------------------------------------
def mid_section(grid):
    plane = vtk.vtkPlane()
    plane.SetOrigin(0.0, 0.0, 1e-4)
    plane.SetNormal(0.0, 0.0, 1.0)
    cutter = vtk.vtkCutter()
    cutter.SetCutFunction(plane)
    cutter.SetInputData(grid)
    cutter.Update()
    return cutter.GetOutput()


def section_boundary(section):
    """boundary edges of the mid-section (reference and current coordinates, mirrored at x = 0)"""
    edges = vtk.vtkFeatureEdges()
    edges.SetInputData(section)
    edges.BoundaryEdgesOn()
    edges.FeatureEdgesOff()
    edges.ManifoldEdgesOff()
    edges.NonManifoldEdgesOff()
    edges.Update()
    e = edges.GetOutput()
    u = e.GetPointData().GetArray("displacement")
    X = [e.GetPoint(i) for i in range(e.GetNumberOfPoints())]
    x = [(X[i][0] + u.GetTuple3(i)[0], X[i][1] + u.GetTuple3(i)[1]) for i in range(len(X))]
    segs = []
    for c in range(e.GetNumberOfCells()):
        ids = e.GetCell(c).GetPointIds()
        a, b = ids.GetId(0), ids.GetId(1)
        # the cut of the symmetry plane x = 0 is not part of the surface
        if abs(X[a][0]) < 1e-9 and abs(X[b][0]) < 1e-9:
            continue
        for m in (1.0, -1.0):
            segs.append(((m * X[a][0], X[a][1]), (m * X[b][0], X[b][1]),
                         (m * x[a][0], x[a][1]), (m * x[b][0], x[b][1])))
    return segs


def contact_nodes(segs, tol=2.5e-3):
    """inner-surface nodes closer than tol to a part of the inner surface far away in the reference"""
    inner = [s for s in segs if math.hypot(*s[0]) < 0.97 and math.hypot(*s[1]) < 0.97]
    nodes = {}
    for s in inner:
        nodes[(round(s[0][0], 9), round(s[0][1], 9))] = (s[0], s[2])
        nodes[(round(s[1][0], 9), round(s[1][1], 9))] = (s[1], s[3])
    out = []
    for X, x in nodes.values():
        for s in inner:
            if math.dist(X, s[0]) < 0.15 or math.dist(X, s[1]) < 0.15:
                continue
            (ax, ay), (bx, by) = s[2], s[3]
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            t = 0.0 if L2 == 0.0 else max(0.0, min(1.0, ((x[0] - ax) * dx + (x[1] - ay) * dy) / L2))
            if math.hypot(x[0] - ax - t * dx, x[1] - ay - t * dy) < tol:
                out.append(x)
                break
    return out


def render_section(grid, umax, path):
    section = mid_section(grid)
    segs = section_boundary(section)
    magnitude_scalars(section)
    section.GetPointData().SetActiveVectors("displacement")
    warp = vtk.vtkWarpVector()
    warp.SetInputData(section)
    warp.Update()
    mirror = vtk.vtkTransform()
    mirror.Scale(-1.0, 1.0, 1.0)
    flipped = vtk.vtkTransformPolyDataFilter()
    flipped.SetTransform(mirror)
    flipped.SetInputConnection(warp.GetOutputPort())
    append = vtk.vtkAppendPolyData()
    append.AddInputConnection(warp.GetOutputPort())
    append.AddInputConnection(flipped.GetOutputPort())
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(append.GetOutputPort())
    mapper.SetLookupTable(lookup(umax))
    mapper.SetScalarRange(0.0, umax)
    mapper.SetColorModeToMapScalars()
    mapper.InterpolateScalarsBeforeMappingOn()
    body = vtk.vtkActor()
    body.SetMapper(mapper)
    body.GetProperty().SetLighting(False)
    actors = [body]

    def lines(pairs, color, width, z):
        pts = vtk.vtkPoints()
        ca = vtk.vtkCellArray()
        for p, q in pairs:
            ca.InsertNextCell(2)
            ca.InsertCellPoint(pts.InsertNextPoint(p[0], p[1], z))
            ca.InsertCellPoint(pts.InsertNextPoint(q[0], q[1], z))
        pd = vtk.vtkPolyData()
        pd.SetPoints(pts)
        pd.SetLines(ca)
        m = vtk.vtkPolyDataMapper()
        m.SetInputData(pd)
        a = vtk.vtkActor()
        a.SetMapper(m)
        a.GetProperty().SetColor(*color)
        a.GetProperty().SetLineWidth(width)
        a.GetProperty().SetLighting(False)
        return a

    actors.append(lines([(s[0], s[1]) for s in segs], (0.6, 0.6, 0.6), 3.0, -0.1))
    actors.append(lines([(s[2], s[3]) for s in segs], (0.12, 0.12, 0.12), 2.0, 0.1))
    contact = contact_nodes(segs)
    if contact:
        pts = vtk.vtkPoints()
        verts = vtk.vtkCellArray()
        for x, y in contact:
            verts.InsertNextCell(1)
            verts.InsertCellPoint(pts.InsertNextPoint(x, y, 0.2))
        pd = vtk.vtkPolyData()
        pd.SetPoints(pts)
        pd.SetVerts(verts)
        m = vtk.vtkPolyDataMapper()
        m.SetInputData(pd)
        a = vtk.vtkActor()
        a.SetMapper(m)
        a.GetProperty().SetColor(0.85, 0.05, 0.05)
        a.GetProperty().SetPointSize(13)
        a.GetProperty().SetRenderPointsAsSpheres(True)
        a.GetProperty().SetLighting(False)
        actors.append(a)

    w, h = int(B_BOX[2] * DPI), int(B_BOX[3] * DPI)
    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetSize(w, h)
    window.SetMultiSamples(8)
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)
    window.AddRenderer(renderer)
    for a in actors:
        renderer.AddActor(a)
    camera = renderer.GetActiveCamera()
    camera.ParallelProjectionOn()
    camera.SetFocalPoint(0.0, 0.0, 0.0)
    camera.SetPosition(0.0, 0.0, 5.0)
    camera.SetViewUp(0.0, 1.0, 0.0)
    half_w, half_h = 1.62, 1.08
    camera.SetParallelScale(max(half_h, half_w * h / w))
    snapshot(window, path)
    return len(contact)


def max_displacement(k):
    grid = read_state(k)
    u = grid.GetPointData().GetArray("displacement")
    return max(math.sqrt(sum(c * c for c in u.GetTuple3(i))) for i in range(grid.GetNumberOfPoints()))


# ---------------------------------------------------------------------------------------------
# LaTeX frames
# ---------------------------------------------------------------------------------------------
def write_dat(path, curve):
    with open(path, "w") as f:
        f.write("g o\n")
        for g, o, _ in curve:
            f.write("%.8e %.8e\n" % (g, 100.0 * o))


write_dat(os.path.join(WORK, "main.dat"), main_curve)
for i, (_, c) in enumerate(compare_curves):
    write_dat(os.path.join(WORK, "compare_%d.dat" % i), c)

PREAMBLE = r"""\documentclass[border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb,bm,pifont}
\usepackage{pgfplots}
\pgfplotsset{compat=1.17}
\definecolor{cblue}{HTML}{0072B2}
\definecolor{corange}{HTML}{D55E00}
\definecolor{cgreen}{HTML}{009E73}
\definecolor{cred}{HTML}{D90D0D}
\definecolor{cgray}{gray}{0.55}
\newcommand{\yes}{\textcolor{cgreen}{\ding{51}}}
\newcommand{\partly}{\textcolor{corange}{$\bm\sim$}}
\pgfplotsset{every axis/.append style={font=\fontsize{12}{14}\selectfont,
  label style={font=\fontsize{13}{15}\selectfont}, tick label style={font=\fontsize{12}{14}\selectfont},
  legend style={font=\fontsize{11}{13}\selectfont, draw=none, fill=white, fill opacity=0.85,
  text opacity=1, legend cell align=left}, axis line style={black!80}, tick style={black!80},
  grid style={black!12}}}
\begin{document}
\begin{tikzpicture}[x=1in, y=1in]
\fill[white] (0,0) rectangle (16,9);
"""

COMPARE_STYLE = ["black!45, line width=1.3pt, densely dashed", "corange, line width=1.3pt, densely dotted",
                 "cgreen, line width=1.3pt, dashdotted"]

fc = first_contact(main_curve)
final = main_curve[-1]
TITLE = r"Self-contact of the folded lumen of a contracting intestinal tube"
SUBTITLE = (r"Mechanical analogue of Djoumessi et al.\ (2026): hollow cylinder of outer diameter 3\,cm, wall 0.3\,cm, "
            r"length 20\,cm, clamped ends, neo-Hookean ($\nu = 0.45$); active strain "
            r"$\bm F = \bm F_e \bm F_a$, $\bm F_a = \bm I - \gamma\, \bm f_c \otimes \bm f_c$ in the outer layer "
            r"$r > %.2f\,$cm, Gaussian in $z$ ($\sigma_z = %.1f\,$cm)" % (LAYER * CM, WIDTH * CM))
SUBTITLE2 = (r"%d longitudinal folds of the lumen; frictionless self-contact: augmented Lagrangian, facet formulation, "
             r"Verlet search; half tube, half length (symmetry), $Q_1$, %s cells, %s DoFs, %s MPI processes"
             % (N_FOLDS, NCELLS, DOFS, NPROC))
PAPER = r"R.\,T.\ Djoumessi et al., Intestinal peristalsis and wrinkling: a novel paradigm, arXiv:2607.29204 (2026)"

compare_by_label = dict(compare_curves)


def compare_final(label):
    return 100.0 * compare_by_label[label][-1][1]


def frame_tex(index, k, umax, png_a, png_b, n_contact):
    g, o, n_active = main_curve[k]
    t = [PREAMBLE]
    t.append(r"\node[anchor=north west, font=\fontsize{24}{29}\selectfont\bfseries] at (0.35,8.8) {%s};" % TITLE)
    t.append(r"\node[anchor=north west, text width=15.3in, align=left, text=black!62, font=\fontsize{12}{15}\selectfont] at (0.35,8.3) {%s\\ %s};" % (SUBTITLE, SUBTITLE2))
    t.append(r"\node[anchor=north east, font=\fontsize{22}{27}\selectfont] at (15.65,8.8) {$\gamma = %.3f$};" % g)
    # (a)
    t.append(r"\node[anchor=north west, font=\fontsize{15}{18}\selectfont\bfseries] at (0.35,7.42) {(a)\quad Deformed tube (cut-away view of the symmetry plane)};")
    t.append(r"\node[anchor=south west, inner sep=0] at (%.2f,%.2f) {\includegraphics[width=%.2fin]{%s}};" % (A_BOX[0], A_BOX[1], A_BOX[2], png_a))
    # color bar between (a) and (b)
    t.append(r"""\begin{axis}[at={(10.05in,4.25in)}, anchor=south west, hide axis, scale only axis, width=0.01in, height=2.75in,
  xmin=0, xmax=1, ymin=0, ymax=1, colormap/viridis, point meta min=0, point meta max=%.4f,
  colorbar right, colorbar style={at={(0,0)}, anchor=south west, width=0.16in, height=2.75in,
  ylabel={$|\bm u|$ [cm]}, ytick={%s}, yticklabels={%s}}]
\addplot[draw=none] coordinates {(0,0)};
\end{axis}""" % (umax, ",".join("%.4f" % (v / CM) for v in (0.0, 0.25, 0.5, 0.75, 1.0) if v / CM <= umax + 1e-9),
                 ",".join("%.2f" % v for v in (0.0, 0.25, 0.5, 0.75, 1.0) if v / CM <= umax + 1e-9)))
    # (b)
    t.append(r"\node[anchor=north west, font=\fontsize{15}{18}\selectfont\bfseries] at (11.15,7.42) {(b)\quad Mid-section $z = z_0$};")
    t.append(r"\node[anchor=south west, inner sep=0] at (%.2f,%.2f) {\includegraphics[width=%.2fin]{%s}};" % (B_BOX[0], B_BOX[1], B_BOX[2], png_b))
    yl = 3.88
    t.append(r"\draw[cgray, line width=1.1pt] (11.2,%.2f) -- (11.5,%.2f); \node[anchor=west, font=\fontsize{11}{13}\selectfont] at (11.52,%.2f) {reference};" % (yl, yl, yl))
    t.append(r"\fill[cred] (12.62,%.2f) circle (0.045); \node[anchor=west, font=\fontsize{11}{13}\selectfont] at (12.7,%.2f) {self-contact};" % (yl, yl))
    t.append(r"\node[anchor=west, font=\fontsize{11}{13}\selectfont] at (13.95,%.2f) {occlusion \textbf{%.1f\,\%%}};" % (yl, 100.0 * o))
    # (c)
    t.append(r"\node[anchor=north west, font=\fontsize{15}{18}\selectfont\bfseries] at (0.35,3.55) {(c)\quad Occlusion of the mid-section};")
    cmp_plots = []
    for i, (label, _) in enumerate(compare_curves):
        cmp_plots.append(r"\addplot[%s] table[x=g, y=o] {compare_%d.dat}; \addlegendentry{%s}" % (COMPARE_STYLE[i % 3], i, label))
    filt = r"x filter/.code={\ifnum\coordindex>%d\relax\def\pgfmathresult{nan}\fi}" % k
    fc_mark = ""
    if fc is not None and g >= fc[0] - 1e-12:
        fc_mark = (r"\addplot[only marks, mark=diamond*, mark size=4.2pt, cred, forget plot] coordinates {(%.5f,%.5f)};"
                   r"\node[anchor=north east, font=\fontsize{10.5}{12}\selectfont, text=cred, fill=white, inner sep=1pt] at (axis cs:%.5f,%.5f) {first contact};"
                   % (fc[0], 100 * fc[1], fc[0] - 0.006, 100 * fc[1] - 2.5))
    t.append(r"""\begin{axis}[at={(1.05in,0.55in)}, anchor=south west, scale only axis, width=5.6in, height=2.35in,
  xmin=0, xmax=%.3f, ymin=0, ymax=104, xlabel={active strain $\gamma$ (at $z = z_0$)}, ylabel={occlusion $1 - A/A_0$ [\%%]},
  grid=major, legend pos=south east, unbounded coords=jump, ytick={0,20,40,60,80,100},
  xtick={0,0.1,0.2,0.3,0.4,0.5}, /pgf/number format/fixed]
\addplot[cred!60, line width=1pt, densely dashed, domain=0:1, samples=2, forget plot] {100};
\node[anchor=south west, font=\fontsize{10.5}{12}\selectfont, text=cred!80!black, inner sep=1pt] at (axis cs:0.005,93.0) {paper, folded lumen: complete occlusion};
%s
\addplot[black!20, line width=2.4pt, forget plot] table[x=g, y=o] {main.dat};
\addplot[cblue, line width=2.6pt, %s] table[x=g, y=o] {main.dat}; \addlegendentry{%d folds (this video)}
%s
\addplot[only marks, mark=*, mark size=4pt, cblue, forget plot] coordinates {(%.5f,%.5f)};
\end{axis}""" % (GAMMA_MAX * 1.02, "\n".join(cmp_plots), filt, N_FOLDS, fc_mark, g, 100.0 * o))
    # (d) comparison with the paper
    smooth = [l for l, _ in compare_curves if "smooth" in l]
    smooth_txt = (r"%.0f\,\%% at $\gamma = %.1f$, no contact" % (compare_final(smooth[0]), GAMMA_MAX)) if smooth else "--"
    fc_txt = (r"first contact at $\gamma = %.2f$ (%.0f\,\%%)" % (fc[0], 100 * fc[1])) if fc else "no contact"
    box = (r"\begin{tabular}{@{}p{3.2in}@{\hspace{1.0em}}p{3.35in}@{\hspace{0.6em}}c@{}}"
           r"\textbf{Djoumessi et al.\ (2026)} & \textbf{this model} & \\[1pt] \hline\rule{0pt}{14pt}"
           r"``Complete occlusion \dots\ cannot be achieved in a perfect cylindrically symmetric geometry'' (Sec.\ 5.2)"
           r" & smooth lumen: %s & \yes\\[4pt]"
           r"folded lumen: ``the two folds progressively come into contact'', complete occlusion (Sec.\ 5.2)"
           r" & %s; near-complete: %.0f\,\%% at $\gamma = %.1f$ & \partly\\[4pt]"
           r"``figure-eight-shaped occlusion pattern'' (Fig.\ 11)"
           r" & central contact zone, two lateral channels at the hinges & \yes\\[4pt]"
           r"electromechanics, fibres, folds localized in $z$"
           r" & prescribed $\gamma$, isotropic, folds along the tube & \partly"
           r"\end{tabular}" % (smooth_txt, fc_txt, 100.0 * final[1], GAMMA_MAX))
    t.append(r"\node[anchor=north west, font=\fontsize{15}{18}\selectfont\bfseries] at (7.45,3.55) {(d)\quad Qualitative comparison with the paper};")
    t.append(r"\node[anchor=north west, draw=black!25, rounded corners=2pt, inner sep=7pt, font=\fontsize{11}{14}\selectfont] at (7.45,3.12) {%s};" % box)
    t.append(r"\node[anchor=south east, font=\fontsize{9.5}{11}\selectfont, text=black!55] at (15.65,0.12) {%s};" % PAPER)
    t.append(r"\end{tikzpicture}" + "\n" + r"\end{document}" + "\n")
    path = os.path.join(WORK, "frame_%04d.tex" % index)
    open(path, "w").write("\n".join(t))
    return path


def render_frame(item):
    index, k = item
    grid = read_state(k)
    png_a, png_b = "tube_%04d.png" % index, "section_%04d.png" % index
    render_tube(grid, UMAX, os.path.join(WORK, png_a))
    n_contact = render_section(grid, UMAX, os.path.join(WORK, png_b))
    return frame_tex(index, k, UMAX, png_a, png_b, n_contact)


def compile_frame(tex):
    name = os.path.splitext(os.path.basename(tex))[0]
    subprocess.run(["pdflatex", "-interaction=batchmode", "-halt-on-error", name + ".tex"], cwd=WORK,
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["pdftoppm", "-png", "-r", "120", "-singlefile", name + ".pdf", name], cwd=WORK, check=True)


if __name__ == "__main__":
    UMAX = math.ceil(max_displacement(n_states - 1) * 20.0) / 20.0
    only = os.environ.get("ONLY_FRAMES")
    items = list(enumerate(frames))
    if only:
        items = [items[int(i)] for i in only.split(",")]
    with concurrent.futures.ProcessPoolExecutor(int(os.environ.get("JOBS", "6"))) as pool:
        texs = list(pool.map(render_frame, items))
    print("rendered", len(texs), "frames; umax", UMAX, flush=True)
    with concurrent.futures.ThreadPoolExecutor(int(os.environ.get("JOBS", "6"))) as pool:
        list(pool.map(compile_frame, texs))
    if only:
        sys.exit(0)
    # hold the first frame 0.5 s and the last 3 s at 15 frames per second
    seq = os.path.join(WORK, "seq")
    os.makedirs(seq, exist_ok=True)
    order = [0] * 8 + list(range(len(texs))) + [len(texs) - 1] * 45
    for i, f in enumerate(order):
        target = os.path.join(seq, "s_%04d.png" % i)
        if os.path.lexists(target):
            os.remove(target)
        os.symlink(os.path.abspath(os.path.join(WORK, "frame_%04d.png" % f)), target)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "15", "-i",
                    os.path.join(seq, "s_%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf",
                    "16", "-movflags", "+faststart", OUTPUT], check=True)
    print("written", OUTPUT)
