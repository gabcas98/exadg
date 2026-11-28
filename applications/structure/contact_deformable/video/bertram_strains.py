"""
Principal stretches (minimum and maximum over the cells, cell-center deformation gradient of the Q1
cells) along the load path of a PressurizedRing run with VTU output every load step.

usage: python3 -I bertram_strains.py <run directory> <P_K / E>
"""
import sys, math, glob, os, vtk
run, PK = sys.argv[1], float(sys.argv[2])
rows=[[float(x) for x in l.split()] for l in open(run+"/ring_ring.txt") if not l.startswith('#')]
A0=rows[0][-1]
files=sorted(glob.glob(run+"/vtu/ring_*.0.vtu"))
assert len(files)==len(rows), (len(files), len(rows))
out=open(run+"/strains.dat","w"); out.write("A P lmin lmax angle_min\n")
for k,(f,r) in enumerate(zip(files,rows)):
    if k%4 and k!=len(rows)-1: continue
    rd=vtk.vtkXMLUnstructuredGridReader(); rd.SetFileName(f); rd.Update(); g=rd.GetOutput()
    u=g.GetPointData().GetArray("displacement")
    lmin,lmax,amin=1e9,0,0
    for c in range(g.GetNumberOfCells()):
        ids=g.GetCell(c).GetPointIds()
        X=[g.GetPoint(ids.GetId(j))[:2] for j in range(4)]
        x=[(X[j][0]+u.GetTuple3(ids.GetId(j))[0], X[j][1]+u.GetTuple3(ids.GetId(j))[1]) for j in range(4)]
        # VTK Lagrange quad corners: 0 (-1,-1), 1 (1,-1), 2 (1,1), 3 (-1,1)
        def jac(P):
            return [[0.25*(-P[0][0]+P[1][0]+P[2][0]-P[3][0]), 0.25*(-P[0][0]-P[1][0]+P[2][0]+P[3][0])],
                    [0.25*(-P[0][1]+P[1][1]+P[2][1]-P[3][1]), 0.25*(-P[0][1]-P[1][1]+P[2][1]+P[3][1])]]
        J0, J1 = jac(X), jac(x)
        d=J0[0][0]*J0[1][1]-J0[0][1]*J0[1][0]
        inv=[[J0[1][1]/d,-J0[0][1]/d],[-J0[1][0]/d,J0[0][0]/d]]
        F=[[sum(J1[i][m]*inv[m][j] for m in range(2)) for j in range(2)] for i in range(2)]
        C=[[sum(F[m][i]*F[m][j] for m in range(2)) for j in range(2)] for i in range(2)]
        tr=C[0][0]+C[1][1]; det=C[0][0]*C[1][1]-C[0][1]**2; disc=math.sqrt(max(tr*tr/4-det,0))
        l1,l2=math.sqrt(tr/2-disc), math.sqrt(tr/2+disc)
        if l1<lmin:
            lmin=l1; cx=sum(p[0] for p in X)/4; cy=sum(p[1] for p in X)/4; amin=math.degrees(math.atan2(cy,cx))
        lmax=max(lmax,l2)
    out.write("%.5f %.5f %.5f %.5f %.2f\n"%(r[-1]/A0, r[1]/PK, lmin, lmax, amin))
print("done", run)
