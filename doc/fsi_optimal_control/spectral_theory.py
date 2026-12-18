#!/usr/bin/env python3
"""Offline verification of the spectral theory of the interface operator (report, sections
sec:spectral_theory and sec:theory_results).

Reads the dense matrices written by OptimalControl/SpectrumDiagnosticsFile: <file>_<count>.txt
holds S, M and (newer runs) V as consecutive n x n blocks; <file>_<count>_xy.txt the coordinates
and the vector component of the interface degrees of freedom.

usage (from the repository root, numpy and scipy required):
  spectral_theory.py bound   S_file [...]   GMRES on the dense S vs the bound (eq. n_bound)
  spectral_theory.py table   dir[:label] [...] one row of tab:theory_bound per run (<dir>/S_000003.txt)
  spectral_theory.py coarse  S_file [...]   bound after deflating k = 0,2,4,8,16,24 outliers
  spectral_theory.py lemma   S_file [...]   symmetry of V M^{-1} and M F, self-adjointness in B = M V
  spectral_theory.py modes   S_file [...]   localisation of the three largest eigenvectors
"""
import sys
import numpy as np


def load(f):
    A = np.loadtxt(f)
    n = A.shape[1]
    return [A[i * n:(i + 1) * n] for i in range(A.shape[0] // n)]


def gmres_hist(A, b, B, maxit=200):
    """relative residual history of GMRES on A x = b in the inner product B, x0 = 0"""
    nrm = lambda v: np.sqrt(v @ B @ v)
    beta = nrm(b)
    V = [b / beta]
    H = np.zeros((maxit + 1, maxit))
    hist = [1.0]
    for k in range(maxit):
        w = A @ V[k]
        for _ in range(2):
            for i in range(k + 1):
                h = V[i] @ B @ w
                H[i, k] += h
                w = w - h * V[i]
        H[k + 1, k] = nrm(w)
        e = np.zeros(k + 2)
        e[0] = beta
        y, *_ = np.linalg.lstsq(H[:k + 2, :k + 1], e, rcond=None)
        hist.append(np.linalg.norm(H[:k + 2, :k + 1] @ y - e) / beta)
        if hist[-1] < 1e-12 or H[k + 1, k] < 1e-14:
            break
        V.append(w / H[k + 1, k])
    return np.array(hist)


def its(hists, rho):
    return np.mean([np.argmax(h <= 1 / rho) if np.any(h <= 1 / rho) else len(h) for h in hists])


def r_of(d):
    q = np.sqrt(1 + d)
    return (q - 1) / (q + 1)


def n_bound(a, rho):
    """min_k ( k + ceil(ln(2 rho) / ln(1/r(a_{k+1}))) ), a sorted descending"""
    best = (10**9, 0)
    for k in range(0, min(len(a) - 1, 400)):
        r = r_of(max(a[k], 1e-300))
        j = 0 if r <= 0 else int(np.ceil(np.log(2 * rho) / np.log(1 / r)))
        if k + j < best[0]:
            best = (k + j, k)
    return best


def eigen_a(S):
    return np.sort(np.clip(np.linalg.eigvals(S).real - 1.0, 0.0, None))[::-1]


def cmd_bound(files):
    rng = np.random.default_rng(0)
    for f in files:
        S, M = load(f)[:2]
        M = 0.5 * (M + M.T)
        a = eigen_a(S)
        hs = [gmres_hist(S, rng.standard_normal(S.shape[0]), M) for _ in range(3)]
        print(f"== {f}")
        for rho in [1e1, 1e2, 1e3, 1e4, 1e5, 1e6]:
            print(f"  rho {rho:6.0e}: GMRES {its(hs, rho):5.1f}, bound {n_bound(a, rho)[0]}")


def cmd_table(args):
    rng = np.random.default_rng(1)
    for arg in args:
        d, _, lab = arg.partition(':')
        S, M = load(f"{d}/S_000003.txt")[:2]
        M = 0.5 * (M + M.T)
        a = eigen_a(S)
        i = np.arange(1, len(a) + 1)
        sel = (i >= 3) & (a > 1e-2)
        p, logA = np.polyfit(np.log(i[sel]), np.log(a[sel]), 1)
        hs = [gmres_hist(S, rng.standard_normal(S.shape[0]), M) for _ in range(3)]
        nb, k = n_bound(a, 1e5)
        print(f"{lab or d:24s} a1 {a[0]:8.2f} a2 {a[1]:7.2f} a3 {a[2]:6.2f} N>1 {np.sum(a > 1):3d} "
              f"N>.1 {np.sum(a > .1):3d} | decay p {-p:4.2f} | GMRES {its(hs, 1e5):5.1f} bound {nb} (k={k})")


def cmd_coarse(files):
    for f in files:
        a = eigen_a(load(f)[0])
        print(f, ' '.join(f"k={k}: {n_bound(a[k:], 1e5)[0]}" for k in [0, 2, 4, 8, 16, 24]))


def cmd_lemma(files):
    asym = lambda A: np.linalg.norm(A - A.T, 2) / np.linalg.norm(A, 2) / 2
    for f in files:
        S, M, V = load(f)[:3]
        M = 0.5 * (M + M.T)
        n = S.shape[0]
        F = (np.eye(n) - S) @ np.linalg.inv(V)
        B = 0.5 * (M @ V + (M @ V).T)
        L = np.linalg.cholesky(B)
        T = L.T @ (S - np.eye(n)) @ np.linalg.inv(L.T)
        print(f"== {f}")
        print(f"  asym(M V) = {asym(M @ V):.2e}, asym(M F) = {asym(M @ F):.2e}, "
              f"asym(B S) = {asym(M @ V @ S):.2e}, asym(M S) = {asym(M @ S):.2e}")
        ev = np.linalg.eigvalsh(0.5 * (T + T.T))
        print(f"  B-symmetric part of S - I: eigenvalues in [{ev.min():.2e}, {ev.max():.2e}]")
        rng = np.random.default_rng(2)
        hM = [gmres_hist(S, rng.standard_normal(n), M) for _ in range(3)]
        hB = [gmres_hist(S, rng.standard_normal(n), B) for _ in range(3)]
        print(f"  rho 1e5: GMRES (M) {its(hM, 1e5):.1f}, GMRES (B) {its(hB, 1e5):.1f}, "
              f"bound {n_bound(eigen_a(S), 1e5)[0]}")


def cmd_modes(files):
    for f in files:
        S, M = load(f)[:2]
        M = 0.5 * (M + M.T)
        xy = np.loadtxt(f.replace('.txt', '_xy.txt'))
        lam, X = np.linalg.eig(S)
        idx = np.argsort(-lam.real)
        lam, X = lam[idx].real, X[:, idx].real
        print(f"== {f}")
        for k in range(3):
            v = X[:, k]
            w = np.abs(v * (M @ v))
            w /= w.sum()
            top = np.argsort(-w)[:6]
            print(f"  a{k + 1} = {lam[k] - 1:8.2f}, largest dof share {w.max():.2f}:",
                  ' '.join(f"({xy[j, 0]:.3f},{xy[j, 1]:.3f},c{int(xy[j, -1])}:{w[j]:.2f})" for j in top))


if __name__ == '__main__':
    commands = {'bound': cmd_bound, 'table': cmd_table, 'coarse': cmd_coarse, 'lemma': cmd_lemma,
                'modes': cmd_modes}
    if len(sys.argv) < 3 or sys.argv[1] not in commands:
        print(__doc__)
        sys.exit(1)
    commands[sys.argv[1]](sys.argv[2:])
