"""Condition of clamped B-spline collocation on the archived radial mesh."""
from decimal import Decimal as D, getcontext
from math import factorial
import numpy as np
from scipy.interpolate import BSpline
from bdmk_fixture import ARCHIVE

getcontext().prec = 260
x = np.load(ARCHIVE)["radial.0.0.mesh_radii"]
print("mesh", len(x), x[0], x[-17], x[-1], "end spacings", x[1]-x[0], x[-1]-x[-2])

def conditions(k, extra, right):
    knots = np.r_[np.repeat(x[0], k+1), np.sort(np.r_[x[1:-1], extra]),
                  np.repeat(x[-1], k+1)]
    m = len(knots)-k-1
    endpoints = np.r_[0:3, m-right-1:m]
    basis = BSpline(knots, np.eye(m), k)
    A = np.array([basis(x[i], nu=d) * h**d / factorial(d)
                  for i, h, last in [(0, x[1]-x[0], 2), (-1, x[-1]-x[-2], right)]
                  for d in range(last+1)])
    M = BSpline.design_matrix(x[1:-1], knots, k).toarray()
    # After reordering rows and columns: [D 0; E B]. Only the tiny D
    # inversion uses binary64; work on the rounded collocation entries.
    Di = np.linalg.inv(A[:, endpoints])
    RHS = np.column_stack(((-1.)**np.arange(len(M)), -M[:, endpoints] @ Di))
    B = M[:, 3:m-right-1]
    n = len(B)
    b = [{j:D(float(row[j])) for j in np.flatnonzero(row)} for row in B]
    f = [[D(float(z)) for z in row] for row in RHS]
    original = [row.copy() for row in b]
    # Ordered interior value collocation is totally nonnegative with
    # positive leading principal minors. No pivot permutations.
    for i, row in enumerate(b):
        for j in range(i+1, min(n, i+k+1)):
            if i not in b[j]:
                continue
            h = b[j].pop(i)/row[i]
            for col, value in row.items():
                if col > i:
                    b[j][col] = b[j].get(col, D(0)) - h*value
            f[j] = [v-h*u for v, u in zip(f[j], f[i])]
    for i in reversed(range(n)):
        row = b[i]
        for col, value in row.items():
            if col > i:
                f[i] = [v-value*u for v, u in zip(f[i], f[col])]
        f[i] = [v/row[i] for v in f[i]]
    residual = max(abs(sum(v*f[j][0] for j,v in row.items()) - (-1)**i)
                   for i,row in enumerate(original))
    # B^{-1} has checkerboard signs, so column zero of f gives its
    # absolute row sums up to sign. Other columns are -B^{-1} E D^{-1}.
    reduced = max(abs(row[0]) for row in f) * D(float(np.linalg.norm(B, np.inf)))
    norm = max(1., np.linalg.norm(A, np.inf))
    inverse = max(np.linalg.norm(Di, np.inf), max(sum(map(abs,row)) for row in f))
    print("degree", k, "extra", extra, "right", right, "ncoef", m,
          "reduced kappa_inf %.7e, scaled full kappa_inf %.7e, checkerboard residual %.2e"
          % (reduced, norm*float(inverse), residual))

conditions(5, [], 2)
conditions(7, [], 4)
conditions(5, ((x[-3:-1]+x[-2:])/2).tolist(), 4)
