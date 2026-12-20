"""Fit captured carbon potential fields. No radial, band, SCF or tree solve."""

import csv
from math import comb, factorial, pi
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np
from numpy.polynomial import Chebyshev, Polynomial
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BSpline

from pymuffintin.mto import omt
from pymuffintin.mto._radial_spline import clamped_radial_spline
from pymuffintin.mto.full_potential import RegionalPotentialField
from pymuffintin.tensor import solve

ROOT = Path(__file__).resolve().parent
P6 = ROOT.parent / "P6"
sys.path.insert(0, str(P6))
from trial_projection import project_omt_field, radial_basis

SPACES = [
    ("current", 3, 3, 2), ("outer-c3", 3, 4, 2), ("both-c3-2", 4, 4, 2),
    ("both-c3-0", 4, 4, 0), ("both-c3-3", 4, 4, 3), ("both-c3-4", 4, 4, 4),
]
DEGREE = 11  # Common Bernstein work basis; each fitted space has its own degree.
LEAF = 6.740879853675 / 16
NODES, WEIGHTS = leggauss(12)


def term(i, j):
    """Elevate x**i (1-x)**j to degree 11 in the Bernstein basis."""
    result = np.zeros(DEGREE + 1)
    for m in range(i, DEGREE + 1 - j):
        result[m] = comb(DEGREE - i - j, m - i) / comb(DEGREE, m)
    return result


def fit_coefficients(gram, moments, shells, jets, ma, ms, modes):
    """Hermite lift and Jacobi bubbles for the two endpoint multiplicities."""
    h = np.stack([
        sum(comb(ms + k - 1, k) * term(j + k, ms) for k in range(ma - j))
        / factorial(j) for j in range(ma)
    ])
    bubbles = [
        sum(
            (-1)**(k - i) * comb(k + 2 * ms, i) * comb(k + 2 * ma, k - i)
            * term(i + ma, k - i + ms) for i in range(k + 1)
        )
        for k in range(modes)
    ]
    lift = np.zeros(len(moments))
    trial = np.zeros((len(moments), 1 + modes * len(shells)))
    trial[0, 0] = 1
    for site, (a, s) in enumerate(shells):
        sl = slice(1 + 12 * site, 1 + 12 * (site + 1))
        lift[sl] = (jets[site, :ma] * (s - a)**np.arange(ma)) @ h
        trial[sl, 0] = -h[0]
        if modes:
            trial[sl, 1 + modes * site:1 + modes * (site + 1)] = np.stack(bubbles).T
    matrix = trial.T @ gram @ trial
    scale = np.sqrt(np.diag(matrix))
    rhs = trial.T @ (moments - gram @ lift)
    weights = solve(matrix / np.outer(scale, scale), rhs / scale) / scale
    return lift + trial @ weights


def panel_polynomial(spline, midpoint, half, degree):
    """Spline polynomial in the local coordinate (r - midpoint) / half."""
    return Polynomial([
        spline(midpoint, j) * half**j / factorial(j) for j in range(degree + 1)
    ])


def critical(poly):
    roots = poly.deriv().roots()
    return np.r_[-1., 1., roots.real[(roots.imag == 0) & (abs(roots.real) < 1)]]


def leaf_error(a, s, interior, tail, v0, degree):
    mid = (a + s) / 2
    lo, hi = mid - LEAF / 2, mid + LEAF / 2

    def well(r):
        values = np.zeros_like(r)
        inner, shell = r < a, (r >= a) & (r <= s)
        values[inner] = interior(r[inner]) - v0
        values[shell] = tail(r[shell])
        return values

    interp = Chebyshev.interpolate(well, DEGREE, domain=[lo, hi])
    in_knots = np.unique(interior.t[(interior.t > lo) & (interior.t < a)])
    edges = np.r_[lo, in_knots, a, s, hi]
    peak = integral = 0.
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        midpoint, half = (left + right) / 2, (right - left) / 2
        if midpoint < a:
            panel = panel_polynomial(interior, midpoint, half, interior.k) - v0
        elif midpoint < s:
            panel = panel_polynomial(tail, midpoint, half, degree)
        else:
            panel = Polynomial([0.])
        fit = interp.convert(kind=Polynomial, domain=[left, right])
        error = panel - Polynomial(fit.coef)
        peak = max(peak, np.max(abs(error(critical(error)))))
        integral += half * (WEIGHTS @ error(NODES)**2)
    return peak, np.sqrt(integral / LEAF)


def carbon_cell(case, capture):
    field = RegionalPotentialField.from_export(capture)
    lattice, centers = capture["lattice"], capture["centers"]
    hard = capture["hard_radii"]
    shells = tuple(row[[0, -1]] for row in capture["shell_knots"])
    interiors = [clamped_radial_spline(r, v) for r, v in zip(
        field.radii, field.spherical, strict=True)]
    third = [interior(a, 3) for (a, _), interior in zip(shells, interiors, strict=True)]
    jets = np.column_stack((capture["hard_sphere_jets"], third))
    volume = abs(np.linalg.det(lattice))

    panels = tuple(omt._Panel(a, s, slice(12 * i, 12 * (i + 1)), radial_basis(edge))
                   for i, edge in enumerate(shells) for a, s in [edge])
    # Degree-11 geometry: at most degree 25 in outer lens, 12 in inner,
    # and 24 concentric. Keep the corresponding P6 GL13 and GL7 rules.
    with patch.object(omt, "SHELL_DEGREE", DEGREE):
        mass, indicator = omt._shell_geometry(
            lattice, centers, hard, panels, 12 * len(shells), 1
        )
    fm = project_omt_field(field, lattice, centers, hard, shells)
    moments = np.r_[fm.interstitial_integral, np.concatenate(fm.shell_moments)]
    gram = np.empty((len(moments), len(moments)))
    gram[0, 0] = volume - 4 * pi / 3 * np.sum(hard**3)
    gram[0, 1:] = gram[1:, 0] = indicator
    gram[1:, 1:] = mass
    fits, sites = [], []
    for name, ma, ms, modes in SPACES:
        degree = ma + ms - 1 + modes
        c = fit_coefficients(gram, moments, shells, jets, ma, ms, modes)
        rms = np.sqrt((fm.target_norm_squared - 2 * moments @ c + c @ gram @ c) / volume)
        if name == "current":
            baseline = rms
        fit = dict(cell=case, space=name, degree=degree, free_modes=modes,
                   rms_Ha=rms, delta_rms_mHa=1000 * (rms - baseline),
                   delta_rms_pct=100 * (rms - baseline) / baseline, v0_Ha=c[0])
        rows = []
        for site, ((a, s), coeff, interior) in enumerate(zip(
            shells, c[1:].reshape(-1, 12), interiors, strict=True
        )):
            tail = BSpline(np.repeat([a, s], 12), coeff, DEGREE, extrapolate=False)
            half = (s - a) / 2
            poly = panel_polynomial(tail, (a + s) / 2, half, degree)
            peaks = []
            for order in (1, 2, 3):
                deriv = poly.deriv(order)
                peaks.append(np.max(abs(deriv(critical(deriv)))) / half**order)
            error_inf, error_rms = leaf_error(a, s, interior, tail, c[0], degree)
            rows.append(dict(
                cell=case, space=name, site=site, a_bohr=a, s_bohr=s,
                max_abs_d1=peaks[0], max_abs_d2=peaks[1], max_abs_d3=peaks[2],
                jump_d3_a=0. if ma == 4 else tail(a, 3) - jets[site, 3],
                jump_d3_s=0. if ms == 4 else -tail(s, 3),
                jump_d4_a=tail(a, 4) - interior(a, 4), jump_d4_s=-tail(s, 4),
                leaf_max_Ha=error_inf, leaf_rms_Ha=error_rms,
            ))
        metrics = tuple(rows[0])[5:]
        fit.update({key: max(abs(row[key]) for row in rows) for key in metrics})
        fits.append(fit)
        sites.extend(rows)
    return fits, sites


def main():
    fits, sites = [], []
    for case, key in (("primitive", "primitive"), ("conventional", "cubic")):
        path = P6 / "records" / f"p6-{key}.npz"
        print("fit:", case, path, flush=True)
        with np.load(path) as data:
            cell_fits, cell_sites = carbon_cell(case, data)
        fits.extend(cell_fits)
        sites.extend(cell_sites)
        for fit in cell_fits:
            print(fit, flush=True)
    for name, rows in (("fit-summary.csv", fits), ("fit-sites.csv", sites)):
        with (ROOT / name).open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        print("wrote", ROOT / name, flush=True)


if __name__ == "__main__":
    main()
