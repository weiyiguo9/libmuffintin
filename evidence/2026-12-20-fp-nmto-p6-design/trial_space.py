"""P6 diagnostic, no native/SCF run, no F1. Print JSON of extrema and whole-panel projections."""
import json
from math import comb
from pathlib import Path
from unittest.mock import patch

import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BSpline, PPoly, make_interp_spline

from pymuffintin.mto import omt
from pymuffintin.mto.full_potential import RegionalPotentialField
from pymuffintin.tensor import solve
from trial_projection import project_omt_field, radial_basis

root = Path(__file__).resolve().parent
captures = root / 'records'
oldlog = root.parent / 'P5fix' / 'review-tests.log'
oldsteps = [json.loads(line[8:]) for line in oldlog.read_text().splitlines()
            if line.startswith("MEASURE ")]
spaces = [0, 1, 2, 3, 4, 6]


def spline_peaks(spline, knots):
    """Maxima from interval endpoints, panel boundaries and stationary points."""
    intervals = {
        'inner': (knots[0], knots[3]), 'not_inner': (knots[3], knots[-1]),
        'outer': (knots[-4], knots[-1]), 'not_outer': (knots[0], knots[-4]),
        'shell': (knots[0], knots[-1]),
    }
    data = {name: [] for name in intervals}
    for order in (1, 2):
        extrema = PPoly.from_spline(spline).derivative(order+1).roots(
            extrapolate=False, discontinuity=False)
        roots = extrema[np.isfinite(extrema)]
        for name, (left,right) in intervals.items():
            pts = np.r_[knots, roots]
            pts = pts[(pts >= left) & (pts <= right)]
            values = spline(pts, nu=order)
            i = np.argmax(abs(values))
            data[name].append([abs(values[i]), pts[i], values[i]])
    return data


def captured(case, archive):
    """The old fit is fully specified by its selected nodes and endpoint jets."""
    old = next(x for x in oldsteps if x["case"].endswith("[omt]") ) if case == 'primitive' else next(
        x for x in oldsteps if 'cubic_diamond' in x['case'])
    new = json.loads((captures / f'p6-{case}.json').read_text())
    main = []
    native = []
    interpolation_error = []
    for i, knots in enumerate(archive['shell_knots']):
        native.append(spline_peaks(BSpline(archive['spline_t'][i], archive['spline_c'][i], 5), knots))
        breaks = np.array(old['fit_nodes'][i])
        r = np.array(old['nodes'])
        selected = np.searchsorted(r, breaks)
        assert np.array_equal(r[selected], breaks) and np.array_equal(r, knots)
        value, slope, curvature = archive["hard_sphere_jets"][i]
        tail = np.array(old['tails'][i])
        # Interpolate the archived values: this does not fit any field or recompute V0.
        old_spline = make_interp_spline(
            breaks, tail[selected], k=5,
            bc_type=([(1, slope), (2, curvature)], [(1, 0.0), (2, 0.0)]),
        )
        interpolation_error.append(float(np.max(abs(old_spline(knots) - tail))))
        main.append(spline_peaks(old_spline, knots))
    return dict(
        main=main, native=native, breaks=old['fit_nodes'],
        old_interpolation_max=max(interpolation_error), nodes=archive['shell_knots'][0],
        old_v0=old['v0'], old_tails=old['tails'], jets=archive['hard_sphere_jets'],
        full=dict(v0=new['v0'], rms=new['continuous_rms'], tails=new['tails'],
                  peaks=[site['shell'] for site in native]),
    )


def term(i,j):
    """Bernstein coefficients of x^i (1-x)^j elevated to degree 11."""
    result = np.zeros(12)
    for m in range(i,12-j):
        result[m] = comb(11-i-j,m-i)/comb(11,m)
    return result


def polynomial_peaks(c,a,s):
    # Search the real stationary points in the centred coordinate u=2x-1.
    u = Polynomial([0.,1.])
    p = sum(c[i]*comb(11,i)*(1+u)**i*(1-u)**(11-i) for i in range(12))/2**11
    result = []
    for order in (1,2):
        poly = p.deriv(order) * (2/(s-a))**order
        # Only roots inside the shell can increase the supremum.
        roots = poly.deriv().roots()
        pts = np.r_[-1.,1.,roots.real[(roots.imag==0)&(abs(roots.real)<1)]]
        values = poly(pts)
        i = np.argmax(abs(values))
        result.append([abs(values[i]),a+(1+pts[i])*(s-a)/2,values[i]])
    return result


def family(data):
    field = RegionalPotentialField.from_export(data)
    lattice, centers = data['lattice'], data['centers']
    hard, outer, jets = data['hard_radii'], data['potential_radii'], data['hard_sphere_jets']
    n = len(hard)
    shells = tuple(row[[0,-1]] for row in data['shell_knots'])
    volume = abs(np.linalg.det(lattice))
    outside = volume - 4*np.pi/3*np.sum(hard**3)
    bases = tuple(radial_basis(edges) for edges in shells)
    offsets = 12*np.arange(n+1)
    # P6 geometry, with the degree-11 exact orders: 24 concentric,
    # 12 inner and 25 outer are the largest polynomial degrees.
    with patch.object(omt, 'leggauss', lambda order: leggauss({7:13,4:7}[order])):
        mass, indicator = omt._shell_geometry(lattice,centers,hard,shells,bases,offsets,1)
    field_moments = project_omt_field(field,lattice,centers,hard,shells)
    y = np.r_[field_moments.interstitial_integral, np.concatenate(field_moments.shell_moments)]
    A = np.empty((len(y),len(y)))
    A[0,0] = outside
    A[0,1:] = A[1:,0] = indicator
    A[1:,1:] = mass
    # Quintic Hermite lift. Left jets w.r.t. x: (1,0,0), (0,1,0), (0,0,1).
    h0 = term(0,3)+3*term(1,3)+6*term(2,3)
    h1 = term(1,3)+3*term(2,3)
    h2 = 0.5*term(2,3)
    # Shifted Jacobi(6,6) times x^3(1-x)^3. This is a change of basis
    # inside the requested degree ladder, not a penalty or a weight change.
    bubbles = np.column_stack([
        sum((-1)**(k-i)*comb(k+6,i)*comb(k+6,k-i)*term(i+3,k-i+3) for i in range(k+1))
        for k in range(6)
    ])
    lift = np.zeros(len(y))
    trial = np.zeros((len(y),1+6*n))
    trial[0,0] = 1.
    for i, ((a,s),(value,slope,curvature)) in enumerate(zip(shells,jets,strict=True)):
        rows = slice(1+12*i,1+12*(i+1))
        lift[rows] = value*h0+(s-a)*slope*h1+(s-a)**2*curvature*h2
        trial[rows,0] = -h0
        trial[rows,1+6*i:1+6*(i+1)] = bubbles
    gram = trial.T @ A @ trial
    rhs = trial.T @ (y - A @ lift)
    results = {}
    for K in spaces:
        active = np.r_[True,np.tile(np.arange(6)<K,n)]
        matrix = gram[np.ix_(active,active)]
        scale = np.sqrt(np.diag(matrix))
        H = matrix/np.outer(scale,scale)
        z = solve(H,rhs[active]/scale)/scale
        c = lift + trial[:,active]@z
        error = field_moments.target_norm_squared - 2*(y@c) + c@A@c
        coeff = c[1:].reshape(n,12)
        results[K] = dict(
            v0=c[0], rms=np.sqrt(error/volume),
            tails=[bases[i](data['shell_knots'][i])@coeff[i] for i in range(n)],
            peaks=[polynomial_peaks(coeff[i],*shells[i]) for i in range(n)],
        )
    return results


for case in ('primitive','cubic'):
    with np.load(captures/f'p6-{case}.npz') as archive:
        info = captured(case,archive)
        info['family'] = family(archive)
    print(json.dumps(dict(case=case, **info),default=lambda obj: obj.tolist(),allow_nan=False),flush=True)
