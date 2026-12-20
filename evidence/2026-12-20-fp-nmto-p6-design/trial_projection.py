"""Scratch copy of 2131563 omt_projection.py for the trial-space diagnostic.
Only the basis, its degree-dependent integration orders and imports differ.

A home-shell integral of the smooth Fourier continuation is corrected
on each penetrating hard ball. The two fields in that lens have different
breakpoints and are integrated separately, never through a sampled mask.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import ceil, pi

import numpy as np
from scipy.interpolate import BSpline
from scipy.special import roots_legendre, spherical_jn

from pymuffintin.contracts import ComplexArray, FloatArray, IntArray
from pymuffintin.tensor import inv
from pymuffintin.mto._radial_spline import clamped_radial_spline
from pymuffintin.mto.full_potential import RegionalPotentialField, _real_potential
from pymuffintin.mto.omt import OmtFitMoments, overlapping_images


def radial_basis(knots: FloatArray) -> BSpline:
    """One open degree-11 Bernstein panel for the whole-shell diagnostic."""
    return BSpline(np.repeat(knots, 12), np.eye(12), 11, extrapolate=False)


def _panel_rule(edges: FloatArray, order: int) -> tuple[FloatArray, FloatArray]:
    nodes, weights = roots_legendre(order)
    half = np.diff(edges)[:, None] / 2
    return (edges[:-1, None] + half * (1 + nodes)).ravel(), (half * weights).ravel()


def radial_moments(
    knots: FloatArray,
    angular_mean: Callable[[FloatArray], FloatArray],
    *,
    order: int = 13,
    bandwidth: float = 0.0,
) -> FloatArray:
    """Integrate all open-basis functions against a whole-sphere angular mean."""
    # GL13 integrates degree 11 times r² times a degree-12 wave exactly.
    # Subdivide only the integration panels, not the trial space.
    counts = np.maximum(1, np.ceil(np.diff(knots) * bandwidth / 0.46).astype(int))
    edges = np.concatenate([
        np.linspace(left, right, count, endpoint=False)
        for left, right, count in zip(knots[:-1], knots[1:], counts, strict=True)
    ] + [knots[-1:]])
    r, dr = _panel_rule(edges, order)
    return radial_basis(knots)(r).T @ (4 * pi * r**2 * dr * angular_mean(r))


def interstitial_moments(
    lattice: FloatArray,
    centers: FloatArray,
    hard_radii: FloatArray,
    g_vectors: IntArray,
    raw_coefficients: ComplexArray,
) -> tuple[float, float]:
    """Integrate U and U² over the interstitial of the *same* finite series."""
    # No circular alias in the product: its signed indices extend to ±2g_max.
    extent = 2 * np.max(np.abs(g_vectors), axis=0)
    shape = tuple(2 * extent + 1)
    modes = np.zeros(shape, dtype=complex)
    indices = tuple(g_vectors.T)
    modes[indices] = raw_coefficients
    squared = np.fft.fftn(np.fft.ifftn(modes)**2) * modes.size
    frequencies = np.indices(shape).reshape(3, -1).T
    frequencies = (frequencies + extent) % shape - extent
    vectors = frequencies @ (2 * pi * inv(lattice).T)
    lengths = np.linalg.norm(vectors, axis=1)
    integral = np.zeros(modes.size, dtype=complex)
    integral[0] = abs(np.linalg.det(lattice))
    for center, a in zip(centers, hard_radii, strict=True):
        x = a * lengths
        factor = np.ones_like(x)
        factor[1:] = 3 * spherical_jn(1, x[1:]) / x[1:]
        integral -= (4 * pi / 3) * a**3 * factor * np.exp(1j * (vectors @ center))
    return (
        float((integral.reshape(shape)[indices] @ raw_coefficients).real),
        float((integral @ squared.ravel()).real),
    )


def _cap_orders(x: float) -> tuple[int, int, int]:
    """Orders exact for a Cartesian polynomial approximating a wave on a cap.

    x bounds |G| times the radius about the first tangency. Bound the
    Chebyshev tail past odd K by summing the Bessel factorial majorant.
    """
    k = 1
    term = (x / 2)**2
    while x >= 2 * (k + 2) or term / (1 - x / (2 * (k + 2))) >= 8 * np.finfo(float).eps:
        k += 2
        term *= (x / 2)**2 / (k * (k + 1))
    return k + 8, (k + 1) // 2, k + 1


class _RawLenses:
    """Reuse a single-thread Fourier plan across directed hard-ball lenses."""

    def __init__(self, lattice: FloatArray, field: RegionalPotentialField) -> None:
        import finufft

        self.inverse = inv(lattice)
        shape = tuple(2 * np.max(np.abs(field.g_vectors), axis=0) + 1)
        self.modes = np.zeros(shape, dtype=complex)
        self.modes[tuple(field.g_vectors.T)] = field.raw_coefficients
        self.plan = finufft.Plan(2, shape, modeord=1, isign=1, eps=1e-13, nthreads=1)

    def moments(
        self, knots: FloatArray, center: FloatArray, displacement: FloatArray,
        radius: float, bandwidth: float, scale: int,
    ) -> FloatArray:
        d = np.linalg.norm(displacement)
        axis = displacement / d
        start, stop = d - radius, min(knots[-1], d + radius)
        edges = np.unique(np.clip(knots, start, stop))
        cap_radius = np.sqrt(radius / d * (stop**2 - start**2))
        nr, nz, nphi = (scale * n for n in _cap_orders(bandwidth * cap_radius))
        r, dr = _panel_rule(edges, nr)
        nodes, weights = roots_legendre(nz)
        phi = 2 * pi * np.arange(nphi) / nphi
        first = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
        first /= np.linalg.norm(first)
        # Antipodal pairs cancel odd transverse powers at the pole.
        ring = np.cos(phi[:, None]) * first + np.sin(phi[:, None]) * np.cross(axis, first)
        integral = np.empty_like(r)
        block = max(1, 65536 // (nz * nphi))
        for i in range(0, len(r), block):
            rows = slice(i, i + block)
            length = r[rows, None]
            # z runs from (r²+d²-a²)/(2d) to r, with Jacobian r dr dz dφ.
            half = (radius**2 - (length - d)**2) / (4 * d)
            z = length - half * (1 - nodes)
            rho = np.sqrt((length - z) * (length + z))
            points = center + z[..., None, None] * axis + rho[..., None, None] * ring
            phases = (points.reshape(-1, 3) @ self.inverse) * (2 * pi)
            phases = (phases + pi) % (2 * pi) - pi
            self.plan.setpts(*np.ascontiguousarray(phases.T))
            values = self.plan.execute(self.modes).real.reshape(-1, nz, nphi)
            integral[rows] = (values.mean(axis=2) @ weights) * (2 * pi * half[:, 0])
        return radial_basis(knots)(r).T @ (r * dr * integral)

def mt_lens_moments(
    knots: FloatArray,
    displacement: FloatArray,
    mesh: FloatArray,
    coefficients: BSpline,
    degrees: IntArray,
    axial_harmonics: ComplexArray | FloatArray,
    *,
    quadrature_scale: int = 1,
) -> FloatArray:
    """Integrate the nonmonopole field in a neighbouring hard ball.

    The polar axis is drawn from the neighbour back to the home centre.
    The azimuthal mean of each Y_lm on a ring is Y_lm(axis) P_l(mu).
    """
    d = np.linalg.norm(displacement)
    basis = radial_basis(knots)
    # Split at every radial knot of either field and every cap transition.
    cuts = np.abs(d - knots)
    edges = np.unique(np.concatenate(([0.0], mesh, cuts[cuts < mesh[-1]])))
    # A moving panel bound in w can contain 1/t. Keep its pole well away.
    extra = [
        np.geomspace(lo, hi, int(ceil(np.log2(hi / lo))) + 1)[1:-1]
        for lo, hi in zip(edges[1:-1], edges[2:], strict=True) if hi > 2 * lo
    ]
    if extra:
        edges = np.sort(np.concatenate([edges, *extra]))
    edges = edges[edges >= max(0.0, d - knots[-1], knots[0] - d)]
    l_max = int(degrees.max())
    t, dt = _panel_rule(edges, quadrature_scale * max(12, l_max + 8))
    radial = coefficients(np.maximum(t, mesh[0]))
    axial = np.zeros((l_max + 1, len(t)), dtype=complex)
    np.add.at(axial, degrees, axial_harmonics[:, None] * radial)
    axial = _real_potential(axial, "MT lens")
    nodes, weights = roots_legendre(quadrature_scale * (l_max + 7))
    result = np.zeros(len(basis.c))
    for u, v in zip(knots[:-1], knots[1:], strict=True):
        # r = d + tw makes the polar cosine regular even for a cap at t=0.
        lower = np.maximum(-1.0, (u - d) / t)
        upper = np.minimum(1.0, (v - d) / t)
        active = upper > lower
        if not np.any(active):
            continue
        half = (upper[active] - lower[active]) / 2
        w = lower[active, None] + half[:, None] * (1 + nodes)
        distance = t[active, None]
        r = d + distance * w
        mu = -w + distance * (1 - w**2) / (2 * d)
        mean = np.polynomial.legendre.legval(mu, axial[:, active, None], tensor=False)
        measure = (2 * pi / d) * distance**2 * (dt[active] * half)[:, None] * weights
        result += basis(r.ravel()).T @ (r * measure * mean).ravel()
    return result


def project_omt_field(
    field: RegionalPotentialField,
    lattice: FloatArray,
    centers: FloatArray,
    hard_radii: FloatArray,
    shell_knots: Sequence[FloatArray],
    *,
    quadrature_scale: int = 1,
) -> OmtFitMoments:
    """Project the piecewise scalar field onto the constant and radial test spaces."""
    first, norm_squared = interstitial_moments(
        lattice, centers, hard_radii, field.g_vectors, field.raw_coefficients
    )
    residuals = []
    for mesh, channels, values in zip(
        field.radii, field.channels, field.mt_coefficients, strict=True
    ):
        degrees = np.array([channel.l for channel in channels])
        active = degrees > 0
        if not active.any():
            residuals.append(None)
            continue
        spline = clamped_radial_spline(mesh, values[active])
        t, dt = _panel_rule(np.r_[0.0, mesh], 7 * quadrature_scale)
        # Angular orthonormality eliminates cross terms and the spherical singularity.
        residual = spline(np.maximum(mesh[0], t))
        norm_squared += float((np.abs(residual)**2).sum(axis=0) @ (t**2 * dt))
        residuals.append((spline, degrees, active))

    vectors = field.g_vectors @ (2 * pi * inv(lattice).T)
    lengths = np.linalg.norm(vectors, axis=1)
    bandwidth = ceil(lengths.max() * (1 - 8 * np.finfo(float).eps))
    raw_lenses = None
    moments = []
    for site, knots in enumerate(shell_knots):
        if len(knots) == 1:
            moments.append(np.empty(0))
            continue

        center = centers[site]
        amplitudes = (field.raw_coefficients * np.exp(1j * (vectors @ center))).real

        def angular_mean(r: FloatArray) -> FloatArray:
            # The angular average of exp(iG.r) is j0(|G|r), including G=0.
            return spherical_jn(0, np.outer(r, lengths)) @ amplitudes

        moment = radial_moments(
            knots, angular_mean, order=13 * quadrature_scale, bandwidth=bandwidth
        )
        for other, displacement in overlapping_images(
            lattice, centers, site, knots[-1], hard_radii
        ):
            if raw_lenses is None:
                raw_lenses = _RawLenses(lattice, field)
            moment -= raw_lenses.moments(
                knots, center, displacement, hard_radii[other], bandwidth, quadrature_scale
            )
            if residuals[other] is not None:
                spline, degrees, active = residuals[other]
                direction = -displacement / np.linalg.norm(displacement)
                angular = field.harmonics(other, direction[None])[0]
                moment += mt_lens_moments(
                    knots, displacement, field.radii[other], spline, degrees[active],
                    angular[active], quadrature_scale=quadrature_scale,
                )
        moments.append(moment)
    return OmtFitMoments(first, norm_squared, tuple(moments))
