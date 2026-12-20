"""Periodic overlapping-muffin-tin (OMT) potential fitting.

OMT abbreviates *overlapping* muffin-tin, Andersen's OMTA: spherical
potential wells that are allowed to overlap, superposed on a constant.  The
least-squares construction below is one way to determine such a potential;
it is not what the acronym stands for, and earlier versions of this
docstring said "optimized" by mistake.

The represented scalar field is

``g + sum_R f_R(|r-R|)``,

where ``g`` is a fitted constant. Each well is pinned inside its hard sphere
and has a quintic tail matching through the second derivative at both
shell boundaries. Cartesian lengths are in Bohr and potentials in Hartree.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Sequence, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import BSpline

from ..tensor import contract, inv, solve
from ._radial_spline import shell_left_controls
from .shell import sphere_images


FloatArray: TypeAlias = NDArray[np.float64]


@dataclass(frozen=True)
class OmtFitDiagnostics:
    """Residual and geometric diagnostics for one OMT fit."""

    weighted_residual_norm: float
    weighted_rms: float
    maximum_absolute_residual: float
    overlap_fractions: FloatArray
    free_controls_per_site: tuple[int, ...]
    smallest_singular_value: float
    largest_singular_value: float
    interstitial_mean_anchor: bool

    @property
    def maximum_overlap_fraction(self) -> float:
        return float(np.max(self.overlap_fractions))


def _nearest_image_distances(
    displacements: FloatArray,
    lattice: FloatArray,
    inverse_lattice: FloatArray,
) -> FloatArray:
    """Return exact nearest-image distances for a batch of displacements.

    Fractional-coordinate rounding supplies an upper bound for the nearest
    image, not necessarily the nearest image itself in a skew cell.  The
    inverse lattice turns the largest rounded-candidate norm in the batch
    into a finite translation box containing every possible improvement.
    """

    vectors = np.asarray(displacements, dtype=float)
    if len(vectors) == 0:
        return np.empty(0, dtype=float)

    fractional = solve(lattice.T, vectors.T).T
    fractional -= np.floor(fractional)
    rounded = np.rint(fractional)
    initial_images = contract("ni,ij->nj", fractional - rounded, lattice)
    initial_norms = np.linalg.norm(initial_images, axis=1)
    coordinate_bounds = np.max(initial_norms) * np.linalg.norm(inverse_lattice, axis=0)
    lower = np.ceil(-coordinate_bounds).astype(np.int64)
    upper = np.floor(1.0 + coordinate_bounds).astype(np.int64)
    translations = np.array(
        list(
            product(
                range(lower[0], upper[0] + 1),
                range(lower[1], upper[1] + 1),
                range(lower[2], upper[2] + 1),
            )
        ),
        dtype=np.int64,
    )

    distances = np.empty(len(vectors), dtype=float)
    chunk_size = max(1, 500_000 // len(translations))
    for start in range(0, len(vectors), chunk_size):
        stop = min(start + chunk_size, len(vectors))
        images = contract(
            "nki,ij->nkj",
            fractional[start:stop, None, :] - translations[None, :, :],
            lattice,
        )
        distances[start:stop] = np.min(np.linalg.norm(images, axis=2), axis=1)
    return distances


def _shortest_lattice_distance(
    lattice: FloatArray, inverse_lattice: FloatArray
) -> float:
    """Return the exact shortest nonzero lattice translation length."""

    initial_translations = np.array(
        [shift for shift in product((-1, 0, 1), repeat=3) if shift != (0, 0, 0)],
        dtype=np.int64,
    )
    initial_images = contract("ni,ij->nj", -initial_translations, lattice)
    best_norm = float(np.min(np.linalg.norm(initial_images, axis=1)))
    coordinate_bounds = best_norm * np.linalg.norm(inverse_lattice, axis=0)
    lower = np.ceil(-coordinate_bounds).astype(np.int64)
    upper = np.floor(coordinate_bounds).astype(np.int64)
    translations = np.array(
        list(
            product(
                range(lower[0], upper[0] + 1),
                range(lower[1], upper[1] + 1),
                range(lower[2], upper[2] + 1),
            )
        ),
        dtype=np.int64,
    )
    translations = translations[np.any(translations != 0, axis=1)]
    images = contract("ni,ij->nj", -translations, lattice)
    return float(np.min(np.linalg.norm(images, axis=1), initial=best_norm))


def periodic_distances(
    points: FloatArray,
    centers: FloatArray,
    lattice: FloatArray,
) -> FloatArray:
    """Return exact nearest-image distances from points to periodic centers."""

    sample_points = np.asarray(points, dtype=float)
    sites = np.asarray(centers, dtype=float)
    cell = np.asarray(lattice, dtype=float)
    inverse_cell = inv(cell)
    distances = np.empty((len(sample_points), len(sites)), dtype=float)
    if len(sample_points) == 0 or len(sites) == 0:
        return distances
    point_chunk_size = max(1, 100_000 // len(sites))
    for start in range(0, len(sample_points), point_chunk_size):
        stop = min(start + point_chunk_size, len(sample_points))
        displacements = sample_points[start:stop, None, :] - sites[None, :, :]
        distances[start:stop] = _nearest_image_distances(
            displacements.reshape(-1, 3), cell, inverse_cell
        ).reshape(stop - start, len(sites))
    return distances


def overlap_fractions(
    lattice: FloatArray,
    centers: FloatArray,
    potential_radii: FloatArray,
) -> FloatArray:
    r"""Return exact periodic sphere-overlap fractions.

    Entry ``(i,j)`` is
    :math:`\omega_{ij}=(s_i+s_j)/d_{ij}-1`, with ``d`` the exact nearest-image
    distance.  Diagonal entries compare a site with its nearest nonzero
    periodic image.
    """

    cell = np.asarray(lattice, dtype=float)
    sites = np.asarray(centers, dtype=float)
    radii = np.asarray(potential_radii, dtype=float)
    inverse_cell = inv(cell)
    result = np.empty((len(sites), len(sites)), dtype=float)
    if len(sites) == 0:
        return result
    diagonal_distance = _shortest_lattice_distance(cell, inverse_cell)
    diagonal = 2.0 * radii / diagonal_distance - 1.0
    np.fill_diagonal(result, diagonal)
    left, right = np.triu_indices(len(sites), k=1)
    if len(left):
        displacements = sites[left] - sites[right]
        distances = _nearest_image_distances(displacements, cell, inverse_cell)
        fractions = (radii[left] + radii[right]) / distances - 1.0
        result[left, right] = fractions
        result[right, left] = fractions
    return result


def nearest_neighbor_distance(lattice: FloatArray, centers: FloatArray) -> float:
    """Return the shortest exact periodic distance between any two sites or images."""

    cell = np.asarray(lattice, dtype=float)
    sites = np.asarray(centers, dtype=float)
    inverse_cell = inv(cell)
    if len(sites) == 0:
        return np.inf
    best = _shortest_lattice_distance(cell, inverse_cell)
    left, right = np.triu_indices(len(sites), k=1)
    if len(left):
        displacements = sites[left] - sites[right]
        best = min(
            best,
            float(np.min(_nearest_image_distances(displacements, cell, inverse_cell))),
        )
    return best


@dataclass(frozen=True)
class OmtShellReference:
    """An overlapping-muffin-tin reference with pinned interiors and fitted shells.

    The reference potential is ``constant + sum_R v_R(|r-R|)``.  Inside its
    hard sphere ``a_R`` every well is pinned to the exact spherical average
    of the full potential, ``v_R = V_sph,R - constant``; between ``a_R`` and
    the potential radius ``s_R`` it is a quintic B-spline matching the pinned
    value, slope and curvature at ``a_R`` and zero through second order at
    ``s_R``. Potential spheres may overlap; hard spheres may not. Sites
    with ``s_R == a_R`` have a single knot and no tail. ``shell_knots`` retains
    the supplied quadrature panels; each fitted spline uses a subset of
    those breakpoints, independently of the radial solver mesh.
    """

    lattice: FloatArray
    centers: FloatArray
    hard_radii: FloatArray
    potential_radii: FloatArray
    shell_knots: tuple[FloatArray, ...]
    shell_splines: tuple[BSpline | None, ...]
    constant: float
    diagnostics: OmtFitDiagnostics

    def has_shell(self, site: int) -> bool:
        return self.shell_splines[site] is not None

    @property
    def has_any_shell(self) -> bool:
        return any(spline is not None for spline in self.shell_splines)

    def shell_potential(self, site: int, distances: FloatArray) -> FloatArray:
        """Return the tail ``v_R`` at distances from site ``R``; zero off the shell."""

        radii = np.asarray(distances, dtype=float)
        values = np.zeros_like(radii)
        spline = self.shell_splines[site]
        if spline is not None:
            knots = self.shell_knots[site]
            inside = (radii >= knots[0]) & (radii <= knots[-1])
            values[inside] = spline(radii[inside])
        return values

    def tail_field(self, points: FloatArray) -> FloatArray:
        """Return ``constant + sum`` of all periodic tails at Cartesian points."""

        sample_points = np.asarray(points, dtype=float)
        values = np.full(len(sample_points), self.constant)
        for site, indices, displacements in sphere_images(
            sample_points, self.lattice, self.centers, self.hard_radii, self.potential_radii
        ):
            np.add.at(
                values,
                indices,
                self.shell_potential(site, np.linalg.norm(displacements, axis=1)),
            )
        return values


def _thin_knots(nodes: FloatArray, free: int) -> FloatArray:
    """Keep the endpoints and approximately equally spaced candidate indices."""
    if len(nodes) <= free + 2:
        return nodes
    return nodes[np.rint(np.linspace(0, len(nodes) - 1, free + 2)).astype(int)]


def _control_map(
    design: FloatArray, root_weights: FloatArray
) -> tuple[FloatArray, FloatArray, NDArray[np.bool_]]:
    """Weighted sample-to-control map, singular values and unsupported controls.

    The absolute row sum bounds amplification of any unit perturbation of
    the sampled RHS, including one shared background and all overlapping
    tails. On a uniform knot grid the quintic stencil [1,26,66,26,1]/120
    transmits the alternating mode with gain 2/15. Allow twice its inverse
    (sample minus a fitted background), independent of mesh and units.
    """
    matrix = design * root_weights[:, None]
    u, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    tolerance = max(matrix.shape) * np.finfo(float).eps
    keep = singular > tolerance * singular[0]
    rows = vt[keep]
    transfer = (rows.T / singular[keep]) @ (u[:, keep].T * root_weights)
    unsupported = np.sum(np.abs(transfer), axis=1) > 15.0
    if len(rows) < design.shape[1]:
        # A pseudoinverse can have low gain on an unobserved coefficient.
        # Reject coordinates with a component outside the row space too.
        unsupported |= 1.0 - np.sum(rows**2, axis=0) > tolerance
    return transfer, singular, unsupported


def fit_omt_shells(
    *,
    lattice: FloatArray,
    centers: FloatArray,
    hard_radii: FloatArray,
    potential_radii: FloatArray,
    shell_knots: Sequence[FloatArray],
    hard_sphere_jets: FloatArray,
    interstitial_points: FloatArray,
    interstitial_values: FloatArray,
    interstitial_weights: FloatArray,
    sphere_points: FloatArray | None = None,
    sphere_residuals: FloatArray | None = None,
    sphere_weights: FloatArray | None = None,
) -> OmtShellReference:
    """Fit the constant and the shell tails by weighted least squares.

    Interstitial rows compare the full potential with
    ``constant + sum tails``.  Optional sphere rows carry the residual
    ``V - V_sph`` of points inside hard spheres and compare it with the tails
    of *other* spheres penetrating there, so the whole cell enters with
    volume weights. Rows of ``hard_sphere_jets`` contain the interior spherical
    value, slope and curvature at each hard radius. The supplied knots
    are candidates. Halve the number of free controls on unsupported
    sites until the joint weighted solve is identifiable and bounded.
    Two knots give a Hermite shell; one knot contributes no tail.
    """

    cell = np.asarray(lattice, dtype=float)
    sites = np.asarray(centers, dtype=float)
    hard = np.asarray(hard_radii, dtype=float)
    outer = np.asarray(potential_radii, dtype=float)
    knots = tuple(np.asarray(site_knots, dtype=float) for site_knots in shell_knots)
    jets = np.asarray(hard_sphere_jets, dtype=float)
    if not (len(sites) == len(hard) == len(outer) == len(knots)) or jets.shape != (len(sites), 3):
        raise ValueError("each site requires two radii, shell knots and a three-entry jet")
    for site, site_knots in enumerate(knots):
        if site_knots.ndim != 1 or not len(site_knots) or np.any(np.diff(site_knots) <= 0):
            raise ValueError("shell knots must be a strictly increasing 1D array")
        if abs(site_knots[0] - hard[site]) > 1.0e-12 * max(1.0, hard[site]) or abs(
            site_knots[-1] - outer[site]
        ) > 1.0e-12 * max(1.0, outer[site]):
            raise ValueError("shell knots must run from the hard radius to the potential radius")

    points = [np.asarray(interstitial_points, dtype=float)]
    values = [np.asarray(interstitial_values, dtype=float)]
    weights = [np.asarray(interstitial_weights, dtype=float)]
    if sphere_points is not None:
        points.append(np.asarray(sphere_points, dtype=float))
        values.append(np.asarray(sphere_residuals, dtype=float))
        weights.append(np.asarray(sphere_weights, dtype=float))
    # Native composite radial rules carry a few end-correction weights of
    # order -1e-17; a weighted least-squares problem needs nonnegative weights.
    all_values = np.concatenate(values)
    all_weights = np.clip(np.concatenate(weights), 0.0, None)
    square_root_weights = np.sqrt(all_weights)
    exterior = len(values[0])
    if not np.any(all_weights[:exterior] > 0):
        raise ValueError("OMT fitting requires positive interstitial weight")

    # Sphere rows outside all shells contribute only to the residual.
    # Keep the joint SVD small without changing the least-squares objective.
    used = np.arange(len(all_values)) < exterior
    samples = []
    candidates = [nodes[[0, -1]] if len(nodes) > 1 else nodes for nodes in knots]
    for site, indices, displacements in sphere_images(
        np.concatenate(points), cell, sites, hard, outer
    ):
        used[indices] = True
        nodes = knots[site]
        distances = np.clip(np.linalg.norm(displacements, axis=1), nodes[0], nodes[-1])
        interior = (distances > nodes[0]) & (distances < nodes[-1]) & (all_weights[indices] > 0)
        candidates[site] = _thin_knots(nodes, len(np.unique(distances[interior])))
        samples.append((site, indices, distances))
    compact = np.cumsum(used) - 1
    targets = all_values[used]
    root_weights = square_root_weights[used]
    anchored = False
    while True:
        free_counts = tuple(max(len(nodes) - 2, 0) for nodes in candidates)
        offsets = np.cumsum((1, *free_counts))
        rhs = targets.copy()
        design = np.zeros((len(rhs), offsets[-1]))
        design[:exterior, 0] = 1.0
        knot_vectors = [np.pad(nodes, 5, mode="edge") for nodes in candidates]
        pinned = [
            shell_left_controls(nodes, jet) if len(nodes) > 1 else None
            for nodes, jet in zip(candidates, jets, strict=True)
        ]
        for site, indices, distances in samples:
            rows = compact[indices]
            basis = BSpline.design_matrix(distances, knot_vectors[site], k=5).toarray()
            # The first three controls are pinned minus V0. Repeated images
            # contribute to the same row, also for the shared constant.
            np.subtract.at(rhs, rows, basis[:, :3] @ pinned[site])
            np.subtract.at(design, (rows, 0), basis[:, :3].sum(axis=1))
            columns = slice(offsets[site], offsets[site + 1])
            np.add.at(design, (rows, columns), basis[:, 3:-3])

        transfer, singular, unsupported = _control_map(design, root_weights)
        if not np.any(unsupported):
            coefficients = transfer @ rhs
            break
        if not any(free_counts):
            # Near a, even the Hermite constant column can vanish. Fit the
            # background to the interstitial observations alone in that case.
            anchored = True
            coefficients = np.array([np.average(values[0], weights=all_weights[:exterior])])
            singular = np.array([np.linalg.norm(root_weights[:exterior])])
            break
        reduce = [
            i for i in range(len(sites)) if unsupported[offsets[i] : offsets[i + 1]].any()
        ]
        # If only the shared constant is unstable, thin all active sites.
        for i in reduce or range(len(sites)):
            candidates[i] = _thin_knots(candidates[i], free_counts[i] // 2)

    constant = float(coefficients[0])
    splines = []
    for site, left in enumerate(pinned):
        if left is None:
            splines.append(None)
            continue
        free = coefficients[offsets[site] : offsets[site + 1]]
        controls = np.concatenate((left - constant, free, np.zeros(3)))
        splines.append(BSpline(knot_vectors[site], controls, k=5, extrapolate=False))
    residual = -all_values
    residual[used] = contract("pi,i->p", design, coefficients) - rhs
    weighted_residual = residual * square_root_weights
    diagnostics = OmtFitDiagnostics(
        weighted_residual_norm=float(np.linalg.norm(weighted_residual)),
        weighted_rms=float(
            np.sqrt(np.sum(weighted_residual * weighted_residual) / np.sum(all_weights))
        ),
        maximum_absolute_residual=float(np.max(np.abs(residual))),
        overlap_fractions=overlap_fractions(cell, sites, outer),
        free_controls_per_site=free_counts,
        smallest_singular_value=float(singular[-1]),
        largest_singular_value=float(singular[0]),
        interstitial_mean_anchor=anchored,
    )
    return OmtShellReference(
        lattice=cell,
        centers=sites,
        hard_radii=hard,
        potential_radii=outer,
        shell_knots=knots,
        shell_splines=tuple(splines),
        constant=constant,
        diagnostics=diagnostics,
    )
