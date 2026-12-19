"""Standalone G-BDMK-1; never run the acceptance case at pytest collection."""

from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.special import roots_legendre

from bdmk_fixture import load_diamond
from pymuffintin.coulomb import projection
from pymuffintin.mto.mt_bdmk_projection import project_nmto_density


def _gauss(n):
    x, w = roots_legendre(n)
    return (x + 1) / 2, w / 2


def _directions(quarter, a, s):
    """Rays from site zero to the faces of its diamond Voronoi wedge.

    In units L/4, signed permutations in the site stabilizer give
    x >= y >= |z|. The bounding planes are x+y+z=3/2 (neighbor 111)
    and x+y=2 (neighbor 220). Split at z=0 and x=1 so affine images
    never cross a cell wrap unnoticed. The 192 wedges tile the cube.
    """
    center, b, c, d, e, f, g, h = quarter * np.array([
        [.5, .5, .5], [1.5, 0, 0], [1.5, .5, -.5], [1, 1, -.5],
        [1, 1, -1], [.75, .75, 0], [1, .5, 0], [1, .25, .25],
    ])
    distance = 2 * np.linalg.norm(center)
    # A neighbor's s sphere enters only through the disk on face 111.
    # Within it the entry ray crosses r=a at a second concentric circle.
    cosine = (distance**2 + a**2 - s**2) / (2 * distance * a)
    rho_a = distance / 2 * np.sqrt(cosine**-2 - 1)
    rho_s = np.sqrt(s**2 - (distance / 2)**2)
    x, w = _gauss(8)
    for origin, left, right in (
        (center, h, g), (center, g, f), (h, b, g),
        (b, c, d), (b, d, g), (g, d, f), (c, d, e),
    ):
        edge = left - origin + x[:, None] * (right - left)
        area = abs(origin @ np.cross(left - origin, right - origin))
        ends = [np.zeros_like(x), np.ones_like(x)]
        if origin is center:
            lengths = np.linalg.norm(edge, axis=1)
            ends[1:1] = [rho_a / lengths, rho_s / lengths]
        for lo, hi in zip(ends, ends[1:]):
            u = lo[:, None] + (hi - lo)[:, None] * x
            face = origin + u[..., None] * edge[:, None, :]
            r = np.linalg.norm(face, axis=2)
            # Solid angle of this face element, including the fan Jacobian.
            weights = area * u * (hi - lo)[:, None] * w[:, None] * w / r**3
            yield (face / r[..., None]).reshape(-1, 3), weights.ravel(), r.ravel()


def quadrature(width, a, s):
    """Whole-cell direct reference, with r < 0.2a used for charge only."""
    quarter = width / 4
    neighbor = np.full(3, quarter)
    inner = np.linalg.norm(neighbor) - s
    points, weights = [], []

    def panel(direction, solid_angle, lo, hi, n):
        x, w = _gauss(n)
        length = np.asarray(hi - lo)[..., None]
        r = np.asarray(lo)[..., None] + length * x
        xyz = direction[:, None, :] * r[..., None]
        dv = 192 * solid_angle[:, None] * length * w * r**2
        points.append(xyz.reshape(-1, 3))
        weights.append(dv.ravel())

    # No other shell enters this ball. Gnomonic directions (1,u,+/-uv)
    # avoid axes and azimuthal seams. Include both sides of the error cut.
    x, w = _gauss(10)
    u, v = np.meshgrid(x, np.r_[-x, x], indexing="ij")
    rays = np.stack((np.ones_like(u), u, u * v), axis=2)
    norm = np.linalg.norm(rays, axis=2)
    angles = w[:, None] * np.tile(w, 2) * u / norm**3
    direction = (rays / norm[..., None]).reshape(-1, 3)
    panel(direction, angles.ravel(), 0., .2 * a, 12)
    panel(direction, angles.ravel(), .2 * a, inner, 16)

    for direction, angles, face in _directions(quarter, a, s):
        projection_length = direction @ neighbor
        entry = face.copy()
        inside = face < s
        entry[inside] = projection_length[inside] - np.sqrt(
            projection_length[inside]**2 + s**2 - neighbor @ neighbor
        )
        cuts = np.sort([
            np.full_like(face, inner), np.full_like(face, a),
            np.minimum(face, s), entry, np.minimum(face, quarter / direction[:, 0]), face,
        ], axis=0)
        for lo, hi in zip(cuts, cuts[1:]):
            keep = hi > lo
            if keep.any():
                panel(direction[keep], angles[keep], lo[keep], hi[keep], 10)
    return np.concatenate(points), np.concatenate(weights)


def report_errors(field, points, weights, direct, a, s):
    tree = field.tree
    radii = np.linalg.norm(points, axis=1)
    probes = radii >= .2 * a
    error = field.evaluate(points) - direct
    square = weights * error**2
    norm2 = weights[probes] @ direct[probes]**2
    norm_inf = np.max(np.abs(direct[probes]))
    l2 = np.sqrt(square[probes].sum() / norm2)
    maximum = np.max(abs(error[probes])) / norm_inf
    charge = weights @ direct
    delta = abs(field.integral() - charge)
    print(f"leaf charge={field.integral():.14g}, independent={charge:.14g} e/cell")
    print(f"relative L2={l2:.9g}, relative max={maximum:.9g}, |dQ|={delta:.9g} e/cell")
    leaves = tree.locate(points)
    for lo, hi in zip((0., .2 * a, a, s), (.2 * a, a, s, np.inf), strict=True):
        zone = (radii >= lo) & (radii < hi)
        peak = np.argmax(np.where(zone, abs(error), -1))
        leaf = leaves[peak]
        print(
            f"r=[{lo:g},{hi:g}) bohr: points={zone.sum()}, "
            f"L2 contribution={np.sqrt(square[zone].sum() / norm2):.6g}, "
            f"max |error|={abs(error[peak]):.6g} at r={radii[peak]:.9g}, "
            f"leaf={leaf} level={tree.levels[leaf]} ijk={tree.indices[leaf].tolist()}"
        )
    contributions = np.bincount(leaves[probes], weights=square[probes])
    for leaf in np.argsort(-contributions)[:5]:
        selected = probes & (leaves == leaf)
        peak = np.argmax(np.where(selected, abs(error), -1))
        print(
            f"leaf={leaf} level={tree.levels[leaf]} ijk={tree.indices[leaf].tolist()} "
            f"peak r={radii[peak]:.9g} bohr, point={points[peak].tolist()}, "
            f"delta={error[peak]:.6g}, relative L2 contribution="
            f"{np.sqrt(contributions[leaf] / norm2):.6g}"
        )
    return l2 <= 1e-7 and maximum <= 5e-7 and delta <= 1e-7


def main():
    evaluator, matrices = load_diamond()
    width = evaluator.direct_lattice[0, 0]
    a = evaluator.muffin_tin_radii[0]
    s = evaluator.potential_sphere_radii[0]
    points, weights = quadrature(width, a, s)
    print(f"G-BDMK-1 class A: {len(points)} independent nodes, volume={weights.sum():.14g}")
    print("Direct density, including the whole cell for charge")
    start = perf_counter()
    direct = evaluator.density(points, matrices)
    print(f"direct charge={weights @ direct:.14g} e/cell, {perf_counter() - start:.2f} s")
    sample = projection._sample_leaves
    start = perf_counter()

    def sample_round(tree, density, order, symmetry, previous):
        print(f"leaves by level: {np.bincount(tree.levels).tolist()}, total={len(tree.levels)}")
        # Refinement and balance only split. Once the next partition is
        # over budget no amount of further sampling could pass this gate.
        if len(tree.levels) > 4096:
            print("Leaf budget exceeded. Final leaf count >=", len(tree.levels))
            print("Diagnostics only: last fully sampled tree,", len(previous.tree.levels), "leaves")
            report_errors(previous, points, weights, direct, a, s)
            print("DIGIT / FAIL")
            raise SystemExit(1)
        field = sample(tree, density, order, symmetry, previous)
        print(f"projection elapsed: {perf_counter() - start:.2f} s")
        return field

    with patch.object(projection, "_sample_leaves", sample_round):
        result = project_nmto_density(
            evaluator, matrices, order=12, tolerance=1e-7, max_level=6
        )
    field = result.density
    print(f"cap unresolved={len(result.unresolved)}, worst tail={result.tail_rms.max():.9g}")
    print(f"symmetry min level={result.symmetry_min_level}, shift={result.translation_correction}")
    passed = report_errors(field, points, weights, direct, a, s)
    passed &= len(field.tree.levels) <= 4096
    print("DIGIT / PASS" if passed else "DIGIT / FAIL")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
