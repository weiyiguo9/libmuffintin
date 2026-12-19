"""Geometry and weighted design only; never form the fit RHS or solve the fit."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.interpolate import BSpline

from pymuffintin.mto.density import uniform_grid
from pymuffintin.mto.periodic_density import nearest_sites
from pymuffintin.mto.shell import exponential_mesh, exponential_mesh_count, sphere_images
from test_nmto_baseline import diamond_input


with TemporaryDirectory() as tmp:
    problem = diamond_input("omt", Path(tmp))

# Use checkpoint mesh metadata only. The native density and potential use
# the same site meshes, dr weights and Fourier layout.
export = problem.initial_density.export_interstitial()
lattice = problem.lattice
centers = problem.fractional_positions @ lattice
hard, outer = problem.muffin_tin_radii, problem.potential_sphere_radii
grid, fractional = uniform_grid(problem.g_vectors)
points = fractional @ lattice
_, site_index = nearest_sites(points, lattice, problem.fractional_positions, hard)
outside = points[site_index < 0]
n_outside = len(outside)
point_blocks = [outside]
weight_blocks = [np.full(n_outside, abs(np.linalg.det(lattice)) / len(points))]
owners = [np.full(n_outside, -1)]

order = problem.settings.matrix_angular_order
cos_theta, theta_weights = np.polynomial.legendre.leggauss(order)
phi_count = 2 * order
phi = 2.0 * np.pi * np.arange(phi_count) / phi_count
directions = np.array([
    [np.sqrt(1.0 - z*z) * np.cos(angle), np.sqrt(1.0 - z*z) * np.sin(angle), z]
    for z in cos_theta for angle in phi
])
angular = np.repeat(theta_weights, phi_count) * (2.0 * np.pi / phi_count)
native_knots = []
for site, center in enumerate(centers):
    start, stop = export["mt_mesh_offsets"][site : site + 2]
    r = export["mt_mesh_radii"][start:stop]
    dr = export["mt_mesh_weights"][start:stop]
    increment = export["mt_mesh_increment"][site]
    count = exponential_mesh_count(r[0], increment, outer[site])
    native_knots.append(exponential_mesh(r[0], increment, count)[len(r)-1:])
    block = (center + r[:, None, None] * directions[None, :, :]).reshape(-1, 3)
    point_blocks.append(block)
    weight_blocks.append(((dr * r**2)[:, None] * angular[None, :]).ravel())
    owners.append(np.full(len(block), site))

all_points = np.concatenate(point_blocks)
root_weights = np.sqrt(np.clip(np.concatenate(weight_blocks), 0.0, None))
owner = np.concatenate(owners)
images = sphere_images(all_points, lattice, centers, hard, outer)
dense_knots = [np.geomspace(r[0], r[-1], 4 * len(r)) for r in native_knots]


def count(label, knots, degree):
    # Degree one gives the P4 linear hats. For the open quintic the first
    # three controls each have derivative -1 with respect to V0.
    fixed = (degree + 1) // 2
    offsets = np.cumsum([1] + [len(nodes) - 2 for nodes in knots])
    design = np.zeros((len(all_points), offsets[-1]))
    design[:n_outside, 0] = 1.0
    counts = []
    for site, indices, delta in images:
        nodes = knots[site]
        t = np.pad(nodes, degree, mode="edge")
        radii = np.linalg.norm(delta, axis=1)
        inside = (radii >= nodes[0]) & (radii <= nodes[-1])
        basis = BSpline.design_matrix(np.clip(radii, nodes[0], nodes[-1]), t, degree).toarray()
        if degree == 1:
            basis[~inside] = 0.0
        np.subtract.at(design, (indices, 0), basis[:, :fixed].sum(axis=1))
        columns = slice(offsets[site], offsets[site+1])
        np.add.at(design, (indices, columns), basis[:, fixed:-fixed])
        # For this diamond cell no image of a site can reach its own hard
        # sphere. Any same-site rows selected by floating-point comparisons
        # are boundary roundoff, not rows strictly inside an open shell.
        for j in range(1, len(nodes) - 1):
            i = fixed + j - 1
            selected = indices[(radii > t[i]) & (radii < t[i+degree+1])]
            rows = np.unique(selected)
            counts.append((problem.site_ids[site], j, i,
                           int(np.sum(owner[rows] == -1)),
                           int(np.sum((owner[rows] >= 0) & (owner[rows] != site))),
                           int(np.sum(owner[rows] == site))))
    # Include all rows exactly as assembled, even same-site roundoff.
    singular = np.linalg.svd(root_weights[:, None] * design, compute_uv=False)
    rank = int(np.count_nonzero(singular > 1e-12 * singular[0]))
    print(f"## {label}")
    print()
    print(f"{len(knots[0])} knots per site; **{design.shape[1]} columns, rank {rank}** "
          f"(nullity {design.shape[1] - rank}).")
    print()
    print("| Site | Free j | Control i | Interstitial | Sphere (open) | Same-site boundary roundoff |")
    print("|---|---:|---:|---:|---:|---:|")
    for site, j, i, interstitial, sphere, edge in counts:
        print(f"| {site} | {j} | {i} | {interstitial} | {sphere} | {edge} |")
    print()
    for site in problem.site_ids:
        holes = [str(j) for name, j, _, ni, ns, _ in counts
                 if name == site and ni + ns == 0]
        print(f"- {site}: unsupported free j = {', '.join(holes) or 'none'}.")
    print()


print("# P0 diamond OMT: Q3 design support only")
print()
print("Geometry at pymuffintin 0412034; P4 linear basis at 937185f; libmuffintin 03e4fc1.")
print("No fields fitted, no right-hand side assembled, no S1 replay.")
print()
print(f"Grid {grid[0]} × {grid[1]} × {grid[2]}; {n_outside} interstitial rows and "
      f"{len(all_points)-n_outside} sphere rows; {len(all_points)} total.")
print("Counts are distinct rows before weighting, per free function. The open support "
      "of control i is (t[i], t[i+degree+1]) on the endpoint-repeated knot vector. "
      "Free j starts at 1; control i starts at 0 in the full basis. The separate "
      "roundoff column counts own-sphere points numerically placed just above a; "
      "add it to the open sphere count for the strict floating-point count.")
print()
print("Ranks use the joint matrix, including one shared constant column, weighted "
      "as in the fit by sqrt(max(weight,0)). SVD counts singular values strictly "
      "above 1e-12 times the largest. The rank calculation does not remove any rows.")
print()
count("(a) P4 linear, native knots", native_knots, 1)
count("(b) P4 linear, four times the knot count", dense_knots, 1)
count("(c) P5 quintic, native knots", native_knots, 5)
