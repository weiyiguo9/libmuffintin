"""Reference scale only. No tree, leaf errors, gate quadrature, or charge."""
from dataclasses import replace

from mpi4py import MPI
import numpy as np
from scipy.stats import qmc

from bdmk_fixture import load_diamond
from transfer import L, OUT, SITES

comm = MPI.COMM_WORLD
ev, P = load_diamond()
all_ops = np.unique(ev.symmetry_operation_indices)
ops = all_ops[comm.rank::comm.size]
points = qmc.Sobol(3, scramble=True, seed=824).random_base2(11)
d = points[:, None, :] - SITES
keep = (L*np.linalg.norm(d - np.rint(d), axis=2)).min(axis=1) >= .28
values = replace(ev, symmetry_operation_indices=ops).density(points[keep]*L, P)
summed = comm.reduce(values*len(ops), root=0)
if comm.rank == 0:
    density = summed / len(all_ops)
    norm = np.linalg.norm(density)*np.sqrt(L**3/len(points))
    print("points, retained, operations, masked density L2", len(points), len(density), len(all_ops), norm)
    np.savez(OUT/"norm.npz", points=points, keep=keep, density=density, norm=norm)
