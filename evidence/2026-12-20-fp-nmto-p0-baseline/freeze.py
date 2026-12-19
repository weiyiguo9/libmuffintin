"""Capture only on unmodified pymuffintin c6536149 / libmuffintin f79d2cee."""

from dataclasses import fields
import gzip
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import libmuffintin as mt
from mpi4py import MPI
import numpy as np

from pymuffintin.mto import scf
from test_nmto_baseline import DATA, continuity_probe, diamond_input


def atomic_start(directory):
    increment = np.log(1.25) / 6
    first = 1.4 * np.exp(-264 * increment)
    structure = mt.Structure(
        lattice=(6.740879853675 * (1 - np.eye(3)) / 2).tolist(),
        site_ids=["C-1", "C-2"], atomic_numbers=[6, 6],
        fractional_positions=[[0.0] * 3, [0.25] * 3],
        radial_meshes=[(first, increment, 265)] * 2,
        radial_equations=["scalar-koelling-harmon"] * 2,
        linearization_energies=[[(0, -0.3), (1, 0.1)]] * 2,
    )
    layout = mt.RegionalFieldLayout.from_g_cutoff(
        structure, g_cutoff=7.0, muffin_tin_l_max=2,
    )
    controls = mt.FreeAtomControls(
        mesh_first=1e-6, mesh_log_increment=0.01, mesh_point_count=1683,
        mixing=0.3, potential_tolerance=2e-5, tail_tolerance=1e-7,
        max_iterations=120, angular_points=50,
    )
    start = mt.materialize_atomic_start(
        structure, layout, xc="lda-pw92", free_atom_controls=controls,
    )
    path = directory / "diamond.toml"
    start.checkpoint.write(path)
    (DATA / "diamond.toml.gz").write_bytes(gzip.compress(path.read_bytes(), mtime=0))


def capture(problem, comm):
    steps = []

    # c6536149 neither returns these intermediates nor retains them across
    # iterations. Observe function returns without replacing solver calls.
    # Copy arrays before NmtoParallel releases their shared windows.
    def observe(frame, event, value):
        if event != "return" or value is None:
            return
        if frame.f_code is scf.full_potential_corrections.__code__:
            scope = frame.f_locals
            basis = scope["evaluator"]
            raw = scope["corrections"]
            steps.append({
                "H_ref": np.stack([r.hamiltonian for r in basis.results]),
                "S_ref": np.stack([r.overlap for r in basis.results]),
                "delta_H": np.stack(value),
                "antihermitian": np.linalg.norm(raw - raw.conj().transpose(0, 2, 1), axis=(1, 2)),
            })
        elif frame.f_code is scf._solve_nmto_iteration.__code__:
            scope = frame.f_locals
            step = steps[-1]
            step["V_0"] = value.reference_constant
            step["eigenvalues"] = value.bands.energies.copy()
            step["N_rep"] = scope["represented_electrons"]
            step["N_occ"] = value.occupations.electron_count
            step["N_total"] = value.output_density.electron_count()
            jets = scope["jets"]
            for field in fields(jets):
                step["jets." + field.name] = getattr(jets, field.name).copy()
            for (site, l), radial in scope["radial_samples"].items():
                for field in fields(radial):
                    array = getattr(radial, field.name)
                    if field.init and array is not None:
                        step[f"radial.{site}.{l}.{field.name}"] = np.copy(array)
            ref = scope["reference"]
            if ref is not None:
                for field in fields(ref):
                    if field.name != "diagnostics":
                        step["omt." + field.name] = np.copy(getattr(ref, field.name))
                for field in fields(ref.diagnostics):
                    step["omt." + field.name] = np.copy(getattr(ref.diagnostics, field.name))

    if comm.rank == 0:
        sys.setprofile(observe)
    try:
        result = scf.run_nmto_scf(problem, comm=comm)
    finally:
        if comm.rank == 0:
            sys.setprofile(None)
    if comm.rank:
        assert result is None
        return
    assert result.iterations == len(steps) == 2
    history = {key: np.stack([step[key] for step in steps]) for key in steps[0]}
    history["E_tot"] = result.energy_history
    history["k_fractional"] = result.k_sampling.irreducible_points
    history["k_weights"] = result.k_sampling.weights
    route = problem.settings.reference_potential
    if route == "omt":
        assert history["omt.overlap_fractions"].max() > 0
    print(f"{route} mpi{comm.size}: {len(history)} arrays, H_ref {history['H_ref'].shape}")
    for key in ("V_0", "N_occ", "N_rep", "N_total", "E_tot", "antihermitian"):
        print(key, history[key].tolist())
    for key, array in history.items():
        assert np.isfinite(array).all(), key
    np.testing.assert_allclose(history["N_occ"], 8.0, atol=1e-10, rtol=0)
    np.testing.assert_allclose(history["N_total"], 12.0, atol=1e-10, rtol=0)
    np.savez_compressed(DATA / f"{route}-mpi{comm.size}.npz", **history)


def main():
    comm = MPI.COMM_WORLD
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        if comm.size == 1:
            atomic_start(directory)
            values = {}
            for equation in ("schroedinger", "scalar-koelling-harmon"):
                samples, jumps = continuity_probe(equation)
                assert np.isfinite(samples).all() and np.isfinite(jumps).all()
                values[equation + ".samples"] = samples
                values[equation + ".jumps"] = jumps
                print(equation, "jumps [a,s] x [n,n',n'']:", jumps.tolist())
            np.savez_compressed(DATA / "continuity.npz", **values)
        for route in ("spherical-mt", "omt"):
            problem = diamond_input(route, directory)
            if comm.rank == 0:
                print(scf.recipe_annotations(problem))
            capture(problem, comm)


if __name__ == "__main__":
    main()
