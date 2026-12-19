"""Observe c6536149 without modifying any solver calls or shared arrays."""

from dataclasses import fields
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from mpi4py import MPI
import numpy as np

from pymuffintin.mto import scf
from test_nmto_baseline import DATA, diamond_input


def capture(problem, comm):
    route = problem.settings.reference_potential
    first = {}
    steps = []
    last = start = perf_counter()

    # Snapshot rank zero before NmtoParallel releases its shared windows.
    def observe(frame, event, value):
        nonlocal last
        if event != "return":
            return
        if frame.f_code is scf._record_scf_timing.__code__:
            if frame.f_locals["phase"] == "energy":
                total, rms, change, _, converged = frame.f_back.f_locals["iteration_state"]
                now = perf_counter()
                print("STEP", route, comm.size, len(steps), total, rms,
                      steps[-1]["N_rep"], change, converged, now - last, sep="\t", flush=True)
                last = now
            return
        if value is None:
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
            if len(steps) > 1:
                return
            for (site, l), radial in scope["radial_samples"].items():
                for field in fields(radial):
                    array = getattr(radial, field.name)
                    if field.init and array is not None:
                        first[f"radial.{site}.{l}.{field.name}"] = np.copy(array)
            ref = scope["reference"]
            if ref is not None:
                for field in fields(ref):
                    if field.name != "diagnostics":
                        first["omt." + field.name] = np.copy(getattr(ref, field.name))
                for field in fields(ref.diagnostics):
                    first["omt." + field.name] = np.copy(getattr(ref.diagnostics, field.name))

    if comm.rank == 0:
        sys.setprofile(observe)
    try:
        result = scf.run_nmto_scf(problem, comm=comm)
    finally:
        if comm.rank == 0:
            sys.setprofile(None)
    elapsed = perf_counter() - start
    if comm.rank:
        assert result is None
        return
    assert result.iterations == len(steps)
    history = {key: np.stack([step[key] for step in steps]) for key in steps[0]}
    history["E_tot"] = result.energy_history
    history["density_rms"] = result.convergence_history[:, 0]
    history["k_fractional"] = result.k_sampling.irreducible_points
    history["k_weights"] = result.k_sampling.weights
    if route == "omt":
        assert first["omt.overlap_fractions"].max() > 0
    print(f"{route} mpi{comm.size}: {len(steps)} steps {elapsed:.3f}s total "
          f"{elapsed / len(steps):.3f}s/step H_ref {history['H_ref'].shape}")
    print("max antihermitian:", history["antihermitian"].max())
    print("initial V_0:", history["V_0"][0], "final E_tot:", result.total_energy)
    print("max |N_occ-8|:", abs(history["N_occ"] - 8).max(),
          "max |N_total-12|:", abs(history["N_total"] - 12).max())
    for key, array in (history | first).items():
        assert np.isfinite(array).all(), key
    np.testing.assert_allclose(history["N_occ"], 8.0, atol=1e-10, rtol=0)
    np.testing.assert_allclose(history["N_total"], 12.0, atol=1e-10, rtol=0)
    np.savez_compressed(DATA / f"{route}-mpi{comm.size}.npz", **history, **first)
    return elapsed


if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    with TemporaryDirectory() as tmp:
        for route in ("spherical-mt", "omt"):
            problem = diamond_input(route, Path(tmp))
            if comm.rank == 0:
                print(scf.recipe_annotations(problem))
            elapsed = capture(problem, comm)
            if comm.bcast(elapsed, root=0) > 180:
                raise SystemExit("Cost handoff: more than 3 minutes per fixture.")
