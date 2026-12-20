"""Freeze or load the first corrected regional-fft solve of cubic OMT diamond."""

from dataclasses import fields
from pathlib import Path

import numpy as np

from pymuffintin.mto import (
    FreeContinuation, LowdinResult, NmtoResult, PeriodicNmtoBasisEvaluator, RealHarmonic,
    exponential_mesh,
)
from pymuffintin.mto.density import ScalarRadialSamples
from pymuffintin.mto.periodic import PeriodicUswGeometry
from pymuffintin.symmetry import SymmetryDataset


ARCHIVE = Path(__file__).parent / "data" / "bdmk" / "diamond.npz"
EVALUATOR_ARRAYS = (
    "direct_lattice", "site_fractional", "muffin_tin_radii", "potential_sphere_radii",
    "energies", "interstitial_energies", "k_cartesian", "k_weights", "symmetry_operation_indices",
)


def load_diamond() -> tuple[PeriodicNmtoBasisEvaluator, np.ndarray]:
    """Rebuild only the free envelopes. No native potential or band solve."""
    with np.load(ARCHIVE, allow_pickle=False) as data:
        def unpack(prefix, cls):
            result = {}
            for item in fields(cls):
                key = prefix + item.name
                if item.init and key in data:
                    value = data[key]
                    result[item.name] = value.item() if value.ndim == 0 else value
            return result

        arrays = {key: data[key] for key in EVALUATOR_ARRAYS}
        channels = tuple(RealHarmonic(l, m) for l, m in data["channels"].tolist())
        radials = {}
        for site, l in data["radial_keys"].tolist():
            prefix = f"radial.{site}.{l}."
            radials[site, l] = ScalarRadialSamples(
                **unpack(prefix, ScalarRadialSamples),
                outer_derivatives=data[prefix + "outer_derivatives"],
                continuation=FreeContinuation(**unpack(prefix + "continuation.", FreeContinuation)),
            )
        samples = []
        results = []
        for i, k in enumerate(arrays["k_cartesian"]):
            geometry = PeriodicUswGeometry(
                lattice=arrays["direct_lattice"],
                sites=arrays["site_fractional"] @ arrays["direct_lattice"],
                radii=arrays["muffin_tin_radii"], channels=channels, k=k,
                g_cutoff=data["g_cutoff"].item(), reference_energy=data["reference_energy"].item(),
                lattice_radius=data["lattice_radius"].item(),
            )
            samples.append(tuple(geometry.sample(float(e)) for e in arrays["interstitial_energies"]))
            lowdin = LowdinResult(**unpack(f"lowdin.{i}.", LowdinResult))
            results.append(NmtoResult(**unpack(f"result.{i}.", NmtoResult), lowdin=lowdin))
        evaluator = PeriodicNmtoBasisEvaluator(
            **arrays, channels=channels, results=tuple(results), radial_samples=radials,
            periodic_samples=tuple(samples), symmetry=SymmetryDataset(**unpack("sym.", SymmetryDataset)),
        )
        return evaluator, data["density_matrices"]


def _problem():
    import libmuffintin as mt
    from pymuffintin.mto import NmtoScfInput, NmtoScfSettings

    lattice = np.eye(3) * 6.740879853675
    fcc = np.array([[0., 0., 0.], [0., .5, .5], [.5, 0., .5], [.5, .5, 0.]])
    positions = np.concatenate((fcc, fcc + .25))
    ids = [f"C-{i + 1}" for i in range(8)]
    hard = np.full(8, 1.4)
    increment = np.log(1.25) / 16
    mesh = (1.4 * np.exp(-704 * increment), increment, 705)
    equations = ["schroedinger"] * 8
    structure = mt.Structure(
        lattice=lattice.tolist(), site_ids=ids, atomic_numbers=[6] * 8,
        fractional_positions=positions.tolist(), radial_equations=equations,
        radial_meshes=[mesh] * 8, linearization_energies=[[(0, -.3), (1, .1)]] * 8,
    )
    layout = mt.RegionalFieldLayout.from_g_cutoff(structure, g_cutoff=4., muffin_tin_l_max=2)
    controls = mt.FreeAtomControls(
        mesh_first=1e-6, mesh_log_increment=.01, mesh_point_count=1683,
        mixing=.3, potential_tolerance=2e-5, tail_tolerance=1e-7,
        max_iterations=120, angular_points=50,
    )
    start = mt.materialize_atomic_start(
        structure, layout, xc="lda-pw92", free_atom_controls=controls
    )
    density = mt.CheckpointPhysics(start.checkpoint).restart_density()
    core = mt.CoreStation([
        mt.CoreSite(i, name, [mt.CoreState(1, -1, 2.)]) for i, name in enumerate(ids)
    ])
    settings = NmtoScfSettings(
        electron_count=48., energy_mesh=(-.35, .25, .85),
        k_mesh=(2, 2, 2), k_shift=(.5, .5, .5), l_max=1, temperature=.02,
        reciprocal_cutoff=9., lattice_sum_radius=12., reference_energy=-1.,
        mixing_kind="linear", mixing_history=None, matrix_angular_order=4, xc_angular_order=17,
        full_potential="regional-fft", reference_potential="omt", potential_radius_scale=1.25,
    )
    return NmtoScfInput.from_python(
        native=mt, structure=structure, field_layout=layout, initial_density=density,
        core_station=core, lattice=lattice, site_ids=ids, atomic_numbers=[6] * 8,
        fractional_positions=positions, muffin_tin_radii=hard, potential_sphere_radii=hard * 1.25,
        g_vectors=density.export_interstitial()["g_vectors"], density_l_max=2,
        radial_equations=equations, settings=settings,
    )


def _solve_carbon_cores(problem, potential):
    """Keep the full 1s profiles from the same blocks used to assemble the SCF core."""
    plan = problem.native.prepare_core_radial_blocks(problem.core_station, potential)
    data = plan.export()
    # One occupied shell per site, all on the same extended carbon mesh.
    radii = np.stack([
        exponential_mesh(first, increment, count)
        for first, increment, count in zip(
            data["mesh_first"], data["mesh_increment"], data["mesh_count"], strict=True
        )
    ])
    p, q = np.empty_like(radii), np.empty_like(radii)
    scalars = np.empty((len(radii), 6))
    for site, _, n, kappa in data["tasks"]:
        start, stop = data["site_offsets"][site:site + 2]
        problem.native.solve_core_radial_block(
            data["potential_values"][start:stop], data["mesh_first"][site],
            data["mesh_increment"][site], n, kappa, data["nuclear_charges"][site],
            data["muffin_tin_radii"][site], p[site], q[site], scalars[site],
            data["speed_of_light"],
        )
    core = plan.assemble(
        scalars[:, 0], p.ravel(), q.ravel(), scalars[:, 1], scalars[:, 2],
        scalars[:, 3], scalars[:, 4:6],
    )
    occupations = np.asarray(core.requested_charges())[:, None]
    return core, radii, occupations * (p**2 + q**2) / (4 * np.pi * radii**2)


def freeze() -> None:
    from unittest.mock import patch
    from pymuffintin.mto import potential as radial_solver, scf

    problem = _problem()
    geometries, weights, tables = scf._prepare_periodic_basis(problem, None)
    potential = scf.build_nmto_potential(
        problem.native, problem.initial_density, problem.settings.xc,
        angular_order=problem.settings.xc_angular_order,
    )
    core, core_radii, core_density = _solve_carbon_cores(problem, potential)

    # An InitVar is neither retained on the instance nor listed by fields().
    outer = {}

    def capture_radial(**kwargs):
        radial = ScalarRadialSamples(**kwargs)
        outer[id(radial)] = kwargs["outer_derivatives"]
        return radial

    # Capture exactly what reaches the regional projector, before its
    # represented-charge normalization. Leave the full iteration intact.
    with (
        patch.object(radial_solver, "ScalarRadialSamples", capture_radial),
        patch.object(
            scf, "assemble_nmto_regional_density", wraps=scf.assemble_nmto_regional_density
        ) as assemble,
    ):
        step = scf._solve_nmto_iteration(
            problem, potential, core, geometries=geometries, k_weights=weights,
            symmetry_tables=tables, timing=lambda phase, t: print(phase, t),
        )
    evaluator, matrices = assemble.call_args.args[3:5]
    arrays = {key: getattr(evaluator, key) for key in EVALUATOR_ARRAYS}
    arrays.update(
        channels=[(c.l, c.m) for c in evaluator.channels],
        g_cutoff=geometries[0].g_cutoff, reference_energy=geometries[0].reference_energy,
        lattice_radius=geometries[0].lattice_radius, density_matrices=matrices,
        radial_keys=list(evaluator.radial_samples), atomic_numbers=problem.atomic_numbers,
        eigenvalues=step.bands.energies, occupations=step.occupations.values,
        core_radii=core_radii, core_density=core_density,
    )

    def pack(prefix, instance):
        for item in fields(instance):
            if item.init and item.name not in ("lowdin", "continuation"):
                arrays[prefix + item.name] = getattr(instance, item.name)

    pack("sym.", evaluator.symmetry)
    for i, result in enumerate(evaluator.results):
        pack(f"result.{i}.", result)
        pack(f"lowdin.{i}.", result.lowdin)
    for (site, l), radial in evaluator.radial_samples.items():
        prefix = f"radial.{site}.{l}."
        pack(prefix, radial)
        arrays[prefix + "outer_derivatives"] = outer[id(radial)]
        pack(prefix + "continuation.", radial.continuation)

    points = np.array([[.21, .13, .11], [1.5, .1, .2], [3.1, .2, .3]])
    arrays["replay_points"] = points
    arrays["replay_raw_density"] = evaluator.raw_density(points, matrices)
    np.savez_compressed(ARCHIVE, allow_pickle=False, **arrays)
    print("extended core mesh", core_radii.shape, "outer radius", core_radii[0, -1])
    print("N_occ", step.occupations.electron_count, "regional N_rep", step.represented_electrons)
    print("k weights", weights, "operations", len(evaluator.symmetry_operation_indices))
    print(ARCHIVE, ARCHIVE.stat().st_size, "bytes")


if __name__ == "__main__":
    freeze()
