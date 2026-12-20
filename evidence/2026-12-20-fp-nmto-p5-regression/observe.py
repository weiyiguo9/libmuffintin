"""One corrected iteration; inspect outputs in memory, no frozen-orbital archive."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
import json
import sys

import numpy as np
import libmuffintin
import pymuffintin
from pymuffintin.mto import omt, potential as radial, scf
from bdmk_fixture import _problem, _solve_carbon_cores

route, tag = sys.argv[1:]
started = perf_counter()
out = dict(route=route, tag=tag, source=scf.__file__, native=libmuffintin._native.__file__)
print("SOURCE", out["source"], out["native"])
if route == "cubic":
    problem = _problem()
else:
    from test_nmto_baseline import diamond_input
    with TemporaryDirectory() as tmp:
        problem = diamond_input(route, Path(tmp))

geometries, weights, tables = scf._prepare_periodic_basis(problem, None)
field = scf.build_nmto_potential(
    problem.native, problem.initial_density, problem.settings.xc,
    angular_order=problem.settings.xc_angular_order,
)
if route == "cubic":
    core, _, _ = _solve_carbon_cores(problem, field)
else:
    core = scf.solve_nmto_core(problem.native, problem.core_station, field)

out.update(ks=problem.k_mesh_reduction.irreducible_points, weights=weights)
numpy_lstsq = np.linalg.lstsq
original_fit = omt.lstsq
original_reference = radial.fit_omt_shells
original_assemble = scf.assemble_nmto_regional_density
original_radials = scf.sample_nmto_radials


def observe_lstsq(a,b,**kw):
    result = numpy_lstsq(a,b,**kw)
    sol, _, rank, sv = result
    out.update(nrows=a.shape[0], cols=a.shape[1], rank=int(rank), sv=sv,
               rank12=int(np.count_nonzero(sv>1e-12*sv[0])), max_control=float(np.abs(sol[1:]).max()))
    return result


def capture_design(a,b):
    with patch.object(np.linalg, 'lstsq', observe_lstsq):
        return original_fit(a,b)


def capture_reference(**kw):
    if 'hard_sphere_jets' in kw:
        out["jets"] = kw['hard_sphere_jets']
    return original_reference(**kw)


def capture_radials(*args,**kwargs):
    result = original_radials(*args,**kwargs)
    ref, samples, jets, zero, _ = result
    out["v0"] = zero
    if ref is not None:
        out.update(rms=ref.diagnostics.weighted_rms, maximum=ref.diagnostics.maximum_absolute_residual,
                   knots=ref.shell_knots[0],
                   tails=[ref.shell_potential(i,r) for i,r in enumerate(ref.shell_knots)],
                   boundary_s=jets.values[:,::4], boundary_slope=jets.radial_derivatives[:,::4])
        print("FIT", out["cols"],out["rank"],zero,out["rms"],out["maximum"],out["max_control"])
        print("C-1",out["tails"][0])
    return result


def capture_projector(evaluator_native,structure,layout,evaluator,matrices,**kw):
    out.update(lowdin=[res.lowdin.overlap_eigenvalues for res in evaluator.results])
    return original_assemble(evaluator_native,structure,layout,evaluator,matrices,**kw)


with ExitStack() as stack:
    stack.enter_context(patch.object(omt,"lstsq", capture_design))
    stack.enter_context(patch.object(radial,"fit_omt_shells",capture_reference))
    stack.enter_context(patch.object(scf,"sample_nmto_radials",capture_radials))
    stack.enter_context(patch.object(scf,"assemble_nmto_regional_density",capture_projector))
    if tag != "base":
        from swaps import setup
        setup(stack, tag, problem, out, capture_design, capture_reference)
    step = scf._solve_nmto_iteration(
        problem, field, core, geometries=geometries, k_weights=weights, symmetry_tables=tables,
        timing=lambda phase, seconds: print("phase", phase, f"{seconds:.3f}"))
out.update(nocc=step.occupations.electron_count, nrep=step.represented_electrons,
           bands=step.bands.energies, occupations=step.occupations.values,
           mu=step.occupations.chemical_potential, anti=step.correction_antihermitian_norms,
           seconds=perf_counter()-started)
print("STEP",route,tag,"Nocc",out["nocc"],"Nrep",out["nrep"],"min(S)",np.min(out["lowdin"]),
      "anti",out["anti"],"seconds",out["seconds"])
print("bands (Ha)",out["bands"])
print("occupations",out["occupations"])
print("RESULT",json.dumps(out,default=lambda a:a.tolist(),allow_nan=False))
