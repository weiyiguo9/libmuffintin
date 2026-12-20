"""Collect review data in the same serial pytest pass as the native regressions."""
import json
import numpy as np
import pytest
from pymuffintin.mto import scf, potential


def emit(**items):
    print("\nMEASURE", json.dumps(items, default=lambda a: a.tolist(), allow_nan=False))


def details(fit):
    d = fit.diagnostics
    return dict(
        controls=d.free_controls_per_site,
        sigma=[d.smallest_singular_value, d.largest_singular_value],
        anchored=d.interstitial_mean_anchor, rms=d.weighted_rms,
        max_residual=d.maximum_absolute_residual,
        nodes=fit.shell_knots[0],
        fit_nodes=[s.t[5:-5] if s is not None else [] for s in fit.shell_splines],
        tails=[fit.shell_potential(i, r) for i, r in enumerate(fit.shell_knots)],
    )


@pytest.fixture(autouse=True)
def collect(request, monkeypatch):
    name = request.node.name
    if name == "test_resolved_analytic_shell_keeps_all_fifteen_controls":
        original = request.module.fit_omt_shells
        def analytic(**kwargs):
            fit = original(**kwargs)
            r = np.linspace(1.0, 1.5, 4097)[1:-1]
            x = 2 * (r - 1)
            target = (1-x)**3 * (1+3*x+6*x**2) * np.exp(-r)
            emit(case="Q1-unit", error=np.max(np.abs(fit.shell_splines[0](r) - target)),
                 **details(fit))
            return fit
        monkeypatch.setattr(request.module, "fit_omt_shells", analytic)

    if not request.node.nodeid.startswith("tests/test_nmto_diamond.py"):
        return
    data = {}
    fit_fn = potential.fit_omt_shells
    iteration_fn = scf._solve_nmto_iteration

    def fit(**kwargs):
        ref = fit_fn(**kwargs)
        data.update(details(ref))
        return ref

    def iteration(p, field, core, **kwargs):
        result = iteration_fn(p, field, core, **kwargs)
        if len(p.site_ids)==2 and p.settings.reference_potential=="omt":
            energy = p.native.evaluate_total_energy(
                field, result.output_density, result.occupations.band_energy,
                core.core_eigenvalue_sum, result.occupations.minus_temperature_entropy, None)
            data["total_per_atom"] = float(energy.total) / len(p.site_ids)
        emit(case=name, nocc=result.occupations.electron_count, nrep=result.represented_electrons,
             bands=result.bands.energies, v0=result.reference_constant,
             anti=result.correction_antihermitian_norms, **data)
        return result

    monkeypatch.setattr(potential, "fit_omt_shells", fit)
    monkeypatch.setattr(scf, "_solve_nmto_iteration", iteration)
