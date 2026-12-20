"""Observe the two requested dense fits without altering the solve."""
import numpy as np
import pytest
from pymuffintin.mto import omt


@pytest.fixture(autouse=True)
def dense(request, monkeypatch):
    original_map = omt._control_map
    original_fit = omt.fit_omt_shells

    def observe(design, root_weights):
        transfer, singular, flags = original_map(design, root_weights)
        gains = np.abs(transfer).sum(axis=1)
        print("matrix", design.shape, "sigma", singular[-1], singular[0],
              "constant_gain", gains[0], "max_site_gain", max(gains[1:],default=0.0),
              "max_gain", max(gains), "flagged", np.flatnonzero(flags))
        return transfer, singular, flags

    def fit(**kw):
        reference = original_fit(**kw)
        grid = np.linspace(1.,1.5,4097)[1:-1]
        residual = reference.shell_potential(0,grid)-request.module._analytic_tail(grid)
        print("knots", len(kw["shell_knots"][0]), "kept", reference.diagnostics.free_controls_per_site,
              "peak_abs_error", np.max(abs(residual)), "r_peak", grid[np.argmax(abs(residual))],
              "V0", reference.constant)
        return reference

    monkeypatch.setattr(omt, "_control_map", observe)
    monkeypatch.setattr(request.module, "fit_omt_shells", fit)
