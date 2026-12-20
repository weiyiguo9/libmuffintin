"""Swap only the fit in a P5 process; keep the P5 consumers of the reference."""
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
import sys
from unittest.mock import patch
from pymuffintin.mto import potential

def setup(stack, tag, problem, out, capture_design, capture_reference):
    assert tag == "linear"
    path = Path(__file__).parent / "308638e/src/pymuffintin/mto/omt.py"
    spec = spec_from_file_location("pymuffintin.mto.omt_p4", path)
    linear = module_from_spec(spec)
    sys.modules[spec.name] = linear
    spec.loader.exec_module(linear)
    stack.enter_context(patch.object(linear, "lstsq", capture_design))

    def linear_shells(*, hard_sphere_jets, **kwargs):
        out["jets"] = hard_sphere_jets
        return linear.fit_omt_shells(hard_sphere_values=hard_sphere_jets[:, 0], **kwargs)

    stack.enter_context(patch.object(potential, "fit_omt_shells", linear_shells))
