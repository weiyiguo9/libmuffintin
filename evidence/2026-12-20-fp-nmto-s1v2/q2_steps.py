"""Step-size observation only. P5 probe copy parameterized by h; no scoring."""

import numpy as np

from pymuffintin.mto.density import ScalarRadialSamples
from pymuffintin.mto.electrons import (
    fermi_dirac_occupations,
    nmto_density_matrices,
    solve_nmto_bands,
)
from pymuffintin.mto.kink import build_kink_mesh
from pymuffintin.mto.nmto import build_nmto
from pymuffintin.mto.omt import overlap_fractions
from pymuffintin.mto.periodic import PeriodicUswGeometry
from pymuffintin.mto.periodic_density import PeriodicNmtoBasisEvaluator
from pymuffintin.mto.scf import NmtoScfInput
from pymuffintin.mto.shell import continuation_jets, exponential_mesh, free_continuation
from pymuffintin.mto.usw import RealHarmonic


def probe(equation: str, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Return one-sided density samples and outer-minus-inner jumps at a and s."""
    import libmuffintin as mt

    from pymuffintin.mto._radial_spline import radial_ode_derivatives

    # The same physical well on both sides of a, with a C2 join to V0 = 0
    # at s. No least-squares fit or SCF noise enters this regularity probe.
    hard, outer = 1.0, 1.5
    shell_start = 26 * 32
    increment = np.log(outer / hard) / 32
    first = hard * np.exp(-shell_start * increment)
    mesh = exponential_mesh(first, increment, shell_start + 33)
    well = -(1.0 - (mesh / outer) ** 2) ** 3 / mesh
    energies = np.array([-0.3, -0.09, 0.18])
    large, small, mass = np.empty((3, len(energies), len(mesh)))
    jets = np.empty((len(energies), 7))
    for i, energy in enumerate(energies):
        mt.solve_scalar_radial_block(
            well, first, increment, 0, equation, 0, energy,
            large[i], small[i], mass[i], jets[i],
        )
    free = free_continuation(0, energies, hard, outer, mesh[shell_start:], jets[:, :6])
    radial = ScalarRadialSamples(
        mesh_radii=mesh, large=large, small=small, boundary_values=free.boundary_values,
        inverse_mass=mass, inverse_speed_of_light=jets[0, 6],
        outer_derivatives=radial_ode_derivatives(0, outer, energies, 0.0, 0.0, jets),
        continuation=free,
    )
    geometry = PeriodicUswGeometry(
        lattice=5.0 * np.eye(3), sites=np.array([[2.5, 2.5, 2.5]]),
        radii=np.array([hard]), channels=(RealHarmonic(0, 0),),
        k=np.array([0.15, 0.11, 0.07]), g_cutoff=12.0,
        reference_energy=-1.0, lattice_radius=15.0,
    )
    samples = tuple(geometry.sample(energy) for energy in energies)
    result = build_nmto(build_kink_mesh(
        energies, np.stack([sample.slope for sample in samples]),
        np.stack([sample.slope_derivative for sample in samples]),
        continuation_jets([free]), geometry.radii,
    ))
    bands = solve_nmto_bands((result,))
    weights = np.ones(1)
    occupations = fermi_dirac_occupations(bands.energies, weights, 1.0, 0.02)
    density_matrices = nmto_density_matrices(bands, occupations)
    evaluator = PeriodicNmtoBasisEvaluator(
        direct_lattice=geometry.lattice, site_fractional=np.full((1, 3), 0.5),
        muffin_tin_radii=geometry.radii, channels=geometry.channels,
        energies=energies, interstitial_energies=energies,
        k_cartesian=geometry.k[None], k_weights=weights, results=(result,),
        periodic_samples=(samples,), radial_samples={(0, 0): radial},
        symmetry=None, potential_sphere_radii=np.array([outer]),
    )

    # Exclude the boundary itself so a KH step is not assigned to both sides.
    # Axes: boundary, side (-/+), point. Differentiate the quartic interpolant
    # in units of h and restore the sign of the inner first derivative.
    nodes = np.arange(1.0, 6.0)
    sides = np.array([-1.0, 1.0])
    radii = np.array([hard, outer])[:, None, None] + h * sides[:, None] * nodes
    points = geometry.sites[0] + radii.reshape(-1, 1) * np.array([0.6, 0.0, 0.8])
    density = evaluator.density(points, density_matrices).reshape(radii.shape)
    moments = np.eye(5)[:, :3] * [1.0, 1.0, 2.0]
    stencil = np.linalg.solve(np.vander(nodes, increasing=True).T, moments)
    limits = (density @ stencil) / (h * sides[:, None]) ** np.arange(3)
    return density, limits[:, 1] - limits[:, 0]


steps = np.array([4e-3, 2e-3, 1e-3, 5e-4])
jumps = np.stack([probe("schroedinger", h)[1] for h in steps])
print("# G-FPNMTO-S1v2 Q2: stencil step-size observation")
print()
print("Not a gate run. P5 pymuffintin 57363f65f6e316633dbfdc850ed5d7fb74fb28f9, "
      "libmuffintin 03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e.")
print("The scratch copy of continuity_probe takes h as an argument instead of "
      "assigning it internally. Same Schrödinger well, three energy nodes, "
      "geometry, k point, direction, evaluator and one-sided five-point quartics.")
print()
print("Jumps are signed outer minus inner. R = jump(h) / jump(h/2); "
      "leading truncation predicts 32, 16 and 8, respectively. "
      "h is in bohr. Density, slope and curvature jumps are in "
      "bohr⁻³, bohr⁻⁴ and bohr⁻⁵, respectively.")
print()
print("S and D are apparent fifth-derivative sums and differences "
      "(outer minus inner for D), in bohr⁻⁸. S₀ = Δn/h⁵, "
      "S₂ = (4/15) Δn″/h³, D = −(120/274) Δn′/h⁴. "
      "These invert the leading error terms, not independent derivative evaluations.")
for index, boundary in enumerate(("a = 1.0 bohr", "s = 1.5 bohr")):
    print()
    print("##", boundary)
    print()
    print("| h | Δn | R₀ | Δn′ | R₁ | Δn″ | R₂ | S₀ | S₂ | D |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i, h in enumerate(steps):
        dn, slope, curvature = jumps[i, index]
        row = [f"{h:.1e}"]
        for j, value in enumerate(jumps[i, index]):
            ratio = "—" if i == len(steps)-1 else f"{value/jumps[i+1,index,j]:.6g}"
            row.extend([f"{value:+.11e}", ratio])
        row.extend(f"{v:+.8g}" for v in (
            dn/h**5, 4*curvature/(15*h**3), -120*slope/(274*h**4)
        ))
        print("| " + " | ".join(row) + " |")
print()
print("## Command")
print()
print("""```sh
cd /Users/zerozaki07/tmp/pymuffintin-fp-nmto
set -eo pipefail
unalias python 2>/dev/null || :
unalias python3 2>/dev/null || :
export VIRTUAL_ENV=/Users/zerozaki07/tmp/pymuffintin-fp-nmto-venv-03e4fc1
export PATH="$VIRTUAL_ENV/bin:$PATH"
packet=/tmp/nmto-lead/P5
export PYTHONPATH="$PWD/src:$VIRTUAL_ENV/lib/python3.14/site-packages"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TBLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TBLIS_DIR="$(brew --prefix tblis)"
/opt/homebrew/bin/python3 -S "$packet/q2_steps.py" | tee "$packet/q2-steps.md"
```""")
