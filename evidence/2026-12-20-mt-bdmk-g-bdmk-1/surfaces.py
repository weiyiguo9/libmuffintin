"""D1b observation 1: P3 one-sided jets away from the boundary sample."""
import numpy as np
from bdmk_fixture import load_diamond


evaluator, matrices = load_diamond()
site = evaluator.site_fractional[0] @ evaluator.direct_lattice
directions = np.array([[1., 1., 1.], [-1., -1., -1.], [1., 2., 3.]])
directions /= np.linalg.norm(directions, axis=1)[:, None]
names = ("bond", "antibond", "generic")
radii = np.array([evaluator.muffin_tin_radii[0], evaluator.potential_sphere_radii[0]])
# Fit n(t) at t=1,...,5 on each side separately. Coefficients of 1,t,t^2
# yield n, h*n' (with the side sign), h^2*n''/2 at the join.
nodes = np.arange(1., 6.)
weights = np.linalg.inv(np.vander(nodes, increasing=True))[:3]
weights[2] *= 2
steps = np.array([2.e-4, 1.e-4])
sides = np.array([-1., 1.])
offset = steps[:, None, None] * sides[None, :, None] * nodes
unique, back = np.unique(offset.ravel(), return_inverse=True)
r = radii[:, None] + unique
points = site + directions[:, None, None, :] * r[None, :, :, None]
n = evaluator.density(points.reshape(-1, 3), matrices).reshape(3, 2, -1)
values = n[:, :, back].reshape(3, 2, 2, 2, 5)
jets = (values - values[..., :1]) @ weights.T
jets[..., 0] += values[..., 0]
jets[..., 1] /= steps[:, None] * sides
jets[..., 2] /= steps[:, None]**2

print("site 0; steps in bohr; values ordered as n, n', n''; outer minus inner")
print("direction,R,h,n-,n+,jump_n,dn-,dn+,jump_dn,d2n-,d2n+,jump_d2n")
for i, label in enumerate(names):
    for j, radius in enumerate(radii):
        for k, h in enumerate(steps):
            left, right = jets[i, j, k]
            row = np.stack([left, right, right - left], axis=1).ravel()
            print(f"{label},{radius:g},{h:g}," + ",".join(f"{v:.13e}" for v in row))
