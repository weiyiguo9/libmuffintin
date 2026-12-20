"""Geometry and symmetry only, no evaluator or Chebyshev sampling."""
import numpy as np
from itertools import combinations
from bdmk_fixture import ARCHIVE

with np.load(ARCHIVE) as archive:
    ops = np.unique(archive["symmetry_operation_indices"])
    rot = archive["sym.rotations"][ops]
    shift = archive["sym.translations"][ops]
    sites = archive["site_fractional"]
    L = archive["direct_lattice"][0,0]


def images(c, side):
    return (((2*c + 1) @ rot.transpose(0,2,1) - 1) // 2
            + np.rint(shift*side).astype(int)[:,None,:]) % side


def orbits(side):
    cells = np.indices((side,)*3).reshape(3,-1).T
    im = images(cells, side)
    ix = im @ [side**2,side,1]
    ids, inv, size = np.unique(ix.min(axis=0), return_inverse=True, return_counts=True)
    return cells, ids, inv, size


def geometry(c, side):
    delta = (c[:,None,:]+.5)/side-sites
    d = abs(delta-np.rint(delta))
    lo = L*np.linalg.norm(np.maximum(d-.5/side,0.),axis=2)
    hi = L*np.linalg.norm(d+.5/side,axis=2)
    center = L*np.linalg.norm(d,axis=2).min(axis=1)
    on_a, on_s = [np.any((lo<=r) & (hi>=r),axis=1) for r in (1.4,1.75)]
    return np.column_stack((lo.min(axis=1),center,hi.min(axis=1), on_a, on_s,
                            (d.min(axis=1)*0+0).sum(1)))[:,:5]


def possible():
    from pymuffintin.coulomb.tree import _morton
    cells, ids, orbit, size = orbits(8)
    samples = np.array([[0,0,0],[0,0,15],[2,1,1],[3,0,0],[3,0,15],[2,1,0],[3,1,0]])
    positions = np.array([0,529,35,36,565,34,38])
    known = orbit[(samples//2) @ [64,8,1]]
    mask = ~np.isin(np.arange(len(ids)), known)
    for n in range(1,mask.sum()+1):
        for unsplit in combinations(np.flatnonzero(mask), n):
            if size[list(unsplit)].sum()!=128: continue
            coarse = cells[np.isin(orbit,unsplit)]
            idx = _morton(samples)-7*(_morton(2*coarse)[:,None]<_morton(samples)).sum(0)
            if np.array_equal(idx,positions):
                yield tuple(map(int,unsplit))


if __name__ == "__main__":
    for side in [8,16]:
        cells,ids,inv,sizes=orbits(side)
        g=geometry(cells[ids],side)
        print(side,"orbit id, multiplicity, representative, min/center/upper (bohr), a,s, parent orbit")
        for i,c in enumerate(cells[ids]):
            print(i, sizes[i], c.tolist(), g[i].round(4).tolist(),
                  parent[(c//2) @ [64,8,1]] if side==16 else '')
        parent=inv
    print("possible unrefined level-3 orbits from recovered Morton rows", list(possible()))
