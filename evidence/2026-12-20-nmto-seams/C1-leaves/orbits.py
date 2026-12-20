"""Periodic orbit bookkeeping, independent of density and of model scores."""
from collections import defaultdict

import numpy as np
from transfer import L, OUT, SITES


def topology():
    with np.load("tests/data/bdmk/diamond.npz") as data:
        ops = np.unique(data["symmetry_operation_indices"])
        rotations = data["sym.rotations"][ops]
        translations = data["sym.translations"][ops]
    octants = np.indices((2,)*3).reshape(3, -1).T
    boxes, sizes, parents, closure = {}, {}, {}, {}
    children = defaultdict(set)
    for level in (3, 4, 5, 6):
        side = 2**level
        labels = np.full((side,)*3, -1, int)
        translation = np.rint(translations*side).astype(int)
        for flat in range(side**3):
            if labels.flat[flat] != -1:
                continue
            c = np.array(np.unravel_index(flat, labels.shape))
            images = (((rotations @ (2*c + 1) - 1)//2) + translation) % side
            key = len(boxes)
            labels[tuple(images.T)] = key
            boxes[key] = (level, c)
            closure[key] = {key}
            if level > 3:
                # Splitting c to level+1 forces every touching level-1 cell
                # to be split. Include the parent and the periodic 7 peers.
                near = c//2 + (2*(c%2)-1)*octants
                coarse = previous[tuple((near % (side//2)).T)]
                parents[key] = coarse[0]
                children[coarse[0]].add(key)
                for peer in coarse:
                    closure[key].update(closure[peer])
        ids, counts = np.unique(labels, return_counts=True)
        sizes.update(zip(ids.tolist(), counts.tolist()))
        previous = labels

    base = {k for k, (level, c) in boxes.items()
            if level == 3 and tuple(c) not in ((0,0,4), (0,0,5))}
    nuclear = set()
    for key, (level, c) in boxes.items():
        if level in (4, 5):
            delta = (c+.5)/2**level - SITES
            if np.any(np.all(abs(delta - np.rint(delta)) == .5/2**level, axis=1)):
                nuclear.update(closure[key])
    return boxes, sizes, parents, children, closure, base, nuclear-base
