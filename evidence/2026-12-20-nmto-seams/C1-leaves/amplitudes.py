"""Sample the other packet's frozen-field jumps once, outside the count loop."""
import csv
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location

import numpy as np
from mpi4py import MPI

from orbits import topology
from transfer import L, OUT, RADII, SITES, cuts
from validate import anchor

C1 = OUT.parent/"C1"
spec = spec_from_file_location("c1", C1/"seams.py")
c1 = module_from_spec(spec)
spec.loader.exec_module(c1)

comm = MPI.COMM_WORLD
if comm.rank == 0:
    for path in (C1/"seams.py", C1/"potential.npz"):
        print(path, sha256(path.read_bytes()).hexdigest())
    boxes, sizes, _, _, _, base, _ = topology()
    inputs = []
    for level in (3, 4, 5, 6):
        keys = [k for k, (l, c) in boxes.items() if l == level and k not in base]
        cells = np.array([boxes[k][1] for k in keys])
        seams = cuts(level, cells)
        print(f"L{level}: {len(np.unique(seams[:,0]))} candidate cut orbits, {len(seams)} incidences")
        for i, site, j, *offset in seams:
            d = np.array(offset)
            ray = anchor(d, RADII[j]*2**level/L)
            inputs.append((keys[i], level, *cells[i], sizes[keys[i]], site, j, *d, *ray))
    batches = [inputs[r::comm.size] for r in range(comm.size)]
else:
    batches = None

batch = comm.scatter(batches)
result = []
for site in range(len(SITES)):
    local = [line for line in batch if line[6] == site]
    if not local:
        continue
    jets = c1.density_jumps(site, np.array([line[-3:] for line in local]))
    for row, line in enumerate(local):
        measured = jets[("a", "s")[line[7]]]
        result.append((*line, *measured["total"][row], *measured["representation"][row],
                       measured["basis"][row, 2], measured["potential"][row, 2]))

pieces = comm.gather(result)
if comm.rank == 0:
    rows = sorted(line for piece in pieces for line in piece)
    with (OUT/"jumps.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("key level i j k size site radius_idx dx2 dy2 dz2 nx ny nz J3 J4 J5 rep3 rep4 rep5 basis5 potential5".split())
        writer.writerows(rows)
    print("incidences", len(rows), "ranks", comm.size)
    for j, radius in enumerate(RADII):
        values = np.array([line[14:] for line in rows if line[7] == j])
        print(radius, "J3,J4,J5,repr3,repr4,repr5,basis5,potential5")
        print(" min", values.min(axis=0), "max", values.max(axis=0))
