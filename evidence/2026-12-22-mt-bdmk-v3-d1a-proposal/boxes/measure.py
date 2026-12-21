"""Future approved V3-D1a measurement only. Not used to prepare the probes."""
import argparse
import csv
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import resource
import subprocess
from time import perf_counter

import numpy as np
from mpi4py import MPI

import bdmk_fixture


HERE = Path(__file__).resolve().parent
CONTROL = "f6db3d7500b6e884275b2227bbbf02662ef8b5c28f559b08d900b00a0c306631"
REV = "1e02bebca7b5a8cfb2d91446685bf8510458d8eb"
P = 12
THETA = np.pi*(np.arange(P)+.5)/P
T = (1-np.cos(THETA))/2
NODES = np.stack(np.meshgrid(T,T,T,indexing="ij"), axis=-1).reshape(-1,3)


def interpolate_error(values, u):
    # Same increasing roots, tensor order and barycentric evaluation as C1-leaves.
    delta = u[...,None] - T
    hit = delta == 0
    v = ((-1.)**np.arange(P)*np.sin(THETA))/np.where(hit, 1., delta)
    v = np.where(hit.any(axis=-1, keepdims=True), hit, v)
    a,b,c = (v/v.sum(axis=-1,keepdims=True)).transpose(1,0,2)
    interpolated = np.einsum("ijk,pi,pj,pk->p", values[:P**3].reshape((P,)*3), a,b,c)
    return interpolated - values[P**3:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="side", required=True)
    modes.add_parser("before")
    after = modes.add_parser("after")
    after.add_argument("archive", type=Path)
    after.add_argument("sha256")
    after.add_argument("revision")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    before = args.side == "before"
    path = bdmk_fixture.ARCHIVE if before else args.archive.resolve()
    digest = CONTROL if before else args.sha256
    rev = REV if before else args.revision
    if comm.size != 4 or Path(bdmk_fixture.__file__).resolve() != Path("tests/bdmk_fixture.py").resolve():
        raise ValueError("use four ranks and this worktree's fixture module")
    if subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip() != rev:
        raise ValueError("unexpected evaluator revision")
    if not before and digest == CONTROL:
        raise ValueError("cannot use the control archive for the candidate")
    for file, expected in (
        (path, digest),
        (HERE/"probes.npz","a1444dad3290296b2aeb88add0db01b7a758547e3797aa15aa24beecb6cd00cd"),
        (HERE/"plan.csv","7606e143306f9811e73196add7d5494e837b2582c3d6a7cebfedff8083db01de"),
    ):
        if sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"input digest mismatch: {file}")
    with (HERE/"plan.csv").open() as stream:
        plan = [r for r in csv.DictReader(stream) if r["side"] == args.side]
    with np.load(HERE/"probes.npz",allow_pickle=False) as packet:
        boxes, offsets = packet["boxes"], packet["offsets"]
        local, xyz = packet["local"], packet["xyz_bohr"]

    out = HERE/args.side
    if comm.rank == 0:
        out.mkdir()
        print(args.side, rev, path, digest, flush=True)
        results = (out/"results.csv").open("x",newline="")
        writer = csv.DictWriter(results, fieldnames=[*plan[0],"seconds","max_rank_rss_bytes"])
        writer.writeheader()
    comm.Barrier()
    if before:
        evaluator, matrices = bdmk_fixture.load_diamond()
    else:
        # Required contract from #7: reject a non-moment archive; no default split.
        evaluator, matrices = bdmk_fixture.load_first_moment(path)
    operations = np.unique(evaluator.symmetry_operation_indices)
    if len(operations) != 192 or not np.array_equal(evaluator.direct_lattice, np.eye(3)*6.740879853675):
        raise ValueError("wrong cell or symmetry set")
    ops = operations[comm.rank::comm.size]
    evaluator = replace(evaluator, symmetry_operation_indices=ops)
    for row in plan:
        if row["status"] == "planned":
            start = perf_counter()
            index = int(row["id"])-1
            level, *ijk = boxes[index]
            h = 6.740879853675 / 2**int(level)
            sl = slice(*offsets[index:index+2])
            points = np.vstack(((ijk+NODES)*h, xyz[sl]))
            part = evaluator.density(points, matrices)*len(ops)
            total = comm.reduce(part, root=0)
            if comm.rank == 0:
                values = total/len(operations)
                error = interpolate_error(values, local[sl])
                if not np.isfinite(values).all() or not np.isfinite(error).all():
                    raise FloatingPointError(f"nonfinite values on box {row['id']}")
                peak = np.max(abs(error))
                l2 = np.sqrt(np.mean(error[:1024]**2)*h**3)
                if not np.isfinite(l2):
                    raise FloatingPointError(f"nonfinite L2 on box {row['id']}")
                np.savez_compressed(out/f"box-{row['id']}.npz",density=values,actual=error)
                row.update(status="measured",peak=peak,l2=l2)
            row["seconds"] = comm.reduce(perf_counter()-start,op=MPI.MAX,root=0)
            row["max_rank_rss_bytes"] = comm.reduce(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                                      op=MPI.MAX,root=0)
        if comm.rank == 0:
            writer.writerow(row)
            results.flush()
    if comm.rank == 0:
        results.close()


if __name__ == "__main__":
    main()
