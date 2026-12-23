"""Measure the fixed-image V3-D2 projection cost, not an acceptance gate."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
from unittest.mock import patch

from mpi4py import MPI
import numpy as np

sys.path.insert(0, str(Path.cwd() / "tests"))
from bdmk_fixture import ARCHIVE, load_diamond, load_first_moment
from check_bdmk_1 import quadrature
from pymuffintin.coulomb import projection
from pymuffintin.coulomb.symmetry import TreeSymmetry
from pymuffintin.coulomb.tree import AdaptiveTree
from pymuffintin.mto.mt_bdmk_projection import project_nmto_density


ORDER = 12
MAX_LEVEL = 6
TAIL = 1e-7
LIMITS = {"relative_l2": 1e-7, "relative_max": 5e-7, "absolute_charge_error": 1e-7}
POINTS_PER_RANK = 8192
COMM = MPI.COMM_WORLD


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}, allow_nan=False), flush=True)


def peak_rss_bytes():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else 1024 * rss


def memory_record(rank_peaks):
    return {"rank_peak_rss_bytes": rank_peaks, "max_rank_peak_rss_bytes": max(rank_peaks)}


def density_batch(npoints, raw, points=None, output=None):
    """Each rank receives a bounded, contiguous piece of a production level batch."""
    size, extra = divmod(npoints, COMM.size)
    counts = size + (np.arange(COMM.size) < extra).astype(np.int32)
    starts = np.r_[0, np.cumsum(counts[:-1])]
    local = np.empty((counts[COMM.rank], 3))
    COMM.Scatterv(None if points is None else [points, 3 * counts, 3 * starts, MPI.DOUBLE], local)
    values = raw(local)
    COMM.Gatherv(values, None if output is None else [output, counts, starts, MPI.DOUBLE])
    return COMM.gather(peak_rss_bytes())


def worker(evaluator, matrices):
    while npoints := COMM.bcast(None):
        density_batch(npoints, lambda p: evaluator.raw_density(p, matrices))


def tree_counts(tree, sites):
    delta = (tree.indices + .5) / (1 << tree.levels[:, None])
    delta = delta[:, None, :] - sites
    delta -= np.rint(delta)
    atom = np.argmin(np.einsum("nsi,nsi->ns", delta, delta), axis=1)
    counts = np.bincount(
        len(sites) * tree.levels + atom, minlength=(MAX_LEVEL + 1) * len(sites)
    ).reshape(MAX_LEVEL + 1, len(sites))
    return {
        "leaves": int(len(tree.levels)),
        "leaves_by_level": counts.sum(axis=1).tolist(),
        "leaves_by_atom": counts.sum(axis=0).tolist(),
        "leaves_by_level_and_atom": counts.tolist(),
    }


def run_projection(evaluator, matrices):
    sample = projection._sample_leaves
    refine = AdaptiveTree.refine
    cover = TreeSymmetry.cover
    start = perf_counter()
    last_leaves = cumulative_samples = round_index = 0
    rank_peaks = [0] * COMM.size
    splits = {"tail_marked_splits": 0, "symmetry_marked_splits": 0, "balance_splits": 0}
    cumulative_splits = dict.fromkeys(splits, 0)
    in_cover = False

    def record_cover(group, tree, max_level):
        nonlocal in_cover
        in_cover = True
        tree = cover(group, tree, max_level)
        in_cover = False
        return tree

    def record_refine(tree, marked, *, max_level):
        count = int(np.count_nonzero(marked & (tree.levels < max_level)))
        refined = refine(tree, marked, max_level=max_level)
        key = "symmetry_marked_splits" if in_cover else "tail_marked_splits"
        splits[key] += count
        splits["balance_splits"] += (len(refined.levels) - len(tree.levels)) // 7 - count
        return refined

    def sample_round(tree, density, order, symmetry, previous):
        nonlocal last_leaves, round_index, cumulative_samples, rank_peaks
        round_index += 1
        requested = tree_counts(tree, evaluator.site_fractional)
        for key, count in splits.items():
            cumulative_splits[key] += count
        emit("partition_requested", round=round_index, last_sampled_leaves=last_leaves,
             **requested, **splits, projection_seconds=perf_counter() - start)
        samples = 0

        def distributed_density(points):
            nonlocal samples, rank_peaks
            values = np.empty(len(points))
            batch = COMM.size * POINTS_PER_RANK
            for offset in range(0, len(points), batch):
                block = slice(offset, offset + batch)
                COMM.bcast(len(points[block]))
                rank_peaks = density_batch(len(points[block]), density, points[block], values[block])
            samples += len(points)
            return values

        field = sample(tree, distributed_density, order, symmetry, previous)
        last_leaves = requested["leaves"]
        cumulative_samples += samples
        rank_peaks[0] = peak_rss_bytes()
        emit("partition_sampled", round=round_index, **requested,
             new_leaves_sampled=samples // ORDER**3, new_raw_samples=samples,
             retained_tree_samples=last_leaves * ORDER**3,
             cumulative_raw_samples=cumulative_samples, projection_seconds=perf_counter() - start,
             **memory_record(rank_peaks))
        splits.update(dict.fromkeys(splits, 0))
        return field

    with (
        patch.object(TreeSymmetry, "cover", record_cover),
        patch.object(AdaptiveTree, "refine", record_refine),
        patch.object(projection, "_sample_leaves", sample_round),
    ):
        result = project_nmto_density(
            evaluator, matrices, order=ORDER, tolerance=TAIL, max_level=MAX_LEVEL
        )
    seconds = perf_counter() - start
    COMM.bcast(0)
    rank_peaks[0] = peak_rss_bytes()
    tree = result.density.tree
    counts = tree_counts(tree, evaluator.site_fractional)
    emit("projection_complete", **counts, **cumulative_splits,
         rounds=round_index, projection_seconds=seconds,
         final_tree_samples=len(tree.levels) * ORDER**3, cumulative_raw_samples=cumulative_samples,
         intermediate_samples_not_retained=cumulative_samples - len(tree.levels) * ORDER**3,
         unresolved_leaves=len(result.unresolved),
         unresolved_by_level=np.bincount(tree.levels[result.unresolved], minlength=MAX_LEVEL + 1).tolist(),
         worst_tail_rms=float(result.tail_rms.max()), symmetry_min_level=result.symmetry_min_level,
         symmetry_translation_correction=result.translation_correction,
         **memory_record(rank_peaks))
    return result


def direct_reference(evaluator, matrices):
    COMM.Barrier()
    start = perf_counter()
    a = evaluator.muffin_tin_radii[0]
    root = COMM.rank == 0
    if root:
        points, weights = quadrature(evaluator.direct_lattice[0, 0], a, evaluator.potential_sphere_radii[0])
    else:
        points = weights = None
    points = COMM.bcast(points)
    operations = evaluator._symmetry_operations()
    ops = operations[COMM.rank::COMM.size]
    local_evaluator = replace(evaluator, symmetry_operation_indices=ops)
    if root:
        emit("reference_started", independent_nodes=len(points), symmetry_operations=len(operations),
             raw_samples=len(points) * len(operations), quadrature_volume=float(weights.sum()))
    part = np.empty(len(points))
    for offset in range(0, len(points), POINTS_PER_RANK):
        block = slice(offset, offset + POINTS_PER_RANK)
        part[block] = len(ops) * local_evaluator.density(points[block], matrices)
    direct = np.empty_like(part) if root else None
    COMM.Reduce(part, direct)
    seconds = COMM.reduce(perf_counter() - start, op=MPI.MAX)
    rank_peaks = COMM.gather(peak_rss_bytes())
    if root:
        direct /= len(operations)
        emit("reference_complete", reference_seconds=seconds, raw_charge=float(weights @ direct),
             **memory_record(rank_peaks))
    return points, weights, direct


def measure_errors(result, points, weights, direct, a):
    start = perf_counter()
    field = result.density
    mask = np.linalg.norm(points, axis=1) >= .2 * a
    expected, w = direct[mask], weights[mask]
    error = abs(field.evaluate(points[mask]) - expected)
    peak = np.max(abs(expected))
    norm2 = w @ expected**2
    leaf_charge, raw_charge = field.integral(), float(weights @ direct)
    metrics = {
        "relative_l2": float(np.sqrt((w @ error**2) / norm2)),
        "relative_max": float(error.max() / peak),
        "absolute_charge_error": abs(leaf_charge - raw_charge),
    }
    representative_leaves = field.tree.locate(points[mask])
    point_miss = error > LIMITS["relative_max"] * peak
    leaves_with_misses = np.unique(representative_leaves[point_miss])
    emit("accuracy_report", **metrics, leaf_charge=leaf_charge, raw_charge=raw_charge,
         missed_comparisons=[name for name, value in metrics.items() if value > LIMITS[name]],
         masked_probe_count=int(mask.sum()), representative_leaves=len(np.unique(representative_leaves)),
         pointwise_max_violations=int(point_miss.sum()), leaves_with_max_violation=len(leaves_with_misses),
         leaves_with_max_violation_below_tail_target=int(np.count_nonzero(
             result.tail_rms[leaves_with_misses] <= TAIL)), score_seconds=perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("reference", "first-moment"))
    parser.add_argument("candidate_archive", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    if COMM.size != 4:
        raise ValueError("use four MPI ranks for both sides of the comparison")
    root = COMM.rank == 0
    reference = args.split == "reference"
    source = ARCHIVE if reference else args.candidate_archive
    evaluator, matrices = load_diamond() if reference else load_first_moment(source)
    if len(evaluator.k_cartesian) != 1 or len(evaluator.site_fractional) != 8:
        raise ValueError("expected the one-k, eight-site diamond archive")
    if not reference:
        with np.load(ARCHIVE, allow_pickle=False) as control:
            for key in ("direct_lattice", "site_fractional", "muffin_tin_radii", "potential_sphere_radii"):
                if not np.array_equal(getattr(evaluator, key), control[key]):
                    raise ValueError(f"independent quadrature requires matched geometry: {key}")
    COMM.Barrier()
    if root:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        emit("study_started", split=args.split, archive=str(source.resolve()),
             archive_sha256=sha256(source.read_bytes()).hexdigest(), order=ORDER,
             max_level=MAX_LEVEL, marking_tail_rms=TAIL, historical_leaf_reference=4096,
             accuracy_comparisons=LIMITS, ranks=COMM.size, points_per_rank=POINTS_PER_RANK,
             atom_assignment="nearest periodic center to leaf center; ties use the first site")
        result = run_projection(evaluator, matrices)
        field = result.density
        file = args.output_dir / "tree.npz"
        with file.open("xb") as stream:
            np.savez(stream, origin=field.tree.origin, lattice=field.tree.lattice,
                     levels=field.tree.levels, indices=field.tree.indices,
                     coefficients=field.coefficients, tail_rms=result.tail_rms)
        emit("tree_saved", file=str(file.resolve()))
    else:
        worker(evaluator, matrices)
    points, weights, direct = direct_reference(evaluator, matrices)
    if root:
        measure_errors(result, points, weights, direct, evaluator.muffin_tin_radii[0])
    rank_peaks = COMM.gather(peak_rss_bytes())
    if root:
        emit("study_complete", **memory_record(rank_peaks))


if __name__ == "__main__":
    main()
