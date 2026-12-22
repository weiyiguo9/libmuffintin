"""Local box comparison for the combined first-moment/nearest-25 diagnostic."""

import csv
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch


PACKET = Path.home() / "tmp/nmto-lead-archive/V3-D1a/boxes"
REVISION = "828c9f8d3322c03634865e4d564484225b8e205d"


def paired_results(output: Path) -> None:
    with (output / "before/results.csv").open() as before, (
        output / "after/results.csv"
    ).open() as after, (output / "paired.csv").open("x", newline="") as paired:
        writer = csv.writer(paired)
        writer.writerow([
            "id", "level", "i", "j", "k", "before_status", "before_peak", "after_peak",
            "delta_peak", "before_l2", "after_l2", "delta_l2",
        ])
        for base, new in zip(csv.DictReader(before), csv.DictReader(after), strict=True):
            writer.writerow([
                *(base[key] for key in ("id", "level", "i", "j", "k", "status")),
                base["peak"], new["peak"], float(new["peak"]) - float(base["peak"]),
                base["l2"], new["l2"], float(new["l2"]) - float(base["l2"]),
            ])


def main() -> None:
    (root,) = sys.argv[1:]
    archive = Path(root).resolve() / "candidate.npz"
    output = archive.parent / "boxes"
    digest = sha256(archive.read_bytes()).hexdigest()
    sys.path.insert(0, str(PACKET))
    import measure
    from nearest25 import load_candidate

    comm = measure.MPI.COMM_WORLD
    if comm.rank == 0:
        print("Diagnostic only: reference/fixed versus first-moment/nearest-25.")
        print(f"Before IDs 1–7 are archived at {measure.REV}; both fresh sides use {REVISION}.")
        print("The archived manifest forecasts do not apply to the combined change.")
    with patch.object(measure, "OUTPUT", output), patch.object(measure, "REV", REVISION):
        with patch.object(sys, "argv", [__file__, "before"]):
            measure.main()
        with (
            patch.object(measure.bdmk_fixture, "load_first_moment", load_candidate),
            patch.object(sys, "argv", [__file__, "after", str(archive), digest, REVISION]),
        ):
            measure.main()
    if comm.rank == 0:
        paired_results(output)


if __name__ == "__main__":
    main()
