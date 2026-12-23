"""Use the frozen after driver without creating the formal packet."""

from hashlib import sha256
from pathlib import Path
import sys

from nearest25_boxes import PACKET, REVISION, paired_results

sys.path.insert(0, str(PACKET))
import measure

out = Path(sys.argv[1])
measure.OUTPUT = out / "boxes"
before = PACKET.parent / "diagnostic-nearest25/boxes/before"
assert sha256((before / "results.csv").read_bytes()).hexdigest() == (
    "75d1bbe62b20fac52fdcec76d0378035c6a4b6fcb0ca69f4fea618ce66bff854"
)
sys.argv = [__file__, "after", str(out / "first-moment.npz"), sys.argv[2], REVISION]
measure.main()
if measure.MPI.COMM_WORLD.rank == 0:
    (measure.OUTPUT / "before").symlink_to(before, target_is_directory=True)
    paired_results(measure.OUTPUT)
