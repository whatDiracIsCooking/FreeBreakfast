"""A stub generator for tests/pytest/test_emit_kernels.py: one unit under
`--workspace-root`, from a sibling module and the stub package, a line in
`STUB_EMIT_LOG` per run and `STUB_EMIT_SLEEP` seconds of work."""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fj"))

from shared import BANNER  # noqa: E402
from stubfj.table import VALUE  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--workspace-root", type=Path, required=True)
args = parser.parse_args()
with Path(os.environ["STUB_EMIT_LOG"]).open("a") as log:
    log.write("alpha\n")
time.sleep(float(os.environ.get("STUB_EMIT_SLEEP", "0")))
out = args.workspace_root / "integrals/kernels/alpha"
out.mkdir(parents=True, exist_ok=True)
(out / "a.cu").write_text(f"{BANNER} alpha {VALUE}\n")
