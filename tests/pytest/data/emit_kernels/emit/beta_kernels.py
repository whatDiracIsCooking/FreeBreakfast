"""The second stub generator: one unit under `--workspace-root`, scaled by
its own argument, importing nothing of the fixture."""

import argparse
import os
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--scale", type=int, default=1)
parser.add_argument("--workspace-root", type=Path, required=True)
args = parser.parse_args()
with Path(os.environ["STUB_EMIT_LOG"]).open("a") as log:
    log.write("beta\n")
time.sleep(float(os.environ.get("STUB_EMIT_SLEEP", "0")))
out = args.workspace_root / "integrals/kernels/beta"
out.mkdir(parents=True, exist_ok=True)
(out / "b.cu").write_text(f"// stub beta {args.scale}\n")
