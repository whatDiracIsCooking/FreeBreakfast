"""The MO store fb-cc's EOM-CCSD phase tests read (#3607): the tree's own
fitted tensor in the orbitals of `eom_ccsd_terms.json`'s frozen-core water,
so the phases run over the dense script's B with no SCF or manager in the
test.

The tree's binary runs over a copy of `fb-steps`' committed run directory
`steps/tests/data/runs/h2o_ccpvdz` (the water's DF-RHF over cc-pVDZ /
cc-pVDZ-JKFIT, `[eri] schwarz_threshold = 0`), its `orbitals.npy` and
`orbital_energies.npy` replaced by the JSON's `c` (the tree's AO
normalisation) and `eps`, with the SCF loaded, `[ccsd]` planning the MO
store and `[mo_store] write = true`:

    cargo run --locked -p fb-steps --bin free-breakfast -- <config>

and this script copies its three blocks, as written (`docs/step_files.md`,
"What each step writes"), into this directory:

- `eom_h2o_ccpvdz_fc_mo_store_oo.npy`: (ij|Q), `n_occ (n_occ + 1) / 2 x
  n_aux`, Fortran order;
- `eom_h2o_ccpvdz_fc_mo_store_vo.npy`: (ai|Q), `n_vir n_occ x n_aux`;
- `eom_h2o_ccpvdz_fc_mo_store_vv.npy`: (ab|Q), `n_vir (n_vir + 1) / 2 x
  n_aux`.

`eom_mo_store.json` records the command, the card, the revision and the
shapes. Checked before writing: each block has the case's shape. Its
staleness guard is `fb-steps`' `tests/eom_mo_store_device.rs`, which
builds the same store through the chain and holds the committed blocks
to it.

Usage (from the checkout root, with the CMake project built):

    CUDA_VISIBLE_DEVICES=<k> uv run --frozen \\
        python cc/gpu/tests/data/eom_mo_store_reference.py
"""

from __future__ import annotations

import datetime
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RUNS = ROOT / "steps" / "tests" / "data" / "runs"
TERMS = HERE / "eom_ccsd_terms.json"
CASE = "h2o_ccpvdz_fc"
PREFIX = "eom_h2o_ccpvdz_fc_mo_store"
MANIFEST = HERE / "eom_mo_store.json"
COMMAND = (
    "CUDA_VISIBLE_DEVICES=<k> uv run --frozen "
    "python cc/gpu/tests/data/eom_mo_store_reference.py"
)
BINARY = ["cargo", "run", "--locked", "-p", "fb-steps", "--bin", "free-breakfast", "--"]


def config(source: Path, output: Path) -> str:
    """The run directory's config, reading `source` and writing `output`:
    its own `output` line dropped, the geometry absolute, the SCF loaded,
    `[ccsd]` and the store's files."""
    lines = []
    for line in (RUNS / "h2o_ccpvdz.toml").read_text().splitlines():
        if line.startswith("output") or line.startswith("#"):
            continue
        if line.startswith("xyz"):
            line = f'xyz = "{RUNS / "h2o_ccpvdz.xyz"}"'
        lines.append(line)
        if line == "[scf]":
            lines.append("load = true")
    head = f'input = "{source}"\noutput = "{output}"\n'
    return head + "\n".join(lines) + "\n[ccsd]\n[mo_store]\nwrite = true\n"


def main() -> None:
    case = next(c for c in json.loads(TERMS.read_text())["cases"] if c["name"] == CASE)
    c = np.array(case["arrays"]["c"]["values"], dtype=np.float64)
    eps = np.array(case["arrays"]["eps"]["values"], dtype=np.float64)
    n = eps.size
    assert c.shape == (n, n), c.shape
    f, o, v, q = (case[k] for k in ("frozen", "n_act", "n_vir", "n_aux"))
    n_occ = f + o
    assert n_occ + v == n, (n_occ, v, n)
    shapes = {
        "oo": (n_occ * (n_occ + 1) // 2, q),
        "vo": (v * n_occ, q),
        "vv": (v * (v + 1) // 2, q),
    }
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        source, output = scratch / "in", scratch / "out"
        shutil.copytree(RUNS / "h2o_ccpvdz", source)
        np.save(source / "orbitals.npy", c)
        np.save(source / "orbital_energies.npy", eps)
        path = scratch / "config.toml"
        path.write_text(config(source, output))
        subprocess.run([*BINARY, str(path)], cwd=ROOT, check=True)
        for block, shape in shapes.items():
            got = np.load(output / f"mo_store_{block}.npy")
            assert got.shape == shape, (block, got.shape, shape)
            written = output / f"mo_store_{block}.npy"
            shutil.copyfile(written, HERE / f"{PREFIX}_{block}.npy")
    rev = subprocess.run(
        ["git", "rev-parse", "--short=8", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    card = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()[0]
    manifest = {
        "command": COMMAND,
        "binary": " ".join(BINARY) + " <config>",
        "config": config(Path("<scratch>/in"), Path("<scratch>/out")).replace(
            f"{ROOT}/", ""
        ),
        "source": f"steps/tests/data/runs/h2o_ccpvdz at {TERMS.name}'s {CASE} orbitals",
        "card": card,
        "backend": "CUDA",
        "rev": rev,
        "profile": "dev",
        "date": datetime.date.today().isoformat(),
        "blocks": {
            k: {"file": f"{PREFIX}_{k}.npy", "shape": list(shape)}
            for k, shape in shapes.items()
        },
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {MANIFEST.relative_to(ROOT)} and the three blocks")


if __name__ == "__main__":
    main()
