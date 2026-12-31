"""The Z-vector solves deflated by the last point's Ritz vectors (#7707):
`run` and `table`, over the release binary built with `recycled.patch`.

A point is a carried step already on this box (`POINTS`): its config, its
start and the point before it. `run` runs it twice, one run a hold:

- `keep`: today's step, whose three solves write their directions p and
  products H̃p (`last_<column>.f64`), and those of a solve from zero to
  1e-10 beside them (`cold_<column>.f64`). `ritz` turns each point's into its
  space, W and H̃W, by Rayleigh and Ritz on the pencil (H̃, diag(H)), on the
  host with no product.
- `compare`: today's step again, each of its three solves then repeated on
  the same H̃ and start by every variant. `last` is the space of the point
  before, `exact` this point's own from its `cold` directions, its images
  recomputed and not counted: a space that is not stale at all.

Every run takes the card's lock itself: never wrap this in `with_gpu_card`.
Needs numpy.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "step_redundancy")]
import ledger  # noqa: E402
import workstation  # noqa: E402

SIZES = (2, 4, 8)
# Directions whose Gram matrix's eigenvalue is under this share of the largest
# are dropped. A direction's product is within about 5e-7 of H̃'s (the relaxed
# CI response), and a combination amplifies that by at most 1 / √CUTOFF.
CUTOFF = 1e-6
COLUMNS = ("state 0", "state 1", "h_PQ")
PATHS = {"psb3": ("previous", "step"), "decapentaene": ("previous", "step")}
STEPS = range(20, 24)


def points(shared: Path) -> dict[str, tuple[Path, str | None]]:
    """Each point's config and the point its space comes from, None for one
    that is only kept."""
    out = {}
    for system, (before, at) in PATHS.items():
        base = shared / "m153" / "base" / "cuda" / system
        out[f"{system}-{before}"] = (base / f"{before}.toml", None)
        out[f"{system}-{at}"] = (base / f"{at}.toml", f"{system}-{before}")
    base = shared / "m146" / "trajectory" / "base"
    for n in (STEPS[0] - 1, *STEPS):
        before = f"step-{n - 1}" if n in STEPS else None
        out[f"step-{n}"] = (base / f"step_{n:04d}.toml", before)
    return out


def here(config: Path, into: Path) -> dict:
    """`config` with its starts beside it, its geometry in this checkout or
    beside it, and `into` as its output."""
    c = tomllib.loads(config.read_text())
    c["input"] = str(config.parent / Path(c["input"]).name)
    if earlier := c["casscf"].get("earlier_input"):
        one = isinstance(earlier, str)
        beside = [
            str(config.parent / Path(d).name) for d in ([earlier] if one else earlier)
        ]
        c["casscf"]["earlier_input"] = beside[0] if one else beside
    xyz = c["molecule"]["xyz"]
    if "/worktrees/" in xyz:
        inside = xyz.split("/worktrees/", 1)[1].split("/", 1)[1]
        c["molecule"]["xyz"] = str(ledger.ROOT / inside)
    c["output"] = str(into)
    return c


def ritz(kept: Path, tag: str, into: Path) -> dict:
    """The space of the largest m at the head of `into`, its vectors
    ascending in θ and wᵀ diag(H) w = 1."""
    inverse = np.fromfile(kept / "inverse.f64")
    n, d = len(inverse), 1.0 / inverse
    both = [np.fromfile(kept / f"{tag}_{c}.f64").reshape(-1, 2, n) for c in range(3)]
    p = np.concatenate([b[:, 0] for b in both]).T
    ap = np.concatenate([b[:, 1] for b in both]).T
    norm = np.sqrt(np.einsum("ij,i,ij->j", p, d, p))
    p, ap = p / norm, ap / norm
    gram, v = np.linalg.eigh(p.T @ (d[:, None] * p))
    keep = gram > CUTOFF * gram[-1]
    v = v[:, keep] / np.sqrt(gram[keep])
    projected = v.T @ (p.T @ ap) @ v
    asymmetry = np.abs(projected - projected.T).max()
    theta, y = np.linalg.eigh(0.5 * (projected + projected.T))
    y = v @ y[:, : max(SIZES)]
    w, aw = p @ y, ap @ y
    left = np.linalg.norm(
        (aw - d[:, None] * w * theta[: max(SIZES)]) / np.sqrt(d)[:, None], axis=0
    )
    into.mkdir(parents=True, exist_ok=True)
    w.T.tofile(into / "space_w.f64")
    aw.T.tofile(into / "space_aw.f64")
    return {
        "directions": p.shape[1],
        "kept": int(keep.sum()),
        "pairs": n,
        "asymmetry": float(asymmetry),
        "theta": theta[: max(SIZES)].tolist(),
        "largest": float(theta[-1]),
        "left": left.tolist(),
    }


def one(args, name: str, config: Path, env: dict[str, str]) -> Path:
    """A run named `name`, or the one already there."""
    into = args.into / name
    if (into / "timing.json").exists():
        return into
    path = args.into / f"{name}.toml"
    path.write_text(ledger.toml_text(here(config, into), f"# {name}: recycled.py"))
    os.environ.update(env)
    workstation.run_config(
        "cuda", args.binary, path, args.into / f"{name}.log", args.commit
    )
    for key in env:
        del os.environ[key]
    return into


def cmd_run(args) -> None:
    args.into.mkdir(parents=True, exist_ok=True)
    every = points(args.shared)
    for name in args.only or every:
        config, _ = every[name]
        kept = args.into / f"{name}.kept"
        if not (args.into / f"{name}-keep" / "timing.json").exists():
            shutil.rmtree(kept, ignore_errors=True)
            kept.mkdir()
        run = one(
            args,
            f"{name}-keep",
            config,
            {"FB_RECYCLE": "", "FB_RECYCLE_KEEP": str(kept)},
        )
        spaces = {}
        for tag in ("last", "cold"):
            space = args.into / f"{name}.{tag}"
            spaces[tag] = ritz(kept, tag, space)
            for file in ("casscf_orbitals.npy", "casscf_ci.npy"):
                shutil.copy(run / file, space / file)
        (args.into / f"{name}.ritz.json").write_text(json.dumps(spaces, indent=1))
    for name in args.only or every:
        config, before = every[name]
        if before is None:
            continue
        spaces = f"last={args.into / before}.last:exact={args.into / name}.cold"
        one(
            args,
            f"{name}-compare",
            config,
            {"FB_RECYCLE": ",".join(map(str, SIZES)), "FB_RECYCLE_FROM": spaces},
        )


ROW = re.compile(
    r"recycled: call (\d) (.+?): products (\d+) residual (\S+) off (\S+) b (\S+) "
    r"rho (\S+) tolerance (\S+) sigmas (\d+) seconds (\S+)"
)
STOPPED = re.compile(r"recycled: call (\d) (.+?): stopped after (\d+) products: (.*)")
IMAGE = re.compile(
    r"recycled: space (\S+) vector (\d): theta (\S+) stale (\S+) images off (\S+)"
)


def read(log: Path) -> dict:
    text = log.read_text()
    rows: dict[str, list] = {}
    for m in ROW.finditer(text):
        fields = ("products", "residual", "off", "b", "rho", "tolerance", "sigmas", "s")
        rows.setdefault(m[2], [None] * 3)[int(m[1])] = dict(
            zip(fields, map(float, m.groups()[2:]), strict=True)
        )
    for m in STOPPED.finditer(text):
        rows.setdefault(m[2], [None] * 3)[int(m[1])] = {
            "stopped": int(m[3]),
            "why": m[4],
        }
    images = [(m[1], *map(float, m.groups()[1:])) for m in IMAGE.finditer(text)]
    return {"rows": rows, "images": images}


def cmd_table(args) -> None:
    """The page's tables; exits 1 when an acceptance line fails."""
    record, failed = {}, 0
    for name, (_, before) in points(args.shared).items():
        log = args.into / f"{name}-compare.log"
        if before is None or not log.exists():
            continue
        got = read(log)
        record[name] = got | {
            "ritz": json.loads((args.into / f"{name}.ritz.json").read_text()),
            "meta": json.loads(log.with_suffix(".meta.json").read_text()),
        }
        plain = sum(r["products"] for r in got["rows"]["library"])
        print(f"\n### {name}\n")
        print(
            "| Solve | Products | Sum | Refresh | Net saved | Sigmas "
            "| ‖Δλ‖ μ_min / τ | over ‖b‖ too |"
        )
        print("|---|---|---:|---:|---:|---:|---:|---:|")
        for row, columns in got["rows"].items():
            m = int(row.split()[1]) if " " in row else 0
            refresh = m if "last" in row and "fresh" in row else 0
            counts = ", ".join(
                f"stopped at {c['stopped']}"
                if "stopped" in c
                else f"{c['products']:.0f}"
                for c in columns
            )
            if any("stopped" in c for c in columns):
                print(f"| {row} | {counts} | | | | | | |")
                continue
            total = sum(c["products"] for c in columns)
            # ‖Δλ‖ over τ / μ_min, step_tolerances' bar with its ‖b^x‖ on
            # both sides, and over τ ‖b‖ / μ_min, b this column's own.
            off = [c["off"] * c["rho"] / c["tolerance"] for c in columns]
            own = max(o / c["b"] for o, c in zip(off, columns, strict=True))
            failed += max(off) > 1
            print(
                f"| {row} | {counts} | {total:.0f} | {refresh} "
                f"| {plain - total - refresh:+.0f} "
                f"| {sum(c['sigmas'] for c in columns):.0f} "
                f"| {max(off):.2g} | {own:.2g} |"
            )
        same = [c["products"] for c in got["rows"]["library"]] == [
            c["products"] for c in got["rows"]["plain"]
        ]
        failed += not same
        print(f"\nempty space's counts the library's: {'ok' if same else 'FAILED'}")
        for space, j, theta, stale, off in got["images"]:
            print(
                f"  {space} {j:.0f}: θ {theta:.4f}, stale {stale:.4f}, images {off:.1e}"
            )
    (HERE / "recycled.json").write_text(json.dumps(record, indent=1) + "\n")
    sys.exit(failed > 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "table"))
    parser.add_argument("--only", nargs="*", help="points, by default every one")
    parser.add_argument("--into", type=Path, default=HERE / "runs" / "recycled")
    parser.add_argument(
        "--shared", type=Path, required=True, help="the primary checkout's .temp/"
    )
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--commit", default="78a6aa877+recycled.patch")
    args = parser.parse_args()
    {"run": cmd_run, "table": cmd_table}[args.command](args)


if __name__ == "__main__":
    main()
