"""Size Λ on the device (#5413): sizing.md, from the step's own plan.

    uv run python experimental/device_lambda/sizing.py [--binary B]

Runs `free-breakfast <config> --budget-only` with no card visible
(`CUDA_VISIBLE_DEVICES=""`, so `Backing::Dry`: nothing allocated, nothing
run) on the carried step's config for L-RSB
(`../step_tolerances/carried_step.toml`) and decapentaene
(`../step_redundancy/step.toml`), reads the dimensions line and the budget
table it prints, and writes `sizing.md` beside this file. Every byte count
in the table is either a cell the plan printed or a product of the counts
it printed (n_aux, n_ao) and the config's (ncas, nelecas, charge, the xyz's
atoms); none is typed in.

The carried configs read `input` and `[casscf] earlier_input`, the path's
two earlier points, which `../step_redundancy/ledger.py run` makes. Where
they are absent (they are gitignored and a full run each), the plan is the
same with stand-ins: setup checks only that each loaded file is there at
its shape, so the script writes, under the scratch directory `--into`, a
directory of zero-filled `.npy` files at the shapes setup's refusal names,
one refusal at a time. The plan's bytes are a function of the dimensions
alone, so the stand-ins change no line of it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
GIB = 1 << 30
MIB = 1 << 20

# The two cards' memory: an 80 GB card at this box's H100 PCIe's reading
# (`nvidia-smi`'s memory.total, 81559 MiB), a 96 GB one at 96 GiB as built
# (a GH200's six 16 GiB stacks; no such card here to read).
CARDS = {"80 GB": 81559 * MIB, "96 GB": 96 * GIB}
# docs/memory.md, "Caps and margins": a defaulted cap is the free memory less
# the larger of 4 GiB and 5% of the total.
MARGIN_FLOOR = 4 * GIB
# integrals::streamed_scratch's tile cap, `[nevpt2] tile_mib`'s default.
TILE_MIB = 256

Z = {"H": 1, "He": 2, "C": 6, "N": 7, "O": 8, "F": 9, "S": 16, "Cl": 17}

SYSTEMS = (
    (
        "lrsb",
        "L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT",
        HERE.parent / "step_tolerances" / "carried_step.toml",
    ),
    (
        "decapentaene",
        "Decapentaene π SA(2)-CAS(10,10), cc-pVDZ / cc-pVDZ-JKFIT",
        HERE.parent / "step_redundancy" / "step.toml",
    ),
)


def toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, list):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    return repr(v)


def toml_text(config: dict) -> str:
    top = [
        f"{k} = {toml_value(v)}" for k, v in config.items() if not isinstance(v, dict)
    ]
    tables = []
    for k, v in config.items():
        if isinstance(v, dict):
            tables.append(f"\n[{k}]")
            tables += [f"{kk} = {toml_value(vv)}" for kk, vv in v.items()]
    return "\n".join(top + tables) + "\n"


def write_npy_zeros(path: Path, shape: tuple[int, ...]) -> None:
    """A zero-filled little-endian f64 C-order .npy, written without numpy."""
    dims = ", ".join(str(d) for d in shape) + ("," if len(shape) == 1 else "")
    header = f"{{'descr': '<f8', 'fortran_order': False, 'shape': ({dims}), }}"
    pad = 64 - (10 + len(header) + 1) % 64
    header = header + " " * pad + "\n"
    count = 1
    for d in shape:
        count *= d
    with path.open("wb") as f:
        f.write(
            b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header.encode()
        )
        f.truncate(f.tell() + 8 * count)


def staged_config(source: Path, into: Path) -> Path:
    """The config with its paths absolute and no output; a missing input
    or earlier_input pointed at a stand-in directory under `into`."""
    config = tomllib.loads(source.read_text())
    base = source.parent
    config.pop("output", None)
    config["molecule"]["xyz"] = str((base / config["molecule"]["xyz"]).resolve())
    for table, key, name in (
        (None, "input", "input"),
        ("casscf", "earlier_input", "earlier"),
    ):
        holder = config if table is None else config.get(table, {})
        if key not in holder:
            continue
        path = (base / holder[key]).resolve()
        if not path.is_dir():
            path = into / name
            path.mkdir(parents=True, exist_ok=True)
        holder[key] = str(path)
    out = into / "config.toml"
    out.write_text(toml_text(config))
    return out


# Setup's refusals of a stand-in (`steps::check_file`, the start's record):
# a file missing, an array of another shape, a record of another frame.
MISSING = re.compile(r"'(?P<path>/[^']+)' is missing")
SHAPE = re.compile(
    r"'(?P<path>/[^']+\.npy)' has shape \[[\d, ]*\], not \[(?P<shape>[\d, ]*)\]"
)
FRAME = re.compile(
    r"'(?P<path>/[^']+\.json)' is of .*, not the config's (?P<want>.*)$", re.M
)
WANT = re.compile(
    r"states \[(?P<states>[\d, ]*)\] and the coupling \[(?P<p>\d+),(?P<q>\d+)\] "
    r"at pieces = (?P<pieces>Some\(true\)|Some\(false\)|None)"
)


def stand_in(text: str, into: Path, made: dict) -> bool:
    """One stand-in for setup's first refusal under `into`; false where the
    refusal is no stand-in's (or the same one again)."""
    for pattern in (SHAPE, MISSING, FRAME):
        m = pattern.search(text)
        if m and m["path"].startswith(str(into)):
            break
    else:
        return False
    path = Path(m["path"])
    key = (m["path"], pattern.pattern)
    made[key] = made.get(key, 0) + 1
    if made[key] > 1:
        return False
    if path.suffix == ".npy":
        shape = (
            (1,)
            if pattern is MISSING
            else tuple(int(x) for x in m["shape"].replace(" ", "").split(",") if x)
        )
        write_npy_zeros(path, shape)
        return True
    record: dict = {"rho": 0.0}
    if pattern is FRAME:
        w = WANT.search(m["want"])
        if not w:
            return False
        pieces = {"Some(true)": True, "Some(false)": False, "None": None}[w["pieces"]]
        states = [int(x) for x in w["states"].replace(" ", "").split(",") if x]
        record |= {
            "states": states,
            "quasi_degenerate": {"mix": [1.0]},
            "coupling": {"states": [int(w["p"]), int(w["q"])], "pieces": pieces},
        }
    path.write_text(json.dumps(record))
    return True


def plan(binary: Path, source: Path, into: Path) -> str:
    """The plan's printed text, its stand-ins made a refusal at a time."""
    into.mkdir(parents=True, exist_ok=True)
    config = staged_config(source, into)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""}
    made: dict = {}
    while True:
        run = subprocess.run(
            [str(binary), str(config), "--budget-only"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        text = run.stdout + run.stderr
        (into / "plan.txt").write_text(text)
        if run.returncode == 0:
            return run.stdout
        if not stand_in(text, into, made):
            sys.exit(f"{source}: the plan was refused ({into / 'plan.txt'}):\n{text}")


UNITS = {"B": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30, "TiB": 1 << 40}


def parse_bytes(cell: str) -> float | None:
    """A cell of `fb_core_gpu::budget::bytes`: `-`, `none`, `512 B`, `1.50 GiB`."""
    cell = cell.strip()
    if cell in ("-", "", "none", "default"):
        return None
    value, unit = cell.split()
    return float(value) * UNITS[unit]


def parse_table(text: str) -> dict:
    """The dimensions line and the budget table's rows, by `Ledger::table`'s
    fixed widths (a name of 22, a cell of 13)."""
    dims = re.search(r"(\d+) AOs, .*?; (\d+) aux functions, .*?; (\d+) GPUs", text)
    if not dims:
        sys.exit("no dimensions line in the plan's text")
    lines = text.splitlines()
    head = next(i for i, ln in enumerate(lines) if ln.startswith("step "))
    names = re.split(r"\s{2,}", lines[head][22:].strip())
    rows: dict[str, dict[str, str]] = {}
    for ln in lines[head + 1 :]:
        if ln.startswith("host:"):
            break
        name = ln[:22].strip()
        cells = [ln[22 + 13 * i : 22 + 13 * (i + 1)].strip() for i in range(len(names))]
        rows[name] = dict(zip(names, cells, strict=True))
    state = re.search(r"memory budget: (\S+)", text)[1]
    cards = re.search(r"^cards: (.*)$", text, re.M)[1]
    scratch = {}
    m = re.search(r"^scratch device 0: (.*)$", text, re.M)
    if m:
        at = lines.index(m[0]) + 1
        while at < len(lines) and lines[at].startswith("  "):
            name, size = lines[at][2:22].strip(), lines[at][22:35].strip()
            scratch[name] = size
            at += 1
    remainder = re.search(r"^remainder device 0: (.*)$", text, re.M)
    return {
        "n_ao": int(dims[1]),
        "n_aux": int(dims[2]),
        "gpus": int(dims[3]),
        "rows": rows,
        "state": state,
        "cards": cards,
        "scratch_line": m[1] if m else None,
        "scratch": scratch,
        "remainder": remainder[1] if remainder else None,
    }


def frame(source: Path, n_ao: int) -> dict:
    """The walks' frame: core from the xyz's electrons, the charge and the
    active space; virtual the rest of n_ao (no orbital dropped)."""
    config = tomllib.loads(source.read_text())
    xyz = (source.parent / config["molecule"]["xyz"]).resolve()
    atoms = [ln.split()[0] for ln in xyz.read_text().splitlines()[2:] if ln.strip()]
    electrons = sum(Z[a] for a in atoms) - config["molecule"].get("charge", 0)
    act, nel = config["casscf"]["ncas"], config["casscf"]["nelecas"]
    core = (electrons - nel) // 2
    seeds = len(config.get("gradient", {}).get("roots", [])) + (
        1 if "nac" in config else 0
    )
    tile = config.get("nevpt2", {}).get("tile_mib", TILE_MIB)
    return {
        "core": core,
        "act": act,
        "virt": n_ao - core - act,
        "seeds": seeds,
        "tile": tile,
    }


def slot_doubles(aux: int, nc: int, nv: int, tile_mib: int) -> int:
    """integrals::streamed_scratch: a slot's doubles under the tile cap."""
    rows = max(1, min(nc * nv, (tile_mib << 20) // 8 // (2 * aux)))
    return min(aux * nc * nv, max(rows * aux, aux * max(nc, nv)))


def gib(n: float) -> str:
    return f"{n / GIB:.2f} GiB"


def section(
    name: str, title: str, source: Path, into: Path, binary: Path
) -> tuple[list, dict]:
    text = plan(binary, source, into / name)
    t = parse_table(text)
    f = frame(source, t["n_ao"])
    q, n = t["n_aux"], t["n_ao"]
    nc, a, nv, k = f["core"], f["act"], f["virt"], f["seeds"]
    rows = t["rows"]
    dev = "device 0"
    total_cell = rows["total"][dev]
    printed = re.search(r"^total +(\S+ \S+)", text, re.M)[1]
    total = parse_bytes(total_cell)
    remainder = parse_bytes(rows.get("remainder", {}).get(dev, "-")) or 0.0
    fixed = total - remainder

    lam = 8 * q * n * n  # Λ_L, n_aux n_mo², a seed
    corner = 8 * q * nc * nv  # one of Λ's core–virtual corners, a seed
    drained = 2 * corner  # the cv and vc corners the walks' bars drain onto
    slot = 8 * slot_doubles(q, nc, nv, f["tile"])

    out = [f"### {title}", ""]
    out += [
        f"The plan: `free-breakfast {source.relative_to(ROOT)} --budget-only`, "
        f"memory budget {t['state']}; cards: {t['cards']}. "
        f"{n} AOs (= orbitals), {q} aux functions, {t['gpus']} GPU; the frame "
        f"{nc} core, {a} active, {nv} virtual; {k} seeds "
        f"(`[gradient] roots` and `[nac]`), tile cap {f['tile']} MiB.",
        "",
        "#### The tensors",
        "",
        "| Tensor | Shape | A seed | At the step's seeds | Where it lies today |",
        "|---|---|---|---|---|",
        f"| Λ, whole | n_aux n_mo² | {gib(lam)} | {gib(k * lam)} ({k}) | the heap, "
        "`nevpt2_response`'s `Output` |",
        "| Λ's cv + vc corners, what the walks' drains write | "
        f"2 n_aux n_core n_virt | {gib(drained)} | {gib(k * drained)} ({k}) "
        "| the heap, inside Λ |",
        f"| Λ's cv corner alone (Λ_L symmetrized, so vc folded onto it) | "
        f"n_aux n_core n_virt | {gib(corner)} | {gib(k * corner)} ({k}) | the heap |",
        f"| B in the MO basis, the walks' source | n_aux n_mo² | {gib(lam)} | one, "
        "every seed's | the pinned host end `EriManager::transform` fills |",
        "| B_cv (and B_vc), the streamed blocks | n_aux n_core n_virt | "
        f"{gib(corner)} each | one, every seed's | inside B's host end |",
        "| A walk slot (four: two source, two bar) | "
        f"`streamed_scratch` at {f['tile']} MiB | {gib(slot)} | {gib(4 * slot)} "
        f"the four; at {k} seeds a bar slot is 1/{k} of one | "
        "`nevpt2_response`'s scratch on gpu0 |",
        "",
        "#### What holds device 0 while the walks run, by tenant (the plan's cells)",
        "",
        "| Tenant | device 0 | pinned 0 | heap |",
        "|---|---|---|---|",
    ]
    skip = {
        "total",
        "total, given back",
        "cap used",
        "cap as written",
        "  plain sum",
        "  lower bound",
    }
    for name_, cells in rows.items():
        if name_ in skip:
            continue
        got = [cells.get(c, "") for c in (dev, "pinned 0", "heap")]
        out.append(f"| {name_} | " + " | ".join(got) + " |")
    got = [rows["total"].get(c, "") for c in ("pinned 0", "heap")]
    out.append(f"| **total** | **{total_cell}** | " + " | ".join(got) + " |")
    out.append("")
    if t["scratch"]:
        out.append(
            "Device 0's scratch pool, packed (each step's region; packed regions "
            "overlap, so a step's is held only through its own body): "
            f"{t['scratch_line']}."
        )
        out.append("")
        out += ["| Step's region | Bytes |", "|---|---|"]
        out += [f"| {s} | {b} |" for s, b in t["scratch"].items()]
        out.append("")
    if t["remainder"]:
        out += [
            f"The remainder: {t['remainder']}. It is elastic: `eri` claims B's "
            "resident rows in what every other charge leaves under the cap, so on a "
            "card it takes the room nobody declared, and a device-resident Λ would "
            "come out of it, B's rows streaming instead.",
            "",
        ]

    peaks = {
        "today": total,
        "Λ whole, every seed": total + k * lam,
        "Λ's cv + vc corners, every seed": total + k * drained,
        "Λ's cv corner alone, every seed": total + k * corner,
        "Λ's cv + vc corners, one seed at a time": total + drained,
    }
    out += [
        "#### The device peak, today and with Λ resident",
        "",
        "Each with Λ's bytes added to today's whole total (the remainder's B rows "
        "kept whole), and beside it the floor: the declared charges without the "
        "elastic remainder. A card's cap is its memory less the larger of 4 GiB "
        'and 5% (`docs/memory.md`, "Caps and margins"). Margin = cap less peak; '
        "negative is past it.",
        "",
        "| Device 0 | Peak | Floor (no B rows) | 80 GB margin | 80 GB floor margin "
        "| 96 GB margin | 96 GB floor margin |",
        "|---|---|---|---|---|---|---|",
    ]
    caps = {c: m - max(MARGIN_FLOOR, m // 20) for c, m in CARDS.items()}
    margins = {}
    for label, peak in peaks.items():
        floor = peak - remainder
        shown = total_cell if label == "today" else gib(peak)
        cells = [label, f"**{shown}**" if label == "today" else shown, gib(floor)]
        for c in CARDS:
            cells += [gib(caps[c] - peak), gib(caps[c] - floor)]
        margins[label] = {c: (caps[c] - peak, caps[c] - floor) for c in CARDS}
        out.append("| " + " | ".join(cells) + " |")
    out.append("")
    claims, claim_lines = resident_claims(
        (total, k, lam, drained, corner, q, n), caps, ordered=name == "lrsb"
    )
    out += claim_lines
    heap_cell = rows["nevpt2_response"]["heap"]
    data = {
        "printed": printed,
        "heap_cell": heap_cell,
        "heap": parse_bytes(heap_cell),
        "total_cell": total_cell,
        "total": total,
        "fixed": fixed,
        "remainder": remainder,
        "margins": margins,
        "caps": caps,
        "k": k,
        "lam": lam,
        "drained": drained,
        "corner": corner,
        "claims": claims,
    }
    return out, data


# Seconds each resident claim takes off the x86 H100 PCIe step, by the page
# that measured it, for the order a card that cannot hold every claim gives
# them up in (fewest seconds a GiB first).
SAVED = {
    "lambda": (9.076, "`scatter.md`: Srsi's and Sijrs' drains, 9.341 to 0.265 s"),
    "stores": (16.336, "#5748: the store, fit and rows up, 21.254 to 4.918 s (p)"),
    "b_mo": (
        6.484,
        "`fetch.md`: the walks' fetches and z^c's gathers, 6.688 to 0.204 s",
    ),
}


def resident_claims(counts: tuple, caps: dict, ordered: bool) -> tuple[dict, list[str]]:
    """#6013: today's peak with each resident claim on gpu0 added in turn,
    Λ whole (#5980), #5981's stores and partner, and B in the MO basis, and
    (at L-RSB, whose seconds `SAVED` holds) the order they give way in."""
    total, k, lam, drained, corner, q, n = counts
    b_mo = 8 * q * n * n  # B in the MO basis, n_aux n_mo² (n_mo = n_ao)
    stores = (k + 1) * 8 * q * n * n  # k Γ stores and T^w, n_aux n_ao² each
    sizes = {"lambda": k * lam, "stores": stores, "b_mo": b_mo}
    names = {
        "lambda": f"Λ whole, every seed ({k} n_aux n_mo², #5980)",
        "stores": f"#5981's Γ stores and partner T^w ({k + 1} n_aux n_ao²)",
        "b_mo": "B in the MO basis (n_aux n_mo², #6013)",
    }
    out = [
        "#### Every resident claim at once (#6013)",
        "",
        "Today's whole total with each claim added in turn, the remainder's B "
        "rows kept whole. Margin = cap less peak.",
        "",
        "| Device 0 | Adds | Peak | 80 GB margin | 96 GB margin |",
        "|---|---|---|---|---|",
    ]
    peak = total
    out.append(
        f"| today | | {gib(peak)} | {gib(caps['80 GB'] - peak)} "
        f"| {gib(caps['96 GB'] - peak)} |"
    )
    for key in ("lambda", "stores", "b_mo"):
        peak += sizes[key]
        out.append(
            f"| + {names[key]} | {gib(sizes[key])} | {gib(peak)} "
            f"| {gib(caps['80 GB'] - peak)} | {gib(caps['96 GB'] - peak)} |"
        )
    every = peak
    out.append("")
    # The order a card short of room gives them up in: fewest seconds a GiB
    # first, and each claim's smallest useful part before the whole of it.
    rate = {c: SAVED[c][0] / (sizes[c] / GIB) for c in sizes}
    order = sorted(sizes, key=lambda c: rate[c])
    parts = {
        "lambda": (
            k * drained,
            "its cv + vc corners at every seed, the rows the walks' drains write",
        ),
        "stores": (
            None,
            "any part: a claim of aux rows, those past the grant on today's host path",
        ),
        "b_mo": (
            2 * corner,
            "B_cv and B_vc alone, the walks' source (1.711 s); z^c's batches go up "
            "from the host end by one 2D copy (`fetch.md`: 1.059 s for its 4.801)",
        ),
    }
    claims = {
        "sizes": sizes,
        "every": every,
        "margin": {c: caps[c] - every for c in caps},
        "order": order,
        "names": names,
        "rate": rate,
    }
    if not ordered:
        return claims, out
    out += [
        "The order a card that cannot hold every claim gives them up in, fewest "
        "seconds saved a GiB first:",
        "",
        "| Claim | GiB | Seconds saved on x86 (by) | s / GiB | What it keeps when "
        "cut | Kept GiB |",
        "|---|---|---|---|---|---|",
    ]
    for c in order:
        kept, what = parts[c]
        out.append(
            f"| {names[c]} | {gib(sizes[c])} | {SAVED[c][0]:.3f} ({SAVED[c][1]}) "
            f"| {rate[c]:.2f} | {what} | {'-' if kept is None else gib(kept)} |"
        )
    out.append("")
    return claims, out


def claims_verdict(d: dict) -> list[str]:
    """#6013's line: every claim at once at 80 GB, and what goes first."""
    c = d["claims"]
    m = c["margin"]["80 GB"]
    first = c["names"][c["order"][0]]
    fit = "GO" if m >= 0 else "NO-GO"
    return [
        f"**{fit} at 80 GB for every resident claim at once** (#6013): today's "
        f"{d['total_cell']}, Λ whole {gib(c['sizes']['lambda'])}, #5981's stores "
        f"and partner {gib(c['sizes']['stores'])} and B in the MO basis "
        f"{gib(c['sizes']['b_mo'])} peak at {gib(c['every'])}, a margin of "
        f"{gib(m)} under the 80 GB card's {gib(d['caps']['80 GB'])} "
        f"({gib(c['margin']['96 GB'])} at 96 GB). On a card that cannot hold "
        f"them all, {first} goes first (the fewest seconds a GiB, "
        f"{c['rate'][c['order'][0]]:.2f}), and B's MO rows last "
        f"({c['rate']['b_mo']:.2f} s a GiB)."
    ]


def verdict(d: dict) -> list[str]:
    """Go or no-go at 80 GB for Λ device-resident through the walks."""
    m = d["margins"]
    whole, whole_floor = m["Λ whole, every seed"]["80 GB"]
    today = m["today"]["80 GB"][0]
    corners, corners_floor = m["Λ's cv + vc corners, every seed"]["80 GB"]
    out = []
    if whole_floor >= 0:
        out.append(
            f"**GO at 80 GB**, margin {gib(whole)}: Λ whole on the device at all "
            f"{d['k']} seeds ({gib(d['k'] * d['lam'])}) beside everything the step "
            f"declares today, B's resident rows kept whole, is {gib(whole)} under the "
            f"80 GB card's defaulted cap ({gib(d['caps']['80 GB'])}); "
            f"{gib(whole_floor)} without the elastic remainder. Today's margin is "
            f"{gib(today)}. No class needs its rows alone: Srsi's and Sijrs' "
            "corners fit with the rest."
        )
    elif corners_floor >= 0:
        out.append(
            f"**NO-GO at 80 GB for Λ whole** ({gib(whole_floor)} at the floor). "
            "**GO for the classes' rows**: Λ's core–virtual corners, the rows "
            "Srsi's and Sijrs' (and Sijr's, Sir's) drains write, at every seed fit "
            f"with {gib(corners_floor)} at the floor and {gib(corners)} with B's "
            "resident rows kept whole."
        )
    else:
        out.append(
            f"**NO-GO at 80 GB**: Λ whole {gib(whole_floor)}, "
            f"its corners {gib(corners_floor)}."
        )
    return out


def acceptance(data: dict) -> list[str]:
    """The issue's two lines, and the products' check against the plan."""
    lrsb = data["lrsb"]
    same = lrsb["total_cell"] == lrsb["printed"]
    out = [
        f"- L-RSB's \"today\" peak, {lrsb['total_cell']}, is the plan's printed "
        f"device 0 `total`, {lrsb['printed']}, exactly: {'pass' if same else 'FAIL'}",
        "- a go or no-go line at 80 GB with its margin in GiB: the verdict above, "
        f"{'GO' if verdict(lrsb)[0].startswith('**GO') else 'NO-GO'}: pass",
    ]
    for name, d in data.items():
        k, lam, heap = d["k"], d["lam"], d["heap"]
        ok = k * lam <= heap <= 1.01 * k * lam
        out.append(
            f"- {name}: the {k} Λ's product, {gib(k * lam)}, is within 1% under "
            f"`nevpt2_response`'s printed heap, {d['heap_cell']} (Λ is that "
            f"`Output`'s; the rest its n_mo² arrays): {'pass' if ok else 'FAIL'}"
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--binary", default=str(ROOT / "target" / "release" / "free-breakfast")
    )
    p.add_argument(
        "--into", required=True, help="scratch directory for the staged configs"
    )
    args = p.parse_args()
    binary, into = Path(args.binary), Path(args.into).resolve()
    sections: list[str] = []
    data: dict[str, dict] = {}
    for name, title, source in SYSTEMS:
        lines, d = section(name, title, source, into, binary)
        sections += lines
        data[name] = d
    lrsb = data["lrsb"]
    head = [
        "# Λ and B on the device: sized against 80 and 96 GB",
        "",
        "Written by `sizing.py` from the carried step's plan, `free-breakfast "
        "--budget-only` with no card (`README.md` says how). Bytes are the plan's "
        "printed cells (two decimals, `fb_core_gpu::budget::bytes`) or products of "
        "the counts it printed; none typed in. Card: none read; each cap is the "
        "defaulted rule's, at an 80 GB card as this box's H100 PCIe (x86) reads "
        "(81559 MiB) and at a 96 GiB one.",
        "",
        "## The verdict",
        "",
        *verdict(lrsb),
        "",
        *claims_verdict(lrsb),
        "",
        "Acceptance:",
        "",
        *acceptance(data),
        "",
        "## The tables",
        "",
    ]
    (HERE / "sizing.md").write_text("\n".join(head + sections).rstrip() + "\n")
    print("\n".join(head[6:11]))


if __name__ == "__main__":
    main()
