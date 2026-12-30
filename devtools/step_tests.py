#!/usr/bin/env python3
"""The steps' tests measured against their rule (docs/testing.md, "A step's
tests cover the wrapper; the numbers are the crate's", and "The move
list" beside it): every file of `steps/tests/` read and classified, its
seconds read from a push gate's log, never rerun.

  devtools/step_tests.py [--log LOG] [--tests DIR]
  devtools/step_tests.py selections PRS_JSON

The first form reads each file's test cases (`#[test]`) with the
file-local helpers and `common/` helpers each calls, and reports per
file: its chain runs and the target each runs (a real `Backing`, a
plan's `execute`, `fb_steps::run`, a replay), the round trips and the
refusals apart; its direct calls into a method crate's API, and whether a
probe step of the file's own holds them; its reference loads (`.npy`,
`.json`, `tests/data/`, a loaded run directory), reported and no
offence; its slow cases; and with --log, its seconds in that push gate
(libtest's `finished in`) and the test build's seconds shared over the
gate's binaries. A file is over the rule where it calls a crate's API
directly or holds more than one chain run for a target; each such file
then moves as it is (it calls the crate), converts (its numerics come out
of a chain run: the arrays a crate-side case would need, their bytes, and
whether it would still build an ERI) or stays (STAYS, with why). The
move list ranks the files by seconds, by destination issue, with each
common selection's test seconds today and after the moves.

`selections` reads `gh pr list --state merged --json
number,title,files,body` and replays each PR's files through test.py's
own selector (affected_crates), beside the crate names its body quotes.

Exit 0 on a report, 2 when the tree or the log cannot be read.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _test_py():
    """devtools/test.py as a module: its cargo log readers and selector."""
    spec = importlib.util.spec_from_file_location(
        "fb_test_py", REPO_ROOT / "devtools" / "test.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The crates a step's test may not call (step.md, "What the steps crate
# tests"): every method crate and the integrals it wraps. fb-core-gpu and
# fb-io are the wrapper's own, fb-basis and fb-integrals-host the host
# references' builders, fb-recipes the shared solvers a test hands a probe.
METHOD_CRATES = (
    "fb_scf",
    "fb_mp2",
    "fb_cc",
    "fb_mcscf",
    "fb_mrpt",
    "fb_ci",
    "fb_integrals",
)
# Each method crate's destination issue, by the crate the file calls most,
# else by its target; anything else is `one_electron`'s.
ISSUES = {
    "one_electron": 3608,
    "localization": 3608,
    "casscf": 3604,
    "casci": 3604,
    "nevpt2": 3606,
    "ccsd": 3607,
    "eom": 3607,
    "hessian": 3605,
    "cubic": 3605,
    "mp2": 3605,
}
# The files the refactor decided stay chain tests and the examples, which
# stay in fb-steps by design (docs/testing.md, "Levels").
STAYS = {
    "mp2_hessian_amplitudes_device": "refactor 2026-12-08: an MP2 Hessian chain test",
    "mp2_hessian_response_device": "refactor 2026-12-08: an MP2 Hessian chain test",
    **dict.fromkeys(
        (
            "hessian_response_device",
            "explicit_orbital_hessian_device",
            "mp2_df_hessian_device",
            "one_electron_gradient_device",
            "one_electron_hessian_device",
            "one_electron_cubic_device",
            "cubic_response_device",
        ),
        "refactor 2026-12-08: decided in milestone 3, a chain test",
    ),
    "examples": "the end-to-end level: every example through the binary",
    # The facilities docs/testing.md, "The steps' tests", names as the
    # wrapper's: a chain run is their subject.
    "runs_device": "the guards of fb-steps' own run directories (Loaded upstream)",
    "leak_device": "the leak case, a wrapper facility",
    "recorded_device": "the recorded references, a wrapper facility",
}
# Of STAYS, the files that stay whatever their chain runs: their subject is
# the chain.
FACILITIES = {"examples", "runs_device", "leak_device", "recorded_device"}
# Tables that set no target: the molecule and the chain to the SCF.
BASE_TABLES = {
    "molecule",
    "basis",
    "eri",
    "resources",
    "overlap",
    "core_hamiltonian",
    "guess",
    "orthogonalizer",
    "metric",
    "scf",
}
# Targets a crate-side case would need no ERI for.
# Tables a case configures on the way to its target, its target only
# when it names no other.
AUXILIARY = {
    "hessian_response",
    "scf.response",
    "mo_store",
    "casscf_response",
    "nevpt2_response",
    "hessian_shell",
    "gradient",
    "hessian",
}
# A call that reads a length or a bound off the crate, as a step's budget
# test does: reported apart, no offence.
BUDGET_CALL = re.compile(
    r"least|lens?$|fits$|scratch$|bound$|pivots$|bytes$|rotations$|^layout$|^count$"
    r"|^jk_densities$|_width$"
)
NO_ERI = {
    "multipoles",
    "localization",
    "one_electron_gradient",
    "one_electron_hessian",
    "one_electron_cubic",
}

FN = re.compile(r"\bfn\s+(\w+)")
CALL = re.compile(
    r"(?<![\w.])(?:(?:common|dimer|fd|eom)::)?([a-z_][a-z0-9_]*)\s*(?:::<[^>]*>)?\("
)
CHAIN = re.compile(
    r"Backing::Real\b|\.execute\(|\bfb_steps::run\(|\.replay\(|\bplanned_and_run\(|\bconverged\("
)
DRY = re.compile(r"Backing::Dry\b")
ROUND_TRIP = re.compile(r"\bround_trip(?:_reporting)?\s*(?:::<[^>]*>)?\(")
REFUSED = re.compile(
    r"let Err\(|\.unwrap_err\(\)|\.is_err\(\)|\brefused\(|expect_err\("
)
# A chain run whose subject is a facility of the wrapper (docs/testing.md,
# "The steps' tests"): forced batches, a ring of one, logical GPUs, the
# executor's width, a replay, the allocation record, the step's own round
# trip through its files, its stage report, its host-wait count, a device
# or host cap the budget reads, a store batched under that cap.
WRAPPER = re.compile(
    r"\bdevices\s*=\s*\[|\bring\s*=|host_task_threads|\.replay\(|mem_per_gpu"
    r"|AllocationRecord|live_bytes|sync_stages|\.caps\(\)"
)
# The same, read off a case's name.
WRAPPER_NAME = re.compile(
    r"logical_gpus|two_gpus|^tier5_|forced_batches|rings?_of_one|worker_count|replay"
    r"|least_grant|a_batch|narrowest_batches|allocation_record|leak"
    r"|round_trip|stages|host_wait|waits_only|device_cap|past_the_cap|batched_store"
)
SLOW = re.compile(r"\bfast_tests\(\)|FREE_BREAKFAST_FAST_TESTS")
OUTPUT = re.compile(r"\boutput(?:::<\s*(\w+)Step\s*>\s*\(|\(\s*(\w+)Step\b)")
# A TOML table header inside a string: at its start or after a newline.
TABLE_STR = re.compile(
    r"(?:^|\"|\\n|\n)\s*\[([a-z][a-z0-9_]*(?:\.[a-z_]+)?)\]\s*(?=\\n|\n|\"|$)"
)
SET_TABLE = re.compile(r"set_table\(\s*\"([a-z_.]+)\"")
ERI_CALL = re.compile(r"\bEriManager::([a-z_]\w*)\s*\(")
PROBE = re.compile(r"\bimpl\s*(?:<[^>]*>\s*)?Step<\w+>\s+for\s+(\w+)")
DIRECT = re.compile(
    r"\b("
    + "|".join(METHOD_CRATES)
    + r")((?:::\w+)*?)::([a-z_]\w*|[A-Z]\w*::[a-z_]\w*)\s*(?:::<[^>]*>)?\("
)
USE = re.compile(r"\buse\s+(" + "|".join(METHOD_CRATES) + r")::([^;]+);")
DATA = re.compile(r"\"([^\"\s]*\.(?:npy|json))\"|tests/data/")
LOADED = re.compile(r"\bloaded\(\s*\"(\w+)\"")
XYZ = re.compile(r"\"([\w.-]+\.xyz)\"")
REFERENCE_CASE = re.compile(r"\bcase\(\s*\"(\w+)\"")


def mask(src: str) -> str:
    """`src` with every comment and string literal's contents blanked to
    spaces, its length and line breaks kept: braces and calls read off it
    are code's."""
    out = list(src)
    i, n = 0, len(src)

    def blank(a: int, b: int) -> None:
        for k in range(a, b):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        c = src[i]
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            blank(i, j)
            i = j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            blank(i, j)
            i = j
        elif (
            m := re.compile(r"b?r(#*)\"").match(src, i)
            if c in "rb" and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_"))
            else None
        ):
            end = '"' + m.group(1)
            j = src.find(end, m.end())
            j = n if j < 0 else j + len(end)
            blank(m.end(), j - len(end))
            i = j
        elif c == '"':
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            blank(i + 1, j)
            i = j + 1
        elif c == "'" and (m := re.compile(r"'(\\.[^']*|[^\\'])'").match(src, i)):
            blank(i + 1, m.end() - 1)
            i = m.end()
        else:
            i += 1
    return "".join(out)


@dataclass
class Fn:
    """One `fn` of a file: its name, its body's span and whether it is a
    test case (`#[test]`) of the binary."""

    name: str
    start: int
    end: int
    test: bool
    device: bool


def functions(src: str, masked: str) -> list[Fn]:
    """Every `fn` with a body in `src`, nested ones included."""
    fns = []
    for m in FN.finditer(masked):
        depth, j = 0, m.end()
        while j < len(masked):
            ch = masked[j]
            if ch in "(<[":
                depth += 1
            elif ch in ")>]" and depth:
                depth -= 1
            elif (ch == ";" and not depth) or (ch == "{" and not depth):
                break
            j += 1
        if j >= len(masked) or masked[j] != "{":
            continue
        braces, k = 0, j
        while k < len(masked):
            if masked[k] == "{":
                braces += 1
            elif masked[k] == "}":
                braces -= 1
                if not braces:
                    break
            k += 1
        # The attributes above it: the lines just before, back to a blank
        # line or code.
        attrs = []
        line_start = src.rfind("\n", 0, m.start()) + 1
        for line in reversed(src[:line_start].splitlines()):
            s = line.strip()
            if not s or not (s.startswith(("#[", "//"))):
                break
            attrs.append(s)
        test = any(a.startswith("#[test]") for a in attrs)
        device = any(
            "tier 4" in a or "tier 5" in a for a in attrs if a.startswith("#[ignore")
        )
        fns.append(Fn(m.group(1), j, k + 1, test, device))
    return fns


@dataclass
class Case:
    """One test case read with every helper it reaches."""

    name: str
    slow: bool
    kind: str  # chain, round trip, refusal, dry, direct, other
    target: str
    direct: list[str]
    through_probe: bool


@dataclass
class File:
    """One file of steps/tests and what the rule makes of it."""

    stem: str
    cases: list[Case] = field(default_factory=list)
    data: set[str] = field(default_factory=set)
    probes: list[str] = field(default_factory=list)
    molecules: set[str] = field(default_factory=set)
    chains: dict[str, int] = field(default_factory=dict)
    direct: dict[str, int] = field(default_factory=dict)
    seconds: float | None = None
    over: bool = False
    klass: str = "fits"
    why: str = ""
    issue: int | None = None
    arrays: str = ""
    eri: bool | None = None


def nbf(basis: str, xyz: Path) -> int | None:
    """The spherical basis function count of `xyz` in `basis`, read from
    data/basis/; None where either cannot be read."""
    files = {p.stem.lower(): p for p in (REPO_ROOT / "data" / "basis").glob("*.json")}
    key = basis.lower().replace("*", "star")
    if key not in files or not xyz.is_file():
        return None
    table = json.loads(files[key].read_text())["elements"]
    symbols = _symbols()
    total = 0
    for line in xyz.read_text().splitlines()[2:]:
        parts = line.split()
        if not parts:
            continue
        z = symbols.get(parts[0].capitalize())
        if z is None or str(z) not in table:
            return None
        for shell in table[str(z)]["electron_shells"]:
            am = shell["angular_momentum"]
            if len(am) == 1:
                total += (2 * am[0] + 1) * len(shell["coefficients"])
            else:
                total += sum(2 * a + 1 for a in am)
    return total


def _symbols() -> dict[str, int]:
    names = (
        "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co"
        " Ni Cu Zn Ga Ge As Se Br Kr"
    ).split()
    return {s: i + 1 for i, s in enumerate(names)}


def read_tree(tests: Path) -> dict[str, tuple[str, str, list[Fn]]]:
    """Every .rs under `tests` (common/ included), keyed by stem: a
    module of a binary that is a directory (one holding main.rs, itself
    no file of the rule's) by its own stem, the former file's."""
    out = {}
    for p in sorted(tests.rglob("*.rs")):
        binary = p.parent != tests and (p.parent / "main.rs").is_file()
        if binary and p.stem == "main":
            continue
        src = p.read_text()
        masked = mask(src)
        key = p.stem if p.parent == tests or binary else f"common::{p.stem}"
        out[key] = (src, masked, functions(src, masked))
    return out


def classify(tests: Path) -> list[File]:
    """Every file of `tests` (a top-level one, or a module of a binary's
    directory) read against the rule."""
    tree = read_tree(tests)
    common: dict[str, tuple[str, str, Fn]] = {}
    for key, (src, masked, fns) in tree.items():
        if key.startswith("common::"):
            for f in fns:
                common.setdefault(f.name, (src, masked, f))
    files = []
    for stem, (src, masked, fns) in tree.items():
        if stem.startswith("common::"):
            continue
        local = {f.name: f for f in fns}
        probe_spans = []
        for m in PROBE.finditer(masked):
            brace = masked.find("{", m.end())
            depth, k = 0, brace
            while k < len(masked):
                depth += {"{": 1, "}": -1}.get(masked[k], 0)
                if not depth:
                    break
                k += 1
            probe_spans.append((m.start(), k))
        imported = {}
        for m in USE.finditer(masked):
            for name in re.findall(r"\b([A-Za-z_]\w*)\b(?!\s*::)", m.group(2)):
                imported[name] = m.group(1)
        f = File(stem, probes=[m.group(1) for m in PROBE.finditer(masked)])
        for case in (x for x in fns if x.test):
            f.cases.append(
                read_case(
                    case,
                    src,
                    masked,
                    local,
                    common,
                    imported,
                    probe_spans,
                    stem.endswith("_host"),
                )
            )
        f.data |= {m.group(1) or "tests/data/" for m in DATA.finditer(src)}
        f.data |= {f"runs/{m.group(1)}/" for m in LOADED.finditer(src)}
        f.molecules |= {f"runs/{m.group(1)}" for m in LOADED.finditer(src)}
        f.molecules |= set(XYZ.findall(src))
        judge(f, src)
        files.append(f)
    return files


def read_case(
    case, src, masked, local, common, imported, probe_spans, host: bool
) -> Case:
    """`case` with every file-local and common helper it reaches."""
    seen, todo, bodies = set(), [("", case)], []
    while todo:
        where, fn = todo.pop()
        if (where, fn.name, fn.start) in seen:
            continue
        seen.add((where, fn.name, fn.start))
        s, mk = (src, masked) if not where else common[fn.name][:2]
        body, mbody = s[fn.start : fn.end], mk[fn.start : fn.end]
        bodies.append((where, fn, body, mbody))
        for m in CALL.finditer(mbody):
            name = m.group(1)
            if not where and name in local and local[name] is not fn:
                todo.append(("", local[name]))
            elif name in common and name not in local:
                todo.append(("common", common[name][2]))
    text = "\n".join(b for _, _, b, _ in bodies)
    code = "\n".join(mb for _, _, _, mb in bodies)
    own_code = masked[case.start : case.end]
    direct, in_probe = [], True
    for where, fn, _body, mbody in bodies:
        if where:
            continue
        found = [f"{m.group(1)}::{m.group(3)}" for m in DIRECT.finditer(mbody)]
        for m in re.finditer(
            r"(?<![\w:.])([A-Za-z_]\w*)\s*(?:::\s*([a-z_]\w*))?\s*\(", mbody
        ):
            name, method = m.group(1), m.group(2)
            if name in imported and (method or name[0].islower()):
                found.append(
                    f"{imported[name]}::{name}" + (f"::{method}" if method else "")
                )
        found += [f"fb_integrals::EriManager::{m}" for m in ERI_CALL.findall(mbody)]
        found = [d for d in found if not BUDGET_CALL.search(d.rsplit("::", 1)[-1])]
        if found and not any(a <= fn.start < b for a, b in probe_spans):
            in_probe = False
        direct += found
    direct = sorted(set(direct))
    slow = bool(SLOW.search(own_code))
    tables = {t for t in TABLE_STR.findall(text) if t.split(".")[0] not in BASE_TABLES}
    tables |= {t for t in SET_TABLE.findall(code + text) if t not in BASE_TABLES}
    tables |= {snake(a or b) for a, b in OUTPUT.findall(code)} - BASE_TABLES
    target = deepest(tables)
    if direct:
        kind = "direct"
    elif ROUND_TRIP.search(code):
        kind = "round trip"
    elif CHAIN.search(code):
        if REFUSED.search(code) and not OUTPUT.search(code):
            kind = "refusal"
        elif host:
            # A `*_host` file touches no device (docs/testing.md, "The
            # steps' tests"): its plans run host steps, no card.
            kind = "host"
        else:
            own = src[case.start : case.end]
            wrapper = WRAPPER.search(own) or WRAPPER_NAME.search(case.name)
            kind = "wrapper" if wrapper else "chain"
    elif DRY.search(code):
        kind = "dry"
    else:
        kind = "other"
    return Case(case.name, slow, kind, target, direct, bool(direct) and in_probe)


def deepest(tables: set[str]) -> str:
    """The table a case runs its chain for: of those it names past the
    chain to the SCF, the most specific (most `_`-parts) that is not only
    configured on the way (AUXILIARY), else the most specific of those,
    else the SCF."""
    main = tables - AUXILIARY or tables
    if not main:
        return "scf"
    return max(sorted(main), key=lambda t: t.replace(".", "_").count("_"))


def snake(camel: str) -> str:
    """`CasscfGradient` as `casscf_gradient`."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", camel).lower()


def judge(f: File, src: str) -> None:
    """Whether `f` is over the rule, and its class, issue and sizing."""
    for c in f.cases:
        if c.kind == "chain":
            f.chains[c.target] = f.chains.get(c.target, 0) + 1
        for d in c.direct:
            crate = d.split("::")[0]
            f.direct[crate] = f.direct.get(crate, 0) + 1
    excess = {t: n for t, n in f.chains.items() if n > 1}
    f.over = bool(f.direct) or bool(excess)
    if not f.over:
        f.klass = "fits"
        if f.stem in STAYS:
            f.why = STAYS[f.stem]
        return
    if f.stem in STAYS and (not excess or f.stem in FACILITIES):
        f.klass, f.why = "stays", STAYS[f.stem]
        return
    if f.stem in STAYS:
        f.why = f"{STAYS[f.stem]}; but a second chain run per target"
    f.klass = "moves" if f.direct else "converts"
    f.issue = destination(f)
    if f.klass == "converts" or excess:
        f.eri = not all(t in NO_ERI for t in excess) if excess else True
        f.arrays = arrays(f)


def destination(f: File) -> int:
    """The issue of ISSUES that takes `f`: by its name, else by the method
    crate it calls, else by its chain runs' targets, else `one_electron`'s."""
    keys = tuple(ISSUES)
    for key in keys:
        if key in f.stem:
            return ISSUES[key]
    for crate, issue in (("fb_mcscf", 3604), ("fb_cc", 3607), ("fb_mp2", 3605)):
        if crate in f.direct:
            return issue
    for key in keys:
        if any(key in t for t in f.chains):
            return ISSUES[key]
    return 3608


def arrays(f: File) -> str:
    """The committed arrays a crate-side case of `f` would read: each SCF's
    C and ε, their bytes where its run directory, or its geometry in
    cc-pVDZ, can be read."""
    tests = REPO_ROOT / "steps" / "tests"
    total, named, unknown = 0, [], 0
    for m in sorted(f.molecules):
        if m.startswith("runs/"):
            d = tests / "data" / m
            if not d.is_dir():
                continue
            total += sum(
                (d / n).stat().st_size
                for n in ("orbitals.npy", "orbital_energies.npy")
                if (d / n).is_file()
            )
            named.append(m.removeprefix("runs/"))
        elif (REPO_ROOT / "tests" / "data" / m).is_file():
            n = nbf("cc-pvdz", REPO_ROOT / "tests" / "data" / m)
            named.append(m.removesuffix(".xyz"))
            if n is None:
                unknown += 1
            else:
                total += 8 * (n * n + n)
    refs = sorted(
        d for d in f.data if d.endswith(".json") and "/" not in d and "{" not in d
    )
    if not named:
        return (
            f"C and ε of each case of {', '.join(refs)}"
            if refs
            else "C and ε of its SCF"
        )
    size = f"{total / 1024:.0f} KiB" + (f" and {unknown} unread" if unknown else "")
    return f"C and ε of {', '.join(named)} ({size})"


# The common selections (docs/testing.md, "The move list"), each as the
# crates test.py selects for a change to the file named.
SELECTIONS = {
    "fb-steps alone": "steps/src/lib.rs",
    "fb-mcscf and fb-steps": "mcscf/gpu/src/lib.rs",
    "fb-cc and fb-steps": "cc/gpu/src/lib.rs",
    "fb-scf and its dependents": "scf/gpu/src/lib.rs",
}


def home(f: File) -> str:
    """The crate `f`'s numerics move to."""
    if f.issue in (3604, 3606):
        return "fb-mcscf"
    if f.issue == 3607:
        return "fb-cc"
    if "mp2" in f.stem or "fb_mp2" in f.direct:
        return "fb-mp2"
    if f.stem.startswith("eri") or set(f.direct) == {"fb_integrals"}:
        return "fb-integrals"
    return "fb-scf"


def selected() -> dict[str, set[str]] | None:
    """Each common selection's crates by test.py's selector (affected_crates,
    one `cargo metadata`); None where cargo cannot read the workspace (the
    host). Only fb-steps and the homes matter to the seconds, so the
    link-free members are not subtracted (a `cargo tree` each)."""
    t = _test_py()
    try:
        meta = json.loads(t.cargo_query("metadata", "--format-version", "1"))
    except Exception:  # noqa: BLE001 -- no cargo, no selection rows
        return None
    return {k: t.affected_crates([v], meta) for k, v in SELECTIONS.items()}


def gate_seconds(log: Path) -> tuple[dict[str, float], dict[str, float]]:
    """Each fb-steps test file's seconds in the gate's log (its binary's,
    or its cases' summed where its binary is a directory), and the
    run's figures: its wall clock (`run`), its build (`build`), the sum of
    every binary's `finished in` (`binaries`) and their count (`count`)."""
    t = _test_py()
    lines = log.read_text(errors="replace").splitlines()
    every = t.cargo_binary_seconds(lines)
    steps: list[str] = []
    inside = False
    for line in lines:
        if line == t.DEVICE_RUN:
            # Tier 4's device run follows: a binary's seconds are both runs'.
            steps.append(line)
            continue
        if m := t.CARGO_RUNNING.match(line):
            what = m.group(2)
            # cargo runs a package's binaries together, its lib's
            # unittests first.
            if what.startswith("unittests src/lib.rs"):
                inside = "/fb_steps-" in what
            if inside:
                steps.append(line)
            continue
        if inside:
            steps.append(line)
    per = {name.split()[0]: s for name, s in t.cargo_binary_seconds(steps)}
    # A binary that is a directory holds a module per former file: each
    # file's seconds are its cases' (`test <file>::<case> ... ok <s>`),
    # where the log carries case times (--report-time, the nightly's
    # runner); a push gate's log carries none, and the file has no seconds.
    for _, out in t.libtest_outcomes(steps):
        if out and out[2] is not None and "::" in out[0]:
            stem = out[0].split("::", 1)[0]
            per[stem] = per.get(stem, 0.0) + out[2]
    figures = {
        "binaries": sum(s for _, s in every),
        "count": float(len(every)),
    }
    for line in lines:
        if m := re.search(r"tier 4: ok \((\d+)s run, (\d+)s build\)", line):
            figures["run"], figures["build"] = float(m.group(1)), float(m.group(2))
    return per, figures


def report(
    files: list[File],
    per: dict[str, float],
    figures: dict[str, float],
    crates: dict[str, set[str]] | None,
) -> str:
    """The table, the gate's figures, the move list by issue, the files that
    stay, and each common selection's seconds, as docs/testing.md holds
    them (Markdown)."""
    for f in files:
        f.seconds = per.get(f.stem)
    rows = sorted(files, key=lambda f: (-(f.seconds or 0), f.stem))

    def sec(f: File) -> str:
        return "-" if f.seconds is None else f"{f.seconds:.1f}"

    out = [
        "| File | s | Cases (slow) | Chain runs by target | Direct calls | Loads"
        " | Class |",
        "|---|---|---|---|---|---|---|",
    ]
    for f in rows:
        chains = ", ".join(f"{t} ×{n}" for t, n in sorted(f.chains.items())) or "-"
        direct = ", ".join(f"{c} ×{n}" for c, n in sorted(f.direct.items())) or "-"
        if f.direct:
            through = f.probes and all(c.through_probe for c in f.cases if c.direct)
            direct += " (probe)" if through else " (bare)"
        klass = f.klass + (f" #{f.issue}" if f.issue else "")
        cells = [
            f"`{f.stem}`",
            sec(f),
            f"{len(f.cases)} ({sum(c.slow for c in f.cases)})",
            chains,
            direct,
            str(len(f.data)),
            klass,
        ]
        out.append("| " + " | ".join(cells) + " |")
    out.append("")
    steps_now = sum(per.values())
    if figures.get("count"):
        line = (
            f"The log: {int(figures['count'])} test binaries, {len(per)} of them"
            f" fb-steps' ({steps_now:.0f} s); libtest's `finished in` sums to"
            f" {figures['binaries']:.0f} s."
        )
        if "run" in figures:
            start = figures["run"] - figures["binaries"]
            line += (
                f" The gate's test run took {figures['run']:.0f} s, so process start"
                f" and listing take {start:.0f} s"
                f" ({start / max(figures['run'], 1):.0%});"
                f" its test build took {figures['build']:.0f} s,"
                f" {figures['build'] / figures['count']:.1f} s a binary."
            )
        out += [line, ""]
    moving = [f for f in rows if f.klass in ("moves", "converts")]
    out.append("The move list, by issue, each file by its seconds:")
    out.append("")
    for issue in sorted({f.issue for f in moving}):
        mine = [f for f in moving if f.issue == issue]
        out.append(
            f"- **#{issue}** ({sum(f.seconds or 0 for f in mine):.0f} s;"
            f" {sum(f.klass == 'moves' for f in mine)} move as they are,"
            f" {sum(f.klass == 'converts' for f in mine)} convert):"
        )
        for f in mine:
            line = f"  `{f.stem}` {sec(f)} s, {f.klass} to {home(f)}"
            if f.klass == "converts":
                line += f": {f.arrays}" + ("" if f.eri else ", no ERI")
            if f.why:
                line += f" ({f.why})"
            out.append(line)
    out.append("")
    stays = [f for f in rows if f.stem in STAYS and f.klass != "converts"]
    out.append(
        "Staying in fb-steps: "
        + "; ".join(
            f"`{f.stem}` ({sec(f)} s,"
            f" {'over the rule' if f.over else 'within it'}), {STAYS[f.stem]}"
            for f in stays
        )
        + "."
    )
    out.append("")
    out.append("| Selection | Crates | fb-steps s today | after the moves | saved |")
    out.append("|---|---|---|---|---|")
    for name in SELECTIONS:
        picked = crates[name] if crates else None
        gone = sum(
            f.seconds or 0 for f in moving if picked is None or home(f) not in picked
        )
        homes = {"fb-steps", *(home(f) for f in moving)}
        listed = " ".join(sorted(picked & homes)) if picked else "(needs cargo)"
        out.append(
            f"| {name} | {listed} | {steps_now:.0f} | {steps_now - gone:.0f}"
            f" | {gone:.0f} |"
        )
    return "\n".join(out)


def selections(prs: Path) -> str:
    """Each merged PR's files replayed through test.py's selector."""
    t = _test_py()
    meta = json.loads(t.cargo_query("metadata", "--format-version", "1"))
    free = set(t.link_free_crates())
    out = []
    for pr in json.loads(prs.read_text()):
        files = [x["path"] for x in pr["files"]]
        touched = [f for f in files if t.WORKSPACE_PATHS.match(f)]
        if not touched:
            out.append(f"#{pr['number']}  none  (no workspace path)")
            continue
        picked = sorted(t.affected_crates(files, meta) - free)
        why = sorted({_rule(t, f) for f in touched})
        out.append(f"#{pr['number']}  {' '.join(picked) or 'none'}  ({'; '.join(why)})")
    return "\n".join(out)


def _rule(t, f: str) -> str:
    """The path rule (or the crate directory) that places `f`."""
    if t.DOC_PATHS.match(f):
        return "docs -> fb-doc-check"
    if t.EXAMPLES_PATH.match(f):
        return "examples -> fb-steps"
    if t.KERNELS_PATH.match(f):
        return f"kernels -> {t.kernels_sys_dir(f)}"
    return f.split("/")[0] + "/"


def main(argv: list[str]) -> int:
    if argv[:1] == ["selections"]:
        if len(argv) != 2:
            print("usage: step_tests.py selections PRS_JSON", file=sys.stderr)
            return 2
        print(selections(Path(argv[1])))
        return 0
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--log", type=Path, help="a push gate's tier-4 log, for the seconds"
    )
    ap.add_argument("--tests", type=Path, default=REPO_ROOT / "steps" / "tests")
    args = ap.parse_args(argv)
    if not args.tests.is_dir():
        print(f"step_tests.py: no directory {args.tests}", file=sys.stderr)
        return 2
    per, figures = {}, {}
    if args.log:
        if not args.log.is_file():
            print(f"step_tests.py: no log {args.log}", file=sys.stderr)
            return 2
        per, figures = gate_seconds(args.log)
    print(report(classify(args.tests), per, figures, selected()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
