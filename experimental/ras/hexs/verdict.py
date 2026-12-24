#!/usr/bin/env python3
"""The verdict's table, read from the modules' results (#5784).

Every number of `README.md`'s "The verdict" is a row here: the question it
answers, what it is, its value and where it is read from, a `results/`
file and a key path into its JSON (`.`-separated, list positions as
integers). A value is either one key's or made of the keys its last column
names: a sum of terms, a ratio, or the largest or smallest over the keys a
`*` in the path stands for. No number is typed, the hartree in eV apart
(`HARTREE_EV`, `pt2.py`'s). Run from the repository root (plain Python, no
import of the oracle):

    PYTHONPATH=experimental/ras uv run --frozen python -m hexs.verdict

`--check` compares the table with the one `README.md` carries.
"""

from __future__ import annotations

import argparse
import functools
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
HARTREE_EV = 27.211386245988

WATER, AMMONIA = "h2o_631g_hexs114", "nh3_str2_631g_hexs114"
MOLECULES = {WATER: "h2o", AMMONIA: "nh3_str2"}
SPECS = ("hexs_140", "dexs_140", "hexs_231", "three_231")
WEIGHTINGS = ("ss", "sa4")
ROOTS = range(4)
HEADER = "| Q | What | Value | Read from |\n|---|---|---:|---|"


@functools.cache
def _file(name: str):
    return json.loads((RESULTS / name).read_text())


def every(source: str) -> list:
    """The values at a source, `<file>:<key path>`; a `*` in the path is
    every key or list position there."""
    name, path = source.split(":", 1)
    found = [_file(name)]
    for key in path.split("."):
        out = []
        for x in found:
            if key == "*":
                out += list(x.values()) if isinstance(x, dict) else x
            else:
                out.append(x[int(key)] if isinstance(x, list) else x[key])
        found = out
    return [x for x in found if x is not None]


def read(source: str):
    (value,) = every(source)
    return value


class Table:
    """The rows: (question, what, value, where it is read from)."""

    def __init__(self):
        self.rows = []

    def one(self, q: str, what: str, source: str) -> None:
        self.rows.append((q, what, read(source), f"`{source}`"))

    def total(self, q: str, what: str, *terms: str, ev: bool = False) -> None:
        """A sum of terms, each a source with its sign before it."""
        value = sum((1 if t[0] == "+" else -1) * read(t[1:]) for t in terms) * (
            HARTREE_EV if ev else 1
        )
        text = " ".join(f"{'−' if t[0] == '-' else '+'} `{t[1:]}`" for t in terms)
        self.rows.append((q, what, value, text.removeprefix("+ ") + ", in eV" * ev))

    def ratio(self, q: str, what: str, over: str, under: str) -> None:
        self.rows.append((q, what, read(over) / read(under), f"`{over}` / `{under}`"))

    def pick(self, q: str, what: str, how: str, *sources: str, ev=False) -> None:
        """The least, the greatest or the largest magnitude over sources."""
        values = [v for s in sources for v in every(s)]
        how_of = {
            "least": min,
            "greatest": max,
            "largest": lambda v: max(map(abs, v)),
            "smallest": lambda v: min(map(abs, v)),
        }
        value = how_of[how](values) * (HARTREE_EV if ev else 1)
        text = ", ".join(f"`{s}`" for s in sources)
        self.rows.append((q, what, value, f"{how} of {text}" + ", in eV" * ev))


def holes(spec: dict) -> str:
    low, high = spec["min_holes"], spec["max_holes"]
    return f"{low} hole{'s' * (low > 1)}" if low == high else f"{low} to {high} holes"


def reach(t: Table) -> None:
    """1. How far the extended space reaches under a lower limit."""
    file = "rdm/reach.json"
    wanted = (
        ("dm3, one space", "same/f.dm3"),
        ("dm4f with f′, one space", "same/f_block.dm4f"),
        ("dm4f with f whole, one space", "same/f.dm4f"),
        ("dm1 from the ground space", "ground_bra/f.dm1"),
        ("dm3 from the ground space", "ground_bra/f.dm3"),
        ("dm4f with f′ from the ground space", "ground_bra/f_block.dm4f"),
    )
    for spec in SPECS:
        s = _file(file)[spec]
        name = f"{s['ras']}, {holes(s)}"
        for what, key in wanted:
            t.one(
                "1 reach", f"{name}: {what}, (up, down)", f"{file}:{spec}.{key}.least"
            )
    exact, below = [], []
    for spec in SPECS:
        for kind, densities in _file(file)[spec].items():
            if "/" not in kind:
                continue
            for x in densities.values():
                for key, m in x["miss"].items():
                    up, down = map(int, key.split(","))
                    at = up >= x["least"][0] and down >= x["least"][1]
                    (exact if at else below).append(m)
    where = f"every `miss` in `{file}`"
    t.rows.append(
        (
            "1 reach",
            "largest miss at or above a density's least reach",
            max(exact),
            f"{where} at or above its `least`",
        )
    )
    t.rows.append(
        (
            "1 reach",
            "smallest miss at any other reach",
            min(below),
            f"{where} not at or above its `least`",
        )
    )
    file = "rdm/dimensions.json"
    for k in (35, 37):
        s = _file(file)[k]
        name = f"{s['ras']}, {holes(s)}, max_electrons {s['max_electrons']}"
        for what, key in (
            ("the space", "0,0"),
            ("the RAS space with no lower limit", "ras+0"),
            ("extended (1, 1)", "1,1"),
            ("extended +1 with no lower limit", "ras+1"),
        ):
            t.one("1 reach", f"{name}: {what}", f"{file}:{k}.{key}.dimension")
        t.ratio(
            "1 reach",
            f"{name}: (2, {s['min_holes']}) / (1, 1), what f whole would cost",
            f"{file}:{k}.2,{s['min_holes']}.dimension",
            f"{file}:{k}.1,1.dimension",
        )


def orbitals(t: Table) -> None:
    """2. Which RASSCF: the 1s held or relaxed."""
    q = "2 RASSCF"
    for m, short in MOLECULES.items():
        for w in WEIGHTINGS:
            held = f"rasscf/{m}_held_{w}.json"
            free = f"rasscf/{m}_relaxed_{w}.json"
            name = f"{short} {w}"
            t.one(q, f"{name}, held: the energy", f"{held}:energy")
            t.one(q, f"{name}, held: least eigenvalue", f"{held}:least_eigenvalue")
            point = f"{free}:stationary_point"
            t.one(
                q,
                f"{name}, relaxed, the hole kept: negative eigenvalues",
                f"{point}.negative_eigenvalues",
            )
            t.one(
                q,
                f"{name}, relaxed, the hole kept: least eigenvalue",
                f"{point}.least_eigenvalue",
            )
            t.total(
                q,
                f"{name}: what holding costs, the energy above that saddle, eV",
                f"+{held}:energy",
                f"-{point}.energy",
                ev=True,
            )
            t.one(
                q,
                f"{name}, relaxed, the minimum: the 1s's weight in the core",
                f"{free}:descent.ground_1s_weight.core",
            )
            t.total(
                q,
                f"{name}, relaxed, the minimum: its energy above the held one's",
                f"+{free}:descent.energy",
                f"-{held}:energy",
            )
    end = f"rasscf/{WATER}_held_sa4.json"
    t.one(q, "h2o sa4, held, where the route stops: energy", f"{end}:route_end.energy")
    t.one(
        q,
        "h2o sa4, held, where the route stops: least eigenvalue",
        f"{end}:route_end.least_eigenvalue",
    )
    t.total(
        q,
        "h2o sa4, held: that saddle above the minimum",
        f"+{end}:route_end.energy",
        f"-{end}:energy",
    )
    theirs = "outside/h2o_hexs_sa4.json:rasscf.at_openmolcas_orbitals"
    t.one(
        q,
        "h2o sa4 at OpenMolcas's orbitals: negative eigenvalues",
        f"{theirs}.negative_eigenvalues",
    )
    t.pick(
        q,
        "largest miss of a held RASSCF root against OpenMolcas",
        "largest",
        *(
            f"outside/{m}_{r}.json:rasscf.route_end.miss.*"
            for m in MOLECULES.values()
            for r in ("ground", "hexs_sa4")
        ),
    )


def projection(t: Table) -> None:
    """3. What the projection costs a root."""
    q = "3 cost"
    for name in (WATER, AMMONIA, f"{WATER}_dexs"):
        for k in range(len(_file(f"cvs/{name}.json")["roots"])):
            root = f"cvs/{name}.json:roots.{k}"
            short = name.replace("_631g_hexs114", "")
            t.one(
                q,
                f"{short} root {k}: the RAS space's root less the projected one",
                f"{root}.ras.difference",
            )
            t.one(
                q,
                f"{short} root {k}: the CAS sector's root less the projected one",
                f"{root}.cas.difference",
            )
    hexs = [f"cvs/{m}.json:roots.*" for m in MOLECULES]
    t.pick(
        q,
        "a HEXS root's cost, the largest, eV",
        "largest",
        *(f"{s}.ras.difference" for s in hexs),
        ev=True,
    )
    t.pick(
        q,
        "a HEXS root's nearest determinant taken out, hartree",
        "least",
        *(f"{s}.ras.least_gap" for s in hexs),
    )
    t.one(
        q,
        "the DEXS root's cost, eV",
        f"cvs/{WATER}_dexs.json:roots.0.ras.difference_ev",
    )


def functions(t: Table) -> None:
    """4. The core-refilling functions, and OpenMolcas's variant."""
    q = "4 RASPT2"
    averaged = [f"pt2/{m}_sa4.json:roots" for m in MOLECULES]
    own = averaged + [f"pt2/{m}_ss.json:roots" for m in MOLECULES]
    for m, short in MOLECULES.items():
        for k in ROOTS:
            t.one(
                q,
                f"{short} sa4 root {k}: E2 keep − project",
                f"pt2/{m}_sa4.json:roots.{k}.keep_minus_project.none",
            )
    refill = "variants.refill"
    t.pick(
        q,
        "refilling functions' denominators at the relaxed roots, lowest",
        "least",
        *(f"{s}.*.{refill}.denominators.*.lowest" for s in own),
    )
    t.pick(
        q,
        "refilling functions' denominators at the relaxed roots, highest",
        "greatest",
        *(f"{s}.*.{refill}.denominators.*.highest" for s in own),
    )
    for what, root in (
        ("h2o ss", f"pt2/{WATER}_ss.json:roots.0"),
        ("h2o sa4 root 1", f"pt2/{WATER}_sa4.json:roots.1"),
        ("h2o root 0 at the ground orbitals", f"pt2/{WATER}.json:roots.0"),
    ):
        for v in ("refill", "project"):
            t.pick(
                q,
                f"{what}, IPEA 0.25: least \\|D\\|, {v}",
                "smallest",
                f"{root}.variants.{v}.solutions.ipea.least_denominator.*",
            )
    t.one(
        q,
        "h2o ss, IPEA 0.25: E2 keep − project",
        f"pt2/{WATER}_ss.json:roots.0.keep_minus_project.ipea",
    )
    t.pick(
        q,
        "the hole-keeping functions' least \\|D\\|, unshifted, nh3_str2 sa4",
        "smallest",
        f"pt2/{AMMONIA}_sa4.json:roots.*.variants.project.denominators.*.least",
    )
    for m, short in MOLECULES.items():
        for k in ROOTS:
            t.one(
                q,
                f"{short} root {k} at the ground orbitals, project: the norm² of Ψ1",
                f"pt2/{m}.json:roots.{k}.variants.project.solutions.none.norm",
            )
    outside = [f"outside/{m}_hexs_sa4.json:pt2.*.cases.*" for m in MOLECULES.values()]
    borrowed = [f"outside/{m}_hexs_ci.json:pt2.*.cases.*" for m in MOLECULES.values()]
    for v, what in (
        ("keep", "keep"),
        ("keep_sgm", "keep, its VJTU–VJAI element × √2"),
        ("project", "project"),
    ):
        for how in ("smallest", "largest"):
            t.pick(
                q,
                f"E2 − OpenMolcas at the sa4 orbitals, {what}, {how}",
                how,
                *(f"{s}.{v}.miss" for s in outside),
            )
    t.pick(
        q,
        "E2 − OpenMolcas at the ground orbitals, keep × √2, largest",
        "largest",
        *(f"{s}.keep_sgm.miss" for s in borrowed),
    )
    t.pick(
        q,
        "a HEXS, DEXS or ground CI root − OpenMolcas, largest",
        "largest",
        *(
            f"outside/{r}.json:space.miss.*"
            for r in (
                *(
                    f"{m}_{s}"
                    for m in MOLECULES.values()
                    for s in ("ground", "hexs_ci")
                ),
                "h2o_dexs_ci",
            )
        ),
    )
    for k in ROOTS:
        t.total(
            q,
            f"nh3_str2 sa4 root {k}, over DF: E2 keep − OpenMolcas",
            f"+pt2/{AMMONIA}_sa4.json:roots.{k}.variants.keep.solutions.none.corrected",
            f"-outside/nh3_str2_hexs_sa4.json:pt2.{k}.cases.ipea0.openmolcas.e2_variational",
        )


def multistate(t: Table) -> None:
    """4, over the four roots together: XMS."""
    q = "4 XMS"
    for m, short in MOLECULES.items():
        mine = f"multistate/{m}_sa4.json:variants"
        for k in ROOTS:
            t.total(
                q,
                f"{short} root {k}: XMS keep − project",
                f"+{mine}.keep.forms.xms.shifts.none.energies.{k}",
                f"-{mine}.project.forms.xms.shifts.none.energies.{k}",
            )
        for v in ("keep", "project"):
            t.pick(
                q,
                f"{short}: XMS − OpenMolcas, {v}, largest",
                "largest",
                f"multistate/{short}_hexs_sa4_outside.json:variants.{v}.miss.*",
            )
        t.pick(
            q,
            f"{short}, project: the rotated states' least reference weight",
            "least",
            f"{mine}.project.forms.xms.shifts.none.states.*.reference_weight",
        )
        t.pick(
            q,
            f"{short}, project: the same at the imaginary shift 0.2",
            "least",
            f"{mine}.project.forms.xms.shifts.imaginary.states.*.reference_weight",
        )


def edges(t: Table) -> None:
    """5. The K-edge sticks at the three levels."""
    q = "5 K-edge"
    for m, short in MOLECULES.items():
        base = f"pt2/{m}_ground.json:roots.0"
        ground = (
            f"-{base}.energy",
            f"-{base}.variants.keep.solutions.none.corrected",
        )
        for k in ROOTS:
            root = f"pt2/{m}_sa4.json:roots.{k}"
            name = f"{short} sa4 root {k}"
            t.total(q, f"{name}: reference, eV", f"+{root}.energy", ground[0], ev=True)
            t.total(
                q,
                f"{name}: RASPT2, project, eV",
                f"+{root}.energy",
                f"+{root}.variants.project.solutions.none.corrected",
                *ground,
                ev=True,
            )
            xms = f"multistate/{m}_sa4.json:variants.project.forms.xms.shifts"
            t.total(
                q,
                f"{name}: XMS, project, eV",
                f"+{xms}.none.energies.{k}",
                *ground,
                ev=True,
            )
        for k in ROOTS:
            stick = f"outside/{short}_hexs_sa4.json:dipoles.sticks.{k}"
            t.one(
                q,
                f"{short} at OpenMolcas's sa4 orbitals, root {k}: f",
                f"{stick}.oscillator_strength",
            )
        for k in ROOTS:
            stick = f"dipoles/{m}.json:sticks.{k}"
            t.one(
                q,
                f"{short} at the ground orbitals, root {k}: eV",
                f"{stick}.excitation_ev",
            )
            t.one(
                q,
                f"{short} at the ground orbitals, root {k}: f",
                f"{stick}.oscillator_strength",
            )
        t.pick(
            q,
            f"{short} at the ground orbitals: \\|⟨0\\|I⟩\\|, largest",
            "largest",
            f"dipoles/{m}.json:sticks.*.overlap",
        )
    t.pick(
        q,
        "f − OpenMolcas's RASSI, largest",
        "largest",
        *(
            f"outside/{m}_hexs_sa4.json:dipoles.sticks.*.f_miss"
            for m in MOLECULES.values()
        ),
    )


def goldens(t: Table) -> None:
    """The goldens, at the choices above."""
    g, q = "goldens/goldens.json:cases", "goldens"
    for m, short in MOLECULES.items():
        t.one(q, f"{short}: the ground partner", f"{g}.{m}_ground.energies.0")
        t.one(q, f"{short}: the lowest HEXS root there", f"{g}.{m}.energies.0")
        t.one(q, f"{short} ss: E2", f"{g}.{m}_ss_pt2.roots.0.energies.none.total")
        t.one(
            q, f"{short} sa4 root 1: E2", f"{g}.{m}_sa4_pt2.roots.1.energies.none.total"
        )
        t.one(
            q, f"{short} sa4: XMS root 0", f"{g}.{m}_sa4_xms.xms.shifts.none.energies.0"
        )
    names = _file("goldens/goldens.json")["cases"]
    flat = [f"{g}.{n}.source_miss.*" for n, c in names.items() if "source_miss" in c]
    solved = [f"{g}.{n}.roots.*.source_miss.*" for n in names if n.endswith("_pt2")]
    t.pick(
        q, "a reference's, XMS's or a dipole's number − its results/", "largest", *flat
    )
    t.pick(q, "an E2 − results/pt2's, every root and shift", "largest", *solved)


def rows() -> list[tuple]:
    t = Table()
    for part in (
        reach,
        orbitals,
        projection,
        functions,
        multistate,
        edges,
        goldens,
    ):
        part(t)
    return t.rows


def shown(x, source: str) -> str:
    if isinstance(x, list):
        return f"({', '.join(map(str, x))})"
    if isinstance(x, bool | int):
        return str(x)
    if x == 0.0:
        return "0"
    if source.endswith(("in eV", "_ev`")):
        return f"{x:.3f}" if abs(x) >= 0.01 else f"{x:.2g}"
    if abs(x) >= 10:
        return f"{x:.10g}"
    return f"{x:+.3g}" if abs(x) < 1e-2 else f"{x:.6g}"


def table() -> str:
    lines = [HEADER]
    for q, what, value, source in rows():
        lines.append(f"| {q} | {what} | {shown(value, source)} | {source} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="against README.md")
    args = parser.parse_args()
    if args.check:
        if table() not in (HERE / "README.md").read_text():
            raise SystemExit("README.md does not carry this table")
        print(f"README.md carries the {len(rows())} rows")
    else:
        print(table(), end="")


if __name__ == "__main__":
    main()
