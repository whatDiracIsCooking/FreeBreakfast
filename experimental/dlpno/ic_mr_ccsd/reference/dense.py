#!/usr/bin/env python3
"""The dense method the local icMRCCSD converges to, and its energies (#6317).

`Dense` is `experimental/ic_mr_ccsd`'s `contracted.Contracted` at order 2 with
two changes (`notes/method.md`): the raw residual's terms with no active label
are `closed.py`'s, complete, at the CASSCF's generalised Fock matrix; and the
metric is of the doubles normal-ordered to the reference, cut absolutely at
2 `ETA`. The loop is `solve.icmrccsd`'s. The orbitals and the CI vector are
`references.py`'s, every two-electron integral is fitted.

Writes, under `data/<case>/` (`data/README.md` has the fields), `dense.json`:
the closed-shell CCSD alone, the energy at the CASSCF's own CI vector and the
relaxed one. For `RANDOM` also `random/`: a seeded random CI vector and
amplitudes, and the raw residual and H_eff there. For `DENSITIES` also
`densities/`: the first-order densities the local method's spaces are cut from.

From the worktree root, every case or the named ones:

    OMP_NUM_THREADS=2 uv run --group tools --python 3.13 python \\
        experimental/dlpno/ic_mr_ccsd/reference/dense.py [--check] [name ...]

`--curves` makes the relaxed energies of `references.py`'s `CURVES` instead,
into `data/curves/dense.json`, the named points or every one it has not;
two processes may each make their own.
`--first-order` makes that part of the committed files alone (#6322, #6324), in
seconds.
`--check` writes nothing. It holds `closed.py` to determinants, the energies
of `h2o_sym` and `h2o_str` and the arrays of `random/` to a determinant run
of the same equations and
`h2o_cas00`'s to PySCF's DF-CCSD, then solves the named cases (`CHECKED` when
none is) again and compares them with the committed files.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
CURVES = DATA / "curves"
sys.path[:0] = [
    str(HERE.parents[1] / "mp2" / "reference"),
    str(HERE.parents[1] / "ccsd" / "reference"),
    str(HERE.parents[2] / "ic_mr_ccsd"),
]

import ccsd  # noqa: E402
import closed  # noqa: E402
import common  # noqa: E402  (mp2's, which sets the thread counts first)
import contracted  # noqa: E402
import hbar  # noqa: E402
import metric  # noqa: E402
import numpy  # noqa: E402
import operators  # noqa: E402
import plan  # noqa: E402
import rdm  # noqa: E402
import solve  # noqa: E402
import space as sp  # noqa: E402
from terms import lists  # noqa: E402

ORDER = 2
ETA = 1e-4
# The recommended cut: the shifted doubles' metric, absolute at 2 eta.
SHIFTED = {"gno": True, "scale": 2.0}
SEED = 6317
RANDOM = "h2o_sym"
DENSITIES = "ethylene_90"
CHECKED = ("h2o_sym", "h2o_str", "h2o_cas00", "ethylene_90")
IN_DETERMINANTS = ("h2o_sym", "h2o_str")
BAR = 1e-9  # hartree, on every energy
ARRAY_BAR = 1e-11  # of an array's norm

einsum = closed.einsum


# ------------------------------------------------------------------ the state


def load(name: str, data: pathlib.Path = DATA) -> dict:
    """A case of `references.py` as `solve.icmrccsd` takes it: the counts
    `nc`, `na`, `nv` and `nelec`; over the correlated orbitals `h`, the
    frozen core's field in it, `b` and `g`; `ci`, `e_const` and `e_ref`."""
    from pyscf import scf

    header = common.load_json(f"{name}/reference.json", data)
    tree, aux = common.mole(name, data), common.aux_mole(name, data)
    c = tree.coefficients_from_tree(numpy.load(data / name / "c.npy"))
    b = ccsd.fitted(tree, aux, c)
    b = 0.5 * (b + b.transpose(0, 2, 1))
    bare = c.T @ scf.hf.get_hcore(tree.mol) @ c
    frozen, rest = slice(0, header["n_frozen"]), slice(header["n_frozen"], None)
    h = bare + 2 * einsum("Qpq,Qjj->pq", b, b[:, frozen, frozen])
    h -= einsum("Qpj,Qjq->pq", b[:, :, frozen], b[:, frozen])
    e_frozen = numpy.trace(bare[frozen, frozen]) + numpy.trace(h[frozen, frozen])
    h, b = 0.5 * (h + h.T)[rest, rest], b[:, rest, rest]
    state = {
        "nc": header["n_core"],
        "na": header["n_active"],
        "nv": header["n_virtual"],
        "nelec": (header["n_active_electrons"] // 2,) * 2,
        "h": h,
        "b": b,
        "g": numpy.tensordot(b, b, axes=(0, 0)),
        "ci": numpy.load(data / name / "ci.npy"),
        "e_const": header["e_nuc"] + float(e_frozen),
        "e_ref": header["e_ref"],
    }
    space = lists.Sizes(state["nc"], state["na"], state["nv"], state["nelec"])
    e = contracted.energy.energy(space, state["ci"], h, state["g"], {}, 0)
    miss = abs(e + state["e_const"] - state["e_ref"])
    assert miss < BAR, f"{name}: E_ref missed by {miss:.1e}"
    return state


# -------------------------------------------------------------- the equations


class Dense(contracted.Contracted):
    """The equations of `state`, as `solve.converge` takes them.

    With C[h] the order-2 raw residual's terms with no active label and
    `field` the active electrons' at the state's own CI vector, the residual
    is R[h] - C[h + field] + `closed.py`'s at F0. The higher commutators have
    no h, so any symmetric field gives the same sum; with this one the
    subtraction leaves `reference/plan.py`'s `active` block. The energy and
    H_eff stay the order-2 ones: their closed-shell terms end there."""

    def __init__(self, state: dict):
        super().__init__(state, ORDER)
        self.b = state["b"]
        nc, na = self.space.nc, self.space.na
        orbitals = numpy.r_[0:nc, nc + na : len(self.h)]
        cv = numpy.ix_(orbitals, orbitals)
        f0 = solve.fock(state, state["ci"])
        core = {**state, "ci": numpy.ones((1, 1)), "na": 0, "nelec": (0, 0)}
        self.field = f0 - solve.fock(core, core["ci"])
        self.f0 = f0[cv]
        self.b_cv = self.b[:, orbitals[:, None], orbitals]
        # At no active orbital only the terms without an active label are left.
        self.cut = contracted.Residual(
            lists.Sizes(nc, 0, self.space.nv, (0, 0)),
            (self.h + self.field)[cv],
            self.g[numpy.ix_(*[orbitals] * 4)],
            ORDER,
        )

    def basis(self, ci, eta: float) -> metric.Basis:
        raw = contracted.raw_metric(self.space, ci)
        gamma = numpy.zeros((self.space.na, self.space.na))
        if sum(self.space.nelec):
            gamma = rdm.rdm(ci, self.space.nelec, 1, ordered=False)
        return metric.orthogonalise(self.space, raw, eta, gamma, SHIFTED["scale"])

    def active_residual(self, amps: dict, ci) -> dict:
        """The raw residual without its closed-shell part, at any `ci`."""
        out = super().residual(amps, ci)
        part = {cls: amps[cls] for cls in ("ia", "Sijrs")}
        cut = self.cut(numpy.ones((1, 1)), part)
        return out | {cls: out[cls] - cut[cls] for cls in part}

    def residual(self, amps: dict, ci) -> dict:
        out = self.active_residual(amps, ci)
        whole = closed.raw_residual(self.f0, self.b_cv, self.space.nc, amps)
        return out | {cls: out[cls] + r for cls, r in whole.items()}

    def closed_energy(self, amps: dict) -> float:
        """The closed-shell correlation energy at F0 and these amplitudes."""
        return closed.energy(self.f0, self.b_cv, self.space.nc, amps)


class Determinants(solve.Determinants):
    """The same equations with every term in determinants: order 2, plus the
    exact less the order-2 residual of the core and virtual orbitals alone."""

    def __init__(self, state: dict):
        super().__init__(state, ORDER, **SHIFTED)
        nc, na, nv = self.space.nc, self.space.na, self.space.nv
        orbitals = numpy.r_[0:nc, nc + na : len(self.h)]
        self.alone = sp.Space(nc, 0, nv, (0, 0))
        self.integrals = [x[numpy.ix_(*[orbitals] * x.ndim)] for x in (self.h, self.g)]

    def residual(self, amps: dict, ci) -> dict:
        out = super().residual(amps, ci)
        part = {cls: amps[cls] for cls in ("ia", "Sijrs")}
        c = self.alone.embed(numpy.ones((1, 1)))
        exact, cut = (
            hbar.raw_residual(self.alone, part, c, *self.integrals, order)
            for order in (None, ORDER)
        )
        return out | {cls: out[cls] + exact[cls] - cut[cls] for cls in part}


# --------------------------------------------------------------- the energies


def timed(run, *args, **options) -> tuple:
    start = time.perf_counter()
    return run(*args, **options), time.perf_counter() - start


def report(state: dict, equations: Dense, out: dict, seconds: float) -> dict:
    """What is committed of a `solve.icmrccsd` result."""
    assert out["converged"], "the icMRCCSD did not converge"
    e_closed = equations.closed_energy(out["amps"])
    correlation = out["energy"] - state["e_ref"]
    return {
        "energy": out["energy"],
        "correlation": correlation,
        "closed_shell": e_closed,
        "active": correlation - e_closed,
        "kept": out["kept"],
        "overlap": abs(float(numpy.vdot(out["ci"], state["ci"]))),
        "macro_iterations": max(1, len(out["macro"])),
        "iterations": out["iterations"],
        "seconds": round(seconds, 1),
    }


def energies(name: str, state: dict, equations: Dense) -> dict:
    """`dense.json`. The relaxed solve starts from the one at the fixed CI
    vector, and its iterations and seconds are those it adds."""
    alone, seconds = timed(closed.solve, equations.f0, equations.b_cv, state["nc"])
    out = {
        "name": name,
        "eta": ETA,
        "order": ORDER,
        "closed_shell_ccsd": {
            "correlation": alone["energy"],
            "iterations": alone["iterations"],
            "seconds": round(seconds, 1),
        },
    }
    print(f"{name}: closed-shell CCSD at F0 {alone['energy']:.12f}", flush=True)
    start = None
    for key, relax in (("fixed", False), ("relaxed", True)):
        start, seconds = timed(
            solve.icmrccsd,
            state,
            ORDER,
            ETA,
            relax,
            start=start,
            equations=equations,
        )
        out[key] = report(state, equations, start, seconds)
        print(
            f"{name}: {key} {start['energy']:.12f}, {start['iterations']} updates,"
            f" {seconds:.0f} s, kept {start['kept']}",
            flush=True,
        )
    return out


# --------------------------------------------------------------- the first order


class FirstOrder(Dense):
    """The equations at no amplitudes: of `Dense` only the metric is used."""

    def __init__(self, state: dict):
        contracted.Contracted.__init__(self, state, 0)

    def residual(self, amps: dict, ci) -> dict:
        return self.factored(ci, amps)


def localized(name: str, state: dict, data: pathlib.Path = DATA) -> dict:
    """`state` over the Foster-Boys orbitals of its core ones, `../../mp2`'s:
    sweeps of 2 x 2 rotations until none is over 1e-12. `u` has them, a column
    each over the core orbitals."""
    header = common.load_json(f"{name}/reference.json", data)
    tree, nc = common.mole(name, data), state["nc"]
    c = tree.coefficients_from_tree(numpy.load(data / name / "c.npy"))
    c = c[:, header["n_frozen"] :][:, :nc]
    r = einsum("mi,xmn,nj->xij", c, tree.mol.intor("int1e_r"), c)
    u, largest = numpy.eye(nc), 1.0
    while largest > 1e-12:
        largest = 0.0
        for j in range(nc):
            for i in range(j):
                apart, between = 0.5 * (r[:, i, i] - r[:, j, j]), r[:, i, j]
                sine, cosine = 2 * apart @ between, apart @ apart - between @ between
                angle = 0.25 * numpy.arctan2(sine, cosine)
                turn = numpy.eye(nc)
                turn[i, i] = turn[j, j] = numpy.cos(angle)
                turn[j, i] = numpy.sin(angle)
                turn[i, j] = -turn[j, i]
                r, u = turn.T @ r @ turn, u @ turn
                largest = max(largest, abs(angle))
    whole = numpy.eye(len(state["h"]))
    whole[:nc, :nc] = u
    b = whole.T @ state["b"] @ whole
    return state | {
        "u": u,
        "h": whole.T @ state["h"] @ whole,
        "b": b,
        "g": numpy.tensordot(b, b, axes=(0, 0)),
    }


def divided(state: dict) -> tuple:
    """The basis, the orthogonal residual at no amplitudes and the solver's
    denominators."""
    ci, equations = state["ci"], FirstOrder(state)
    basis = equations.basis(ci, ETA)
    r = basis.to_orthogonal(equations.residual({}, ci))
    d = solve.denominators(state, equations, ci, basis)
    return basis, r, numpy.maximum(d, solve.FLOOR)


def first_order(name: str, state: dict) -> dict:
    """The energy of t = -R/d in every class, hartree: R the orthogonal
    residual at no amplitudes, d the solver's denominators, in LMOs."""
    basis, r, d = divided(localized(name, state))
    return {cls: -float(r[at] @ (r / d)[at]) for cls, at in basis.slices.items()}


def densities(name: str, state: dict) -> dict:
    """The densities the local method's spaces are cut from, over the case's
    own virtual orbitals: `lmos`, the Foster-Boys orbitals in its core ones,
    and by class `[r, r', key]`, <1|E_rr'|1> = sum t S t of the first-order
    amplitudes, a key one LMO, a pair i <= j at i + j (j + 1) / 2, or none.
    `Sir`'s has `ia`'s and the pair (i, i)'s in it, `Sr`'s `at`'s and `Srs`'."""
    state = localized(name, state)
    basis, r, d = divided(state)
    t = basis.to_raw(-r / d)
    flat = metric.flatten(basis.space, t)
    s_t = numpy.zeros_like(flat)
    for block in basis.blocks:
        s_t[block.raw] += flat[block.raw] @ block.s
    s_t = metric.unflatten(basis.space, s_t)

    def density(cls: str, lmos: tuple) -> numpy.ndarray:
        """Of the operators at these LMOs, in every order of them."""
        out = 0.0
        labels = operators.LABELS[cls]
        for order in set(itertools.permutations(lmos)):
            core = iter(order)
            at = tuple(next(core) if x in "ij" else slice(None) for x in labels)
            for axis, _ in enumerate(x for x in labels if x in "ars"):
                bra, ket = (
                    numpy.moveaxis(x[cls][at], axis, 0).reshape(state["nv"], -1)
                    for x in (t, s_t)
                )
                out = out + bra @ ket.T
        return out

    one = [(i,) for i in range(state["nc"])]
    two = [(i, j) for j in range(state["nc"]) for i in range(j + 1)]
    keys = {"Sijrs": two, "Sijr": two, "Srsi": one, "Srs": [()], "Sir": one, "Sr": [()]}
    out = {cls: [density(cls, at) for at in lmos] for cls, lmos in keys.items()}
    for i in range(state["nc"]):
        out["Sir"][i] += density("ia", (i,)) + density("Sijrs", (i, i))
    out["Sr"][0] += density("at", ()) + out["Srs"][0]
    arrays = {cls: numpy.stack(x, axis=-1) for cls, x in out.items()}
    return {"lmos": state["u"]} | {
        cls: 0.5 * (x + x.transpose(1, 0, 2)) for cls, x in arrays.items()
    }


# ----------------------------------------------------------- the random point


def random_point(state: dict, equations: Dense) -> tuple[dict, float]:
    """name -> array: a random singlet `ci`, amplitudes `t_<class>`, and there
    the raw residual `r_<class>` and `heff`; and the total energy."""
    rng = numpy.random.default_rng(SEED)
    space = equations.space
    ci = sp.random_singlet(space.na, space.nelec, rng)
    amps = operators.symmetrize(
        {
            cls: rng.uniform(-0.1, 0.1, operators.shape(space, cls))
            for cls in operators.CLASSES
        }
    )
    raw = equations.residual(amps, ci)
    arrays = {"ci": ci, "heff": equations.heff(amps)}
    arrays |= {f"t_{cls}": t for cls, t in amps.items()}
    arrays |= {f"r_{cls}": r for cls, r in raw.items()}
    return arrays, equations.energy(amps, ci) + state["e_const"]


# ------------------------------------------------------------------ the files


def generate(name: str) -> tuple[dict, dict]:
    """`dense.json` and the arrays under `random/`."""
    state = load(name)
    equations = Dense(state)
    out, arrays = energies(name, state, equations), {}
    out["first_order"] = first_order(name, state)
    if name == RANDOM:
        arrays, out["random_energy"] = random_point(state, equations)
    return out, arrays


def write(name: str) -> None:
    out, arrays = generate(name)
    common.write_json(f"{name}/dense.json", out, DATA)
    for key, a in arrays.items():
        common.save(f"{name}/random/{key}", a, DATA)
    write_densities(name)


def write_densities(name: str) -> None:
    if name == DENSITIES:
        for key, a in densities(name, load(name)).items():
            common.save(f"{name}/densities/{key}", a, DATA)


def add_first_order(name: str) -> None:
    out = common.load_json(f"{name}/dense.json", DATA)
    out["first_order"] = first_order(name, load(name))
    common.write_json(f"{name}/dense.json", out, DATA)
    write_densities(name)


def write_curves(names) -> None:
    """The relaxed solve of each point, added to the table once it is there."""
    path = CURVES / "dense.json"
    every = common.molecule_names(CURVES)
    there = json.loads(path.read_text()) if path.exists() else {}
    for name in names or [x for x in every if x not in there]:
        state = load(name, CURVES)
        equations = Dense(state)
        out, seconds = timed(solve.icmrccsd, state, ORDER, ETA, equations=equations)
        made = report(state, equations, out, seconds)
        there = json.loads(path.read_text()) if path.exists() else {}
        there[name] = made
        common.write_json(
            "dense.json", {x: there[x] for x in every if x in there}, CURVES
        )
        print(
            f"{name}: {made['energy']:.12f}, {made['iterations']} updates,"
            f" {seconds:.0f} s",
            flush=True,
        )


# ------------------------------------------------------------------ the check


def pyscf_ccsd(name: str) -> float:
    """PySCF's frozen-core DF-CCSD correlation energy over the orbitals of a
    case without active ones."""
    from pyscf import cc, scf
    from pyscf.cc import dfccsd

    header = common.load_json(f"{name}/reference.json", DATA)
    tree, aux = common.mole(name, DATA), common.aux_mole(name, DATA)
    mf = scf.RHF(tree.mol).density_fit(auxbasis=aux.basis)
    c = tree.coefficients_from_tree(numpy.load(DATA / name / "c.npy"))
    occupied = header["n_frozen"] + header["n_core"]
    mf.mo_coeff, mf.mo_occ = c, numpy.where(numpy.arange(len(c)) < occupied, 2.0, 0)
    mf.mo_energy = numpy.diag(c.T @ mf.get_fock(dm=mf.make_rdm1()) @ c)
    mf.e_tot, mf.converged = mf.energy_tot(), True
    run = cc.CCSD(mf, frozen=header["n_frozen"])
    assert isinstance(run, dfccsd.RCCSD), type(run)
    run.conv_tol, run.conv_tol_normt, run.max_cycle = 1e-11, 1e-9, 100
    e = run.kernel()[0]
    assert run.converged, name
    return float(e)


class Bars:
    """Prints each miss against its bar, and keeps those over it."""

    def __init__(self):
        self.failed = []

    def __call__(self, what: str, miss: float, bar: float) -> None:
        print(f"  {what}: {miss:.1e} (bar {bar:.0e})", flush=True)
        if not miss <= bar:
            self.failed.append(what)


def relative(made, exact) -> float:
    """The miss over the norm."""
    return float(numpy.linalg.norm(made - exact) / numpy.linalg.norm(exact))


def check_random(name: str, state: dict, arrays: dict, energy, bars: Bars) -> None:
    """`random_point` against determinants, and its active part against the
    `active` block of `plan.py`'s file."""
    exact, ci = Determinants(state), arrays["ci"]
    amps = {cls: arrays[f"t_{cls}"] for cls in operators.CLASSES}
    raw = exact.residual(amps, ci)
    miss = max(relative(arrays[f"r_{cls}"], r) for cls, r in raw.items())
    bars(f"{name}: random residual against determinants", miss, ARRAY_BAR)
    miss = relative(arrays["heff"], exact.heff(amps))
    bars(f"{name}: random H_eff against determinants", miss, ARRAY_BAR)
    miss = abs(exact.energy(amps, ci) + state["e_const"] - energy)
    bars(f"{name}: random energy against determinants", miss, BAR)

    equations = Dense(state)
    sizes = (state["nc"], state["na"], state["nv"])
    tensors = {"h": state["h"], "g": state["g"], "f_active": equations.field}
    tensors |= {f"t_{cls}": t for cls, t in amps.items()}
    rdms = lists.Inputs(equations.space, ci).rdms
    content = json.loads(gzip.decompress(plan.FILE.read_bytes()))
    run = plan.Evaluator(content, sizes, tensors, rdms, sum(state["nelec"]))
    active = equations.active_residual(amps, ci)
    miss = max(relative(active[cls], a) for cls, a in run.block("active").items())
    bars(f"{name}: random active part against plan.json.gz", miss, ARRAY_BAR)


def compare(name: str, bars: Bars) -> None:
    """A fresh run of a case against its files, and the case's own oracle."""
    made, arrays = generate(name)
    want = common.load_json(f"{name}/dense.json", DATA)
    pairs = {
        "closed-shell CCSD": [
            x["closed_shell_ccsd"]["correlation"] for x in (made, want)
        ],
        "random energy": [x.get("random_energy", 0.0) for x in (made, want)],
    }
    for key in ("fixed", "relaxed"):
        for part in ("energy", "closed_shell", "active"):
            pairs[f"{key} {part}"] = [x[key][part] for x in (made, want)]
        if made[key]["kept"] != want[key]["kept"]:
            bars.failed.append(f"{name}: {key} kept {made[key]['kept']}")
    for cls, energy in made["first_order"].items():
        pairs[f"first order, {cls}"] = [energy, want["first_order"][cls]]
    for key, (a, b) in pairs.items():
        bars(f"{name}: {key}", abs(a - b), BAR)
    if arrays:
        misses = [
            relative(a, numpy.load(DATA / name / "random" / f"{key}.npy"))
            for key, a in arrays.items()
        ]
        bars(f"{name}: random/, {len(misses)} arrays", max(misses), ARRAY_BAR)

    state = load(name)
    if name == DENSITIES:
        for key, a in densities(name, state).items():
            miss = relative(a, numpy.load(DATA / name / "densities" / f"{key}.npy"))
            bars(f"{name}: densities/{key}", miss, ARRAY_BAR)
    if arrays:
        check_random(name, state, arrays, made["random_energy"], bars)
    if name in IN_DETERMINANTS:
        for key, relax in (("fixed", False), ("relaxed", True)):
            exact = solve.icmrccsd(
                state, ORDER, ETA, relax, equations=Determinants(state)
            )
            assert exact["converged"], f"{name}: the determinants' {key}"
            miss = abs(exact["energy"] - want[key]["energy"])
            bars(f"{name}: {key} against determinants", miss, BAR)
            if exact["kept"] != want[key]["kept"]:
                bars.failed.append(f"{name}: the determinants keep {exact['kept']}")
    if name == "h2o_cas00":
        e = pyscf_ccsd(name)
        for key in ("closed_shell_ccsd", "fixed", "relaxed"):
            miss = abs(want[key]["correlation"] - e)
            bars(f"{name}: {key} against PySCF's DF-CCSD", miss, BAR)


def check(names) -> None:
    bars = Bars()
    bars("closed.py against determinants, (2, 0, 6)", closed.check(), closed.BAR)
    for name in names:
        compare(name, bars)
    if bars.failed:
        raise SystemExit("over the bar: " + "; ".join(bars.failed))
    print(f"--check: {len(names)} cases, all under their bars")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--first-order", action="store_true")
    parser.add_argument("--curves", action="store_true")
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    every = common.molecule_names(CURVES if args.curves else DATA)
    if unknown := set(args.names) - set(every):
        parser.error(f"no such case: {sorted(unknown)}")
    if args.curves:
        write_curves(args.names)
        return
    if args.check:
        check(args.names or CHECKED)
        return
    for name in args.names or every:
        (add_first_order if args.first_order else write)(name)


if __name__ == "__main__":
    main()
