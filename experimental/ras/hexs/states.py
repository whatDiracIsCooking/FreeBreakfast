"""The cached references of the HEXS prototype (#5776): per molecule the
ground partner's DF-RASSCF minimum and, at its orbitals, the core-excited
roots, water's double-core-hole root and the control at limits that do not
bind; and the RASSCF minima over the core-excited roots themselves, `_ss`
and `_sa4` (`rasscf.py`, #5778).

A state is `raspt2/states.py`'s dict ("The keys" of its README) with
`min_holes` beside the other limits, so `caspt2_reference.oracle` takes it
as it stands. `load(name)` returns one, building and caching every state of
its molecule first if the cache does not have it.

**The orbitals' order.** `active = [0, 3, 4, 5, 6]` is not contiguous: the
two occupied orbitals between the 1s and the valence are inactive. `Case`
puts the SCF's orbitals in the order core, active, virtual before anything
reads them, so `mo`'s core block holds the SCF's orbitals 1 and 2, and
active orbital 0 is the 1s.

**The 1s is held.** The ground partner is the minimum over every pair but
the 1s's own, the 1s staying the SCF's (`Case.held`). Over every pair the
RAS space has no minimum with the 1s in RAS1: one hole in a valence
orbital correlates more than one in the 1s, so the 1s's rotations against
RAS2 lower the energy and carry it out of RAS1. `checks` keeps the
gradient and the relaxed Hessian's least eigenvalue over every pair
(`all_pairs_*`) beside those over the pairs optimized.

Run from the repository root:

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools python -m hexs.states \\
        [--rebuild] [--only <case>]

It builds each molecule's states not yet cached (all with `--rebuild`),
timing each part, and prints each state's energies and checks.
"""

from __future__ import annotations

import argparse
import pathlib
import time

import numpy
from pyscf.fci import direct_spin1, spin_op
from raspt2 import states as raspt2_states
from raspt2.states import embed, extract  # noqa: F401  (this module's too)

from hexs.space import HexsFCI, HexsSpace

caspt2, rasscf = raspt2_states.caspt2, raspt2_states.rasscf
HERE = pathlib.Path(__file__).resolve().parent
ROOT = raspt2_states.ROOT
CACHE = HERE / "cache"
ACTIVE = [0, 3, 4, 5, 6]
SPACE = {
    "basis": "6-31g",
    "ncas": 5,
    "ras": [1, 4, 0],
    "charge": 0,
    "multiplicity": 1,
    "nelecas": 6,
    "max_electrons": 0,
}
MOLECULES = {
    "h2o_631g_hexs114": {"xyz": "water.xyz"},
    "nh3_str2_631g_hexs114": {"atoms": rasscf.STRETCHED_AMMONIA},
}
# Per suffix: the kind, max_holes, min_holes and the number of roots.
VARIANTS = {
    "_ground": ("rasscf", 1, 0, 1),
    "": ("rasci", 1, 1, 4),
    "_dexs": ("rasci", 2, 2, 1),
    "_cas": ("control", 2, 0, 1),
    "_ss": ("rasscf", 1, 1, 1),
    "_sa4": ("rasscf", 1, 1, 4),
}
# The RASSCF minima over the HEXS roots, the 1s held (`rasscf.py`, #5778):
# each its own orbitals, built by itself (`build_excited`).
EXCITED = ("_ss", "_sa4")
# Each case, by its molecule and its suffix; the DEXS root is water's alone.
CASES = {
    f"{m}{v}": (m, v)
    for m in MOLECULES
    for v in VARIANTS
    if v != "_dexs" or m.startswith("h2o")
}


class Case(rasscf.Case):
    """`rasscf_reference.Case` over `ACTIVE` and a HEXS space: the SCF's
    orbitals in the order core, active, virtual, and `HexsFCI` its solver."""

    def __init__(self, spec: dict, molecule):
        super().__init__(spec, molecule)
        n = self.mf.mo_coeff.shape[1]
        rest = [p for p in range(n) if p not in ACTIVE]
        order = rest[: self.ncore] + ACTIVE + rest[self.ncore :]
        self.mf.mo_coeff = self.mf.mo_coeff[:, order]
        self.mf.mo_energy = self.mf.mo_energy[order]
        self.mf.mo_occ = self.mf.mo_occ[order]

    def solver(self, restricted: bool | None = None) -> HexsFCI:
        if not (self.restricted if restricted is None else restricted):
            return super().solver(restricted)
        s = self.spec
        solver = HexsFCI(s["ras"], s["max_holes"], s["max_electrons"], s["min_holes"])
        solver.nroots = len(self.weights)
        return solver

    def held(self) -> Case:
        """This case with the 1s's rotations, every pair of RAS1's one
        orbital, left out."""
        other = self.at(self.spec["max_holes"], self.spec["min_holes"], 1)
        other.weights = self.weights
        other.mask = self.mask.copy()
        other.mask[self.ncore, :] = other.mask[:, self.ncore] = False
        return other

    def at(self, max_holes: int, min_holes: int, nroots: int) -> Case:
        """This molecule and SCF at other limits and equal weights over
        `nroots` roots."""
        other = object.__new__(Case)
        other.__dict__.update(self.__dict__)
        other.spec = self.spec | {"max_holes": max_holes, "min_holes": min_holes}
        other.weights = [1.0 / nroots] * nroots
        return other


def case_of(molecule: str) -> Case:
    """The molecule's `Case` at the ground partner's limits, its SCF run."""
    spec = SPACE | MOLECULES[molecule] | {"name": molecule, "weights": [1.0]}
    spec |= {"max_holes": 1, "min_holes": 0}
    return Case(spec, rasscf.molecule_module())


def space(state: dict) -> HexsSpace:
    """The state's `HexsSpace`: its block order and `direct_spin1` layout."""
    return HexsSpace(
        state["nact"],
        tuple(state["nelecas"]),
        state["ras"],
        state["max_holes"],
        state["max_electrons"],
        state["min_holes"],
    )


def reference(case: Case, mo, cis, energies, kind: str) -> dict:
    """`raspt2.states.reference` with the lower limit: its elements and
    block-order vectors over the `HexsSpace`."""
    limits = case.spec["max_holes"], case.spec["max_electrons"]
    state = raspt2_states.reference(case, mo, cis, energies, kind, limits)
    state["min_holes"] = case.spec["min_holes"]
    state["elements"] = space(state).elements
    state["cis_ras"] = [extract(state, c) for c in state["cis"]]
    return state


def one_s(case: Case, mo) -> dict:
    """Active orbital 0's largest AO coefficient, and whether that AO is
    the heavy atom's first s function."""
    column = numpy.abs(mo[:, case.ncore])
    labels = case.mol.ao_labels(fmt=False)
    at = int(column.argmax())
    atom, symbol, shell, _ = labels[at]
    return {
        "one_s_coefficient": float(column[at]),
        "one_s_is_first_s": bool(symbol != "H" and shell == "1s" and atom == 0),
    }


def all_pairs(case: Case, mo) -> dict:
    """The gradient's norm and the CI-relaxed Hessian's least eigenvalue
    over every pair of the space, the 1s's among them."""
    mc = case.casscf()
    g = rasscf.relaxed_gradient(case, mc, mo)
    h = rasscf.relaxed_hessian(case, mc, mo)
    return {
        "all_pairs_gradient_norm": float(numpy.linalg.norm(g)),
        "all_pairs_least_eigenvalue": float(numpy.linalg.eigvalsh((h + h.T) / 2)[0]),
    }


def active_hamiltonian(state: dict) -> tuple[float, numpy.ndarray, numpy.ndarray]:
    """E_core (E_nuc included), h1 and (tu|vw) over the active orbitals,
    from the state's own `h` and `b`."""
    nc, na = state["ncore"], state["nact"]
    h, b = state["h"], state["b"]
    c, a = slice(0, nc), slice(nc, nc + na)
    v = 2 * numpy.einsum("Qpq,Qii->pq", b, b[:, c, c], optimize=True)
    v -= numpy.einsum("Qpi,Qiq->pq", b[:, :, c], b[:, c, :], optimize=True)
    e = state["e_nuc"] + numpy.trace((2 * h + v)[c, c])
    eri = numpy.einsum("Qpq,Qrs->pqrs", b[:, a, a], b[:, a, a], optimize=True)
    return float(e), (h + v)[a, a], eri


def sector(state: dict) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """H over the whole CAS sector diagonalized: every root's energy, its
    <S^2> and its vector (flattened full layout, one a row)."""
    e_core, h1, eri = active_hamiltonian(state)
    na, nelec, shape = state["nact"], state["nelecas"], state["shape"]
    size = int(numpy.prod(shape))
    address, h = direct_spin1.pspace(h1, eri, na, nelec, np=size)
    order = numpy.argsort(address)
    e, v = numpy.linalg.eigh(h[numpy.ix_(order, order)])
    s2 = [
        float(numpy.vdot(c, spin_op.contract_ss(c.reshape(shape), na, nelec)))
        for c in v.T
    ]
    return e + e_core, numpy.array(s2), v.T


def build(molecule: str) -> tuple[dict, dict]:
    """Every state of `molecule`, by name, and the seconds each part took."""
    seconds, out = {}, {}
    start = time.perf_counter()
    ground = case_of(molecule)
    seconds["scf"] = time.perf_counter() - start
    start = time.perf_counter()
    mo, g, relaxed, steps = rasscf.route(ground.held())
    quantities = rasscf.guard(molecule, g, relaxed)
    seconds["route"] = time.perf_counter() - start
    start = time.perf_counter()
    everywhere = all_pairs(ground, mo)
    seconds["all_pairs"] = time.perf_counter() - start
    start = time.perf_counter()
    for name, (m, suffix) in CASES.items():
        if m != molecule or suffix in EXCITED:
            continue
        kind, max_holes, min_holes, nroots = VARIANTS[suffix]
        case = ground.at(max_holes, min_holes, nroots)
        energies, cis = rasscf.roots_at(case, mo)
        state = reference(case, mo, cis, energies, kind)
        state["checks"] = one_s(case, mo)
        if kind == "rasscf":
            state["checks"] |= {
                "gradient_norm": quantities["gradient_norm"],
                "least_eigenvalue": quantities["least_eigenvalue"],
                "newton_steps": steps,
            } | everywhere
        if kind == "control":
            state["checks"]["pyscf_casci"] = raspt2_states.pyscf_casci(case, mo)
            state["sector_energies"], state["sector_s2"], _ = sector(state)
        out[name] = state
    seconds["roots"] = time.perf_counter() - start
    return out, seconds


def excited_minimum(ground: Case, case: Case, mo, g, relaxed, did: dict) -> dict:
    """The state at a held HEXS RASSCF's end, the guard run on the pairs
    `case` optimized; `did` is what the drivers did."""
    quantities = rasscf.guard(case.spec["name"], g, relaxed)
    energies, cis = rasscf.roots_at(case, mo)
    state = reference(case, mo, cis, energies, "rasscf")
    state["checks"] = one_s(case, mo) | {
        "gradient_norm": quantities["gradient_norm"],
        "least_eigenvalue": quantities["least_eigenvalue"],
        "newton_steps": did["newton_steps"],
        "descent_steps": did["descent_steps"],
    }
    everywhere = ground.at(1, 1, len(case.weights))
    state["checks"] |= all_pairs(everywhere, mo)
    return state


def build_excited(name: str) -> dict:
    """The HEXS RASSCF minimum `name`, from its ground partner's orbitals
    with the 1s held there."""
    from hexs.rasscf import minimize  # it imports this module

    molecule, suffix = CASES[name]
    _, max_holes, min_holes, nroots = VARIANTS[suffix]
    ground = case_of(molecule)
    case = ground.at(max_holes, min_holes, nroots).held()
    start = load(f"{molecule}_ground")["mo"]
    mo, g, relaxed, did, _ = minimize(case, start)
    return excited_minimum(ground, case, mo, g, relaxed, did)


def path(name: str) -> pathlib.Path:
    return CACHE / f"{name}.npz"


def save(name: str, state: dict) -> pathlib.Path:
    """One state as one `.npz` under `cache/`, no pickles."""
    arrays = {k: numpy.asarray(v) for k, v in state.items() if k != "checks"}
    arrays |= {f"check/{k}": numpy.asarray(v) for k, v in state["checks"].items()}
    CACHE.mkdir(exist_ok=True)
    numpy.savez(path(name), **arrays)
    return path(name)


def load(name: str) -> dict:
    """The cached state; build and cache its molecule's first if it is not
    there."""
    if not path(name).exists() and CASES[name][1] in EXCITED:
        save(name, build_excited(name))
    if not path(name).exists():
        for other, state in build(CASES[name][0])[0].items():
            save(other, state)
    with numpy.load(path(name), allow_pickle=False) as f:
        a = {k: f[k] for k in f.files}
    state, checks = {"name": name}, {}
    for key, value in a.items():
        if key.startswith("check/"):
            checks[key.removeprefix("check/")] = value.item()
        elif value.ndim == 0:
            state[key] = value.item()
        else:
            state[key] = value
    for key in ("ras", "weights", "energies"):
        state[key] = state[key].tolist()
    for key in ("nelecas", "shape"):
        state[key] = tuple(state[key].tolist())
    for key in ("cis", "cis_ras"):
        state[key] = list(state[key])
    return state | {"ci": state["cis"][0], "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rebuild", action="store_true", help="ignore the cache")
    parser.add_argument("--only", choices=CASES)
    args = parser.parse_args()
    names = [args.only] if args.only else list(CASES)
    for molecule in dict.fromkeys(CASES[n][0] for n in names):
        group = [n for n in names if CASES[n][0] == molecule]
        excited = [n for n in group if CASES[n][1] in EXCITED]
        group = [n for n in group if n not in excited]
        if args.rebuild or not all(path(n).exists() for n in group):
            start = time.perf_counter()
            states, seconds = build(molecule)
            for other, state in states.items():
                save(other, state)
            seconds["total"] = time.perf_counter() - start
            parts = ", ".join(f"{k} {v:.1f} s" for k, v in seconds.items())
            print(f"{molecule}: built {', '.join(states)} ({parts})", flush=True)
        for name in excited:
            if args.rebuild or not path(name).exists():
                start = time.perf_counter()
                save(name, build_excited(name))
                seconds = time.perf_counter() - start
                print(f"{name}: built ({seconds:.1f} s)", flush=True)
    for name in names:
        state = load(name)
        checks = ", ".join(f"{k} {v:.10g}" for k, v in state["checks"].items())
        print(
            f"{name} ({state['kind']}): holes {state['min_holes']} to "
            f"{state['max_holes']}, {state['elements'].size} of "
            f"{numpy.prod(state['shape'])} determinants, energies "
            f"{state['energies']}; {checks}",
            flush=True,
        )


if __name__ == "__main__":
    main()
