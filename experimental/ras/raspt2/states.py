#!/usr/bin/env python3
"""The RAS references every piece of the RASPT2 prototype reads.

Each state is `tools/emit/caspt2_reference.py`'s reference dict, what its
`oracle` takes, built at a RAS root with `tools/emit/rasscf_reference.py`'s
and `tools/emit/rasci_reference.py`'s own functions, plus the RAS spec and
the CI in `[rasscf]`'s block order (docs/rasscf.md, "The space";
`rasci_reference.RasSpace`). `CASES` below lists them; the README's
"`states.py`" section has every key. In short:

- `nh3_str2_631g_ras121`: the state-specific DF-RASSCF minimum by the
  generator's `route` (its guard run, its uniqueness check not);
- `nh3_str2_631g_ras121_sa2`: the two-root average at [0.5, 0.5];
- `nh3_cation_631g_ras112`: the cation's doublet over DF-ROHF;
- `h2o_631g_ras222`: the DF-RASCI at the DF-RHF orbitals, non-stationary;
- `nh3_str2_631g_ras121_random`: `nh3_str2_631g_ras121`'s orbitals and its
  root plus RANDOM_CI times a seeded random singlet of the RAS space,
  normalised;
- `nh3_str2_631g_cas44`: the same orbitals at limits that do not bind, the
  CAS(4,4) root: the control.

The core and virtual orbitals are canonical over the Fock of the roots'
weighted density (`caspt2_reference.canonical`); the active ones are the
RASSCF's (or the SCF's), unrotated, RAS1, RAS2, RAS3 in order. Each state
is cached as one `.npz` under `cache/` beside this file (gitignored), no
pickles; `load(name)` builds what is missing.

The generators are imported by path, as they import each other, never
copied, so a change in `tools/emit/` may break this; `experimental/`
allows that. Importing `caspt2_reference` takes about 40 s (its
`nevpt2_reference` imports block2).

Run from the repository root:

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools python -m raspt2.states \\
        [--rebuild] [--only <case>]

It builds each state not yet cached (all with `--rebuild`), timing each
build, and prints each state's energies and checks.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools" / "emit"))
import caspt2_reference as caspt2  # noqa: E402
import rasci_reference as rasci  # noqa: E402
import rasscf_reference as rasscf  # noqa: E402
from nevpt2_reference import b_blocks  # noqa: E402
from pyscf import fci  # noqa: E402
from pyscf.fci import direct_spin1  # noqa: E402

CACHE = HERE / "cache"
# The cases, each by the generator's case it is built from, and its kind.
CASES = {
    "nh3_str2_631g_ras121": ("nh3_str2_631g_ras121", "rasscf"),
    "nh3_str2_631g_ras121_sa2": ("nh3_str2_631g_ras121_sa2", "rasscf"),
    "nh3_cation_631g_ras112": ("nh3_cation_631g_ras112", "rasscf"),
    "h2o_631g_ras222": ("h2o_631g_ras222", "rasci"),
    "nh3_str2_631g_ras121_random": ("nh3_str2_631g_ras121", "random"),
    "nh3_str2_631g_cas44": ("nh3_str2_631g_ras121", "control"),
}
# The random vector: the root plus RANDOM_CI times a seeded random singlet
# of the RAS space, normalised (caspt2_reference's RANDOM_CI, its own seed).
RANDOM_SEED = 5474
RANDOM_CI = caspt2.RANDOM_CI
ARRAYS = ("h", "b", "mo", "fock", "elements", "cis", "cis_ras", "energies")
SCALARS = ("ncore", "nact", "nfrozen", "nelectron", "e_nuc", "max_holes")
SCALARS += ("max_electrons",)


def path(name: str) -> pathlib.Path:
    return CACHE / f"{name}.npz"


def space(state: dict) -> rasci.RasSpace:
    """The state's `RasSpace`: its block order and `direct_spin1` layout."""
    return rasci.RasSpace(
        state["nact"],
        tuple(state["nelecas"]),
        state["ras"],
        state["max_holes"],
        state["max_electrons"],
    )


def embed(state: dict, x: numpy.ndarray) -> numpy.ndarray:
    """A vector in block order as `direct_spin1`'s (n_alpha, n_beta) array,
    zero outside the space."""
    out = numpy.zeros(int(numpy.prod(state["shape"])))
    out[state["elements"]] = x
    return out.reshape(state["shape"])


def extract(state: dict, c: numpy.ndarray) -> numpy.ndarray:
    """A `direct_spin1` vector's coefficients on the space, in block order."""
    return numpy.asarray(c).reshape(-1)[state["elements"]]


def reference(case, mo, cis, energies, kind: str, limits) -> dict:
    """The oracle's reference dict at the orbitals `mo` and the roots
    `cis` (full layout), canonical over their weighted density, with the
    spec, the block-order vectors and the maps."""
    mf, nc, na = case.mf, case.ncore, case.ncas
    weights = case.weights if kind in ("rasscf", "rasci") else [1.0]
    ref = {
        "h": mo.T @ mf.get_hcore() @ mo,
        "b": b_blocks(mf, mo),
        "mo": mo,
        "ci": numpy.asarray(cis[0]),
        "ncore": nc,
        "nact": na,
        "nfrozen": 0,
        "nelectron": case.mol.nelectron,
        "nelecas": tuple(case.nelec),
        "e_nuc": float(case.mol.energy_nuc()),
    }
    nmo = mo.shape[1]
    d = sum(
        w * caspt2.density(c, nc, na, nmo, case.nelec)
        for w, c in zip(weights, cis, strict=True)
    )
    ref = caspt2.canonical(ref, d)
    ref |= {
        "ras": list(case.spec["ras"]),
        "max_holes": int(limits[0]),
        "max_electrons": int(limits[1]),
    }
    ras = space(ref)
    ref |= {
        "kind": kind,
        "weights": list(weights),
        "shape": ras.shape,
        "elements": ras.elements,
        "cis": [numpy.asarray(c) for c in cis],
        "cis_ras": [numpy.asarray(c).reshape(-1)[ras.elements] for c in cis],
        "energies": [float(e) for e in energies],
        "checks": {},
    }
    return ref


def pyscf_casci(case, mo) -> float:
    """PySCF's DF `mcscf.CASCI` over `fci.direct_spin1` at the sector's
    spin, the lowest root, at the orbitals `mo` (`rasscf_reference.Case`'s
    own CASCI)."""
    solver = fci.direct_spin1.FCI()
    solver.conv_tol = 1e-14
    two_s = case.nelec[0] - case.nelec[1]
    solver = fci.addons.fix_spin_(solver, ss=two_s * (two_s + 2) / 4)
    energies, _ = case.casci(solver, mo)
    return energies[0]


def random_vector(case, mo, root: numpy.ndarray) -> tuple[numpy.ndarray, float]:
    """The root plus RANDOM_CI times a seeded random singlet of the RAS
    space, normalised, and its <c|H|c> = E_core + <c|P H c>."""
    ras = case.solver().space(case.ncas, case.nelec)
    rng = numpy.random.default_rng(RANDOM_SEED)
    noise = ras.mask(caspt2.random_singlet(root.shape, case.ncas, case.nelec, rng))
    c = root + RANDOM_CI * noise / numpy.linalg.norm(noise)
    c /= numpy.linalg.norm(c)
    e_core, h1, eri = rasscf.active_integrals(case, case.casscf(), mo)
    h2e = direct_spin1.absorb_h1e(h1, eri, case.ncas, case.nelec, 0.5)
    sigma = rasci.sigma(ras, h2e, c, case.ncas, case.nelec)
    return c, e_core + float(numpy.dot(c.reshape(-1), sigma.reshape(-1)))


def build(source: str) -> tuple[dict, dict]:
    """Every state built from the generator's case `source`, by name, and
    the seconds each part took."""
    molecule = rasscf.molecule_module()
    spec = next(s for s in rasscf.CASES if s["name"] == source)
    seconds = {}
    start = time.perf_counter()
    case = rasscf.Case(spec, molecule)
    seconds["scf"] = time.perf_counter() - start
    limits = case.spec["max_holes"], case.spec["max_electrons"]
    kinds = [k for n, (s, k) in CASES.items() if s == source]
    states = {}
    if "rasci" in kinds:
        mo = case.mf.mo_coeff
        energies, cis = rasscf.roots_at(case, mo)
        states[source] = reference(case, mo, cis, energies, "rasci", limits)
        return states, seconds
    start = time.perf_counter()
    mo, g, relaxed, steps = rasscf.route(case)
    quantities = rasscf.guard(source, g, relaxed)
    seconds["route"] = time.perf_counter() - start
    energies, cis = rasscf.roots_at(case, mo)
    state = reference(case, mo, cis, energies, "rasscf", limits)
    state["checks"] = {
        "gradient_norm": quantities["gradient_norm"],
        "least_eigenvalue": quantities["least_eigenvalue"],
        "newton_steps": steps,
    }
    states[source] = state
    if "random" in kinds:
        c, e = random_vector(case, mo, cis[0])
        name = f"{source}_random"
        states[name] = reference(case, mo, [c], [e], "random", limits)
        states[name]["checks"] = {"overlap_with_root": float(numpy.vdot(c, cis[0]))}
    if "control" in kinds:
        start = time.perf_counter()
        free = case.solver(restricted=False)
        free.nroots = 1
        energies, casci = case.casci(free, mo)
        name = next(n for n, (s, k) in CASES.items() if s == source and k == "control")
        ras = case.spec["ras"]
        states[name] = reference(
            case, mo, [casci.ci], energies, "control", (2 * ras[0], 2 * ras[2])
        )
        states[name]["checks"] = {"pyscf_casci": pyscf_casci(case, mo)}
        seconds["control"] = time.perf_counter() - start
    return states, seconds


def save(name: str, state: dict) -> pathlib.Path:
    """One state's arrays, one `.npz` under `cache/`, no pickles."""
    arrays = {k: numpy.asarray(state[k]) for k in ARRAYS}
    arrays |= {k: numpy.asarray(state[k]) for k in SCALARS}
    arrays |= {
        "nelecas": numpy.asarray(state["nelecas"]),
        "ras": numpy.asarray(state["ras"]),
        "weights": numpy.asarray(state["weights"], dtype=float),
        "shape": numpy.asarray(state["shape"]),
        "kind": numpy.asarray(state["kind"]),
    }
    arrays |= {f"check/{k}": numpy.asarray(v) for k, v in state["checks"].items()}
    CACHE.mkdir(exist_ok=True)
    out = path(name)
    numpy.savez(out, **arrays)
    return out


def load(name: str) -> dict:
    """The cached state; build and cache its group first if it is not
    there."""
    if not path(name).exists():
        for other, state in build(CASES[name][0])[0].items():
            save(other, state)
    with numpy.load(path(name), allow_pickle=False) as f:
        a = {k: f[k] for k in f.files}
    state = {k: a[k] for k in ("h", "b", "mo", "fock", "elements")}
    state |= {k: a[k].item() for k in SCALARS}
    state |= {
        "name": name,
        "kind": str(a["kind"]),
        "nelecas": tuple(int(x) for x in a["nelecas"]),
        "ras": [int(x) for x in a["ras"]],
        "weights": [float(w) for w in a["weights"]],
        "shape": tuple(int(x) for x in a["shape"]),
        "cis": list(a["cis"]),
        "cis_ras": list(a["cis_ras"]),
        "energies": [float(e) for e in a["energies"]],
        "checks": {
            k.removeprefix("check/"): a[k].item() for k in a if k.startswith("check/")
        },
    }
    state["ci"] = state["cis"][0]
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rebuild", action="store_true", help="ignore the cache")
    parser.add_argument("--only", choices=CASES)
    args = parser.parse_args()
    names = [args.only] if args.only else list(CASES)
    for source in dict.fromkeys(CASES[n][0] for n in names):
        group = [n for n in names if CASES[n][0] == source]
        if args.rebuild or not all(path(n).exists() for n in group):
            start = time.perf_counter()
            states, seconds = build(source)
            for other, state in states.items():
                save(other, state)
            seconds["total"] = time.perf_counter() - start
            parts = ", ".join(f"{k} {v:.1f} s" for k, v in seconds.items())
            print(f"{source}: built {', '.join(states)} ({parts})", flush=True)
    for name in names:
        state = load(name)
        checks = ", ".join(f"{k} {v:.10g}" for k, v in state["checks"].items())
        print(
            f"{name} ({state['kind']}): ras {state['ras']}, limits "
            f"{state['max_holes']}/{state['max_electrons']}, "
            f"{state['elements'].size} of {numpy.prod(state['shape'])} "
            f"determinants, energies {state['energies']}; {checks}",
            flush=True,
        )


if __name__ == "__main__":
    main()
