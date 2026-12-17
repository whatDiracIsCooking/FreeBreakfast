#!/usr/bin/env python3
"""The states every piece of the invariant PC-{,QD-}NEVPT2 prototype reads.

For the equal-weight brute-force cases of `tools/emit/qd_nevpt2_reference.py`
(`CASES` below) this builds, with that generator's own functions, the
`State` (the SA-canonical orbitals, the roots and the integral blocks), every
ordered pair's transition RDMs (dm1, dm2, dm3, f3ca, f3ac) and the full
determinant space (`full_space`), and caches them under `cache/` beside this
file (gitignored), one `.npz` per case. `load(name)` returns them without
PySCF's CASCI object: the `State`'s `casci` is a stand-in carrying `ncore`,
`ncas` and `nelecas`, which is all `sc_qd`, `pc_qd` and `pc_brute_force` read.

The generator is imported by path, as it imports its neighbours, never
copied, so a change in `tools/emit/` may break this; `experimental/` allows
that.

Run from the repository root, on the host:

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        experimental/invariant_nevpt2/states.py [--rebuild] [--only <case>]

It builds each case not yet cached (all with `--rebuild`), timing the build,
then checks it: the generator's `pc_qd` over the cached arrays reproduces the
committed conventional PC-QD effective Hamiltonian
(`mcscf/gpu/tests/data/qd_nevpt2/<case>/pc_heff2.npy`) at the generator's own
`tolerances()["pc_brute_force"]`, and `pc_brute_force` over the cached full
space agrees with it, timed.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import pathlib
import sys
import time
import types

import numpy

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GENERATOR = ROOT / "tools" / "emit" / "qd_nevpt2_reference.py"
CACHE = HERE / "cache"
CASES = ("h6_631g_sa2", "h8_sto3g_sa3_polished")
PAIR_KEYS = ("dm1", "dm2", "dm3", "f3ca", "f3ac")
SPACE_ARRAYS = ("h_dyall", "key", "holes", "parts", "e0")
SPACE_LISTS = ("roots", "hv", "hdv")


def generator() -> types.ModuleType:
    """`tools/emit/qd_nevpt2_reference.py`, imported once by path."""
    name = "qd_nevpt2_reference"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, GENERATOR)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses looks the module up by name
        spec.loader.exec_module(module)
    return sys.modules[name]


ref = generator()


@dataclasses.dataclass
class Case:
    """One case's state, transition RDMs (keyed by the ordered pair (I, J),
    bra I) and full determinant space, as the generator returns them."""

    state: ref.State
    rdms: dict
    space: dict


def path(name: str) -> pathlib.Path:
    return CACHE / f"{name}.npz"


def build(name: str) -> tuple[Case, dict]:
    """The case from scratch with the generator's own functions; with the
    seconds each part took."""
    seconds = {}
    start = time.perf_counter()
    state = ref.build_state(name)
    seconds["state"] = time.perf_counter() - start
    start = time.perf_counter()
    rdms, _, _ = ref.transition_rdms(state)
    seconds["transition_rdms"] = time.perf_counter() - start
    start = time.perf_counter()
    space = ref.full_space(state)
    seconds["full_space"] = time.perf_counter() - start
    return Case(state, rdms, space), seconds


def save(case: Case) -> pathlib.Path:
    """The case's arrays, one `.npz` under `cache/`, no pickles."""
    state, casci, space = case.state, case.state.casci, case.space
    arrays = {
        "mo": state.mo,
        "mo_energy": state.mo_energy,
        "ci": numpy.stack(state.ci),
        "energies": state.energies,
        "weights": numpy.asarray(state.weights, dtype=float),
        "dims": numpy.array([casci.ncore, casci.ncas, *casci.nelecas]),
        "space_dims": numpy.array(
            [space["nmo"], *space["nelec"], space["na"], space["nb"]]
        ),
    }
    arrays |= {f"block/{k}": numpy.asarray(v) for k, v in state.blocks.items()}
    for (i, j), d in case.rdms.items():
        arrays |= {f"pair/{i}_{j}/{k}": d[k] for k in PAIR_KEYS}
    arrays |= {f"space/{k}": numpy.asarray(space[k]) for k in SPACE_ARRAYS}
    arrays |= {f"space/{k}": numpy.stack(space[k]) for k in SPACE_LISTS}
    CACHE.mkdir(exist_ok=True)
    out = path(state.name)
    numpy.savez(out, **arrays)
    return out


def load(name: str) -> Case:
    """The cached case; build and cache it first if it is not there."""
    if not path(name).exists():
        save(build(name)[0])
    with numpy.load(path(name), allow_pickle=False) as f:
        a = {k: f[k] for k in f.files}
    ncore, ncas, nalpha, nbeta = (int(x) for x in a["dims"])
    casci = types.SimpleNamespace(ncore=ncore, ncas=ncas, nelecas=(nalpha, nbeta))
    blocks = {}
    for k, v in a.items():
        if k.startswith("block/"):
            blocks[k.removeprefix("block/")] = v[()] if v.ndim == 0 else v
    state = ref.State(
        name=name,
        record={},
        casci=casci,
        mo=a["mo"],
        mo_energy=a["mo_energy"],
        ci=list(a["ci"]),
        energies=a["energies"],
        weights=[float(w) for w in a["weights"]],
        blocks=blocks,
    )
    n = len(state.ci)
    rdms = {
        (i, j): {k: a[f"pair/{i}_{j}/{k}"] for k in PAIR_KEYS}
        for i in range(n)
        for j in range(n)
    }
    nmo, nalpha_full, nbeta_full, na, nb = (int(x) for x in a["space_dims"])
    space = {
        "nmo": nmo,
        "nelec": (nalpha_full, nbeta_full),
        "na": na,
        "nb": nb,
    }
    space |= {k: a[f"space/{k}"] for k in SPACE_ARRAYS}
    space |= {k: list(a[f"space/{k}"]) for k in SPACE_LISTS}
    space["e0"] = list(space["e0"])
    return Case(state, rdms, space)


def check(name: str) -> dict:
    """The generator's `pc_qd` over the cached arrays against the committed
    PC-QD effective Hamiltonian, and `pc_brute_force` over the cached full
    space against it, at the generator's tolerance; timed."""
    case = load(name)
    tol = ref.tolerances()["pc_brute_force"]
    start = time.perf_counter()
    sc, _ = ref.sc_qd(case.state, case.rdms)
    pc, info = ref.pc_qd(case.state, case.rdms, sc)
    pc_seconds = time.perf_counter() - start
    assert not info["refusals"], f"{name}: PC refused: {info['refusals']}"
    committed = numpy.load(ref.DATA / name / "pc_heff2.npy")
    miss = float(numpy.abs(pc["pc_heff2"] - committed).max())
    assert miss < tol, f"{name}: pc_heff2 off the committed one by {miss}"
    start = time.perf_counter()
    brute, tuples = ref.pc_brute_force(case.state, pc, case.space)
    brute_seconds = time.perf_counter() - start
    return {
        "pc_heff2_vs_committed": miss,
        "tolerance": tol,
        "pc_qd_seconds": pc_seconds,
        "pc_brute_force": brute,
        "pc_brute_force_tuples": tuples,
        "pc_brute_force_seconds": brute_seconds,
        "ndet": case.space["na"] * case.space["nb"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rebuild", action="store_true", help="ignore the cache")
    parser.add_argument("--only", choices=CASES)
    args = parser.parse_args()
    for name in [args.only] if args.only else CASES:
        if args.rebuild or not path(name).exists():
            start = time.perf_counter()
            case, seconds = build(name)
            save(case)
            seconds["total"] = time.perf_counter() - start
            parts = ", ".join(f"{k} {v:.1f} s" for k, v in seconds.items())
            print(f"{name}: built and cached ({parts})", flush=True)
        result = check(name)
        print(
            f"{name}: {result['ndet']} determinants; pc_heff2 off the committed "
            f"one by {result['pc_heff2_vs_committed']:.1e} "
            f"(tolerance {result['tolerance']:.0e}); pc_qd "
            f"{result['pc_qd_seconds']:.1f} s; pc_brute_force miss "
            f"{result['pc_brute_force']:.1e} over "
            f"{result['pc_brute_force_tuples']} tuples in "
            f"{result['pc_brute_force_seconds']:.1f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
