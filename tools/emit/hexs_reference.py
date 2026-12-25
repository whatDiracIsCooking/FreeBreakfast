#!/usr/bin/env python3
"""Write mcscf/gpu/tests/data/caspt2/hexs/: the core-excited (HEXS)
references of docs/rasscf.md ("The references"), RASPT2 and XMS over them,
and the transition dipoles from the ground state.

**The spaces.** Water and the stretched ammonia in this tree's 6-31G over
cc-pVDZ-JKFIT, `ras = [1, 4, 0]` over the SCF's orbitals 0, 3, 4, 5 and 6,
RAS1 the heavy atom's 1s, six electrons, singlets. `min_holes` is a lower
limit on RAS1's holes, alpha and beta together: `HexsSpace` is
`rasci_reference.RasSpace` less the blocks under it, `HexsFCI` its solver.

**The references**, per molecule `<m>` (`VARIANTS`), each `h1`, `b`, `mo`,
`ci` (n_roots x n_alpha x n_beta, PySCF's string order, zero outside the
space) and `ci_ras` (n_roots x the space, block order):

- `<m>_ground`: the ground partner, the DF-RASSCF minimum at one hole at
  most with the 1s held (every pair of active orbital 0 left out);
- `<m>`, and water's `<m>_dexs`: at its orbitals, the four roots of
  exactly one hole and the one of exactly two;
- `<m>_ss`, `<m>_sa4`: the held RASSCF minima over the lowest root of one
  hole and over the four at equal weights, from the ground partner's
  orbitals: `rasscf_reference.route`, and where that ends on a saddle a
  trust-region Newton downhill from it (`descend`).

Each minimum is written only when it passes `rasscf_reference.guard` over
the held pairs, and its record carries **the uniqueness check's verdict**
(`uniqueness`): the route from its own start, the SCF's orbitals or the
ground partner's, and from that start turned by
`rasscf_reference.PERTURBED_STARTS` over the held pairs. `passes` is false
where the turned starts fail that check (`refused` says how) or where the
own route stops at a saddle (`own_route` false). Such a minimum keeps its
arrays, for the checks at fixed orbitals, and is no reference for a loop.

**RASPT2** `<reference>_pt2` over `_ground`, `_ss` and `_sa4`: each root
alone over its own Fock, H0 over F' (`raspt2_reference.primed`), the
class functions cut to the determinants of at least `min_holes` holes in
RAS1 (`core_open`, the oracle's `kept`): docs/caspt2.md, "The classes".
Every root's energies are in the manifest and one root's arrays
(`arrays_root`) in the directory, `raspt2_reference.class_arrays`' beside
`h1`, `b`, `ci`, `ci_ras` and `fock`; `struck` counts the labels the cut
leaves nothing of. The ground partner has no lower limit, so no directory:
`raspt2/` is that check.

**XMS** `<m>_sa4_xms`: `h1`, `b`, `ci`, `ci_ras`, and `fock_xms`, each
rotated state's F'.

**The dipoles** `<m>_dipoles`, from `<m>_ground`'s root to `<m>`'s four:
`trans_dm1` (<0|E_pq|J>), `overlap` and `dipole`, its core and nuclear
part weighted by the overlap, about the manifest's `origin`
(docs/rasscf.md, "Transition dipoles").

`hexs.json` is the manifest: per case its spec, energies (hartree) and
gates. From the repository root:

    OMP_NUM_THREADS=1 uv run --frozen --group tools \\
        python tools/emit/hexs_reference.py

One serial script: a run of the whole set refuses any other
OMP_NUM_THREADS (`raspt2_reference.py` says why). `--inputs <dir>` reads
the references' arrays and recorded checks from a written set and computes
the rest, the uniqueness check among it. `--only <case> --out <dir>`
writes one case elsewhere, at any thread count. `--compare <dir>` reports
the largest difference of every array and number from a written set and
fails past its bar: every number REBUILT, every array DETERMINISM from
`--inputs` and REBUILT from a fresh build. **The comparison is in the
written set's gauge** (`States.turned`, `States.signed`, `aligned`): a
RASSCF state does not fix the rotation within RAS2, which is whatever the
route's path left (1e-3 between two machines whose spaces agree at 1e-10)
and which the arrays and IPEA's gamma_tt see, nor any orbital's or root's
sign. So a built reference is turned, within its subspaces alone, to the
written `mo` and `ci`; a root's own canonical orbitals take the written
`b`'s signs; and `fock_xms`, whose frame is not written, is compared in
magnitude. `--check-guard`
writes nothing: it runs the guard on every committed minimum again.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import sys
import time

import numpy
from pyscf.data.nist import HARTREE2EV
from pyscf.fci import direct_spin1

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import caspt2_reference as caspt2  # noqa: E402
import rasci_reference as rasci  # noqa: E402
import raspt2_reference as raspt2  # noqa: E402
import rasscf_reference as rasscf  # noqa: E402

DATA = raspt2.DATA.parent / "hexs"
MANIFEST_FILE = "hexs.json"
COMMAND = (
    "OMP_NUM_THREADS=1 uv run --frozen --group tools python "
    "tools/emit/hexs_reference.py"
)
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
    "_ss": ("rasscf", 1, 1, 1),
    "_sa4": ("rasscf", 1, 1, 4),
}
# Each reference, by its molecule and its suffix; the root of two holes is
# water's alone.
REFERENCES = {
    f"{m}{v}": (m, v)
    for m in MOLECULES
    for v in VARIANTS
    if v != "_dexs" or m.startswith("h2o")
}
MINIMA = [n for n, (_, v) in REFERENCES.items() if VARIANTS[v][0] == "rasscf"]
# The root whose class arrays are written, None where none are. Root 1 of
# an average: not at its own minimum, so f_ia is not zero there.
PT2 = {"_ground": None, "_ss": 0, "_sa4": 1}
# Per class, whether a function refills RAS1, from its active labels'
# being in RAS1 (docs/caspt2.md, "The classes").
STRUCK = {
    "Sr": lambda t, u, v: u > t + v,
    "Si": lambda t, u, v: t + u > v,
    "Sijr": lambda t: t > 0,
    "Sij": lambda t, u: t + u > 0,
    "Sir": lambda t, u: t > u,
}
# The descent's trust region: its first and largest radius (the norm of
# kappa over the pairs), its steps, and ||g|| to stop at, a decade under
# the guard's bar.
RADIUS = 0.3
MOST_RADIUS = 0.6
DESCENT_STEPS = 60
CONVERGED = 1e-9
# Energies closer than this do not order two steps.
ENERGY_NOISE = 1e-10
# Two states' active orbitals and core densities are one set within this.
SAME_ORBITALS = 1e-10
# A rerun from the written references' arrays, and one from its own SCFs.
DETERMINISM = raspt2.DETERMINISM
REBUILT = 1e-8


# --------------------------------------------------------------- the space


class HexsSpace(rasci.RasSpace):
    """`RasSpace` less the blocks of fewer than `min_holes` holes in RAS1."""

    def __init__(self, norb, nelec, ras, max_holes, max_electrons, min_holes):
        super().__init__(norb, nelec, ras, max_holes, max_electrons)
        blocks, determinants = [], []
        for start, a, b in self.blocks:
            ha, _, _, ca = self.alpha.classes[a]
            hb, _, _, cb = self.beta.classes[b]
            if ha + hb >= min_holes:
                blocks.append([len(determinants), a, b])
                determinants += self.determinants[start : start + ca * cb]
        self.blocks, self.determinants = blocks, determinants
        self.elements = numpy.array([d[2] for d in determinants], dtype=int)


class HexsFCI(rasci.RasFCI):
    """`RasFCI` over a `HexsSpace`."""

    def __init__(self, ras, max_holes, max_electrons, min_holes):
        super().__init__(ras, max_holes, max_electrons)
        self.min_holes = min_holes

    def space(self, norb, nelec) -> HexsSpace:
        nelec = direct_spin1._unpack_nelec(nelec, self.spin)
        return HexsSpace(
            norb, nelec, self.ras, self.max_holes, self.max_electrons, self.min_holes
        )


class Case(rasscf.Case):
    """`rasscf_reference.Case` over `ACTIVE`, which is not contiguous: the
    SCF's orbitals put in the order core, active, virtual."""

    def __init__(self, molecule: str):
        spec = SPACE | MOLECULES[molecule] | {"name": molecule, "weights": [1.0]}
        spec |= {"max_holes": 1, "min_holes": 0}
        super().__init__(spec, rasscf.molecule_module())
        n = self.mf.mo_coeff.shape[1]
        rest = [p for p in range(n) if p not in ACTIVE]
        order = rest[: self.ncore] + ACTIVE + rest[self.ncore :]
        self.mf.mo_coeff = self.mf.mo_coeff[:, order]
        self.mf.mo_energy = self.mf.mo_energy[order]
        self.mf.mo_occ = self.mf.mo_occ[order]

    def solver(self, restricted: bool | None = None) -> HexsFCI:
        assert restricted is None, "a core-excited case has no own check"
        s = self.spec
        solver = HexsFCI(s["ras"], s["max_holes"], s["max_electrons"], s["min_holes"])
        solver.nroots = len(self.weights)
        return solver

    def at(self, name: str) -> Case:
        """This molecule and SCF at the reference `name`'s limits and equal
        weights over its roots, every pair in."""
        _, max_holes, min_holes, nroots = VARIANTS[REFERENCES[name][1]]
        other = copy.copy(self)
        limits = {"max_holes": max_holes, "min_holes": min_holes}
        other.spec = self.spec | limits | {"name": name}
        other.weights = [1.0 / nroots] * nroots
        return other

    def held(self) -> Case:
        """This case with every pair of the 1s left out."""
        other = copy.copy(self)
        other.mask = self.mask.copy()
        other.mask[self.ncore, :] = other.mask[:, self.ncore] = False
        return other

    def started(self, mo) -> Case:
        """This case with `mo` for the SCF's orbitals, where a route and
        its perturbed starts begin."""
        other = copy.copy(self)
        other.mf = copy.copy(self.mf)
        other.mf.mo_coeff = mo
        return other


# --------------------------------------------------------------- the minima


def trust_step(w, slope, radius: float) -> numpy.ndarray:
    """The minimizer of slope.x + x.w.x / 2 within `radius`, in the
    Hessian's eigenbasis. Where the slope along the least mode is lost to
    symmetry it is given a small one, so a symmetric saddle is left."""
    slope = slope.copy()
    if w[0] < 0 and abs(slope[0]) < 1e-6:
        slope[0] = 1e-6
    if w[0] > 0:
        x = -slope / w
        if numpy.linalg.norm(x) <= radius:
            return x
    low = max(0.0, -w[0])
    high = low + numpy.linalg.norm(slope) / radius + 1.0
    for _ in range(200):
        shift = 0.5 * (low + high)
        if numpy.linalg.norm(slope / (w + shift)) > radius:
            low = shift
        else:
            high = shift
    return -slope / (w + high)


def descend(case: Case, mo) -> tuple:
    """Trust-region Newton on the CI-relaxed Hessian from `mo`, over
    negative modes too, every accepted step lowering the energy: the
    orbitals, g and the Hessian there, and the steps."""
    mc, radius = case.casscf(), RADIUS
    energy = rasscf.relaxed_rdms(case, mo)[0]
    for step in range(DESCENT_STEPS + 1):
        g = rasscf.relaxed_gradient(case, mc, mo)
        relaxed = rasscf.relaxed_hessian(case, mc, mo)
        w, v = numpy.linalg.eigh(0.5 * (relaxed + relaxed.T))
        if (numpy.linalg.norm(g) < CONVERGED and w[0] > 0) or step == DESCENT_STEPS:
            break
        slope = v.T @ g
        for _ in range(12):
            x = trust_step(w, slope, radius)
            tried = rasscf.rotated(mc, mo, v @ x)
            got = rasscf.relaxed_rdms(case, tried)[0]
            model = slope @ x + 0.5 * x @ (w * x)
            ratio = (got - energy) / model if model < 0 else -1.0
            if got <= energy + ENERGY_NOISE:
                break
            radius = 0.25 * numpy.linalg.norm(x)
        else:
            break
        if ratio > 0.75 and numpy.linalg.norm(x) > 0.9 * radius:
            radius = min(2 * radius, MOST_RADIUS)
        elif ratio < 0.25 and abs(model) > ENERGY_NOISE:
            radius = 0.5 * numpy.linalg.norm(x)
        mo, energy = tried, got
    return mo, g, relaxed, step


def minimize(case: Case) -> tuple:
    """`rasscf_reference.route` from the case's start, then `descend` from
    its end where that is a saddle: a molecule with a symmetry keeps it
    through `mc1step`, whose gradient never leaves the symmetric orbitals.
    The orbitals, and the guard's quantities and both drivers' steps."""
    mo, g, relaxed, newton = rasscf.route(case)
    descent = 0
    least = numpy.linalg.eigvalsh(0.5 * (relaxed + relaxed.T))[0]
    if least <= rasscf.LEAST_EIGENVALUE:
        mo, g, relaxed, descent = descend(case, mo)
    quantities = rasscf.guard(case.spec["name"], g, relaxed)
    return mo, quantities | {"newton_steps": newton, "descent_steps": descent}


def uniqueness(case: Case, energy: float, descent_steps: int) -> dict:
    """`rasscf_reference.uniqueness` of the minimum at `energy`, over the
    case's held pairs and from its start turned, recorded and not raised:
    a refused minimum is no reference for a loop. Nor is one the route
    from the start itself did not reach (`descent_steps`)."""
    out = {"own_route": descent_steps == 0, "refused": None}
    try:
        out |= rasscf.uniqueness(case, energy)
    except rasscf.Refused as refused:
        out["refused"] = str(refused).split("no minimum written: ")[1]
    out["passes"] = out["own_route"] and out["refused"] is None
    print(f"{case.spec['name']}: uniqueness {out}", flush=True)
    return out


def one_s(case: Case, mo) -> dict:
    """Active orbital 0's largest AO coefficient, and whether that AO is
    the heavy atom's first s function."""
    column = numpy.abs(mo[:, case.ncore])
    at = int(column.argmax())
    atom, _, shell, _ = case.mol.ao_labels(fmt=False)[at]
    return {
        "one_s_coefficient": float(column[at]),
        "one_s_is_first_s": bool(shell == "1s" and atom == 0),
    }


def all_pairs(case: Case, mo) -> dict:
    """The gradient's norm and the CI-relaxed Hessian's least eigenvalue
    over every pair, the 1s's among them."""
    mc = case.casscf()
    g = rasscf.relaxed_gradient(case, mc, mo)
    h = rasscf.relaxed_hessian(case, mc, mo)
    return {
        "all_pairs_gradient_norm": float(numpy.linalg.norm(g)),
        "all_pairs_least_eigenvalue": float(numpy.linalg.eigvalsh((h + h.T) / 2)[0]),
    }


class States:
    """The references, each built when first asked for, or read from
    `inputs`, a written set, when given, a built one in the gauge of
    `gauge`, another, when given: `raspt2_reference.reference`'s dict with
    `min_holes`, the case's `name` and its `checks`."""

    def __init__(
        self, inputs: pathlib.Path | None = None, gauge: pathlib.Path | None = None
    ):
        self.inputs, self.gauge = inputs, gauge
        self.records = None
        if inputs is not None:
            self.records = json.loads((inputs / MANIFEST_FILE).read_text())["cases"]
        self._cases, self._states = {}, {}

    def case(self, name: str) -> Case:
        """The reference's case, its molecule's SCF run once."""
        molecule = REFERENCES[name][0]
        if molecule not in self._cases:
            self._cases[molecule] = Case(molecule)
        return self._cases[molecule].at(name)

    def minimum_case(self, name: str) -> Case:
        """A minimum's case: the 1s held, and from the ground partner's
        orbitals but for the ground partner, from the SCF's."""
        case = self.case(name).held()
        molecule, suffix = REFERENCES[name]
        if suffix != "_ground":
            case = case.started(self[f"{molecule}_ground"]["mo"])
        return case

    def __getitem__(self, name: str) -> dict:
        if name not in self._states:
            start = time.perf_counter()
            make = self.build if self.inputs is None else self.read
            self._states[name] = make(name) | {"name": name}
            seconds = time.perf_counter() - start
            print(f"{name}: the reference in {seconds:.1f} s", flush=True)
        return self._states[name]

    def build(self, name: str) -> dict:
        molecule, suffix = REFERENCES[name]
        case, kind = self.case(name), VARIANTS[suffix][0]
        did = {}
        if kind == "rasscf":
            mo, did = minimize(self.minimum_case(name))
            did.pop("asymmetry")
            did |= all_pairs(case, mo)
            if self.gauge is not None:
                mo = self.turned(name, case, mo)
        else:
            mo = self[f"{molecule}_ground"]["mo"]
        energies, cis = rasscf.roots_at(case, mo)
        limits = case.spec["max_holes"], case.spec["max_electrons"]
        state = raspt2.reference(case, mo, cis, energies, kind, limits)
        if self.gauge is not None:
            state = self.signed(name, case, state)
        elements = case.solver().space(case.ncas, case.nelec).elements
        return state | {
            "min_holes": case.spec["min_holes"],
            "cis_ras": [c.reshape(-1)[elements] for c in state["cis"]],
            "checks": one_s(case, mo) | did,
        }

    def turned(self, name: str, case: Case, mo) -> numpy.ndarray:
        """`mo` with RAS1's and RAS2's orbitals rotated, each within its
        subspace, to the nearest to the written set's."""
        want = numpy.load(self.gauge / name / "mo.npy")
        overlap = mo.T @ case.mf.get_ovlp() @ want
        u, nc = numpy.eye(mo.shape[1]), case.ncore
        for block in (slice(nc, nc + 1), slice(nc + 1, nc + case.ncas)):
            x, _, y = numpy.linalg.svd(overlap[block, block])
            u[block, block] = x @ y
        return mo @ u

    def signed(self, name: str, case: Case, state: dict) -> dict:
        """The state with each orbital's and each root's sign the written
        set's: the core's and virtuals', canonical, have no other freedom,
        and the active ones are `turned`'s already."""
        want, ci = (numpy.load(self.gauge / name / f"{k}.npy") for k in ("mo", "ci"))
        s = numpy.sign(
            numpy.einsum("mp,mn,np->p", state["mo"], case.mf.get_ovlp(), want)
        )
        cis = [
            c * numpy.sign(numpy.vdot(c, x))
            for c, x in zip(state["cis"], ci, strict=True)
        ]
        pair = s[:, None] * s[None, :]
        return state | {
            "h": state["h"] * pair,
            "b": state["b"] * pair,
            "fock": state["fock"] * pair,
            "mo": state["mo"] * s,
            "cis": cis,
            "ci": cis[0],
        }

    def read(self, name: str) -> dict:
        case, kind = self.case(name), VARIANTS[REFERENCES[name][1]][0]
        arrays = {
            k: numpy.load(self.inputs / name / f"{k}.npy")
            for k in ("h1", "b", "mo", "ci", "ci_ras")
        }
        ref = {
            "h": arrays["h1"],
            "b": arrays["b"],
            "mo": arrays["mo"],
            "ci": arrays["ci"][0],
            "ncore": case.ncore,
            "nact": case.ncas,
            "nfrozen": 0,
            "nelectron": case.mol.nelectron,
            "nelecas": tuple(case.nelec),
            "e_nuc": float(case.mol.energy_nuc()),
            "ras": list(case.spec["ras"]),
            "max_holes": case.spec["max_holes"],
            "max_electrons": case.spec["max_electrons"],
            "min_holes": case.spec["min_holes"],
            "kind": kind,
            "weights": case.weights,
            "cis": list(arrays["ci"]),
            "cis_ras": list(arrays["ci_ras"]),
            "checks": self.records[name]["checks"],
        }
        ref["energies"] = [caspt2.pyscf_energy(ref | {"ci": c}) for c in ref["cis"]]
        return ref


# --------------------------------------------------------------- the cases


def space_record(state: dict) -> dict:
    return raspt2.space_record(state) | {
        "min_holes": state["min_holes"],
        "determinants": int(state["cis_ras"][0].size),
    }


def reference(states: States, name: str) -> tuple[dict, dict]:
    """A reference's arrays and record; a minimum's uniqueness verdict."""
    state = states[name]
    arrays = {
        "h1": state["h"],
        "b": state["b"],
        "mo": state["mo"],
        "ci": numpy.array(state["cis"]),
        "ci_ras": numpy.array(state["cis_ras"]),
    }
    record = space_record(state) | {
        "active": ACTIVE,
        "energies": state["energies"],
        "e_nuc": state["e_nuc"],
        "checks": state["checks"],
    }
    if state["kind"] == "rasscf":
        energy = float(numpy.dot(state["weights"], state["energies"]))
        descent = state["checks"].get("descent_steps", 0)
        record |= {
            "held": "the 1s, every pair of active orbital 0",
            "uniqueness": uniqueness(states.minimum_case(name), energy, descent),
        }
    return arrays, record


def core_open(state: dict):
    """The oracle's `kept`: the determinants of at least `min_holes` holes
    in RAS1; None where there is no lower limit."""
    if not state["min_holes"]:
        return None
    n1 = state["ras"][0]
    ras1 = ((1 << n1) - 1) << (state["ncore"] - state["nfrozen"])

    def mask(space) -> numpy.ndarray:
        ha, hb = (
            numpy.array([n1 - (s & ras1).bit_count() for s in spin.strings], dtype=int)
            for spin in (space.alpha, space.beta)
        )
        return ha[:, None] + hb[None, :] >= state["min_holes"]

    return mask


def root(state: dict, k: int) -> dict:
    """Root k of a state alone, the core and virtuals canonical over its
    own Fock."""
    c = state["cis"][k]
    one = {"cis": [c], "ci": c, "weights": [1.0], "energies": [state["energies"][k]]}
    return caspt2.canonical(state | one | {"cis_ras": [state["cis_ras"][k]]})


def aligned(one: dict, written: pathlib.Path) -> dict:
    """A root alone with its core and virtual orbitals' signs those of a
    written case's `b`, read against the active orbitals, which `root`
    leaves as they are."""
    act = slice(one["ncore"], one["ncore"] + one["nact"])
    b = numpy.load(written / "b.npy")
    s = numpy.sign(numpy.einsum("Qpt,Qpt->p", one["b"][..., act], b[..., act]))
    s[act] = 1.0
    pair = s[:, None] * s[None, :]
    turned = {k: one[k] * pair for k in ("h", "b", "fock")}
    return one | turned | {"mo": one["mo"] * s}


def struck(state: dict, result: dict) -> dict:
    """Per class, how many labels `STRUCK` takes out, every one of them a
    function the cut left nothing of."""
    diagonal, out = result["s_raw"].diagonal(), {}
    for c, part in result["slices"].items():
        out[c] = 0
        if c in STRUCK and state["min_holes"]:
            shape = result["labels"][c]
            n = caspt2.CLASSES[c][1].count("a")
            labels = numpy.indices(shape)[len(shape) - n :]
            gone = STRUCK[c](*(1 * (x < state["ras"][0]) for x in labels))
            assert not diagonal[part][gone.ravel()].any(), f"{c}: a struck label left"
            out[c] = int(gone.sum())
    return out


def pt2(states: States, source: str) -> tuple[dict, dict]:
    """RASPT2 of each root of `source`, and one root's class arrays."""
    state, roots, arrays = states[source], [], {}
    arrays_root = PT2[REFERENCES[source][1]]
    for k in range(len(state["cis"])):
        one = root(state, k)
        if k == arrays_root and states.gauge is not None:
            one = aligned(one, states.gauge / f"{source}_pt2")
        rng = numpy.random.default_rng(caspt2.PROBE_SEED)
        probes = {
            c: rng.uniform(-1, 1, caspt2.label_shape(c, raspt2.dims(one)))
            for c in caspt2.CLASSES
        }
        start = time.perf_counter()
        result = caspt2.oracle(
            one, probes=probes, active_fock=raspt2.primed(one), kept=core_open(one)
        )
        seconds, solutions = time.perf_counter() - start, result["solutions"]
        roots.append(
            {
                "root": k,
                "energy": state["energies"][k],
                "functions": result["counts"],
                "struck": struck(one, result),
                "labels": {c: list(v) for c, v in result["labels"].items()},
                "e_ref": result["e_ref"],
                "e0": result["e0"],
                "energies": {s: caspt2.summary(x) for s, x in solutions.items()},
                "least_denominator": solutions["none"]["least_denominator"],
                "checks": caspt2.state_checks(f"{source} root {k}", one, result),
                "seconds": seconds,
            }
        )
        if k == arrays_root:
            arrays = {
                "h1": one["h"],
                "b": one["b"],
                "ci": one["ci"],
                "ci_ras": one["cis_ras"][0],
                "fock": result["fock"],
            } | raspt2.class_arrays(one, result, probes)
        print(
            f"{source} root {k}: E2 {solutions['none']['total']:.12f} "
            f"in {seconds:.1f} s",
            flush=True,
        )
    return arrays, space_record(state) | {
        "active_fock": "block",
        "variant": "project",
        "fock_density": "the root's own",
        "arrays_root": arrays_root,
        "roots": roots,
    }


def xms(states: States, source: str) -> tuple[dict, dict]:
    """XMS over an average's roots. F_IJ is one over f and over F': every
    root has the same number of holes in RAS1."""
    state = states[source]
    start = time.perf_counter()
    result = raspt2.multistate(state, {"xms": caspt2.FORMS["xms"]}, core_open(state))
    seconds = time.perf_counter() - start
    checks = {}
    for k, (ref_k, res) in enumerate(result["passes"]):
        for key, miss in caspt2.state_checks(f"{source} pass {k}", ref_k, res).items():
            checks[key] = max(checks.get(key, miss), miss)
    form = result["forms"]["xms"]
    record = space_record(state) | {
        "active_fock": "block",
        "variant": "project",
        "energies": state["energies"],
        "model_fock": result["model_fock"].tolist(),
        "rotation": result["rotation"].tolist(),
        "model_fock_eigenvalues": result["phi"].tolist(),
        "xms": form,
        "checks": checks,
        "seconds": seconds,
    }
    arrays = {
        "h1": state["h"],
        "b": state["b"],
        "ci": numpy.array(state["cis"]),
        "ci_ras": numpy.array(state["cis_ras"]),
        "fock_xms": result["fock"]["xms"],
    }
    energies = form["shifts"]["none"]["energies"]
    print(f"{source}: XMS {energies} in {seconds:.1f} s", flush=True)
    return arrays, record


def dipoles(states: States, name: str) -> tuple[dict, dict]:
    """The transition dipoles from the ground partner to a case's roots,
    <0|mu|J> = <0|J> (core + nuclear) - sum_pq r_pq <0|E_pq|J>, about the
    centre of nuclear charge."""
    ground, roots = states[f"{name}_ground"], states[name]
    mol, nc, na = states.case(name).mol, roots["ncore"], roots["nact"]
    core, act = roots["mo"][:, :nc], roots["mo"][:, nc : nc + na]
    other = ground["mo"][:, :nc]
    off = max(
        numpy.abs(ground["mo"][:, nc : nc + na] - act).max(),
        numpy.abs(other @ other.T - core @ core.T).max(),
    )
    assert off < SAME_ORBITALS, f"{name}: two sets of orbitals, {off:.1e} apart"
    z = mol.atom_charges()
    origin = z @ mol.atom_coords() / z.sum()
    with mol.with_common_orig(origin):
        r = mol.intor_symmetric("int1e_r", comp=3)
    fixed = z @ (mol.atom_coords() - origin)
    fixed -= 2 * numpy.einsum("xmn,mi,ni->x", r, core, core, optimize=True)
    bra, nelec = ground["cis"][0], roots["nelecas"]
    # PySCF's dm1[p, q] is <q+ p>.
    dm1 = numpy.array(
        [direct_spin1.trans_rdm1(bra, c, na, nelec).T for c in roots["cis"]]
    )
    overlap = numpy.array([float(numpy.vdot(bra, c)) for c in roots["cis"]])
    mu = overlap[:, None] * fixed
    mu -= numpy.einsum("xmn,mp,nq,Jpq->Jx", r, act, act, dm1, optimize=True)
    rows = []
    for energy, s, m in zip(roots["energies"], overlap, mu, strict=True):
        de = energy - ground["energies"][0]
        rows.append(
            {
                "overlap": float(s),
                "excitation": de,
                "excitation_ev": de * HARTREE2EV,
                "mu": m.tolist(),
                "mu_norm": float(numpy.linalg.norm(m)),
                "oscillator_strength": float(2 / 3 * de * m @ m),
            }
        )
    record = {
        "ground": f"{name}_ground",
        "roots": name,
        "origin": origin.tolist(),
        "sticks": rows,
    }
    return {"trans_dm1": dm1, "overlap": overlap, "dipole": mu}, record


def _cases() -> dict:
    """Each case's name, and what makes it of which reference."""
    out = {}
    for name, (_, suffix) in REFERENCES.items():
        out[name] = reference, name
        if suffix in PT2:
            out[f"{name}_pt2"] = pt2, name
    for name in MOLECULES:
        out[f"{name}_sa4_xms"] = xms, f"{name}_sa4"
        out[f"{name}_dipoles"] = dipoles, name
    return out


CASES = _cases()


# --------------------------------------------------------------- files


def manifest_of(records: dict, command: str) -> dict:
    return {
        "description": "Core-excited (HEXS) references for fb_mcscf: the RASSCF "
        "and RASCI roots under a lower limit on RAS1's holes, RASPT2 and XMS over "
        "them with the core-refilling functions projected out, and the transition "
        "dipoles from the ground state; per case the directory of .npy arrays, and "
        "here its spec, energies (hartree) and gates",
        "provenance": caspt2.provenance() | {"command": command},
        "classes": {
            k: {"molcas": v[0], "labels": v[1]} for k, v in caspt2.CLASSES.items()
        },
        "couplings": {k: [list(p) for p in v] for k, v in caspt2.COUPLINGS.items()},
        "seeds": {
            "probe": caspt2.PROBE_SEED,
            "perturbed_starts": rasscf.PERTURBED_STARTS,
        },
        "shifts": caspt2.SHIFTS,
        "tolerances": caspt2.STATE_BARS
        | {
            "minimum_gradient": rasscf.MINIMUM_GRAD,
            "least_eigenvalue": rasscf.LEAST_EIGENVALUE,
            "unique": rasscf.UNIQUE,
            "unique_converged": rasscf.UNIQUE_CONVERGED,
        },
        "cases": records,
    }


def compare(a: pathlib.Path, b: pathlib.Path) -> dict:
    """The largest difference of the arrays and of the manifest's numbers
    of `a`'s cases from `b`'s, each with where it is; `fock_xms` in
    magnitude, its canonical orbitals' signs being no part of the case."""
    arrays = {}
    for path in sorted(a.glob("*/*.npy")):
        key = path.relative_to(a)
        x, y = numpy.load(path), numpy.load(b / key)
        if path.stem == "fock_xms":
            x, y = numpy.abs(x), numpy.abs(y)
        miss = numpy.abs(x - y)
        arrays[str(key)] = float(miss.max(initial=0))
    ours, theirs = (
        json.loads((d / MANIFEST_FILE).read_text())["cases"] for d in (a, b)
    )
    x = dict(raspt2.numbers(ours))
    y = dict(raspt2.numbers({k: theirs[k] for k in ours}))
    assert x.keys() == y.keys(), f"the manifests' keys: {x.keys() ^ y.keys()}"
    manifest = {k: abs(x[k] - y[k]) for k in x}
    return {
        kind: max(((m, k) for k, m in misses.items()), default=(0.0, None))
        for kind, misses in (("arrays", arrays), ("manifest", manifest))
    }


def check_guard() -> None:
    """The guard on every committed minimum, at its `mo`, over the held
    pairs: a Refused naming the case where one fails."""
    states = States(DATA)
    for name in MINIMA:
        case, mo = states.case(name).held(), states[name]["mo"]
        mc = case.casscf()
        g = rasscf.relaxed_gradient(case, mc, mo)
        relaxed = rasscf.relaxed_hessian(case, mc, mo)
        print(f"{name}: guard {rasscf.guard(name, g, relaxed)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=DATA, help="directory")
    parser.add_argument("--only", choices=CASES)
    parser.add_argument("--inputs", type=pathlib.Path, help="a written set to read")
    parser.add_argument("--compare", type=pathlib.Path)
    parser.add_argument("--check-guard", action="store_true")
    args = parser.parse_args()
    if args.check_guard:
        check_guard()
        return
    if args.only is not None:
        if args.out.resolve() == DATA.resolve():
            raise SystemExit("one case alone: pass --out, not the reference")
    elif os.environ.get("OMP_NUM_THREADS") != "1":
        raise SystemExit("the whole set is one serial run: OMP_NUM_THREADS=1")
    start = time.perf_counter()
    states = States(args.inputs, args.compare)
    records = {}
    args.out.mkdir(parents=True, exist_ok=True)
    for name in [args.only] if args.only else CASES:
        make, source = CASES[name]
        arrays, records[name] = make(states, source)
        if arrays:
            caspt2.write_case(args.out, name, arrays)
    command = COMMAND
    if args.inputs is not None:
        inputs = args.inputs.resolve()
        if inputs.is_relative_to(raspt2.ROOT):
            inputs = inputs.relative_to(raspt2.ROOT)
        command += f" --inputs {inputs}"
    caspt2.write_manifest(args.out / MANIFEST_FILE, manifest_of(records, command))
    print(f"wrote {args.out} in {time.perf_counter() - start:.0f} s", flush=True)
    if args.compare is not None:
        misses = compare(args.out, args.compare)
        print(f"against {args.compare}: {misses}", flush=True)
        bar = REBUILT if args.inputs is None else DETERMINISM
        good = misses["arrays"][0] <= bar and misses["manifest"][0] <= REBUILT
        assert good, f"not reproduced: {misses}"


if __name__ == "__main__":
    main()
