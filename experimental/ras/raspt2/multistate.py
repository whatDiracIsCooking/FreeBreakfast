#!/usr/bin/env python3
"""XMS, XDW and RMS over a state-averaged RASSCF, the active Fock whole or
block-diagonal over the RAS subspaces.

`multistate(state, active_fock)` is `tools/emit/caspt2_reference.py`'s
`multistate` (and through it its `model_fock`, `oracle` and `assemble`)
called as it stands on a `states.py` state's embedded roots, inside
`oracle.py`'s Fock hook, so the active Fock is one choice, `"whole"` or
`"block"` (f_tu zeroed between RAS subspaces), applied everywhere the
oracle's `fock` is called: to the average's Fock (XMS: F_IJ = <I|F|J>, its
rotation U, every rotated state's H0 and E0) and to each rotated state's
own (XDW, RMS: D_I = sum_J omega_IJ gamma_J). The rotated states are
combinations of the roots, so they stay in the RAS space; each has its own
first-order space, the eight classes, the internal space omitted as in the
single-state form (docs/caspt2.md, "The multistate forms").

`case()` runs the converged state average `nh3_str2_631g_ras121_sa2`
through both Focks at the forms of `FORMS` (XMS, XDW at zeta = 50, RMS)
and the checks of `test_multistate.py` (`forms_at`, `rotation_miss`,
`one_state_miss`). `control()` runs the control's two lowest singlets
(`two_singlets`: the control's orbitals, limits that do not bind, equal
weights) through both Focks against the CASPT2 oracle's multistate called
directly; there the space is the whole CAS sector, one subspace, so
"block" is "whole". `write` puts them in `results/multistate/<form>.json`
(per Fock: U, F_IJ and its eigenvalues, each rotated state's entries per
shift, omega, H_eff and its eigenvalues and vectors) and
`results/multistate/checks.json` (every check's number).

`multistate(state, active_fock)` alone is what another module reads:
`["forms"]["xms"]["shifts"]["none"]["energies"]` are XMS's H_eff
eigenvalues over the state's roots at that Fock.

Run from the repository root:

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools python -m raspt2.multistate
"""

from __future__ import annotations

import json
import time

import numpy
from pyscf import fci

from raspt2 import oracle, states

caspt2 = states.caspt2

RESULTS = states.HERE / "results" / "multistate"
# The converged state average, the single state, the control.
AVERAGE = "nh3_str2_631g_ras121_sa2"
SINGLE = "nh3_str2_631g_ras121"
CONTROL = "nh3_str2_631g_cas44"
# The forms written, the oracle's names: XMS, XDW at zeta = 50, RMS; and
# XDW at zeta = 0, the check against XMS at equal weights.
FORMS = {k: caspt2.FORMS[k] for k in ("xms", "xdw50", "rms")}
ZETA0 = {"xdw0": ("xdw", 0.0)}
# The seeded rotation of the input roots (the oracle's own seed).
MODEL_SEED = caspt2.MODEL_SEED


def multistate(
    state: dict,
    active_fock: str = "whole",
    forms: dict | None = None,
    cis: list | None = None,
    weights: list | None = None,
    d: numpy.ndarray | None = None,
) -> dict:
    """`caspt2_reference.multistate` over `cis` (the state's roots, full
    layout, by default) at `weights` (the state's), the Fock everywhere
    `active_fock`'s; `forms` the oracle's (name -> (form, zeta)), `FORMS`
    by default; `d` the XMS density (the weights' average when None).
    The result is the oracle's: `forms[name]["shifts"][shift]["energies"]`
    are H_eff's eigenvalues."""
    cis = state["cis"] if cis is None else cis
    weights = state["weights"] if weights is None else weights
    with oracle._active_fock(state, active_fock):
        return caspt2.multistate(state, cis, weights, forms or FORMS, d=d)


def two_singlets(state: dict) -> dict:
    """`state` (the control) with its two lowest singlets of the CAS sector
    over its own orbitals as its roots, at equal weights, the core and
    virtuals canonical over their average: the multistate control."""
    nc, na = state["ncore"], state["nact"]
    h, b = state["h"], state["b"]
    core, a = slice(0, nc), slice(nc, nc + na)
    h1 = h[a, a] + 2 * numpy.einsum("Qpq,Qii->pq", b[:, a, a], b[:, core, core])
    h1 -= numpy.einsum("Qpi,Qiq->pq", b[:, a, core], b[:, core, a])
    h2 = numpy.einsum("Qpq,Qrs->pqrs", b[:, a, a], b[:, a, a])
    solver = fci.addons.fix_spin_(fci.direct_spin1.FCI(), ss=0.0)
    solver.conv_tol = 1e-14
    _, vectors = solver.kernel(h1, h2, na, state["nelecas"], nroots=2)
    cis = [caspt2.signed(v.reshape(-1, 1)).reshape(v.shape) for v in vectors]
    out = dict(state) | {"cis": cis, "ci": cis[0], "weights": [0.5, 0.5]}
    out = caspt2.canonical(out, oracle.average_density(out))
    out["cis_ras"] = [states.extract(out, c) for c in cis]
    out["energies"] = [caspt2.pyscf_energy(out | {"ci": c}) for c in cis]
    out["checks"] = {
        "s2": max(
            abs(fci.spin_op.spin_square0(c, na, state["nelecas"])[0]) for c in cis
        )
    }
    return out


def rotated_roots(cis: list, seed: int = MODEL_SEED) -> list:
    """The roots under a seeded orthogonal rotation among them."""
    n = len(cis)
    q, _ = numpy.linalg.qr(numpy.random.default_rng(seed).standard_normal((n, n)))
    return [sum(q[j, i] * cis[j] for j in range(n)) for i in range(n)]


def form_record(result: dict, name: str) -> dict:
    """One form's numbers for the JSON: U, F_IJ and its eigenvalues,
    <I~|H|I~>, and the oracle's `assemble` record (omega, E0, the
    reference block, per shift each rotated state's entries, the
    couplings, H_eff, its eigenvalues and vectors)."""
    return {
        "rotation": result["rotation"].tolist(),
        "model_fock": result["model_fock"].tolist(),
        "model_fock_eigenvalues": result["phi"].tolist(),
        "h_rotated_diagonal": [float(x) for x in result["h_diag"]],
    } | result["forms"][name]


def miss(x, y) -> float:
    """The largest difference of two nested records' numbers (a None
    against a None is no miss)."""
    if isinstance(x, dict):
        assert x.keys() == y.keys(), (x.keys(), y.keys())
        return max((miss(x[k], y[k]) for k in x), default=0.0)
    if isinstance(x, list | tuple):
        assert len(x) == len(y)
        return max((miss(p, q) for p, q in zip(x, y, strict=True)), default=0.0)
    if x is None or y is None:
        assert x is y
        return 0.0
    return float(numpy.abs(numpy.subtract(x, y)).max(initial=0.0))


def pass_checks(result: dict) -> dict:
    """The largest of each oracle gate's number over every pass
    (`oracle.checks`, not asserted here)."""
    out = {}
    for ref_i, res in result["passes"]:
        for key, value in oracle.checks(ref_i, res).items():
            if key == "zero_shift_bitwise":
                out[key] = out.get(key, True) and bool(value)
            else:
                out[key] = max(out.get(key, 0.0), float(value))
    return out


def forms_at(state: dict, active_fock: str) -> dict:
    """The state average at one Fock: every form of `FORMS` and XDW at
    zeta = 0 (8 oracle passes), each form's record and the checks read
    off them."""
    start = time.perf_counter()
    result = multistate(state, active_fock, FORMS | ZETA0)
    seconds = time.perf_counter() - start
    u = result["rotation"]
    xms = result["forms"]["xms"]
    n = len(state["cis"])
    h = numpy.asarray(result["h_diag"])
    gaps = (h[:, None] - h[None, :])[~numpy.eye(n, dtype=bool)] ** 2
    checks = pass_checks(result) | {
        "outside": max(
            float(numpy.abs(oracle.outside(state, c)).max(initial=0.0))
            for c in result["rotated"]
        ),
        "reference_block": float(
            numpy.abs(
                numpy.array(xms["h_ref"]) - u.T @ numpy.diag(state["energies"]) @ u
            ).max()
        ),
        "xms_e0": float(numpy.abs(numpy.subtract(xms["e0"], result["phi"])).max()),
        "xdw_zeta0": caspt2.heff_miss(result["forms"]["xdw0"], xms),
        # RMS is XDW's zeta -> infinity: past 800 / (least gap)^2 every
        # off-diagonal exp underflows, so omega is the identity exactly.
        "rms_limit": float(
            numpy.abs(caspt2.dynamic_omega(800.0 / gaps.min(), h) - numpy.eye(n)).max()
        ),
    }
    print(
        f"{state['name']} ({active_fock}): XMS {xms['shifts']['none']['energies']} "
        f"in {seconds:.1f} s; {checks}",
        flush=True,
    )
    return {
        "forms": {k: form_record(result, k) for k in FORMS},
        "checks": checks,
        "seconds": seconds,
    }


def rotation_miss(state: dict, active_fock: str, xms: dict) -> float:
    """XMS under a seeded rotation of the input roots, the Fock held,
    against `xms` (`forms_at`'s XMS record): the largest miss of H_eff's
    eigenvalues and of F_IJ's (2 passes)."""
    turned = multistate(
        state,
        active_fock,
        {"xms": FORMS["xms"]},
        cis=rotated_roots(state["cis"]),
        d=oracle.average_density(state),
    )
    return max(
        caspt2.heff_miss(turned["forms"]["xms"], xms, "energies"),
        miss(turned["phi"].tolist(), xms["model_fock_eigenvalues"]),
    )


def one_state_miss(single: dict, active_fock: str) -> float:
    """One root through the multistate path against `oracle.py`'s
    single-state total, the largest miss over the shifts (2 passes)."""
    alone = oracle.oracle(single, active_fock)
    one = multistate(
        single, active_fock, {"xms": FORMS["xms"]}, cis=single["cis"][:1], weights=[1.0]
    )
    return max(
        abs(
            one["forms"]["xms"]["shifts"][k]["heff"][0][0]
            - (alone["e_ref"] + alone["solutions"][k]["corrected"])
        )
        for k in alone["solutions"]
    )


def case() -> dict:
    """The state average through both Focks: per form its record per Fock,
    and every check's number."""
    state, single = states.load(AVERAGE), states.load(SINGLE)
    out = head(state)
    for active_fock in oracle.ACTIVE_FOCKS:
        entry = forms_at(state, active_fock)
        entry["checks"]["xms_rotation"] = rotation_miss(
            state, active_fock, entry["forms"]["xms"]
        )
        entry["checks"]["one_state"] = one_state_miss(single, active_fock)
        out["fock"][active_fock] = entry
    return out


def head(state: dict) -> dict:
    """The state average's record before any pass."""
    return {
        "case": AVERAGE,
        "single": SINGLE,
        "weights": state["weights"],
        "energies": state["energies"],
        "shifts": caspt2.SHIFTS,
        "model_seed": MODEL_SEED,
        "subspaces": oracle.subspaces(state),
        "fock": {},
    }


def control_direct(state: dict) -> dict:
    """The CASPT2 oracle's multistate called directly on the control's
    two singlets (`two_singlets`), each form's record (6 passes)."""
    direct = caspt2.multistate(state, state["cis"], state["weights"], FORMS)
    return {k: form_record(direct, k) for k in FORMS}


def control_miss(state: dict, direct: dict, active_fock: str) -> float:
    """`multistate` on the control's two singlets at `active_fock`
    against `control_direct`'s records: every number's largest miss (6
    passes)."""
    result = multistate(state, active_fock)
    out = max(miss(form_record(result, k), direct[k]) for k in FORMS)
    print(f"control ({active_fock}): miss {out}", flush=True)
    return out


def control() -> dict:
    """The control's two lowest singlets through both Focks against the
    CASPT2 oracle's multistate: every number's miss."""
    state = two_singlets(states.load(CONTROL))
    direct = control_direct(state)
    return control_head(state) | {
        "miss": {f: control_miss(state, direct, f) for f in oracle.ACTIVE_FOCKS}
    }


def control_head(state: dict) -> dict:
    """The control's record before any pass."""
    return {
        "case": CONTROL,
        "energies": state["energies"],
        "s2": float(state["checks"]["s2"]),
        "subspaces": oracle.subspaces(state),
    }


def write(average: dict, cas: dict) -> None:
    """results/multistate/<form>.json per form, both Focks, and
    checks.json."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    top = {k: v for k, v in average.items() if k != "fock"}
    for form, (kind, zeta) in FORMS.items():
        body = top | {
            "form": kind,
            "zeta": zeta,
            "fock": {f: average["fock"][f]["forms"][form] for f in oracle.ACTIVE_FOCKS},
        }
        path = RESULTS / f"{kind}.json"
        path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n")
    checks = top | {
        "fock": {
            f: average["fock"][f]["checks"] | {"seconds": average["fock"][f]["seconds"]}
            for f in oracle.ACTIVE_FOCKS
        },
        "control": cas,
    }
    path = RESULTS / "checks.json"
    path.write_text(json.dumps(checks, indent=2, sort_keys=True) + "\n")


def main() -> None:
    write(case(), control())


if __name__ == "__main__":
    main()
