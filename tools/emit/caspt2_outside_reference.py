#!/usr/bin/env python3
"""Write mcscf/gpu/tests/data/caspt2_outside/: the DF-CASSCF references
over which `fb_mcscf::caspt2` is compared with OpenMolcas's CASPT2
(`tests/data/caspt2_outside/`, docs/caspt2.md "The bars").

**The references.** Each of `tests/data/caspt2_outside/`'s four, at its
geometry, in this tree's cc-pVDZ (`data/basis/cc-pVDZ.json`, as the
OpenMolcas inputs carry it inline), C1, fitted over this tree's
cc-pVDZ-JKFIT (ethylene's cc-pVTZ-JKFIT, `REFERENCES`): the DF-(RO)HF,
then the DF-CASSCF over the same `Inactive` and `Ras2` split, at the
outside reference's weights (equal), polished as
`caspt2_reference.sa_reference` polishes, to |g| < 1e-10, its roots the dense lowest
of the molecule's spin, each signed by its largest component. Each is held
to OpenMolcas's at its natural occupations (`OCCUPATIONS`: the same
solution, not another stationary point), and its CASSCF energies recorded
beside OpenMolcas's (the fit's error in the reference, which E2 does not
see).

**The frames.** `<ref>/` holds h (`h1.npy`), B over every orbital packed
by pairs p >= q (`b_packed.npy`, (Q, p (p + 1) / 2 + q), so ethylene's
stays under the per-file limit) and the roots (`ci.npy`, (roots, n_alpha,
n_beta)), in the SA-CASSCF's orbitals. `<ref>_ipea/` (the manifest's
`frames.ipea`) is the same reference with its active orbitals turned to
diagonalize f_tu, the CI carried along (`fci.addons.transform_ci`):
OpenMolcas's quasi-canonical active basis, which an IPEA case's gamma_tt
are read in (tests/data/README.md,
"caspt2_outside"). The Fock is the state's own for a one-root reference
and the average's for ethylene, whose rotated states' own f_tu (XDW's and
RMS's) are recorded there, off-diagonal by round-off alone (D2h: pi and
pi* are of different irreps).

**The fitting error** of the correlation energy at each molecule,
`mp2_fit_error`: DF-MP2 over the reference's fitting set against
conventional MP2, both over the conventional (U)HF, which sets the
comparison's 2e-4 Eh bar (under 1e-4, or the reference moves to a larger aux set).

**The RAS rows** (`ras_references`, `RAS_REFERENCES`): OpenMolcas's three
RAS references (`tests/data/caspt2_outside/ras_energies.json`), whose
DF-RASSCF `fb-steps` runs itself from a config, so only two things are
written for them. Each molecule's `mp2_fit_error`, at
`rasscf_reference.py`'s case of the same molecule (6-31G, cc-pVDZ-JKFIT),
the control's the singlet's; and the singlet's IPEA frame
(`nh3_str2_ras121_ipea/`: `h1.npy`, `b_packed.npy` as above, `ci_ras.npy`
the root in block order), the RAS goldens' committed
`caspt2/raspt2/nh3_str2_631g_ras121` (`raspt2_reference.read`) with its
active orbitals turned within each RAS subspace to diagonalize the root's
f there, the CI carried along: OpenMolcas's subspace-wise quasi-canonical
basis (`tests/data/README.md`, "caspt2_outside", "The RAS rows"), its `e_ref`
the golden's.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy
from pyscf import fci, mp, scf
from pyscf.fci import addons
from pyscf.mcscf import addons as mcscf_addons

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import caspt2_reference as oracle  # noqa: E402
import rasci_reference as rasci  # noqa: E402
import raspt2_reference as raspt2  # noqa: E402
import rasscf_reference as rasscf  # noqa: E402
from nevpt2_reference import save  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data" / "caspt2_outside"
OUTSIDE = ROOT / "tests" / "data" / "caspt2_outside"
MANIFEST_FILE = "caspt2_outside.json"
COMMAND = (
    "OMP_NUM_THREADS=10 uv run --frozen --group tools python "
    "tools/emit/caspt2_outside_reference.py"
)
# name: geometry (Angstrom), CAS (electrons, orbitals), roots, (charge, 2S)
# and the fitting set. Ethylene's excited roots miss OpenMolcas's by up to
# 2.0e-4 over cc-pVDZ-JKFIT, whose DF-MP2 error there is 9.7e-5, at the
# 1e-4 line: it moves to cc-pVTZ-JKFIT (2.9e-5).
TZ = "cc-pVTZ-JKFIT"
REFERENCES = {
    "h2o": ("tests/data/h2o.xyz", (4, 4), 1, (0, 0), oracle.AUX[0]),
    "n2": ("tests/data/caspt2_outside/n2.xyz", (6, 6), 1, (0, 0), oracle.AUX[0]),
    "ethylene": ("tests/data/ethylene.xyz", (2, 2), 3, (0, 0), TZ),
    "nh2": ("tests/data/caspt2_outside/nh2.xyz", (3, 3), 1, (0, 1), oracle.AUX[0]),
}
oracle.AUX_SETS[TZ] = f"../aux_basis/{TZ}.json"
BASIS = "cc-pVDZ.json"
# OpenMolcas's RAS reference: the rasscf_reference case of its molecule,
# and the RAS goldens' case its IPEA frame is turned from (or None).
RAS_REFERENCES = {
    "nh3_str2_ras121": ("nh3_str2_631g_ras121", "nh3_str2_631g_ras121"),
    "nh3_cation_ras112": ("nh3_cation_631g_ras112", None),
    "nh3_str2_cas44_ras": ("nh3_str2_631g_ras121", None),
}
# A root's natural occupations against OpenMolcas's, its printed 6
# decimals: the fit moves them by ~1e-5, another solution by ~1e-2.
OCCUPATIONS = 1e-3
# The fitting error past which the comparison moves to a larger aux set.
FIT_ERROR = 1e-4
# f_tu's largest off-diagonal under which the SA-CASSCF's own active
# orbitals are the quasi-canonical ones, round-off's.
DIAGONAL = 1e-12
# The per-file limit (nevpt2_reference's, the large-file hook's).
LIMIT = 3072 * 1024


def atoms(path: str) -> list:
    lines = (ROOT / path).read_text().splitlines()
    count = int(lines[0])
    return [
        (row.split()[0], tuple(float(x) for x in row.split()[1:4]))
        for row in lines[2 : 2 + count]
    ]


def register(name: str) -> str:
    """The reference `name` in the oracle's tables, as a multistate case."""
    xyz, cas, roots, shell, aux = REFERENCES[name]
    key = f"outside_{name}"
    oracle.MOLECULES[key] = (atoms(xyz), "Angstrom", None)
    if shell[1]:
        oracle.OPEN_SHELLS[key] = shell
    oracle.MULTI_CASES[key] = {
        "molecule": key,
        "basis": BASIS,
        "aux": aux,
        "cas": cas,
        "weights": [1.0 / roots] * roots,
        "nfrozen": 0,
    }
    return key


def occupations(ci, nact: int, nelec) -> numpy.ndarray:
    """A root's natural occupations, descending (OpenMolcas prints them in
    its orbitals' order)."""
    d = fci.direct_spin1.make_rdm1(ci, nact, tuple(nelec))
    return numpy.sort(numpy.linalg.eigvalsh(d))[::-1]


def mp2_fit_error(key: str) -> dict:
    """DF-MP2 against conventional MP2 at the molecule, over its
    conventional (U)HF."""
    mol, auxbasis, _ = oracle.scf_of(key, BASIS, oracle.MULTI_CASES[key]["aux"])
    mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged, f"{key}: the conventional SCF did not converge"
    method = mp.UMP2 if mol.spin else mp.MP2
    conventional = float(method(mf).run().e_corr)
    fitted = float(method(mf).density_fit(auxbasis=auxbasis).run().e_corr)
    return {
        "conventional": conventional,
        "fitted": fitted,
        "error": fitted - conventional,
    }


def turned(ref: dict, cis: list, d: numpy.ndarray) -> tuple[dict, list, float]:
    """The reference with its active orbitals over f_tu's eigenvectors, f
    the Fock of `d`; the CI carried along, and f_tu's largest off-diagonal
    before the turn."""
    nc, na = ref["ncore"], ref["nact"]
    act = slice(nc, nc + na)
    f_tu = oracle.fock(ref["h"], ref["b"], d)[act, act]
    off = float(numpy.abs(f_tu - numpy.diag(numpy.diag(f_tu))).max())
    _, u_act = numpy.linalg.eigh(f_tu)
    u = numpy.eye(ref["h"].shape[0])
    u[act, act] = u_act
    out = dict(ref)
    out["h"] = u.T @ ref["h"] @ u
    out["b"] = numpy.einsum("Qpq,pr,qs->Qrs", ref["b"], u, u, optimize=True)
    out["mo"] = ref["mo"] @ u
    turned_cis = [addons.transform_ci(c, oracle.nelec_of(ref), u_act) for c in cis]
    return out, turned_cis, off


def off_diagonal(ref: dict, d: numpy.ndarray) -> float:
    nc, na = ref["ncore"], ref["nact"]
    act = slice(nc, nc + na)
    f_tu = oracle.fock(ref["h"], ref["b"], d)[act, act]
    return float(numpy.abs(f_tu - numpy.diag(numpy.diag(f_tu))).max())


def write_frame(out: pathlib.Path, name: str, ref: dict, cis: list) -> None:
    directory = out / name
    directory.mkdir(parents=True, exist_ok=True)
    b = ref["b"]
    rows, cols = numpy.tril_indices(b.shape[1])
    arrays = {"h1": ref["h"], "b_packed": b[:, rows, cols], "ci": numpy.array(cis)}
    for key, array in arrays.items():
        size = save(directory / f"{key}.npy", array)
        assert size <= LIMIT, f"{name}/{key}.npy: {size} bytes"


def start(mol, mf) -> numpy.ndarray:
    """The CASSCF's start: the DF-RHF's orbitals, or an open shell's
    DF-UHF natural orbitals, OpenMolcas's (`FileOrb = $Project.UnaOrb`),
    from which the ROHF's saddle is not reached."""
    if not mol.spin:
        return mf.mo_coeff
    uhf = scf.UHF(mol).density_fit(auxbasis=mf.with_df.auxbasis)
    uhf.conv_tol = 1e-12
    uhf.kernel()
    assert uhf.converged, "the DF-UHF did not converge"
    _, natural = mcscf_addons.make_natural_orbitals(uhf)
    return natural


def solved(key: str) -> tuple:
    """`caspt2_reference.sa_reference`'s fixed-weight path, a one-root
    reference not state-averaged: the DF-CASSCF from the DF-(RO)HF,
    polished, its roots dense and signed, in its orbitals."""
    case = oracle.MULTI_CASES[key]
    nelecas, ncas = case["cas"]
    mol, _, mf = oracle.scf_of(case["molecule"], case["basis"], case["aux"])
    nelec = ((nelecas + mol.spin) // 2, (nelecas - mol.spin) // 2)
    w = list(case["weights"])
    mc = oracle.casscf(mf, ncas, nelecas, [1.0])
    mc.fix_spin_(shift=oracle.SPIN_SHIFT, ss=mol.spin * (mol.spin + 2) / 4)
    if len(w) > 1:
        mc = mc.state_average_(w)
    assert mc.with_df is mf.with_df, f"{key}: two fitting objects"
    oracle.optimize(mc, mc.kernel, start(mol, mf))
    assert mc.converged, f"{key}: mc1step did not converge"
    mo = oracle.polish(key, mc, mc.mo_coeff, w)
    energies, vectors, _ = oracle.spin_roots(mc, mo, len(w))
    cis = [
        oracle.signed(v.reshape(-1, 1)).reshape(v.shape)
        for v in (numpy.asarray(x) for x in vectors)
    ]
    ncore = (mol.nelectron - nelecas) // 2
    ref = {
        "h": mo.T @ mf.get_hcore() @ mo,
        "b": oracle.b_blocks(mf, mo),
        "mo": mo,
        "ci": cis[0],
        "ncore": ncore,
        "nact": ncas,
        "nfrozen": 0,
        "nelectron": mol.nelectron,
        "nelecas": nelec,
        "e_nuc": float(mol.energy_nuc()),
    }
    checks = {}
    if mol.spin:
        checks["s2"] = max(
            float(
                abs(
                    fci.spin_op.spin_square0(c, ncas, nelec)[0]
                    - oracle.nelec_spin(nelec)
                )
            )
            for c in cis
        )
        assert checks["s2"] < oracle.SPIN, f"{key}: {checks}"
    record = {
        "charge": mol.charge,
        "two_s": mol.spin,
        "ncore": ncore,
        "nact": ncas,
        "nelecas": list(nelec),
        "nvirt": mo.shape[1] - ncore - ncas,
        "naux": int(ref["b"].shape[0]),
        "nroots": len(w),
        "e_nuc": ref["e_nuc"],
        "weights": w,
    }
    return ref, cis, [float(e) for e in energies], w, record, checks


def reference(name: str, out: pathlib.Path) -> dict:
    key = register(name)
    ref, cis, energies, w, record, checks = solved(key)
    nc, na, nmo = ref["ncore"], ref["nact"], ref["h"].shape[0]
    nelec = oracle.nelec_of(ref)
    outside = json.loads((OUTSIDE / "energies.json").read_text())["references"][name]
    occupied = [occupations(c, na, nelec) for c in cis]
    occupation_miss = float(
        max(
            numpy.abs(o - numpy.sort(x)[::-1]).max()
            for o, x in zip(occupied, outside["natural_occupations"], strict=True)
        )
    )
    assert occupation_miss < OCCUPATIONS, f"{name}: occupations {occupation_miss}"
    densities = [oracle.density(c, nc, na, nmo, nelec) for c in cis]
    d = sum(x * y for x, y in zip(w, densities, strict=True))
    ipea, ipea_cis, off = turned(ref, cis, d)
    frames = {"ipea_f_tu_off_diagonal_before": off}
    if len(cis) > 1:
        # XMS's rotated states over the average's canonical frame, and
        # each one's own f_tu in the turned frame (XDW's and RMS's).
        d_ipea = sum(
            x * oracle.density(c, nc, na, nmo, nelec)
            for x, c in zip(w, ipea_cis, strict=True)
        )
        base = oracle.canonical(ipea | {"ci": ipea_cis[0]}, d_ipea)
        _, u = numpy.linalg.eigh(oracle.model_fock(base, ipea_cis))
        rotated = [
            sum(u[j, i] * ipea_cis[j] for j in range(len(cis))) for i in range(len(cis))
        ]
        frames["ipea_rotated_states_f_tu_off_diagonal"] = max(
            off_diagonal(ipea, oracle.density(c, nc, na, nmo, nelec)) for c in rotated
        )
    write_frame(out, name, ref, cis)
    # Ethylene's f_tu is diagonal by symmetry already: its frame serves.
    frames["ipea"] = name if off < DIAGONAL else f"{name}_ipea"
    if frames["ipea"] != name:
        write_frame(out, frames["ipea"], ipea, ipea_cis)
    fit = mp2_fit_error(key)
    assert abs(fit["error"]) < FIT_ERROR, f"{name}: the fit's error {fit}"
    print(
        f"{name}: CASSCF {energies}, occupations off {occupation_miss:.1e}, fit {fit}"
    )
    return record | {
        "geometry": REFERENCES[name][0],
        "aux_basis": REFERENCES[name][4],
        "casscf_energies": energies,
        "openmolcas_casscf_energies": outside["casscf_energies"],
        "natural_occupations": [o.tolist() for o in occupied],
        "natural_occupations_miss": occupation_miss,
        "frames": frames,
        "mp2_fit_error": fit,
        "checks": checks,
    }


def ras_fit_error(source: str) -> dict:
    """`mp2_fit_error` at `rasscf_reference`'s case `source`'s molecule and
    fitting set."""
    spec = next(s for s in rasscf.CASES if s["name"] == source)
    case = rasscf.Case(spec, rasscf.molecule_module())
    mol = case.mol
    mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged, f"{source}: the conventional SCF did not converge"
    method = mp.UMP2 if mol.spin else mp.MP2
    conventional = float(method(mf).run().e_corr)
    auxbasis = case.mf.with_df.auxbasis
    fitted = float(method(mf).density_fit(auxbasis=auxbasis).run().e_corr)
    return {
        "conventional": conventional,
        "fitted": fitted,
        "error": fitted - conventional,
    }


def subspace_blocks(nc: int, ras) -> list[slice]:
    """Each RAS subspace's slice of the orbitals, the active ones from
    `nc` on."""
    edges = nc + numpy.cumsum([0, *ras])
    return [slice(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:], strict=True)]


def off_within(f: numpy.ndarray, blocks: list[slice]) -> float:
    """f's largest element off the diagonal within any of `blocks`."""
    return max(
        float(numpy.abs(f[b, b] - numpy.diag(numpy.diag(f[b, b]))).max())
        for b in blocks
    )


def ras_ipea_frame(golden: str, out: pathlib.Path, name: str) -> dict:
    """The RAS golden `golden` turned within each subspace to diagonalize
    its root's f there, written as `name`; the record of the turn."""
    state = raspt2.read(raspt2.DATA, golden, [golden])[golden]
    nc, na, nmo = state["ncore"], state["nact"], state["h"].shape[0]
    nelec = tuple(state["nelecas"])
    blocks = subspace_blocks(nc, state["ras"])

    def f_of(h, b, ci):
        return oracle.fock(h, b, oracle.density(ci, nc, na, nmo, nelec))

    f = f_of(state["h"], state["b"], state["ci"])
    u = numpy.eye(nmo)
    for block in blocks:
        u[block, block] = numpy.linalg.eigh(f[block, block])[1]
    h = u.T @ state["h"] @ u
    b = numpy.einsum("Qpq,pr,qs->Qrs", state["b"], u, u, optimize=True)
    act = slice(nc, nc + na)
    ci = addons.transform_ci(state["ci"], nelec, u[act, act])
    space = rasci.RasSpace(
        na, nelec, state["ras"], state["max_holes"], state["max_electrons"]
    )
    outside = ci.reshape(-1).copy()
    outside[space.elements] = 0.0
    # A rotation within each subspace keeps the RAS space.
    assert numpy.abs(outside).max() < 1e-12, f"{golden}: the turned root leaves it"
    after = off_within(f_of(h, b, ci), blocks)
    assert after < DIAGONAL, f"{golden}: f_tu within a subspace {after}"
    directory = out / name
    directory.mkdir(parents=True, exist_ok=True)
    rows, cols = numpy.tril_indices(nmo)
    arrays = {
        "h1": h,
        "b_packed": b[:, rows, cols],
        "ci_ras": ci.reshape(-1)[space.elements],
    }
    for key, array in arrays.items():
        size = save(directory / f"{key}.npy", array)
        assert size <= LIMIT, f"{name}/{key}.npy: {size} bytes"
    manifest = json.loads((raspt2.DATA / raspt2.MANIFEST_FILE).read_text())
    return {
        "ipea": name,
        "of": f"caspt2/raspt2/{golden}",
        "e_ref": manifest["cases"][golden]["e_ref"],
        "f_tu_within_subspaces_off_diagonal_before": off_within(f, blocks),
        "f_tu_within_subspaces_off_diagonal_after": after,
    }


def ras_reference(name: str, out: pathlib.Path) -> dict:
    source, golden = RAS_REFERENCES[name]
    fit = ras_fit_error(source)
    assert abs(fit["error"]) < FIT_ERROR, f"{name}: the fit's error {fit}"
    record = {"molecule_of": source, "mp2_fit_error": fit}
    if golden:
        record["frames"] = ras_ipea_frame(golden, out, f"{name}_ipea")
    print(f"{name}: fit {fit}", flush=True)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=DATA, help="directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "provenance": oracle.provenance() | {"command": COMMAND},
        "basis": BASIS.removesuffix(".json"),
        "references": {name: reference(name, args.out) for name in REFERENCES},
        "ras_references": {
            name: ras_reference(name, args.out) for name in RAS_REFERENCES
        },
    }
    path = args.out / MANIFEST_FILE
    path.write_text(json.dumps(manifest, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
