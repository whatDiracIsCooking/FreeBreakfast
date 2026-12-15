#!/usr/bin/env python3
"""Write mcscf/gpu/tests/data/nevpt2/: the DF-NEVPT2 references the
`fb_mcscf::nevpt2` tests read, SC by PySCF and PC by block2.

The port of `cpp-final:tools/emit/nevpt2_reference.py` and
`cpp-final:tools/emit/nevpt2_golden.py`. The C++ tree's per-array goldens
were nevpt2-gpu-demo's, fitted over PySCF's library `<basis>-jkfit`; here
they are made in place, over this tree's own `data/basis` and
`data/aux_basis` JSON (`scf_reference.pyscf_basis`), the documents the
binary compiles in.

**The N2 cases** (`CASES`): N2 at 1.1 Å along z, its symmetry the
D2h subgroup (D∞h's pi pairs are 2D irreps, which a CAS(10,10) cuts), so a
degenerate pi pair is split by irrep, never arbitrarily: SC-NEVPT2
contracts per virtual pair, and an arbitrary split of a degenerate pair
moves Srs by up to 5e-6. Everything two-electron is fitted: the DF-RHF,
the DFCASCI over its orbitals (or over a DF-CASSCF's, polished by
`polish_symmetric`'s Newton steps to |g| < 1e-10), and
`dfnevpt2._ERIS`. The state is the root's, canonicalized as
`NEVPT.kernel` canonicalizes it (core and virtuals over its Fock, the
active space its natural orbitals, `cas_natorb=True`). Per case one
`<case>/<array>.npy` per array (the data README's table): the MO blocks of
B, the CI vector, its RDMs, h1eff's and the external integrals' blocks as
PySCF's class functions slice them, the orbital energies, PySCF's SC class
norms and energies and block2's PC class energies
(`pyblock2.icmr.icnevpt2_full.WickICNEVPT2`). One case of `CASES` is
stretched water's instead (`WATER_CASES`, C2v): the closed-shell
CAS(2,2) whose Srs and Sij are one-function classes.

**The open-shell cases** (`OPEN_CASES`, `nevpt2_open_shell.json`): the
water cation (`examples/water_cation.xyz`, a doublet) and methylene
(`casscf_gradient_reference.METHYLENE`, a triplet), each the lowest root of
the molecule's spin at M_S = S, `nelecas = (n_alpha, n_beta)`, over a
polished DF-CASSCF from the DF-ROHF (`casscf_gradient_reference.polish`'s
Newton steps to |g| < 1e-10), gated at a minimum (`coupled_minimum`: the
least eigenvalue of `casscf_reference.coupled`'s coupled orbital-CI
Hessian over its STABLE_CURVATURE, 1e-4, #3712; the orbital Hessian the
polish checks cannot see a saddle along a CI direction), a DFCASCI over
its orbitals, and from there
the N2 cases' arrays and gates. The C++ tree never ran an open shell, so
these are the only check the open-shell path has: the root's <S^2> is
S(S+1) to `SPIN`, and its spin-summed dm1, dm2 and dm3 are the M_S = S - 1
component's (both components the dense CI's) to `MS_RDMS`.

**The frozen-core document** (`nevpt2_df_frozen_core.json`):
`casscf_df.json`'s `h2o_ccpvdz` and `h2co_ccpvdz_sa2`, from the same
starts, polished, a multi-root DFCASCI over them with the dense singlets as
its roots, and per root SC and PC with the lowest n_f canonical core
orbitals frozen, n_f each variant's count or "auto" (PySCF's `chemcore`), 0
among them. PySCF's NEVPT has no frozen core, so SC is its eight class
functions with those orbitals sliced out of `dfnevpt2._ERIS`'s integrals
and orbital energies (h1eff still over the whole core); PC is block2's
`frozen=n_f` over the same integrals.

Gates, every one before anything is written:

- SC's total is the sum of its classes (1e-12) and NEVPT took its DF
  branch.
- SC and PC are invariant to an active-orbital rotation: each again with
  the active orbitals mixed by a fixed random rotation and the CI vector
  carried along (`rotated`), every class to `INVARIANCE`.
- block2's SC equals PySCF's per class, and PC's Sijrs (no active index)
  SC's, to `BLOCK2_SC`, so block2 saw the state SC was recorded on.
- N2: the written B blocks reproduce `dfnevpt2._ERIS`'s blocks to
  `B_AGREEMENT`, and PySCF's class functions over integrals built from the
  written B blocks alone (every other block NaN) give the kernel's class
  norms and energies to `ARRAY_AGREEMENT`; the CASCI vector's residual is
  under `RESIDUAL`; no two canonical core or virtual orbitals of one irrep
  are closer than `DEGENERATE`.
- Frozen core: the class functions at n_f = 0 equal PySCF's kernel, and
  frozen Sr and Srs (no core index) the all-electron ones, to
  `FROZEN_ZERO`; the polished CASSCF's energies `casscf_df.json`'s.

    OMP_NUM_THREADS=12 uv run --frozen --group tools python \\
        tools/emit/nevpt2_reference.py [--only <case>] [--out <dir>]

`--only` writes one case (an N2 or open-shell case's directory, or
`frozen_core` for the document); a subset goes to an `--out` other than the
reference, but for `--only open_shell`, every open-shell case and their
whole manifest. A rerun
agrees to threaded rounding, not byte for byte, and never hand-edited.
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys
import types
from importlib.metadata import version

import numpy
import pyscf
from pyblock2.icmr import eri_helper, icnevpt2_full, scnevpt2
from pyscf import ao2mo, fci, gto, lib, mcscf, mrpt, scf
from pyscf.data import elements
from pyscf.mcscf import mc1step
from pyscf.mcscf.df import _DFCAS
from pyscf.mrpt import dfnevpt2, nevpt2

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import casscf_gradient_reference  # noqa: E402
from casscf_gradient_reference import (  # noqa: E402
    CASES as CASSCF_CASES,
)
from casscf_gradient_reference import (  # noqa: E402
    METHYLENE,
    POLISH_CURVATURE,
    POLISH_GRAD,
    POLISH_STEPS,
    aux_basis,
    casscf,
    check_aux,
    check_recorded,
    dense_hamiltonian,
    derivatives,
    fitted_scf,
    minimum,
    molecule,
    optimize,
    polish,
    spin_roots,
)
from casscf_reference import STABLE_CURVATURE, coupled  # noqa: E402
from scf_reference import pyscf_basis  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data" / "nevpt2"
FROZEN_FILE = "nevpt2_df_frozen_core.json"
MANIFEST_FILE = "nevpt2_cases.json"
OPEN_FILE = "nevpt2_open_shell.json"
COMMAND = (
    "OMP_NUM_THREADS=12 uv run --frozen --group tools python "
    "tools/emit/nevpt2_reference.py"
)

# N2 at 1.1 Angstrom along z.
NITROGEN = [("N", (0.0, 0.0, 0.0)), ("N", (0.0, 0.0, 1.1))]
# The C++ tree's five per-array cases: basis and aux files (under
# data/basis), CAS (electrons, orbitals), whether the orbitals are a
# polished DF-CASSCF's (else the DF-RHF's), and whether dm3, f3ca and f3ac
# are written (n_act^6 doubles: 8 MB each at CAS(10,10), over the 3 MB
# per-file limit, so up to CAS(8,8) only).
CASES = {
    "n2_ccpvdz_cas44_df": ("cc-pVDZ", (4, 4), False, True),
    "n2_ccpvdz_cas44_casscf_df": ("cc-pVDZ", (4, 4), True, True),
    "n2_ccpvdz_cas88_df": ("cc-pVDZ", (8, 8), False, True),
    "n2_ccpvdz_cas1010_df": ("cc-pVDZ", (10, 10), False, False),
    "n2_ccpvtz_cas1010_df": ("cc-pVTZ", (10, 10), False, False),
    "h2o_stretched_ccpvdz_cas22_df": ("cc-pVDZ", (2, 2), False, True),
}
# The closed-shell CAS(2,2), whose Srs and Sij are one-function classes, is
# water's: N2's CAS(2,2) over the DF-RHF takes one orbital of each
# degenerate pi pair, the HOMO's irrep (B2u or B3u) a rounding's choice.
# scf_reference's WATER with both O-H bonds stretched 1.5 times (C2v, bohr),
# its frontier 3a1 and 4a1 (natural occupations 1.955 and 0.045): at the
# equilibrium the CAS(2,2) is 1b1 and 4a1 at 2e-4 holes, and its Si energy,
# 7e-8 hartree, under the tests' 1e-7 bar.
WATER_STRETCHED = [
    ("O", (0.0, 0.0, 0.2216)),
    ("H", (0.0, 2.14635, -1.44085)),
    ("H", (0.0, -2.14635, -1.44085)),
]
WATER_CASES = {"h2o_stretched_ccpvdz_cas22_df"}
# The open-shell cases: the molecule (an examples/ XYZ file, Angstrom, or
# bohr atoms), its charge and 2S, the basis and aux files (under
# data/basis) and the CAS (electrons, orbitals), its core the ROHF's doubly
# occupied orbitals below it. Each writes dm3, f3ca and f3ac. Methylene's
# CAS(4,4) over the ROHF's frontier polishes to a saddle (a negative orbital
# Hessian eigenvalue); its CAS(6,5), the core C 1s alone, to a minimum.
OPEN_CASES = {
    "h2o_cation_ccpvdz_cas54": {
        "xyz": "water_cation.xyz",
        "charge": 1,
        "spin": 1,
        "basis": "cc-pVDZ",
        "cas": (5, 4),
    },
    "ch2_triplet_ccpvdz_cas65": {
        "atoms": METHYLENE,
        "charge": 0,
        "spin": 2,
        "basis": "cc-pVDZ",
        "cas": (6, 5),
    },
}
# The frozen-core cases: casscf_gradient_reference's case (casscf_df.json's
# start) -> the frozen_core values recorded, as the [nevpt2] key spells
# them. H2O freezes its O 1s by "auto"; H2CO its C and O 1s, and by count 1
# only the O 1s, the lowest.
FROZEN_CASES = {"h2o_ccpvdz": [0, "auto"], "h2co_ccpvdz_sa2": [0, "auto", 1]}

# PySCF's SC-NEVPT2 classes, in the order kernel sums them, with the change
# in the number of active electrons each perturber carries.
CLASSES = {
    "Sr": "(-1)'",
    "Si": "(+1)'",
    "Sijrs": "(0)",
    "Sijr": "(+1)",
    "Srsi": "(-1)",
    "Srs": "(-2)",
    "Sij": "(+2)",
    "Sir": "(0)'",
}
# block2's sub-space keys, as PySCF names the classes.
B2_TO_CLASS = {
    "r": "Sr",
    "i": "Si",
    "ijrs": "Sijrs",
    "ijr": "Sijr",
    "rsi": "Srsi",
    "rs": "Srs",
    "ij": "Sij",
    "ir": "Sir",
}

# The active rotation the invariance gates apply (rotated), by its seed.
ROTATION_SEED = 3271
# Hartree, per class. The active rotation moves each class's metric and
# Dyall matrix by one congruence, so SC and PC are invariant to rounding
# over the class sums.
INVARIANCE = 1e-10
# block2 builds Sr and Si from the dense 4-RDM where PySCF contracts it into
# f3ca and f3ac first: the same sums in another order.
BLOCK2_SC = 1e-10
# The written B blocks against dfnevpt2's integrals (one contraction over
# the fitting set in another order), and the class functions over the
# written blocks against the kernel's.
B_AGREEMENT = 1e-12
ARRAY_AGREEMENT = 1e-12
# |H c - E c| of the CASCI vector: NEVPT2 is first order in the CI error.
RESIDUAL = 1e-9
# Davidson restarts refine() allows.
RESTARTS = 5
# Two canonical core or virtual orbital energies of one irrep closer than
# this (hartree) refuse emission: their split is arbitrary, and SC-NEVPT2
# depends on it.
DEGENERATE = 1e-6
# The frozen class functions at n_f = 0 against PySCF's kernel, and frozen
# Sr and Srs against the all-electron ones: the same einsums, sliced.
FROZEN_ZERO = 1e-12
# The multi-root CASCI over the polished orbitals: its Davidson against the
# dense singlets (overlap) and the polish's root energies.
SAME_STATE = 1e-8
CASCI_AGREEMENT = 1e-10

# Each root's <S^2> against S(S+1) (the issue's bar), and its spin-summed
# RDMs at M_S = S against the M_S = S - 1 component's: both dense
# eigenvectors of one H, the RDMs equal by the Wigner-Eckart theorem, so
# the miss is the eigensolver's rounding.
SPIN = 1e-8
MS_RDMS = 1e-10

# The arrays every N2 case writes (the data README's table), and the three
# only CASES' last flag writes.
ARRAYS = (
    "ci", "dm1", "dm2", "h1e", "h2e", "e_core", "e_virt",
    "h1e_v_Sr", "h1e_v_Si", "h1e_v_Sir",
    "h2e_v_Sr", "h2e_v_Si", "cvcv", "h2e_v_Sijr", "h2e_v_Srsi", "h2e_v_Srs",
    "h2e_v_Sij", "h2e_v1_Sir", "h2e_v2_Sir",
    "B_aa", "B_ca", "B_va", "B_cv",
    "class_norms", "class_energies", "e_nevpt2_total",
    "pc_class_energies", "e_pc_total",
)  # fmt: skip
RDM3 = ("dm3", "f3ca", "f3ac")
# check-added-large-files' --maxkb in .pre-commit-config.yaml.
LIMIT = 3072 * 1024


class Recorder:
    """Wraps nevpt2's class functions and dfnevpt2._ERIS, which
    NEVPT.kernel looks up at call time, so a kernel's per-class
    (norm, energy) are kept and its use of the DF integrals is seen."""

    def __init__(self):
        self.classes: dict[str, tuple[float, float]] = {}
        self.df_eris = 0
        self.saved = {name: getattr(nevpt2, name) for name in CLASSES}
        self.saved_eris = dfnevpt2._ERIS

    def __enter__(self):
        for name, function in self.saved.items():
            setattr(nevpt2, name, self.wrap(name, function))
        saved_eris = self.saved_eris

        def eris(*args, **kwargs):
            self.df_eris += 1
            return saved_eris(*args, **kwargs)

        dfnevpt2._ERIS = eris
        return self

    def __exit__(self, *exc):
        for name, function in self.saved.items():
            setattr(nevpt2, name, function)
        dfnevpt2._ERIS = self.saved_eris

    def wrap(self, name, function):
        def recorded(*args, **kwargs):
            norm, energy = function(*args, **kwargs)
            self.classes[name] = (float(norm), float(energy))
            return norm, energy

        return recorded


def canonical(casci, ci, natorb: bool):
    """One root's (orbitals, CI vector, orbital energies): core and
    virtuals canonicalized over the root's own Fock, the active space
    rotated to its natural orbitals or left as it is."""
    mo, ci, mo_energy = casci.canonicalize(
        casci.mo_coeff, ci=ci, cas_natorb=natorb, verbose=0
    )
    return mo, numpy.ascontiguousarray(ci), mo_energy


def rotated(casci, state):
    """`state` with its active orbitals mixed by a fixed random rotation u
    (new = old u) and its CI vector carried along (`transform_ci`): the
    same wave function, the active space no longer natural nor
    symmetry-adapted."""
    mo, ci, mo_energy = state
    ncore, ncas = casci.ncore, casci.ncas
    rng = numpy.random.default_rng(ROTATION_SEED)
    q, r = numpy.linalg.qr(rng.standard_normal((ncas, ncas)))
    u = q * numpy.sign(numpy.diag(r))
    mo = numpy.array(mo)
    mo[:, ncore : ncore + ncas] = mo[:, ncore : ncore + ncas] @ u
    ci = fci.addons.transform_ci(ci, casci.nelecas, u)
    return mo, numpy.ascontiguousarray(ci), mo_energy


def refuse_degenerate(name: str, casci, state) -> None:
    """No two canonical core or virtual orbitals of one irrep within
    DEGENERATE: their split would be arbitrary."""
    mo, _, mo_energy = state
    orbsym = numpy.asarray(getattr(mo, "orbsym", numpy.zeros(mo.shape[1], int)))
    nocc = casci.ncore + casci.ncas
    for space in (slice(0, casci.ncore), slice(nocc, None)):
        for irrep in set(orbsym[space]):
            energies = numpy.sort(mo_energy[space][orbsym[space] == irrep])
            if energies.size > 1:
                gap = numpy.diff(energies).min()
                assert gap >= DEGENERATE, f"{name}: a degenerate pair, {gap:.1e}"


def nevpt(casci, ci, root: int, state) -> tuple[float, dict]:
    """PySCF's SC-NEVPT2 of one root on `state` (canonical's), its
    canonicalization skipped: the total and {class: (norm, energy)}."""
    mo, root_ci, mo_energy = state
    casci.ci = copy.deepcopy(ci)
    pt = mrpt.NEVPT(casci, root=root)
    pt.verbose = 0
    pt.mo_coeff, pt.mo_energy = mo, mo_energy
    if casci.fcisolver.nroots == 1:
        pt.ci = root_ci
    else:
        pt.ci[root] = root_ci
    pt.canonicalized = True
    with Recorder() as recorder:
        total = float(pt.kernel())
    assert recorder.df_eris == 1, "NEVPT did not take its DF branch"
    assert set(recorder.classes) == set(CLASSES), sorted(recorder.classes)
    parts = sum(energy for _, energy in recorder.classes.values())
    assert abs(parts - total) < 1e-12, f"the classes sum to {parts}, not {total}"
    return total, recorder.classes


def df_eris(casci, state) -> dict:
    """dfnevpt2._ERIS on `state`'s orbitals, reshaped to four indices."""
    mo = state[0]
    mc = copy.copy(casci)
    mc.mo_coeff, mc.mo_energy = mo, state[2]
    e = dfnevpt2._ERIS(mc, mo, casci.with_df)
    ncore, ncas = casci.ncore, casci.ncas
    nmo = mo.shape[1]
    nvir = nmo - ncore - ncas
    return {
        "ppaa": numpy.asarray(e["ppaa"]).reshape(nmo, nmo, ncas, ncas),
        "papa": numpy.asarray(e["papa"]).reshape(nmo, ncas, nmo, ncas),
        "pacv": numpy.asarray(e["pacv"]).reshape(nmo, ncas, ncore, nvir),
        "cvcv": numpy.asarray(e["cvcv"]).reshape(ncore, nvir, ncore, nvir),
        "h1eff": numpy.asarray(e["h1eff"]),
    }


def rdms(ci, eris: dict, ncore: int, ncas: int, nelecas) -> dict:
    """dm1, dm2, dm3 (raw `make_dm123`), f3ca and f3ac of ci, as
    NEVPT.kernel builds them."""
    dm1, dm2, dm3 = fci.rdm.make_dm123("FCI3pdm_kern_sf", ci, ci, ncas, nelecas)
    link = tuple(fci.cistring.gen_linkstr_index(range(ncas), n) for n in nelecas)
    aaaa = numpy.ascontiguousarray(eris["ppaa"][ncore:, ncore:][:ncas, :ncas])
    return {
        "1": dm1,
        "2": dm2,
        "3": dm3,
        "4": None,
        "f3ca": nevpt2._contract4pdm(
            "NEVPTkern_cedf_aedf", aaaa, ci, ncas, nelecas, link
        ),
        "f3ac": nevpt2._contract4pdm(
            "NEVPTkern_aedf_ecdf", aaaa, ci, ncas, nelecas, link
        ),
    }


def sc_classes(casci, state, eris: dict, nfrozen: int = 0) -> dict:
    """PySCF's eight SC class functions on one root's `state` over `eris`
    (df_eris's layout), its lowest `nfrozen` orbitals sliced out of every
    integral and of the orbital energies (h1eff still over the whole core).
    {class: (norm, energy)}."""
    mo, ci, mo_energy = state
    ncore, ncas, nelecas = casci.ncore, casci.ncas, casci.nelecas
    f = nfrozen
    nvir = mo.shape[1] - ncore - ncas
    sliced = {
        "ppaa": numpy.ascontiguousarray(eris["ppaa"][f:, f:]),
        "papa": numpy.ascontiguousarray(eris["papa"][f:, :, f:]),
        "pacv": numpy.ascontiguousarray(eris["pacv"][f:, :, f:]),
        "cvcv": numpy.ascontiguousarray(eris["cvcv"][f:, :, f:]).reshape(
            (ncore - f) * nvir, (ncore - f) * nvir
        ),
        "h1eff": eris["h1eff"][f:, f:],
    }
    pt = types.SimpleNamespace(
        ncore=ncore - f,
        ncas=ncas,
        nelecas=nelecas,
        mo_coeff=mo[:, f:],
        mo_energy=mo_energy[f:],
        fcisolver=casci.fcisolver,
        mol=casci.mol,
        verbose=0,
    )
    dms = rdms(ci, sliced, ncore - f, ncas, nelecas)
    out = {
        "Sr": nevpt2.Sr(pt, ci, dms, sliced),
        "Si": nevpt2.Si(pt, ci, dms, sliced),
        "Sijrs": nevpt2.Sijrs(pt, sliced),
        "Sijr": nevpt2.Sijr(pt, dms, sliced),
        "Srsi": nevpt2.Srsi(pt, dms, sliced),
        "Srs": nevpt2.Srs(pt, dms, sliced),
        "Sij": nevpt2.Sij(pt, dms, sliced),
        "Sir": nevpt2.Sir(pt, dms, sliced),
    }
    return {key: (float(norm), float(energy)) for key, (norm, energy) in out.items()}


def block2(casci, state, eris: dict, kernel: str, frozen: int = 0) -> dict:
    """block2's SC (`kernel="sc"`) or PC (`"pc"`) per class on one root's
    `state`, `canonicalized` so block2 takes the orbitals and energies it is
    handed, over `eris` (df_eris's) injected in place of block2's own exact
    transform (`kernel(eris=...)` raises in 0.5.4: its `teris` timer is
    bound only on the build path). With `frozen`, its lowest orbitals
    sliced out as `init_eris(frozen=)` slices them, and handed to the
    solver, which slices its orbital energies."""
    mo, ci, mo_energy = state
    mc = copy.copy(casci)
    mc.mo_coeff, mc.ci, mc.mo_energy = mo, ci, mo_energy
    f = frozen
    b2 = eri_helper._ChemistsERIs()
    b2.ncore, b2.ncas, b2.nocc = mc.ncore - f, mc.ncas, mc.ncore - f + mc.ncas
    b2.h1eff = eris["h1eff"][f:, f:]
    b2.known = ["ppaa", "papa", "pacv", "cvcv"]
    b2.ppaa = eris["ppaa"][f:, f:]
    b2.papa = eris["papa"][f:, :, f:]
    b2.pacv = eris["pacv"][f:, :, f:]
    b2.cvcv = eris["cvcv"][f:, :, f:]
    init_eris = eri_helper.init_eris
    eri_helper.init_eris = lambda *args, **kwargs: b2
    try:
        cls = {"sc": scnevpt2.WickSCNEVPT2, "pc": icnevpt2_full.WickICNEVPT2}[kernel]
        ic = cls(mc, frozen=f)
        ic.verbose = 0
        ic.canonicalized = True
        ic.kernel()
    finally:
        eri_helper.init_eris = init_eris
    return {B2_TO_CLASS[k]: float(v) for k, v in ic.sub_eners.items()}


def gated_root(name: str, casci, ci, root: int, root_ci) -> dict:
    """One root's SC (PySCF) and PC (block2) on its natural-orbital state,
    with the invariance and block2 gates; the state, its integrals, the
    classes and PC, and the gates' misses."""
    state = canonical(casci, root_ci, natorb=True)
    other_state = rotated(casci, state)
    refuse_degenerate(name, casci, state)
    total, classes = nevpt(casci, ci, root, state)
    other_total, other = nevpt(casci, ci, root, other_state)
    sc_miss = max(
        [abs(other_total - total)]
        + [abs(other[k][i] - classes[k][i]) for k in CLASSES for i in range(2)]
    )
    assert sc_miss < INVARIANCE, f"{name} root {root}: SC cas_natorb {sc_miss}"

    eris = df_eris(casci, state)
    b2_sc = block2(casci, state, eris, "sc")
    b2_miss = max(abs(b2_sc[k] - classes[k][1]) for k in CLASSES)
    assert b2_miss < BLOCK2_SC, f"{name} root {root}: block2 SC off by {b2_miss}"
    pc = block2(casci, state, eris, "pc")
    assert abs(pc["Sijrs"] - b2_sc["Sijrs"]) < BLOCK2_SC, f"{name}: PC Sijrs"
    pc_other = block2(casci, other_state, df_eris(casci, other_state), "pc")
    pc_miss = max(abs(pc_other[k] - pc[k]) for k in CLASSES)
    assert pc_miss < INVARIANCE, f"{name} root {root}: PC cas_natorb {pc_miss}"
    print(
        f"{name} root {root}: SC {total:.10f}, PC {sum(pc.values()):.10f}; "
        f"invariance SC {sc_miss:.1e} PC {pc_miss:.1e}, block2 SC {b2_miss:.1e}"
    )
    return {
        "state": state,
        "eris": eris,
        "total": total,
        "classes": classes,
        "pc": pc,
        "misses": {"sc_invariance": sc_miss, "pc_invariance": pc_miss},
        "block2_sc": b2_miss,
    }


def b_blocks(casci, mo) -> numpy.ndarray:
    """The MO three-index blocks of the fit, (pq|rs) = sum_L B[L,p,q]
    B[L,r,s], over every orbital: (L, nmo, nmo)."""
    cderi = numpy.vstack(list(casci.with_df.loop()))
    b_ao = lib.unpack_tril(cderi)
    return numpy.einsum("Lij,ip,jq->Lpq", b_ao, mo, mo, optimize=True)


def written_eris(b: numpy.ndarray, h1eff, ncore: int, ncas: int) -> dict:
    """df_eris's layout built from the written B blocks (aa, ca, va, cv)
    alone: a block needing any other pair (cc, vv) is NaN, so a class
    function reading one fails the gate."""
    nocc = ncore + ncas
    nmo = b.shape[1]
    kept = numpy.full((nmo, nmo), False)
    c, a, v = slice(0, ncore), slice(ncore, nocc), slice(nocc, nmo)
    for x, y in ((a, a), (c, a), (v, a), (c, v)):
        kept[x, y] = kept[y, x] = True
    masked = numpy.where(kept[None], b, numpy.nan)
    ppaa = numpy.einsum("Lpq,Lrs->pqrs", masked, masked[:, a, a])
    papa = numpy.einsum("Lpr,Lqs->prqs", masked[:, :, a], masked[:, :, a])
    pacv = numpy.einsum("Lpr,Lcv->prcv", masked[:, :, a], masked[:, c, v])
    cvcv = numpy.einsum("Lcv,Ldw->cvdw", masked[:, c, v], masked[:, c, v])
    return {"ppaa": ppaa, "papa": papa, "pacv": pacv, "cvcv": cvcv, "h1eff": h1eff}


def arrays(casci, root: dict, b: numpy.ndarray, with_rdm3: bool) -> dict:
    """The case's arrays (the data README's table), each block exactly the
    slice and transpose PySCF's class function takes from its eris."""
    mo, ci, mo_energy = root["state"]
    ncore, ncas = casci.ncore, casci.ncas
    nocc = ncore + ncas
    c, a, v = slice(0, ncore), slice(ncore, nocc), slice(nocc, None)
    e = written_eris(b, root["eris"]["h1eff"], ncore, ncas)
    ppaa, papa, pacv, h1eff = e["ppaa"], e["papa"], e["pacv"], e["h1eff"]
    dms = rdms(ci, e, ncore, ncas, casci.nelecas)
    h2e_v_sr = ppaa[v, a].transpose(0, 2, 1, 3)
    out = {
        "ci": ci,
        "dm1": dms["1"],
        "dm2": dms["2"],
        "h1e": h1eff[a, a],
        "h2e": ppaa[a, a].transpose(0, 2, 1, 3),
        "e_core": mo_energy[c],
        "e_virt": mo_energy[v],
        "h1e_v_Sr": h1eff[v, a] - numpy.einsum("mbbn->mn", h2e_v_sr),
        "h1e_v_Si": h1eff[a, c],
        "h1e_v_Sir": h1eff[v, c],
        "h2e_v_Sr": h2e_v_sr,
        "h2e_v_Si": ppaa[a, c].transpose(0, 2, 1, 3),
        "cvcv": e["cvcv"],
        "h2e_v_Sijr": pacv[c].transpose(3, 1, 2, 0),
        "h2e_v_Srsi": pacv[v].transpose(3, 0, 2, 1),
        "h2e_v_Srs": papa[v, :, v].transpose(0, 2, 1, 3),
        "h2e_v_Sij": papa[c, :, c].transpose(1, 3, 0, 2),
        "h2e_v1_Sir": ppaa[v, c].transpose(0, 2, 1, 3),
        "h2e_v2_Sir": papa[v, :, c].transpose(0, 3, 1, 2),
        "B_aa": b[:, a, a],
        "B_ca": b[:, c, a],
        "B_va": b[:, v, a],
        "B_cv": b[:, c, v],
        "class_norms": numpy.array([root["classes"][k][0] for k in CLASSES]),
        "class_energies": numpy.array([root["classes"][k][1] for k in CLASSES]),
        "e_nevpt2_total": numpy.array([root["total"]]),
        "pc_class_energies": numpy.array([root["pc"][k] for k in CLASSES]),
        "e_pc_total": numpy.array([sum(root["pc"][k] for k in CLASSES)]),
    }
    for key, value in out.items():
        assert numpy.isfinite(value).all(), f"{key} reads an unwritten block"
    if with_rdm3:
        out |= {"dm3": dms["3"], "f3ca": dms["f3ca"], "f3ac": dms["f3ac"]}
    return out


def refine(casci) -> float:
    """Restart the CASCI's Davidson from its own vector until |H c - E c|
    is under RESIDUAL (its trial space goes linearly dependent first, near
    1e-6, at PySCF's default lindep); the residual reached."""
    h1, e_core = casci.get_h1eff()
    h2e = casci.get_h2eff()
    ncas, nelec = casci.ncas, casci.nelecas
    h2 = fci.direct_spin1.absorb_h1e(h1, h2e, ncas, nelec, 0.5)
    for restart in range(RESTARTS + 1):
        sigma = fci.direct_spin1.contract_2e(h2, casci.ci, ncas, nelec)
        e = numpy.vdot(casci.ci, sigma)
        residual = float(numpy.linalg.norm(sigma - e * casci.ci))
        if residual < RESIDUAL or restart == RESTARTS:
            break
        e, casci.ci = casci.fcisolver.kernel(h1, h2e, ncas, nelec, ci0=casci.ci)
        casci.e_tot = e + e_core
    return residual


def polish_symmetric(name: str, mc, mo):
    """casscf_gradient_reference.polish's Newton steps over the symmetric
    CASSCF's allowed rotations, its irreps re-tagged on each step's
    orbitals (a product drops them, and mc1step_symm reads them)."""
    orbsym = mo.orbsym
    for _ in range(POLISH_STEPS):
        mo = lib.tag_array(mo, orbsym=orbsym)
        _, _, _, g, hessian = derivatives(mc, mo, [1.0])
        if numpy.linalg.norm(g) < POLISH_GRAD:
            break
        mo = mo @ mc1step.expmat(mc.unpack_uniq_var(-numpy.linalg.solve(hessian, g)))
    else:
        raise AssertionError(f"{name}: the polish did not reach |g| {POLISH_GRAD}")
    curvature = numpy.linalg.eigvalsh(hessian)[0]
    assert curvature > POLISH_CURVATURE, f"{name}: H's least eigenvalue {curvature}"
    return mo


def coupled_minimum(name: str, mc, mo) -> float:
    """The least eigenvalue of the coupled orbital-CI Hessian at the
    polished mo (`casscf_reference.coupled`, the CI the lowest roots of
    spin S re-solved densely), over STABLE_CURVATURE or the case refuses:
    `polish`'s orbital Hessian alone cannot see a saddle along a CI
    direction, at which PySCF's (SA-)CASSCF can stop on an open shell
    (NH2's SA2, #3288)."""
    _, h, _ = coupled(casscf_gradient_reference, mc, mo)
    least = float(numpy.linalg.eigvalsh(h)[0])
    print(f"{name}: the coupled Hessian's least eigenvalue {least:.2e}", flush=True)
    assert least > STABLE_CURVATURE, f"{name}: a saddle, the coupled least {least}"
    return least


def spin_gate(name: str, casci, mo, vectors: list) -> dict:
    """`vectors`, the lowest roots of the molecule's spin S at M_S = S over
    mo: each one's <S^2> against S(S+1) to SPIN, and the spin-summed dm1,
    dm2 and dm3 of the dense M_S = S roots (`spin_roots`', the same states)
    against the dense M_S = S - 1 component's to MS_RDMS. The two misses."""
    ncas, nelec = casci.ncas, tuple(casci.nelecas)
    two_s = nelec[0] - nelec[1]
    assert two_s > 0, f"{name}: not an open shell at M_S = S"
    want = two_s * (two_s + 2) / 4
    s2 = max(abs(fci.spin_op.spin_square0(v, ncas, nelec)[0] - want) for v in vectors)
    assert s2 < SPIN, f"{name}: <S^2> off S(S+1) by {s2}"
    energies, high, _ = spin_roots(casci, mo, len(vectors))
    for root, (old, new) in enumerate(zip(vectors, high, strict=True)):
        overlap = abs(numpy.vdot(old, new))
        assert overlap > 1 - SAME_STATE, f"{name} root {root}: overlap {overlap}"

    lowered = (nelec[0] - 1, nelec[1] + 1)
    h1, e_core = casci.get_h1eff(mo)
    eri = ao2mo.restore(1, casci.get_h2eff(mo), ncas)
    h2e = fci.direct_spin1.absorb_h1e(h1, eri, ncas, lowered, 0.5)
    values, dense = numpy.linalg.eigh(dense_hamiltonian(h2e, ncas, lowered))
    na = fci.cistring.num_strings(ncas, lowered[0])
    low = []
    for value, vector in zip(values, dense.T, strict=True):
        vector = vector.reshape(na, -1)
        if abs(fci.spin_op.spin_square0(vector, ncas, lowered)[0] - want) < SPIN:
            low.append((value + e_core, vector))
    assert len(low) >= len(vectors), f"{name}: too few M_S = S - 1 roots"
    rdms_miss = 0.0
    for root, (energy, vector) in enumerate(low[: len(vectors)]):
        gap = abs(energy - energies[root])
        assert gap < CASCI_AGREEMENT, f"{name} root {root}: M_S moved E by {gap}"
        one = fci.rdm.make_dm123("FCI3pdm_kern_sf", high[root], high[root], ncas, nelec)
        other = fci.rdm.make_dm123("FCI3pdm_kern_sf", vector, vector, ncas, lowered)
        for x, y in zip(one, other, strict=True):
            rdms_miss = max(rdms_miss, float(numpy.abs(x - y).max()))
    assert rdms_miss < MS_RDMS, f"{name}: the RDMs depend on M_S by {rdms_miss}"
    return {"s2": float(s2), "ms_rdms": rdms_miss}


def solved(name: str, casci, mol, auxbasis, with_rdm3: bool) -> tuple[dict, dict]:
    """The DFCASCI `casci`'s root 0, refined, its gates and arrays: the
    arrays, and the record's space, energies and checks."""
    ncas = casci.ncas
    check_aux(name, casci, mol, auxbasis)
    residual = refine(casci)
    assert residual < RESIDUAL, f"{name}: the CASCI's residual {residual}"

    root = gated_root(name, casci, casci.ci, 0, casci.ci)
    mo_state = root["state"][0]
    b = b_blocks(casci, mo_state)
    rebuilt = written_eris(b, root["eris"]["h1eff"], casci.ncore, ncas)
    b_miss = 0.0
    for key in ("ppaa", "papa", "pacv", "cvcv"):
        finite = numpy.isfinite(rebuilt[key])
        b_miss = max(
            b_miss, numpy.abs(rebuilt[key][finite] - root["eris"][key][finite]).max()
        )
    assert b_miss < B_AGREEMENT, f"{name}: B off dfnevpt2's integrals by {b_miss}"
    from_arrays = sc_classes(casci, root["state"], rebuilt)
    array_miss = max(
        abs(from_arrays[k][i] - root["classes"][k][i])
        for k in CLASSES
        for i in range(2)
    )
    assert array_miss < ARRAY_AGREEMENT, f"{name}: written arrays off {array_miss}"

    out = arrays(casci, root, b, with_rdm3)
    space = {
        "ncore": casci.ncore,
        "ncas": ncas,
        "nelecas": list(casci.nelecas),
        "nvirt": mo_state.shape[1] - casci.ncore - ncas,
        "naux": int(b.shape[0]),
    }
    answers = {
        "e_casci": float(casci.e_tot),
        "e_sc": root["total"],
        "e_pc": float(out["e_pc_total"][0]),
        "rdm3": with_rdm3,
    }
    checks = {
        **root["misses"],
        "block2_sc": root["block2_sc"],
        "b_blocks": float(b_miss),
        "classes_from_arrays": float(array_miss),
        "residual": residual,
    }
    return out, {"space": space, "answers": answers, "checks": checks}


def fitted_casci(name: str, mf, ncas: int, nelecas, mo):
    """The DFCASCI over mf's fit and mo, at the generator's tolerances."""
    casci = mcscf.CASCI(mf, ncas, nelecas)
    assert isinstance(casci, _DFCAS), f"{name}: the CASCI is not fitted"
    assert casci.with_df is casci._scf.with_df, f"{name}: two fitting objects"
    casci.fcisolver.conv_tol = 1e-15
    casci.fcisolver.conv_tol_residual = RESIDUAL / 10
    casci.fcisolver.lindep = 1e-18
    casci.verbose = 0
    casci.kernel(mo)
    return casci


def n2_case(name: str) -> tuple[dict, dict]:
    """One case (N2's, or water's in WATER_CASES): its arrays and its
    manifest record."""
    basis, (nelecas, ncas), polished, with_rdm3 = CASES[name]
    atoms, unit, group = (
        (WATER_STRETCHED, "Bohr", "C2v")
        if name in WATER_CASES
        else (NITROGEN, "Angstrom", "D2h")
    )
    symbols = {s for s, _ in atoms}
    mol = gto.M(
        atom=[[s, c] for s, c in atoms],
        unit=unit,
        basis=pyscf_basis(f"{basis}.json", symbols),
        symmetry=group,
        cart=False,
        verbose=0,
    )
    aux_file = f"../aux_basis/{basis}-JKFIT.json"
    auxbasis = pyscf_basis(aux_file, symbols)
    mf = scf.RHF(mol).density_fit(auxbasis=auxbasis)
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged, f"{name}: the DF-RHF did not converge"
    mo = mf.mo_coeff
    grad = None
    if polished:
        # Over the DF-RHF itself (its symmetry class, its with_df).
        mc = casscf(mf, ncas, nelecas, [1.0])
        assert mc.with_df is mf.with_df, f"{name}: two fitting objects"
        optimize(mc, mc.kernel, mo)
        assert mc.converged, f"{name}: mc1step did not converge"
        mo = polish_symmetric(name, mc, mc.mo_coeff)
        grad = f"|g| < {POLISH_GRAD}"

    casci = fitted_casci(name, mf, ncas, nelecas, mo)
    out, parts = solved(name, casci, mol, auxbasis, with_rdm3)
    record = {
        "basis": basis,
        "aux_basis": f"{basis}-JKFIT",
        "orbitals": "DF-CASSCF" if polished else "DF-RHF",
        "polish": grad,
        **parts["space"],
        "e_rhf": float(mf.e_tot) if not polished else None,
        **parts["answers"],
        "checks": parts["checks"],
    }
    if name in WATER_CASES:
        record["geometry_bohr"] = [[s, list(c)] for s, c in atoms]
    return out, record


def open_molecule(case: dict) -> gto.Mole:
    """An open-shell case's molecule, no symmetry."""
    if "xyz" in case:
        lines = (ROOT / "examples" / case["xyz"]).read_text().splitlines()
        atoms = [(f[0], tuple(map(float, f[1:4]))) for f in map(str.split, lines[2:])]
        unit = "Angstrom"
    else:
        atoms, unit = case["atoms"], "Bohr"
    symbols = {symbol for symbol, _ in atoms}
    return gto.M(
        atom=[[s, c] for s, c in atoms],
        unit=unit,
        basis=pyscf_basis(f"{case['basis']}.json", symbols),
        charge=case["charge"],
        spin=case["spin"],
        cart=False,
        verbose=0,
    )


def open_case(name: str) -> tuple[dict, dict]:
    """One open-shell case: its arrays and its manifest record."""
    case = OPEN_CASES[name]
    nelecas, ncas = case["cas"]
    mol = open_molecule(case)
    symbols = {mol.atom_symbol(i) for i in range(mol.natm)}
    auxbasis = pyscf_basis(f"../aux_basis/{case['basis']}-JKFIT.json", symbols)
    mf = scf.ROHF(mol).density_fit(auxbasis=auxbasis)
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 200
    mf.verbose = 0
    mf.kernel()
    assert mf.converged, f"{name}: the DF-ROHF did not converge"
    mc = casscf(fitted_scf(mol, auxbasis, mf.mo_coeff), ncas, nelecas, [1.0], auxbasis)
    optimize(mc, mc.kernel, mf.mo_coeff)
    assert mc.converged, f"{name}: mc1step did not converge"
    mo = polish(name, mc, mc.mo_coeff, [1.0])
    coupled_minimum(name, mc, mo)

    casci = fitted_casci(name, fitted_scf(mol, auxbasis, mo), ncas, nelecas, mo)
    out, parts = solved(name, casci, mol, auxbasis, True)
    spin = spin_gate(name, casci, casci.mo_coeff, [casci.ci])
    record = {
        "molecule": case.get("xyz", "casscf_gradient_reference.METHYLENE"),
        "charge": case["charge"],
        "spin": case["spin"],
        "basis": case["basis"],
        "aux_basis": f"{case['basis']}-JKFIT",
        "orbitals": "DF-CASSCF",
        "polish": f"|g| < {POLISH_GRAD}",
        **parts["space"],
        "e_rohf": float(mf.e_tot),
        **parts["answers"],
        "checks": parts["checks"] | spin,
    }
    return out, record


def frozen_count(mol, key) -> int:
    """The orbitals a frozen_core value freezes: a count, or "auto",
    PySCF's chemical core of the molecule."""
    return int(elements.chemcore(mol)) if key == "auto" else int(key)


def frozen_case(case: dict, keys: list) -> tuple[dict, dict]:
    """One frozen-core case's record and its gates' largest misses."""
    name = case["name"]
    weights = case.get("weights", [1.0])
    nelecas, ncas = case["cas"]
    mol = molecule(case)
    auxbasis, provenance = aux_basis(case, mol)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 200
    mf.verbose = 0
    mf.kernel()
    assert mf.converged, f"{name}: RHF did not converge"
    start = mf.mo_coeff
    if "active" in case:
        start = casscf(mf, ncas, nelecas, [1.0]).sort_mo(case["active"], base=0)
    (mc, polished), _ = minimum(case, mol, auxbasis, start)
    check_aux(name, mc, mol, auxbasis)
    check_recorded(case, polished)

    # A multi-root DFCASCI over the polished orbitals, its roots the dense
    # singlets (PySCF's spin-penalised Davidson stalls short of them).
    casci = mcscf.CASCI(fitted_scf(mol, auxbasis, polished["mo"]), ncas, nelecas)
    assert isinstance(casci, _DFCAS), f"{name}: the CASCI is not fitted"
    casci.fcisolver.nroots = len(weights)
    casci.fcisolver.conv_tol = 1e-14
    casci.fix_spin_(ss=0)
    casci.verbose = 0
    casci.kernel(polished["mo"])
    check_aux(name, casci, mol, auxbasis)
    davidson = casci.ci if len(weights) > 1 else [casci.ci]
    energies, vectors, _ = spin_roots(casci, casci.mo_coeff, len(weights))
    for root, (old, new) in enumerate(zip(davidson, vectors, strict=True)):
        overlap = abs(numpy.vdot(old, new))
        assert overlap > 1 - SAME_STATE, f"{name} root {root}: overlap {overlap}"
    error = numpy.abs(numpy.subtract(energies, polished["energies"])).max()
    assert error < CASCI_AGREEMENT, f"{name}: CASCI off the polish by {error}"
    ci = vectors if len(weights) > 1 else vectors[0]

    ncore = casci.ncore
    misses = {"zero": 0.0, "no_core_class": 0.0, "block2_sc": 0.0, "invariance": 0.0}
    roots = []
    for root in range(len(weights)):
        all_electron = gated_root(name, casci, ci, root, vectors[root])
        misses["invariance"] = max(
            misses["invariance"], *all_electron["misses"].values()
        )
        misses["block2_sc"] = max(misses["block2_sc"], all_electron["block2_sc"])
        state, eris = all_electron["state"], all_electron["eris"]
        zero = sc_classes(casci, state, eris, 0)
        miss = max(
            abs(zero[k][i] - all_electron["classes"][k][i])
            for k in CLASSES
            for i in range(2)
        )
        misses["zero"] = max(misses["zero"], miss)
        assert miss < FROZEN_ZERO, f"{name} root {root}: n_f = 0 off PySCF by {miss}"
        roots.append((state, eris, all_electron))

    variants = []
    for key in keys:
        nfrozen = frozen_count(mol, key)
        assert 0 <= nfrozen <= ncore, f"{name}: frozen_core {key} is {nfrozen}"
        records = []
        for root, (state, eris, all_electron) in enumerate(roots):
            if nfrozen == 0:
                classes, pc = all_electron["classes"], all_electron["pc"]
            else:
                classes = sc_classes(casci, state, eris, nfrozen)
                for k in ("Sr", "Srs"):
                    miss = max(
                        abs(classes[k][i] - all_electron["classes"][k][i])
                        for i in range(2)
                    )
                    misses["no_core_class"] = max(misses["no_core_class"], miss)
                    assert miss < FROZEN_ZERO, f"{name} root {root}: {k} by {miss}"
                b2_sc = block2(casci, state, eris, "sc", nfrozen)
                b2_miss = max(abs(b2_sc[k] - classes[k][1]) for k in CLASSES)
                misses["block2_sc"] = max(misses["block2_sc"], b2_miss)
                assert b2_miss < BLOCK2_SC, f"{name} root {root}: block2 {b2_miss}"
                pc = block2(casci, state, eris, "pc", nfrozen)
                assert abs(pc["Sijrs"] - b2_sc["Sijrs"]) < BLOCK2_SC, name
                other_state = rotated(casci, state)
                pc_other = block2(
                    casci, other_state, df_eris(casci, other_state), "pc", nfrozen
                )
                pc_miss = max(abs(pc_other[k] - pc[k]) for k in CLASSES)
                misses["invariance"] = max(misses["invariance"], pc_miss)
                assert pc_miss < INVARIANCE, f"{name} root {root}: PC {pc_miss}"
            total = sum(energy for _, energy in classes.values())
            print(f"{name} frozen_core {key} ({nfrozen}) root {root}: {total:.10f}")
            records.append(
                {
                    "casci_energy": energies[root],
                    "classes": [
                        {
                            "name": k,
                            "excitation": CLASSES[k],
                            "norm": classes[k][0],
                            "energy": classes[k][1],
                        }
                        for k in CLASSES
                    ],
                    "e_corr": total,
                    "energy": energies[root] + total,
                    "pc_class_energies": [
                        {"name": k, "energy": pc[k]} for k in CLASSES
                    ],
                    "e_pc_total": sum(pc[k] for k in CLASSES),
                }
            )
        variants.append({"frozen_core": key, "n_frozen": nfrozen, "roots": records})
    return (
        {
            "name": name,
            "from": case.get("from"),
            "ncas": ncas,
            "nelecas": nelecas,
            "ncore": ncore,
            "weights": weights,
            "aux_basis": provenance,
            "casscf_energies": [float(e) for e in polished["energies"]],
            "variants": variants,
        },
        misses,
    )


def provenance() -> dict:
    return {
        "pyscf": pyscf.__version__,
        "block2": version("block2"),
        "numpy": numpy.__version__,
        "command": COMMAND,
    }


def write_frozen(out: pathlib.Path) -> None:
    by_name = {case["name"]: case for case in CASSCF_CASES}
    cases = []
    worst = {"zero": 0.0, "no_core_class": 0.0, "block2_sc": 0.0, "invariance": 0.0}
    for name, keys in FROZEN_CASES.items():
        record, misses = frozen_case(by_name[name], keys)
        cases.append(record)
        worst = {k: max(worst[k], misses[k]) for k in worst}
    doc = {
        "description": "Frozen-core SC- and PC-NEVPT2 per root over a "
        "multi-root DFCASCI on the polished DF (SA-)CASSCF orbitals of "
        "casscf_df.json's cases named here (casscf_gradient_reference.py's "
        "route, over the tree's cc-pVDZ and cc-pVDZ-JKFIT JSON): per "
        "frozen_core value (as the [nevpt2] key spells it; 0 is the "
        "all-electron answer) and its count n_frozen, each root's eight SC "
        "classes' norms and energies (PySCF's class functions with the "
        "lowest n_frozen canonical core orbitals sliced out of dfnevpt2's "
        "integrals; h1eff over the whole core), their sum e_corr and the "
        "total, and block2's PC with frozen=n_frozen per class and its "
        "total, on the root's canonical state (active natural orbitals). "
        "Hartree",
        "provenance": provenance() | {"command": COMMAND + " --only frozen_core"},
        "checks": {
            "zero": "the class functions at n_frozen = 0 against PySCF's "
            "NEVPT.kernel, per class norm and energy",
            "no_core_class": "frozen Sr and Srs, which have no core index, "
            "against the all-electron ones, norm and energy",
            "tolerance": FROZEN_ZERO,
            "block2_sc": "block2's SC against PySCF's, per class energy",
            "block2_sc_tolerance": BLOCK2_SC,
            "invariance": "SC and PC again with the active orbitals mixed "
            "by a fixed random rotation, the CI carried along, per class",
            "invariance_tolerance": INVARIANCE,
            "max_difference": worst,
        },
        "cases": cases,
    }
    (out / FROZEN_FILE).write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {out / FROZEN_FILE}: {worst}")


def save(path: pathlib.Path, array: numpy.ndarray) -> int:
    """One '<f8' .npy, Fortran order past one index; its size in bytes."""
    array = numpy.asarray(array, dtype="<f8")
    if array.ndim > 1:
        array = numpy.asfortranarray(array)
    numpy.save(path, array, allow_pickle=False)
    return path.stat().st_size


def write_case(out: pathlib.Path, name: str, arrays_out: dict) -> None:
    """One case's directory of arrays, each under the per-file limit."""
    directory = out / name
    directory.mkdir(parents=True, exist_ok=True)
    written = sum(save(directory / f"{key}.npy", arrays_out[key]) for key in arrays_out)
    over = [p for p in directory.glob("*.npy") if p.stat().st_size > LIMIT]
    assert not over, f"over the {LIMIT}-byte limit: {over}"
    print(f"{name}: {written} bytes")


def tolerances() -> dict:
    return {
        "invariance": INVARIANCE,
        "block2_sc": BLOCK2_SC,
        "b_blocks": B_AGREEMENT,
        "classes_from_arrays": ARRAY_AGREEMENT,
        "residual": RESIDUAL,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=DATA, help="directory")
    parser.add_argument(
        "--only", choices=[*CASES, *OPEN_CASES, "frozen_core", "open_shell"]
    )
    args = parser.parse_args()
    whole = args.only in (None, "open_shell")
    if not whole and args.out.resolve() == DATA.resolve():
        raise SystemExit("one case alone: pass --out, not the reference")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.only is None:
        names = [*CASES, "frozen_core", *OPEN_CASES]
    elif args.only == "open_shell":
        names = list(OPEN_CASES)
    else:
        names = [args.only]
    manifest = {
        "description": "N2 at 1.1 Angstrom (D2h), or the geometry_bohr a "
        "case records, DF-NEVPT2 of the lowest singlet: per case the "
        "directory of .npy arrays the data README lists, and here its "
        "space, energies (hartree) and the generator's measured gate misses",
        "provenance": provenance(),
        "geometry_bohr": [
            [s, [float(x) for x in xyz]]
            for s, xyz in zip(
                ("N", "N"),
                gto.M(atom=NITROGEN, unit="Angstrom", basis="sto-3g").atom_coords(),
                strict=True,
            )
        ],
        "tolerances": tolerances(),
        "cases": {},
    }
    open_manifest = {
        "description": "Open-shell DF-NEVPT2, the lowest root of the "
        "molecule's spin S at M_S = S (nelecas = [n_alpha, n_beta]) over a "
        "polished DF-CASSCF from the DF-ROHF: per case the directory of .npy "
        "arrays the data README lists for nevpt2/, and here its molecule, "
        "space, energies (hartree), geometry (bohr) and the generator's "
        "measured gate misses, <S^2> against S(S+1) and the spin-summed "
        "RDMs against the M_S = S - 1 component's among them",
        "provenance": provenance()
        | {"command": COMMAND + (" --only open_shell" if args.only else "")},
        "tolerances": tolerances() | {"s2": SPIN, "ms_rdms": MS_RDMS},
        "cases": {},
    }
    for name in names:
        if name == "frozen_core":
            write_frozen(args.out)
        elif name in OPEN_CASES:
            out, record = open_case(name)
            mol = open_molecule(OPEN_CASES[name])
            record["geometry_bohr"] = [
                [mol.atom_symbol(i), [float(x) for x in mol.atom_coord(i)]]
                for i in range(mol.natm)
            ]
            write_case(args.out, name, out)
            open_manifest["cases"][name] = record
        else:
            out, record = n2_case(name)
            write_case(args.out, name, out)
            manifest["cases"][name] = record
    if manifest["cases"]:
        (args.out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=1) + "\n")
    if open_manifest["cases"]:
        (args.out / OPEN_FILE).write_text(json.dumps(open_manifest, indent=1) + "\n")


if __name__ == "__main__":
    main()
