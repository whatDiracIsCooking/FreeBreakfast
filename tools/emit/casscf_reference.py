"""The start orbitals of `casscf_df.json`'s closed-shell cases, for
fb-mcscf's `solve_device` test: each case's DF-CASSCF is solved from
them and its weighted energy held to the file's.

`casscf_df.json` (carried from `cpp-final:test/gtest/data/casscf/`,
written by `cpp-final:tools/emit/casscf_reference.py --only df`) records
each case's start, the CASCI over it, but not its orbitals: the C++ test
made them in process, from its own exact RHF and its pick by index or by
AVAS. fb-mcscf's tests have no SCF, and AVAS is out of the tree's scope,
so this script makes them by that tool's route and commits them: PySCF's
exact RHF over the tree's orbital basis document (`conv_tol` 1e-14,
`conv_tol_grad` 1e-11), then `sort_mo` of the case's `active`, the
frontier orbitals, or `mcscf.avas.AVAS` over the tree's `minao.json` at
the case's labels and threshold. Its check is the fixture's: the
density-fitted CASCI over the start, over the tree's cc-pVDZ-JKFIT
document, each root of the molecule's spin within 1e-9 hartree of the
recorded `casci` energies (the file's own stated drift).

The orbitals are written in the tree's AO order and normalization: PySCF
sorts an atom's shells by angular momentum where the tree keeps the BSE
document's order (6-31G's O is `1s 2s 2p 3s 3p` in the tree, `1s 2s 3s 2p
3p` in PySCF), so the rows are permuted, then divided by each function's
contraction norm d (`steps/tests/data/molecule.py`). Each is a '<f8'
Fortran-order .npy, nao x nmo, `casscf_start_<case>_c.npy`, and
`casscf_start.json` names them with the space each was picked for.

Beside them, cases of no fixture (`FAMILY`): HF in cc-pVDZ with CAS(4,3),
3sigma, one orbital of the 1pi pair and sigma* active, the other 1pi core
(`cpp-final:test/gtest/df_sacasscf_hessian_gpu.cpp`'s
`ContinuousFamilyIsRefused`, #1188), whose two-root average fb-mcscf's
`zvectors_device` test solves and refuses as singular. Its check is its
own: the exact RHF converged, and the DF-CASCI over the start below it.
`--only <case>` writes that case alone into the existing manifest.

`--open-shell` writes `casscf_open_shell.json` instead (#3288): the
state averages of `casscf_df.json`'s two ROHF cases' molecules, NH2's
doublet CAS(5,5) and CH2's triplet, CAS(4,4) over two core orbitals,
each at two roots of the molecule's spin (`OPEN_SHELL`): equal weights,
NH2's also at (0.7, 0.3), and CH2's under dynamic weights at `beta`.
Each starts from the tree's own DF-ROHF (`scf.json`'s row, the C
fb-mcscf's `solve_device` test starts from), read back into PySCF's AO
order and normalization. A fixed-weight case is mc1step over
`tools/emit/casscf_gradient_reference.py`'s fitted `_scf` at its
tolerances, with `fix_spin_` at S(S+1), then exact Newton steps over
PySCF's coupled orbital-CI Hessian (`newton_casscf`), the CI re-solved
densely and only the roots of spin S kept, to |g| under 1e-10; then that
Hessian's least eigenvalue over the CI directions orthogonal to the kept
roots must be over 1e-4, or the point is a saddle, left by a rotation of
0.1 along the mode and solved again. NH2's equal-weight average is one:
mc1step and mc2step both stop at a saddle 0.95 mEh above the minimum
(curvature -2e-3), which fb-mcscf's loop passes through and leaves. A
dynamic case is `tools/emit/dw_casscf_reference.py`'s outer loop over
those solves, until no weight moves by 1e-10. Each records the roots'
energies and <S^2>, and how many roots of another spin lie below the
last kept one in the CI sector (N_alpha - N_beta = 2S) at the solution:
the roots the spin penalty has to keep out.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/casscf_reference.py [--only <case> | --open-shell]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from pyscf import ao2mo, fci, mcscf, scf
from pyscf.mcscf import avas, mc1step, newton_casscf

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
FIXTURE = DATA / "casscf_df.json"
MANIFEST = DATA / "casscf_start.json"
AUX_BASIS = "cc-pvdz-jkfit"
# The fixture's stated drift between regenerations (its README).
AGREEMENT = 1e-9
# The closed-shell cases the loop is held to.
CASES = [
    "h2o_631g",
    "h2o_ccpvdz",
    "n2_ccpvdz",
    "h2co_ccpvdz_sa2",
    "h2co_ccpvdz_sa2_weighted",
    "n2_ccpvdz_triplet",
    "h2o_ccpvdz_avas",
]
# Cases of no fixture: the geometry (bohr), spaces and weights in the
# fixture's keys.
FAMILY = {
    "hf_ccpvdz_sa2": {
        "name": "hf_ccpvdz_sa2",
        "basis": "cc-pvdz",
        "aux_basis": {"naux": None},
        "atoms": [
            {"symbol": "H", "coord": [0.0, 0.0, 0.0]},
            {"symbol": "F", "coord": [0.0, 0.0, 0.917 / 0.529177210903]},
        ],
        "ncas": 3,
        "nelecas": 4,
        "ncore": 3,
        "active": [2, 3, 5],
        "avas": None,
        "weights": [0.5, 0.5],
        "casci": None,
    }
}
COMMAND = (
    "OMP_NUM_THREADS=8 uv run --frozen --group tools python "
    "tools/emit/casscf_reference.py"
)
OPEN_SHELL_OUT = DATA / "casscf_open_shell.json"
# A saddle is left by this rotation along its mode, at most this many times.
SADDLE_STEP = 0.1
STABLE_RESTARTS = 4
# The coupled Hessian's least eigenvalue at a minimum: over the dense
# build's rounding by decades, under NH2's 8.6e-4 at its minimum.
STABLE_CURVATURE = 1e-4
# The open-shell state averages: the fixture case each takes its molecule,
# space and set from, the `scf.json` row its start, and its weights (the
# first iteration's, under `beta`). CH2's space is the frontier CAS(4,4)
# over two core orbitals, not the fixture's CAS(6,6), whose two-triplet
# average mc1step does not converge from the DF-ROHF in 100 macro
# iterations (its energy still falling by 1e-7 an iteration).
OPEN_SHELL = {
    "nh2_ccpvdz_rohf_sa2": {
        "from": "nh2_ccpvdz_rohf",
        "row": "nh2_ccpvdz",
        "weights": [0.5, 0.5],
    },
    "nh2_ccpvdz_rohf_sa2_weighted": {
        "from": "nh2_ccpvdz_rohf",
        "row": "nh2_ccpvdz",
        "weights": [0.7, 0.3],
    },
    "ch2_ccpvdz_rohf_sa2": {
        "from": "ch2_ccpvdz_rohf",
        "row": "ch2_ccpvdz",
        "ncore": 2,
        "ncas": 4,
        "weights": [0.5, 0.5],
    },
    "ch2_ccpvdz_rohf_sa2_dw": {
        "from": "ch2_ccpvdz_rohf",
        "row": "ch2_ccpvdz",
        "ncore": 2,
        "ncas": 4,
        "weights": [0.5, 0.5],
        "beta": 3.0,
    },
}


def molecule_reference():
    """`steps/tests/data/molecule.py`, as a module."""
    spec = importlib.util.spec_from_file_location(
        "molecule_reference", ROOT / "steps" / "tests" / "data" / "molecule.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tree_rows(mol, atoms, basis) -> np.ndarray:
    """For each of the tree's AOs, its row in PySCF's: per atom the
    document's shells (a column of a general contraction a shell), stably
    sorted by angular momentum in PySCF, as `mol._bas` confirms."""
    blocks, at = [], 0
    for index, (symbol, _) in enumerate(atoms):
        shells = [
            (entry[0], 2 * entry[0] + 1)
            for entry in basis[symbol]
            for _ in range(len(entry[1]) - 1)
        ]
        pyscf_l = [
            int(mol.bas_angular(b))
            for b in range(mol.nbas)
            if mol.bas_atom(b) == index
            for _ in range(mol.bas_nctr(b))
        ]
        assert pyscf_l == sorted(ell for ell, _ in shells), symbol
        tree_at = []
        for ell, width in shells:
            tree_at.append((ell, width, at))
            at += width
        row = tree_at[0][2]
        for _, width, start in sorted(tree_at, key=lambda s: s[0]):
            blocks.append((start, row, width))
            row += width
    rows = np.empty(at, dtype=int)
    for start, row, width in blocks:
        rows[start : start + width] = np.arange(row, row + width)
    assert sorted(rows) == list(range(at))
    return rows


def start_orbitals(case, mf, ref, atoms):
    """The case's start, PySCF's AO order, and (ncas, nelecas)."""
    if case["avas"] is not None:
        symbols = sorted({s for s, _ in atoms})
        minao = {
            s: ref.basis_from_bse(ref.bse_document("minao", "basis"), s)
            for s in symbols
        }
        selection = avas.AVAS(
            mf,
            case["avas"]["labels"],
            threshold=case["avas"]["threshold"],
            minao=minao,
            verbose=0,
        )
        ncas, nelecas, mo = selection.kernel()
        return mo, int(ncas), int(nelecas)
    ncas, nelecas = case["ncas"], case["nelecas"]
    mo = mf.mo_coeff
    if case["active"] is not None:
        mo = mcscf.CASSCF(mf, ncas, nelecas).sort_mo(case["active"], base=0)
    return mo, ncas, nelecas


def casci_energies(mf, mo, ncas, nelec, nroots, auxmol, two_s):
    """The lowest `nroots` roots of spin S of the density-fitted CASCI."""
    mc = mcscf.CASCI(mf, ncas, nelec).density_fit(auxbasis=auxmol._basis)
    mc.fcisolver = fci.direct_spin1.FCI()
    mc.fcisolver.conv_tol = 1e-14
    mc.fcisolver.nroots = nroots
    fci.addons.fix_spin_(mc.fcisolver, ss=two_s * (two_s + 2) / 4)
    mc.verbose = 0
    return np.atleast_1d(mc.kernel(mo)[0]).tolist()


def load(name: str, path: Path):
    """A sibling script, as a module."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def other_spin_below(gradient_reference, mc, mo, last: float) -> int:
    """How many roots of the sector at mo, of another spin than the
    molecule's, lie below `last`, by a dense diagonalisation."""
    ncas, nelec = mc.ncas, mc.nelecas
    two_s = nelec[0] - nelec[1]
    h1, e_core = mc.get_h1eff(mo)
    eri = ao2mo.restore(1, mc.get_h2eff(mo), ncas)
    h2e = fci.direct_spin1.absorb_h1e(h1, eri, ncas, nelec, 0.5)
    values, vectors = np.linalg.eigh(
        gradient_reference.dense_hamiltonian(h2e, ncas, nelec)
    )
    na = fci.cistring.num_strings(ncas, nelec[0])
    count = 0
    for value, vector in zip(values, vectors.T, strict=True):
        if value + e_core >= last:
            break
        s2, _ = fci.spin_op.spin_square0(vector.reshape(na, -1), ncas, nelec)
        count += abs(s2 - two_s * (two_s + 2) / 4) >= gradient_reference.SPIN_S2
    return count


def coupled(gradient_reference, mc, mo):
    """The coupled orbital-CI gradient and Hessian at mo (PySCF's
    `newton_casscf`), the CI the lowest roots of spin S re-solved densely,
    over the orbital rotations and each root's CI directions orthogonal to
    every kept root (the rotations among the kept roots, which only reorder
    an eigenbasis, left out): (g, H, the orbital rotations' basis rows).
    A single root's CASSCF, which carries no weights, is one root."""
    nroots = len(getattr(mc, "weights", [1.0]))
    _, vectors, _ = gradient_reference.spin_roots(mc, mo, nroots)
    mc.mo_coeff = mo
    # gen_g_hop takes one root's vector bare, several as a list.
    ci = vectors if nroots > 1 else vectors[0]
    g, _, h_op, _ = newton_casscf.gen_g_hop(mc, mo, ci, mc.ao2mo(mo), verbose=0)
    kept = np.column_stack([v.ravel() for v in vectors])
    complement = np.linalg.svd(kept, full_matrices=True)[0][:, kept.shape[1] :]
    n_orbital = g.size - kept.size
    blocks = [np.eye(n_orbital)] + [complement] * kept.shape[1]
    basis = np.zeros((g.size, sum(b.shape[1] for b in blocks)))
    row = col = 0
    for b in blocks:
        basis[row : row + b.shape[0], col : col + b.shape[1]] = b
        row, col = row + b.shape[0], col + b.shape[1]
    h = np.column_stack([h_op(x) for x in basis.T])
    h = basis.T @ h
    return basis.T @ g, 0.5 * (h + h.T), basis[:n_orbital]


def stable_minimum(gradient_reference, name, mc, mo):
    """mc1step from mo, then exact Newton steps over the coupled Hessian
    (the CI re-solved densely at each) to the tree's |g| under 1e-10; a
    stationary point at which that Hessian has a negative eigenvalue is
    left along its orbital part and solved again, so the reference is a
    minimum and not a saddle mc1step and mc2step can both stop at. The
    orbitals, each root's energy, the tree's g and the least eigenvalue."""
    # Off a saddle mc1step can take over the 50 macro iterations it is
    # given at the minimum (NH2's: about 60).
    mc.max_cycle_macro = 200
    for _ in range(STABLE_RESTARTS):
        gradient_reference.optimize(mc, mc.kernel, mo)
        assert mc.converged, name
        mo = mc.mo_coeff
        for _ in range(gradient_reference.POLISH_STEPS):
            energies, _, _, g, _ = gradient_reference.derivatives(mc, mo, mc.weights)
            if np.linalg.norm(g) < gradient_reference.POLISH_GRAD:
                break
            gq, h, orbital = coupled(gradient_reference, mc, mo)
            step = orbital @ -np.linalg.solve(h, gq)
            mo = mo @ mc1step.expmat(mc.unpack_uniq_var(step))
        else:
            raise AssertionError(f"{name}: Newton did not reach |g| 1e-10")
        _, h, orbital = coupled(gradient_reference, mc, mo)
        values, vectors = np.linalg.eigh(h)
        print(f"{name}: E {energies}, the coupled Hessian's least {values[0]:.2e}")
        if values[0] > STABLE_CURVATURE:
            return mo, energies, g, float(values[0])
        mode = orbital @ vectors[:, 0]
        mo = mo @ mc1step.expmat(
            mc.unpack_uniq_var(SADDLE_STEP * mode / np.linalg.norm(mode))
        )
    raise AssertionError(f"{name}: no minimum in {STABLE_RESTARTS} solves")


def open_shell(ref, fixture) -> None:
    """`casscf_open_shell.json`: `OPEN_SHELL`'s cases (the docstring)."""
    gradient_reference = load(
        "casscf_gradient_reference", ROOT / "tools/emit/casscf_gradient_reference.py"
    )
    dynamic = load("dw_casscf_reference", ROOT / "tools/emit/dw_casscf_reference.py")
    rows = json.loads((DATA / "scf.json").read_text())["rows"]
    out = {
        "description": (
            "Open-shell DF-CASSCF state averages over casscf_df.json's ROHF cases' "
            "molecules, spaces and set, from scf.json's DF-ROHF orbitals: PySCF's "
            "state_average_ with fix_spin_ at S(S+1), mc1step and mc2step polished "
            "to |g| under 1e-10 and agreeing at 1e-9, only roots of spin S kept; "
            "a case with beta under dynamic weights, w_r = sech^2(beta (E_r - E_0)) "
            "/ sum_s sech^2(beta (E_s - E_0)), by an outer loop over fixed-weight "
            "solves until no weight moves by 1e-10, its weights the last solve's. "
            "'other_spin_below' counts the sector's roots of another spin under "
            "the last kept root at the solution. Hartree; coordinates in bohr"
        ),
        "provenance": COMMAND + " --open-shell",
        "cases": [],
    }
    for name, spec in OPEN_SHELL.items():
        case = fixture[spec["from"]]
        atoms = [(a["symbol"], tuple(a["coord"])) for a in case["atoms"]]
        symbols = sorted({s for s, _ in atoms})
        doc = ref.bse_document(case["basis"], "basis")
        basis = {s: ref.basis_from_bse(doc, s) for s in symbols}
        aux_doc = ref.bse_document(AUX_BASIS, "aux_basis")
        auxbasis = {s: ref.basis_from_bse(aux_doc, s) for s in symbols}
        two_s = case["multiplicity"] - 1
        mol = ref.gto.M(
            atom=atoms,
            basis=basis,
            unit="Bohr",
            charge=case["charge"],
            spin=two_s,
            cart=False,
            verbose=0,
        )
        row = rows[spec["row"]]
        assert row["case"] == spec["from"], name
        norms = np.array([n for s, _ in atoms for n in ref.contraction_norms(basis[s])])
        tree = np.load(DATA / row["c"])
        mo0 = np.empty_like(tree)
        mo0[tree_rows(mol, atoms, basis), :] = tree * norms[:, None]
        ncas, ncore = spec.get("ncas", case["ncas"]), spec.get("ncore", case["ncore"])
        nelec = (row["n_alpha"] - ncore, row["n_beta"] - ncore)
        assert sum(nelec) == mol.nelectron - 2 * ncore, name
        weights = list(spec["weights"])
        # A fixed-weight case is the outer loop's first solve, at its weights.
        mf = gradient_reference.fitted_scf(mol, auxbasis, mo0)
        mo = mo0
        for outer in range(1, dynamic.OUTER_CYCLES + 1):
            mc = gradient_reference.casscf(mf, ncas, nelec, weights, auxbasis)
            mo, energies, g, curvature = stable_minimum(
                gradient_reference, name, mc, mo
            )
            if "beta" not in spec:
                outer = None
                break
            new = dynamic.weights(spec["beta"], energies)
            move = float(np.abs(new - weights).max())
            print(f"{name}: outer {outer}: E {energies} w {weights} move {move:.1e}")
            if move < dynamic.WEIGHTS_MOVE:
                break
            weights = new.tolist()
        else:
            raise AssertionError(f"{name}: the weights did not settle")
        _, vectors, following = gradient_reference.spin_roots(mc, mo, len(weights))
        spin_squares = [
            float(fci.spin_op.spin_square0(v, ncas, nelec)[0]) for v in vectors
        ]
        below = other_spin_below(gradient_reference, mc, mo, energies[-1])
        print(
            f"{name}: E {energies}, <S^2> {spin_squares}, w {weights}, "
            f"|g| {np.linalg.norm(g):.1e}, next of the spin {following}, "
            f"{below} of another spin below the last"
        )
        entry = {
            key: case[key]
            for key in ("basis", "charge", "multiplicity", "atoms", "aux_basis")
        }
        entry.update(
            {
                "name": name,
                "from": spec["from"],
                "scf_row": spec["row"],
                "ncore": ncore,
                "ncas": ncas,
                "nelec": list(nelec),
                "weights": [float(w) for w in weights],
                "casscf": {
                    "energy": float(np.dot(weights, energies)),
                    "energies": [float(e) for e in energies],
                    "spin_squares": spin_squares,
                    "gradient_norm": float(np.linalg.norm(g)),
                    "next_root_of_the_spin": following,
                    "other_spin_below": int(below),
                    "least_curvature": curvature,
                },
            }
        )
        if "beta" in spec:
            entry["beta"] = spec["beta"]
            entry["outer_iterations"] = outer
        out["cases"].append(entry)
    OPEN_SHELL_OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {OPEN_SHELL_OUT.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--only", help="write this case alone into the manifest")
    group.add_argument(
        "--open-shell", action="store_true", help="write casscf_open_shell.json"
    )
    args = parser.parse_args()
    only = args.only
    ref = molecule_reference()
    fixture = {c["name"]: c for c in json.loads(FIXTURE.read_text())["cases"]}
    if args.open_shell:
        open_shell(ref, fixture)
        return
    fixture.update(FAMILY)
    manifest = {
        "fixture": FIXTURE.name,
        "aux_basis": AUX_BASIS,
        "provenance": COMMAND,
        "cases": {},
    }
    names = CASES + list(FAMILY)
    if only is not None:
        assert only in names, only
        manifest = json.loads(MANIFEST.read_text())
        names = [only]
    for name in names:
        case = fixture[name]
        atoms = [(a["symbol"], tuple(a["coord"])) for a in case["atoms"]]
        symbols = sorted({s for s, _ in atoms})
        mols, norms, bases = [], [], []
        for spec, directory in [(case["basis"], "basis"), (AUX_BASIS, "aux_basis")]:
            doc = ref.bse_document(spec, directory)
            basis = {s: ref.basis_from_bse(doc, s) for s in symbols}
            mols.append(
                ref.gto.M(atom=atoms, basis=basis, unit="Bohr", cart=False, verbose=0)
            )
            norms.append(
                np.array([n for s, _ in atoms for n in ref.contraction_norms(basis[s])])
            )
            bases.append(basis)
        mol, auxmol = mols
        assert case["aux_basis"]["naux"] in (None, auxmol.nao), name

        mf = scf.RHF(mol)
        mf.conv_tol = 1e-14
        mf.conv_tol_grad = 1e-11
        mf.max_cycle = 200
        mf.verbose = 0
        mf.kernel()
        assert mf.converged, name
        mo, ncas, nelecas = start_orbitals(case, mf, ref, atoms)
        assert (ncas, nelecas) == (case["ncas"], case["nelecas"]), name
        ncore = (mol.nelectron - nelecas) // 2
        assert ncore == case["ncore"], name
        two_s = case.get("multiplicity", 1) - 1
        nelec = ((nelecas + two_s) // 2, (nelecas - two_s) // 2)

        nroots = len(case["weights"])
        got = casci_energies(mf, mo, ncas, nelec, nroots, auxmol, two_s)
        if case["casci"] is None:
            print(f"{name}: RHF {mf.e_tot:.12f}, DF-CASCI {got}")
            assert max(got[:1]) < mf.e_tot, name
        for root, (e, want) in enumerate(
            zip(got, (case["casci"] or {"energies": got})["energies"], strict=True)
        ):
            off = abs(e - want)
            print(
                f"{name} root {root}: CASCI {e:.12f} against {want:.12f}, off {off:.1e}"
            )
            assert off <= AGREEMENT, (name, root)

        rows = tree_rows(mol, atoms, bases[0])
        c = mo[rows, :] / norms[0][:, None]
        path = DATA / f"casscf_start_{name}_c.npy"
        np.save(path, np.asfortranarray(c, dtype="<f8"), allow_pickle=False)
        manifest["cases"][name] = {
            "c": path.name,
            "nao": mol.nao,
            "nmo": c.shape[1],
            "ncore": ncore,
            "ncas": ncas,
            "nelec": list(nelec),
        }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
