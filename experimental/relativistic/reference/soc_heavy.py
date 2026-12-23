#!/usr/bin/env python3
"""The heavy-atom spin-orbit table's PySCF side (#5652).

For HBr (cc-pVDZ and x2c-SVPall) and HI (x2c-SVPall), contracted and
uncontracted, the six hydride cases of `spin_states.py`:

- `soc_heavy/<case>_amfi_h{x,y,z}_ao.npy`: the full molecular mean field's
  one-centre restriction, which is the AMFI operator `amfi::operator`
  builds: `(α²/2) int1e_pnucxp` (bare charges) plus, on each atom's
  diagonal block, `(α²/2) [J − 3/2 (K1 + K2)]` of `int2e_p1vxp1` with all
  four functions on that atom, at the element's atomic density. The tree's
  AO order and normalization, `nao × nao`.

  The atomic density is what `fb_stamps::sad_density` gives the Rust side:
  the baked SAD stamp `data/sad/cc-pVDZ/<Z>.npy` where the set carries one
  (cc-pVDZ, contracted: read as is, as `amfi.py` does), and otherwise
  PySCF's spherically averaged atomic SCF (`atom_hf.AtomSphAverageRHF`,
  the model `fb_stamps` implements: fractional occupations, one radial
  function per l), converged tightly and polished like `spin_states.py`'s
  atoms. Where both exist (cc-pVDZ contracted) the run prints the distance
  between PySCF's density and the stamp.
- `soc_heavy/summary.json`, not gated: for each case, under the
  one-electron operator, AMFI and the full molecular mean field (every
  centre, the molecular RHF density, the same 3/2 exchange weights), the
  coupling of X¹Σ⁺ with ³Π (`√(SOC(X, ³Πx)² + SOC(X, ³Πy)²)`, cm⁻¹) and
  the nine levels above the lowest (cm⁻¹), in `spin_states`' CASCI(4,3)
  states, each rounded to 1e-4 cm⁻¹ so a rerun writes the same bytes.

The one-electron Breit-Pauli AO matrices are `spin_states`' committed
`<case>_pnucxp_h{x,y,z}_ao` (the same PySCF quantity); this script does not
write them again. The mean fields are built by `pyscf.scf.jk.get_jk` over
`int2e_p1vxp1` (`aosym='s2kl'`), never the stored `3 n⁴` tensor; the Br
block of contracted HBr is held to `amfi.py`'s committed einsum over the
stored tensor at the same stamp (`data/amfi/br_atomic_h2e.npy`).

From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/soc_heavy.py
"""

from __future__ import annotations

import time

import common
import numpy as np

OUT = "soc_heavy"
HARTREE_TO_CM = 219474.6313702
# `spin_states.py`'s atomic polish: plain Roothaan steps after the averaged
# SCF's energy-only convergence, the last changing the density by under this.
POLISH = 30
POLISH_BAR = 1e-9
# The get_jk mean field against `amfi.py`'s einsum over the stored tensor.
BAR_JK = 1e-12
SCRIPTS = ("ijkl,lk->ij", "ijkl,jk->il", "ijkl,li->kj")  # J, K1, K2


def mean_field(mol, d: np.ndarray, shls_slice=None) -> np.ndarray:
    """`(α²/2) [J − 3/2 (K1 + K2)]`, `(3, n, n)`, PySCF's AO basis, of
    `int2e_p1vxp1` (`g[k, μ, ν, λ, σ] = ((∇μ × ∇ν)_k | λσ)`) at the
    spin-summed density `d`: `J_μν = Σ g_μνλσ D_λσ`,
    `K1_μν = Σ g_μλσν D_λσ`, `K2_μν = Σ g_σνμλ D_λσ` (`amfi.mean_field`'s
    three contractions), over `shls_slice` (all four indices) if given."""
    from pyscf.scf import jk

    j, k1, k2 = jk.get_jk(
        mol,
        [d, d, d],
        list(SCRIPTS),
        intor="int2e_p1vxp1",
        aosym="s2kl",
        comp=3,
        hermi=0,
        shls_slice=shls_slice,
    )
    return 0.5 / common.light_speed() ** 2 * (j - 1.5 * (k1 + k2))


def atom_slice(tree, atom: int):
    """The shell slice and AO range of `atom` in PySCF's molecule, and the
    tree AOs it covers with their PySCF index local to the atom."""
    sh0, sh1, ao0, ao1 = (int(x) for x in tree.mol.aoslice_by_atom()[atom])
    tree_aos = np.nonzero((tree.order >= ao0) & (tree.order < ao1))[0]
    return (sh0, sh1), (ao0, ao1), tree_aos, tree.order[tree_aos] - ao0


def atomic_density(tree, atom: int) -> tuple[np.ndarray, str, float]:
    """The atomic density of `atom`'s element in `tree`'s set, PySCF's
    AO basis over the atom's AOs; where it came from; and, for a stamp,
    PySCF's own SCF's largest distance from it (else NaN)."""
    from pyscf import gto, lib
    from pyscf.scf import atom_hf

    mol = tree.mol
    symbol = mol.atom_pure_symbol(atom)
    z = int(mol.atom_charge(atom))
    one = gto.M(
        atom=[[symbol, (0.0, 0.0, 0.0)]],
        unit="Bohr",
        basis={symbol: mol._basis[symbol]},
        cart=False,
        spin=z % 2,
        verbose=0,
    )
    _, (ao0, ao1), _, _ = atom_slice(tree, atom)
    assert one.nao == ao1 - ao0, (symbol, one.nao, ao1 - ao0)
    with lib.with_omp_threads(1):
        mf = atom_hf.AtomSphAverageRHF(one)
        mf.conv_tol = 1e-12
        mf.kernel()
        assert mf.converged, (tree.case, symbol)
        s = one.intor_symmetric("int1e_ovlp")
        hcore = mf.get_hcore()
        dm = mf.make_rdm1()
        for _ in range(POLISH):
            fock = mf.get_fock(hcore, s, mf.get_veff(one, dm), dm)
            energy, coeff = mf.eig(fock, s)
            new = mf.make_rdm1(coeff, mf.get_occ(energy, coeff))
            change = np.abs(new - dm).max()
            dm = new
    assert change < POLISH_BAR, (tree.case, symbol, change)
    if tree.basis == common.BASIS_NAME and tree.contraction == "contracted":
        # The baked stamp, in the tree's order and normalization over the
        # atom's own AOs: carried to PySCF's for the contraction.
        stamp = np.load(
            common.ROOT / "data" / "sad" / common.BASIS_NAME / f"{z:03d}.npy"
        )
        _, _, tree_aos, local = atom_slice(tree, atom)
        norms = tree.norms[tree_aos]
        pyscf_stamp = np.zeros_like(dm)
        pyscf_stamp[np.ix_(local, local)] = stamp * np.outer(norms, norms)
        return pyscf_stamp, "stamp", float(np.abs(dm - pyscf_stamp).max())
    return dm, "AtomSphAverageRHF", float("nan")


def to_tree_block(tree, atom: int, block: np.ndarray) -> np.ndarray:
    """`block` (`(3, n_A, n_A)`, PySCF's basis over `atom`'s AOs) in the
    tree's order and normalization over the atom's tree AOs."""
    _, _, tree_aos, local = atom_slice(tree, atom)
    out = block[:, local][:, :, local]
    norms = tree.norms[tree_aos]
    return out * np.outer(norms, norms)[None]


def one_electron(tree) -> np.ndarray:
    """`(α²/2) int1e_pnucxp`, bare charges, the tree's basis: `(3, n, n)`."""
    scale = 0.5 / common.light_speed() ** 2
    return scale * tree.to_tree(tree.mol.intor("int1e_pnucxp"))


def amfi_operator(tree, log: list) -> np.ndarray:
    """The one-centre restriction: the one-electron term plus each atom's
    block at its element's atomic density, `(3, n, n)`, the tree's basis."""
    from pyscf import lib

    out = one_electron(tree)
    for atom in range(tree.mol.natm):
        shells, _, tree_aos, _ = atom_slice(tree, atom)
        d, source, distance = atomic_density(tree, atom)
        start = time.perf_counter()
        # One OpenMP thread: get_jk's two-thread reductions move HI's
        # uncontracted block by an ulp from run to run; one is repeatable.
        with lib.with_omp_threads(1):
            block = to_tree_block(tree, atom, mean_field(tree.mol, d, shells * 4))
        seconds = time.perf_counter() - start
        symbol = tree.mol.atom_pure_symbol(atom)
        if tree.case == "hbr_contracted" and symbol == "Br":
            want = np.load(common.DATA / "amfi" / "br_atomic_h2e.npy").transpose(
                2, 0, 1
            )
            error = np.abs(block - want).max() / np.abs(want).max()
            assert error < BAR_JK, ("get_jk vs amfi.py's einsum", error)
            log.append(f"  Br block vs amfi.py's einsum: {error:.1e}")
        a0, a1 = tree_aos[0], tree_aos[-1] + 1
        out[:, a0:a1, a0:a1] += block
        log.append(
            f"  {symbol}: density {source}"
            + ("" if np.isnan(distance) else f" (PySCF's SCF {distance:.1e} from it)")
            + f", block {seconds:.2f} s"
        )
    return out


def molecular_mean_field(tree) -> np.ndarray:
    """The full molecular mean field: every centre's integrals at the
    molecular RHF density (`spin_states`' RHF), `(3, n, n)`, tree basis."""
    from pyscf import lib, scf

    with lib.with_omp_threads(1):
        mf = scf.RHF(tree.mol).run(conv_tol=1e-14, conv_tol_grad=1e-11)
    h2 = mean_field(tree.mol, mf.make_rdm1())
    return one_electron(tree) + tree.to_tree(h2)


def levels_and_coupling(case: dict, h_ao: np.ndarray) -> dict:
    """The X–³Π coupling and the levels above the lowest (cm⁻¹) of
    `case` (`spin_states.build_case`) under the AO triple `h_ao`."""
    import spin_states

    c = case["mo_active"]
    h_act = tuple(c.T @ hk @ c for hk in h_ao)
    hso = spin_states.hso_matrix(case["gammas"], h_act)
    soc = spin_states.soc_norms(hso, case["sublevels"], case["states"])
    labels = [s[0] for s in case["states"]]
    x = labels.index("singlet0")
    pi = [labels.index("triplet0"), labels.index("triplet1")]
    coupling = float(np.sqrt(sum(soc[x, t] ** 2 for t in pi)))
    vectors = [v for _, _, _, v in case["sublevels"]]
    matrix = spin_states.so_matrix(
        case["fock"],
        vectors,
        case["h1"],
        case["eri"],
        case["ecore"],
        h_act,
        gammas=case["gammas"],
    )
    levels = spin_states.so_levels(matrix, case["ecore"])
    return {
        "coupling_x_3pi": round(coupling * HARTREE_TO_CM, 4),
        "levels_above_lowest": [
            round(float(e - levels[0]) * HARTREE_TO_CM, 4) for e in levels
        ],
    }


def main() -> None:
    import spin_states

    start = time.perf_counter()
    summary = {}
    stems = [s.stem for s in spin_states.SPECS if s.kind == "hydride"]
    for stem in stems:
        t0 = time.perf_counter()
        case = spin_states.build_case(stem)
        tree = case["tree"]
        log: list[str] = []
        amfi = amfi_operator(tree, log)
        anti = np.abs(amfi + amfi.transpose(0, 2, 1)).max() / np.abs(amfi).max()
        assert anti < 1e-12, (stem, anti)
        for k, axis in enumerate("xyz"):
            common.save(f"{OUT}/{stem}_amfi_h{axis}_ao", amfi[k])
        t1 = time.perf_counter()
        full = molecular_mean_field(tree)
        t2 = time.perf_counter()
        summary[stem] = {
            "one_electron": levels_and_coupling(case, one_electron(tree)),
            "amfi": levels_and_coupling(case, amfi),
            "molecular_mean_field": levels_and_coupling(case, full),
        }
        print(
            f"{stem}: nao {tree.nao}, case {t1 - t0:.2f} s with AMFI, "
            f"full mean field {t2 - t1:.2f} s"
        )
        for line in log:
            print(line)
        for op, row in summary[stem].items():
            print(
                f"  {op:22s} X-3Pi {row['coupling_x_3pi']:10.4f}  levels "
                + ", ".join(f"{e:.1f}" for e in row["levels_above_lowest"])
            )
    common.write_json(f"{OUT}/summary.json", summary)
    print(f"total: {time.perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()
