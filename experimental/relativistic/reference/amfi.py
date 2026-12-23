#!/usr/bin/env python3
"""The atomic mean-field (AMFI) spin-orbit blocks (#5459).

The two-electron Breit-Pauli spin-orbit terms, screened into a one-electron
operator by the mean field of one atom's own density, one-centre integrals
only (`notes/amfi.md`):

    h_2e^k = (α²/2) [ J^k[D] − 3/2 K1^k[D] − 3/2 K2^k[D] ],

`J`, `K1` and `K2` the contractions of PySCF's `int2e_p1vxp1` that
`notes/so2e.md` defines, `D` the spin-summed density of the atom, α = 1/c.
The molecule's operator is the one-electron `(α²/2) int1e_pnucxp` (bare
charges) plus each atom's block on its diagonal: `operator`, which
`spin_states.py` registers in its slot as `amfi`.

For each of the atoms O, S and Br in contracted cc-pVDZ, in the tree's AO
order and normalization, writes under `data/amfi/`:

- `<atom>_random_density.npy`: a seeded random symmetric `D` (`n × n`);
- `<atom>_random_h2e.npy`: `h_2e` at that D, `n × n × 3`, component last;
- `<atom>_atomic_h2e.npy`: `h_2e` at the tree's atomic density, the baked
  SAD stamp `data/sad/cc-pVDZ/<Z>.npy` (the array `fb_io::sad` compiles
  in, read here as is, so neither side runs an atomic SCF);
- `screening.json`: not gated, the note's numbers. SOC (cm⁻¹) of
  formaldehyde and thioformaldehyde in `spin_states`' CASCI(4,3) states
  under the one-electron operator, AMFI, AMFI with one element's blocks
  only, and the full molecular mean field (every centre, the molecular RHF
  density), rounded to 1e-4 cm⁻¹ so a rerun writes the same bytes.

From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/amfi.py
"""

from __future__ import annotations

import time

import common
import numpy as np

ATOMS = ("o", "s", "br")
SEED = 5459
HARTREE_TO_CM = 219474.6313702
# The note's state pairs, by label.
PAIRS = (
    ("singlet0", "triplet0"),
    ("singlet1", "triplet0"),
    ("singlet1", "triplet1"),
    ("singlet0", "triplet1"),
    ("triplet0", "triplet1"),
)


def mean_field(g: np.ndarray, d: np.ndarray) -> np.ndarray:
    """`(α²/2) [J − 3/2 (K1 + K2)]`, `(3, n, n)`, of `g[k, μ, ν, λ, σ]` at
    the spin-summed density `d`."""
    j = np.einsum("kmnls,ls->kmn", g, d)
    k1 = np.einsum("kmlsn,ls->kmn", g, d)
    k2 = np.einsum("ksnml,ls->kmn", g, d)
    return 0.5 / common.light_speed() ** 2 * (j - 1.5 * (k1 + k2))


def atom_integrals(tree, atom: int) -> tuple[np.ndarray, np.ndarray]:
    """`int2e_p1vxp1` with all four functions on `atom`, in the tree's order
    and normalization over that atom's AOs, and the tree AOs it covers."""
    mol = tree.mol
    sh0, sh1, ao0, ao1 = (int(x) for x in mol.aoslice_by_atom()[atom])
    g = mol.intor("int2e_p1vxp1", comp=3, shls_slice=(sh0, sh1) * 4)
    tree_aos = np.nonzero((tree.order >= ao0) & (tree.order < ao1))[0]
    local = tree.order[tree_aos] - ao0
    norms = tree.norms[tree_aos]
    for axis in range(1, 5):
        g = np.take(g, local, axis=axis)
        shape = [1] * 5
        shape[axis] = local.size
        g = g * norms.reshape(shape)
    return g, tree_aos


def stamp(z: int) -> np.ndarray:
    """The tree's atomic density of element `z` in cc-pVDZ: the baked SAD
    stamp, over the atom's own AOs in the tree's order and normalization."""
    return np.load(common.ROOT / "data" / "sad" / common.BASIS_NAME / f"{z:03d}.npy")


def one_electron(tree) -> np.ndarray:
    """`(α²/2) int1e_pnucxp`, bare charges, the tree's basis: `(3, n, n)`."""
    scale = 0.5 / common.light_speed() ** 2
    return scale * tree.to_tree(tree.mol.intor("int1e_pnucxp"))


def atomic_blocks(tree, elements=None) -> np.ndarray:
    """Every atom's `h_2e` at its element's stamp on the diagonal, zero
    between atoms: `(3, n, n)`. With `elements`, only atoms of those Z."""
    out = np.zeros((3, tree.nao, tree.nao))
    cache: dict[int, np.ndarray] = {}
    for atom in range(tree.mol.natm):
        z = int(tree.mol.atom_charge(atom))
        if elements is not None and z not in elements:
            continue
        g, aos = atom_integrals(tree, atom)
        if z not in cache:
            cache[z] = mean_field(g, stamp(z))
        out[:, aos[0] : aos[-1] + 1, aos[0] : aos[-1] + 1] = cache[z]
    return out


def operator(tree) -> tuple[np.ndarray, ...]:
    """The AMFI operator of `tree`'s molecule for `spin_states`' slot: the
    one-electron term plus the atomic blocks, real antisymmetric AO
    matrices in the tree's basis, hartree."""
    return tuple(one_electron(tree) + atomic_blocks(tree))


def molecular_mean_field(tree) -> tuple[np.ndarray, ...]:
    """The full molecular mean field: every centre's integrals and the
    molecular RHF density, `(α²/2) [pV×p + J − 3/2 (K1 + K2)]`."""
    from pyscf import scf

    mol = tree.mol
    d = scf.RHF(mol).run(conv_tol=1e-12).make_rdm1()
    g = mol.intor("int2e_p1vxp1", comp=3)
    h2 = tree.to_tree(mean_field(g, d))
    return tuple(one_electron(tree) + h2)


def atoms() -> None:
    rng = np.random.default_rng(SEED)
    for name in ATOMS:
        tree = common.mole(name, "contracted")
        start = time.perf_counter()
        g, _ = atom_integrals(tree, 0)
        seconds = time.perf_counter() - start
        n = tree.nao
        d = rng.standard_normal((n, n))
        d = (d + d.T) / 2
        z = int(tree.mol.atom_charge(0))
        atomic = stamp(z)
        assert atomic.shape == (n, n), (name, atomic.shape)
        common.save(f"amfi/{name}_random_density", d)
        for label, density in (("random", d), ("atomic", atomic)):
            h2 = mean_field(g, density)
            anti = np.abs(h2 + h2.transpose(0, 2, 1)).max() / np.abs(h2).max()
            assert anti < 1e-12, (name, label, anti)
            common.save(f"amfi/{name}_{label}_h2e", h2.transpose(1, 2, 0))
        print(f"{name}: n {n}, int2e_p1vxp1 {seconds:.2f} s")


def screening() -> None:
    import spin_states

    out = {}
    for name in spin_states.CASES:
        start = time.perf_counter()
        case = spin_states.build_case(name)
        tree, c = case["tree"], case["mo_active"]
        labels = [s[0] for s in case["states"]]
        one = one_electron(tree)
        elements = sorted({int(z) for z in tree.mol.atom_charges()})
        operators = {
            "one_electron": tuple(one),
            "amfi": operator(tree),
            "molecular_mean_field": molecular_mean_field(tree),
        }
        for z in elements:
            symbol = tree.mol.atom_pure_symbol(
                [int(q) for q in tree.mol.atom_charges()].index(z)
            )
            operators[f"amfi_{symbol}_only"] = tuple(
                one + atomic_blocks(tree, elements={z})
            )
        result = {}
        for op, h_ao in operators.items():
            h_act = tuple(c.T @ hk @ c for hk in h_ao)
            hso = spin_states.hso_matrix(case["gammas"], h_act)
            soc = spin_states.soc_norms(hso, case["sublevels"], case["states"])
            result[op] = {
                f"{a}-{b}": round(
                    float(soc[labels.index(a), labels.index(b)]) * HARTREE_TO_CM, 4
                )
                for a, b in PAIRS
            }
        out[name] = result
        print(f"{name}: screening {time.perf_counter() - start:.2f} s")
        for op, socs in result.items():
            print(f"  {op:22s} " + "  ".join(f"{k} {v:9.4f}" for k, v in socs.items()))
    common.write_json("amfi/screening.json", out)


def main() -> None:
    start = time.perf_counter()
    atoms()
    screening()
    print(f"total: {time.perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()
