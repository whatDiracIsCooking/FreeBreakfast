#!/usr/bin/env python3
"""The atomic spin-orbit mean field under the X2C picture change (#5640).

The definition (`notes/x2c_amfi.md`): over one atom's uncontracted
primitives, with the atom's own spin-free X2C `X` and `R` and its density
`D` expanded to the primitives (`D_prim = C D Cᵀ`, `C` the contraction),

    h2e^k = Cᵀ Rᵀ Xᵀ [ (α²/2) (J^k − 3/2 K1^k − 3/2 K2^k)[D_prim] ] X R C,

the AMFI block of `amfi.py` over the primitives folded as the small-small
block, exactly as `x2c_soc.py` folds `(pV×p)_k`. `X` and `R` are PySCF's
own for the isolated atom (`x2c._atoms_in_mole` of `sfx2c1e`'s decontracted
molecule, `x2c._x2c1e_xmatrix` and `x2c._get_r`, as `dlu.py` takes them),
the integrals libcint's `int2e_p1vxp1`, computed one bra shell at a time (and
for Au and Tl, `N = 235` and 233, at most `SLICE` functions of the second
index) so the whole `3 N⁴` array is never held.

Writes under `data/x2c_amfi/`, in the tree's AO order and normalization:

- `<case>_random_density.npy`: a seeded random symmetric `D`, `n × n`, for
  O, S, Br (cc-pVDZ), I (x2c-SVPall), Au and Tl (x2c-SVPall-2c, #6168);
- `<case>_random_h2e.npy`: the block at that D, `n × n × 3`, component
  last;
- `<case>_atomic_h2e.npy`: for O, S and Br, the block at the baked SAD
  stamp `data/sad/cc-pVDZ/<Z>.npy` (`fb_io::sad`'s, read as is; I has no
  baked stamp in a carried set);
- `thioformaldehyde_h{x,y,z}_ao.npy`: the molecule's operator, the
  one-electron `x2c_soc` with the atom-diagonal (DLU) X and R plus each
  atom's block at its stamp, `n × n` each;
- `thioformaldehyde_hso_{re,im}.npy`, `thioformaldehyde_soc.npy`: the 8 × 8
  `H^SO` of `spin_states`' CASCI(4,3) states and its SOC_IJ;
- `summary.json`: SOC(S₀, T₁) in cm⁻¹ under this operator, the
  one-electron DLU X2C alone and `amfi.py`'s AMFI (the note's row), rounded
  to 1e-4 cm⁻¹;
- `screening.json` (#6168), not gated: what the mean field removes of the
  one-electron coupling in the valence shell of Br and I (x2c-SVPall), Au
  and Tl (x2c-SVPall-2c), `screening`.

Each run's integral time is printed, not written, so a rerun writes the
same bytes.

From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/x2c_amfi.py
"""

from __future__ import annotations

import time
from functools import reduce
from itertools import pairwise

import common
import numpy as np

OUT = "x2c_amfi"
ATOMS = (
    ("o", "cc-pVDZ"),
    ("s", "cc-pVDZ"),
    ("br", "cc-pVDZ"),
    ("i", "x2c-SVPall"),
    ("au", "x2c-SVPall-2c"),
    ("tl", "x2c-SVPall-2c"),
)
WITH_STAMP = ("o", "s", "br")
SEED = 5640
HARTREE_TO_CM = 219474.6313702
# The most functions of `mean_fields`' second index held at once: past I's
# N, so the smaller atoms take one slice.
SLICE = 120
# The least overlap eigenvalue `screening`'s atomic SCFs keep: the uncontracted
# Au and Tl p sets are dependent past it.
OVERLAP_FLOOR = 1e-8
# `screening`'s atoms: the valence shell's l, and PySCF's electrons per l in
# the crate's aufbau fill where that is not PySCF's own (Au 5d⁹ 6s² against
# 5d¹⁰ 6s¹).
SCREENING = (
    ("br", "x2c-SVPall", 1, None),
    ("i", "x2c-SVPall", 1, None),
    ("au", "x2c-SVPall-2c", 2, [12, 24, 29, 14]),
    ("tl", "x2c-SVPall-2c", 1, None),
)


def mean_fields(xmol, sh0: int, sh1: int, densities) -> list[np.ndarray]:
    """`J − 3/2 (K1 + K2)`, `(3, N, N)`, of `int2e_p1vxp1` over `xmol`'s
    shells `sh0..sh1` (one centre) at each primitive density, one bra shell
    at a time: `J_μν = Σ D_λσ (μν|λσ)`, `K1_μν = Σ D_λσ (μλ|σν)` and
    `K2_μν = Σ D_λσ (σν|μλ)` (`notes/so2e.md`)."""
    a0 = int(xmol.ao_loc[sh0])
    n = int(xmol.ao_loc[sh1]) - a0
    out = [np.zeros((3, n, n)) for _ in densities]
    slices = [sh0]
    for b in range(sh0, sh1):
        if xmol.ao_loc[b + 1] - xmol.ao_loc[slices[-1]] > SLICE:
            slices.append(b)
    slices.append(sh1)
    for b in range(sh0, sh1):
        lo, hi = int(xmol.ao_loc[b]) - a0, int(xmol.ao_loc[b + 1]) - a0
        for t0, t1 in pairwise(slices):
            s = slice(int(xmol.ao_loc[t0]) - a0, int(xmol.ao_loc[t1]) - a0)
            g = xmol.intor(
                "int2e_p1vxp1",
                comp=3,
                shls_slice=(b, b + 1, t0, t1, sh0, sh1, sh0, sh1),
            )
            for m, d in zip(out, densities, strict=True):
                m[:, lo:hi, s] += np.einsum("kmnls,ls->kmn", g, d)
                m[:, lo:hi, :] -= 1.5 * np.einsum("kmlsn,ls->kmn", g, d[s])
                m[:, :, s] -= 1.5 * np.einsum("ksnml,ls->kmn", g, d[:, lo:hi])
    return out


def decontracted(mol):
    """`sfx2c1e`'s decontracted molecule, its contraction `C` and, per
    element symbol, the isolated atom's `X R` (`dlu.py`'s recipe)."""
    from pyscf import scf
    from pyscf.lib import param
    from pyscf.x2c import x2c

    c = float(param.LIGHT_SPEED)
    xmol, contr = scf.RHF(mol).sfx2c1e().with_x2c.get_xmol(mol)
    xr = {}
    for symbol, atom in x2c._atoms_in_mole(xmol).items():
        t = atom.intor_symmetric("int1e_kin")
        s = atom.intor_symmetric("int1e_ovlp")
        v = atom.intor_symmetric("int1e_nuc")
        w = atom.intor_symmetric("int1e_pnucp")
        x = x2c._x2c1e_xmatrix(t, v, w, s, c)
        r = x2c._get_r(s, s + reduce(np.dot, (x.T, t, x)) * (0.5 / c**2))
        xr[symbol] = x @ r
    return xmol, contr, xr


def atom_blocks(tree, atom: int, densities, parts=None) -> list[np.ndarray]:
    """The block of `tree`'s atom `atom` at each tree density (`n_A × n_A`
    over the atom's tree AOs), `(3, n_A, n_A)` each in the tree's order and
    normalization."""
    mol = tree.mol
    xmol, contr, xr = parts if parts is not None else decontracted(mol)
    sh0, sh1, p0, p1 = (int(v) for v in xmol.aoslice_by_atom()[atom])
    _, _, ao0, ao1 = (int(v) for v in mol.aoslice_by_atom()[atom])
    c = contr[p0:p1, ao0:ao1]
    assert not contr[p0:p1, :ao0].any() and not contr[p0:p1, ao1:].any(), (
        "the contraction is atom-diagonal"
    )
    tree_aos = np.nonzero((tree.order >= ao0) & (tree.order < ao1))[0]
    local = tree.order[tree_aos] - ao0
    scale = np.outer(tree.norms[tree_aos], tree.norms[tree_aos])
    primitive = []
    for d in densities:
        d_pyscf = np.zeros((ao1 - ao0, ao1 - ao0))
        d_pyscf[np.ix_(local, local)] = d * scale
        primitive.append(c @ d_pyscf @ c.T)
    m = mean_fields(xmol, sh0, sh1, primitive)
    fold = xr[xmol.atom_symbol(atom)] @ c
    alpha2 = 0.5 / common.light_speed() ** 2
    out = []
    for mk in m:
        h = np.array([alpha2 * fold.T @ g @ fold for g in mk])
        # Antisymmetric to the rounding of the terms the fold sums: they are
        # 8e2 times the result in Tl's contraction, no larger than it to I.
        size = max(
            (alpha2 * np.abs(fold).T @ np.abs(g) @ np.abs(fold)).max() for g in mk
        )
        anti = np.abs(h + h.transpose(0, 2, 1)).max() / size
        assert anti < 1e-12, (tree.case, atom, anti)
        out.append(h[:, local][:, :, local] * scale)
    return out


def stamp(z: int) -> np.ndarray:
    """The baked SAD stamp of element `z` in cc-pVDZ (`amfi.stamp`)."""
    return np.load(common.ROOT / "data" / "sad" / common.BASIS_NAME / f"{z:03d}.npy")


def atoms() -> None:
    rng = np.random.default_rng(SEED)
    for name, basis in ATOMS:
        tree = common.mole(name, "contracted", basis=basis)
        n = tree.nao
        d = rng.standard_normal((n, n))
        d = (d + d.T) / 2
        densities = {"random": d}
        if name in WITH_STAMP:
            atomic = stamp(int(tree.mol.atom_charge(0)))
            assert atomic.shape == (n, n), (name, atomic.shape)
            densities["atomic"] = atomic
        start = time.perf_counter()
        blocks = atom_blocks(tree, 0, list(densities.values()))
        seconds = time.perf_counter() - start
        common.save(f"{OUT}/{tree.case}_random_density", d)
        for label, h in zip(densities, blocks, strict=True):
            common.save(f"{OUT}/{tree.case}_{label}_h2e", h.transpose(1, 2, 0))
        print(
            f"{tree.case}: n {n}, N {atom_blocks_size(tree)}, "
            f"largest |h2e| {np.abs(blocks[0]).max():.3e}, {seconds:.2f} s",
            flush=True,
        )


def atom_blocks_size(tree) -> int:
    from pyscf import scf

    return int(scf.RHF(tree.mol).sfx2c1e().with_x2c.get_xmol(tree.mol)[0].nao)


def one_electron(tree, parts) -> np.ndarray:
    """`Cᵀ (X R)ᵀ (pV×p)_k (X R) C / 2c²` with the atoms' own `X R` on the
    diagonal (`x2c_soc`'s `Source::Atomic(Dlu)`), tree basis, `(3, n, n)`."""
    xmol, contr, xr = parts
    fold = np.zeros((xmol.nao, xmol.nao))
    for atom, (_, _, p0, p1) in enumerate(xmol.aoslice_by_atom()):
        fold[p0:p1, p0:p1] = xr[xmol.atom_symbol(atom)]
    fold = fold @ contr
    g = xmol.intor("int1e_pnucxp")
    h = np.array([fold.T @ gk @ fold for gk in g]) * (0.5 / common.light_speed() ** 2)
    return tree.to_tree(h)


def operator(tree) -> np.ndarray:
    """The molecule's X2C-AMFI operator, `(3, n, n)` in the tree's basis:
    the one-electron term plus each atom's block at its stamp on its
    diagonal."""
    parts = decontracted(tree.mol)
    out = one_electron(tree, parts)
    cache: dict[int, np.ndarray] = {}
    for atom in range(tree.mol.natm):
        z = int(tree.mol.atom_charge(atom))
        _, _, ao0, ao1 = (int(v) for v in tree.mol.aoslice_by_atom()[atom])
        aos = np.nonzero((tree.order >= ao0) & (tree.order < ao1))[0]
        assert np.all(np.diff(aos) == 1)
        if z not in cache:
            cache[z] = atom_blocks(tree, atom, [stamp(z)], parts)[0]
        out[:, aos[0] : aos[-1] + 1, aos[0] : aos[-1] + 1] += cache[z]
    return out


def thioformaldehyde() -> None:
    import amfi
    import spin_states

    name = "thioformaldehyde"
    start = time.perf_counter()
    case = spin_states.build_case(name)
    tree, c = case["tree"], case["mo_active"]
    labels = [s[0] for s in case["states"]]
    parts = decontracted(tree.mol)
    operators = {
        "x2c_amfi": operator(tree),
        "x2c_dlu_one_electron": one_electron(tree, parts),
        "amfi": np.array(amfi.operator(tree)),
    }
    summary = {}
    for label, h_ao in operators.items():
        h_act = tuple(c.T @ hk @ c for hk in h_ao)
        hso = spin_states.hso_matrix(case["gammas"], h_act)
        soc = spin_states.soc_norms(hso, case["sublevels"], case["states"])
        if label == "x2c_amfi":
            for k, axis in enumerate("xyz"):
                common.save(f"{OUT}/{name}_h{axis}_ao", h_ao[k])
            common.save(f"{OUT}/{name}_hso_re", hso.real)
            common.save(f"{OUT}/{name}_hso_im", hso.imag)
            common.save(f"{OUT}/{name}_soc", soc)
        at = labels.index("singlet0"), labels.index("triplet0")
        summary[label] = round(float(soc[at]) * HARTREE_TO_CM, 4)
    common.write_json(f"{OUT}/summary.json", {name: {"soc_s0_t1_cm": summary}})
    print(f"{name}: SOC(S0, T1) {summary}, {time.perf_counter() - start:.2f} s")


def direct_mean_fields(xmol, densities) -> list[np.ndarray]:
    """`mean_fields` over the whole of `xmol` by `scf.jk.get_jk`, which
    contracts each shell quartet as it is formed: `soc_heavy.py`'s three
    contractions."""
    from pyscf.scf import jk
    from soc_heavy import SCRIPTS

    out = jk.get_jk(
        xmol,
        [d for d in densities for _ in SCRIPTS],
        list(SCRIPTS) * len(densities),
        intor="int2e_p1vxp1",
        aosym="s2kl",
        comp=3,
        hermi=0,
    )
    return [out[i] - 1.5 * (out[i + 1] + out[i + 2]) for i in range(0, len(out), 3)]


def primitive_aos(xmol) -> dict[tuple[int, float], np.ndarray]:
    """The AOs of each one-primitive shell of `xmol`, one atom, by its l and
    exponent."""
    return {
        (xmol.bas_angular(b), float(xmol.bas_exp(b)[0])): np.arange(
            xmol.ao_loc[b], xmol.ao_loc[b + 1]
        )
        for b in range(xmol.nbas)
    }


def orthogonal_eigh(f, s, overwrite=False, x=None):
    """`f c = s c e` in the span of `s`'s eigenvectors above `OVERLAP_FLOOR`,
    padded back to `s`'s size with zero vectors at a huge energy: PySCF's own
    removal of a linear dependence returns fewer, which `atom_hf` does not
    take."""
    values, vectors = np.linalg.eigh(s)
    keep = values > OVERLAP_FLOOR
    x = vectors[:, keep] / np.sqrt(values[keep])
    e, c = np.linalg.eigh(x.T @ f @ x)
    dropped = int(np.count_nonzero(~keep))
    return (
        np.append(e, np.full(dropped, 1e12)),
        np.hstack([x @ c, np.zeros((len(s), dropped))]),
    )


def averaged_scf(mol, ell: int, relativistic: bool, configuration=None):
    """The density and the highest occupied `l = ell` shell (`n × (2l + 1)`)
    of PySCF's spherically averaged atomic SCF over `T + V`, or over the
    spin-free X2C core Hamiltonian; `configuration` the electrons per l."""
    from pyscf import scf
    from pyscf.scf import atom_hf

    mf = atom_hf.AtomSphAverageRHF(mol)
    mf.max_memory = 500  # direct: no stored integrals
    mf.conv_tol = 1e-10
    mf.max_cycle = 200
    mf._eigh = orthogonal_eigh
    if configuration is not None:
        table = list(mf.atomic_configuration)
        table[int(mol.atom_charge(0))] = configuration
        mf.atomic_configuration = table
    if relativistic:
        h = scf.RHF(mol).sfx2c1e().get_hcore()
        mf.get_hcore = lambda *_: h
    mf.kernel()
    assert mf.converged, (mol.atom, relativistic, configuration)
    momenta = np.concatenate(
        [[mol.bas_angular(b)] * (2 * mol.bas_angular(b) + 1) for b in range(mol.nbas)]
    )
    of_ell = np.abs(mf.mo_coeff[momenta == ell]).max(axis=0) > 0
    occupied = np.flatnonzero(of_ell & (mf.mo_occ > 0))
    top = occupied[np.argsort(mf.mo_energy[occupied])][-(2 * ell + 1) :]
    assert np.ptp(mf.mo_energy[top]) < 1e-8 and np.ptp(mf.mo_occ[top]) == 0
    return mf.make_rdm1(), mf.mo_coeff[:, top]


def screening() -> None:
    """The splitting `(2l + 1) ζ / 2` of each `SCREENING` atom's valence
    shell under the one-electron X2C term, and the fraction of ζ its block
    removes: `−Σ_k ⟨h1^k, h2e^k⟩ / Σ_k ⟨h1^k, h1^k⟩` over the shell's
    `2l + 1` orbitals, both terms being one number times the angular momentum
    matrices. For each contraction, in the nonrelativistic orbitals
    (`spin_states`' atoms') and the spin-free X2C ones, with the block at the
    nonrelativistic density (`operator`'s kind), and at the X2C one."""
    out = {}
    for name, basis, ell, fill in SCREENING:
        start = time.perf_counter()
        densities, shells = {}, {}
        first = None
        for contraction in common.CONTRACTIONS:
            mol = common.mole(name, contraction, basis=basis).mol
            xmol, contr, xr = decontracted(mol)
            # Both contractions over the first's order of the primitives.
            primitives = primitive_aos(xmol)
            first = first or (xmol, primitives)
            assert primitives.keys() == first[1].keys()
            at = np.concatenate([primitives[key] for key in first[1]])
            contr = contr[at]
            fold = xr[xmol.atom_symbol(0)][np.ix_(at, at)] @ contr
            for kind in ("nonrelativistic", "x2c"):
                d, c = averaged_scf(mol, ell, kind == "x2c")
                densities[contraction, kind] = contr @ d @ contr.T
                shells[contraction, kind] = fold @ c
            if fill is not None:
                d, _ = averaged_scf(mol, ell, False, fill)
                densities[contraction, "aufbau"] = contr @ d @ contr.T
        scf_seconds = time.perf_counter() - start
        fields = direct_mean_fields(first[0], list(densities.values()))
        fields = dict(zip(densities, fields, strict=True))
        nuclear = first[0].intor("int1e_pnucxp")
        result = {}
        for (contraction, kind), v in shells.items():
            h1 = np.array([v.T @ g @ v for g in nuclear])
            zeta = np.sqrt(np.sum(h1**2) / (ell * (ell + 1) * (2 * ell + 1)))
            splitting = (ell + 0.5) * zeta * 0.5 / common.light_speed() ** 2
            row = {"one_electron_cm": round(float(splitting) * HARTREE_TO_CM, 1)}
            for (of, density), field in fields.items():
                if of == contraction:
                    h2 = np.array([v.T @ g @ v for g in field])
                    removed = -float(np.sum(h1 * h2) / np.sum(h1**2))
                    row[f"removed_{density}_density"] = round(removed, 5)
            result[f"{contraction}_{kind}_orbitals"] = row
        out[common.case(name, "l", basis).removesuffix("_l")] = result
        print(
            f"{name}: screening, SCFs {scf_seconds:.1f} s, "
            f"{time.perf_counter() - start:.1f} s in all"
        )
        for label, row in result.items():
            print(f"  {label}: {row}", flush=True)
    common.write_json(f"{OUT}/screening.json", out)


def main() -> None:
    from pyscf.lib import param

    assert float(param.LIGHT_SPEED) == common.light_speed()
    start = time.perf_counter()
    atoms()
    thioformaldehyde()
    screening()
    print(f"total: {time.perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()
