#!/usr/bin/env python3
"""The full-ERI RHF gradient's references, and the dense model of its two
tile layouts that settles their conventions (milestone 69, #3202).

Three systems, over this tree's own `data/basis` files handed to PySCF as
explicit shells, spherical: water and benzene in cc-pVDZ, water in cc-pVTZ
(f on O). For each it converges the RHF (`conv_tol` 1e-12, `conv_tol_grad`
1e-10) and writes

- `data/<system>.json`: the atoms (bohr), `nao`, `n_pp`, the shell row cuts,
  the energy, and `two_electron`, the two-electron term of PySCF's exact RHF
  gradient at that density (`grad.rhf.grad_elec`'s `get_veff` term),
  `n_atom x 3`, dE/dR in hartree/bohr;
- `data/<system>_density.npy`: the converged D, `nao x nao`, in the tree's
  AO order and normalization (below).

Then it runs the model of both layouts from `int2e_ip1` over every element
and holds each to `two_electron` within `TOLERANCE`, at two tile budgets.
The model's slots, packing, lines and fold are the README's "Conventions".

For water in cc-pVTZ it also writes two tiles' values for the device tile
tests (`data/h2o_ccpvtz_tiles.json` names them and their ranges).

The tree's AO order is the BSE document's, one shell per contraction column;
for these sets that is PySCF's (asserted). The tree never renormalizes a
contraction (`steps/tests/data/molecule.py`): its function is d times
PySCF's, d the published contraction's norm, so a written D is PySCF's
divided by d_m d_n and a tile element PySCF's times d_m d_n d_l d_s. The
gradient is the same in both.

BLAS and OpenMP are pinned to one thread and nothing run-dependent is
written, so a rerun regenerates every file byte for byte. From the checkout
root:

    uv run --frozen --group tools \\
        experimental/full_eri_gradient/reference/generate.py
"""

from __future__ import annotations

import os

# Before numpy loads its BLAS: one thread, one order of every reduction.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import importlib.util  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy  # noqa: E402
import pyscf  # noqa: E402
from pyscf import gto, lib, scf  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "data"
sys.path.insert(0, str(ROOT / "tools" / "emit"))

from df_reference import libcint_version  # noqa: E402
from scf_reference import BASES, WATER, pyscf_basis  # noqa: E402


def molecule_reference():
    """`steps/tests/data/molecule.py`, as a module: the tree's xyz reader
    (CODATA 2018 bohr) and its contraction norms."""
    path = ROOT / "steps" / "tests" / "data" / "molecule.py"
    spec = importlib.util.spec_from_file_location("molecule_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MOLECULE = molecule_reference()

SYSTEMS = [
    {"name": "h2o_ccpvdz", "atoms": WATER, "basis": "cc-pvdz"},
    {
        "name": "benzene_ccpvdz",
        "atoms": MOLECULE.read_xyz(ROOT / "tests" / "data" / "benzene.xyz"),
        "basis": "cc-pvdz",
    },
    {"name": "h2o_ccpvtz", "atoms": WATER, "basis": "cc-pvtz"},
]

# The acceptance bar (hartree/bohr): the rounding of a dense contraction of
# O(1) terms, far above it, far below any convention's error.
TOLERANCE = 1e-10

# Two tile budgets, bytes per tile: tiling moves only the order of sums.
BUDGETS = (256 * 1024, 4 * 1024 * 1024)

# Values an element of a tile holds: layout A's four slots and layout B's
# two, three directions each.
VALUES = {"a": 12, "b": 6}

COMMAND = (
    "uv run --frozen --group tools experimental/full_eri_gradient/reference/generate.py"
)


def molecule(case: dict) -> tuple[gto.Mole, numpy.ndarray]:
    """PySCF's molecule over the tree's basis file, and d, each AO's
    contraction norm (the tree's function is d times PySCF's)."""
    symbols = {symbol for symbol, _ in case["atoms"]}
    basis = pyscf_basis(BASES[case["basis"]], symbols)
    mol = gto.M(
        atom=[[s, tuple(r)] for s, r in case["atoms"]],
        unit="Bohr",
        basis=basis,
        cart=False,
        verbose=0,
    )
    # The tree's order is the document's, a column a shell; PySCF sorts an
    # atom's shells by l, its general contraction's AOs column-major. The
    # two agree when the document's shells are sorted by l, as here.
    for symbol in symbols:
        ells = [shell[0] for shell in basis[symbol]]
        assert ells == sorted(ells), (case["name"], symbol)
    d = numpy.array(
        [
            n
            for symbol, _ in case["atoms"]
            for n in MOLECULE.contraction_norms(basis[symbol])
        ]
    )
    assert d.size == mol.nao
    return mol, d


def shell_rows(mol: gto.Mole) -> list[int]:
    """The packed rows where each of the tree's shells' row blocks starts,
    and n_pp last: shell s's rows are the pairs whose larger AO is one of
    its functions (`fb-integrals-gpu`'s `shell_rows`)."""
    starts = []
    for b in range(mol.nbas):
        width = 2 * mol.bas_angular(b) + 1
        for c in range(mol.bas_nctr(b)):
            starts.append(int(mol.ao_loc[b]) + c * width)
    nao = mol.nao
    return [a * (a + 1) // 2 for a in starts] + [nao * (nao + 1) // 2]


def pairs(nao: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    """m and n of each packed pair, pidx(m, n) = m (m + 1) / 2 + n, m >= n."""
    m, n = numpy.tril_indices(nao)
    order = numpy.argsort(m * (m + 1) // 2 + n)
    return m[order], n[order]


def pack(density: numpy.ndarray) -> numpy.ndarray:
    """Dp[pidx(l, s)] = D_ls + D_sl (l != s), D_ll on the diagonal."""
    m, n = pairs(density.shape[0])
    return numpy.where(m == n, 1.0, 2.0) * density[m, n]


def slot_tensor(mol: gto.Mole) -> numpy.ndarray:
    """Q[x, m, n, l, s] = I[m, n, l, s] - 1/4 I[m, l, n, s] - 1/4 I[m, s, n, l],
    I = int2e_ip1 = (nabla m n|l s): the G element's derivative on the
    function at its first index is -Q, and every slot is a permutation of
    it (`slots`)."""
    ip = mol.intor("int2e_ip1", aosym="s1")
    q = ip.copy()
    q -= 0.25 * ip.transpose(0, 1, 3, 2, 4)
    q -= 0.25 * ip.transpose(0, 1, 3, 4, 2)
    return q


def slots(q, m, n, rows, cols, which):
    """A tile's slots over rows x cols of packed pairs, each 3 x rows x
    cols: dG[(mn),(ls)]/dR of the centre of the function at that index
    (the derivative, not nabla), G = (mn|ls) - 1/4 (ml|ns) - 1/4 (ms|nl).
    G is symmetric in m, n and in l, s and under the swap of the two pairs,
    so G^n[(mn),(ls)] = G^m[(nm),(ls)] and G^l[(mn),(ls)] = G^m[(ls),(mn)]."""
    nao = q.shape[1]
    flat = q.reshape(3, nao * nao, nao * nao)
    mr, nr = m[rows][:, None], n[rows][:, None]
    mc, nc = m[cols][None, :], n[cols][None, :]
    index = {
        "m": (mr * nao + nr, mc * nao + nc),
        "n": (nr * nao + mr, mc * nao + nc),
        "l": (mc * nao + nc, mr * nao + nr),
        "s": (nc * nao + mc, mr * nao + nr),
    }
    return [-flat[:, i, j] for i, j in (index[w] for w in which)]


def partition(cuts: list[int], budget: int, values: int) -> list[slice]:
    """The packed rows cut at shell row blocks into ranges whose square
    tile holds at most `budget` bytes, a lone block whatever its size."""
    ranges, start, end = [], 0, 0
    for cut in cuts[1:]:
        if end > start and (cut - start) ** 2 * values * 8 > budget:
            ranges.append(slice(start, end))
            start = end
        end = cut
    ranges.append(slice(start, end))
    return ranges


def layout_a(q, m, n, x, ranges):
    """The triangle: v^m, v^n from the tiles at or below the diagonal."""
    vm, vn = numpy.zeros((3, x.size)), numpy.zeros((3, x.size))
    for i, rows in enumerate(ranges):
        for cols in ranges[: i + 1]:
            if rows == cols:
                # Both halves of the square, M^m and M^n whole; the first
                # column of lines alone.
                mm, mn = slots(q, m, n, rows, cols, "mn")
                vm[:, rows] += mm @ x[cols]
                vn[:, rows] += mn @ x[cols]
                continue
            tm, tn, tl, ts = slots(q, m, n, rows, cols, "mnls")
            vm[:, rows] += tm @ x[cols]
            vn[:, rows] += tn @ x[cols]
            vm[:, cols] += x[rows] @ tl
            vn[:, cols] += x[rows] @ ts
    return vm, vn


def layout_b(q, m, n, x, ranges):
    """The whole matrix: v^m, v^n from every tile's M^m and M^n."""
    vm, vn = numpy.zeros((3, x.size)), numpy.zeros((3, x.size))
    for rows in ranges:
        for cols in ranges:
            mm, mn = slots(q, m, n, rows, cols, "mn")
            vm[:, rows] += mm @ x[cols]
            vn[:, rows] += mn @ x[cols]
    return vm, vn


def fold(mol, m, n, x, vm, vn) -> numpy.ndarray:
    """g[A, k] = sum_(mn) Dp_mn ([m on A] v^m_k[mn] + [n on A] v^n_k[mn])."""
    atom = numpy.empty(mol.nao, dtype=int)
    for a, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        atom[p0:p1] = a
    g = numpy.zeros((mol.natm, 3))
    for k in range(3):
        numpy.add.at(g[:, k], atom[m], x * vm[k])
        numpy.add.at(g[:, k], atom[n], x * vn[k])
    return g


def two_electron(mf: scf.hf.RHF, density: numpy.ndarray) -> numpy.ndarray:
    """The two-electron term of PySCF's exact RHF gradient, as `grad_elec`
    forms it: 2 sum_{m on A} V_mn D_mn, V = get_veff (nabla on the bra)."""
    mol = mf.mol
    veff = mf.nuc_grad_method().get_veff(mol, density)
    g = numpy.zeros((mol.natm, 3))
    for a, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        g[a] = 2.0 * numpy.einsum("xij,ij->x", veff[:, p0:p1], density[p0:p1])
    return g


def converged(mol: gto.Mole) -> scf.hf.RHF:
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged
    return mf


def save(name: str, array: numpy.ndarray) -> None:
    numpy.save(OUT / name, numpy.ascontiguousarray(array, dtype="<f8"))


def tiles(case, mol, d, q, m, n, cuts) -> None:
    """Two tiles of water in cc-pVTZ for the device tile tests, in the
    tree's normalization: the diagonal tile of O's f shell's row block, and
    the tile below the diagonal whose rows are the first H's first p
    shell's block and whose columns are the f block."""
    starts = cuts[:-1]
    nao = mol.nao

    def block(ao: int) -> slice:
        index = starts.index(ao * (ao + 1) // 2)
        return slice(cuts[index], cuts[index + 1])

    f_shell = [b for b in range(mol.nbas) if mol.bas_angular(b) == 3]
    assert len(f_shell) == 1 and mol.bas_nctr(f_shell[0]) == 1
    f_rows = block(int(mol.ao_loc[f_shell[0]]))
    p_shell = next(
        b for b in range(mol.nbas) if mol.bas_atom(b) == 1 and mol.bas_angular(b) == 1
    )
    p_rows = block(int(mol.ao_loc[p_shell]))
    assert p_rows.start >= f_rows.stop

    def scale(rows, cols):
        return (d[m[rows]] * d[n[rows]])[:, None] * (d[m[cols]] * d[n[cols]])[None, :]

    written = []
    for name, rows, cols, which in [
        ("f_a", p_rows, f_rows, "mnls"),
        ("f_b", p_rows, f_rows, "mn"),
        ("diagonal", f_rows, f_rows, "mn"),
    ]:
        values = numpy.stack(slots(q, m, n, rows, cols, which)) * scale(rows, cols)
        file = f"{case['name']}_tile_{name}.npy"
        save(file, values)
        written.append(
            {
                "file": file,
                "rows": [rows.start, rows.stop],
                "cols": [cols.start, cols.stop],
                "slots": list(which),
                "shape": list(values.shape),
            }
        )
    doc = {
        "description": "Tile values of water in cc-pVTZ for the device tile "
        "tests, in the tree's AO order and normalization. Each file is a '<f8' "
        "C-order array [slot][direction][row][col] over the tile's packed rows "
        "and cols (pidx(m, n) = m (m + 1) / 2 + n, m >= n); slot w is "
        "dG[(mn),(ls)]/dR of the centre of the function at index w, "
        "G = (mn|ls) - 1/4 (ml|ns) - 1/4 (ms|nl). f_a is layout A's tile below "
        "the diagonal (T^m, T^n, T^l, T^s), f_b the same tile in layout B "
        "(M^m, M^n), diagonal both layouts' diagonal tile (M^m, M^n, both halves)",
        "nao": nao,
        "tiles": written,
    }
    (OUT / f"{case['name']}_tiles.json").write_text(json.dumps(doc, indent=1) + "\n")


def run(case: dict) -> None:
    started = time.perf_counter()
    mol, d = molecule(case)
    mf = converged(mol)
    density = mf.make_rdm1()
    reference = two_electron(mf, density)
    cuts = shell_rows(mol)
    m, n = pairs(mol.nao)
    x = pack(density)
    q = slot_tensor(mol)
    scale = numpy.abs(reference).max()
    gradients = {}
    for budget in BUDGETS:
        for layout, model in (("a", layout_a), ("b", layout_b)):
            ranges = partition(cuts, budget, VALUES[layout])
            g = fold(mol, m, n, x, *model(q, m, n, x, ranges))
            error = numpy.abs(g - reference).max()
            print(
                f"{case['name']}: layout {layout}, {budget} B, {len(ranges)} ranges: "
                f"max |g - PySCF| {error:.2e}, |sum_A g| "
                f"{numpy.abs(g.sum(axis=0)).max():.2e} (max |g| {scale:.2f})"
            )
            assert error < TOLERANCE, (case["name"], layout, budget, error)
            gradients[layout, budget] = g
    for layout in VALUES:
        apart = numpy.abs(gradients[layout, BUDGETS[0]] - gradients[layout, BUDGETS[1]])
        print(f"{case['name']}: layout {layout}, budgets apart {apart.max():.2e}")
        assert apart.max() < TOLERANCE, (case["name"], layout, apart.max())

    save(f"{case['name']}_density.npy", density / numpy.outer(d, d))
    doc = {
        "description": "The converged RHF of one system over this tree's "
        "data/basis file, spherical, and the two-electron term of PySCF's exact "
        "RHF gradient at its density: n_atom x 3 rows, dE/dR in hartree/bohr, "
        "atoms in order, coordinates in bohr, energy in hartree. The density "
        "is <name>_density.npy, in the tree's AO order and normalization",
        "provenance": {
            "pyscf": pyscf.__version__,
            "libcint": libcint_version(),
            "numpy": numpy.__version__,
            "threads": 1,
            "command": COMMAND,
        },
        "name": case["name"],
        "basis": case["basis"],
        "atoms": [
            {
                "symbol": mol.atom_pure_symbol(a),
                "z": int(mol.atom_charge(a)),
                "coord": [float(c) for c in mol.atom_coord(a)],
            }
            for a in range(mol.natm)
        ],
        "nao": int(mol.nao),
        "n_pp": int(x.size),
        "shell_rows": cuts,
        "energy": float(mf.e_tot),
        "two_electron": [[float(v) for v in row] for row in reference],
    }
    (OUT / f"{case['name']}.json").write_text(json.dumps(doc, indent=1) + "\n")
    if case["name"] == "h2o_ccpvtz":
        tiles(case, mol, d, q, m, n, cuts)
    print(f"{case['name']}: {time.perf_counter() - started:.0f} s")


def main() -> None:
    lib.num_threads(1)
    OUT.mkdir(exist_ok=True)
    for case in SYSTEMS:
        run(case)


if __name__ == "__main__":
    main()
