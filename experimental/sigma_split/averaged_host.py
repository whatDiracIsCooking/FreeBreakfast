"""What a product that reads a singlet part alone does to the CI solvers.

A host model over PySCF's full-layout product (`averaged.md`, "The rounding
a compressed product cannot see"): the Davidson and the response's CG at
decapentaene's committed SA(2)-CAS(10,10) point, both by the diagonal
averaged over each configuration, with today's product and with one that
reads its input's singlet part alone, as a product over the pivots does, and
each with its new vectors put back in the singlets or not. No kernel of the
tree runs, and the counts are not the crates': run by hand,

    uv run --group tools python experimental/sigma_split/averaged_host.py
"""

import sys
from pathlib import Path

import numpy as np
from pyscf import gto, scf
from pyscf.fci import cistring, direct_spin1, spin_op

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "steps" / "tests" / "data"))
import molecule as ref  # noqa: E402

N_CORE, N_ACT, NELEC = 31, 10, (5, 5)
N_STRINGS = 252
SHAPE = (N_STRINGS, N_STRINGS)
FLOOR = 1e-3
SUBSPACE = 32
MOST = 300


def integrals():
    """(e_core, h_eff, (tu|vw), the roots) at the committed point."""
    data = ROOT / "mcscf" / "gpu" / "tests" / "data"
    lines = (ROOT / "tests/data/decapentaene.xyz").read_text().splitlines()[2:]
    atoms = [(w[0], tuple(map(float, w[1:4]))) for w in map(str.split, lines) if w]
    basis = {}
    for name, directory in [("cc-pvdz", "basis"), ("cc-pvdz-jkfit", "aux_basis")]:
        document = ref.bse_document(name, directory)
        basis[directory] = {s: ref.basis_from_bse(document, s) for s in "CH"}
    mol = gto.M(atom=atoms, basis=basis["basis"], cart=False, verbose=0)
    norms = [n for s, _ in atoms for n in ref.contraction_norms(basis["basis"][s])]
    c = np.load(data / "coupled_decapentaene_c.npy") * np.array(norms)[:, None]
    mf = scf.RHF(mol).density_fit(auxbasis=basis["aux_basis"])
    core, active = c[:, :N_CORE], c[:, N_CORE : N_CORE + N_ACT]
    density = 2 * core @ core.T
    j, k = mf.get_jk(mol, density)
    h = mf.get_hcore()
    fock = h + j - k / 2
    e_core = mol.energy_nuc() + 0.5 * np.sum(density * (h + fock))
    eri = mf.with_df.ao2mo((active,) * 4, compact=False)
    roots = np.load(data / "coupled_decapentaene_ci.npy")
    roots = roots.ravel(order="F").reshape(2, *SHAPE)
    return e_core, active.T @ fock @ active, eri.reshape((N_ACT,) * 4), roots


def even(x):
    """The part even under the spin swap, all a packed vector holds."""
    return (x + x.T) / 2


def singlet(x):
    """The singlet part of x: of an even x, S = 2 and 4 taken out."""
    x = even(x)
    for s in (2, 4):
        x = x - spin_op.contract_ss(x, N_ACT, NELEC) / (s * (s + 1))
    return x


def configurations():
    """Each determinant's configuration, flattened."""
    strings = np.array([int(s) for s in cistring.make_strings(range(N_ACT), 5)])
    both, one = strings[:, None] & strings, strings[:, None] ^ strings
    return np.unique((both << N_ACT | one).ravel(), return_inverse=True)[1]


def averaged(diagonal, of):
    """The mean of `diagonal` over each configuration."""
    mean = np.bincount(of, diagonal.ravel()) / np.bincount(of)
    return mean[of].reshape(SHAPE)


def davidson(product, d, start, bar, back):
    """`fb_ci::solver`'s block and subspace: sweeps, products, residuals."""

    def each(f, block):
        return np.array([f(v.reshape(SHAPE).copy()).ravel() for v in block.T]).T

    k, d = len(start), d.ravel()
    v = np.linalg.qr(start.reshape(k, -1).T)[0]
    av, products = each(product, v), k
    for sweep in range(1, MOST + 1):  # noqa: B007
        g = v.T @ av
        w, y = np.linalg.eigh((g + g.T) / 2)
        x, ax = v @ y[:, :k], av @ y[:, :k]
        r = ax - x * w[:k]
        size = np.linalg.norm(r, axis=0)
        if (size[:2] <= bar).all():
            break
        e = d[:, None] - w[:k]
        t = r / np.copysign(np.maximum(abs(e), FLOOR), e)
        t = each(singlet if back else even, t[:, size > bar])
        if v.shape[1] + t.shape[1] > SUBSPACE:
            v, av = x, ax
        for _ in range(2):
            t = t - v @ (v.T @ t)
        t = each(even, np.linalg.qr(t)[0])
        products += t.shape[1]
        v, av = np.hstack([v, t]), np.hstack([av, each(product, t)])
    return sweep, products, size[:2].max()


def cg(product, energy, roots, b, d, back):
    """One root's response solve: sweeps, and the residual at its end."""

    def off(x):
        return x - sum(np.sum(c * x) * c for c in roots)

    m = 1 / np.maximum(abs(d - energy), FLOOR)
    x, r = 0 * b, b.copy()
    z = m * r
    p, rz = z, np.sum(r * z)
    for sweep in range(1, MOST + 1):  # noqa: B007
        q = off(p)
        q = even(off(product(q) - energy * q))
        step = rz / np.sum(p * q)
        x, r = x + step * p, r - step * q
        r = singlet(r) if back else r
        if np.linalg.norm(r) <= 1e-10:
            break
        z = m * r
        before, rz = rz, np.sum(r * z)
        p = z + rz / before * p
    return sweep, np.linalg.norm(r)


def main():
    e_core, h_eff, eri, roots = integrals()
    roots = np.array([singlet(c) for c in roots])
    two = direct_spin1.absorb_h1e(h_eff, eri, N_ACT, NELEC, 0.5)

    def full(x):
        """H x with the solver's penalty on <S^2>, zero on a singlet."""
        h = direct_spin1.contract_2e(two, x, N_ACT, NELEC)
        return h + e_core * x + penalty * spin_op.contract_ss(x, N_ACT, NELEC)

    def blind(x):
        return full(singlet(x))

    of = configurations()
    own = direct_spin1.make_hdiag(h_eff, eri, N_ACT, NELEC).reshape(SHAPE) + e_core
    mean = averaged(own, of)
    # S^2's diagonal, half the open orbitals.
    strings = [int(s) for s in cistring.make_strings(range(N_ACT), 5)]
    half = np.array([[(p ^ q).bit_count() / 2 for q in strings] for p in strings])
    bar = 1e-12 * abs(own + half).max()

    # The crate's start: three lowest determinants and 1/(d - lowest).
    lowest = np.argsort(np.where(np.tri(N_STRINGS), own + half, np.inf).ravel())[:3]
    start = np.zeros((4, *SHAPE))
    for v, at in zip(start, lowest, strict=False):
        v.flat[at] = 1
        v[:] = even(v)
    shifted = mean + half
    start[3] = 1 / np.maximum(shifted - shifted.min(), FLOOR)
    start[3][np.any(start[:3] != 0, axis=0)] = 0
    start = np.array([v / np.linalg.norm(v) for v in map(singlet, start)])

    cases = [("full", full, False), ("full", full, True)]
    cases += [("singlet part", blind, False), ("singlet part", blind, True)]
    penalty = 1.0
    for name, product, back in cases:
        sweeps, products, r = davidson(product, shifted, start, bar, back)
        print(
            f"Davidson, product of the {name}, put back {back}: "
            f"{sweeps} sweeps, {products} products, |r| {r:.1e} of {bar:.1e}"
        )
    penalty = 0.0  # The response's operator has none.
    h1 = np.random.default_rng(2).normal(size=(N_ACT, N_ACT))
    h1 = h1 + h1.T
    for root, c in enumerate(roots):
        b = direct_spin1.contract_1e(h1, c, N_ACT, NELEC)
        b = singlet(b - sum(np.sum(q * b) * q for q in roots))
        b /= np.linalg.norm(b)
        energy = np.sum(c * full(c))
        for name, product, back in cases:
            sweeps, r = cg(product, energy, roots, b, mean, back)
            print(
                f"CG, root {root}, product of the {name}, put back {back}: "
                f"{sweeps} sweeps, |r| {r:.1e}"
            )


if __name__ == "__main__":
    main()
