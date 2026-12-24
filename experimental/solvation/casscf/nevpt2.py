"""SC- and PC-NEVPT2 over the averaged field's Hamiltonian, as a plain
function of the orbitals, one CI vector and `Fbar` (#6403; `../README.md`,
"`nonequilibrium`").

The solvent answers the CASSCF density, so the correlation energy reads the
field through `h + Fbar` alone, which stands for `h` in the Fock matrix the
core and virtuals are canonicalized over (the state's own), in the Dyall
Hamiltonian and in the perturbers. `e2` is that energy at any orthonormal
orbitals, normalized vector and symmetric `Fbar`, stationary or not and at
any geometry the functional is of; `total` is `E_I + g_I + E2_I`.

**To difference it**, hold what does not move: `Integrals.of(functional, mo)`
has the fitted integrals of the orbitals, and its `e2(ci, fock, contraction)`
is the module's `e2`, cheaper by them. `Integrals.canonical(fock, gamma)`
takes any active density, so a state average canonicalizes over its own; its
`blocks` are what `tools/emit/qd_nevpt2_reference.py`'s functions read. Run
it on one thread, `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`: at these sizes
two gain nothing, and on a busy machine cost ten times as much.

Nothing here is a new energy. SC is PySCF's class functions
(`nevpt2_reference.sc_classes`), PC the quasi-degenerate generator's at one
state (`pc_metrics` to `pc_pair`); the integrals and the canonicalization are
`dfnevpt2._ERIS`'s and `casci.canonicalize`'s from one three-index array.

**PC off the stationary point.** With `r = (H_act - e) c`, zero at an
eigenvector, the generator's Dyall matrix `<c|O_a^+ [H, O_b]|c>` is not
symmetric where `r` is not zero, and its symmetric half has a mode of norm
`s` at `|r| / sqrt(s)`: poles, at steps a difference takes. Here it is
`<O_a c|H - e|O_b c>`, the same plus the transition metric from `c` to `r`:
symmetric everywhere, its modes within `H_act`'s spectrum. The two agree at
an eigenvector, and so does any derivative along a path of them; its split
between `Fbar`'s part and the CI vector's does not. SC is PySCF's off the
point too.

**Where it is not smooth**, which `main` measures and `casscf/README.md`
tabulates:

- SC contracts per canonical orbital, so it turns as two close ones turn into
  each other, over a step in `Fbar` of the order of their spacing,
  `Canonical.gap`.
- PC does not see that, but its perturbers grow by one, already normalized,
  when a mode of the metric passes the cut (the generator's, 1e-13 of the
  largest). An active orbital that is all but doubly occupied has such modes
  at every CI displacement, their eigenvalues its square, and the energy
  jumps by 3e-7 or turns over a step of the root of the eigenvalue. `cut`
  raises the cut: at `SMOOTH_CUT` they stay out. That is another energy where
  a mode of the point lies under it.

The active orbitals are never rotated (`cas_natorb=False`'s choice): PySCF's
natural ones mix a doubly occupied active orbital with the core.

Run as a script this prints the README's table:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
        uv run --frozen --group tools python \\
        experimental/solvation/casscf/nevpt2.py
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from collections.abc import Callable
from dataclasses import dataclass

import common
import field
import numpy as np
from pyscf import fci, lib


class _Deferred(types.ModuleType):
    """A module imported when something of it is first read or replaced."""

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(importlib.import_module(self.__name__), name)

    def __setattr__(self, name: str, value) -> None:
        setattr(importlib.import_module(self.__name__), name, value)


HAS_BLOCK2 = importlib.util.find_spec("pyblock2") is not None


def _generators() -> tuple[types.ModuleType, types.ModuleType]:
    """`tools/emit`'s `nevpt2_reference` and `qd_nevpt2_reference`. The first
    imports block2's NEVPT2, whose equations take a minute to derive and
    which may not be installed, for its `block2` alone: it is deferred to the
    first call of that."""
    leaves = ("eri_helper", "icnevpt2_full", "scnevpt2")
    stand_ins = {n: _Deferred(n) for n in (f"pyblock2.icmr.{m}" for m in leaves)}
    if not HAS_BLOCK2:
        packages = ("pyblock2", "pyblock2.icmr")
        stand_ins |= {n: types.ModuleType(n) for n in packages}
    stand_ins = {n: m for n, m in stand_ins.items() if n not in sys.modules}
    sys.modules.update(stand_ins)
    try:
        return tuple(
            importlib.import_module(m)
            for m in ("nevpt2_reference", "qd_nevpt2_reference")
        )
    finally:
        for name in stand_ins:
            del sys.modules[name]


one_state, quasi_degenerate = _generators()

CONTRACTIONS = ("sc", "pc")
# A cut on PC's metric, relative to its largest mode, that no mode of the
# committed points crosses at the steps `casscf/README.md` advises.
SMOOTH_CUT = 3e-8


@dataclass(frozen=True)
class Canonical:
    """The orbitals with the core and virtuals canonical over one Fock
    matrix, and everything two-electron NEVPT2 reads over them."""

    functional: field.Functional
    ncore: int
    ncas: int
    # AO x MO, the active columns as they were given; and the energies, the
    # active ones the Fock matrix's diagonal.
    mo: np.ndarray
    energies: np.ndarray
    # `nevpt2_reference.df_eris`'s, zero in the (cc|aa) and (vv|aa) that no
    # class reads; `h1eff` has h + Fbar.
    eris: dict

    @property
    def gap(self) -> float:
        """The least spacing of two core or two virtual energies, hartree."""
        nocc = self.ncore + self.ncas
        spaces = self.energies[: self.ncore], self.energies[nocc:]
        return min(np.diff(e).min(initial=np.inf) for e in spaces)

    @property
    def blocks(self) -> dict:
        """`qd_nevpt2_reference.integral_blocks`' but for the fit's own, which
        only its files need."""
        nocc = self.ncore + self.ncas
        c, a, v = slice(self.ncore), slice(self.ncore, nocc), slice(nocc, None)
        h, ppaa, papa, pacv, cvcv = (
            self.eris[k] for k in ("h1eff", "ppaa", "papa", "pacv", "cvcv")
        )
        sr = ppaa[v, a].transpose(0, 2, 1, 3)
        return {
            "h1e": h[a, a],
            "h2e": ppaa[a, a].transpose(0, 2, 1, 3),
            "e_core": self.energies[c],
            "e_virt": self.energies[v],
            "h1e_v_Sr": h[v, a] - np.einsum("mbbn->mn", sr),
            "h1e_v_Si": h[a, c],
            "h1e_v_Sir": h[v, c],
            "_h2e_v_Sr": sr,
            "_h2e_v_Si": ppaa[a, c].transpose(0, 2, 1, 3),
            "_cvcv": cvcv,
            "_h2e_v_Sijr": pacv[c].transpose(3, 1, 2, 0),
            "_h2e_v_Srsi": pacv[v].transpose(3, 0, 2, 1),
            "_h2e_v_Srs": papa[v, :, v].transpose(0, 2, 1, 3),
            "_h2e_v_Sij": papa[c, :, c].transpose(1, 3, 0, 2),
            "_h2e_v1_Sir": ppaa[v, c].transpose(0, 2, 1, 3),
            "_h2e_v2_Sir": papa[v, :, c].transpose(0, 3, 1, 2),
        }

    def _casci(self) -> types.SimpleNamespace:
        """What the generators read of a CASCI."""
        electrons, _ = self.functional.case["cas"]
        return types.SimpleNamespace(
            ncore=self.ncore,
            ncas=self.ncas,
            nelecas=(electrons // 2, electrons // 2),
            fcisolver=None,
            mol=self.functional.mol,
        )

    def sc_classes(self, ci: np.ndarray) -> dict[str, float]:
        """Each class's strongly contracted energy."""
        state = self.mo, ci, self.energies
        classes = one_state.sc_classes(self._casci(), state, self.eris)
        return {key: energy for key, (_, energy) in classes.items()}

    def rdms(self, ci: np.ndarray) -> tuple[dict, dict]:
        """The generator's RDMs of `ci`, and its transition ones from `ci` to
        the residual `(H_act - e) ci`, zero at an eigenvector."""
        blocks, casci = self.blocks, self._casci()
        ncas, nelec = casci.ncas, casci.nelecas
        rdms = one_state.rdms(ci, self.eris, self.ncore, ncas, nelec)
        aaaa = blocks["h2e"].transpose(0, 2, 1, 3)
        h2 = fci.direct_spin1.absorb_h1e(blocks["h1e"], aaaa, ncas, nelec, 0.5)
        sigma = fci.direct_spin1.contract_2e(h2, ci, ncas, nelec)
        sigma = np.ascontiguousarray(sigma - np.vdot(ci, sigma) * ci)
        shift = fci.rdm.make_dm123("FCI3pdm_kern_sf", ci, sigma, ncas, nelec)
        # make_dm123's dm1 is <E_qp>, the generator's <E_pq>.
        own = {"dm1": rdms["1"].T, "dm2": rdms["2"], "dm3": rdms["3"]}
        own |= {"f3ca": rdms["f3ca"], "f3ac": rdms["f3ac"]}
        return own, {"dm1": shift[0].T, "dm2": shift[1], "dm3": shift[2]}

    def pc_modes(
        self, ci: np.ndarray, cut: float | None = None
    ) -> dict[str, tuple | None]:
        """Per class with an active index `(y, lambda, gap, pairing, d)`, the
        arguments of `pc_pair` and the metric's size, or None where the
        metric has no positive mode and the class no energy. `cut` is the
        metric's, relative, the generator's if not given."""
        blocks = self.blocks
        rdms, shift = self.rdms(ci)
        metrics = quasi_degenerate.pc_metrics(blocks, rdms, 1.0)
        dyall = quasi_degenerate.pc_dyall(blocks, rdms)
        shifts = quasi_degenerate.pc_metrics(blocks, shift, 0.0)
        out = {}
        for key, (x, h1, gap, pairing) in quasi_degenerate.pc_tuples(blocks).items():
            s, s1 = metrics[key]
            with lib.temporary_env(
                quasi_degenerate, PC_TAU=cut or quasi_degenerate.PC_TAU
            ):
                solved = quasi_degenerate.pc_solve(s, dyall[key] + shifts[key][0])
            if solved is None:
                out[key] = None
                continue
            y = quasi_degenerate.pc_y(x, h1, solved["s"], s1, solved["u"])
            out[key] = y, solved["lambda"], gap, pairing, len(s)
        return out

    def pc_classes(self, ci: np.ndarray, cut: float | None = None) -> dict[str, float]:
        """Each class's partially contracted energy; `Sijrs`, with no active
        index, is SC's."""
        out = {
            key: 0.0 if m is None else quasi_degenerate.pc_pair(m[0], *m[:4])
            for key, m in self.pc_modes(ci, cut).items()
        }
        casci = types.SimpleNamespace(
            mo_energy=self.energies, ncore=self.ncore, ncas=self.ncas, mo_coeff=self.mo
        )
        size = self.ncore * (len(self.energies) - self.ncore - self.ncas)
        eris = {"cvcv": self.eris["cvcv"].reshape(size, size)}
        out["Sijrs"] = float(one_state.nevpt2.Sijrs(casci, eris)[1])
        return out

    def pc_refusals(self, ci: np.ndarray) -> list[str]:
        """The classes `pc_intruder` would refuse, with its reason: a
        denominator at round-off or an amplitude over 1. `pc_classes` is
        evaluated regardless, since a point off the stationary one may have
        them; a result at a stationary point should have none."""
        reasons = {
            key: quasi_degenerate.pc_intruder(m[0], m[1], m[2], m[4])
            for key, m in self.pc_modes(ci).items()
            if m is not None
        }
        return [f"{key}: {reason}" for key, reason in reasons.items() if reason]


@dataclass(frozen=True)
class Integrals:
    """The fitted integrals over one set of orbitals: what neither the CI
    vector nor `Fbar` changes."""

    functional: field.Functional
    mo: np.ndarray
    ncore: int
    ncas: int
    # B[L, p, q], (pq|rs) = sum_L B[L, p, q] B[L, r, s].
    b: np.ndarray
    # The vacuum's h and the core's 2J - K, over the orbitals.
    h: np.ndarray

    @classmethod
    def of(cls, functional: field.Functional, mo: np.ndarray) -> Integrals:
        """At the orthonormal `mo`, AO x MO."""
        overlap = mo.T @ functional.scf.get_ovlp() @ mo
        assert np.abs(overlap - np.eye(len(overlap))).max() < field.NORMALIZED
        electrons, ncas = functional.case["cas"]
        ncore = (functional.mol.nelectron - electrons) // 2
        b = lib.unpack_tril(np.vstack(list(functional.scf.with_df.loop())))
        b = np.matmul(mo.T, np.matmul(b, mo))
        core = b[:, :, :ncore]
        h = mo.T @ functional.hcore @ mo
        h += 2 * np.tensordot(np.einsum("Lcc->L", b[:, :ncore, :ncore]), b, 1)
        h -= np.tensordot(core, core, ((0, 2), (0, 2)))
        return cls(functional, mo, ncore, ncas, b, h)

    def canonical(self, fock: np.ndarray, gamma: np.ndarray) -> Canonical:
        """The core and virtuals canonical over the Fock matrix of the active
        one-particle density `gamma`, `h + fock` its one-electron part."""
        assert np.abs(fock - fock.T).max() < field.NORMALIZED, "Fbar is not symmetric"
        ncore, nocc = self.ncore, self.ncore + self.ncas
        c, a, v = slice(ncore), slice(ncore, nocc), slice(nocc, None)
        h1eff = self.h + self.mo.T @ fock @ self.mo
        active = self.b[:, :, a]
        total = h1eff + np.tensordot(np.tensordot(self.b[:, a, a], gamma, 2), self.b, 1)
        total -= np.tensordot(active @ gamma, active, ((0, 2), (0, 2))) / 2

        nmo = len(total)
        u, energies = np.eye(nmo), np.diag(total).copy()
        for space in (c, v):
            energies[space], u[space, space] = np.linalg.eigh(total[space, space])

        b_pa = np.matmul(u.T, active)
        b_cv = np.matmul(np.matmul(u[c, c].T, self.b[:, c, v]), u[v, v])
        nvirt, naux = nmo - nocc, len(self.b)
        pa, cv = b_pa.reshape(naux, -1), b_cv.reshape(naux, -1)
        aa = b_pa[:, a].reshape(naux, -1)
        papa = (pa.T @ pa).reshape(nmo, self.ncas, nmo, self.ncas)
        ppaa = np.zeros((nmo, nmo, self.ncas, self.ncas))
        ppaa[:, a] = papa[:, :, a]
        ppaa[a] = ppaa[:, a].transpose(1, 0, 2, 3)
        ppaa[c, v] = (cv.T @ aa).reshape(ncore, nvirt, self.ncas, self.ncas)
        ppaa[v, c] = ppaa[c, v].transpose(1, 0, 2, 3)
        eris = {
            "ppaa": ppaa,
            "papa": papa,
            "pacv": (pa.T @ cv).reshape(nmo, self.ncas, ncore, nvirt),
            "cvcv": (cv.T @ cv).reshape(ncore, nvirt, ncore, nvirt),
            "h1eff": u.T @ h1eff @ u,
        }
        mo = self.mo @ u
        return Canonical(self.functional, ncore, self.ncas, mo, energies, eris)

    def state(self, ci: np.ndarray, fock: np.ndarray) -> tuple[Canonical, np.ndarray]:
        """`canonical` over the state's own density, and its vector as
        PySCF's kernels need it: they read a buffer that is not C-contiguous
        as another vector, with no error."""
        assert abs(np.linalg.norm(ci) - 1) < field.NORMALIZED
        ci = np.array(ci, order="C", copy=True)
        electrons, _ = self.functional.case["cas"]
        gamma = fci.direct_spin1.make_rdm1(ci, self.ncas, electrons)
        return self.canonical(fock, gamma), ci

    def classes(
        self,
        ci: np.ndarray,
        fock: np.ndarray,
        contraction: str,
        cut: float | None = None,
    ) -> dict[str, float]:
        """`e2` class by class, by PySCF's names."""
        assert contraction in CONTRACTIONS, contraction
        assert cut is None or contraction == "pc", "SC has no metric to cut"
        canonical, ci = self.state(ci, fock)
        if contraction == "sc":
            return canonical.sc_classes(ci)
        return canonical.pc_classes(ci, cut)

    def e2(
        self,
        ci: np.ndarray,
        fock: np.ndarray,
        contraction: str,
        cut: float | None = None,
    ) -> float:
        """The module's `e2` at these orbitals."""
        return float(sum(self.classes(ci, fock, contraction, cut).values()))


def e2(
    functional: field.Functional,
    mo: np.ndarray,
    ci: np.ndarray,
    fock: np.ndarray,
    contraction: str,
    cut: float | None = None,
) -> float:
    """The NEVPT2 correlation energy, hartree, `contraction` one of
    `CONTRACTIONS`: of `functional`'s molecule and space (its solvent is not
    read), at the orthonormal orbitals `mo`, the normalized alpha x beta
    vector `ci` and the symmetric AO matrix `fock`, `Fbar`. `cut` is PC's
    alone (`SMOOTH_CUT`), the generator's if not given."""
    return Integrals.of(functional, mo).e2(ci, fock, contraction, cut)


def total(
    functional: field.Functional,
    point: field.Point,
    root: int,
    contraction: str,
    cut: float | None = None,
) -> float:
    """`E_I + g_I + E2_I` of root I at `point`, in its own `Fbar`."""
    second = e2(functional, point.mo, point.ci[root], point.fock, contraction, cut)
    return float(point.energies[root] + point.field_energies[root]) + second


# The steps `main` differences at: hartree for `Fbar`, a.u. of field for the
# dipole, radians for the orbitals.
SEED = 6403
STEPS = (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6)


def five_point(f: Callable[[float], float], h: float) -> float:
    """`df/dh` at 0 from `f(+-h)` and `f(+-2h)`, off by O(h^4)."""
    return (8 * (f(h) - f(-h)) - (f(2 * h) - f(-2 * h))) / (12 * h)


def scan(f: Callable[[float], float]) -> tuple[float, list[float]]:
    """`df/dh` at 0 where two neighbouring `STEPS` agree best, and how far
    the five-point difference at each step is from it."""
    values = np.array([five_point(f, h) for h in STEPS])
    best = values[1 + np.argmin(np.abs(np.diff(values)))]
    return float(best), [float(e) for e in np.abs(values - best)]


def displacements(
    functional: field.Functional, point: field.Point, root: int, seed: int
) -> dict[str, Callable]:
    """E2 of `root` as a function of one displacement `h` from `point` and
    `e2`'s last arguments, by name, the rest held:

    - `orbital`: `C exp(h kappa)`, `kappa` drawn from `seed`, of norm 1;
    - `CI`: the vector along a unit `dc` drawn from `seed`;
    - `field`: `Fbar + h u . r`, `u` a unit vector drawn from `seed`;
    - `close pair`: `Fbar` plus `h` in the MO element of the two core or two
      virtual orbitals that set `Canonical.gap`.
    """
    here = Integrals.of(functional, point.mo)
    c, fock = point.ci[root], point.fock
    x = field.random_direction(functional, point, seed)
    kappa, dc = functional.split(x)
    u = np.random.default_rng(seed).standard_normal(3)
    dipole = np.einsum(
        "x,xmn->mn", u / np.linalg.norm(u), functional.mol.intor("int1e_r")
    )
    canonical, _ = here.state(c, fock)
    e, nocc = canonical.energies, canonical.ncore + canonical.ncas
    pairs = [i for i in range(len(e) - 1) if i + 1 not in (canonical.ncore, nocc)]
    pairs = [i for i in pairs if not canonical.ncore <= i < nocc]
    i = min(pairs, key=lambda i: e[i + 1] - e[i])
    left, right = (functional.scf.get_ovlp() @ canonical.mo[:, [i, i + 1]]).T
    pair = np.outer(left, right) + np.outer(right, left)

    def orbital(h, *how):
        moved = point.mo @ field.expm(h * kappa)
        return e2(functional, moved, c, fock, *how)

    def vector(h, *how):
        moved = c + h * dc[root]
        return here.e2(moved / np.linalg.norm(moved), fock, *how)

    return {
        "orbital": orbital,
        "CI": vector,
        "field": lambda h, *how: here.e2(c, fock + h * dipole, *how),
        "close pair": lambda h, *how: here.e2(c, fock + h * pair, *how),
    }


def main() -> int:
    """The README's table: how far the five-point difference is from the
    derivative, step by step."""
    import solve  # noqa: PLC0415  (nothing else here reads its points)

    for name in sys.argv[1:] or [*common.CASES, "skewed_sa2", "skewed_sa3"]:
        functional, point = solve.harness(name, "iefpcm")
        integrals = Integrals.of(functional, point.mo)
        for root, c in enumerate(point.ci):
            canonical, _ = integrals.state(c, point.fock)
            moved = integrals.e2(c, point.fock, "pc", SMOOTH_CUT)
            moved -= integrals.e2(c, point.fock, "pc")
            print(f"{name} root {root}: gap {canonical.gap:.1e}, cut {moved:.1e}")
            along = displacements(functional, point, root, SEED)
            for how in (("sc",), ("pc",), ("pc", SMOOTH_CUT)):
                for key, f in along.items():
                    slope, errors = scan(lambda h, f=f, how=how: f(h, *how))
                    row = " | ".join(f"{e:.0e}" for e in errors)
                    label = how[0] + (" cut" if len(how) > 1 else "")
                    print(f"| {label} | {key} | {slope:.7f} | {row} |", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
