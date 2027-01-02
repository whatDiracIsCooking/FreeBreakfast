"""The (8,8) active space of cyclobutanone: its start, and what it became.

`start` writes `start_sa3/` and `start_sa4/`, each a `casscf_orbitals.npy` and
a `casscf_ci.npy` that `[casscf] start = "input"` reads (`docs/step_files.md`,
"The CASSCF's start"). `table` reads a finished run's files and prints each
active orbital's occupation, populations and extent, and each root's leading
configurations. Neither needs a card.

    OMP_NUM_THREADS=20 python active_space.py start
    OMP_NUM_THREADS=20 python active_space.py table runs/sa3 runs/sa4
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from pyscf import ao2mo, df, fci, gto, lo, scf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GEOMETRY = HERE / "cyclobutanone.xyz"
BASIS, AUX = "aug-cc-pvdz", "aug-cc-pvdz-jkfit"
N_ACTIVE, N_ELECTRONS = 8, 8
HARTREE_EV = 27.211386245988
# The atoms of cyclobutanone.xyz.
OXYGEN, CARBONYL, ALPHAS, BETA = 0, 1, (2, 3), 4
GROUPS = {"O": [0], "C(O)": [1], "Ca": [2, 3], "Cb": [4], "H": list(range(5, 11))}
LABELS = ["sigma1", "sigma2", "pi", "n", "pi*", "3s", "sigma1*", "sigma2*"]


class TreeRows:
    """The tree's AO rows against PySCF's. The tree keeps the basis
    document's shell order, where the diffuse s and p follow the d, and
    PySCF sorts each atom's shells by l; and the tree never renormalizes a
    contraction, so its coefficient is PySCF's over the contraction's norm."""

    def __init__(self, mol: gto.Mole, norms: np.ndarray):
        keys = []
        for atom in range(mol.natm):
            for ell, *rows in mol.basis[mol.atom_symbol(atom)]:
                keys += [(atom, ell)] * ((len(rows[0]) - 1) * (2 * ell + 1))
        self.order = np.array(sorted(range(len(keys)), key=lambda i: keys[i]))
        self.norms = norms[self.order, None]

    def from_tree(self, c: np.ndarray) -> np.ndarray:
        return c[self.order] * self.norms

    def to_tree(self, c: np.ndarray) -> np.ndarray:
        out = np.empty_like(c)
        out[self.order] = c / self.norms
        return np.asfortranarray(out)


def molecule() -> tuple[gto.Mole, gto.Mole, TreeRows]:
    """The molecule, its fitting set's, and the map of their AO rows."""
    path = ROOT / "steps" / "tests" / "data" / "molecule.py"
    spec = importlib.util.spec_from_file_location("molecule", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    mol, aux, norms, _ = module.named(GEOMETRY, BASIS, AUX)
    return mol, aux, TreeRows(mol, norms)


def atomic_orbitals(mol: gto.Mole) -> tuple[np.ndarray, list[tuple[int, int, bool]]]:
    """The meta-Lowdin orthonormal AOs, and each one's atom, l and whether it
    is a core or valence one (else it is a polarization or diffuse one)."""
    valence = {"H": ["1s"], "C": ["1s", "2s", "2p"], "O": ["1s", "2s", "2p"]}
    kinds = []
    for atom, symbol, shell, _ in mol.ao_labels(fmt=None):
        kinds.append((atom, "spdf".index(shell[-1]), shell in valence[symbol]))
    return lo.orth.orth_ao(mol, "meta_lowdin"), kinds


def targets(mol: gto.Mole) -> tuple[np.ndarray, np.ndarray]:
    """The occupied targets (two sigma(C-Ca), pi(CO), n(O)) and the
    antibonding ones (pi*(CO), two sigma*(C-Ca)), of valence AOs."""
    orbitals, _ = atomic_orbitals(mol)
    labels = mol.ao_labels(fmt=None)
    xyz = mol.atom_coords()

    def shell(atom: int, name: str) -> np.ndarray:
        picked = [
            i for i, lab in enumerate(labels) if lab[0] == atom and lab[2] == name
        ]
        return orbitals[:, picked]

    def hybrid(atom: int, other: int, s_share: float) -> np.ndarray:
        along = xyz[other] - xyz[atom]
        along /= np.linalg.norm(along)
        s_part = np.sqrt(s_share) * shell(atom, "2s")[:, 0]
        return s_part + np.sqrt(1 - s_share) * shell(atom, "2p") @ along

    bonding, antibonding = [], []
    for alpha in ALPHAS:
        here, there = hybrid(CARBONYL, alpha, 1 / 3), hybrid(alpha, CARBONYL, 1 / 4)
        bonding.append(here + there)
        antibonding.append(here - there)
    # The carbonyl is along z and the alpha carbons' line along y, so pi is
    # of p_x and the lone pair in the plane of p_y.
    carbon, oxygen = shell(CARBONYL, "2p"), shell(OXYGEN, "2p")
    occupied = [*bonding, carbon[:, 0] + oxygen[:, 0], oxygen[:, 1]]
    virtual = [carbon[:, 0] - oxygen[:, 0], *antibonding]
    return np.array(occupied).T, np.array(virtual).T


def lowdin(c: np.ndarray, s: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(c.T @ s @ c)
    return c @ (v / np.sqrt(w)) @ v.T


def split(space: np.ndarray, wanted: np.ndarray, s: np.ndarray, fock: np.ndarray):
    """`space`'s orbitals nearest `wanted`, each one's share inside it, and
    the rest of the space, canonical in `fock`."""
    inside = space.T @ s @ wanted
    norms = np.einsum("pi,pq,qi->i", wanted, s, wanted)
    share = (inside**2).sum(0) / norms
    near = lowdin(space @ (inside / np.linalg.norm(inside, axis=0)), s)
    u = np.linalg.svd(space.T @ s @ near)[0]
    rest = space @ u[:, wanted.shape[1] :]
    rest = rest @ np.linalg.eigh(rest.T @ fock @ rest)[1]
    return near, share, rest


def active_hamiltonian(mol, aux, core, active):
    """The active space's one- and two-electron integrals, density fitted."""
    density = 2 * core @ core.T
    j, k = df.DF(mol, auxbasis=aux.basis).get_jk(density)
    h = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    h1 = active.T @ (h + j - k / 2) @ active
    with_df = df.DF(mol, auxbasis=aux.basis)
    return h1, ao2mo.restore(1, with_df.ao2mo(active), active.shape[1])


def singlets(h1: np.ndarray, eri: np.ndarray) -> tuple[np.ndarray, list]:
    """The lowest singlets of the active space. More of them than any average
    takes: the molecule has a mirror plane, and a Davidson asked for four
    roots misses the fourth, whose symmetry its first guesses lack."""
    solver = fci.addons.fix_spin_(fci.direct_spin1.FCI(), shift=0.5, ss=0)
    solver.conv_tol, solver.max_cycle, solver.max_space = 1e-11, 500, 80
    solver.nroots = 9
    energies, vectors = solver.kernel(h1, eri, N_ACTIVE, N_ELECTRONS)
    spins = [solver.spin_square(v, N_ACTIVE, N_ELECTRONS)[0] for v in vectors]
    assert max(map(abs, spins)) < 1e-6, f"roots that are no singlets: {spins}"
    return energies, vectors


def start() -> None:
    mol, aux, rows = molecule()
    s = mol.intor("int1e_ovlp")
    mf = scf.RHF(mol).density_fit(auxbasis=aux.basis)
    mf.conv_tol = 1e-11
    print(f"DF-RHF/{BASIS}: {mf.kernel():.9f} hartree")
    n_occ = mol.nelectron // 2
    fock = mf.get_fock()
    occupied, virtual = targets(mol)
    bonding, share, core = split(mf.mo_coeff[:, :n_occ], occupied, s, fock)
    print("occupied targets inside the occupied space:", share.round(3))
    antibonding, share, rest = split(mf.mo_coeff[:, n_occ:], virtual, s, fock)
    print("antibonding targets inside the virtual space:", share.round(3))
    # 3s is the lowest virtual once the antibonding orbitals are taken out.
    active = np.column_stack(
        [bonding, antibonding[:, 0], rest[:, 0], antibonding[:, 1:]]
    )
    orbitals = np.column_stack([core, active, rest[:, 1:]])
    h1, eri = active_hamiltonian(mol, aux, core, active)
    energies, vectors = singlets(h1, eri)
    print("roots at the start:", ((energies - energies[0]) * HARTREE_EV).round(3))
    for roots in (3, 4):
        out = HERE / f"start_sa{roots}"
        out.mkdir(exist_ok=True)
        np.save(out / "casscf_orbitals.npy", rows.to_tree(orbitals))
        ci = np.array([np.asarray(v).ravel() for v in vectors[:roots]]).T
        np.save(out / "casscf_ci.npy", np.asfortranarray(ci))


def orbital_rows(mol, orbitals, occupations) -> list[dict]:
    atomic, kinds = atomic_orbitals(mol)
    s = mol.intor("int1e_ovlp")
    weights = (atomic.T @ s @ orbitals) ** 2
    dipole, square = mol.intor("int1e_r"), mol.intor("int1e_r2")
    rows = []
    for i, occupation in enumerate(occupations):
        c, w = orbitals[:, i], weights[:, i]
        populations = {}
        for group, atoms in GROUPS.items():
            for ell, name in enumerate("spd"):
                picked = [
                    p for p, k in enumerate(kinds) if k[0] in atoms and k[1] == ell
                ]
                populations[f"{group} {name}"] = float(w[picked].sum())
        centre = np.einsum("p,xpq,q->x", c, dipole, c)
        rows.append(
            {
                "occupation": float(occupation),
                "valence": float(sum(w[p] for p, k in enumerate(kinds) if k[2])),
                "spread_bohr2": float(c @ square @ c - centre @ centre),
                "populations": populations,
            }
        )
    return rows


def configurations(ci: np.ndarray, names: list[str]) -> list[tuple[str, float]]:
    """Each spatial configuration's weight, over its determinants, named by
    the electrons it moves out of the closed shell of the first four."""
    strings = fci.cistring.make_strings(range(N_ACTIVE), N_ELECTRONS // 2)
    bits = np.array([[int(x) >> t & 1 for t in range(N_ACTIVE)] for x in strings])
    weights: dict[tuple, float] = {}
    for a, row in enumerate(ci):
        for b, value in enumerate(row):
            key = tuple(bits[a] + bits[b])
            weights[key] = weights.get(key, 0.0) + value**2
    half = N_ELECTRONS // 2
    out = []
    for key, weight in sorted(weights.items(), key=lambda kv: -kv[1])[:3]:
        holes = [names[t] for t in range(half) for _ in range(2 - key[t])]
        particles = [names[t] for t in range(half, N_ACTIVE) for _ in range(key[t])]
        name = (
            f"{','.join(holes)} -> {','.join(particles)}" if holes else "closed shell"
        )
        out.append((name, float(weight)))
    return out


def analyse(run: Path) -> dict:
    """One run's active orbitals and roots.

    Two frames of one active space. The natural orbitals of the averaged
    density are free of any reference. The named frame is the rotation of the
    converged active orbitals nearest the start's, by the polar factor of
    their overlap; its singular values, the cosines of the angles between
    the two spaces, say what was lost: a start orbital rotated out of the
    space leaves one near zero.
    """
    mol, aux, rows = molecule()
    s = mol.intor("int1e_ovlp")
    record = json.loads((run / "casscf.json").read_text())
    n_core, weights = record["n_core"], np.array(record["weights"])
    roots = len(weights)
    window = slice(n_core, n_core + N_ACTIVE)
    orbitals = rows.from_tree(np.load(run / "casscf_orbitals.npy"))
    active = orbitals[:, window]
    assert np.abs(active.T @ s @ active - np.eye(N_ACTIVE)).max() < 1e-8
    first = rows.from_tree(np.load(HERE / f"start_sa{roots}" / "casscf_orbitals.npy"))
    start_active = lowdin(first[:, window], s)
    vectors = np.load(run / "casscf_ci.npy").T.reshape(roots, -1)
    side = round(vectors.shape[1] ** 0.5)
    vectors = vectors.reshape(roots, side, side)
    u, cosines, vt = np.linalg.svd(active.T @ s @ start_active)
    turn = u @ vt
    turned = [
        fci.addons.transform_ci_for_orbital_rotation(c, N_ACTIVE, N_ELECTRONS, turn)
        for c in vectors
    ]
    named = active @ turn
    densities = [fci.direct_spin1.make_rdm1(c, N_ACTIVE, N_ELECTRONS) for c in turned]
    average = np.einsum("r,rtu->tu", weights, densities)
    occupations, natural = np.linalg.eigh(average)
    occupations, natural = occupations[::-1], natural[:, ::-1]
    natural_rows = orbital_rows(mol, named @ natural, occupations)
    for row, column in zip(natural_rows, natural.T, strict=True):
        row["of"] = {
            LABELS[t]: float(column[t] ** 2) for t in np.argsort(-(column**2))[:2]
        }
    named_rows = orbital_rows(mol, named, average.diagonal())
    for row, label, one in zip(named_rows, LABELS, range(N_ACTIVE), strict=True):
        row["label"] = label
        row["overlap_with_start"] = float(named[:, one] @ s @ start_active[:, one])
    energies = np.array(record["energies"])
    # The averaged roots are the lowest of the space, by an independent CI
    # over the converged orbitals, and the next ones say how near a switch is.
    above, _ = singlets(*active_hamiltonian(mol, aux, orbitals[:, :n_core], active))
    above = (above - above[0]) * HARTREE_EV
    mismatch = np.abs(above[:roots] - (energies - energies[0]) * HARTREE_EV).max()
    assert mismatch < 1e-4, f"the averaged roots are not the lowest: {above}"
    dipoles = np.einsum("pt,xpq,qu->xtu", named, mol.intor("int1e_r"), named)
    states = []
    for r, c in enumerate(turned):
        transition = fci.direct_spin1.trans_rdm1(turned[0], c, N_ACTIVE, N_ELECTRONS)
        moment = np.einsum("xtu,tu->x", dipoles, transition) if r else np.zeros(3)
        gap = energies[r] - energies[0]
        states.append(
            {
                "excitation_ev": float(gap * HARTREE_EV),
                "oscillator_strength": float(2 / 3 * gap * moment @ moment),
                "occupations": {
                    label: float(x)
                    for label, x in zip(LABELS, densities[r].diagonal(), strict=True)
                },
                "configurations": configurations(c, LABELS),
            }
        )
    return {
        "energy": record["energy"],
        "gradient_norm": record["gradient_norm"],
        "macro_iterations": record["macro_iterations"],
        "spin_squares": record["spin_squares"],
        "cosines": cosines.tolist(),
        "orbitals": named_rows,
        "natural_orbitals": natural_rows,
        "states": states,
        "next_roots_ev": above[roots : roots + 2].tolist(),
    }


def leading(populations: dict[str, float]) -> str:
    top = sorted(populations.items(), key=lambda kv: -kv[1])[:4]
    return ", ".join(f"{name} {value:.2f}" for name, value in top if value >= 0.05)


def table(runs: list[Path]) -> None:
    for run in runs:
        out = analyse(run)
        (HERE / f"{run.name}.json").write_text(json.dumps(out, indent=1) + "\n")
        print(f"\n## {run.name}\n")
        cosines = ", ".join(f"{x:.3f}" for x in out["cosines"])
        print(
            f"E = {out['energy']:.9f} hartree, gradient norm "
            f"{out['gradient_norm']:.1e}, {out['macro_iterations']} macro iterations. "
            f"Cosines against the start's space: {cosines}.\n"
        )
        print(
            "| Orbital | Occupation | Start | Valence | <r^2>, bohr^2 | Populations |"
        )
        print("|---|---:|---:|---:|---:|---|")
        for row in out["orbitals"]:
            print(
                f"| {row['label']} | {row['occupation']:.3f} "
                f"| {row['overlap_with_start']:.3f} | {row['valence']:.2f} "
                f"| {row['spread_bohr2']:.1f} | {leading(row['populations'])} |"
            )
        print(
            "\n| Natural orbital | Occupation | Valence | <r^2>, bohr^2 | Populations |"
        )
        print("|---|---:|---:|---:|---|")
        for row in out["natural_orbitals"]:
            name = ", ".join(f"{k} {v:.2f}" for k, v in row["of"].items() if v >= 0.05)
            print(
                f"| {name} | {row['occupation']:.3f} | {row['valence']:.2f} "
                f"| {row['spread_bohr2']:.1f} | {leading(row['populations'])} |"
            )
        print("\n| Root | eV | f | Leading configurations |")
        print("|---|---:|---:|---|")
        for r, state in enumerate(out["states"]):
            text = "; ".join(f"{name} {w:.3f}" for name, w in state["configurations"])
            print(
                f"| S{r} | {state['excitation_ev']:.3f} "
                f"| {state['oscillator_strength']:.4f} | {text} |"
            )
        gaps = np.diff([x["excitation_ev"] for x in out["states"]])
        print(f"\nGaps, eV: {', '.join(f'{g:.3f}' for g in gaps)}")
        print(f"Next roots, eV: {', '.join(f'{x:.3f}' for x in out['next_roots_ev'])}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("start")
    commands.add_parser("table").add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "start":
        start()
    else:
        table(args.runs)


if __name__ == "__main__":
    main()
