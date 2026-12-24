# `ic_mr_ccsd/`: internally contracted multireference CCSD, a host prototype

icMRCCSD here is |Ψ⟩ = e^T |0⟩ over a CAS reference |0⟩, T the spin-free
singles and doubles in the eight classes of
[`docs/caspt2.md`](../../docs/caspt2.md), orthogonalised, with the
reference's CI vector relaxed (milestone 115). It is state-specific and a
singlet, and it covers the energy only. The spec is
[`note/ic_mr_ccsd.md`](note/ic_mr_ccsd.md).

It is built twice. An oracle in determinants is exact at every order of the
commutator series and checks the second layer: generated terms over the
active space's RDMs, the form a port would take. The milestone settles
which truncation, threshold and operators to build, and what they cost.

This is plain Python over PySCF and numpy on the CPU. It needs no GPU and
no build of this tree, and neither gate runs it. It imports
`tools/emit/caspt2_reference.py` and copies nothing out of it, so a change
in `tools/emit/` may break it, which `experimental/` allows. Run everything
from the repository root with the `tools` dependency group:

```bash
uv sync --frozen --group tools --python 3.13
OMP_NUM_THREADS=2 uv run --frozen --group tools pytest -rs -s experimental/ic_mr_ccsd/test_<module>.py
```

Importing `caspt2_reference` takes about 40 s, because its
`nevpt2_reference` imports block2.

## What is here

One row per module of the milestone; each module's issue fills its own.

| Module | Issue | What |
|--------|-------|------|
| [`note/ic_mr_ccsd.md`](note/ic_mr_ccsd.md) | #5802 | The working spec: the state, the operators and their labels, the metric and its cut, the equations, the truncation order and where the series ends, the solve, the exact limits, the RDM layouts, the names the modules share. |
| [`space.py`](space.py) | #5802 | The determinant space: strings over core, active and virtual orbitals with no cap (or one), E_pq, H, the CAS embedding, in PySCF's order and signs. Against `caspt2_reference.Strings` at the cap: equal entry for entry; H\|c⟩ against PySCF's: at most 2.2e-15 of the norm. H on 245,025 determinants: 0.06 s, in under 0.1 GB. |
| `outside/` | #5803 | not built yet |
| [`states.py`](states.py) | #5804 | `load(name)`: the twelve cases, built once and cached, and the row functions a later curve is made with. E_ref and E_FCI against `apply_h`: at most 1.7e-13; the pair LiH + H2 at 100 angstrom against its fragments: 6e-11. The two-electron and two-hole cases' singlet spaces are spanned by the CAS and one and two excitations (55 of 55, 6 of 6). |
| [`operators.py`](operators.py) | #5805 | The manifold (classes, labels, weights), every τ_ρ\|c⟩, T, T† and e^(±T) on a state, and all ⟨c\|τ_ρ†\|x⟩ at once (`project_t`), the raw residual's form. T is split by spin into two matrices over strings and one contraction over generator pairs. On 245,025 determinants T takes 0.02 to 0.04 s, a whole e^T 0.2 to 0.4 s and `project_t` 0.01 to 0.02 s; the functions equal `caspt2_reference`'s bit for bit after `Sr`'s δ term. |
| [`rdm.py`](rdm.py) | #5806 | The active RDMs to rank 6 in both layouts, each one product of half-rank vectors, and the map between them. PySCF's to 1.4e-14 at ranks 1 to 4, every identity of ranks 5 and 6 to 2.2e-13. Γ5 and Γ6 of CAS(6,4) take 9 ms and 0.10 s; Γn is zero past the electron count, so both are at CAS(4,4). |
| [`wick.py`](wick.py) | #5807 | The spin-free generator algebra: products, commutators, and `reduce` to merged terms over the normal-ordered RDMs, or with `operator=True` over active operators; `evaluate` computes a list. Against determinants, up to ⟨0\|τ† [[H, T], T]\|0⟩: at most 3e-15 of the norm. Every projection class with every pair of T classes generates in 8 s, and the highest rank at order 2 is 5. |
| [`metric.py`](metric.py) | #5808 | The metric over two core and two virtual representatives, which is all of it (`raw_metric`), and the note's sequential scheme over that or any other source of the same blocks (`orthogonalise`); `basis` is both, with the kept counts, the spectra and the maps. The raw blocks equal `caspt2_reference`'s to 1.3e-15 and XᵀSX = 1 to 1e-11 on water's CAS(4,4) dimensions. A rebuild takes about 0.01 s there and 0.05 s for N2 STO-3G CAS(6,6). |
| [`hbar.py`](hbar.py) | #5809 | H̄\|c⟩, exact or cut at commutator order n, the energy, the raw residual and H_eff. The series is multiplied out, n + 1 products with H at order n, and each projection leaves out the powers of T it cannot see; the terminating order equals e^(−T) H e^T to 1e-14. On 245,025 determinants a raw residual takes 0.1, 0.2 and 0.3 s at orders 1, 2 and exact; H_eff over the 400 determinants of a CAS(6,6) takes 18 s on 213,444. |
| [`terms/metric.py`](terms/metric.py), [`terms/energy.py`](terms/energy.py) | #5810 | The generated metric (53 terms, rank 3 at most) and energy (7, 67 and 390 terms at orders 0, 1 and 2, ranks 2, 3 and 4), committed in `terms/data/` and rewritten by either module run as a script. `terms/lists.py` is what `terms/` shares: the list files, the census, the evaluation from (space, ci, h, g, amps), which needs no determinant outside the CAS. Against determinants on (2, 4, 3) with CAS(4,4): every block to 9e-16, every order to 9e-16. |
| [`solve.py`](solve.py), the amplitudes | #5811 | `amplitudes`: the orthogonal residual to 1e-10 at a fixed c, by a diagonal update and DIIS; the loop (`converge`) takes its equations as an object, so another layer can pass its own. With no active orbital, and with full or empty ones, it is PySCF's CCSD to 3e-12 hartree. Water's CAS(2,2) and CAS(4,4) take 23 and 25 iterations, 8 and 14 s; `h2o_631g_cas44_random` does not converge at its own c, which is no CAS root, and does at the root. |
| [`terms/residual.py`](terms/residual.py), orders 0 and 1 | #5812 | The generated raw residual, 69 terms at order 0 and 3,489 at order 1, split by the projection's operator and the amplitudes' class. The highest rank is 3 at order 0 and 4 at order 1, in `Sr` and `Si` alone; a whole regeneration takes 0.3 s. At order 1 every class equals `hbar.raw_residual` to 1.1e-14 of its norm, on a random CAS(4,4) and on `h2o_631g_cas22`. |
| [`solve.py`](solve.py), the relaxation | #5813 | `icmrccsd`: the amplitudes and c, the root of H_eff, until both stand still, from the CAS root; `start` takes an earlier result. Where the singles and doubles span the space (stretched H2, HeH2) it is FCI to 3e-13 hartree, from a random c too. Water's CAS(4,4) takes 7 macro-iterations, 52 updates and 29 s, and ends 1.08e-3 hartree above FCI. |
| [`terms/residual.py`](terms/residual.py), order 2 | #5814 | ⟨0\|τ† [[H, T], T]\|0⟩ / 2 for every projection and every pair of T classes: 84,479 terms, generated in 7 s, the lists gzipped where large. The highest rank is 5, in `Sr` and `Si` alone, and [`results/census/`](results/census/residual.json) has every class's count, rank and naive powers at orders 0 to 2. Every class equals `hbar.raw_residual` to 1.3e-14 of its norm at CAS(4,4) and at CAS(6,4), where the rank-5 terms are not zero; one whole evaluation there takes 18 s, and 8 s once its contraction orders are known. |
| [`terms/heff.py`](terms/heff.py) | #5815 | The generated H_eff as an operator of the active space: 7, 67 and 390 terms at orders 0, 1 and 2, of body rank 2, 3 and 4 at most, dense over the CAS determinants or applied to a CI vector, with no determinant outside the CAS. Against `hbar.heff` on (2, 4, 3) with CAS(4,4) and CAS(6,4): 1.5e-15 of the norm. At `h2o_631g_cas44`'s dimensions the dense matrix takes 5 ms at order 1 and 25 ms at order 2. |
| [`truncation.py`](truncation.py) | #5816 | The relaxed energy at every pair of orders (residual, energy) on eight cases, water's symmetric stretch to three times the equilibrium among them. The lowest pair within 1e-4 hartree of the exact order on every case is (2, 2), 7.5e-5 at worst; within 1e-5 it is (3, 2), 2.4e-6 at worst, and no energy order helps a second-order residual there. Both worst cases are water at its equilibrium in CAS(4,4); (4, 4) is exact to 3.3e-9 and the terminating (8, 4) to 1e-12 ([`results/truncation/`](results/truncation)). |
| `threshold.py` | #5817 | not built yet |
| [`extensivity.py`](extensivity.py) | #5819 | Size consistency: E(pair) − E(A) − E(B) with the plain doubles and with the generalised-normal-ordered ones (`metric.basis`'s `gno`). They are one method, T and X the same, wherever the cut keeps every single and the same functions. At the default cut both errors are −6.0e-11 hartree at orders 1, 2 and exact on LiH + H2 at 100 Å (the fit's own is 7e-11) and under 1e-12 on pairs with no interaction, both active. At η = 0.1 the plain form errs by up to 1.9e-6, the shifted one with an absolute cut by nothing: the port should keep the plain T, and cut the shifted metric at a fixed 2η. |
| `benchmark.py` | #5820 | not built yet |
| [`contracted.py`](contracted.py) | #5821 | `icmrccsd` at order 1 or 2 from the generated terms alone, in `solve.py`'s own loop, with no determinant outside the CAS; the residual's lists are regrouped so that a shared tensor is multiplied once, about five times faster than term by term at order 2 with active orbitals. Relaxed, on the CAS(2,2), CAS(0,0) and CAS(4,4) cases, it is `solve.icmrccsd` to 1.2e-13 hartree, with equal kept counts and macro-iterations. One residual evaluation in determinants and contracted, seconds at orders 1 / 2: `h2o_631g_cas22` 0.098 / 0.17 and 0.023 / 0.74, `lih_str_631g_cas22` 0.004 / 0.006 and 0.022 / 0.95, `h2o_631g_cas00` 0.069 / 0.16 and 0.001 / 0.002, `h2o_631g_cas44` 0.12 / 0.24 and 0.031 / 1.2. |
| [`cost.py`](cost.py) | #5823 | Every term's best contraction order with g = B Bᵀ, checked against `wick.evaluate` to 2.7e-15, and what the lists share, in [`results/cost/`](results/cost/model.json). The leading scaling is N⁶ at both orders, nc² nv⁴ at order 1 and nc³ nv³ at order 2, and `contracted.py` makes some 1,800 and 54,000 products an evaluation. RDMs a port needs: Γ1 to Γ3 and the all-active contracted Γ4 (`fb-ci`'s dm1 to dm3, f3ca, f3ac), and, not built today, Γ4 contracted with integrals that have one or two core or virtual labels (order 1), Γ4 and Γ5 contracted with amplitude-dressed operators at every iteration (order 2), and H_eff's three-body (order 1) and four-body (order 2) active operator on a CI vector; the full Γ4 and Γ5 never, Γ6 not at all. The issue's bar on the measured time, an exponent in nv within 0.5 of the leading 4 on water (nv = 7, 12, 18) at order 1, is not met: it is 0.27, a fixed cost per product dominating at these sizes, where the multiplications go as nv^2.4; the nv⁴ products alone take nv^4.2 inside the residual out to nv = 73 and nv^4.7 by themselves out to 95. |
| `note/verdict.md`, `note/design.md` | #5824 | not built yet |
