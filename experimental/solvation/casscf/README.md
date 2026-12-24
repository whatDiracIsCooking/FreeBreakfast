# `casscf/`: the CASSCF in the state-averaged solvent field

The Python half of the crate's second round (milestone 117) and of its
third (128): the CASSCF
converged in the averaged field of
[`../README.md`](../README.md#nonequilibrium)'s `nonequilibrium` section,
each root's nuclear gradient and the coupling between two roots, so that
each term that section derives is held to a finite difference. Plain Python
over PySCF and numpy, no GPU, no build. The formulas stay in that README;
here is what each module does and what it measured. What the numbers mean
for the port is in [`../README.md`](../README.md#the-second-round-5896),
there and in "The third round".

## Running it

From the repository root:

```bash
OMP_NUM_THREADS=2 uv run --frozen --group tools pytest -rs -s experimental/solvation/casscf/
```

The modules import each other by name, so they run from any directory, but
in a pytest process of their own: other `experimental/` directories have a
`common.py` too. Nothing here is in `testpaths`, so no gate runs it.

## The cases

| Case | Space | Weights | Vacuum energies, hartree |
|------|-------|---------|--------------------------|
| `water` | CAS(4,4) | 1 | −76.0778358 |
| `formaldehyde` | CAS(4,3) | 0.5, 0.5 | −113.9049289, −113.7550788 |
| `skewed_sa2` | CAS(4,3) | 0.5, 0.5 | −113.9029154, −113.7583383 |
| `skewed_sa3` | CAS(4,3) | 1/3 each | −113.8486935, −113.7406544, −113.5468432 |
| `skewed_sa2_unequal` | CAS(4,3) | 0.7, 0.3 | −113.9055084, −113.7543356 |
| `skewed_sa3_unequal` | CAS(4,3) | 0.5, 0.3, 0.2 | −113.9013526, −113.7525067, −113.4501539 |

cc-pVDZ over cc-pVDZ-JKFIT, spherical, at the geometries of
`tools/emit/casscf_gradient_prototype.py`; C-PCM and IEF-PCM in water
(ε = 78.3553). `common.frontier_pair(name)` adds the CAS(2,1) of a molecule
of `../reference/data/scf/`, one determinant, whose energy is the RHF's.

The last four are `common.SKEWED`, formaldehyde with no symmetry
(`casscf_nac_reference.py`'s `FORMALDEHYDE_SKEW`), for the third round: the
second round's tests run over the first two alone, `common.CASES`. Their
points in the field are written and read as the others' are,
`solve.harness("skewed_sa3", "iefpcm")`.

## The modules

Each has its test, `test_<module>.py`. The line under a module's row is
what it measured.

| Module | What | Issue |
|--------|------|-------|
| `common` | The cases, their vacuum CASSCF, PySCF's `PCM` over them, and the imports of `tools/emit`'s gradient and coupling generators | #5896 |
| | Energies within 1.8e-13 hartree of `casscf_gradient.json`'s; 2.5e-12 between two starts (orbitals turned by a seeded κ of norm 0.05); CAS(2,1) at the DF-RHF's orbitals 3.8e-13 from the RHF goldens. 14 tests in 80 s, the formaldehyde CASSCF 35 s of it | |
| `field` | The state-averaged functional at any orbitals and CI vectors, and its gradients | #5897 |
| | At seeded random points the gradient is `E_SA`'s central difference to 1.3e-8 relative (bar 1e-7; `K⁻¹R v` for `q_sym` misses IEF-PCM's by 2.3e-6 and 9.3e-6), and CAS(2,1) at the solvated RHF's orbitals is its energy to 5.3e-13 hartree. Its CASSCF has no `fix_spin_`, whose penalty enters `gen_g_hop`'s gradient at a spin-mixed vector. `gradient_from` is the gradient to difference for a second derivative: the displaced point's own differs by a commutator off a stationary point. 22 tests in 70 s on a shared box, over half of it the vacuum CASSCFs | |
| `explicit` | The field's explicit nuclear derivative, a function of two densities | #5898 |
| | Both forms are their values' central difference at fixed AO densities (five-point, 1e-4 bohr) to 2.3e-11 of the largest element (bar 1e-7); at one density PySCF's gradient to 6.9e-17 hartree/bohr; the atoms sum to under 1.5e-14. 12 tests in 72 s on a shared box | |
| `solve` | The CASSCF converged in the averaged field; writes `data/`, the points every later module reads | #5900 |
| | Gradient at the written points at most 3.1e-11; two starts within 2.3e-13 hartree; CAS(2,1) 5.7e-13 from the solvated RHF. Newton steps from the vacuum CASSCF's point to \|g\| < 1e-10: water 10 (C-PCM) and 9 (IEF-PCM), formaldehyde 11, each step a factor of 10 (water) or 6 (formaldehyde); with `K(dD̄)` in the step 3 everywhere, quadratic. After the field's resets, \|g\| about 1e-6: 5 without, 1 with. Water's two correlating natural occupations are 2.5e-6 apart, so its canonical active orbitals are not to be compared between runs. 22 tests in 200 s and `solve.py` 160 s, on a shared box | |
| `hessian_vector` | The functional's second derivative on a vector, with the solvent's kernel | #5901 |
| | At seeded random points `H b` is the gradient's central difference to 9.6e-12 relative (bar 1e-6), 1.7e-3 to 2.4e-3 away without the kernel; symmetric to 9.3e-15. The CI block between two roots is exactly zero without the kernel, up to 2.5e-3 with it. 12 tests in 97 s on a shared box, most of it the vacuum CASSCFs | |
| `source` | One root's right-hand side, the CI source of every root included | #5902 |
| | At seeded random points each root's source is the central difference of `E_I + g_I` to 3.9e-9 relative (bar 1e-7), and the pair's that of `⟨I\|H + F̄ − e\|J⟩` to 3.0e-10. Without the kernel's CI rows formaldehyde's roots miss by 4.3e-2 and 7.0e-2; without `K(D_IJ)` the pair by 5.9e-2. 14 tests in 44 s, most of it the vacuum CASSCFs | |
| `gradient` | Each root's nuclear gradient | #5903 |
| | Each root's gradient is the five-point difference (5e-4 bohr, estimate at most 4.6e-8) of the re-converged `E_I + g_I` to 5.9e-10 hartree/bohr (bar 1e-6), every case and method. On formaldehyde it misses by 6.9e-5 without `K` in the Z-vector's operator, 4.7e-5 without the CI source, and 2.4e-4 without the overlap's derivative through `D̄`. The atoms sum to under 4.9e-14. 14 tests in 211 s on a shared box; `gradient.py` 31 s | |
| `coupling` | The nonadiabatic coupling between two roots | #5904 |
| | Formaldehyde's ⟨I\|dJ/dR⟩ is the five-point difference of the overlaps to 3.1e-9 bohr⁻¹ (bar 1e-6), both orders, C-PCM and IEF-PCM; antisymmetric to 7.8e-16. Without `K(D_IJ)` on the right-hand side it misses by 7.3e-4, and the overlap's derivative through `D̄` is 6.7e-4 of its 4.4e-2. The Z-vector is solved off every averaged root, the right-hand side and the operator projected before and after; without that a Krylov solve leaves a component there that its residual does not show, and the coupling was 1.1e-4 bohr⁻¹ off. Equal weights only: others are refused. With no solvent its parts are PySCF's to 1.7e-14. 9 tests in 233 s on a shared box | |
| `unequal` | A root's gradient and a coupling at unequal fixed weights | #6401 |
| | Skewed formaldehyde, two and three roots: gradients 2.4e-8 hartree/bohr and couplings 6.3e-8 bohr⁻¹ from their differences, the three-point difference's own truncation. A coupling solved off the roots' turns misses by up to 7.5e-3. 17 tests in 346 s | |
| `dynamic` | The dynamically weighted CASSCF converged in its own averaged field | #6402 |
| | The gradient 6.4e-14 at the written points, the weights their energies' to 2.6e-14; 3 + 4 steps at β = 3 and 4 + 5 at 10, against 11 and 20 settings of the weights from outside; Newton alone finds a saddle. 37 tests in 6 min | |
| `dynamic_gradient` | A root's gradient under dynamic weights | #6408 |
| | 9.0e-10 hartree/bohr from the difference; without the field the weights move, 2.6e-5 to 2.1e-3. 16 tests in 293 s | |
| `dynamic_coupling` | The coupling under dynamic weights | #6412 |
| | 1.6e-10 bohr⁻¹ from the difference; without the weights' response up to 3.6e-2. 10 tests in 324 s | |
| `nevpt2` | SC- and PC-NEVPT2 energies over the averaged field's Hamiltonian | #6403 |
| | SC 5.2e-15 hartree from PySCF's in the field, PC 7.2e-12 from block2's; the steps every later module differences at. 55 tests in 110 s | |
| `nevpt2_response` | The correlation density in the field's source, on relaxed dipoles | #6409 |
| | Relaxed dipoles 1.2e-8 a.u. from the difference; without `K(D⁽²⁾)` 1.4e-2 on formaldehyde, 1.8e-1 on `skewed_sa3`. 33 tests in 230 s | |
| `nevpt2_gradient` | NEVPT2's nuclear gradient | #6413 |
| | 1.0e-8 hartree/bohr from the difference; without `K(D⁽²⁾)` in the source 6.8e-4 on formaldehyde. 10 tests in 264 s | |
| `qd_nevpt2` | QD-NEVPT2 energies and relaxed dipoles | #6414 |
| | The couplings 4.5e-14 hartree from brute force in the field, the relaxed dipoles 7.2e-9 a.u. from the difference. 13 tests in 184 s | |
| `qd_nevpt2_gradient` | QD-NEVPT2's nuclear gradient | #6415 |
| | 1.2e-8 hartree/bohr from the difference, a pair's mix 1.3e-7; without `K(D⁽²⁾)` up to 1.5e-2. 8 tests in 261 s | |
| `qd_nevpt2_coupling` | The coupling of two QD-NEVPT2 states | #6416 |
| | `h_PQ` 8.5e-8 hartree/bohr and `d^CAS` 6.7e-11 bohr⁻¹ from their differences; `d^PT2`'s density has no Python here, its response is checked at a seeded one. 8 tests in 194 s | |
| `dw_qd_nevpt2` | QD-NEVPT2's gradient under dynamic weights | #6417 |
| | 4.3e-8 hartree/bohr from the difference; without the field the weights move, 1.9e-5 to 2.1e-3. 10 tests in 280 s | |

## The third round (#6395)

Each module has its own section.

### `unequal`

A turn of two averaged roots, `c_I + t c_J` and `c_J − t c_I`, changes `D̄`
by `2t (w_I − w_J) D_IJ`. At equal weights that is zero; at unequal ones `F̄`
moves with the turns, so they stay in the Z-vector's space, each CI row
projected off its own root and no other.

- *Gradient.* `gradient.root_gradient` is that already and takes any weights:
  nothing in it changed.
- *Coupling.* The numerator is still `⟨I|d(H + F̄)|J⟩`, over the gap. The CI
  rows of its source at a fixed `F̄`, `e_J c_J` and `e_I c_I`, are its own
  derivative by the turn, which the gap divides: they stay out. Those of
  `K(D_IJ)` stay whole. Everything else is `coupling.py`'s.

The operator is not singular along the turns. Over the two rows' components
`(⟨J|δc_I⟩, ⟨I|δc_J⟩)` it is, less the kernel,
`diag(2w_I (e_J − e_I), 2w_J (e_I − e_J))`: SA-2 at (0.7, 0.3) has 0.217 and
−0.093, and the kernel moves them by 1e-3. On a turn that is
`2 (w_I − w_J)(e_J − e_I)`, zero at equal weights, but the two rows by
themselves are not singular there either: the solve gives a turn, which
changes no density, and the coupling is `coupling.py`'s.

| Function | What |
|----------|------|
| `pair_source` | the right-hand side of a pair, the element's own turns out and `K(D_IJ)`'s in |
| `multipliers` | `z` of `H z = −s` for any source, the turns in its space |
| `coupling` | the two and `coupling.coupling(..., z=z)`, whose new `z` replaces its own solve and lifts its refusal of unequal weights |

`test_unequal.py`, 17 tests in 346 s on a shared box, two thirds of it the
displaced CASSCFs; skewed formaldehyde, SA-2 at (0.7, 0.3) and SA-3 at
(0.5, 0.3, 0.2), every root and pair, C-PCM and IEF-PCM:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| (a) each root's gradient against the difference of the re-converged `E_I + g_I` (hartree/bohr) | 1e-6 | 2.4e-8 |
| (a) each coupling against the difference of the overlaps, both orders (bohr⁻¹) | 1e-6 | 6.3e-8 |
| antisymmetry in the pair (bohr⁻¹) | 1e-9 | 1.1e-14 |
| at equal weights, `coupling.coupling`'s (bohr⁻¹) | 1e-9 | 7.8e-13 |
| at equal weights, `gradient.root_gradient`'s multipliers (hartree/bohr) | 1e-9 | 0, the same solve |

The difference is three-point at 5e-4 bohr, and what is seen is its
truncation: the five-point value at the same step, by hand in IEF-PCM, is
2.4e-8 (energies) and 6.3e-8 (overlaps) from it, and the gradients are 3.5e-10
and the couplings 2.0e-11 from that one.

What leaving the turns out misses by, along the difference's direction, and the
largest of the twelve elements in brackets. *Source*: the source's
components along the roots dropped, the operator whole. *Both*: the Z-vector
solved off every averaged root, `coupling.py`'s recipe at unequal weights.
IEF-PCM; C-PCM's couplings are the same to a tenth of each:

| | Source | Both |
|--|--------|------|
| SA-2 ⟨0\|d1⟩, bohr⁻¹ | 1.1e-4 (7.6e-4) | 2.3e-3 (1.5e-2) |
| SA-3 ⟨0\|d1⟩ | 7.2e-5 (4.4e-4) | 8.8e-4 (6.9e-3) |
| SA-3 ⟨0\|d2⟩ | 1.5e-3 (4.6e-3) | 7.5e-3 (2.3e-2) |
| SA-3 ⟨1\|d2⟩ | 1.6e-6 (2.2e-5) | 6.6e-4 (6.1e-3) |
| SA-2 roots 0, 1, hartree/bohr | 1.7e-7, 3.9e-7 (2.6e-6) | 8.5e-7, 2.0e-6 (1.3e-5) |
| SA-3 roots 0, 1, 2 | 2.5e-5, 2.3e-4, 2.9e-4 (8.9e-4) | 3.1e-5, 1.2e-3, 1.7e-3 (5.4e-3) |

So a coupling needs them in both places. SA-3's ⟨1|d2⟩ hardly reads the
source's share along this direction, 1.6 times the bar, so the test holds
the largest miss of a case to ten times the bar and not each pair's. SA-2's
gradients read them little too, and the test's gradient is SA-3's root 0.
The *source* couplings and that gradient are tested; the rest is by hand.

### `dynamic`

`dynamic.harness(key, beta)` reads a written point back as a `State`: the
`functional` at the converged weights, the `point`, `beta`, `weights` and
`totals` (`E_I + g_I`), and `wanted`, the weights its energies give. `CASE` is
`skewed_sa3`, `BETAS` 3 and 10 Eh⁻¹.

| Function | What |
|----------|------|
| `weights(beta, E)`, `weights_derivative(beta, E)` | `W(E)` and `J_rs = ∂W_r/∂E_s`, whose rows and columns sum to zero; at three roots not symmetric |
| `solve(functional, beta, mo, ci)` | the point from another weighting's, coupled |
| `reset_weights(..)` | the same by fixed-weight points |
| `follow(state, shift)` | the point at a displaced geometry, the roots `state`'s by overlap and sign |
| `weight_rows(functional, point)` | `b_r`, the gradient's derivative by `w_r`: root r's gradient at a fixed `F̄` and `C[K(D_r)]` |
| `CoupledHessian(state)` | the gradient's derivative along points whose weights are their own, and `weight_changes(x)`, `δw` |

**The step.** The weights are a function of the orbitals and the CI: at each
point `w = W(E(w))` is solved for, `E_r + g_r` moving with `w` by
`M_rs = v_r·Q v_s`, on the potentials alone. So the coupled Newton has no
unknown of its own for them, and its operator is

    H x + Σ_r δw_r b_r,   δw = (1 − J M)⁻¹ J b x

`b_r` is also the derivative of `E_r + g_r` by the point, and `M` by the
weights, but for a part common to every root, which `J` drops: the bordered
system's two off-diagonal blocks are `b` and `−J b`. The operator is not
symmetric, so the step is GMRES's. After each step the CI is diagonalized again
in the new field: at β = 10 the third root's rows are 1.4e-4 of the first's,
and left to Newton its vector went to a higher root.

**Newton alone goes to a saddle.** From the equal weights' point at β = 3 it
converges in 6 steps to a point stationary to 1e-10, its weights its own, and
its first root 41 millihartree too high; the orbital Hessian with the CI's
response eliminated has −1.0e-2 for its least eigenvalue there
(`curvature`; 4.9e-2 at β = 3's written points, 4.2e-2 at β = 10's). A small
gradient does not show it. Both solvers therefore first `descend`, trust-region
steps over that Hessian, until a step is interior and short. `follow` does
not: a neighbour's point is near enough.

**Steps** (descent and then Newton), the same for C-PCM and IEF-PCM:

| | β = 3 | β = 10 |
|---|---|---|
| coupled, from the vacuum's point (equal weights) | 3 + 4 | 4 + 5 |
| coupled, from equal weights' point in the field | 3 + 4 | 4 + 4 |
| weights reset, settings of the weights | 11 | 20 |
| weights reset, steps in all, from the vacuum's | 3 + 17 | 4 + 30 |
| weights reset, from equal weights' | 3 + 18 | 3 + 31 |

Each reset divides the weights' error by 11.8 at β = 3 and by 3.0 at 10.

The points (hartree; C-PCM's within 5.4e-5 of these):

| IEF-PCM | `E_I + g_I` | Weights |
|---|---|---|
| β = 3 | −113.9077495, −113.7585499, −113.4480144 | 0.48830, 0.40220, 0.10950 |
| β = 10 | −113.9139718, −113.7419087, −113.4022798 | 0.89253, 0.10734, 1.28e-4 |

`(mn|P)` is held (8 MB), so a product takes 18 ms and `follow` 2 to 4 s. The
five-point difference of its totals along a seeded unit displacement does not
change in the eighth decimal from a step of 5e-3 to 5e-4 bohr; the
three-point's error at 5e-4 is 2e-8 (β = 3) to 4e-8 (β = 10).

`test_dynamic.py`, 37 tests, 6 minutes on a shared box, a minute and a half of it
the vacuum CASSCF; `dynamic.py` 7 minutes:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| the gradient at the written points, fixed weights (hartree) | 1e-8 | 6.4e-14 |
| `\|w − W(E)\|` there | 1e-10 | 2.6e-14 |
| the gaps against `H + F̄`'s eigenvalue gaps (hartree) | 1e-10 | 1.4e-14 |
| the two solvers and the two starts, every `E_I + g_I` (hartree) | 1e-9 | 5.0e-11 |
| β = 0 against the equal weights' point (hartree) | 1e-9 | 3.3e-12 |
| ε = 1 against `tools/emit`'s vacuum energies, β = 3 (hartree) | 1e-8 | 9.5e-13 |
| the same, β = 10 (its weights 9.7e-10 off) | 1e-8 | 2.2e-10 |
| `CoupledHessian` against the gradient's difference, relative | 1e-7 | 3.9e-11 |
| `δw` against the weights' difference, relative | 1e-7 | 3.5e-8 |
| `follow` against `solve` at a geometry 5e-3 bohr away (hartree) | 1e-9 | 1.7e-13 |

The differences are five-point at 1e-4: a central one at 1e-5 had `δw` to 2.0e-7
at β = 10. Without the `δw` terms the Hessian misses by 9.2e-4 (β = 3) and
6.7e-5 (β = 10).

### `dynamic_gradient`

**The derivation**, which the port takes. `E_r` is root r's whole `E_r + g_r`,
`x` the orbitals and every CI vector, `g = ∂E_SA/∂x` at fixed weights. Two
conditions hold at every geometry,

    g(x, w) = 0,   w = W(E(x, w))

so a function `F(x, w)` has the Lagrangian `F + z·g + y·(W(E) − w)`, one
multiplier a weight. With `J_rs = ∂W_r/∂E_s`, `u = Jᵀ y`, and at the other
variable fixed `s = ∂F/∂x`, `p_r = ∂F/∂w_r`, stationarity in `x` and in `w` is

    H z + Σ_r u_r b_r = −s
    (1 − Jᵀ M) u − Jᵀ b z = Jᵀ p

- `H`: `hessian_vector`'s, `K(δD̄)` at fixed weights in it.
- `b_r = ∂⟨r|H + F̄|r⟩/∂x|_F̄ + C[K(D_r)]`: root r's gradient, and the field its
  weight brings. It is `∂g/∂w_r` in the second line and `∂E_r/∂x` in the first,
  whose own kernel term is `C[K(D_r − D̄)]`: `Σ u = 0`, since `J`'s rows sum to
  zero, drops the `D̄`.
- `M_rs = ∂E_r/∂w_s = tr D_r K(D_s)`, less a part common to every r.
- `p_r = tr K(D_I − D̄) D_r` for `F = E_I + g_I`, and `tr K(d) D_r` for any `F`
  that reads `F̄` as `tr d F̄`. A part common to every r drops, `J`'s columns
  summing to zero.

`K(Σ_r δw_r D_r)`, the weights' motion of the field, is in three of these: the
second line's `b`, `M` and `p`. In the vacuum `b_r` is the root's gradient,
`M` and `p` are zero, and what is left is
[`casscf_gradient.md`](../../../docs/casscf_gradient.md)'s "Dynamic weights". Then

    dF/dR = the derivative at fixed x and w of  F + z·g + Σ_r u_r E_r

that is `gradient.py`'s expression at the converged weights and this `z`, and
`Σ_r u_r` of each root's own, its state term, `explicit` and the overlap's
`K(D_r − D̄)`.

**By elimination**, `z_0 = −H⁻¹ s` and one fixed-weight Z-vector a root,
`z_r = −H⁻¹ b_r`:

    A_rs = M_rs + b_r·z_s
    (1 − Jᵀ A) u = Jᵀ (p + b z_0),   z = z_0 + Σ_r u_r z_r

so a run needs the roots' Z-vectors once and one more a function.

| Function | What |
|----------|------|
| `Response(state)` | the rows, `J`, `M` at a `dynamic.State` |
| `.bordered(s, p)`, `.eliminated(s, p)` | `z` and `u` for any source: one dense system of `nroots` more unknowns, or the elimination over `unequal.multipliers` |
| `.by_weights(d)` | `tr K(d) D_r`, a `p` |
| `.energies_derivative(u)` | `Σ_r u_r ∂_R E_r`, what is added to the fixed-weight derivative at `z` |
| `root_gradient(response, root, how)` | root I's gradient |

`test_dynamic_gradient.py`, 16 tests in 293 s on a shared box; `dynamic`'s four
points, every root:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| (a) against the five-point difference of the re-converged `E_I + g_I`, 5e-4 bohr (hartree/bohr) | 1e-6 | 9.0e-10 |
| (b) the weights' block, `δx → δw` against its adjoint, relative | 1e-10 | 9.9e-15 |
| (b) the same with `H`: the whole operator | 1e-10 | 8.5e-15 |
| bordered against eliminated (hartree/bohr) | 1e-9 | 2.6e-12 |
| β = 0 against `gradient.root_gradient` (hartree/bohr) | 1e-9 | 1.3e-12 bordered, 4.3e-16 eliminated |
| translation (hartree/bohr) | 1e-10 | 5.1e-14 |

What a dropped term misses by, along the difference's direction (the largest of
the twelve elements in brackets), IEF-PCM, hartree/bohr. The first row is
tested to be over ten times the bar at every root; the others are by hand:

| Dropped | β = 3, roots 0, 1, 2 | β = 10, roots 0, 1, 2 |
|---------|---------------------|----------------------|
| `K(Σ δw_r D_r)` in all three places | 2.6e-5, 1.3e-4, 3.8e-4 (6.7e-4) | 2.6e-4, 2.1e-3, 7.0e-4 (4.5e-3) |
| in `p` alone | 1.4e-5, 1.1e-4, 3.4e-4 (6.1e-4) | 1.3e-4, 1.1e-3, 7.6e-4 (2.4e-3) |
| in `b` alone | 1.4e-5, 1.9e-5, 6.5e-6 (3.3e-5) | 6.0e-5, 5.0e-4, 5.2e-4 (1.1e-3) |
| in `M` alone | 1.3e-6, 6.7e-6, 3.1e-5 (5.4e-5) | 6.5e-5, 5.4e-4, 9.4e-4 (2.0e-3) |
| `K(D_r)` in the first line's `b` | 1.5e-6, 7.1e-5, 2.7e-4 (8.0e-4) | 7.8e-5, 6.5e-4, 1.1e-3 (3.2e-3) |
| the weights' response whole, `u = 0` | 1.3e-3, 1.1e-3, 1.0e-2 (1.8e-2) | 5.2e-3, 4.3e-2, 7.6e-2 (0.16) |

`M` at β = 3 is 1.3 times the bar on the first root: small, and not to be
dropped.

### `dynamic_coupling`

`coupling(response, bra, ket, how)` is `⟨I|dJ/dR⟩` at a `dynamic_gradient.Response`.
The roots are eigenvectors of one `H + F̄` whatever the weights are, so the
numerator stays `F = ⟨I|H + F̄|J⟩`, over the gap, and it takes
`dynamic_gradient`'s Lagrangian with

- `s` `unequal.pair_source`: `F̄` moves with the orbitals, with the CI out of
  the averaged roots' space and with the turns at their weight differences,
  while the element's own derivative by the turns, which the gap divides, is
  out;
- `p_r = tr K(D_IJ) D_r`: `F̄` moves with the weights.

So, with `z` and `u` of that `s` and `p`,

    ⟨I|dJ/dR⟩ = unequal's expression at z + Σ_r u_r ∂_R E_r / (e_J − e_I)

`test_dynamic_coupling.py`, 10 tests in 324 s on a shared box; `dynamic`'s four
points, every pair:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| (a) against the five-point difference of the overlaps, 5e-4 bohr, both orders (bohr⁻¹) | 1e-6 | 1.6e-10 |
| antisymmetry in the pair, the other order by elimination (bohr⁻¹) | 1e-9 | 2.7e-12 |
| β = 0 against `coupling.coupling` (bohr⁻¹) | 1e-9 | 1.4e-11 |

The CSF term is antisymmetric itself, so the whole is held to the bar, not the
whole less it.

**The displaced points are converged to \|g\| < 1e-12, not `dynamic.GRADIENT`'s
1e-10.** In IEF-PCM at β = 3 Newton had stopped at 1.0e-10 at one of the four
points, and ⟨0\|d2⟩ was 4.7e-8 off (6.3e-8 in C-PCM); at 1e-12 it is 3.4e-12 off. A difference of
`dynamic.follow`'s states is to set it so, `lib.temporary_env(dynamic,
GRADIENT=1e-12)`; the roots' gradients go from 6.2e-10 to 8.7e-11 with it.

What a dropped term misses by, along the difference's direction (the largest of
the twelve elements in brackets), IEF-PCM, bohr⁻¹. The first two rows are
tested, their largest miss over ten times the bar; the others are by hand:

| Dropped | β | ⟨0\|d1⟩ | ⟨0\|d2⟩ | ⟨1\|d2⟩ |
|---------|---|--------|--------|--------|
| the weights' response whole: `unequal.coupling` | 3 | 2.6e-5 (5.7e-5) | 8.7e-3 (1.6e-2) | 4.0e-5 (7.5e-5) |
| | 10 | 2.4e-4 (5.2e-4) | 3.6e-2 (7.7e-2) | 2.2e-6 (4.6e-6) |
| `K(Σ δw_r D_r)` | 3 | 7.2e-6 (1.2e-5) | 1.3e-3 (2.3e-3) | 4.5e-6 (7.8e-6) |
| | 10 | 4.9e-5 (1.0e-4) | 5.0e-3 (1.1e-2) | 2.8e-5 (6.0e-5) |
| `p` alone | 3 | 5.3e-6 (9.2e-6) | 1.1e-3 (2.0e-3) | 3.0e-6 (5.2e-6) |
| | 10 | 2.6e-5 (5.6e-5) | 3.3e-3 (7.1e-3) | 1.2e-5 (2.5e-5) |
| `M` alone | 3 | 4.1e-8 (6.8e-8) | 4.4e-5 (7.8e-5) | 3.9e-8 (7.2e-8) |
| | 10 | 3.0e-6 (6.4e-6) | 4.5e-4 (9.6e-4) | 1.9e-8 (4.1e-8) |
| the source's turns | 3 | 3.2e-5 (1.2e-4) | 2.0e-3 (6.3e-3) | 1.4e-5 (5.7e-5) |
| | 10 | 2.0e-4 (1.1e-3) | 5.7e-3 (1.5e-2) | 6.5e-6 (1.6e-4) |

⟨0\|d2⟩ reads the weights two orders more than the other two pairs, so a test
that holds one of those alone would pass at β = 3 with `M` left out.

### `nevpt2`

`e2(functional, mo, ci, fock, contraction)` is the correlation energy at any
orthonormal orbitals, normalized vector and symmetric `F̄`, SC or PC, over
`h + F̄`; `total` is `E_I + g_I + E2_I`. SC is PySCF's class functions, PC the
QD generator's at one state. The core and virtuals are canonical over the
state's own Fock matrix, the active orbitals left as given.
`Integrals.of(functional, mo).e2(ci, fock, ...)` keeps the integrals between
calls: formaldehyde takes 6 ms (SC) and 5 ms (PC) a call and 2 ms a new set
of orbitals, on one thread (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`; both,
since `common` pins what is not set to two, ten times slower on a busy
machine). `Integrals.canonical(fock, gamma)` canonicalizes over any active
density and has the generator's `blocks`, which is QD-NEVPT2's start.

`test_nevpt2.py`, 55 tests, 110 s (44 s of it block2 deriving
its equations, 41 s the vacuum CASSCFs):

| Check | Bar | Largest seen |
|-------|-----|--------------|
| `F̄ = 0`: SC and PC class by class against `nevpt2_df_frozen_core.json` (hartree) | 1e-8 | 2.4e-12 |
| the same, SC against `mrpt.NEVPT` | 1e-8 | 1.8e-15 |
| in the field, SC against `mrpt.NEVPT` over a CASCI of `h + F̄`, 26 roots | 1e-10 | 5.2e-15 |
| in the field, PC against block2, 26 roots | 1e-7 | 7.2e-12 |
| the active orbitals turned at random, at the points and off them | 1e-9 | 1.7e-14 SC, 4.5e-12 PC |
| a displaced geometry, random orbitals and vectors: SC against `mrpt.NEVPT` | 1e-10 | 2.3e-15 |
| `F̄ + 0.1 S` changes nothing | 1e-11 | under it |
| PC's Dyall matrices off the point: asymmetry (0.4 to 0.9 without the residual's metric) | 1e-12 | 2.3e-14 |
| PC at `SMOOTH_CUT`: steps 3e-4 and 1e-5 apart | 1e-8 | 5.0e-9 |

Both traps are real: PySCF's natural orbitals move `mrpt.NEVPT` by 7.0e-4
hartree on formaldehyde's second root and by 3.2e-4 on `skewed_sa3`'s, and a
vector that is not C-contiguous is copied, since the test's fails without.

**PC off the stationary point is not the generator's.** Its Dyall matrix is a
commutator's, not symmetric unless the vector is an eigenvector, and a
metric's mode of norm `s` then sits at `|r|/√s`, `r = (H + F̄ − e) c`. Those are
poles, and differenced along a CI direction water's PC energy had no digit
right at any step, formaldehyde's none at 1e-5. `nevpt2` takes
`⟨O_a c|H + F̄ − e|O_b c⟩`, the same plus the transition metric from `c` to
`r`: symmetric, bounded by the active Hamiltonian's spectrum, and the same
number at an eigenvector. So a relaxed property or gradient is the method's,
but its split between `D⁽²⁾` and the CI multipliers is this form's: the
port's `D⁽²⁾`, the commutator's, is not to be compared with it matrix by
matrix. SC is PySCF's off the point too, and shows no pole.

**How smooth it is, the table the later issues take their steps from.**
`nevpt2.py` differences E2 along four directions, everything else held: a
seeded `κ` of norm 1, a seeded unit `dc`, `F̄ + h u·r`, and `F̄`'s element
between the two closest core or virtual orbitals. Below is how far the
five-point difference at each step is from the value two neighbouring steps
agree best on, IEF-PCM. Along `κ`, water and formaldehyde (hartree):

| Root | | 1e-2 | 3e-3 | 1e-3 | 3e-4 | 1e-4 | 3e-5 | 1e-5 |
|------|---|---|---|---|---|---|---|---|
| water | SC | 5e-5 | 1e-6 | 2e-8 | 1e-10 | 2e-11 | 0 | 7e-11 |
| water | PC | 5e-9 | 4e-11 | 2e-12 | 3e-12 | 4e-13 | 0 | 2e-11 |
| formaldehyde, first | SC | 1e-5 | 2e-7 | 6e-8 | 6e-10 | 1e-11 | 0 | 3e-11 |
| formaldehyde, first | PC | 9e-10 | 7e-12 | 2e-13 | 0 | 5e-12 | 1e-11 | 3e-12 |
| formaldehyde, second | SC | 1e-6 | 7e-8 | 1e-8 | 5e-11 | 2e-12 | 0 | 4e-11 |
| formaldehyde, second | PC | 7e-10 | 5e-12 | 3e-13 | 0 | 1e-12 | 2e-11 | 1e-12 |

The largest over the four directions; the gap (hartree) is the least spacing
of two core or two virtual energies:

| Root | Gap | | 1e-2 | 3e-3 | 1e-3 | 3e-4 | 1e-4 | 3e-5 | 1e-5 |
|------|-----|---|---|---|---|---|---|---|---|
| water | 2.0e-3 | SC | 5e-4 | 4e-4 | 1e-4 | 3e-6 | 5e-8 | 7e-12 | 3e-10 |
| water |  | PC | 1e-7 | 8e-7 | 2e-8 | 2e-10 | 2e-11 | 8e-12 | 2e-11 |
| water |  | PC, cut | 3e-7 | 8e-7 | 4e-8 | 5e-9 | 1e-11 | 6e-12 | 2e-11 |
| formaldehyde, first | 1.4e-4 | SC | 2e-4 | 3e-5 | 6e-5 | 1e-4 | 8e-6 | 2e-6 | 4e-8 |
| formaldehyde, first |  | PC | 5e-6 | 8e-8 | 1e-9 | 6e-11 | 7e-11 | 6e-11 | 8e-11 |
| formaldehyde, first |  | PC, cut | 5e-6 | 8e-8 | 3e-9 | 2e-10 | 7e-11 | 6e-11 | 8e-11 |
| formaldehyde, second | 3.2e-3 | SC | 1e-4 | 2e-6 | 1e-8 | 5e-11 | 1e-11 | 1e-11 | 4e-11 |
| formaldehyde, second |  | PC | 1e-6 | 1e-8 | 1e-10 | 3e-10 | 7e-9 | 1e-7 | 1e-6 |
| formaldehyde, second |  | PC, cut | 4e-6 | 4e-6 | 2e-6 | 1e-12 | 1e-12 | 2e-11 | 2e-11 |
| `skewed_sa2`, first | 3.3e-3 | SC | 3e-4 | 2e-3 | 6e-4 | 1e-5 | 4e-8 | 2e-9 | 3e-11 |
| `skewed_sa2`, first |  | PC | 6e-6 | 7e-8 | 1e-9 | 1e-11 | 6e-12 | 1e-11 | 6e-11 |
| `skewed_sa2`, first |  | PC, cut | 6e-6 | 7e-8 | 3e-9 | 2e-10 | 4e-12 | 1e-11 | 6e-11 |
| `skewed_sa2`, second | 8.3e-3 | SC | 5e-5 | 4e-5 | 4e-6 | 4e-8 | 1e-9 | 4e-11 | 2e-10 |
| `skewed_sa2`, second |  | PC | 3e-5 | 5e-4 | 3e-3 | 2e-3 | 1e-4 | 7e-7 | 4e-7 |
| `skewed_sa2`, second |  | PC, cut | 5e-5 | 5e-4 | 1e-3 | 5e-4 | 1e-11 | 2e-11 | 1e-11 |
| `skewed_sa3`, first | 3.5e-3 | SC | 1e-3 | 9e-4 | 3e-4 | 1e-5 | 1e-7 | 2e-10 | 3e-10 |
| `skewed_sa3`, first |  | PC | 1e-5 | 2e-7 | 3e-8 | 3e-10 | 9e-12 | 2e-11 | 2e-11 |
| `skewed_sa3`, first |  | PC, cut | 1e-5 | 2e-7 | 3e-8 | 2e-10 | 9e-12 | 2e-11 | 2e-11 |
| `skewed_sa3`, second | 8.7e-3 | SC | 2e-3 | 4e-4 | 2e-6 | 6e-8 | 2e-9 | 4e-11 | 6e-11 |
| `skewed_sa3`, second |  | PC | 2e-5 | 3e-4 | 2e-5 | 2e-7 | 1e-9 | 5e-11 | 2e-10 |
| `skewed_sa3`, second |  | PC, cut | 2e-5 | 3e-4 | 5e-5 | 8e-8 | 2e-9 | 9e-11 | 2e-10 |
| `skewed_sa3`, third | 5.6e-3 | SC | 4e-3 | 1e-3 | 4e-5 | 2e-6 | 3e-8 | 3e-10 | 8e-11 |
| `skewed_sa3`, third |  | PC | 6e-5 | 5e-7 | 5e-9 | 4e-11 | 9e-12 | 3e-11 | 3e-11 |
| `skewed_sa3`, third |  | PC, cut | 6e-5 | 5e-7 | 4e-8 | 1e-10 | 2e-12 | 3e-11 | 3e-11 |

- **SC: a step of 1e-5**, five-point, 3e-10 off or less but on formaldehyde's
  first root: 4e-8 there, whose gap is 1.4e-4, and 5e-10 at 3e-6. SC
  contracts per canonical orbital, and two close ones turn into each other
  over a step of the size of their gap. A field on water at 1e-3 is 1e-4 off
  and at 3e-4 still 3e-6, which a bar of 1e-6 does not allow: 1e-4 or less
  (5e-8).
- **PC: `cut=nevpt2.SMOOTH_CUT` (3e-8) and a step of 1e-4 to 1e-5**, 2e-9 off
  or less. PC does not see close orbitals. It does see an active orbital that
  is all but doubly occupied: every CI displacement gives its hole a mode of
  the metric, of an eigenvalue quadratic in the step, and once that passes the
  generator's cut (1e-13) the mode is one more normalized perturber. On
  formaldehyde's second root, whose hole is exactly empty, the energy drops by
  3.3e-7 between steps of 1e-6 and 1e-5, as the modes pass the cut; on
  `skewed_sa2`'s second, whose modes are at 5e-9 to 1.4e-8, it bends over
  1e-4. The cut keeps those modes out.
- **The cut is another energy where a mode of the point lies under it**: of the
  roots here `skewed_sa2`'s second alone, by 3.0e-5 hartree. The differentiated
  and the re-converged energy must take the same cut. It is not to be raised
  further: water has a mode at 1e-7 and `skewed_sa3` at 9e-8.
- Rounding is 1e-15 of E2 over the step, so the `E_I + g_I` beside it, a
  hundred hartree, is what limits a re-converged total: about 1e-8 at 1e-5.

### `nevpt2_response`

`relaxed(functional, point, root, second)` is `dW_I/dh = D_I + D⁽²⁾ + D_z` of
`W_I = E_I + g_I + E2_I`, its pieces apart: the source's three (the root's own
with `K(Δ_I)`, `∂E2/∂x` at a fixed `F̄`, `C[K(D⁽²⁾)]`), `D⁽²⁾`, the multipliers
`z` and `D_z`'s orbital and CI shares. A static field `ε u·r` in `h` checks it
with no nuclear derivative. `path` re-converges the point in that field.

`correlation` makes `D⁽²⁾` and `∂E2/∂x` by one five-point difference an MO
pair, a rotation and a CI element of `nevpt2.e2`. The script writes them to
`data/nevpt2/` for every root and both contractions of water, `skewed_sa2` and
`skewed_sa3` (IEF-PCM) and formaldehyde (both), 266 kB, and `read` reads them.
A root of formaldehyde takes about 35 s, SC or PC. The step is 1e-5, and for
SC no more than 1/40 of the root's least orbital spacing (3.5e-6 on
formaldehyde's first). PC is at `SMOOTH_CUT` in the differences and in the
re-converged energy.

`test_nevpt2_response.py`, 33 tests, 230 s on a shared machine. `u` is a seeded
general direction, the field's step 1e-5, the points converged to 1e-11:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| the relaxed dipole against the difference, 8 roots, SC and PC (a.u.) | 1e-6 | 1.2e-8 |
| `tr S D⁽²⁾` (electrons) | 1e-7 | 4.1e-10 |
| the written differences along a random `dF̄`, `κ` and `dc`, each alone (hartree) | 1e-7 | 1.5e-9 |
| `correlation` made again, water, PC | 1e-7 | 0 |
| `H` on the turn of two roots, less the gap times its partner | 1e-9 | under it |

**What the dropped `K(D⁽²⁾)` misses** (a.u. of dipole), all over ten times the
bar:

| Root | Solvent | SC | PC |
|------|---------|----|----|
| water | IEF-PCM | 1.1e-3 | 1.1e-4 |
| formaldehyde, first | both | 1.4e-2 | 1.4e-2 |
| formaldehyde, second | both | 9.2e-3 | 7.2e-3 |
| `skewed_sa2`, first | IEF-PCM | 1.4e-2 | 1.4e-2 |
| `skewed_sa2`, second | IEF-PCM | 9.0e-3 | 6.9e-3 |
| `skewed_sa3`, first | IEF-PCM | 1.8e-1 | 1.8e-1 |
| `skewed_sa3`, second | IEF-PCM | 5.4e-2 | 5.4e-2 |
| `skewed_sa3`, third | IEF-PCM | 5.1e-2 | 5.2e-2 |

**The field's step.** How far the difference of the re-converged `E2` is from
the relaxed dipole, `E_I + g_I`'s part taken at a step of 1e-3, since its
rounding is 1e-8 at 1e-5:

| Root | | 3e-4 | 1e-4 | 3e-5 | 1e-5 | 3e-6 |
|------|---|---|---|---|---|---|
| water, IEF-PCM | SC | 4e-7 | 5e-9 | 4e-11 | 3e-10 | 5e-12 |
| water, IEF-PCM | PC | 5e-11 | 4e-11 | 8e-11 | 1e-11 | 8e-11 |
| formaldehyde, first, C-PCM | SC | 2e-6 | 2e-6 | 8e-8 | 1e-9 | 2e-10 |
| formaldehyde, first, C-PCM | PC | 6e-10 | 6e-10 | 6e-10 | 8e-10 | 8e-10 |
| formaldehyde, second, C-PCM | SC | 1e-9 | 1e-9 | 1e-9 | 1e-9 | 7e-10 |
| formaldehyde, second, C-PCM | PC | 2e-10 | 1e-10 | 2e-10 | 3e-10 | 2e-10 |

**PC along one CI element needs 1e-5**, less than `nevpt2`'s table allows, whose
directions are random. On `skewed_sa2`'s second root a mode passes `SMOOTH_CUT`
at a displacement of 5e-5 of the element of both electrons in the third active
orbital, a jump of 2e-5 hartree. Steps of 3e-5 put the CI gradient there 4.8e-2
off and the dipole 7.0e-4, and steps up to 2e-5 agree to 3e-11.

**The turn of two averaged roots needs no equation of its own.** `E2_I` changes
when root I takes in root J, where `E_SA` at equal weights does not. The
operator takes the turn to its symmetric partner times the gap, so MINRES
answers that part of the source with the rest, as a transition density. It is
nothing by symmetry in formaldehyde, at most 3.5e-7 a.u. of the dipole in
`skewed_sa2`, which the bar does not see, and 7.0e-3 (SC) and 1.1e-2 (PC) in
`skewed_sa3`, between the first and third roots, which it does.

### `nevpt2_gradient`

`assemble(functional, point, reference, second, derivative)` is
`d(E_I + g_I + E2_I)/dR` with every term apart, at the source, `D⁽²⁾` and
`∂E2/∂x` of `nevpt2_response`. The vacuum's own derivative of E2, at a fixed AO
matrix `F̄`, a fixed vector and orbitals that follow the overlap, is a
five-point difference of `nevpt2` over displaced integrals
(`e2_derivatives`, 4 to 8 s a molecule, every root and contraction in one sweep;
its closed form is [`nevpt2_gradient.md`](../../../docs/nevpt2_gradient.md)'s).
The solvent's terms are closed forms: `explicit` at `D_I` with the nuclei and
at `D⁽²⁾` and `D_z` without, `K(Δ_I + D⁽²⁾)` in the source, and
`K(Δ_I + D⁽²⁾ + D_z)` in the overlap's term. The assembly is linear in the
state: `Reference` is a root's vacuum gradient, density, `Δ_I` and source, or a
mixture's, and `displaced_derivative` differences any array of the integrals,
which is what QD-NEVPT2 passes it.

`test_nevpt2_gradient.py`, 10 tests, 264 s on a shared machine, IEF-PCM,
SC and PC on every root (PC at `SMOOTH_CUT`). The two directions are seeded and
orthogonal to every translation and rotation; the points are re-converged to
1e-11:

| Check (hartree/bohr) | Bar | Largest seen |
|-------|-----|--------------|
| the gradient against the difference: formaldehyde, 2 roots | 1e-6 | 6.6e-9 |
| the same, `skewed_sa3`, 3 roots | 1e-6 | 1.0e-8 |
| the same, water | 1e-6 | 4.5e-9 |
| the sum over the atoms, every root | 1e-6 | 7.5e-10 |
| E2's own derivative, steps of 1e-5 and 3e-5, water | 1e-7 | 1.0e-10 |
| with no E2, `gradient.root_gradient` | 1e-10 | 1.4e-16 |

**What each dropped `D⁽²⁾` term misses** along the two directions, the larger,
hartree/bohr. All are over ten times the bar but two of water's PC, which are
over the bar alone. The test runs water's and formaldehyde's rows; the skewed
ones are the same test's with its case added, a minute more. The last column is a term `gradient` has too, dropped here.

| Root | | `K(D⁽²⁾)` in the source | `explicit` at `D⁽²⁾` | `K(D⁽²⁾)` in the overlap's | `K(D_z)` in the overlap's |
|------|---|---|---|---|---|
| water | SC | 4.4e-5 | 1.4e-4 | 4.5e-5 | 7.2e-5 |
| water | PC | 8.3e-6 | 3.9e-5 | 2.4e-6 | 3.0e-5 |
| formaldehyde, first | SC | 6.8e-4 | 4.7e-4 | 1.4e-4 | 2.6e-4 |
| formaldehyde, first | PC | 6.7e-4 | 5.0e-4 | 1.4e-4 | 2.5e-4 |
| formaldehyde, second | SC | 4.3e-4 | 2.4e-4 | 1.4e-4 | 8.1e-6 |
| formaldehyde, second | PC | 3.8e-4 | 2.3e-4 | 1.3e-4 | 3.4e-5 |
| `skewed_sa3`, first | SC | 9.1e-3 | 3.2e-3 | 1.2e-3 | 1.9e-4 |
| `skewed_sa3`, first | PC | 9.2e-3 | 3.2e-3 | 1.2e-3 | 1.6e-4 |
| `skewed_sa3`, second | SC | 2.8e-3 | 7.2e-4 | 3.2e-4 | 8.6e-5 |
| `skewed_sa3`, second | PC | 2.8e-3 | 7.3e-4 | 3.2e-4 | 9.2e-5 |
| `skewed_sa3`, third | SC | 2.5e-3 | 9.8e-4 | 3.5e-4 | 1.8e-4 |
| `skewed_sa3`, third | PC | 2.6e-3 | 1.0e-3 | 3.6e-4 | 1.7e-4 |

**The terms' sizes, the table the port reads**: the largest element of each,
hartree/bohr, SC (`nevpt2_gradient.py` prints it, PC too, close to
these but for water's smallest, 9.5e-5, 4.9e-5, 6.1e-6 and 8.0e-5). The vacuum's are the CASSCF root's, E2's
own and the Lagrange terms at `z`, all over `h + F̄`:

| Root | vacuum: root | E2 | `z` | `explicit`: `D_I` | `D⁽²⁾` | `D_z` | overlap: `K(Δ_I)` | `K(D⁽²⁾)` | `K(D_z)` | total |
|------|---|---|---|---|---|---|---|---|---|---|
| water | 1.3e-2 | 3.1e-2 | 3.2e-2 | 9.1e-3 | 3.6e-4 | 3.2e-4 | 0 | 1.3e-4 | 2.0e-4 | 2.0e-2 |
| formaldehyde, first | 3.5e-2 | 9.7e-2 | 1.2e-1 | 9.2e-3 | 8.6e-4 | 1.3e-3 | 3.4e-4 | 1.7e-4 | 4.4e-4 | 1.7e-2 |
| formaldehyde, second | 2.1e-1 | 7.6e-2 | 1.2e-1 | 6.2e-3 | 3.0e-4 | 1.3e-3 | 3.4e-4 | 1.9e-4 | 5.6e-5 | 1.6e-1 |
| `skewed_sa3`, first | 2.5e-2 | 1.7e-1 | 1.2e-1 | 1.3e-2 | 4.5e-3 | 6.1e-4 | 2.6e-3 | 2.5e-3 | 2.3e-4 | 3.1e-2 |
| `skewed_sa3`, second | 1.7e-1 | 7.8e-2 | 6.9e-2 | 6.2e-3 | 1.2e-3 | 8.6e-4 | 7.3e-4 | 7.6e-4 | 7.7e-5 | 1.6e-1 |
| `skewed_sa3`, third | 2.6e-1 | 1.1e-1 | 9.5e-2 | 4.8e-3 | 8.7e-4 | 7.1e-4 | 1.9e-3 | 7.6e-4 | 3.6e-4 | 2.7e-1 |

Water has one state, so `Δ_I` is zero, and `z`, zero for its CASSCF gradient,
is E2's alone.

**The turn of two averaged roots** is again answered in the same solve. Its
component of the source, between `skewed_sa3`'s first and third roots, is worth
1.4e-3 (SC) and 2.0e-3 (PC) of the first's gradient along these directions and
1.4e-3 and 2.3e-3 of the third's; it is zero by symmetry in formaldehyde.

**The re-converged step is 3e-5 bohr.** How far the difference is from the
gradient, the larger of the two directions:

| Root | | 3e-4 | 1e-4 | 3e-5 | 1e-5 |
|------|---|---|---|---|---|
| water | SC | 1.2e-5 | 3.4e-7 | 4.5e-9 | 8.2e-9 |
| water | PC | 1.5e-10 | 2.5e-9 | 1.4e-9 | 7.0e-9 |
| formaldehyde, first | SC | 2.0e-7 | 1.3e-8 | 6.4e-9 | 1.8e-8 |
| formaldehyde, first | PC | 3.5e-10 | 4.0e-10 | 6.6e-9 | 1.8e-8 |
| formaldehyde, second | SC | 7.4e-10 | 6.6e-10 | 5.7e-9 | 1.9e-8 |
| formaldehyde, second | PC | 4.3e-10 | 7.0e-10 | 5.9e-9 | 1.9e-8 |
| `skewed_sa3`, largest of three | SC | 5.9e-9 | 4.2e-9 | 1.0e-8 | 5.2e-9 |
| `skewed_sa3`, largest of three | PC | 8.2e-10 | 4.3e-9 | 5.3e-9 | 1.9e-9 |

SC's truncation is the turn of two close canonical orbitals; what is left at the
small steps is `E_I + g_I`'s rounding over the step. The difference of E2 over
the integrals alone takes `nevpt2_response`'s step, 3.5e-6 on formaldehyde.

### `qd_nevpt2`

`effective(functional, point, contraction)` is `H_eff = diag(E_I + g_I) + H⁽²⁾`
over the averaged roots, its states `W_P` and their vectors `c_P`. `H⁽²⁾` is the
generator's `sc_qd` or `pc_qd`, symmetrized, on a `State` that `Roots` builds
at any orbitals, CI vectors and `F̄`, `h + F̄` in it everywhere. The core and
virtuals are canonical over the averaged density's Fock matrix; its weights,
`fock_weights`, are an argument of their own, since dynamic weights enter
there too. PC takes `SMOOTH_CUT` and `nevpt2`'s residual metric, by replacing
two names of the generator for the call.

`derivatives` differences all of `H⁽²⁾` at once, by `F̄` and by the orbitals and
every root's vector, at `nevpt2_response`'s steps. The script writes them for
`skewed_sa3`, IEF-PCM, to `data/qd_nevpt2/` (169 kB; 5 min SC, 7 min PC), and
`read(...).of(ρ)` is `D⁽²⁾` and `∂H⁽²⁾/∂x` of a state, `ρ = c_P c_Pᵀ`, or of a
pair of states (`Effective.mixing`).

`relaxed(functional, point, ρ, second)` returns `Σ ρ_II D_I`, the transition
densities' `Σ_{I≠J} ρ_IJ D_IJ`, `D⁽²⁾`, the source's three pieces, what reads
`F̄` (`Σ ρ_II Δ_I + Σ_{I≠J} ρ_IJ D_IJ + D⁽²⁾`) and the multipliers, apart.

`test_qd_nevpt2.py`, 13 tests, 184 s on a shared machine; `skewed_sa3` at equal
weights unless named, the dipole's `u` general, its step 1e-5:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| `F̄ = 0`: `H_eff`'s elements, to the roots' signs, and its states against the committed `qd_nevpt2` golden, SC and PC (hartree) | 1e-8 | 7.6e-11 |
| in the field, `h6_631g_sa2`: every class's coupling against the generator's brute force over `h + F̄` (hartree) | 1e-8 | 4.5e-14 SC, 1.9e-16 PC |
| one root, water, against `nevpt2.total` | 1e-9 | 0 |
| each state's relaxed dipole against the re-converged difference (a.u.) | 1e-6 | 4.2e-9 SC, 7.2e-9 PC |
| `tr S ∂H⁽²⁾/∂F̄`, every element (electrons) | 1e-7 | 5.3e-10 |
| the written differences along a random `dF̄`, `κ` and `dc` (hartree) | 1e-7 | 3.1e-8 SC, 2.1e-9 PC |

The field moves an element of `h6_631g_sa2`'s `H⁽²⁾` by up to 6.1e-4 hartree (SC)
and 1.1e-3 (PC), so the brute force does see `F̄`.

**The parts of each dipole**, and what is missed without `K(D⁽²⁾)` (a.u.):

| State | | `Σ ρ_II D_I` | `ρ_IJ D_IJ` | `D⁽²⁾` | `D_z`, orbitals | `D_z`, CI | without `K(D⁽²⁾)` |
|---|---|---|---|---|---|---|---|
| first | SC | -16.7517 | -6.2e-3 | 0.7445 | 0.0697 | 0.0130 | 1.6e-1 |
| second | SC | -15.5411 | -3.5e-5 | -0.2428 | 0.0004 | 0.0079 | 5.2e-2 |
| third | SC | -15.3419 | 6.2e-3 | -0.2477 | 0.1361 | -0.0004 | 5.3e-2 |
| first | PC | -16.7512 | -1.1e-2 | 0.7517 | 0.0666 | 0.0084 | 1.6e-1 |
| second | PC | -15.5411 | -3.2e-5 | -0.2459 | 0.0023 | 0.0060 | 5.3e-2 |
| third | PC | -15.3423 | 1.1e-2 | -0.2548 | 0.1386 | -0.0060 | 5.4e-2 |

**The transition densities are a choice of split.** `⟨I|H + F̄|J⟩` is zero at
every converged point, so its total derivative, response included, is zero.
Left out of the density and of the source together it changes the dipole by
8e-11; left out of one of them, by 7.4e-3 on the first state. A gradient that
takes `D_IJ` in its explicit terms takes `pair_gradient` and `K(D_IJ)` in the
source.

**A turn of two averaged roots moves the states.** `D̄` stays, and with the
zeroth order turned too, only the contraction's choice of the kets changes.
The largest change of a `W_P` (hartree):

| Roots | | 0.01 rad | 0.1 rad | π/4 |
|---|---|---|---|---|
| 1, 2 | SC | 8.6e-7 | 1.7e-4 | 4.5e-3 |
| 1, 2 | PC | 2.7e-6 | 1.9e-4 | 4.9e-3 |
| 1, 3 | SC | 2.0e-5 | 1.5e-4 | 3.2e-3 |
| 1, 3 | PC | 1.9e-5 | 5.3e-4 | 1.6e-2 |
| 2, 3 | SC | 1.7e-6 | 8.9e-5 | 1.5e-3 |
| 2, 3 | PC | 3.4e-6 | 2.7e-4 | 6.4e-3 |

So the turn needs its multiplier at equal weights, which the Z-vector's solve
gives with the rest (`nevpt2_response`, above).

### `qd_nevpt2_gradient`

`assemble(functional, point, ρ, second, derivative)` is `d tr ρ H_eff/dR` at a
held symmetric `ρ`: `c_P c_Pᵀ` for a state's gradient, and a mix of trace zero
(`Effective.mixing(P, Q)`) for a coupling's numerator, where the nuclei leave
with the trace. It is `nevpt2_gradient.assemble` at `mixture(...)`'s reference
state, the roots' `ρ_II` and the pairs' `ρ_IJ` summed, with `D⁽²⁾` and
`∂H⁽²⁾/∂x` `qd_nevpt2`'s. `h2_derivatives` differences the whole `H⁽²⁾` over
displaced integrals at a fixed AO `F̄` and fixed vectors, SC and PC in one sweep
of about 10 s, once for every `ρ`.

`test_qd_nevpt2_gradient.py`, 8 tests, 261 s on a shared machine; `skewed_sa3`,
equal weights, IEF-PCM, SC and PC. The two directions are seeded and free of
rigid motion, the step 3e-5 bohr, the states matched by overlap:

| Check (hartree/bohr) | Bar | Largest seen |
|-------|-----|--------------|
| each state's gradient against the difference | 1e-6 | 1.2e-8 SC, 1.0e-8 PC |
| `ρ` of trace zero, the first and third states, against `tr ρ H_eff`'s | 1e-6 | 1.3e-7 SC, 3.0e-10 PC |
| one averaged root, water, against `nevpt2_gradient` | 1e-8 | 3.2e-11 |
| the sum over the atoms, every state | 1e-6 | 5.7e-10 |
| `ρ_IJ ⟨I\|H + F̄\|J⟩` left out of every term | 1e-8 | 5.2e-11 |

Without `K(D⁽²⁾)` in the source the first state is missed by 1.5e-2, the other
two by 5.0e-3 to 5.2e-3.

**The terms' sizes**: the largest element of each, hartree/bohr (the script
prints them). "root" has the pairs in it:

| State | | vacuum: root | H⁽²⁾ | `z` | `explicit`: `Σ ρ_IJ D_IJ` | `D⁽²⁾` | `D_z` | overlap: `K` of the root's | `K(D⁽²⁾)` | `K(D_z)` | total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| first | SC | 2.4e-2 | 1.7e-1 | 1.3e-1 | 1.3e-2 | 4.1e-3 | 7.7e-4 | 2.6e-3 | 2.2e-3 | 3.7e-4 | 2.5e-2 |
| second | SC | 1.7e-1 | 8.4e-2 | 7.2e-2 | 6.2e-3 | 1.2e-3 | 8.5e-4 | 7.3e-4 | 7.7e-4 | 6.7e-5 | 1.6e-1 |
| third | SC | 2.6e-1 | 1.2e-1 | 9.8e-2 | 4.8e-3 | 9.0e-4 | 7.3e-4 | 2.0e-3 | 8.0e-4 | 4.0e-4 | 2.7e-1 |
| first | PC | 2.4e-2 | 1.7e-1 | 1.3e-1 | 1.3e-2 | 4.1e-3 | 8.3e-4 | 2.6e-3 | 2.3e-3 | 3.2e-4 | 2.7e-2 |
| second | PC | 1.7e-1 | 8.3e-2 | 7.2e-2 | 6.2e-3 | 1.2e-3 | 8.3e-4 | 7.3e-4 | 7.8e-4 | 7.1e-5 | 1.6e-1 |
| third | PC | 2.6e-1 | 1.1e-1 | 9.7e-2 | 4.8e-3 | 9.1e-4 | 7.2e-4 | 2.0e-3 | 8.2e-4 | 3.7e-4 | 2.7e-1 |

The pairs' share of the three "root" columns, and the turn's:

| State | | vacuum | `explicit` | overlap | the turn's multipliers |
|---|---|---|---|---|---|
| first | SC | 4.2e-3 | 4.2e-5 | 3.0e-5 | 6.9e-3 |
| second | SC | 2.4e-4 | 4.0e-6 | 2.7e-6 | 2.5e-4 |
| third | SC | 4.3e-3 | 4.3e-5 | 3.1e-5 | 6.4e-3 |
| first | PC | 7.3e-3 | 7.3e-5 | 5.2e-5 | 7.6e-3 |
| second | PC | 2.5e-4 | 4.5e-6 | 2.8e-6 | 3.1e-4 |
| third | PC | 7.4e-3 | 7.4e-5 | 5.3e-5 | 1.1e-2 |

**Two transition densities, kept apart.** `ρ_IJ D_IJ` is `H_eff`'s own mix, in
`mixture`'s second value. The other is the turn's multiplier's, `H⁽²⁾`'s slope
along the turn of two averaged roots over their gap. It is in the CI's share of
`D_z`, with no equation of its own: the turn, `c_J` in I's row and `-c_I` in
J's, has no density in `D̄` at equal weights (6e-17), so no `K` answers it, and
the operator takes it to the gap times its symmetric partner, whose density is
`4 w D_IJ` (to 1e-16) and whose share of `z` is that multiplier. The last column
above is what the gradient moves by when `∂H⁽²⁾/∂x` is projected off the roots.

### `qd_nevpt2_coupling`

`coupling(...)` is `⟨P|dQ/dR⟩` of two QD-NEVPT2 states but for one term,
`h_PQ/(W_Q − W_P) + d^CAS`, by the definition of
[`nevpt2_gradient.md`](../../../docs/nevpt2_gradient.md#the-coupling), each
piece apart:

- `h_PQ = c_Pᵀ (∂H_eff) c_Q` is `qd_nevpt2_gradient.assemble` at
  `Effective.mixing(P, Q)`, whose trace is zero;
- `d^CAS = Σ T_IJ ⟨I|dJ/dR⟩`, `T = ½ (c_P c_Qᵀ − c_Q c_Pᵀ)`, is
  `coupling.py`'s three root pairs mixed (`root_couplings`), so equal weights
  only;
- `d^PT2 = Σ X_xy ⟨x|dy/dR⟩` is not in it: no Python of the tree computes its
  `X`, the first-order wavefunctions' transition density. `orbital_motion` is
  the term at any `X` a caller has, the field's response in it.

`density_motion` is the same response for `tr X D̄`. Both are one Z-vector,
`H z = −s` with `K` in the operator, then `K(D_z)` in the explicit derivative
and in the overlap's (`answer`); a source that reads no `F̄` brings no `K` of
its own.

`test_qd_nevpt2_coupling.py`, 8 tests, 194 s on a shared machine; `skewed_sa3`,
equal weights, IEF-PCM, along one seeded direction, the re-converged step 3e-4
bohr:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| `h_PQ` against `c_Pᵀ H_eff c_Q`'s difference, `c` held, 3 pairs (hartree/bohr) | 1e-6 | 8.5e-8 SC, 1.0e-9 PC |
| `d^CAS` against the mixed CASSCF overlaps', 3 pairs (bohr⁻¹) | 1e-6 | 6.7e-11 |
| `tr X dD̄`, a seeded symmetric `X`, relative | 1e-6 | 9.3e-11 |
| `Σ X_pq ⟨p\|dq⟩`, a seeded `X` on `d^PT2`'s blocks, relative | 1e-6 | 9.0e-10 |
| `h_PQ` of P, Q and of Q, P (hartree/bohr) | 1e-9 | 0 |
| `h_PQ` from the gradients at `(c_P ± c_Q)/√2`, the nuclei cancelling | 1e-9 | 2.6e-10 |

`h_PQ` and `h_QP` are the same number by construction, `ρ` being symmetrized;
the row under it is the one that could fail. Without `K` in the operator `tr X
dD̄` is 4.2e-2 of itself off and `⟨p|dq⟩`'s sum 7.6e-2; without `K(D_z)` in the
overlap's term 2.6e-2 and 5.2e-2; without `K(D_IJ)` in the roots' sources the
first and third states' `d^CAS` 3.2e-3 bohr⁻¹.

**The step does not matter here**, and SC's 8.5e-8 is not the difference's: it
is the same at every step, so it is the closed side's, whose SC `∂H⁽²⁾/∂x` is
itself written to 3.1e-8 (`qd_nevpt2`). The larger of the three pairs:

| | | 1e-3 | 3e-4 | 1e-4 | 3e-5 |
|---|---|---|---|---|---|
| `h_PQ` | SC | 8.5e-8 | 8.5e-8 | 8.5e-8 | 8.5e-8 |
| `h_PQ` | PC | 1.0e-9 | 1.0e-9 | 9.7e-10 | 1.2e-9 |
| `d^CAS` | both | 3.6e-11 | 6.7e-11 | 1.8e-10 | 9.0e-10 |

**The terms' sizes**: the largest element of each; `h_PQ`'s in hartree/bohr,
named as in `qd_nevpt2_gradient`'s table, the last two in bohr⁻¹ (the script
prints them):

| States | | vacuum: root | H⁽²⁾ | `z` | `explicit`: `Σ ρ_IJ D_IJ` | `D⁽²⁾` | `D_z` | overlap: `K` of the root's | `K(D⁽²⁾)` | `K(D_z)` | `h_PQ` | `h_PQ`/gap | `d^CAS` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| first, second | SC | 3.8e-2 | 4.3e-3 | 3.5e-2 | 1.3e-3 | 1.5e-4 | 1.5e-3 | 6.5e-4 | 2.9e-5 | 6.5e-4 | 6.5e-4 | 4.2e-3 | 2.8e-1 |
| first, third | SC | 1.7e-1 | 2.1e-2 | 1.7e-1 | 1.8e-3 | 4.4e-4 | 2.1e-3 | 1.2e-3 | 3.7e-4 | 1.6e-3 | 4.4e-2 | 1.3e-1 | 7.6e-1 |
| second, third | SC | 1.1e-1 | 2.7e-3 | 1.0e-1 | 1.8e-3 | 3.0e-4 | 1.3e-3 | 1.2e-3 | 3.9e-5 | 1.1e-3 | 8.7e-3 | 4.3e-2 | 6.6e-1 |
| first, second | PC | 3.8e-2 | 3.9e-3 | 3.7e-2 | 1.3e-3 | 2.6e-4 | 1.6e-3 | 6.5e-4 | 3.6e-5 | 7.0e-4 | 5.5e-4 | 3.6e-3 | 2.8e-1 |
| first, third | PC | 1.7e-1 | 1.9e-2 | 1.9e-1 | 1.8e-3 | 4.2e-4 | 2.6e-3 | 1.2e-3 | 3.5e-4 | 2.0e-3 | 7.5e-2 | 2.1e-1 | 7.6e-1 |
| second, third | PC | 1.1e-1 | 4.5e-3 | 1.0e-1 | 1.8e-3 | 2.8e-4 | 1.3e-3 | 1.2e-3 | 2.7e-5 | 1.1e-3 | 8.9e-3 | 4.4e-2 | 6.6e-1 |

The gaps are 0.154, 0.355 and 0.201 hartree. In these states `d^CAS` is most of
the coupling.

**What the tree's definition leaves out**, and so this one: `⟨Ψ¹_P|∇Ψ¹_Q⟩`, of
second order, and `⟨P|∇Ψ¹_Q⟩`, of first. The second is no smaller than what is
kept: `⟨I|Ψ¹_J⟩` is zero at every geometry, so `⟨I|∇Ψ¹_J⟩ = −⟨Ψ¹_J|∇I⟩`, and
mixed over the states it is `d^PT2` once more. The first-order sum would have
`d^PT2` twice.

### `dw_qd_nevpt2`

`gradient(response, contraction, ρ, second, derivative)` is `d tr ρ H_eff/dR`
at a `dynamic_gradient.Response` and a held `ρ = c_P c_Pᵀ`. It is that module's
bordered system with `qd_nevpt2_gradient`'s source, and

    p_r = ∂W_P/∂w_r = tr K(d) D_r + ∂(tr ρ H⁽²⁾)/∂w_r|_F̄
    d = Σ ρ_II Δ_I + Σ_{I≠J} ρ_IJ D_IJ + D⁽²⁾

at fixed orbitals and CI. The second term, `fock_share`, is the vacuum's `q`:
the weights in the averaged density whose Fock matrix makes the core and
virtuals canonical. It is a five-point difference of `H⁽²⁾`, step 1e-3 of a
weight, 1 s a state. The gradient is `qd_nevpt2_gradient`'s expression at the
system's `z`, plus `Σ u_r ∂_R E_r`. `z` is not solved for again: at β = 10, PC,
MINRES stopped at 4.9e-9 over its bar of 3.3e-9 on a source without the
field's share.

The script writes `qd_nevpt2.derivatives` at `dynamic`'s points to
`data/dw_qd_nevpt2/` (212 kB; 4 to 5 min a point and contraction).

`test_dw_qd_nevpt2.py`, 10 tests, 280 s on a shared machine; `dynamic`'s IEF-PCM
points, β = 3 and 10, SC and PC, all three states. The direction is seeded and
free of rigid motion, the step 3e-5 bohr, the states matched by overlap:

| Check | Bar | Largest seen |
|-------|-----|--------------|
| each state's gradient against the re-converged difference (hartree/bohr) | 1e-6 | 4.3e-8 SC, 8.8e-9 PC |
| `∂W_P/∂w_r` against the difference at fixed orbitals and CI (relative) | 1e-7 | 4.2e-8 SC, 3.8e-8 PC |
| β = 0 against `qd_nevpt2_gradient` (hartree/bohr) | 1e-8 | 6.0e-11 |
| the sum over the atoms, every state (hartree/bohr) | 1e-6 | 7.6e-10 |

The weights' step is 4e-4. At 1e-3 the third weight of β = 10, 1.3e-4, leaves
1e-9 hartree of truncation, 2.2e-6 of the first state's; at 3e-4 it is 3e-12. The
difference holds `ρ` and takes in `ρ_IJ ⟨I|H + F̄|J⟩`, zero at the point, which
moves with `F̄`; the eigenvalues of `H_eff` alone would leave it out.

**What is missed without each term**, along the direction, hartree/bohr:

| β | State | | `K(Σ δw_r D_r)` everywhere | `tr K(d) D_r` alone | `fock_share` | every `δw` |
|---|---|---|---|---|---|---|
| 3 | first | SC | 2.4e-5 | 4.2e-5 | 6.6e-5 | 3.3e-4 |
| 3 | second | SC | 6.9e-5 | 4.1e-5 | 1.9e-5 | 8.1e-4 |
| 3 | third | SC | 1.2e-4 | 9.1e-5 | 1.1e-4 | 7.4e-3 |
| 3 | first | PC | 1.9e-5 | 6.2e-5 | 7.6e-5 | 1.1e-4 |
| 3 | second | PC | 6.8e-5 | 4.7e-5 | 1.7e-5 | 8.5e-4 |
| 3 | third | PC | 1.9e-4 | 3.3e-5 | 9.1e-5 | 8.4e-3 |
| 10 | first | SC | 3.7e-4 | 4.1e-4 | 1.6e-4 | 2.2e-3 |
| 10 | second | SC | 2.1e-3 | 1.7e-3 | 4.0e-4 | 1.5e-2 |
| 10 | third | SC | 2.7e-4 | 2.2e-4 | 5.4e-4 | 3.7e-2 |
| 10 | first | PC | 3.5e-4 | 5.8e-4 | 1.4e-4 | 3.2e-3 |
| 10 | second | PC | 2.1e-3 | 1.8e-3 | 3.9e-4 | 1.3e-2 |
| 10 | third | PC | 2.7e-4 | 6.0e-4 | 2.4e-5 | 5.8e-2 |

The first column's is in the test. The last is `qd_nevpt2_gradient` as it is, at
the converged weights. Every one is over ten times the bar.
