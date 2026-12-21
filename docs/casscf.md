# Rust rebuild: the CASSCF energy

This page is the design of record for `[casci]` and `[casscf]`: the
complete-active-space CI over the SCF's orbitals, and the two-step,
state-averaged CASSCF that optimizes the orbitals and the CI of `nroots`
roots until the weighted energy is stationary in both, each over the
density fitting of the SCF's `EriManager`. It is written before its
milestone, as [`conventional_eri.md`](conventional_eri.md) was, from
`cpp-final:src/ci`, `cpp-final:src/response` and
`cpp-final:src/mcscf/solve`, with the milestone's decisions in place of
the C++ tree's, and keeps only what spans the pieces: the crates and
their edges, the conventions every piece shares, the loop, the step, what
runs where, the config, the bars and the issue that builds each piece.
Each piece's own spec is its rustdoc page ([`design.md`](design.md),
"Where a design lives"). Each rule it states has a row in
[`rules/mcscf.md`](rules/mcscf.md), "The CASSCF energy", naming its check. The
CASSCF gradient and the nonadiabatic coupling are designed on a page of
their own (#3077).

## The decisions

| Question | Decision | Why |
|---|---|---|
| Which ERI | Density fitting alone, the SCF's `EriManager` and its aux set; `[eri] mode = "conventional"` refused | Every correlated method uses the ERI of the preceding SCF ([`mp2.md`](mp2.md), "The energy"); the C++ tree's integral-direct and approximate-Hessian modes have no counterpart here |
| Where the CI runs | gpu0, fp64 alone | Its size is the active space's, not the molecule's, so there is nothing to split; the C++ tree's single-precision first stage saved iterations it no longer needs once warm-started, and is not ported |
| Which crates | `fb-ci`, the determinant CI over plain arrays; `fb-mcscf`, the orbital side and the loop; the steps in `fb-steps` | "The two crates" |
| The step | `fb-orbital-opt`'s TRAH, generalized (#3054), over the CI-relaxed Hessian as a `LinearOperator` | One trust-region augmented Hessian in the tree rather than the C++ loop's own subspace code beside the SCF's |
| The trust region | `trah`'s own radius policy; the C++ loop's negative-curvature cut an option, off | The C++ loop's doubling and halving were tuned against its own subspace solver, and its cut, measured on this loop, cuts no step ("The step", "Measured") |
| The CI's response | Computed per product, the Schur complement over the orbital pairs alone | No joint (x, c) augmented Hessian: the CI is re-solved each macro iteration, so only the orbital step needs the coupling |

## The two crates

- **`fb-ci`** (`ci/gpu` over `ci/kernels/`) is determinant CI over plain
  arrays: a number of orbitals, electron counts and, for the sigma, E_core,
  h_eff and (tu|vw) as arrays set per call. It never sees a basis, a
  molecule or an SCF, so it **never depends on `fb-integrals`, `fb-basis`
  or `fb-io`**, by an edge of any kind or a chain of them. Its modules are
  `strings` (#3055), `sigma` (#3059), `rdm` (#3061) and `solver` (#3062):
  the 2-RDM is a module of it, not a crate, since it shares the kernel
  library, the `unsafe` status and the dependents.
- **`fb-mcscf`** (`mcscf/gpu`) is the orbital side, over `fb-ci`,
  `fb-integrals` (the active-space integrals and the J/K passes) and
  `fb-orbital-opt` (the step): the packed pairs and exp(κ) (#3057), the
  Fock matrices, the energy and the gradient (#3060), the orbital Hessian
  at fixed CI (#3063), the CI-relaxed Hessian (#3065) and the loop
  (#3066). It launches no kernel of its own and forbids `unsafe`.
- **`fb-orbital-opt` depends on neither.** Its boundary with `fb-scf` is
  its link footprint ([`design.md`](design.md), "What it depends on, and
  what depends on it"), and a second caller does not change it: the
  CASSCF hands `Trah` its gradient, its preconditioner and its Hessian as
  a `fb_recipes::LinearOperator`, as the SCF does.
- **`fb-steps`** holds `[casci]` (#3064) and `[casscf]` (#3067), and the
  selection by index both share.

## Orbitals, pairs and conventions

**The orbital order.** C's columns are the core [0, n_core), the active
space [n_core, n_occ), n_occ = n_core + n_cas, then the virtuals, the
order `EriManager::active_space` takes them in. The selection puts the
SCF's orbitals in it: `active` names the active orbitals by their 0-based
index, and with none given they are the frontier orbitals.

**The packed pairs.** A rotation is C exp(κ), κ real antisymmetric, and
only the pairs that change the energy are kept: core–active, core–virtual
and active–virtual. Rotations within one space are redundant and are not
carried. The pairs are x_pq, **p > q**, κ_pq = x_pq and κ_qp = −x_pq,
packed **column by column of κ's lower triangle**, q outer, p ascending:

| Packed | Pairs | Count |
|---|---|---|
| [0, n_core (n_mo − n_core)) | q core, p in [n_core, n_mo) | n_core (n_mo − n_core) |
| then | q active, p in [n_occ, n_mo) | n_cas (n_mo − n_occ) |

so x_pq with q core is at q (n_mo − n_core) + (p − n_core), and with q
active at n_core (n_mo − n_core) + (q − n_core)(n_mo − n_occ) + (p − n_occ).
The packed vector is two column-major blocks of an `n_mo × n_mo`
column-major matrix, so a pack is two 2D copies on gpu0 and no kernel,
and an unpack the same two copies into a zeroed matrix with each block's
negated transpose beside it by a `geam`. Everything over the pairs shares this order: the gradient, the
Hessians' products and diagonal, the step. It is PySCF's
`uniq_var_indices` mask read column-major, where PySCF reads it row-major,
so a test comparing with PySCF matches pairs by (p, q), not by position.

**The gradient and the Hessian** are the first and second derivatives in
that coordinate:

```text
E(C exp(κ(x))) = E + g·x + ½ xᵀ H x + O(x³)       g_pq = 2 (F_pq − F_qp)
```

with F the generalized Fock below: twice PySCF's `mc1step.gen_g_hop` g,
`h_op` and `h_diag`. `newton_casscf.gen_g_hop`, which the state-averaged
gradients call through `get_wfn_response`, already returns the tree's g:
only `mc1step`'s is half of it.

**exp(κ)** of the full `n_mo × n_mo` κ is taken by a real route: −κ² is
symmetric positive semi-definite, `−κ² = V Θ² Vᵀ` by one `syevd` on gpu0,
and

```text
exp(κ) = V cos Θ Vᵀ + κ V (sin Θ / Θ) Vᵀ
```

the eigenvalues read once and the two diagonals formed on the host, sin θ / θ
by its series where θ² is under 1e-8. No complex eigensolve and no kernel.
GDM's rotation serves the occupied–virtual block alone, so it is not
reused.

**The CI's conventions are PySCF's.** The occupation strings of one spin
are in `cistring` order, addressed lexically onto [0, C(n_cas, N)); a
determinant is a pair of strings, and a CI vector is laid out alpha-major,
so it matches `fci.direct_spin1`'s element for element. γ and Γ are
spin-summed, state-averaged at the weights, in `make_rdm12`'s convention,
γ_tu at t + n_cas u and Γ_tuvw at t + n_cas (u + n_cas (v + n_cas w)).

## The energy at fixed orbitals

Each macro iteration starts from the active-space integrals at the current
C, `EriManager::active_space`: E_core (V_nn included), h_eff, (tu|vw), ppaa
= (pq|uv) and papa = (pu|qv), on gpu0, from the manager's J/K passes over
every GPU and its orbital-block transform. The CI is solved over them, γ
and Γ taken at the weights, and then, with P_c = C_core C_coreᵀ:

| Quantity | From |
|---|---|
| F^I = Cᵀ h C + Cᵀ (2 J[P_c] − K[P_c]) C | the manager's J/K pass of the core's factor |
| F^A_pq = Σ_tu γ_tu [(pq\|tu) − ½ (pt\|qu)] | ppaa and papa |
| F_pq, q core | 2 (F^I + F^A)_pq |
| F_pt, t active | Σ_v F^I_pv γ_vt + Σ_uvw (pu\|vw) Γ_tuvw |
| F_pq, q virtual | 0 |
| g_pq = 2 (F_pq − F_qp) | packed |
| E = E_core + Σ_tu h_eff,tu γ_tu + ½ Σ_tuvw (tu\|vw) Γ_tuvw | the weighted energy |

A CASCI is this once, at the SCF's orbitals, with each root's γ and its
natural occupations.

## The CI

`fb-ci`'s `solve` finds the lowest `nroots` roots of one spin through
`fb-recipes`' Davidson over the sigma, σ = Hc, the spin held by the
penalty λ (S² − S(S+1)), with ⟨S²⟩ per root. The spin is the molecule's:
N_α − N_β = 2S of `nelecas`, so a singlet's roots are singlets and a
triplet's triplets. The residual tolerance is relative, to max |H̃_ii|,
the penalized diagonal's largest element, total: a lower bound of ‖H̃‖₂,
so at least as tight a bar as the C++ tree's max(|θ|, ‖H‖₂), and the
scale the loop's schedule and its floor are relative to. A `start` warm-starts it: a
solve from its own converged roots takes no iteration.

## The loop

`fb-mcscf`'s `solve`. Each macro iteration, at the current C:

1. **The integrals**, as above.
2. **The CI**, warm-started from the last iteration's roots, those of the
   last orbitals, accepted or rejected (the first from `ci_guess`, or the
   solver's own guesses). Its relative tolerance is
   **min(1e-8, 1e-4 ‖g‖²)** of the last iteration's ‖g‖, held at or above
   the floor below, so the early iterations do not over-solve. ‖g‖², not
   ‖g‖: the steps converge quadratically, so the CI has to keep ahead of
   the next ‖g‖ (at 1e-4 ‖g‖ the C++ tree measured one macro iteration
   more on every case). When the last step's model gradient at its
   trial, `|μ| ‖x‖` (TRAH's level shift μ and the step's length), is the
   larger, it is the ‖g‖ the schedule takes: a step along negative
   curvature leaves a near-converged point for one whose ‖g‖ is far above
   the last, and a CI asked to the floor there from the old roots does
   not converge in its 100 iterations (#3235). A step TRAH solved to its
   tolerance has `|μ| = |gᵀx| ≤ ‖g‖ ‖x‖`, under the last ‖g‖ inside the
   largest radius of 1, so only such a step moves the schedule.
3. **The RDMs, the energy and the gradient** at the weights.
4. **Convergence**: |ΔE| < `conv_tol` over the last accepted iteration and
   ‖g‖ < `conv_tol_grad`. The first iteration has no ΔE, so the loop takes
   at least two.
5. **Rejection**: a rise of the weighted energy past 1e-11 hartree over
   the last accepted iteration rejects the trial ("The step").
6. **The step** over the CI-relaxed Hessian, and the trial C exp(κ).

**The CI's floor under ‖g‖.** The CI's tolerance is relative, so its
absolute residual is about tolerance · max(1, |E|), and late in the loop,
where a warm start already under it takes no Davidson step, ‖g‖ is free
to drift to a few times that residual (the C++ tree measured up to ~3.5).
So the floor is `ci_tolerance_for(conv_tol_grad, E, ci)`: the CI's own
floor, 1e-12 by default, tightened until the absolute residual it allows
is 1e-2 of `conv_tol_grad`, and never below 1e-14 relative, where
Davidson still converges. With the default `conv_tol_grad` it is the CI's
own floor.

**The final CI.** The schedule sets an iteration's CI tolerance from the
previous ‖g‖, so an iteration can converge on a CI looser than the floor.
Its energies are second order in the residual, but the CI vectors, the
RDMs and ‖g‖ are first order, and so is every non-variational consumer (a
state-specific gradient, a coupling). So a converged iteration whose CI
was looser re-solves it at the same orbitals to the floor, warm from its
own roots, and rebuilds the RDMs, the energy and the gradient over it; if
‖g‖ or ΔE is then no longer under its bar, the loop goes on from there,
the schedule at its floor. A CASCI's one solve is at the floor.

**The weights** are refused unless non-negative, `nroots` of them and
summing to 1 within 1e-12; empty means equal, 1 / `nroots` exactly.

**The solution** holds C, the roots at C (each energy, ⟨S²⟩ and the CI
vectors on gpu0, C and the vectors in the caller's buffers), the weighted energy, ‖g‖, the weighted γ and Γ, each
root's γ, the weights, and one record per macro iteration: the energy,
ΔE, ‖g‖, the radius, the CI's Davidson iterations, the step's
micro-iterations and Hessian products, and whether it was accepted.

## The CI-relaxed Hessian

H is the orbital Hessian at fixed CI (#3063), each product's J and K
through the manager. With the CI re-solved each macro iteration, the
energy the loop minimizes is E(x) with the CI relaxed, whose Hessian is
the Schur complement of the coupled one over (x, δ), δ_r ⊥ c_r the change
of root r:

```text
H̃ = H − H_oc H_cc⁻¹ H_co      (H_co x)_r = 2 w_r (1 − c_r c_rᵀ) H′(x) c_r
(H_cc)_r = 2 w_r (H₀ − E_r)    H_oc δ = Σ_r 2 w_r ⟨δ_r| H′(·) |c_r⟩
```

H′(x) the derivative of the active-space Hamiltonian along κ(x). A
product of H̃ is H's plus, per column:

- **H′(x)** on the host, from F^I, ppaa and papa read back once a macro
  iteration. With C ← C(1 + κ) and T = n_core + t,
  (tu|vw)′ = X_tuvw + X_utvw + X_vwtu + X_wvtu, X_tuvw = Σ_p κ_pT (pU|vw),
  and h_eff′_tu = Σ_p (κ_pT F^I_pU + κ_pU F^I_Tp) + Σ_p,i κ_pi
  (4 (pi|tu) − (pt|iu) − (pu|it)), i core. **No J or K**: every integral
  it takes has two active indices. E_core′ is left out, since it
  multiplies c_r, which the projector removes.
- **b_r = H′ c_r**: a second sigma, its integrals set to (0, h_eff′,
  (tu|vw)′), applied to the roots.
- **δ_r** by `fb-recipes`' conjugate gradients on H₀ − E_r off every
  root (the projector 1 − Σ_s c_s c_sᵀ), preconditioned by
  1 / max(|diag(H₀) − E_r|, 1e-3), every root of weight in one solve over
  the product's columns (#4188: a diagonal and a shift a root, so a
  sweep's two host reads are the product's, not a root's), deflated
  from a step's second product on by the Ritz vectors its first
  harvests (`fb_mcscf::zvector`, "Deflation"; #3998), to 1e-8 of the right-hand
  side, the loop's unless it is given a share of ‖g‖ ("The response's
  stop"); the Z-vector builds H̃ at its own, 1e-2 of its tolerance
  ([`casscf_gradient.md`](casscf_gradient.md), "The state-averaged
  Lagrangian"). The other roots' part is exact, −(c_s · b_r) / (E_s − E_r) c_s: it is
  what makes H̃ the Hessian of Σ_r w_r E_r at unequal weights, and cancels
  at equal ones.
- **H_oc δ** is the gradient in x of h_eff′·γ_T + ½ (tu|vw)′·Γ_T,
  γ_T = Σ_r w_r (⟨c_r|E|δ_r⟩ + ⟨δ_r|E|c_r⟩): half the difference of the
  RDMs of c + δ and of c − δ at the weights, two `rdm12` calls, and the
  adjoint of the H′ map on the host, packed.

So H̃ costs H's J and K, and per product adds (1 + the CG's iterations)
sigmas a root, two RDMs and O(n_mo n_cas⁴) host work: 0.7 to 4% of a
product's time on the C++ tree's cases.

## The step

**`fb-orbital-opt`'s `Trah`, generalized** (#3054): it takes its variable
count, the gradient as a vector of that length and the preconditioner's
tail, and its model is `q(x) = gᵀx + ½ xᵀMx` with no factor of the
caller's. The CASSCF hands it n_pairs, g, H̃ as its `LinearOperator`, and
diag(H) on the host (H's diagonal, not H̃'s: the CI's response to it is
not built, and the C++ tree measured H's preconditioning well enough),
which the Davidson shifts (below). Its augmented Hessian's Davidson takes the
micro-iterations, to `trah`'s residual, a tenth of ‖g‖, and at most its
`MAX_MICRO` products; with fixed weights and ‖g‖ under 1e-3, to a tenth
of `‖g‖² / 1e-3` held at or above `conv_tol_grad`, so the loop's tail
converges quadratically, not at the tenth's linear rate
(`Tenants::micro_per_gradient`, an internal flag as the response's share
is, 0 for `trah`'s own; #3140, "Measured"). With dynamic weights the tail
is the weights' fixed point ("Dynamic weights"), which a tighter step does
not speed up, and the stop is `trah`'s own. The step is searched in the Davidson's subspace by α, the
level-shifted Newton step `x = −(H̃ − μ)⁻¹ g`, μ below H̃'s lowest
eigenvalue, so it descends past a saddle along the negative curvature;
`Trah::within` fits it to the trust radius with no further product.

**A symmetric saddle is left the way rounding points** (#3583). Where the
loop reaches a stationary point of the average that keeps a mirror and
the curvature along a rotation breaking it is negative, the gradient's
component along that rotation is zero but for rounding, so the step's
sign along it, and the image the loop lands on, is the J/K pass's
rounding's, which differs from run to run. Water cc-pVDZ CAS(4,4) SA-2 at
(0.7, 0.3) over the default active space is such a case: by its third
macro iteration the loop is at the C₂ᵥ point, |g| 1.6e-2, and from there
two runs reach the same energy at the two images, their gradients the
same with the H atoms swapped and y negated. Whether the step leaves at
all is rounding's too: of two runs of water's SA-3 at (0.4, 0.4, 0.2),
one left in 15 macro iterations and one converged at the saddle in 8,
4.5 mEh higher, which the Z-vector's probe then refuses. Nothing in the
loop picks an image: its guess, the CI's start and the Davidson's are
each the same on every run, and making the rounding the same is bitwise
equality, which the tree does not pursue ([`testing.md`](testing.md),
"Acceptance criteria: one run, a bar from analysis"). So the seven
examples whose answer would be one image or the saddle,
`casscf_sa_gradient.toml`, `casscf_dw_gradient.toml`,
`casscf_nac.toml`, `casscf_dw_nac.toml`, `qd_nevpt2_gradient.toml`,
`casscf_sa_hessian.toml` and `casscf_dw_hessian.toml` (#3588), take
`water_cs.xyz`, the same water with one O–H bond stretched to 1.0 Å,
which has no mirror exchanging the H atoms: two runs of each give the
same gradient or coupling element for element to 6e-14, and the same
Hessian to 2e-11 of its 0.67, the rounding its CP columns carry under
their 5e-11 residual (the RTX 3080, CUDA).

**The preconditioner is shifted** (#3254): the augmented Hessian's
diagonal `[0, diag(H)]` less each Davidson iteration's Ritz value θ,
`(diag − θ)⁻¹`, Davidson's own form, each denominator held off zero at
1e-8 with its sign kept (`fb_recipes::davidson::Preconditioner::Shifted`,
which `Trah::solve` takes in place of the tail). At the start θ is 0 and
it is the signed `1 / diag(H)`; once θ falls below the diagonal it is
positive, as the exact one at μ, which lies below H̃'s lowest eigenvalue,
is. The diagonal is indefinite at a state average's first macro
iterations (9 to 11 of `casscf_sa.toml`'s 131 pairs negative, |diag(H)|
down to 1e-4 against a largest of 96), and there the fixed signed
`1 / diag(H)` stopped at `MAX_MICRO`. Against it, in one process on the
same H̃ and g each macro iteration, the shifted one taken (an uncommitted
harness at f0203e30, the release binary, the RTX 3080, CUDA):

| Example | Products over the run's solves, fixed → shifted | Macro iterations at `MAX_MICRO`, fixed → shifted |
|---|---|---|
| `casscf.toml` | 46 → 34 | 1 (the first, 16 → 6) → 0 |
| `casscf_sa.toml` | 81 → 56 | 2 (the second, 16 → 5; the third, 16 → 9) → 0 |
| `casscf_dw.toml` | 81 → 65 | 1 (the third, 16 → 6) → 0 |
| `casscf_gradient.toml` | 53 → 41 | 1 (the first, 16 → 6) → 0 |
| `casscf_sa_gradient.toml` | 89 → 76 | 1 (the first, 16 → 5) → 0 |
| `casscf_nac.toml` | 99 → 83 | 1 (the first, 16 → 6) → 0 |
| `casscf_dw_gradient.toml`, `casscf_dw_nac.toml` | 78 → 67 | 0 → 0 |

Whole solves with either reach the same energy, to 1e-12 (dynamic
weights' to 2.1e-9, within the 3e-9 that `WEIGHTS_TOL`'s 1e-8 on the
weights leaves at their roots' 0.30 hartree gap), in the same macro
iterations but on `casscf_sa_gradient.toml` and `casscf_nac.toml`, where
the shifted one takes one more (12 against 11, 13 against 12) and still
fewer products (76 against 94, 83 against 93); and each Z-vector
converges (`casscf_sa_gradient.toml`'s in 28 products to 9.2e-11,
`casscf_nac.toml`'s in 19 to 1.2e-11). Near convergence, where diag(H)
is positive and well above θ, the two take the same products to the
same μ.

A Davidson from the head's unit vector can still converge on a pair
above the lowest while θ is above part of the diagonal: `casscf_sa.toml`'s
second macro iteration converges at μ −6.2e-3, where the fixed one's
capped Ritz value, an upper bound on the lowest, is −4.3e-2. The trust
region and the energy's rejection hold the step, and the solve reaches
the same solution. Of the fixed forms #3215 measured, the signed one
floored at 1e-2 takes `casscf_sa.toml` to a higher solution,
−75.952016 hartree against −75.955972 (the same run). The positive
`1 / max(|diag(H)|, 1e-2)` reaches the same solutions as the shifted one
on `casscf_sa.toml` and the four Cs examples, in 62, 75, 85 and 83 TRAH
products against the shifted one's 55, 76, 67 and 83 (`casscf_sa.toml`,
`casscf_sa_gradient.toml`, the two with dynamic weights, which share a
CASSCF, and `casscf_nac.toml`), and each Z-vector after it converges.
#3215 saw that Z-vector's `pcg` meet `p·Ap < 0` on
`casscf_sa_gradient.toml` and `casscf_dw_gradient.toml`, but those runs
were at the saddle of `active = [2, 3, 5, 6]` (#3404), where H̃ itself
is indefinite, so that measurement says nothing of the form and is
dropped. The shifted one is kept as Davidson's own form; on these
examples the positive one does not lose a solution.

**The trial** is C exp(κ(x)). Its weighted energy needs the next
iteration's integrals and CI, so the trial is the next macro iteration's
point: a rise past 1e-11 hartree over the last accepted iteration rejects
it, C returns to the accepted orbitals, and the step is searched again in
the same subspace at `SHRINK` of its length, with no new product; an
accepted trial sets the radius by `trah`'s `updated`, from the ratio of
the actual to the predicted change, but only when the predicted change is
above the same 1e-11 hartree; otherwise the radius stays, since the actual
change is then the energy's noise and the ratio says nothing of the model
(#3744; the SCF's TRAH keeps the same guard at its pass's rounding,
#3750).

**`trah`'s own radius policy**, not the C++ loop's: its initial radius,
its `SHRINK` and growth and its largest radius. The C++ doubled the
radius from 0.5 and halved it on a rejection, and measured those against
its own subspace solver, which a generalized TRAH replaces.

**Not carried:**

- **The negative-curvature cut, by default.** The C++ loop cut a step
  along negative curvature, `xᵀH̃x < 0`, to a quarter of the radius
  unless the last accepted step's change was within a quarter of its
  model's and the gradient drove it, `|gᵀx|` at least a tenth of
  `|xᵀH̃x| / 2`. `Tenants::negative_curvature_cut` carries it, off by
  default: `gᵀx` from the step's Ritz vector against g, read once,
  `xᵀH̃x` twice the model's change less it, and a cut step searched again
  in TRAH's subspace at a quarter of the radius, with no product. On
  every case of "Measured" it cuts no step (#3140), as the C++ tree's cut
  nothing at its shipped CI ceiling.
- **The level shift.** The C++ model was H̃ + 1e-8, to bound a step along
  a mode flatter than H̃'s products resolve (~1e-10, the CG's and the CI's
  residuals). TRAH's step is bounded by its radius, and the shift is the
  second thing a case that cycles near convergence would try.
- **The persistent subspace** across a macro iteration's solves: TRAH takes
  one solve a macro iteration and re-searches its own subspace on a
  rejection.

## The response's stop

Each product of H̃ solves the CI's response δ by conjugate gradients
("The CI-relaxed Hessian"), to the C++ tree's fixed 1e-8 of the
right-hand side off the roots. The step's Davidson only asks its residual
to a tenth of ‖g‖, so the loop can instead stop the response at
`solve::response_tolerance_for(share, ‖g‖)`, **`share ‖g‖` held between
1e-8 and 1e-4**, ‖g‖ the point's, the one TRAH's tolerance is a tenth of.
`Tenants::response_per_gradient` sets the share; **0, the default, is
the fixed 1e-8** at every step, since the measurement below misses #3998's
win condition.

The share measured is 1e-2. A response solved to a relative residual τ
leaves δ off by about τ ‖P b‖ over the gap of H₀ − E_r off the roots, and
a product off by τ times the scale of H̃'s CI part, `H_oc H_cc⁻¹ H_co`,
H̃'s own scale, order 1 hartree. At `τ = 1e-2 ‖g‖` a product is off by
about a hundredth of ‖g‖, a tenth of what the Davidson leaves in its
residual, so the step is the inexact Newton step it was at 1e-8 and the
loop's rate is kept. Under ‖g‖ 1e-6 the stop is the fixed 1e-8; the
loosest, 1e-4, binds where ‖g‖ is 1e-2 or more, the first steps, where a
small gap above the roots could make the CI part's scale large. The
Z-vector's own response stop is unchanged
([`casscf_gradient.md`](casscf_gradient.md), "The state-averaged
Lagrangian").

Against the fixed stop, each pair in one process from the same start
(an uncommitted harness running the loop at the share 0, then 1e-2;
DF-CASSCF counts vary from run to run), the release binary, the RTX 3080
for the L-RSB and decapentaene and the gfx1200 for the water cases:

| Case | Stop | Macro | Micro | Sweeps | Sigmas | J/K passes | CASSCF s |
|---|---|---|---|---|---|---|---|
| L-RSB SA(2)-CAS(12,12), carried one 0.5 fs MD step (300 K), to ‖g‖ 1e-7 | 1e-8 | 7 | 38 | 4943 | 5071 | 271 | 309 |
| | 1e-2 ‖g‖ | 7 | 38 | 4032 | 4160 | 271 | 294 |
| Decapentaene SA(2)-CAS(10,10), its π, from the SCF, to 1e-6 | 1e-8 | 6 | 18 | 1356 | 1408 | 109 | 5.1 |
| | 1e-2 ‖g‖ | 6 | 18 | 785 | 837 | 109 | 4.6 |
| Water SA3 (0.4, 0.4, 0.2), `water_cs.xyz`, to 1e-8 | 1e-8 | 9 | 33 | 579 | 729 | 109 | 0.24 |
| | 1e-2 ‖g‖ | 9 | 33 | 528 | 678 | 109 | 0.20 |
| Water SA2 equal, `water_cs.xyz`, to 1e-8 | 1e-8 | 13 | 83 | 1281 | 1565 | 229 | 0.45 |
| | 1e-2 ‖g‖ | 13 | 83 | 1140 | 1424 | 229 | 0.38 |
| Water SA2 (0.7, 0.3) at C₂ᵥ over `[2, 3, 5, 6]`, #3579's saddle, to 1e-8 | 1e-8 | 8 | 24 | 341 | 409 | 86 | 0.15 |
| | 1e-2 ‖g‖ | 8 | 24 | 287 | 355 | 86 | 0.13 |

Sigmas are the step's response's, in its solves and for H′ c. Every pair
takes the same macro iterations, micro-iterations and J/K passes (the
L-RSB's and decapentaene's each macro iteration the same micro-iterations
and the same ‖g‖ to four digits) and reaches the same weighted energy to
2e-12 hartree; the saddle converges to
the same point under both. The share saves 9 to 41% of the sigmas and
none of the J/K passes, which are H's and the Davidson's alone, and 5% of
the L-RSB's CASSCF: on the 3080 its step is 42 to 47 s of 54 to 58 s a
macro iteration, and the sweeps fall only from 78 to 42 a solve at 1e-4,
the conjugate gradients' slow start being most of a solve. The win
condition was fewer sigmas and fewer J/K passes on the carried-start
L-RSB, so the default stays; a preconditioned response or a coupled
orbital and CI step, which can change the micro-iterations, is what is
left of #3998. These counts are the unpreconditioned response's; the
preconditioned one (#4192) takes about 46 sweeps a solve on the same
carried L-RSB at the fixed stop (below, "The step's response").

## Where it runs and what it holds

Every J and K of the loop is the SCF manager's pass over every GPU, under
the manager's lock and every GPU's: F^I's, H's products' and the
active-space integrals', each fragment reduced onto gpu0 by the manager
([`programming_model.md`](programming_model.md), "The EriManager"). Every
other piece runs on gpu0: the CI, the RDMs, the Fock's gemms, exp(κ), the
step's Davidson and the trial's rotation. The H′ map and its adjoint run
on the host. So `[casci]` and `[casscf]` are all-GPU steps that reach the
other GPUs through the manager alone.

What the steps hold besides the manager's own, each a function of
(n_mo, n_cas, `nelecas`, `nroots`) declared in `mem_budget`'s scratch
layout ([`memory.md`](memory.md), "Step scratch"):

| Held on gpu0 | Size |
|---|---|
| The strings and their replacement lists, one copy a spin | C(n_cas, N_σ) strings and their links |
| The CI vectors, the last roots and the new | 2 `nroots` · dim, dim = C(n_cas, N_α) C(n_cas, N_β) |
| The Davidson's subspace and the sigma's scratch | the solver's query |
| The integrals | n_cas² + n_cas⁴ + 2 n_mo² n_cas² |
| The Fock matrices and the gradient | 3 n_mo² + n_pairs |
| γ and Γ | n_cas² + n_cas⁴ |
| The relaxed Hessian's blocks b, δ and its CG's vectors | a few `nroots` · dim |
| TRAH's subspace | `MAX_MICRO` + 1 columns of n_pairs |
| exp(κ) | a few n_mo² and its `syevd` work |

**`[casci]`'s `CasciOutput`** holds the roots' energies, ⟨S²⟩, 1-RDMs and
natural occupations on the host, and on gpu0 C (`n_ao × n_ao`, in the
space's order) and the roots' CI vectors (`nroots` · dim) only where a
reader asks them kept: `[nevpt2]` over a `[casci]`, through `casci`'s
request (`KeepReference`, #3500). A `[casci]` that no `[nevpt2]` reads
keeps neither, and its budget is as before.

The host holds F^I, ppaa and papa for the H′ map. At a fixed active space
every one of these is O(n_mo²) in the molecule, so none is batched
([`memory.md`](memory.md), "Batched only"): the O(N³) work is the
manager's passes, which are.

## Config

`[casci]` and `[casscf]` each follow the SCF, RHF or ROHF, with the
selection's keys:

| Key | Default | Meaning |
|---|---|---|
| `ncas` | (required) | Active orbitals |
| `nelecas` | (required) | Active electrons; with the multiplicity, N_α and N_β |
| `active` | the frontier orbitals | The active orbitals' 0-based indices in the SCF's order |
| `nroots` | 1 | Roots of the molecule's spin |

`[casscf]` adds:

| Key | Default | Meaning |
|---|---|---|
| `weights` | equal | `nroots` non-negative weights summing to 1 within 1e-12 |
| `conv_tol` | 1e-10 | \|ΔE\| of the weighted energy at convergence, hartree |
| `conv_tol_grad` | 1e-6 | ‖g‖ at convergence |
| `max_cycle` | 50 | Macro iterations, rejected ones included |
| `dynamic_weights_beta` | none | β of the dynamic weights, Eh⁻¹ ("Dynamic weights") |

and `start`, `"scf"` by default or `"input"`, an earlier run's
orbitals and CI vectors read from `input` as the loop's start, the
orbitals carried into this run's overlap by Löwdin, the core, active and
virtual blocks apart, so the earlier run may be at another geometry in
the same basis ([`step_files.md`](step_files.md), "The CASSCF's
start"). `[casci]`
takes `start` too, `"input"` a `[casscf]` run's orbitals in the SCF's
place, with no CI. The defaults of `conv_tol`, `conv_tol_grad` and
`max_cycle` are the C++ tree's. Setup refuses, before anything is
allocated: a `nelecas` and multiplicity that do not fit `ncas` (2S above
`nelecas`, of the other parity, or N_α above `ncas`), a config error
naming the key; `weights` that are not `nroots` non-negative numbers
summing to 1; `[eri] mode = "conventional"`, `Unsupported` naming the key;
and an unknown key.

`conv_tol_grad` settles the per-root quantities: the weighted energy is
quadratic in the orbitals' error at convergence, but each root's energy
and the natural occupations are first order, about ‖g‖ over H̃'s least
eigenvalue, so the tests run at `conv_tol_grad` 1e-9 for 1e-8 per-root
energies.

## Dynamic weights

`[casscf] dynamic_weights_beta = β` sets the weights from the roots'
energies (Deskevich, Nesbitt and Werner, J. Chem. Phys. 120, 7281 (2004)):

```text
w_r = sech²(β (E_r − E_0)) / Σ_s sech²(β (E_s − E_0))
```

E_0 the lowest root's, the function in one place in `fb-mcscf`
(`fb_mcscf::dynamic_weights`). The first iteration's weights are set from
its CI's energies. The weights are held through a macro iteration, so a
trial is judged at the weights its step was taken at, and set from the
new roots after each accepted one, the RDMs, the energy and g evaluated
again at them (the CI kept) before the step; the step is over H̃ at the
held weights, the weights' own derivative left out of it, so the last
iterations are a fixed-point iteration in the weights. Convergence adds a
third condition: the weights' largest change over the last accepted
iteration under 1e-8. The solution is the fixed-weight state average at
the held weights, which `casscf.json` writes. Refused beside `weights`,
and at β ≤ 0 (#3076).

The reference is PySCF's density-fitted fixed-weight state average in an
outer loop that resets the weights from its roots and restarts from its
last orbitals until no weight moves by 1e-10
(`tools/emit/dw_casscf_reference.py`), other code reaching the same fixed
point: each root's energy at 1e-8 hartree, the weights at 1e-6 (a weight
moves by at most β times a root energy's error, 1e-7 at β = 10, with a
decade over it), and the final weights the function of the final
energies at 1e-8.

The fixed-point iteration converges at the rate the weights' response to
the energies sets, so a large β takes more macro iterations
(`mcscf/gpu/tests/device/dw_solve_device.rs`, H₂CO CAS(4,3), two singlets,
cc-pVDZ, `conv_tol_grad` 1e-9, the RTX 3080, CUDA):

| Weights | Macro | Hx | J/K passes |
|---|---|---|---|
| Fixed, [0.5, 0.5] | 9 | 25 | 100 |
| β = 3 Eh⁻¹, w → (0.550, 0.450) | 9 | 25 | 108 |
| β = 10 Eh⁻¹, w → (0.892, 0.108) | 17 | 60 | 223 |

Unequal weights on two close roots give H̃ a term of the pair's own,
−2 (w_r − w_s) |⟨c_s|H′|c_r⟩|² / (E_s − E_r), and (w_r − w_s) / (E_s − E_r)
stays at the weights' slope in the energies, of order β, however close the roots come. So a
stationary point of the held average can be a saddle along rotations that
couple the two roots, which equal weights' cannot. C₁₈H₂₀ CAS(8,8), cc-pVDZ,
three roots at β = 3 (#3235) reaches one in 7 macro iterations, at weights
(0.395, 0.305, 0.300), roots 1 and 2 4 mEh apart. TRAH's Davidson, once
asked for 0.1 ‖g‖ = 1e-7, finds the negative mode (μ = −2.6e-3), and the
step leaves along it. The loop then reaches a minimum 8 mEh lower in 30
macro iterations, 254 Hx and 1808 J/K passes, roots 1 and 2 0.5 mEh apart.
Equal weights reach their minimum in 11, 71 and 704 (RTX 3080, CUDA,
`conv_tol_grad` 1e-8).

## What a run writes

`[casci]` writes each root's energy and 1-RDM; `[casscf]` the orbitals,
the core and the virtuals canonical in the state-averaged Fock F^I + F^A
and its diagonal their energies, and the CI vectors as `.npy`, which a
later run's `[casscf]` reads as its start, and its stages are timed in the
run's table, the loop's `integrals`, `ci`, `fock`, `step` and `rotation`
under its `loop`. Each
file and its load are [`step_files.md`](step_files.md)'s, added by the
step's issue (#3064, #3067).

## The bars

Fixed by analysis, each met in one run ([`testing.md`](testing.md),
"Acceptance criteria: one run, a bar from analysis"). The reference is
PySCF over the tree's own basis JSON, density-fitted over the same aux
set, never the C++ tree's numbers.

- **The CI's pieces**: σ, diag(H), the 1-RDM, γ, Γ and S² on a vector
  against the host oracles (plain loops in `ci/gpu/tests/`) at 1e-12
  relative to the largest element, the same sums in another order; σ and
  the RDMs against PySCF's `fci.direct_spin1` and `make_rdm12` at 1e-10;
  the roots' energies at 1e-10 hartree, second order in a 1e-12 relative
  residual.
- **The orbital side**: F^I, F^A, F and g against dense host formulas at
  1e-12 relative (rounding alone); H x and H̃ x against the central
  difference of the gradient (H̃'s with the CI re-solved at each displaced
  point) to the bar the difference's h² truncation and the CG's 1e-8 set,
  stated in each test; exp(κ) orthogonal to 1e-13 at ‖κ‖_F ≤ 1.
- **CASCI**: the roots' energies against PySCF's density-fitted CASCI at
  1e-8 hartree, first order in the run's own SCF's error.
- **CASSCF**: the weighted energy of each case of `casscf_df.json`
  (carried from `cpp-final:test/gtest/data/casscf/`, over cc-pVDZ-JKFIT)
  against PySCF's DF-CASSCF at 1e-8 hartree, over PySCF's own 1e-9
  agreement of `mc1step` and `mc2step`; each with ‖g‖ under
  `conv_tol_grad` recomputed over the final CI. A restart from a run's own
  files reaches its energy to 1e-10; a start from them carried to a
  geometry 0.02 bohr away reaches the run there from its own SCF to
  1e-8, both converged at one stationary point.

## Measured

The C++ tree's macro iterations on its five DF cases beside this loop's,
with the loop's Hessian products and J/K passes: filled by #3066, and
since #3140 with the micro-iterations tightened under ‖g‖ 1e-3 ("The
step"), before → after, each pair one binary but the flag, back to back
on the RTX 3080, CUDA, the card held:

| Case | C++: macro | Macro | Hx | J/K passes |
|---|---|---|---|---|
| H₂O CAS(4,4) | 7 | 11 → 8 | 46 → 41 | 145 → 120 |
| N₂ CAS(6,6) | 8 | 10 → 9 | 34 → 34 | 116 → 111 |
| H₂CO SA2 [0.5, 0.5] | 6 | 8 → 6 | 23 → 21 | 84 → 70 |
| H₂CO SA2 [0.7, 0.3] | 6 | 9 → 6 | 25 → 21 | 93 → 70 |
| H₂O AVAS CAS(8,6) | 8 | 9 → 6 | 38 → 31 | 111 → 85 |
| N₂ triplet CAS(6,6) | — | 12 → 9 | 44 → 40 | 146 → 123 |
| H₂O 6-31G CAS(4,4) | — | 10 → 8 | 39 → 38 | 126 → 114 |

At `conv_tol_grad` 1e-9 (`mcscf/gpu/tests/device/solve_device.rs`), the
debug test binary; counts are the run's own, so they do not depend on
the card's load. Macro counts the converged iteration; a J/K pass is the
manager's, the integrals', F^I's, H's diagonal's (one a core orbital) and
one a product's. Before, past the radius's growth, the loop converged
linearly, ‖g‖ falling 20 to 40 times an iteration at `trah`'s tenth of
‖g‖, and H₂O CAS(4,4) and H₂CO at (0.7, 0.3) were more than two macro
iterations over the C++ tree's (#3140); after, every case is within one
of it or under it, with fewer J/K passes on every case and fewer or the
same Hessian products. The same holds on the file's other fixed-weight
cases, macro iterations, Hx and J/K passes: the ROHF starts, NH₂ 11 → 9,
46 → 44, 135 → 123 and CH₂ 10 → 8, 35 → 33, 109 → 97; the averages over
them, NH₂'s 20 → 16, 122 → 110, 323 → 283, at (0.7, 0.3) 16 → 13, 73 →
71, 209 → 193, and CH₂'s 17 → 15, 66 → 62, 197 → 181. A tail at 1e-2
took fewer macro iterations on some (N₂ 8, H₂CO at (0.7, 0.3) 5) but one
Hessian product more on NH₂'s average (123), so 1e-3 is the default.
Under dynamic weights (`dw_solve_device.rs`) the tightened stop did not
win on every case: H₂CO at β 3 9 → 6 macro iterations, 101 → 75 J/K
passes, but at β 10 16 → 16, 58 → 75 Hx and 209 → 243 J/K passes, and
CH₂'s triplet average 60 → 62 Hx, so with dynamic weights the stop is
`trah`'s own. The negative-curvature cut ("The step") took the same
counts as the loop without it on all seven cases, alone and beside the
tightened stop: it cuts no step.

**The step's response** (#3751). Each macro iteration's log line
`mcscf: macro N  step: …` and `solve::Iteration`'s `response`,
`step_jk_passes`, `seconds` and `step_seconds` count what a step costs:
TRAH's micro-iterations and H̃'s columns, the CI response's block solves
(one a root of weight each time TRAH applies H̃, which on the L-RSB
is 15 times for its 16 columns), their `pcg` sweeps in all, on average and the most of one, the
sigma vectors the solves and H′ c took, the step's J/K passes of the
iteration's, and the seconds (`RelaxedHessian::counts`). On the RTX
3080, CUDA, the release binary, the card held:

| Case | Macro | Micro a step | Sweeps a solve, mean (most) | Sigmas a step | Step J/K of all | Step s of macro s |
|---|---|---|---|---|---|---|
| L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT, to ‖g‖ 1e-7 | 13 | 16 every step | 69 to 79 (83 to 91) | 2123 to 2415 | 61 of 64 | 74 to 83 of 85 to 94 |
| Water CAS(4,4) SA3 equal, from the SCF, to 1e-8 | 8 | 3 or 4 | 4.3 to 9.8 (11) | 38 to 86 | 8 to 10 of 11 to 13 | 0.02 of 0.03 |
| Water CAS(4,4) SA3 equal, from the one-root orbitals and a random CI guess, to 1e-8 | 10 | 4 to 6 | 13 to 14 (16) | 145 to 231 | 10 to 14 of 13 to 17 | 0.02 to 0.04 of 0.03 to 0.06 |
| Water CAS(4,4) SA2 (0.7, 0.3) (`casscf_sa.toml`), to 1e-8 | 12 | 4 to 8 | 5 to 15 (16) | 42 to 226 | 10 to 18 of 13 to 21 | 0.01 to 0.03 of 0.02 to 0.03 |

The L-RSB's CASSCF is 1106 s of a 1110 s run: 13 macro iterations, 12
steps, each of 16 micro-iterations: the first converged at its sixteenth,
the other eleven at TRAH's cap with the Davidson's residual 1.1 to 3.9
times its tolerance, a tenth of ‖g‖. A step's 16 columns take 30 block
solves of about 77 sweeps, so the response to 1e-8 is about 77 sigmas a
root a column (the most 91), plus one for H′ c: the suspicion of about
90 holds at the most and the mean is 15% under it. In one macro
iteration's scopes at the debug level, the step is 75.9 s of 87.1 s, of
which the 61 J/K passes' contractions are 19.7 s (16 the products', 45
H's setup's and diagonal's), so about 56 s, three quarters of the step,
is the response's 2123 sigmas and their CG, about 26 ms a sigma; the
CI's three solves are 8.9 s and the integrals 13.5 s. ‖g‖ falls by 2.6 to
4 a macro iteration from the fourth on, the linear rate of a step capped
short of the Newton step. None of the water cases reaches the cap or the
response's sweeps: their CI is 36 determinants. The SA3 from the
one-root orbitals reached another solution, −75.732653 hartree against
the SCF start's −75.808070, its roots from the guess's; neither is the
linear convergence the tests' mixed start shows (`tests/common/water.rs`,
`SA_CONV_TOL_GRAD`), which no config reaches. A looser inner
tolerance tied to ‖g‖ saves sigmas and no J/K pass ("The response's
stop"); a preconditioned response or a coupled orbital and CI step is
what is left of #3998.

The table and the paragraph above are the response before its
preconditioner. Since #4192 it is preconditioned by
1 / max(|diag(H₀) − E_r|, 1e-3), and since #4188 every root of weight
is one `pcg` over the product's vectors, so its block solves are one a
H̃ product and a sweep's two host reads are the product's. On the
carried L-RSB (one 0.5 fs MD step from the converged orbitals, cap 8000
MiB, the RTX 3080, the release binary) the CASSCF takes 6 macro
iterations and 38 products of H̃, 32 block solves of 46 sweeps (the most
47) and 2685 sigmas in them, 227 s with 22770 host waits (25014 a solve
a root, the same sigmas); its QD-NEVPT2 S1 gradient's Z-vector takes 43
products, 64 block solves of 55 sweeps (the most 57) and 6451 sigmas,
256 s with 10117 host waits (15831 a solve a root, 254 s). The seconds
do not move: a host wait there is the sigmas queued in front of the
read, not idle latency, so the sigmas are what is left to cut. With
the probe column's products at a CI response of 1e-8 (its bar's own
resolution, `fb_mcscf::zvector`, "The block solve", 2.) the same
Z-vector takes 3340 sweeps and 6102 sigmas, 253 s with 9737 host waits,
the gradient within 4.8e-11 of before. A warm start of each product's
response from the last product's δ was measured and not kept: an outer
CG direction carries a fresh `M H̃ p` part as large as itself, so the
last δ saves about no sweeps and its start costs a sigma a vector (the
water's SA-2 block solve, 14288 sigmas cold, 14831 warm). With each
`pcg` relaxing its products' CI response to `½ √(ν / ‖p‖)` of the fixed
stop as its directions shrink (`fb_mcscf::zvector`, "Inexact products")
the same Z-vector takes 2944 sweeps (the most 59) and 5375 sigmas, 236 s
with 8945 host waits, its unreduced residual 6.0e-11 as before and the
gradient within 1.4e-10 of before; the probe's 20 products keep their
fixed stop, and the CASSCF's own response (TRAH's, `fb_mcscf::solve`) has
its own and does not move.

The preconditioned response's spectrum (#4288, `fb_recipes::pcg`'s Ritz
values at the debug level) is graded at its low end with no gap: root
1's `M A` 0.0595, 0.0991, 0.127, 0.149, 0.166, … under a largest 2.56
(κ 43), root 0's 0.131, 0.163, … under 2.44 (κ 19), the same in every
solve of the Z-vector, whose operator is one a root. Since #4293 a
Z-vector deflates it (`fb_mcscf::zvector`, "Deflation"): its first
product's response harvests four Ritz vectors a root (a window of 8
and 9 vectors at the end, their values 0.0595 to 0.150 for root 1),
AW takes eight sigmas, and every later response is deflated. On the
gfx1200, the same carried L-RSB S1 gradient, one run each side on one
binary but the change: 2900 sweeps (mean 46.0, the most 59) and 5301
sigmas in the solves become 2407 (mean 38.2, the most 49) and 4549, the
AW's among them; the deflated solves' smallest Ritz value is 0.139 for
root 1 and 0.194 for root 0, so the harvested fourth vector is not yet
the exact one and λ₅ lies under the 0.166 the undeflated Lanczos showed.
The Z-vector's residual is 5.6e-11 (6.0e-11 before), the gradient
within 3.5e-11 of before, and the seconds 254 against 258.

Since #3998 the CASSCF step's own response is deflated the same way,
each macro iteration's first product harvesting at that iteration's H₀
and roots ("The CI-relaxed Hessian"), the stop unchanged. On the
gfx1200, the release binary, one run each side on binaries differing by
that alone:

| Case | Macro | Micro | J/K passes | Sweeps, undeflated → deflated | Sigmas, undeflated → deflated | Step s |
|---|---|---|---|---|---|---|
| L-RSB SA(2)-CAS(12,12), carried one 0.5 fs MD step, to ‖g‖ 1e-7 | 6 | 38 | 268 | 1468 → 1268 | 2749 → 2486 | 216.9 → 212.4 |
| Decapentaene SA(2)-CAS(10,10), its π, from the SCF, to 1e-6 | 5 | 18 | 106 | 578 → 520 | 969 → 944 | 4.1 → 4.1 |
| Water SA2 (0.7, 0.3), `casscf_sa_gradient.toml`, to 1e-8 | 11 | 76 | 207 | 580 → 471 | 1360 → 1176 | 0.3 → 0.3 |

Sigmas count the AW's, m a root a macro iteration. Each pair takes the
same macro iterations, micro-iterations and J/K passes and reaches the
same weighted energy to 1e-12 hartree, and the water's root-1 gradient
is within 5.4e-14 of before. The saving is 3 to 14% of the step's
sigmas and 2% of the L-RSB's step: a step of six products amortizes its
harvest and AW over five deflated solves, and the J/K passes, H's and
the Davidson's, do not move. What is left of #3998's win condition, fewer
J/K passes, is a coupled orbital and CI step's.

**A start carried from another geometry** (#3146). A `[casscf] start =
"input"` from a run's files at a geometry 0.02 bohr away (one atom
moved), against the same geometry's run from its own start, on the RTX
3080, CUDA, the release binary, the card held; sigmas are the step's
response's, in its solves and for H′ c, beside the CI's Davidson
iterations:

| Case | Start | Macro | Hx | J/K passes | CI iterations | Step sigmas | CASSCF s |
|---|---|---|---|---|---|---|---|
| Water 6-31G CAS(4,4), to ‖g‖ 1e-6 | its SCF | 8 | 33 | 104 | 67 | 424 | 0.14 |
| | carried | 5 | 15 | 53 | 34 | 178 | 0.06 |
| L-RSB SA(2)-CAS(12,12), to ‖g‖ 1e-7 | the π start, carried | 13 | 192 | 771 | 733 | 28144 | 1084 |
| | converged, carried | 6 | 30 | 223 | 247 | 3969 | 204 |

Each pair's weighted energies agree to 1e-12 hartree. The L-RSB's cold
start is the π orbitals and CI guess its first run started from, carried
too, since its SCF's frontier is not the π space. From the carried
converged orbitals ‖g‖ starts at 2.3e-2, and no step reaches TRAH's
16-micro-iteration cap.

**An SCF started from another geometry's orbitals** (#4145). `[guess]
type = "orbitals"` from a run's `orbitals.npy`, carried into this run's
overlap by the same routine (`docs/step_files.md`, "The guess's paths"),
against the SAD guess at the same geometry; the release binary, the card
held, the SCF to its default tolerance. Water in cc-pVDZ over
cc-pVDZ-JKFIT on the gfx1200 (HIP): at its own geometry, the #2264 cases,
and with the oxygen moved 0.02 bohr; L-RSB (C24H36N+, 530 AOs) at the MD
step's geometry (one 0.5 fs step from `LRSB_S1_trans`) from that
geometry's SCF orbitals:

| Case | Card | Start | SCF iterations | SCF s |
|---|---|---|---|---|
| Water, its own geometry | gfx1200 | SAD | 11 | 0.073 |
| | | carried | 2 | 0.095 |
| Water, O moved 0.02 bohr | gfx1200 | SAD | 11 | 0.099 |
| | | carried | 9 | 0.102 |
| Water cation, its own geometry | gfx1200 | SAD | 12 | 0.078 |
| | | carried | 2 | 0.085 |
| Water cation, O moved 0.02 bohr | gfx1200 | SAD | 12 | 0.103 |
| | | carried | 9 | 0.090 |
| L-RSB, the MD step, `[scf]` alone | gfx1200 | SAD | 23 | 15.58 |
| | | carried | 16 | 10.52 |
| L-RSB, the MD energy step (SCF, CASSCF from the input, PC-QD-NEVPT2) | RTX 3080 | SAD | 23 | 16.19 |
| | | carried | 16 | 11.06 |

Each pair's energies agree to 1e-12 hartree, at the moved geometries too.
Water's seconds are latency, about 11 ms a turn after a first pass of
about 80 ms, and do not order the starts; L-RSB's turn is 0.66 s either
way, so its seconds follow its iterations. The carried guess's factor has
the occupied rank, L-RSB's 93, where SAD's has 161. On the RTX 3080 the whole MD
energy step, `[casscf] start = "input"` beside the SCF, took 422.9 s
carried against 470.4 s from SAD (#4145's run against 2026-12-15's),
its CASSCF and NEVPT2 energies and counts unchanged: the SCF saved 5 s,
and the CASSCF's 41 s gap is the two binaries' commits, not the guess,
since its start is the input either way.

## Where each piece is built

| Piece | Issue |
|---|---|
| `Trah` over a variable count, a gradient and a preconditioner, its model with no factor | #3054 |
| `fb-ci` and its strings | #3055 |
| `EriManager::active_space` | #3056 |
| `fb-mcscf`, the packed pairs and exp(κ) | #3057 |
| This page | #3058 |
| `fb-ci`'s kernel library and the sigma | #3059 |
| The Fock matrices, the energy and the gradient | #3060 |
| The state-averaged γ and Γ | #3061 |
| The CI's solver | #3062 |
| The orbital Hessian at fixed CI | #3063 |
| `[casci]` and the selection by index | #3064 |
| The CI-relaxed Hessian | #3065 |
| The loop, and "Measured" | #3066 |
| The loop's quadratic tail, and the negative-curvature cut as an option | #3140 |
| `[casscf]` | #3067 |
| Dynamic weights | #3076 |

## Out of scope

AVAS, the CI's single-precision first stage, the conventional ERI, Molden,
an FCI step, and everything past the energy: the gradient and the coupling
(#3077) and the rest. The restricted active space, its active–active
rotations among them, is [`rasscf.md`](rasscf.md)'s. Not done, as in the
C++ tree: GAS, frozen orbitals, root following, a preconditioned response
CG. A state average over some components of a degenerate state
and not the others is ill-posed (the C++ tree's ¹Π of HF): average every
component or none, which nothing detects.
