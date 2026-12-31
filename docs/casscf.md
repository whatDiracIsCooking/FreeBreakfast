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
runs where, the config and the bars.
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
| The trust region | `trah`'s own radius policy; the C++ loop's negative-curvature cut an option, off | The C++ loop's doubling and halving were tuned against its own subspace solver, and its cut, measured on this loop, cuts no step ("The step"; [`measured/casscf.md`](measured/casscf.md), "Measured") |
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
  `fb-integrals` (the active-space integrals and the J/K calls) and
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
= (pq|uv) and papa = (pu|qv), on gpu0, from the manager's J/K calls over
every GPU and its orbital-block transform. The CI is solved over them, γ
and Γ taken at the weights, and then, with P_c = C_core C_coreᵀ:

| Quantity | From |
|---|---|
| F^I = Cᵀ h C + Cᵀ (2 J[P_c] − K[P_c]) C | the manager's J/K call of the core's factor |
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

**A singlet's solve is kept in the singlets** (`fb_ci::singlets`). A CAS
at N_α = N_β runs on the vectors symmetric under the swap of the two
strings, which hold every even spin. There each new direction is rewritten
from its pivots, the determinants that fix a singlet over each spatial
configuration, and the preconditioner's diagonal is diag(H)'s mean over
each configuration, which keeps a singlet one; a cold start is made of
singlets. Its σ is `Sigma::apply_singlets`, over the pivots alone and right
on singlets alone. Neither has the penalty: S² is zero on a singlet, but
its diagonal is half the open orbitals. ⟨S²⟩ still refuses a root. Each
other solve is by the penalty and `Sigma::apply`: of
another spin or of N_α ≠ N_β, over a restricted space, over more than 14
open orbitals or of fewer singlets than the subspace, and one whose
start has a vector of ⟨S²⟩ past 1e-6. The last is known at the solve
alone, so it runs in the singlets' smaller scratch, G a block of strings
at a time.

**A solve takes no tolerance looser than 1e-7.** The Davidson knows of no
root its block has not met, so one stopped early can return a state above
one: the loop's loosest is 1e-8, and the misses begin at 3e-6
([`measured/casscf.md`](measured/casscf.md), "The CI kept in the
singlets").

**A solve takes at most 3500 iterations** (`fb_ci::solver::MAX_ITERATIONS`:
`[casci]`'s, the loop's and the NEVPT2 edge's), twice the most a measured
one converged in, and one that reaches them fails, naming them and its
largest residual. What takes hundreds is a cluster of near-degenerate
roots cut by `nroots`: ask for the whole cluster
([`measured/casscf.md`](measured/casscf.md), "The CI's iterations").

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
   the last, and a CI asked to the floor there from the old roots took
   over 100 iterations (#3235). A step TRAH solved to its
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
  (tu|vw)′), applied to the roots, over their pivots where they are
  singlets.
- **δ_r** by `fb-recipes`' conjugate gradients on H₀ − E_r off every
  root (the projector 1 − Σ_s c_s c_sᵀ), preconditioned by
  1 / max(|diag(H₀) − E_r|, 1e-3), a singlet's diag(H₀) its mean over
  each spatial configuration ("The CI"), every root of weight in one solve over
  the product's columns (#4188: a diagonal and a shift a root, so a
  sweep's two host reads are the product's, not a root's), deflated
  from a step's second product on by the Ritz vectors its first
  harvests (`fb_mcscf::zvector`, "Deflation"; #3998), to 1e-8 of the right-hand
  side, the loop's unless it is given a share of ‖g‖ ("The response's
  stop"); the Z-vector builds H̃ at its own, 1e-2 of its tolerance
  ([`casscf_gradient.md`](casscf_gradient.md), "The state-averaged
  Lagrangian"). A singlet's solve is kept in the singlets as the CI's is:
  the right-hand sides, each product and the Ritz vectors are put back, so
  a quintet below a root leaves its operator positive, and each sigma is
  `Sigma::apply_singlets`. Where a root or
  a right-hand side is outside the singlets nothing is put back: the
  put-back and P do not commute there, and the residual stalls. That
  solve, and the coupled product's CI rows, take `Sigma::apply` in the
  pivots' smaller scratch, G a block of strings at a time. The other roots'
  part is exact, −(c_s · b_r) / (E_s − E_r) c_s: it is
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
is, 0 for `trah`'s own; #3140; [`measured/casscf.md`](measured/casscf.md),
"Measured"). With dynamic weights the tail
is the weights' fixed point ("Dynamic weights"), which a tighter step does
not speed up, and the stop is `trah`'s own. The step is searched in the Davidson's subspace by α, the
level-shifted Newton step `x = −(H̃ − μ)⁻¹ g`, μ below H̃'s lowest
eigenvalue, so it descends past a saddle along the negative curvature;
`Trah::within` fits it to the trust radius with no further product.

**A symmetric saddle is left the way rounding points** (#3583). Where the
loop reaches a stationary point of the average that keeps a mirror and
the curvature along a rotation breaking it is negative, the gradient's
component along that rotation is zero but for rounding, so the step's
sign along it, and the image the loop lands on, is the J/K call's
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
`1 / diag(H)` stopped at `MAX_MICRO`. The shifted one is kept as
Davidson's own form; on these examples the positive one does not lose a
solution ([`measured/casscf.md`](measured/casscf.md), "The preconditioner is
shifted").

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
  every case of [`measured/casscf.md`](measured/casscf.md), "Measured", it cuts
  no step (#3140), as the C++ tree's cut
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
the fixed 1e-8** at every step, since the measurement
([`measured/casscf.md`](measured/casscf.md), "The response's stop") misses
#3998's win condition.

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

A warm start of each product's response from the last product's δ was
measured and not kept: an outer CG direction carries a fresh `M H̃ p`
part as large as itself, so the last δ saves about no sweeps and its
start costs a sigma a vector (the water's SA-2 block solve, 14288
sigmas cold, 14831 warm; [`measured/casscf.md`](measured/casscf.md),
"Measured").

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
reader asks them kept: `[nevpt2]` or `[caspt2]` over a `[casci]`,
through `casci`'s request (`KeepReference`, #3500). A `[casci]` that
neither reads keeps neither, and its budget is as before.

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
the same basis, or extrapolated with `earlier_input` over up to four
points ([`step_files.md`](step_files.md), "The CASSCF's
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
([`measured/casscf.md`](measured/casscf.md), "Dynamic weights").

Unequal weights on two close roots give H̃ a term of the pair's own,
−2 (w_r − w_s) |⟨c_s|H′|c_r⟩|² / (E_s − E_r), and (w_r − w_s) / (E_s − E_r)
stays at the weights' slope in the energies, of order β, however close the roots come. So a
stationary point of the held average can be a saddle along rotations that
couple the two roots, which equal weights' cannot. C₁₈H₂₀ CAS(8,8), cc-pVDZ,
three roots at β = 3 (#3235) reaches one in 7 macro iterations, at weights
(0.395, 0.305, 0.300), roots 1 and 2 4 mEh apart. TRAH's Davidson, once
asked for 0.1 ‖g‖ = 1e-7, finds the negative mode (μ = −2.6e-3), and the
step leaves along it. The loop then reaches a minimum 8 mEh lower in 30
macro iterations, 254 Hx and 1808 J/K calls, roots 1 and 2 0.5 mEh apart.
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

## Out of scope

AVAS, the CI's single-precision first stage, the conventional ERI, Molden,
an FCI step, and everything past the energy: the gradient and the coupling
(#3077) and the rest. The restricted active space, its active–active
rotations among them, is [`rasscf.md`](rasscf.md)'s. Not done, as in the
C++ tree: GAS, frozen orbitals, root following, a preconditioned response
CG. A state average over some components of a degenerate state
and not the others is ill-posed (the C++ tree's ¹Π of HF): average every
component or none, which nothing detects.
