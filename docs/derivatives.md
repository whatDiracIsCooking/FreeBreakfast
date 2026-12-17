# Rust rebuild: derivatives

**This page is what every method's derivatives share.** It was written
before the refactor's third milestone was finished (GitHub milestone 76,
"Refactor 3, continued: one gradient, one Hessian over the method"), as
the contract its issues build, the way [`step.md`](step.md) was the
second milestone's: the property steps, generic over the method; the
density contract a method hands the shared integral-side steps; the
layout of the Hessian and the cubic; and what each method implements
with a body of its own. Each item carries its state, **built** with the
PR or issue that built it, or **not built** with the issue that builds
it. The mathematics stays on each method's page, which cites this one for
what it shares: [`gradient.md`](gradient.md), [`hessian.md`](hessian.md),
[`cubic.md`](cubic.md), [`mp2_gradient.md`](mp2_gradient.md),
[`mp2_hessian.md`](mp2_hessian.md), [`ccsd_gradient.md`](ccsd_gradient.md),
[`casscf_gradient.md`](casscf_gradient.md),
[`casscf_hessian.md`](casscf_hessian.md),
[`nevpt2_gradient.md`](nevpt2_gradient.md) and
[`nevpt2_hessian.md`](nevpt2_hessian.md).

Each rule this page states has a row in
[`rules/steps.md`](rules/steps.md), "The derivative properties", with its
check, or marked unenforced naming the issue that builds it
([`rules.md`](rules.md), "Enforced at birth"). What a step is, its trait
and its tables are [`step.md`](step.md)'s, cited rather than restated.

## What the methods share

Every method's derivatives call the same `EriManager` entries
([`programming_model.md`](programming_model.md), "The EriManager"),
`gradient`, `gradient_stores`, `three_center` and `hessian`, over the same
argument types ("The argument types", below). What is duplicated is the
steps around them: five methods each have a gradient step set of their
own, and three a Hessian's.

| The gradient's piece | SCF | MP2 | CCSD | CASSCF, NEVPT2 |
|---|---|---|---|---|
| D and W | `Densities<Scf>` reads the SCF's D and builds W | `Densities<Mp2>` forms D_rel and reads W from `mp2_response` | `Densities<Ccsd>` reads them from `ccsd_response` | `Densities<Casscf>` copies `DfGradient<Casscf>`'s, which its pass builds on gpu0 with the store |
| One-electron terms | `OneElectronGradient<Scf>`, a host step | `OneElectronGradient<Mp2>` | `OneElectronGradient<Ccsd>` | `OneElectronGradient<Casscf>` |
| The fitted half | `DfGradient<Scf>`: `EriManager::gradient` at the occupied factor | `DfGradient<Mp2>`: two transforms and Γ, then `three_center` | `DfGradient<Ccsd>`: `gradient_stores` | `DfGradient<Casscf>`: `EriManager::active_space`, then `gradient_stores` |
| Metric term, sum, files | `Gradient<Scf>` | `Gradient<Mp2>`, its hook the response residual | `Gradient<Ccsd>`, its hook Λ's last update and the response residual | `Gradient<Casscf>`, an impl of its own; NEVPT2's the same behind `nevpt2_response` |

The Hessian's are `one_electron_hessian`, `df_hessian` and `hessian` over
the SCF and MP2 (`Hessian<M>`, #3937), and
`df_hessian` (`DfHessian<Casscf>`, an impl of its own, #3939),
`casscf_hessian_response` and `hessian` (`Hessian<Casscf>`, an impl of
its own, #4392) under the CASSCF ([`hessian.md`](hessian.md), "Steps";
[`mp2_hessian.md`](mp2_hessian.md), "Steps";
[`casscf_hessian.md`](casscf_hessian.md), "Steps"). The sums repeat the
same loop over the same terms, and the integral-side steps are bound to
one method's step as their density source, so each method re-implements
them.

## The property steps

State: `Densities<M>` and `OneElectronGradient<M>` built for the SCF, MP2
and CCSD (#3930), `DfGradient<M>` for the SCF, MP2 and CCSD (#3931),
`Multipoles<M>` for the SCF and MP2 (#3933), `Gradient<M>` for the SCF,
MP2 and CCSD (#3934), `DfHessian<M>` and `OneElectronHessian<M>` for the
SCF (#3935) and MP2 (#3954), `DfHessian<M>` for the CASSCF (#3939), `Densities<M>`, `OneElectronGradient<M>`, `DfGradient<M>`
and `Gradient<M>` for the CASSCF, NEVPT2's gradient through them
(#3936), `Nac<M>` for the CASSCF and NEVPT2 (#3938), `Hessian<M>` for
the SCF and MP2 (#3937) and the CASSCF (#4392), `Cubic<Scf>` (#3964);
the rest not built (#4393). The spelling is
probed: `steps/tests/host/property_traits_host.rs` compiles it against
`fb_core_gpu::flow`'s real `Step` and `Bus` and runs it ("The probe",
below).

**A property is a family of step types, each a named generic struct over
the method**, with one name, one table, one bus slot, one `Output` type
and one file set ([`step.md`](step.md), "Targets and intermediates"):

| Step | Table | What it is |
|---|---|---|
| `Densities<M>` | `densities`, `load` and `write` alone | D and W, the contract's zeroth order on the host and gpu0 ("Two slots", below) |
| `OneElectronGradient<M>` | `one_electron_gradient` | The one-electron terms, `fb_integrals_host::df_gradient::one_electron_terms` at D and W |
| `DfGradient<M>` | `df_gradient` | The contract's fitted half and the three-center term |
| `Gradient<M>` | `gradient` | The sum, the property's target |
| `OneElectronHessian<M>` | `one_electron_hessian` | The one-electron second derivatives at D and W |
| `DfHessian<M>` | `df_hessian` | The explicit pass, `EriManager::hessian` |
| `Hessian<M>` | `hessian` | The sum, the property's target |
| `Multipoles<M>` | `multipoles` | The moments of the method's density |
| `Nac<M>` | `nac` | The nonadiabatic coupling, the property's target |
| `Cubic<M>` | `cubic` | The cubic force constants, the property's target |

- **A blanket impl where the body is one, an impl a method where it is
  not.** `OneElectronGradient<M>` is one body over every method's
  `Densities<M>`; `DfGradient<M>` is an impl a method, each with its own
  `Reads` and its own file list. A blanket impl whose body has a part
  that differs takes it from one hook the method implements, a trait of
  `fb-steps` whose name and items the building PR settles
  ([`step.md`](step.md), "The trait, item by item"); a method whose body
  differs past a hook has an impl of its own beside the blanket one.
- **No step is named through an associated type.** A reader names the
  step, `Densities<M>`, never `M::Densities`. A sum's `Reads` is
  `(Densities<M>, OneElectronGradient<M>, DfGradient<M>)` and its body
  reads each by `view.read`, which infers each one's place in the tuple
  in the generic body ([`step.md`](step.md), "Reads and the optional
  read").
- **One slot, so one `Output` type, a property step.** A step's `slot`
  returns the bus's one slot for every instantiation, so what one method
  adds to an `Output`, a record's extra fields, is a part of that one
  type, filled where the method has it.
- **The methods are unit structs**, one a method table: `Scf`, `Mp2`,
  `Ccsd` and `Casscf`, and `Nevpt2` for what NEVPT2 implements apart.
  Each implements `Method`, whose one item, `ENERGY`, is its energy
  step's name: the run's method, which picks the row (#3930; "One
  registry row an instantiation", below). A step is added as its struct
  over `PhantomData`, `Densities::<Scf>(PhantomData)`, as the probe adds
  it.
  The unit structs, the property steps and the hooks are `fb-steps`',
  which holds every step; a method crate names no step
  ([`step.md`](step.md), "The step's side and the method crate's").
- **`Cubic<M>` has one impl, `Cubic<Scf>`.** It is generic so that
  `[cubic]` under MP2 is refused as every missing property is ("The
  refusal", below). `Nac<M>` is declared because two methods implement
  it, `Nac<Casscf>` and `Nac<Nevpt2>` (decided 2026-12-13, replacing "not
  declared until something implements it").

### One registry row an instantiation

**Each instantiation is one row of the registry's step list**
([`step.md`](step.md), "The registry"), `Gradient<Scf>` and
`Gradient<Mp2>` two rows of one name, as `Multipoles<Scf>` and
`Multipoles<Mp2>` are (#3933). A run plans one method, so it plans at
most one row a name, and a lookup by name takes the one the plan holds.

**A read takes the run's method's row.** The closure plans a step's read
by name in the instantiation of the run's method, each row carrying its
method (`Entry::METHOD`, `None` for a step of one impl, planned under
every method), and the report and `of` look a row up the same way; with
no method table the SCF's (built, #3930: `densities` and
`one_electron_gradient` under the SCF, MP2 and CCSD). A run of NEVPT2,
which has no gradient rows of its own, takes the CASSCF's
(`registry::over`, built, #3936).

**The run's method picks the row.** A flat property table requests the
instantiation of the run's method, which replaces the `match` on the
method in `requests` ([`step.md`](step.md), "Targets and
intermediates"). NEVPT2's gradient and Hessian are `Gradient<Casscf>`
and `Hessian<Casscf>` behind `nevpt2_response` (the gradient built,
#3936; the Hessian `nevpt2_hessian` today, #4393); NEVPT2's coupling is
`Nac<Nevpt2>` (built, #3938).

**The tables fold.** `[mp2_gradient]`, `[ccsd_gradient]` and
`[casscf_gradient]` fold into `[gradient]`, `[mp2_df_gradient]`,
`[ccsd_df_gradient]` and `[casscf_df_gradient]` into `[df_gradient]`,
`[mp2_df_hessian]` and `[casscf_df_hessian]` into `[df_hessian]`, `[mp2_hessian]` and `[casscf_hessian]` into `[hessian]`,
and `[nevpt2_nac]` into `[nac]`: each old name refused by name, the
message giving the new one, as a moved key is ([`step.md`](step.md), "A
key lives with its step"). Each folded table ends one of rule 1's listed
exceptions ([`step.md`](step.md), "The four rules"). Built for
`[df_gradient]` (#3931), for `[mp2_gradient]` and `[ccsd_gradient]`
(#3934), for `[casscf_gradient]` and `[casscf_df_gradient]` (#3936),
for `[nevpt2_nac]` (#3938), for `[mp2_df_hessian]` (#3954), for
`[mp2_hessian]` (#3937), for `[casscf_df_hessian]` (#3939), and for
`[casscf_hessian]` (#4392).

### The refusal

State: built (#3934). `requests` (`steps/src/lib.rs`) takes a flat
property table's row of the run's method, and for a property not yet one
generic step a method its target from one map, `unfolded`, until its
issue folds it, NEVPT2's Hessian alone (#4393), consulted before the
row of the method a run's is over, which would find `Hessian<Casscf>`
first; the methods listed are
every method whose row or map entry there is. The gradient's open-shell
refusal is `[gradient]`'s table check under a method of `Gradient<M>`,
after that method's own check of the reference, whose refusal comes
first. The Hessian's is `[hessian]`'s table check under every method but
`[nevpt2]`, which takes an open shell (#3372), after that method's own
check of the reference, in the same shape (built, #3937). The cubic's is `[cubic]`'s table check under a method of
`Cubic<M>`, after that method's own check of the reference, in the same
shape (built, #3964).

**A property the run's method does not implement is refused in one
shape:** the table, the method, and the methods that implement it, at
the table's line, `InvalidConfig`:

```text
config:<line>: [cubic]: mp2 has no third derivative (implemented by: scf)
```

**A reference the property does not support is the same shape with the
option named**, at that option's line, `Unsupported`:

```text
config:<line>: [gradient]: scf at multiplicity = 2 has no gradient (implemented by: scf at multiplicity = 1)
```

The list of methods is read from the registry's rows, never written by
hand, so a new impl joins it. The open-shell refusals, written by hand in
each sum's table check today, move into the property impls with it. A
property table in a run with no method keeps rule 2's own refusal
([`step.md`](step.md), "The four rules").

### The probe

State: built (#3925).
`steps/tests/host/property_traits_host.rs` holds the spelling against
`fb_core_gpu::flow`'s real `Step` and `Bus`: three unit methods; a
`Densities<M>` and a `DfGradient<M>` with an impl a method and different
`Reads`; a `Gradient<M>` with a blanket impl over a hook, whose `Reads`
is `(Densities<M>, DfGradient<M>)` and whose generic body reads both,
beside an impl of its own for a third method; every instantiation on one
slot. Each method's plan is built and run, and the sum is its method's.

## The density contract

What a method hands the shared integral-side steps: D and W, a list of
Coulomb pairs, the non-Coulomb part as exchange factors or as fitted
stores, never both, and, for the Hessian, the cross terms' two sides.
Density-fitted, one aux set: the conventional ERI has no derivative
([`conventional_eri.md`](conventional_eri.md), "What refuses the mode").

### The argument types

State: built (GitHub milestone 63: #2937, #2938, #2939). They are
`fb_integrals::df_eri`'s, beside the manager that takes them; the owning
`Output`s are `fb-steps`'.

| Type | What it is | Taken by |
|---|---|---|
| `ExchangeFactor` | `(C, k, s)`: a factor of the exchange, which the manager fits | `EriManager::gradient`, the factors form |
| `CoulombPair` | `(d, D)`: a fitted vector against an AO density, `Γᴶ += d ⊗ vec D` | `three_center`, `gradient_stores`, `hessian` |
| `Store` | S, its left and right factors and its scale: a three-index store, fitted, or unfitted where `gradient_stores` fits it in place | `three_center`, `gradient_stores`, `hessian`, `cubic` |
| `CrossSide` | A fitted store with its two factors and its one Coulomb pair: a side of the Hessian's cross terms | `hessian` |

- **Factors or stores, never both.** Each call takes one form, so a pass
  walks the derivative integrals once. A method with a non-separable
  part folds its separable exchange into a store, as MP2 does.
- **The metric weight is the manager's in both forms.** `gradient`
  returns W_PQ at factors; `gradient_stores`, the stores-form twin
  (#2938), takes the unfitted store and its partner and does the fit,
  the weight and pass two.
- **A pass takes no Coulomb pair** (#2937): CCSD's store is the whole
  Γ, and a zero pair is no longer handed.
- **A list of stores in the contract, one store in the manager's public
  calls**, until an open shell's two spins need two left factors.
  Concatenation is exact only over a shared left factor, which every
  closed-shell store has (C_occ, or C at `n_mo`).

### Two slots

State: `densities` built (#3930; the CASSCF's #3936); `df_gradient`
built for the SCF, MP2 and CCSD (#3931) and the CASSCF (#3936), its
cross sides as a kept part built (#3953): `Terms::cross_sides`, which
the Hessian's sums request. MP2's keeps its two sides whole, the barred
one's `C D̄`, D′ and d′ with them; the SCF's fitted pairs are kept
whatever the request, since its pass writes them and `df_cubic` reads
them.

**`densities` holds D and W**, `n_ao²` each, on the host and on gpu0,
filled by the method's `Densities<M>`. The one-electron steps read it
alone, so MP2's and CCSD's run beside their DF pass, which they do not
today. An `Output` holds no lease, so the SCF's copies D once.
The CASSCF's D and W come out of `DfGradient<Casscf>`'s pass with the
store, since W needs the Lagrangian Fock F_L that only that pass forms,
so `Densities<Casscf>` runs after it and copies pass 0's: the copy is
kept on purpose, since forming them first would cost more GPU work than
the 2 n_ao² it saves (#3967).

**`df_gradient` holds the fitted half**: the three-center term, the
metric weight W_PQ, the pair vectors, the store, and the cross sides as
a kept part where a Hessian is planned, which the Hessian's sum requests
as a sum requests `terms` today ([`step.md`](step.md), "Demands and
requests"). The cross sides are the SCF's and MP2's Hessian's own item,
not the general contract's.

| Item | SCF | MP2 | CCSD | CASSCF |
|---|---|---|---|---|
| D, W | the SCF's D; W = 2 C_occ diag(ε_occ) C_occᵀ | D_rel = D + P_AO and W from `mp2_response` | D_rel,AO and W_AO from `ccsd_response` | from the CASSCF's RDMs and generalized Fock, at `casscf_response`'s or `nevpt2_response`'s multipliers where planned, built by `DfGradient<Casscf>`'s pass with its store and copied by `Densities<Casscf>` |
| Coulomb pairs | one, built by the manager | two: (d, D_rel) and (d_rel − d, D) | none | the pairs of [`casscf_gradient.md`](casscf_gradient.md), "The store and the pairs" |
| Non-Coulomb part | factors: C_occ, scale −1 | a store: Γ at (C_occ, C), its separable exchange folded in | a store: `S⁰ = −½ Γ3_rel` at (C, C), its partner B | a store at (C_occ, C) |
| Cross sides | the fitted occupied pairs, twice, or localized | the plain fit at (C_occ, C) and the separable one at (C_occ, C D̄) | no Hessian | its own pass ("What a method implements with its own body", below) |

The mathematics of each row is its method's page:
[`gradient.md`](gradient.md), "The equations";
[`mp2_gradient.md`](mp2_gradient.md), "The store";
[`ccsd_gradient.md`](ccsd_gradient.md), "The store";
[`casscf_gradient.md`](casscf_gradient.md), "The store and the pairs".

## The layout

For the Hessian and the cubic both (agreed 2026-12-07). At derivative
order N, group n is the order-n integral derivatives contracted with
weights of order N − n ([`cubic.md`](cubic.md), "The four groups"). The
parts decompose the terms; they are not a list of steps, which are drawn
by placement, locks and what each holds ([`step.md`](step.md), "What a
step is").

| Part | What it contracts | Whose | Hessian | Cubic |
|---|---|---|---|---|
| Reference response | Uˣ and the MO stacks, a batch of perturbations at a time | the reference's, in its method crate | `hessian_response` without its stage 4 | the same step's Uˣ, Sˣ and F[x]; no new solve |
| Group N, explicit | order-N integral derivatives × the contract at zeroth order | shared | `OneElectronHessian<M>`, `DfHessian<M>` with the cross terms | E3: `one_electron_cubic`, `EriManager::cubic` in `df_cubic` |
| Group N − 1 | order-(N − 1) derivatives × the contract at first order, the fit's response included | a shared batch loop over the method's first-order function | MP2's `mp2_hessian_amplitudes`; the SCF's are the cross terms and stage 4's products | E2: the explicit pass at first-order weights |
| Groups N − 2 to 1 | derivatives × products of first-order quantities, never formed | shared manager calls taking the weights factored | none at second order | E1: `three_center_walk`, `jk_derivative_first_order` |
| Group 0 | no derivative integral | the method's own term | the SCF's stage 4, `response_hessian`; `mp2_hessian_response` | E0, in `cubic_response` |
| Sum | the terms, the symmetrized form, the sum rule, the harmonic analysis, the files | shared, over a list of named terms | `Hessian<M>` | `Cubic<Scf>` |

**What a method implements:** the contract at zeroth order, on the bus;
the contract at first order, a function over a batch of perturbations,
so nothing first-order crosses the bus; and its group 0 term.

### The Hessian's steps

State: stage 4 built (#3932, on #3927's move); `DfHessian<M>` and
`OneElectronHessian<M>` built for the SCF (#3935) and MP2 (#3954, its
hook reading `df_gradient`'s kept cross sides, #3953); `DfHessian<Casscf>`
an impl of its own (#3939); `Hessian<M>` built for the SCF and MP2
(#3937), `Hessian<Casscf>` an impl of its own (#4392).

- **Stage 4 of `hessian_response` is the SCF's own gpu0 step**,
  `response_hessian` under `[scf.response_hessian]`, with scratch of its
  own (`fb_scf::hessian_response::ProductSpans`): it reads only Uˣ, its
  stationary partner `B̃ = B + r` and the three MO stacks the response
  keeps, with the SCF's orbital energies, and only the SCF's sum reads
  it. `B̃` is one of the response's files, so a loaded response gives it
  what a run does. Group 0 stays the method's; MP2's is
  `mp2_hessian_response`'s, and an MP2 Hessian plans no
  `response_hessian`.
- **`DfHessian<M>` is one step with the method's hook**, which fills the
  Coulomb pairs and the two cross sides: the SCF's pairs twice, or
  localized under `[df_hessian] cross_pair_threshold`; MP2's D̄, D′ and
  C D̄. M¹ is gathered once from `hessian_shell`, and both end in the
  same `EriManager::hessian` call. MP2's inline one-electron and metric
  terms go to `OneElectronHessian<M>` and the sum. The hook is
  `HessianSides` (#3935): `PAIRS`, the Coulomb pairs the pass's scratch
  is sized at; `SIDE_COLUMNS`, the ERI buffer's store columns a column
  of the cross terms' batch takes, one for a store that is its own
  partner (the SCF's), two for one with a partner of its own (MP2's,
  #3954); `tenants`, the method's gpu0 spans past the pass's and M¹'s,
  and its refusals of the plan (MP2's: `[df_gradient] load` without
  `[df_hessian] load`, the kept sides being in no file); and `sides`, which fills the pairs, the store and the two sides
  from the step's `Reads`, `(EriStep, ScfStep, Densities<M>,
  DfGradient<M>, HessianShellStep, OverlapStep)`, and hands them, a
  `HessianContract` with a localized rotation and τ where the method
  screens its pairs, to the body's one `hessian` call. `OneElectronHessian<M>` is one blanket impl
  over `Densities<M>`'s D and W.
- **`Hessian<M>` is one sum with a three-item hook**: the term list, the
  moment or dipole derivatives, and the record's extra fields with their
  budget (MP2's `z_residual`, `z_sweeps`, `d_rel`). Shared: the load
  branch, the metric's terms at the pass's W, the symmetrization, the
  sum rule, the stationary warning, the harmonic analysis and the files,
  `hessian.npy` and `hessian.json`. The hook is `HessianHook` (#3937):
  the term list its names `TERMS`, whether they split the passes under
  `[hessian] terms` (`SPLITS`, the SCF's), the method's steps it reads,
  optional reads of the sum's fixed `Reads` it asks the plan for
  (`READS`), and `terms`, the sum; the derivatives their pinned tenants
  past the harmonic analysis's (`derivative_tenants`, the SCF's moment
  integrals) and `derivatives`, with the polarizability; the record's
  fields their heap (`heap`, MP2's D_rel) and `fields` (MP2's
  `z_vector`). `[scf.response] moment_derivatives` above 1 is refused
  under MP2, by that table's check; `[hessian] moment_derivatives` is
  refused as a moved key, naming `[scf.response]`'s. The Hessian's ERI
  limit sizes the cross terms' least batch at the method's
  `SIDE_COLUMNS`, MP2's two under `[mp2]` with `[hessian]`.

### The cubic

State: built: the cubic (milestone 60), its bodies in `fb_scf::cubic`
(#3926, #3929), and `Cubic<Scf>`, its target (#3964).

**The cubic is a move, not onto the contract.** Its four steps keep
fixed `Reads` on the SCF's steps and their bodies move to `fb-scf`, and
its first-order contract, `EriManager::cubic_first_order`, stays in the
manager: its body is the manager's own transforms and fit, in
closed-shell terms, and lifting it would need public manager calls for a
contract no second method fills. `Cubic<Scf>` is its target.

## What a method implements with its own body

| Step | SCF | MP2 | CCSD | CASSCF | NEVPT2 |
|---|---|---|---|---|---|
| `Densities<M>` | own | own | own | own: `DfGradient<Casscf>`'s D and W | `Densities<Casscf>` at `nevpt2_response`'s multipliers |
| `OneElectronGradient<M>` | blanket | blanket | blanket | blanket | as the CASSCF |
| `DfGradient<M>` | own: one `gradient` call at factors | own: two transforms and Γ, then the stores-form twin | own: `gradient_stores` | own: `EriManager::active_space`, the RDMs and the generalized Fock, then `gradient_stores` | as the CASSCF |
| `Gradient<M>` | blanket | blanket, its hook the response residual | blanket, its hook `lambda_update` and `response_residual` | own: the root, the weights, the dynamic weights, a coupling's terms, NEVPT2's record | as the CASSCF |
| `DfHessian<M>`, `Hessian<M>` | blanket, the hook's | blanket, the hook's | none | own: `DfHessian<Casscf>`, the walk and E_xy's pieces past the hook (built, #3939); `Hessian<Casscf>`, the root, the weights, a state average's z, the dynamic weights' mix and the CP record in place of `cphf` (built, #4392) | own, with the NEVPT2 Hessian's steps |
| `Multipoles<M>` | own | own | none | none | none |
| `Nac<M>` | none | none | none | own | own: the QD coupling |
| `Cubic<M>` | own | none | none | none | none |

A "none" is the refusal's ("The refusal", above).

## Where each piece is built

| Piece | Issue |
|---|---|
| This page, its rows, the probe | #3925 |
| The argument types, the stores-form twin, no Coulomb pair | #2939, #2938, #2937 (built) |
| The cubic's bodies to `fb-scf` | #3926, #3929 (built) |
| `Cubic<M>`, its open-shell refusal in the one shape | #3964 (built) |
| `hessian_response`'s body to `fb-scf`; its stage 4 as the SCF's own step | #3927, #3932 |
| `cross_pair_threshold` to `[df_hessian]` | #3928 |
| `Densities<M>` and `OneElectronGradient<M>` for the SCF, MP2 and CCSD | #3930 (built) |
| `DfGradient<M>` for the SCF, MP2 and CCSD | #3931 (built) |
| `Multipoles<M>` | #3933 (built) |
| `Gradient<M>` for the SCF, MP2 and CCSD, and the refusal's shape | #3934 (built) |
| `DfHessian<M>` and `OneElectronHessian<M>` for the SCF | #3935 (built) |
| `df_gradient`'s cross sides as a kept part the Hessian requests | #3953 (built) |
| MP2's hook of `DfHessian<M>`, `OneElectronHessian<Mp2>`, `[mp2_df_hessian]` folded | #3954 (built) |
| The CASSCF and NEVPT2 gradients | #3936 (built) |
| `Hessian<M>` for the SCF and MP2 | #3937 (built) |
| `Nac<M>` | #3938 (built) |
| The CASSCF's `DfHessian<Casscf>`, `[casscf_df_hessian]` folded | #3939 (built) |
| The CASSCF's `Hessian<Casscf>`, `[casscf_hessian]` folded | #4392 (built) |
| NEVPT2's Hessian as `Hessian<Casscf>` behind `nevpt2_response` | #4393 |
| Rule 1's exceptions gone, every row enforced, the timing check | #3940 |
