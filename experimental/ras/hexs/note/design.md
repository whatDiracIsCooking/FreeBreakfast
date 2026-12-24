# HEXS: the proposed design text

This is the text milestone 114 proposes for the design pages, so that the
port lands it rather than rewrites it. **`docs/` is not edited here**: the
port's issue 6 lands this text with its rows in `docs/rules/mcscf.md` and
`docs/rules/caspt2.md`. Each block below is a section of a page, named by
the heading it has in that page today, or a paragraph or a table row to
add to it, quoted in full as it would read. The numbers behind each
decision are [`../README.md`](../README.md)'s "The verdict", each with the
`results/` file and key it is read from.

Every section named here is in its page at the commit this was written
against, checked by heading, but for the sections this text adds:
`docs/rasscf.md`'s "Transition dipoles", the data README's "`hexs/`", and
`docs/caspt2.md`'s "The four references", which is what
[`raspt2/note/design.md`](../../raspt2/note/design.md) (#5697) renames "The
two references" to. The `docs/caspt2.md` text below is written on top of
#5697's and lands after it.

## `docs/rasscf.md`

### "The decisions": three rows added

| Question | Decision | Why |
|---|---|---|
| The lower limit | `min_holes`, a limit on RAS1's holes from below, α and β together, 0 by default: a filter on the same class pairs, no shift of the Hamiltonian and no new string set. 1 is OpenMolcas's HEXS, 2 its DEXS | Both limits read a string's class alone, so the space stays a list of blocks and every launch over a block table is unchanged. It is what OpenMolcas computes: the core-excited roots agree within 4.7e-9 hartree (milestone 114) |
| The 1s in a RASSCF over a core hole | Held: `hold_ras1 = true` leaves every pair of RAS1's orbitals out of the minimization, and `[rasscf]` with `min_holes` above 0 is refused without it | The projection fixes how many electrons RAS1 holds, not which orbital it is. Relaxed, the minimum has the 1s doubly occupied in the core and the hole in an orbital of 2s and 3s functions, 14.6 to 19.5 hartree lower, and the point that keeps the hole is a saddle of index 4. Holding costs 0.16 to 0.40 eV on an absolute position |
| The extended space under a lower limit | `min_holes − 1` below as `max_holes + 1` above, for the sigma and every RDM the tree reads | Each is exact there and at no smaller reach; at `min_holes = 1` it is the extended space of today |

### "The space": the first paragraph

**The subspaces.** `ras = [n1, n2, n3]` splits the n_cas = n1 + n2 + n3
active orbitals, in their order, into RAS1 [0, n1), RAS2 [n1, n1 + n2) and
RAS3 [n1 + n2, n_cas), active indices. A determinant is in the space when
RAS1 has at least `min_holes` and at most `max_holes` holes and RAS3 at
most `max_electrons` electrons, α and β together; RAS2 is unrestricted.
`min_holes` is 0 where it is not given. With RAS1 the core orbitals of one
atom, `min_holes = 1` takes out every determinant with a full core, and
the lowest roots are the core-excited states: the core-valence separation
of a RAS wavefunction (HEXS; at 2 holes DEXS). The limit is on RAS1 only.

### "The space": the paragraph **The class of a string**, a sentence added at its end

A lower limit changes no string set: a string with fewer holes than
`min_holes` still pairs with one that has more, and the extended space
reads the strings of the pairs left out.

### "The space": the paragraph **The blocks**, its first sentence

A pair of classes (h_α, e_α), (h_β, e_β) is allowed when
`min_holes` ≤ h_α + h_β ≤ `max_holes` and e_α + e_β ≤ `max_electrons`.

### "The space": the paragraph **The extended space**

**The extended space.** The sigma's intermediate D
([`casscf.md`](casscf.md), "The CI"; `fb_ci::sigma`) and the RDMs' run
over the space at the limits `min_holes − 1` (0 at 0), `max_holes + 1` and
`max_electrons + 1`. Its string sets are the ones built, for both: the
space's blocks are a subset of the extended space's, each over the same
strings, so a determinant has one string address in both and a block
table each. Why one more of each is enough: between two vectors b and c
of the space,

```text
⟨b| E_tu E_vw |c⟩ = Σ_K ⟨b|E_tu|K⟩ ⟨K|E_vw|c⟩
```

over every determinant K of the sector, and ⟨K|E_vw|c⟩ is non-zero only
for K one replacement from a determinant of the space. A replacement moves
one electron, which adds at most one hole to RAS1 or takes at most one
from it, and adds at most one electron to RAS3, so every K that
contributes is in the extended space, and the sum over its rows is
complete. σ is that sum with c's coefficients contracted by the
integrals; Γ is it between two vectors; γ and the one-electron term read
D on the space's rows alone. S² moves spins between the two strings and
leaves every orbital's occupation, so it maps the space into itself and
needs no extended rows.

A product of k generators between two vectors of one space needs ⌊k/2⌋
each way, so dm3 needs no more. **Between two spaces it can**: when the
bra's space has no lower limit it bounds no intermediate from below, and
the downward reach is k − 1, stopping at 0 holes. That is still 1 for dm2,
and for every density at `min_holes = 1`; the tree forms no dm3 between a
ground and a DEXS space. A transition dm1 has no intermediate and needs
none.

**What a lower limit saves** is the CI vector, not the intermediates. At
`min_holes = 1` the extended space is the one with no lower limit
(`[2, 4, 8]`, one hole and one electron, three electrons a spin: 1760
determinants for 2180, 31800 extended either way); at 2 it is 2 % smaller
(171508 for 175080 at two holes and two electrons).

### "The pairs": a paragraph added before **Canonicalization**

**A held RAS1.** `hold_ras1 = true` drops RAS1's block and the core
block's RAS1 rows: every pair with a RAS1 orbital in it, against the core,
RAS2, RAS3 and the virtuals. The packed vector, g, H, the convergence test
and ‖g‖ are over the pairs left, and RAS1's orbitals stay the start's to
rounding. It is not a statement that those pairs are redundant: over a
space with a core hole none is. With one RAS1 orbital and exactly one hole
the 1s holds one electron in every determinant, and a generator that fills
or empties it leaves the space. At two holes it is empty in every
determinant and is one more virtual, so 1s–virtual alone is redundant.
Dropping them is what keeps the core hole in the 1s, since the energy over
every pair has no minimum there.

The ground state a core-excited one is compared with needs it too. With
the 1s in RAS1 and at most one hole there, a hole in a valence orbital
correlates more than one in the 1s, so over every pair the 1s rotates out
of RAS1 and the loop does not converge (milestone 114, water and
stretched ammonia, OpenMolcas too).

**A held loop may stop at a symmetric saddle.** Averaged over water's four
core-excited roots, a start with the molecule's symmetry stops at a point
of least eigenvalue −0.058: the gradient has no component along the mode,
which mixes orbitals of different symmetries. The minimum it leads to is
32 millihartree lower and symmetric again, with a core orbital and a RAS2
one of different symmetries exchanged. OpenMolcas stops there
too. The loop does not look for it ([`casscf.md`](casscf.md), "The loop").

### "The refusals": the bullets a lower limit adds, and one changed

- **A limit at or above the most its space can hold**, *at
  `min_holes = 0`*: (as it stands). **With `min_holes` above 0**,
  `max_holes` may be the most RAS1 can hold, since the space is
  restricted from below and RAS1 is still not RAS2; above the most it is
  refused.
- **`min_holes` above `max_holes`**: no determinant meets both.
- **`min_holes` above 0 with n1 = 0**: there is no RAS1 to hold a hole.
- **`min_holes` above the holes RAS1 can hold**,
  Σ_σ min(n1, n_cas − N_σ).
- **`[rasscf]` with `min_holes` above 0 and `hold_ras1` not `true`**,
  naming both keys: its minimum is not a core-hole state ("The pairs").
- **`hold_ras1 = true` with n1 = 0**: there is nothing to hold.

### "Config": two rows of the key table, and a paragraph after it

| Key | Default | Meaning |
|---|---|---|
| `min_holes` | `0` | The fewest holes in RAS1, α and β together; 1 is HEXS, 2 DEXS |
| `hold_ras1` | `false` | `[rasscf]` alone: RAS1's orbitals are the start's, every pair of theirs left out ("The pairs"). Required with `min_holes` above 0 |

A core-excited calculation is two runs: a `[rasscf]` of the ground state
with the 1s in RAS1, `max_holes = 1` and `hold_ras1 = true`, and then, from
its files, `[rasci] start = "input"` with `min_holes = 1` for the roots at
its orbitals or `[rasscf] start = "input"` for their own.
**`[rasscf] start = "input"` over a file whose limits differ** (`min_holes`,
`max_holes`, `max_electrons`, `nroots`) at the same `ras` and `active`
takes its orbitals and not its CI; a file whose `ras` or `active` differs
is refused as before.

### A section added after "What a run writes": "Transition dipoles"

`[rasci] transition_dipoles = true`, with `start = "input"`, gives the
dipoles from each root J of the `[rasscf]` run in `input` to each root I
of this one, the two over one set of orbitals:

```text
⟨J|μ|I⟩ = −Σ_tu r_tu ⟨J|E_tu|I⟩ + ⟨J|I⟩ (Σ_A Z_A R_A − 2 Σ_i r_ii)
```

with r about the centre of nuclear charge. **The second term is not
zero.** The ground state and a core-excited one are eigenvectors of two
projected Hamiltonians, the second's space inside the first's, and they
overlap, by up to 1.0e-3 in milestone 114. Without the term the dipole of
a neutral molecule moves with the origin; with it, it does not.
f = ⅔ (E_I − E_J) \|μ\|². The transition dm1 is `fb-ci`'s `trans_rdm1`
over the smallest space that holds both, each vector copied block by block
into its layout with zeros elsewhere: no intermediate leaves either space.

Refused by name: `transition_dipoles` without `start = "input"`; an input
without `rasscf_ci.npy` and `rasscf.json`; and an input whose `ras`,
`active` or `nelecas` is not this run's. Between two sets of states that
each have orbitals of their own, a ground RASSCF and a core-excited one,
the dipole needs biorthogonal orbitals and is not built ("Out of scope").

### "The bars": rows added

- **The space under a lower limit**: the blocks and their order, exact,
  against a filter of every determinant.
- **The RDMs over it**: 1e-12 relative against the whole-sector product at
  the extended space; planted, at `min_holes` in place of
  `min_holes − 1` the dm2 of a random vector misses by more than 1e-2
  (milestone 114's least miss below any density's reach is 5.3e-2).
- **HEXS and DEXS RASCI**: the roots at the goldens' orbitals within 1e-10
  hartree, as the CI's; from the run's own ground RASSCF within 1e-6. That
  run's orbitals are within ‖g‖ over the least eigenvalue,
  1e-9 / 0.019 = 5e-8, of the golden's, a core-excited root is not
  stationary there and is first order in that at a gradient of order 1,
  and the bar is a decade over it.
- **The HEXS RASSCF**: each root within 1e-8 hartree, ‖g‖ over the held
  pairs under `conv_tol_grad`, started at the ground partner's orbitals,
  on the minima whose reference passes the uniqueness check ("The
  references"); RAS1's orbital the start's within 1e-10.
- **The transition dipoles**: each component within 1e-10 a.u. at the
  goldens' vectors and orbitals, a root's sign free, and unchanged by a
  moved origin at 1e-10; from a run's own files within 1e-6, the RASCI's
  reason.

### "Out of scope": sentences added

A lower limit on any subspace but RAS1; a RASSCF that relaxes the 1s to
its core-hole saddle; transition densities and couplings between states of
different orbitals (RASSI), and spin-orbit coupling between core-hole
states.

## `docs/caspt2.md`

### "The decisions": one row added after #5697's `A RAS reference`

| Question | Decision | Why |
|---|---|---|
| A core-excited reference | `min_holes` above 0: the class functions that refill the core, those whose determinants have fewer than `min_holes` holes in RAS1, are **projected out** of the first-order space ("The classes") | The CI has no element between the core-open and the core-full determinants, so the first-order space has none either. Kept, they move an averaged root by 0.4 to 1.4 millihartree and are intruders at IPEA 0.25, down to 0.0025 hartree (milestone 114). OpenMolcas keeps them: its CASPT2 does not know of HEXS |

### "Conventions and layouts": #5697's paragraph **Over a RAS reference**, a sentence added

Under a lower limit the extended space is also one hole below
`min_holes`, and every row of the table is exact there with F̂′'s active
block, dm4f among them.

### "The zeroth-order Hamiltonian": #5697's paragraph on F̂′, a sentence added

A lower limit binds by itself: with `min_holes` above 0, f_tu between
RAS1 and the rest is zeroed even where `max_holes` is the most RAS1 can
hold, since f_{1s,t} would carry F̂\|0⟩ out of the space.

### "The classes": a paragraph added at the end

**The core-refilling functions.** Over a reference with
`min_holes = max_holes` above 0 every determinant of \|0⟩ has the same
number of holes in RAS1, and each function E_pq E_rs\|0⟩ changes it by a
fixed amount: one down for each active label in RAS1 it creates into, one
up for each it annihilates from. A label whose count falls is struck. With
[x] = 1 for x in RAS1 and 0 elsewhere:

| Class | Struck where |
|---|---|
| Sr | [u] > [t] + [v] |
| Si | [t] + [u] > [v] |
| Sijr | [t] > 0 |
| Sij | [t] + [u] > 0 |
| Sir, both blocks | [t] > [u] |
| Sijrs, Srsi, Srs | nowhere |

A struck label is taken
out of S, A and b before S is cut, and out of both sides of every
coupling. S and A have no element between a struck label and a kept one,
since F̂′ keeps the count, so the cut of the kept block is its own and
nothing else in a class changes. The refilling functions' H0 − E0 is −21
to −12 hartree at the milestone's relaxed roots, minus the core hole's
energy plus the function's own.

Where `max_holes` is above `min_holes` a function has determinants on both
sides and striking labels is not the projection; `[caspt2]` refuses that
reference.

**A test's switch keeps them**, `Refilling::Keep` in `caspt2`'s `Inputs`,
with no config key: it is what OpenMolcas computes, so it is the only one
an outside program checks.

### "The multistate forms": a sentence added to XMS

Over a core-excited reference F_IJ is the same over f and over F̂′: every
root has the same number of core holes and f_{1s,t} changes it. A rotated
state has that number too, so one set of struck labels serves every state
and coupling.

### "The four references" (#5697's name): a paragraph added

A `[rasci]` or a `[rasscf]` with `min_holes` above 0 is a reference like
any other: a root is a vector of the CAS sector with zeros, and S, A, b
and the couplings are exact at the extended space. **It should be a
`[rasscf]`'s root, not a `[rasci]`'s at the ground state's orbitals.**
There the orbitals are not relaxed for the hole and the valence part of
H0 has small and negative denominators: water's four roots have ⟨Ψ1\|Ψ1⟩
of 1.3 to 74 and energies that mean nothing. The reference weight a run
prints shows it; nothing refuses it.

### "Config": the refusals added

Setup also refuses a RAS reference whose `min_holes` is above 0 and below
its `max_holes`, `Unsupported` naming both keys ("The classes").

### "The bars": rows added

| What | Against | Bar | Why |
|---|---|---|---|
| Each class's S, A and b over a core-excited root, the struck labels' rows zero | the HEXS goldens (`caspt2/hexs/`) | 1e-10 | as at a RAS one |
| Each coupling's σ there | the HEXS goldens | 1e-10 relative | one contraction |
| The coupled total of each root of the averages and of the state-specific minima, at every shift | the HEXS goldens | 1e-8 hartree; at IPEA 0.25 too, whose least denominator at water's `_ss` is 0.79 with the functions projected and 0.0025 with them kept | as the coupled total |
| XMS over the four roots | the HEXS goldens' XMS cases | U and F_IJ 1e-10; H_eff 1e-8 hartree | as XMS |
| The refilling functions kept and, uncoupled, alone | E2(keep) − E2(project), class by class | 1e-12 hartree | the two sides share no element of S or A |
| OpenMolcas's RASPT2 E2 at IPEA 0 over ammonia's four averaged roots, the functions kept | `tests/data/caspt2_outside/`, its HEXS rows | 2e-4 hartree | as the CAS rows; the variant apart, `"project"` is 6e-4 to 1.4e-3 from it. Water's average there is the symmetric saddle and is not compared |

**OpenMolcas's one element that is not this page's.** Its H0 between VJTU
and VJAI (Si and Sij, through f_ia) is √2 times the operators'
(`caspt2/sgm.F90`: 1 and √2 where the mirror pair, Sr and Srs, has √½ and
1). It is zero where f_ia is, at a state-specific minimum and in XMS over an
average's own stationary point (`"keep"` is its XMS within 1.0e-8), and up to
7.2e-5 hartree over one root's Fock at averaged orbitals, inside the bar
above. A comparison at a tighter bar has to put it in.

### "Out of scope": a sentence added

Over a core-excited reference: `min_holes` below `max_holes`; the
core-refilling part of the internal space, which is omitted with the rest.

## `mcscf/gpu/tests/data/README.md`

### "`caspt2/`": a subsection "`hexs/`" added after #5698's "The RAS cases"

`hexs/` and its manifest `hexs.json`: milestone 114's core-excited cases,
water and the stretched ammonia in 6-31G over cc-pVDZ-JKFIT, `ras =
[1, 4, 0]` with the heavy atom's 1s in RAS1, six electrons, singlets. Per
molecule: the references (the ground partner's minimum with the 1s held;
at its orbitals the four HEXS roots, and for water the DEXS root; the
held HEXS minima `_ss` and `_sa4`), each `h1`, `b`, `mo`, `ci` and
`ci_ras`; RASPT2 with the refilling functions projected over `_ss` and
each root of `_sa4`, laid out as `raspt2/`'s for one root each; XMS over
`_sa4`; and the dipoles from the ground partner to the four roots.
`h2o_631g_hexs114_sa4` is a minimum a symmetric start does not reach
([`docs/rasscf.md`](../../../../docs/rasscf.md), "The pairs"). Written by
`tools/emit/hexs_reference.py`, which `experimental/ras/hexs/goldens.py`
becomes.

## The register's rows

For `docs/rules/mcscf.md`, "RASCI and RASSCF", each `**unenforced** (not
built: ...)` until the port's issue that ships the check. `<k>` is the
port issue, in the order of [`../README.md`](../README.md)'s "The port".

| Rule | Stated | Would be checked by |
|---|---|---|
| A space under `min_holes` is the allowed class pairs' blocks from `min_holes` to `max_holes`, the string sets and the order unchanged, 0 giving today's | `rasscf.md`, "The space" | 1: `ci/gpu/tests/strings.rs`, the block filter with a lower limit |
| The extended space is one hole below `min_holes` and one above `max_holes`, and the sigma and RDMs over it are exact | `rasscf.md`, "The space" | 1: `ci/gpu/tests/sigma_space_device.rs` and `rdm_device.rs`, the host oracles under a lower limit, and the planted reach |
| The spec refuses `min_holes` as "The refusals" lists, naming the key, and takes `max_holes` at the most RAS1 holds when `min_holes` is above 0 | `rasscf.md`, "The refusals" | 2: `mcscf/gpu/tests/host/ras.rs`, a case a refusal |
| `hold_ras1` leaves every pair of RAS1 out of `Pairs`, g, H and ‖g‖, and RAS1's orbitals are the start's | `rasscf.md`, "The pairs" | 2: `mcscf/gpu/tests/device/orbital_pairs.rs`; `solve_ras_device.rs` |
| The HEXS RASSCF's roots are held to the reference at 1e-8 hartree from the ground partner's orbitals | `rasscf.md`, "The bars" | 2: `mcscf/gpu/tests/device/solve_ras_device.rs` |
| `[rasscf]` refuses `min_holes` above 0 without `hold_ras1`, naming both keys | `rasscf.md`, "The refusals", "Config" | 4: `steps/tests/host/rasscf_host.rs` |
| `[rasscf] start = "input"` over a file of other limits takes its orbitals and not its CI | `rasscf.md`, "Config" | 4: `steps/tests/device/rasscf_device.rs` |
| `transition_dipoles` carries the overlap-weighted core and nuclear term, so a neutral molecule's do not move with the origin | `rasscf.md`, "Transition dipoles" | 4: `steps/tests/device/rasci_device.rs`, the goldens and a moved origin |
| `transition_dipoles` is refused without `start = "input"`, its files, or one spec's orbitals | `rasscf.md`, "Transition dipoles" | 4: `steps/tests/host/rasci_host.rs` |
| The HEXS reference writes only a held minimum that passes the guard, its uniqueness check's verdict beside it | `rasscf.md`, "The references" | 5: `tests/pytest/test_hexs_reference.py` |

For `docs/rules/caspt2.md`, "The CASPT2 energy":

| Rule | Stated | Would be checked by |
|---|---|---|
| Over a core-excited reference the core-refilling labels are struck from S, A, b and the couplings before the cut | `caspt2.md`, "The classes" | 3: `mcscf/gpu/tests/device/caspt2_classes_device.rs`, the goldens' arrays; a coupled test, the goldens' totals |
| Kept, uncoupled, they are worth exactly the difference of the two variants | `caspt2.md`, "The bars" | 3: the same suite |
| F̂′ splits RAS1 off whenever `min_holes` is above 0 | `caspt2.md`, "The zeroth-order Hamiltonian" | 3: `mcscf/gpu/tests/device/caspt2_fock_device.rs`, over a DEXS root |
| `[caspt2]` refuses a reference with 0 < `min_holes` < `max_holes`, naming both keys | `caspt2.md`, "Config" | 3: `steps/tests/host/caspt2_host.rs` |
| OpenMolcas's RASPT2 over ammonia's HEXS average is held at 2e-4 hartree with the functions kept | `caspt2.md`, "The bars" | 3: the outside test's HEXS rows |
