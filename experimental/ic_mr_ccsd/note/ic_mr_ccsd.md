# icMRCCSD: the prototype's spec

The working spec of milestone 115: the internally contracted multireference
coupled cluster method with singles and doubles over a CAS reference, on
the host. It covers one state's energy. Every module is written from this
page; where an issue and this page disagree, this page holds. The classes
are [`docs/caspt2.md`](../../../docs/caspt2.md)'s, by the names and labels
of `tools/emit/caspt2_reference.py`'s `CLASSES`.

Two layers compute the same numbers. **The oracle** works in determinants
(`space.py`, `operators.py`, `metric.py`, `hbar.py`, `solve.py`) and is
exact at every order. **The contracted layer** (`wick.py`, `rdm.py`,
`terms/`, `contracted.py`) works from generated terms over active RDMs and
is what a port would build.

## The state

|Ψ⟩ = e^T |0⟩, |0⟩ = Σ_μ c_μ |Φ_μ⟩ over the determinants of a CAS(n, m),
⟨0|0⟩ = 1, real throughout. It is one closed-shell-parity singlet (N_α =
N_β, S = 0), state-specific. ⟨0|Ψ⟩ = 1 (intermediate normalisation), since
T|0⟩ has no component in the CAS.

**Orbitals.** The correlated ones, in the order core, active, virtual:
nc doubly occupied in every Φ_μ, na active, nv empty, m = nc + na + nv.
Labels: i, j, k, l core; t, u, v, w, x, y active; r, s, a, b virtual (r and
s in the doubles, as PySCF's class names have them; a in the singles); p, q
any. N is the number of active electrons.

**Frozen core.** The lowest nf core orbitals are in none of these spaces
and in no array. They enter as h, which is then their closed-shell field's
(h + 2J − K), and as a constant, e_const = E_nuc + the frozen electrons'
own energy. Frozen virtuals: none.

**The Hamiltonian.** With E_pq = Σ_σ p†_σ q_σ and g[p,q,r,s] = (pq|rs) in
Mulliken order,

```text
H = Σ_pq h_pq E_pq + 1/2 Σ_pqrs (pq|rs) (E_pq E_rs − δ_qr E_ps)
```

h is symmetric and g has the eight-fold symmetry of real orbitals; a random
one in a test is made with both (`space.random_integrals`). H carries no
constant: ⟨0|H̄|0⟩ and H_eff's eigenvalues are electronic, and **a
reported energy is that plus e_const**.

## The operators

The spin-free two-body operator is normal-ordered to the true vacuum:

```text
e^{pq}_{rs} = Σ_στ p†_σ q†_τ s_τ r_σ = E_pr E_qs − δ_qr E_ps
e^{pq}_{rs} = e^{qp}_{sr},   (e^{pq}_{rs})† = e^{rs}_{pq},   E_pq† = E_qp
```

**The singles**, three classes:

| Class | τ | Label | Shape | w |
|---|---|---|---|---|
| `ia` | E_ai | (i, a) | (nc, nv) | 2 |
| `it` | E_ti | (i, t) | (nc, na) | 1 |
| `at` | E_at | (a, t) | (nv, na) | 1 |

**The doubles**, eight classes. "Product" is `caspt2_reference`'s
function, "δ term" what is subtracted from it to give the normal-ordered τ:

| Class | τ | Product | δ term | Label | Shape | w |
|---|---|---|---|---|---|---|
| `Sijrs` | e^{rs}_{ij} | E_ri E_sj | none | (i, j, r, s) | (nc, nc, nv, nv) | 4 |
| `Sijr` | e^{tr}_{ij} | E_ti E_rj | none | (i, j, r, t) | (nc, nc, nv, na) | 3 |
| `Srsi` | e^{rs}_{it} | E_ri E_st | none | (r, s, i, t) | (nv, nv, nc, na) | 3 |
| `Srs` | e^{rs}_{tu} | E_rt E_su | none | (r, s, t, u) | (nv, nv, na, na) | 2 |
| `Sij` | e^{tu}_{ij} | E_ti E_uj | none | (i, j, t, u) | (nc, nc, na, na) | 2 |
| `Sir`, k = 0 | e^{rt}_{iu} | E_ri E_tu | none | (i, r, k, t, u) | (nc, nv, 2, na, na) | 2 |
| `Sir`, k = 1 | e^{tr}_{iu} | E_ti E_ru | none | the same array | | 2 |
| `Sr` | e^{ru}_{tv} | E_rt E_uv | **δ_tu E_rv** | (r, t, u, v) | (nv, na, na, na) | 1 |
| `Si` | e^{tu}_{iv} | E_ti E_uv | none | (i, t, u, v) | (nc, na, na, na) | 1 |

- **Only `Sr` has a δ term.** The δ joins the outer annihilator to the
  inner creator, and in every other class those are of different kinds. So
  every class but `Sr` is `caspt2_reference`'s function bit for bit, and
  with Φ′ the bare functions, `Sr`[r,t,u,v] = Φ′[r,t,u,v] − δ_tu `at`[r,v].
  Metric, right-hand side and residual follow by the same linear map.
- w is the class's **excitation weight**: the core electrons it removes
  plus the virtual electrons it adds, 1 to 4 and never 0.
- There is no operator with four active labels and no single with two:
  those only move c, and the relaxation does that.
- The class order, everywhere a flat vector is made, is `ia`, `it`, `at`,
  then the doubles in the table's order (`Sijrs`, `Sijr`, `Srsi`, `Srs`,
  `Sij`, `Sir`, `Sr`, `Si`). A class's labels are row-major, the last
  fastest. **An amplitude's labels count from 0 within their own space;
  h's, g's and `space.py`'s orbital numbers run over all m.**

**The cluster operator** is

```text
T = Σ_classes Σ_labels t_ρ τ_ρ
```

with every label of the shape once, **the full redundant range, and no 1/2
anywhere**. `Sijrs`, `Srs` and `Sij` name each operator twice (τ_ijrs =
τ_jisr, τ_rstu = τ_srut, τ_ijtu = τ_jiut). Both labels are in the sum, so
the operator's coefficient is t_ijrs + t_jisr, and the stored amplitudes
**are kept symmetric under the swap** (`operators.symmetrize`; a random
amplitude in a test goes through it). `wick.py` may use that symmetry; the
determinant code is linear and needs none. Against the usual closed-shell
CCSD, T2 = 1/2 Σ t_ij^ab E_ai E_bj: `Sijrs`'s t[i,j,r,s] is **half** of
t_ij^rs, and the singles are equal.

**The bra.** A projection's operator is τ_ρ†, the ket's own adjoint and no
biorthogonal combination: E_pr E_qs − δ_qr E_ps has the adjoint
E_sq E_rp − δ_qr E_sp. A raw residual has the amplitudes' shapes.

**Nilpotency.** Each T term raises (core holes + virtual electrons) by
w ≥ 1, so ⟨0|T = 0, P_CAS T = 0, and T^(K+1) is exactly zero on the whole
space, with

```text
K = min(2 nc, 2 nv + 2 na − N) + min(2 nv, 2 nc + N)
```

the most core holes plus virtual electrons that a determinant can have. The
bound is reached. The T's do **not** commute with each other: an active
label created by one is annihilated by another.

**The singles are redundant wherever N ≥ 2** (`ia` and `it` from N ≥ 1): on
the reference Σ_t `Sir`[i,r,0,t,t] = N `ia`, Σ_u `Si`[i,t,u,u] = N `it`,
Σ_u `Sr`[r,t,u,u] = (N − 1) `at`. The orthogonalisation removes the double
counting, from the doubles.

## The metric and the orthogonalisation

S_ρσ = ⟨0|τ_ρ† τ_σ|0⟩. The external labels separate it. Between classes
the only nonzero blocks are

| Single | Double | Joined by |
|---|---|---|
| `ia` | `Sir` | the same i and r = a |
| `it` | `Si` | the same i |
| `at` | `Sr` | the same r = a |

and every other pair of classes is exactly zero, having other numbers of
holes and particles. Within a class, two functions overlap only when their
external labels are equal as sets: (i, j) with (j, i), (r, s) with (s, r).

**The scheme is sequential**, singles first:

1. For a singles class, S11 = V s Vᵀ; keep s > η s_max(S11);
   X1 = V s^(−1/2) over the kept.
2. For a doubles class, S22 its raw metric. With a partner single, S22 is
   replaced by the Schur complement S̃22 = S22 − S21 S11⁺ S12, S11⁺ =
   X1 X1ᵀ (the kept singles only). Without one, S̃22 = S22.
3. S̃22 = V s Vᵀ; keep s > η s_max(**S22**); X2 = V s^(−1/2). The kept
   operators are τ̃_k = Σ_ρ τ_ρ X2_ρk − Σ_λ τ_λ (S11⁺ S12 X2)_λk, λ the
   partner single's labels: a kept double carries a singles part in X.

**The threshold is η times the largest eigenvalue of the class's own raw
metric**, over all its external labels at once and before the projection,
default η = 1e-6. Both halves matter:

- *Over the whole class.* A tuple with i = j has only the + combination of
  a tuple with i ≠ j, so the two can have different largest eigenvalues. A
  cut per tuple would then differ between them, and the energy would move
  when core or virtual orbitals mix. The diagonalisation itself may run
  tuple by tuple, given the class's largest eigenvalue.
- *Before the projection.* Where the doubles are wholly redundant S̃22 is
  round-off, and a cut relative to its own largest eigenvalue would keep it.

**The default does not stand** (`threshold.py`, #5817): η = 1e-5 is the one to
use, or 1e-4 with the shifted doubles' absolute cut of "Size consistency". No
η makes the energy smooth. A large one cuts functions that matter: at 1e-4 a
crossing moves water's stretch by 2.0e-4 hartree, at 1e-5 by 2.5e-5. A small
one keeps a function whose metric eigenvalue goes to zero on the way, and there
the energy has a pole: at 1e-6 and below, with no kept count changed, 8.8e-5 in
one step of 0.05. The code's default is still 1e-6, which the other modules'
results are at.

A class whose largest raw eigenvalue is under 1e-12 keeps nothing (an empty
or full active shell). With X the whole matrix (raw labels by kept
operators), Xᵀ S X = 1; the maps are

- `to_raw`: t_ρ = Σ_k X_ρk t̃_k, for amplitudes;
- `to_orthogonal`: R̃_k = Σ_ρ X_ρk R_ρ, for residuals (covariant);
- `project`: t̃ = Xᵀ S t, for carrying raw amplitudes into another basis:
  it keeps the part of T|0⟩ in the kept span.

## The equations

H̄ = e^(−T) H e^T.

- **The energy:** E = ⟨0|H̄|0⟩.
- **The residual:** R_ρ = ⟨0|τ_ρ† H̄|0⟩ raw; the equations are
  R̃_k = ⟨0|τ̃_k† H̄|0⟩ = 0 over the kept operators. No other raw component
  need vanish.
- **The relaxation:** H_eff c = E c, H_eff = P_CAS H̄ P_CAS, a real matrix
  over the CAS determinants that is not symmetric. The root is the one of
  largest |⟨c_previous|c⟩| among the right eigenvectors, normalised to
  ⟨c|c⟩ = 1, its sign making that overlap positive.

As P_CAS T = 0, P_CAS H̄ P_CAS = P_CAS H e^T P_CAS, so E = ⟨0|H e^T|0⟩ too.

## Truncation

"**Order n**" is the commutator series cut after the n-fold commutator:

```text
H̄^(n) = Σ_(k=0..n) (1/k!) [[…[H, T], …], T]    (k nested commutators)
```

Order 0 is H and order 1 adds [H, T]. The residual's order and the energy's
are named apart: an `order` argument is `None` (exact), one integer (both)
or a pair (residual, energy). H_eff takes the energy's order, so that its
eigenvalue and ⟨0|H̄|0⟩ agree at convergence.

**Where the series ends.** H lowers (holes + particles) by at most 4 and
every T raises it by its w ≥ 1, so the n-fold commutator contributes

- to E and to H_eff only for n ≤ 4;
- to R_ρ only for n ≤ 4 + w_ρ: 5 for `it`, `at`, `Sr`, `Si`; 6 for `ia`,
  `Sir`, `Srs`, `Sij`; 7 for `Sijr`, `Srsi`; 8 for `Sijrs`;
- to H̄|0⟩ as a vector, for n ≤ 4 + K.

So **(8, 4) is the terminating order** of the method, at any size, and the
first two bounds are reached with active orbitals of partial occupation.
Where the CAS is one CSF the kept T's commute and the residual ends at 4, as CCSD's.

**The RDM rank.** Multiplied out, the n-fold commutator has products with
one more active pair than the commutator itself. Written in the
normal-ordered RDMs those pieces cancel, and a term of the residual on
class ρ needs an RDM of rank at most 4 + n − w_ρ: 3, **4 and 5** at orders
0, 1 and 2 for `Sr` and `Si`. Without the cancellation it is 3, 5 and 6.
The metric needs rank 4 − w. H_eff's k-fold commutator is an active
operator of body rank at most 2 + k, and so is the RDM the energy's needs.
The argument: T's external labels contract only with H's or the
projection's, and each T of a nested commutator is contracted at least
once with what is inside. These are upper bounds, and the census measures
the ranks.

## The solve

**The amplitudes**, at fixed c, in the orthogonal basis, from t̃ = 0:

1. R̃ = Xᵀ R; stop when ‖R̃‖₂ < 1e-10.
2. t̃ ← t̃ − R̃_k / D_k, D_k = max(d_k, 0.1), d_k =
   ⟨0|τ̃_k† F τ̃_k|0⟩ − ⟨0|F|0⟩.
3. DIIS over the last 8 updated vectors, the error vector R̃_k / D_k, from
   the second iteration.

F = Σ_pq f_pq E_pq is the generalised Fock of the reference over the m
correlated orbitals, f_pq = h_pq + Σ_rs γ_rs [(pq|rs) − 1/2 (ps|rq)],
γ_rs = ⟨0|E_rs|0⟩ (2 on the core), rebuilt with c. Only its core-core,
active-active and virtual-virtual blocks reach d_k. The orbitals need not
be canonical, and the solution does not depend on D. The most iterations
are 200, and a solve that has not converged says so in a field.

d_k is not ⟨0|τ̃_k† [F, τ̃_k]|0⟩: |0⟩ is no eigenfunction of F, and where τ̃_k
gives zero on all but a small configuration of |0⟩, the commutator counts
the energy from that configuration and comes out too low by the gap to it, 2.8
hartree on `h2o_631g_cas22`. With it that case takes 124 iterations for 23, and
`h2o_631g_cas44` diverges. The two differ by ⟨0|τ̃_k† τ̃_k|x⟩, |x⟩ =
(F − ⟨0|F|0⟩)|0⟩ in the CAS. S is quadratic in c, so that is the diagonal of
Xᵀ(S[c + x] − S[c − x])X / 4: two more metrics and no higher RDM.

**The macro-loop**, from t = 0 and c the root of H_eff(0) = P_CAS H P_CAS of
largest overlap with the reference's, normalised, that overlap positive:

1. Build X, F and D at c; t̃ = `project`(t), t the raw amplitudes so far.
2. Solve for the amplitudes at c; E_amp = ⟨0|H̄|0⟩; t = `to_raw`(t̃).
3. Diagonalise H_eff(t); take the root above, E_eig and c′.
4. Stop when |E_eig − E_amp| < 1e-10, ‖c′ − c‖₂ < 1e-8 and ‖R̃‖₂ < 1e-10.
   Otherwise the next c is DIIS's over the last three c′, the error vector
   c′ − c, normalised, and go to 1.

Step 2 need not go to 1e-10 while c moves: its tolerance is 1e-3 at first,
then a hundredth of ‖c′ − c‖₂, between 1e-10 and 1e-3, in at most 30 updates.
The start is a no-op where the reference is a CAS root. Where it is not,
the update may not converge at the reference itself (on
`h2o_631g_cas44_random` the Jacobian there has negative eigenvalues).
`cas_root=False` starts there all the same: the cap on the updates lets c
move on, and that case then converges too.

A one-determinant CAS stops after one macro-iteration, its amplitudes
converged to 1e-10 at once. The most are 50. If the chosen root is complex
(|Im| over 1e-10), the loop stops and says so in a field. `relax=False` is
step 2 alone, to 1e-10, at the reference's own c.

## Exact limits

- **na = 0** is closed-shell CCSD, term for term.
- **A CAS of one CSF, its active orbitals all full (N = 2 na) or all empty
  (N = 0), is that same CCSD.** On such a reference every operator that
  annihilates an empty orbital or creates into a full one gives zero, or a
  multiple of a single. What is kept with full active orbitals is
  `ia`, `at`, `Sijrs`, `Srsi`, `Srs`; with empty ones `ia`, `it`, `Sijrs`,
  `Sijr`, `Sij`. Those are the CCSD operators, with the active orbital
  counted as core or as virtual, and they commute. `Sir`, `Sr` and `Si`
  keep nothing: `Sr` and `Sir` are redundant with the singles, or zero.
  The kept counts add up to CCSD's. A CAS with both a full and an empty
  active orbital has more than one determinant and is not CCSD.
- **Two electrons with nc = 0**, and **two holes with nv = 0**: the
  relaxed energy is FCI's, since the kept functions and the CAS span the
  singlet space. At a c that is not relaxed it is not.
- The energy is invariant to rotations within the core, the active (c
  carried along) and the virtual orbitals, up to the solve's tolerance, as
  long as no metric eigenvalue is at the threshold.

## Reduced density matrices

Two layouts, both with interleaved labels, row-major over the na active
orbitals, spin-summed:

- **Generator products**, `docs/caspt2.md`'s: dmn[p1,q1,…,pn,qn] =
  ⟨0|E_p1q1 … E_pnqn|0⟩. Σ_r dmn[…,r,r] = N dm(n−1). Real, so equal to
  itself with all 2n labels reversed.
- **Normal-ordered**: Γn[p1,q1,…,pn,qn] = ⟨0|e^{p1…pn}_{q1…qn}|0⟩ =
  Σ_σ…ω ⟨p1†_σ … pn†_ω qn_ω … q1_σ⟩. Symmetric under any permutation of
  the pairs (p_k, q_k), and under p_k ↔ q_k for all k at once.
  Σ_r Γn[…,r,r] = (N − n + 1) Γ(n−1).

The map, one generator at a time:

```text
E_pq e^{p1…pn}_{q1…qn} = e^{p p1…pn}_{q q1…qn}
                         + Σ_k δ_{q p_k} e^{p1…p…pn}_{q1…qn}   (p in p_k's place)
```

so Γ1 = dm1 and Γ2[p,q,r,s] = dm2[p,q,r,s] − δ_qr dm1[p,s].

**`wick.reduce`'s terms are over Γ**, not over dm (issue #5807 says dm):
only there are like terms recognisable, the commutators' disconnected
pieces cancel, and the ranks above hold. `rdm.py` gives both.

## Size consistency

**The method is size-consistent with the plain operators, up to the
metric's cut.** For |0⟩ = |0_A 0_B⟩ and H = H_A + H_B, T = T_A + T_B solves
every equation: H̄ is H̄_A + H̄_B at any order, and a function that excites
both fragments is orthogonal to H̄|0⟩ if each of its factors is orthogonal to
its own fragment's |0⟩. A spectator pair E_tu of `Sir`, `Sr` or `Si` is not,
but step 2 of the sequential scheme projects the double off its partner
single, and leaves E_tu − γ_tu, which is.

**The generalised-normal-ordered doubles are the same method.** The double
normal-ordered to |0⟩ (Kutzelnigg and Mukherjee) is, with Ẽ = E − γ, for a
singlet,

```text
ẽ^{pr}_{qs} = e^{pr}_{qs} − γ_pq Ẽ_rs − γ_rs Ẽ_pq
              + 1/2 γ_ps Ẽ_rq + 1/2 γ_rq Ẽ_ps − Γ2[p,q,r,s]
```

A γ with an external label is zero, or 2 between two equal core labels, which
no τ joins. So only the three classes with a partner single change, each by
that single at the same external labels, and there is no constant:

| Class | ẽ |
|---|---|
| `Sir`, k = 0 | e^{rt}_{iu} − γ_tu E_ri |
| `Sir`, k = 1 | e^{tr}_{iu} + 1/2 γ_tu E_ri |
| `Si` | e^{tu}_{iv} − γ_uv E_ti + 1/2 γ_tv E_ui |
| `Sr` | e^{ru}_{tv} − γ_uv E_rt + 1/2 γ_ut E_rv |

Its defining property is ⟨0|ẽ|0⟩ = 0, and ⟨0|E_xy ẽ|0⟩ with no one-body
contraction left: zero for `Sir`, and for `Sr` and `Si` plus and minus the
two-body cumulant. With τ̃_d = τ_d + Σ_s τ_s G_sd, T over the shifted
operators is T over the plain ones at t_s + Σ_d G_sd t_d: the same operators,
off |0⟩ too, so the same H̄ at every order. The scheme's S̃22 and X are also
the same, because S̃22 does not change under S12 → S12 + S11 G, as long as
every single is kept.

**The cut is where they differ.**

- *A dropped single.* With a far spectator pair, a plain double still has
  that single times γ_tu, unprojected, and then the method is not
  size-consistent. The shifted double has no such part.
- *The scale.* s_max(S22) of the plain doubles has the disconnected γ_tu γ_vw,
  and grows with every occupied active orbital, on whichever fragment; that
  of the shifted ones does not grow with a third fragment. Either also rises
  from 4 to 12 (`Sijrs`) once there are two core and two virtual orbitals. So
  a relative cut can drop more functions in a pair than in its parts.

An absolute cut over the shifted doubles has neither fault.
`metric.basis`'s `gno` and `scale` choose them; the default is the plain
scheme above. `extensivity.py` measures all four.

## What is open

| Question | Answered by |
|---|---|
| Which truncation order, for the residual and for the energy | #5816 |
| The threshold η, and what it costs in invariance and smoothness | #5817 |
| Size consistency, plain against generalised-normal-ordered doubles | #5819 |
| How good the method is against FCI, CCSD, CASPT2 and NEVPT2 | #5820 |
| The RDM rank and the term count of the contracted residual | #5812, #5814 |
| The cost of a port | #5823 |

## The cap

An oracle case has at most 3e5 determinants (`space.MAX_DETERMINANTS`,
which `Space` refuses past). The contracted layer runs on at most four
active orbitals: a rank-6 RDM is na^12 doubles, 134 MB at four and 17 GB at
six.

## The oracle's space

`space.py`. The strings of n electrons in m orbitals are bitmasks, bit p
orbital p, ascending, and the sign is PySCF's (all alpha creators left of
the beta ones), so an uncapped state is an FCI vector of `direct_spin1` as
it stands. A state is a dense float64 array [alpha string, beta string],
and its flat index is row-major.

| Name | What |
|---|---|
| `Space(nc, na, nv, nelec, holes=None, particles=None)` | The space; `nelec` the active (alpha, beta) counts. `holes` and `particles` cap one spin's core holes and virtual electrons (2 and 2 is `caspt2_reference.Strings`), none by default. A cap makes a product of generators inexact, so nothing but the comparisons with `caspt2_reference` uses one |
| `.nc .na .nv .m .nelec .shape .size` | The counts; `.c`, `.a`, `.v` the ranges of core, active and virtual orbital numbers |
| `.apply(p, q, c)` | E_pq\|c⟩ |
| `.expand(c, ps, qs)` | E_pq\|c⟩ for every p in ps, q in qs: (len ps, len qs, *shape) |
| `.gather(w, ps, qs)` | Σ_pq E_pq\|w_pq⟩, w laid out as `expand`'s. A double is `gather` over a tensordot of its amplitudes with `expand` |
| `.apply_h(c, h, g)` | H\|c⟩ of "The state" |
| `.embed(ci)`, `.extract(c)`, `.project_cas(c)` | An active CI vector as a state (ci = [[1.0]] at na = 0), a state's CAS block, P_CAS\|c⟩ |
| `random_integrals(m, rng)`, `random_singlet(na, nelec, rng)` | A test's h and g, and its normalised active S = 0 vector |

## The modules' interface

Names that more than one issue reads. `space` is a `Space`, `c` a state
(an embedded reference), `amps` a dict from class name to an array of the
class's shape (a class not in it is zero, one of size zero may be present).

| Name | What |
|---|---|
| `states.load(name)` | A dict: `name`, `nc`, `na`, `nv`, `nfrozen`, `nelec` (active alpha, beta), `h`, `g` (over the m correlated orbitals), `ci`, `e_const`, and `e_ref`, `e_fci` with e_const in them, plus what else a case keeps |
| `states.space(state)` | The case's uncapped `Space` |
| `operators.SINGLES`, `DOUBLES`, `CLASSES` | The class names in order |
| `operators.WEIGHT`, `operators.shape(space, cls)` | w; the label shape |
| `operators.functions(space, cls, c)` | Every τ_ρ\|c⟩ as a sparse CSC matrix, (space.size, labels), rows the flat state index |
| `operators.symmetrize(amps)` | The swap symmetry of `Sijrs`, `Srs`, `Sij`: the mean of t and its swap, T unchanged |
| `operators.apply_t(space, amps, c)`, `apply_t_adjoint(…)`, `exp_t(space, amps, c, sign=1)` | T\|c⟩, T†\|c⟩, e^(±T)\|c⟩ |
| `metric.basis(space, c, eta=1e-6, gno=False, scale=None)` | The basis: `.kept` (class to count), `.spectra` (class to the metric's eigenvalues before the cut), `.to_raw(t̃)`, `.to_orthogonal(raw)`, `.project(amps)`; t̃ is one flat vector, the classes in order. `gno` and `scale` are "Size consistency"'s |
| `hbar.hbar(space, amps, c, h, g, order=None)` | H̄\|c⟩, `order` here one integer or None |
| `hbar.energy(…)`, `hbar.raw_residual(…)` | The same arguments: a float, a dict as `amps` |
| `hbar.heff(space, amps, h, g, order=None)` | H_eff over the CAS determinants, ci.ravel()'s order |
| `solve.amplitudes(state, order=None, eta=1e-6)`, `solve.icmrccsd(state, order=None, eta=1e-6, relax=True, *, cas_root=True, start=None, equations=None)` | The solve and the macro-loop, `order` as "Truncation" has it |
| `solve.converge(state, equations, ci, eta=1e-6, start=None)` | The amplitude loop at any c; `equations` has `basis(ci, eta)`, `residual(amps, ci)`, `energy(amps, ci)` and `heff(amps)`, `solve.Determinants(state, order)` the oracle's |
| `rdm.rdm(ci, nelec, rank, ordered)` | `ordered` False: dmn; True: Γn |
| `wick`'s tensors | `h`, `g`, and `t_<class>` with the class's label order; Γn is `gamma<n>` with its interleaved labels |

`exp_t` ends at the first term that is exactly zero, after at most K terms.
`heff` needs no e^(−T) and at most four powers of T.
