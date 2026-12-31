# The CI solvers under a diagonal averaged over each configuration

[`compressed.md`](compressed.md)'s product is right on a singlet alone, and
the CI Davidson and the response's CG divide by each determinant's own
diagonal, which takes a singlet out of the singlets. The mean of that
diagonal over each spatial configuration keeps it one. This page counts what
the mean costs in sweeps and sigmas (#7429, its first piece).

**Piece 2's first item is in the crates**: `fb_ci::singlets` and the
Davidson kept in the singlets, today's product under it, take 72
iterations cold at both molecules, 47 and 63 warm, in 0.52 to 0.61 of the
seconds ([`casscf.md`](../../docs/measured/casscf.md), "The CI kept in the
singlets"). So the fall the model below shows is real on a card. The CG
takes the averaged diagonal alone. A prototype that put back only its
operator's output gained no sweep, and met p·Ap < 0 in the deflated solve
at CAS(10,10) and in one at CAS(12,12). Why was not traced; it left r, b and
the deflation vectors as they were, which the CG over the compressed
product has to settle first. "Today's" below is the
penalty's path before that.

## The verdict

**GO. The averaged diagonal costs at most 4.6 % more sigmas, at
CAS(10,10), and 0.9 % at CAS(12,12), against the 22 % and 61 % the product
gains there.** Those two are the crate's cold start, which piece 2 has to
replace; every other solve takes fewer.

| | CAS(10,10), decapentaene | CAS(12,12), L-RSB |
|---|---|---|
| The bar: the sigma's measured gain (3080) | 1.22 | 1.61 |
| The gemm's flops, the count's own ratio | 1.643 | 1.887 |
| Sigmas, averaged / today's: the Davidson, cold, the crate's start | **1.046** | **1.009** |
| The Davidson, cold, from singlets | 0.849 | 0.902 |
| The Davidson, warm | 0.992 | 0.971 |
| The CG, plain | 0.966 | 0.990 |
| The CG, deflated, as the crate runs it | 0.940 | 0.978 |

- **The preconditioner is not enough.** A compressed product cannot see
  its input's non-singlet part, and rounding makes one: see "The rounding a
  compressed product cannot see".
- **The gain of a solve is less than a sigma's**, by the sigmas' share of
  it. On this card that is 11 to 18 % of a Davidson and about a third of a
  CG at CAS(10,10), and 44 to 52 % and about 85 % at CAS(12,12).

## Measured

GH200, not the RTX 3080 the issue names; HIP cannot run on this box. One
process, one hold, three alternated rounds, the seconds their medians, each
solve synced. Every solve took the same counts in all three. A sigma is
0.078 ms a vector at CAS(10,10) and 1.003 ms at CAS(12,12). Each cell is
today's diagonal → the averaged one.

### Decapentaene, SA(2)-CAS(10,10)

31 878 packed determinants in 8953 configurations.

| Solve | Sweeps | Sigmas | Seconds | ‖Δx‖ |
|---|---|---|---|---|
| Davidson, cold, the crate's start | 129 → 136 | 453 → 474 | 0.2008 → 0.2121 | 1.2e-9 |
| Davidson, cold, from singlets | 118 → 101 | 417 → 354 | 0.1860 → 0.1567 | 9.8e-10 |
| Davidson, warm | 78 → 77 | 118 → 117 | 0.0844 → 0.0830 | 2.7e-10 |
| CG, root 1's direction, harvesting | 53 → 49 | 89 → 84 | 0.0222 → 0.0209 | 1.8e-10 |
| CG, the coupling's direction | 53 → 50 | 89 → 86 | 0.0211 → 0.0204 | 2.4e-10 |
| CG, the coupling's, deflated | 48 → 45 | 83 → 78 | 0.0208 → 0.0196 | 3.2e-10 |

### L-RSB, SA(2)-CAS(12,12), carried one MD step

427 350 packed determinants in 73 789 configurations.

| Solve | Sweeps | Sigmas | Seconds | ‖Δx‖ |
|---|---|---|---|---|
| Davidson, cold, the crate's start | 140 → 140 | 527 → 532 | 1.0078 → 1.0157 | 1.9e-9 |
| Davidson, cold, from singlets | 138 → 125 | 518 → 467 | 0.9911 → 0.8952 | 8.8e-10 |
| Davidson, warm | 104 → 100 | 172 → 167 | 0.3965 → 0.3816 | 2.3e-9 |
| CG, root 1's direction, harvesting | 56 → 55 | 102 → 101 | 0.1210 → 0.1197 | 2.5e-10 |
| CG, the coupling's direction | 57 → 56 | 103 → 102 | 0.1248 → 0.1237 | 1.8e-10 |
| CG, the coupling's, deflated | 48 → 47 | 90 → 88 | 0.1050 → 0.1026 | 1.8e-10 |

- **The solves were the crates'** before piece 2: at today's diagonal the
  crate's own Davidson and CG took the harness's counts exactly: 129 iterations, and 53
  sweeps and 89 sigmas; 140, and 57 and 103. Both solve two roots, to
  1e-12 of `max |H̃_ii|` and to 1e-10, their tightest stops.
- **‖Δx‖** is the two solutions' distance, the larger root's. Two solutions
  at their residual's bar can be `2 bar / gap` apart: 1.9e-8 and 5.1e-9 at
  CAS(10,10), 4.6e-8 and 4.8e-9 at CAS(12,12).
- **"From singlets"** starts at a singlet of each of the three lowest
  configurations and one over the others at `1 / (H̄ − σ)`. **"Warm"**
  starts at the roots of an H₀ whose h_eff is scaled by 1 + 1e-3.
- **The deflated CG** takes four vectors a root that the harvesting solve
  left, each diagonal its own. Their eight sigmas are not counted.
- **⟨S²⟩ of a seeded singlet** divided once by today's shifted diagonal is
  1.5e-5 and 1.0e-4, and by the averaged one 0. A host test holds that
  (`the_averaged_diagonal_keeps_a_singlet`).
- **A cold solve here is over the crates' 100 iterations** (`CI_ITERATIONS`
  in `mcscf/gpu/src/casci.rs` and `solve.rs`), at either diagonal: 129 and
  140 at converged CASSCF orbitals. A CASSCF starts its later solves warm
  and looser, and both converged here; a CASCI restarted at such orbitals
  was not run.

## The rounding a compressed product cannot see

`compressed.md`'s σ is read off its input's pivots, so a non-singlet part of
the input leaves no trace in σ. The solver still subtracts `θ x`, or
`E_r p`, with that part in it, and rounding's share grows a sweep at a time.

`averaged_host.py` is a model of it on the host: PySCF's product at
decapentaene's committed point, reading its input whole or its singlet part
alone, from a singlet start and right-hand side, by the averaged diagonal.
"Put back" takes the singlet part of each new Davidson block before it is
orthonormalized, and of the CG's residual each sweep. The Davidson's row is
two runs, whose threads round differently; the CG's counts were equal.

| Sweeps | Today's product | Today's, put back | The singlet part alone | The singlet part alone, put back |
|---|---|---|---|---|
| Davidson, two roots | 121, 113 | 68, 68 | over 300, ‖r‖ 3.6e-4, 1.2e-4 | 67, 68 |
| CG, root 0 | 35 | 35 | 193 | 35 |
| CG, root 1 | 57 | 57 | over 300, ‖r‖ 2.4e-8 | 57 |

- **So piece 2 puts vectors back every sweep.** From the pivots it is
  `compressed.md`'s expansion, one column a vector. Its cost in a solve was
  not measured.
- **The Davidson may gain by that alone**, with today's product: 113 or 121
  → 68 sweeps in the model. It is one molecule on the host, its counts are not
  the crate's, and no kernel ran it.

## Where a CI vector is divided

What a compressed product would sit behind, and what each needs.

| Where | The division | Needs |
|---|---|---|
| `ci/gpu/src/solver.rs:485`, done at `recipes/gpu/src/davidson/solve.rs:588` | The Davidson's corrections, by the penalized diagonal less θ | The averaged diagonal, and the new block put back |
| `ci/gpu/src/solver.rs:203`, `:601` | The cold start: three unit determinants, and `1 / (H̃_ii − σ)` | A start made of singlets. An averaged diagonal does not make this one: equal coefficients over a configuration are no singlet |
| `mcscf/gpu/src/relaxed_hessian/solve.rs:354` | The response's CG, by `\|diag − E_r\|` | The averaged diagonal, and the residual put back. Its deflation vectors come from the same solve |
| `mcscf/gpu/src/coupled.rs:389` | The coupled orbital–CI solve, full layout | The averaged diagonal, if its product (`relaxed_hessian/coupled.rs:211`) is moved |

- **The Davidson's callers** are the CASCI (`casci.rs:366`), the CASSCF
  (`solve/tenants/layout.rs:203`) and the NEVPT2 responses' extra root
  (`steps/src/steps/nevpt2/response/edge.rs:70`). None divides itself.
- **The CG's callers** are the CASSCF's step, every CASSCF Z-vector, and
  NEVPT2's, through `BlockTenants::solve`. None divides itself. Their
  right-hand sides must be singlets to the stop's rounding.
- **The coupled solve's diagonal** comes from
  `mrpt/gpu/src/nevpt2/lagrangian/qd_steps/stages.rs:483` and
  `steps/src/steps/casscf/gradient/coupled.rs:81`.
- **A division by a gap between roots** (`E_s − E_r`) scales a whole root,
  so it keeps a singlet.
- **Outside it**: a restricted space, `N_α ≠ N_β`, and the sigmas of
  NEVPT2's terms, which run in the full layout and divide nothing.

## Piece 2, cut

Each is a PR with its own check, in order.

1. **The singlet's tables and the averaged diagonal, today's product.** The
   configurations, pivots and R on the host in `fb-ci`; the Davidson's and
   the CG's diagonals averaged, the cold start from singlets, and the
   expansion as a kernel that puts vectors back. Checked by the counts here
   and by ⟨S²⟩. It decides whether the model's fall to 68 sweeps is real on a card, and lands
   alone if it is.
2. **The product**, `compressed.cu`'s kernels behind a singlet layout of
   `fb_ci::sigma`, against today's σ on seeded singlets at 1e-10. Nothing
   calls it yet.
3. **The Davidson over it**, then **the CG over it**, a PR each, energies
   and Z-vectors against today's.
4. **The coupled solve**, only if a step that uses it shows its sigmas.

## Running it

The solves are `experimental/zvector_solves/`'s `averaged`
(`src/averaged.rs`, `src/configurations.rs`), built as that directory's
README says. `--lrsb <dir>` adds L-RSB.

```bash
bash -c '. devtools/lib.sh && with_gpu_card cuda experimental/zvector_solves/target/release/averaged --lrsb <dir>'
uv run --group tools python experimental/sigma_split/averaged_host.py
```

The first took 45 s with both molecules, and exits 1 when a residual, a
distance or a count is past its bar. The second needs no card.
