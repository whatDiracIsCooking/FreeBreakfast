# pairs — the pair stage backwards

`src/pairs.rs` (#5762), checked by `tests/pairs.rs`. The method is
`../../README.md`, "The gradient": "The amplitudes", "The PNOs", "The
domain, the local fit and the PAOs"; the forward is `frozen.md`'s pair
stage.

## The surface

`pairs_adjoint(frozen, inputs, stage, response) -> Result<PairsAdjoint>`,
`stage` being `pair_stage(frozen, inputs, tolerance)`. The result mirrors
`PairInputs`: `fit` (`FitAdjoint`: the slabs, and the metric packed, both
orders of an off-diagonal element summed), `paos` (`PaosAdjoint`: `S̃` and
`F̃`; `coefficients` is left zero for the transformation's adjoint, so
#5763 adds `P̄̃` to it and calls `projector_adjoint` once) and `fock`
(`F̄_ij`). `diagnostics` has one `PairDiagnostics` per pair.

## One pair

`residual::partials` over every pair first. Then for pair p, `T_D` its
domain's transform, `d` its PNOs, K the fitted block in the redundant PAOs:

1. `Q̄` from the overlaps (below); `d̄ = T_Dᵀ Q̄`, `f̄ = D[T]`;
2. `pno::exchange` with the Hylleraas `2T̃`; `pno::correction`;
3. `pno::absorb_fock`, the whole `f̄`; `dᵀ d̄` is checked symmetric;
4. `pno::subspace` then `pno::density`: the PNO response;
5. `T̄_D = Q̄ dᵀ + K T_D k̄ᵀ + Kᵀ T_D k̄`, k̄ the adjoint of
   `k = T_Dᵀ K T_D`, and `pao::invariant_domain_adjoint` with the whole
   `φ̄`; its asymmetry is checked too;
6. `K̄ = T_D k̄ T_Dᵀ` through `local_fit::exchange_block_adjoint`.

`F̄_ii` and `F̄_jj` of steps 2 and 4 go to the diagonal, both to the one
element for i = j, over the partials' `F̄_ij`.

**The overlaps.** `S^{pq} = Q^pᵀ S̃ Q^q` is stored by p for its partner q,
and `S^{qp}`, its transpose, by q for p; the two have adjoints of their
own, `S̄^{pq}` and `S̄^{qp}`, and both reach `Q^p`. With

    Y^p = Σ_q Q^q (S̄^{pq}ᵀ + S̄^{qp}),      nao × n_p,

`Q̄^p = S̃ Y^p` on p's rows, one product with `S̃` whatever the number of
partners, and `½ Σ_p Q^p Y^pᵀ` is `S̄̃ = Σ sym(Q^p S̄^{pq} Q^qᵀ)`: every
stored overlap is met once from each end, transposed. So a pair's step
writes no other pair's `Q̄`. For i = j the two partner lists name the same
pairs twice, and both are met.

## Decisions

- **No denominator but `1/(n_a − n_x)`, `1/(s_a − s_x)` and the amplitudes'
  own**: the domain takes the invariant route (`pao.md`), the PNOs
  `absorb_fock` (`pno.md`), and `pno::canonical` is not called.
- **The two symmetry checks are errors**, `Error::numerical` above
  `ASYMMETRY` = 1e-8, naming the pair and the residual: a caller whose
  amplitudes are not converged is told, not given a wrong number.
- **`PnoResponse::Unrelaxed` skips step 4 alone**, keeping `absorb_fock`.
  It holds d fixed in the domain's quasi-canonical PAOs, and those turn
  with the geometry, so the result is not a unique "unrelaxed gradient":
  it is the one whose PAOs move by the symmetric orthonormalization. The
  domain check does not apply (3.7e-2 on butane).
- **One accumulator per thread**, each over every n-th pair, summed in
  order. An accumulator is one copy of the slabs, the metric and two
  `nao × nao` matrices. The result is the same to the bit on as many
  threads, and to rounding on another number.
- **`response`** is the Frobenius norm of what step 4 adds to `k̄`.

## Results

The four-point difference `(4 D(h) − D(2h)) / 3` at h = 1e-4, 1e-5 for the
metric, both sides at a residual of 1e-11; relative error, bar 1e-6. In
brackets the error with the PNO response off:

| | h2o, both | h2o_dimer, zero | h2o_dimer, defaults | butane, defaults |
|---|---|---|---|---|
| slabs | 6.0e-11 | 6.0e-11 | 4.8e-11 (2.8e-4) | 3.7e-11 (2.4e-3) |
| `S̃` | 5.5e-11 | 5.9e-11 | 8.5e-11 (2.0e-4) | 2.6e-9 (8.6e-4) |
| `F̃` | 6.9e-10 | 7.6e-11 | 2.3e-11 (1.9e-4) | 1.1e-8 (6.5e-3) |
| `F_ij` | 2.0e-9 | 3.9e-10 | 2.3e-10 (7.5e-6) | 4.8e-10 (8.5e-6) |
| metric | 6.9e-9 | 4.6e-11 | 1.2e-11 (2.7e-5) | 2.1e-9 (3.7e-3) |
| antisymmetric part of `dᵀ d̄` | 1.3e-10 | 1.8e-10 | 6.5e-11 | 4.9e-10 |
| of a domain's rotation | 1.0e-11 | 4.8e-11 | 8.7e-12 | 7.0e-11 |
| smallest `n_a − n_x` | none dropped | none dropped | 1.9e-9 | 2.5e-10 |

h2o's defaults drop nothing. With nothing dropped the response is zero and
switching it off changes no digit.

**The step.** Butane, relative error of the central difference and of the
four-point one, the residual at 1e-11 (another run, whose SCF was not the
table's, so the four-point column is not its last one to the digit):

| | central | four-point |
|---|---|---|
| slabs, 1e-4 | 1.7e-8 | 1.7e-9 |
| `S̃`, 1e-4 | 6.2e-7 | 2.9e-10 |
| `F̃`, 1e-4 | 2.4e-7 | 8.6e-10 |
| `F_ij`, 1e-4 | 3.4e-10 | 6.0e-10 |
| metric, 1e-5 | 9.5e-6 | 1.9e-9 |

The metric's central difference falls to 9.7e-8 at 1e-6, as h²: it is the
stencil's truncation.

**Time and memory**, two rayon threads on a 4-core cloud host, one run, the
defaults: butane 0.65 s beside its forward pair stage's 0.73 s, octane 6.6 s
beside 6.7 s, raising the process's peak from 484 MB to 703 MB.
