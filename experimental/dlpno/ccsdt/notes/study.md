# study — what the thresholds cost, and what is left of δ

`src/bin/dlpno_ccsdt_study.rs` (#6256). The tables are in `README.md`,
"Accuracy"; here is how a row is made, what the columns split, and how each
part was told from the others. Nothing is gated.

## Running it

One invocation is one molecule at one set of thresholds and prints one line of
JSON. `tables` makes every table from the lines on its stdin and says "not
run" where one is missing. In this package's directory:

```bash
run() { cargo run --release --locked --bin dlpno_ccsdt_study -- "$@"; }
export RAYON_NUM_THREADS=4
tight="t_cut_pno=1e-7 t_cut_tno=1e-10"
tighter="t_cut_pairs=1e-5 t_cut_pno=3.33e-8 t_cut_do=5e-3 t_cut_do_triples=5e-3 t_cut_tno=1e-10"
{
  for m in h2o h2o_dimer h2o_dimer_60 propane; do
    run ccsdt $m; run ccsdt $m $tight; run ccsdt $m $tighter
    run t0 $m; run t0 $m t_cut_tno=0; run t0 $m zero
  done
  for s in t_cut_tno=1e-8 t_cut_tno=1e-10 \
           tno_strong_scale=100 tno_strong_scale=1 tno_weak_scale=10 tno_weak_scale=1 \
           "tno_strong_scale=1 tno_weak_scale=1" \
           t_cut_triples=1e-5 t_cut_triples=1e-6 t_cut_triples=1e-8 \
           t_cut_pno=1e-6 t_cut_pno=1e-7; do
    run ccsdt propane $s
  done
} > rows
run tables < rows
```

`ccsdt` is `energy::correlate`. `t0` stops at the (T0) energy, in at most
seconds for these molecules where the iterations take minutes.

The longest row, propane at `tighter`, took 20 minutes and 8.3 GB. The mean TNOs
a `t0` run prints say beforehand what a `ccsdt` one will cost.

The rows were made with #6254's driver, before `store` (#6255) capped the
memory. `h2o_dimer` at the defaults, run again with the present one, has the
same energy to every digit. One time is marked in the README: another build ran
beside it.

## δ, and the two errors in it

δ = E(CCSDT) − E(CCSD) − E((T)) is what CCSDT is run for. This program's δ has
its own (T0) energy in the place of E((T)): the accurate one, in the TNOs of
`t_cut_tno`, with `ΔE_screened`. E(CCSDT) holds `ΔE_TNO` and `ΔE_screened`, so
both sides carry the same corrections.

    δ(DLPNO) − δ = [ E((T)) − E(T0) ] + [ truncation ]

- The first bracket is between two canonical-size energies: (T0) leaves out
  the LMOs' off-diagonal `F_ij`, and no threshold brings it back. `t0
  <molecule> zero` is E(T0) with nothing truncated, so it is measured and not
  estimated.
- The second is the rest. In it CCSD's error cancels, as E(CCSD) is taken off
  both sides.

This assumes that the `F_ij` part is the same in a truncated space. The program
has no iterative (T) to test that with.

## The interaction energy

The goldens allow it. `h2o_dimer` is two rigid copies of `h2o`, and
`h2o_dimer_60` the same two 60 bohr apart (mp2's `reference/molecules.py`), so
both differences, dimer − 2 `h2o` and dimer − `h2o_dimer_60`, are at the
monomer's geometry. Only the correlation energy is compared. There is no
counterpoise correction on either side: cc-pVDZ's own error is not the
subject.

## Where the error is

`E − canonical` is split by two subtractions:

- **CCSD**: this run's own E(CCSD) against ccsd's golden;
- **triples**: E(CCSDT) − E(CCSD) against the goldens'.

The triples' part is split further in two ways, neither exact:

- by what moves when the iterated TNOs are widened, with everything else held:
  the row `1 / 1` of the scales;
- in the (T0) energy, where every TNO can be kept (`t_cut_tno=0`) at no cost.
  What then remains against `zero` is the domains, the fitting domains, the
  pairs' PNOs that the doubles are truncated in, and CCSD's error in those
  doubles. It cannot be split by the triples' own `t_cut_do_triples` alone: a
  triple's domain may not be larger than its pairs', which `Triples::new`
  checks, and the defaults have the two equal.

**The screening** is exact by its count: a triple that is not dropped has no
screening error.
