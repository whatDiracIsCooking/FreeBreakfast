# execute — the plan run over dense tensors

`src/execute.rs` runs one block of `notes/plan.md` at given numbers of core,
active and virtual orbitals (#6316), if need be under a cap on its memory
(#6320). It is checked by `tests/execute.rs` and `tests/execute_capacity.rs`.

    let program = Program::new(&plan.active, sizes, electrons);
    let fixed = program.fix(&operators)?;                  // once a CI vector
    let residual = program.evaluate(&fixed, &amplitudes)?; // once an iteration

- `Operators` has h, `f_active`, g and Γ. h and `f_active` are n × n over
  core, active and virtual orbitals. g is `Integrals`, one array for each of
  21 blocks of spaces (`Integrals::BLOCKS`), any order of a block's spaces
  that the symmetry allows. Γ past the electron count is not read.
- `Amplitudes` has one array a class. Every array is column-major.
- `Fixed` is all that has no amplitude in it. It belongs to the program that
  made it and to those operators: another CI vector, or another h as
  `region_singles` needs, is another `fix`.
- The result is an array a name, summed over the plan's outputs of that name.
- A tensor that a program reads and is not given, or is not of its size, is
  an error that names it and the spaces it is wanted on.

## Fewer products

`src/execute/reduce.rs` rewrites the block before it is run. It does not
change what is summed, and uses only the symmetries `notes/plan.md` requires
of the tensors.

1. What the sizes make zero goes: a sum over an empty space, a Γ past the
   electron count.
2. Two nodes are one if they differ by a factor or by the order of their axes.
   A node's terms are written with its axes numbered by the rarest kind of
   term it has, read in each way the symmetries allow; the least writing is
   its key. The orders that give the same least writing are the node's own
   symmetries, which its parents use in turn.
3. `T₁ N + T₂ N`, one node on the same labels, is `(T₁ + T₂) N`. Sums of
   tensors are nodes like the others, so each is made once.
4. The part of a node that has no amplitude is a node of its own, and is
   kept.
5. A product of the same two nodes over the same axes that comes at two places
   is made once and added at each in its order of axes. This is only for a sum
   over 48 elements or more; a shorter one is no slower made again. (With 24
   for 48 an evaluation took the same time within the box's noise.)

`active` with four electrons, an evaluation:

| (nc, na, nv) | Multiplications: the plan | after 1 to 4 | after 5 | Products: the plan | after 5 |
|---|---|---|---|---|---|
| (9, 4, 31) | 2.89e10 | 1.62e10 | 1.14e10 | 51,133 | 21,068 |
| (9, 4, 69) | 2.12e11 | 1.13e11 | 6.38e10 | 51,133 | 21,364 |

The plan's are its products that have an amplitude. The numbers kept fall
too, from 1.87e8 to 8.1e7 at (9, 4, 69): 319 fixed nodes were left of 17,461
after step 3. The same counts at one basis of 150 virtuals, without a cap:

| (nc, na, nv), electrons | Multiplications | Numbers kept |
|---|---|---|
| (10, 2, 150), 2 | 2.76e11 | 8.2e8 |
| (10, 4, 150), 4 | 7.85e11 | 9.3e8 |

Of what is kept there, 5.1e8 is `[vv|vv]`.

`Program::new` takes 2 to 4 s for `active`, whatever the sizes, and
about 10 ms or less for `heff`, `first_order` and `region_singles`. It is meant to be kept over a solve.

## Few permutes

`src/execute/layout.rs`: a product is one `gemm` of two arrays as they lie
into a third as it lies. That needs the summed axes of a factor to be together
at one end, in one order in both factors, and the free ones in the order that
the result has them. A node can be stored in several orders. Each product takes
the orders that ask for the fewest new arrays, the products over the largest
arrays first; then each chooses again with the others' choices standing, twice.
A node is then summed in each order that its products give, those sums are
permuted and added into one, and that one is permuted once for each other
order that is read. So permutes go with the nodes and not with the products.

`src/execute/strided.rs` is the one loop for all of these and for the leaves
and the outputs: diagonals, sums over one axis and repeats are strides.

## One evaluation

`src/execute/run.rs`. A node is ready when its children are made. A thread
takes the ready node that is first in the program's order, which goes depth
first from the outputs, so few are alive. An array is given up when its last
reader is made, and the next array of about that size is made in it: giving
the memory back instead cost 14 s of system time in 32 s of processor time,
in a run of two evaluations at (9, 4, 69) on 4 threads.

**The same bits on any number of threads.** A node with much work is summed in
pieces, cut where the count of multiplications says and not by the threads,
and the pieces are added in their order. `gemm` runs on one thread each. The
test holds 1 and 4 threads to the same bits at (9, 4, 31), where nodes do have
several pieces, and at small sizes for every block.

The threads are those of the caller's pool, and `evaluate` can be called from
inside a parallel loop.

## Seconds

`tests/execute.rs`, `cargo test --release --test execute region --
--include-ignored`, `active` with four electrons at the made-up tensors, the
second of two evaluations. A shared 4-core cloud virtual machine (Xeon at
2.1 GHz, AVX-512), other work on it: the numbers differ by a fifth from run to
run.

| (nc, na, nv) | Threads | Wall | Permutes | Products | Overhead | `fix` |
|---|---|---|---|---|---|---|
| (9, 4, 31) | 1 | 0.98 s | 0.34 s | 0.61 s | 0.03 s | 0.15 s |
| | 4 | 0.39 s | 0.59 s | 0.88 s | 0.11 s | 0.03 s |
| (9, 4, 69) | 1 | 5.4 s | 1.6 s | 3.7 s | 0.1 s | 0.48 s |
| | 4 | 1.7 s | 2.2 s | 4.5 s | 0.2 s | 0.24 s |

Permutes (with the leaves and the sums of pieces), products and overhead are
added over the threads; overhead is the rest, waiting among it.
`contracted.py` at (9, 4, 31) took 4.6 s on one thread on the same box; it was
9.7 s in planning. So 50 evaluations at (9, 4, 69) are a minute and a half.

The process held 2.9 GB at most at (9, 4, 69) on 4 threads: 0.64 GB is kept,
0.2 GB is g, and the rest is the partial results.

## Under a cap

    let g = Integrals::fitted(naux, |[p, q]| region.block([p, q]));
    let program = Program::capped(&plan.active, sizes, electrons, naux, bytes)?;

and then `fix` and `evaluate` as before, with that g. `block([p, q])` is
`B[K, p, q]`, K fastest and then p; `(pq|rs) = Σ_K B[K, p, q] B[K, r, s]`.
`Program::new` takes such a g too, and makes every block of it whole.
`bytes` is over all that the executor holds, in either run: B, the integrals
with at most two virtual labels, the kept nodes, the partial results and the
arrays it returns. Outside it are the amplitudes and what `gemm` packs, some
MB a thread.

**The integrals with three or four virtual labels are never made whole**
(`src/execute/sweep.rs`). Every one of them is a factor of a product with
amplitudes, as the Hamiltonian is in each term once, and no such product is
below another. So all products with one kind of them, `[cv|vv]`, `[av|vv]` or
`[vv|vv]`, can be made in one go, a *sweep*, between two stretches of ordinary
nodes. It has two ways:

- *By slabs*: `(pq|rs)` for some orbitals s, from B, put in the orders that
  the products read, and each product's part. The label s is a summed one of
  some products and a free one of others; it is stored slowest in its group, so
  its part of a factor or of a sum is a part of the matrix.
- *By B's halves*, the amplitude first, for `[vv|vv]` alone:
  `Y[K, d, x] = Σ_c B[K, c, a] T[c, d, x]` and
  `P[b, x, a] = Σ_Kd B[K, d, b] Y[K, d, x]`, at a few a at once.

The way is chosen from the counts when the program is made. With x every
element that the ladders' factors have beside their two virtual labels, the
halves are 2 x n_v³ n_K multiplications, and a slab's way is
½ n_v⁴ n_K + x n_v⁴ (the ½ is p ≤ q). There are ladders over `[cc]`, `[ca]` and
`[aa]`, so the halves are fewer only with few core orbitals, as at (1, 2, 40);
at a region's sizes the slabs are. For three virtual labels there is no choice:
`active` has so many products with them, and all share one making of the
integrals. Each by its best order of the halves they would be ten times the
slabs' count or more, at every size tried from (4, 2, 150) to (15, 4, 300).
`region_singles` has only three, and there the halves would be fewer (4e9
against 4.8e10 at (10, 2, 150)); that is 7 % of `active`, and is left.

**What is kept, and what is made again** (`src/execute/schedule.rs`). The
schedule is simulated when the program is made, the nodes one after another.
The first of six settings that fits is taken, from slabs of 32 orbitals and 16
pieces a node down to one of each. Where all fixed nodes do not fit with a
setting, those that are the least work for a byte are made again in each
evaluation, as few as do; `Room::remade` is their number. If nothing fits, the
error says the least that would.

**Threads do not add to it.** Nodes are opened in the program's order, and
each only when there is room for all its arrays beside those of the open ones.
When all the open ones are made, what is held is what the simulation has there,
so the next one always fits. Arrays that are done with are given back when the
room is needed. `Timings::peak` and `Fixed::peak` count what there is, in use
or spare.

`active`, with n_K = 1,400 at 150 virtuals and 2,800 at 300 (`butene` has 696
functions for 78 orbitals):

| (nc, na, nv) | Multiplications: whole g | capped | Numbers kept: whole g | capped | Bytes, all settings at their most | at the least |
|---|---|---|---|---|---|---|
| (10, 2, 150) | 2.76e11 | 6.89e11 | 8.2e8 | 5.1e7 | 2.5e9 | 2.1e9 |
| (10, 4, 150) | 7.85e11 | 1.21e12 | 9.3e8 | 1.1e8 | 7.7e9 | 7.4e9 |
| (15, 4, 300) | 1.38e13 | 2.66e13 | 1.25e10 | 6.0e8 | 4.3e10 | 4.3e10 |

So a region at 150 virtuals fits on 15 GB, and one at 300 does not: there the
sums of the sweep over `[av|vv]`, arrays over `[ca|aa|vv]` and `[aa|aa|vv]`, are
most of it. What a cap costs is making the integrals again in every
evaluation: `[vv|vv]` is 3.6e11 of the 4.1e11 more at (10, 2, 150).

**Seconds.** `tests/execute_capacity.rs`, `cargo test --test execute_capacity
ten -- --ignored --nocapture`, `active` at (10, 2, 150) with 1,400 functions
and a cap of 4e9 bytes, on the box above with 4 threads, load 3 of other work
as it began: `fix` 0.25 s, two evaluations 16.5 and 18.3 s, of which over the
threads 47 to 55 s are products and 9 s permutes. The peak counted was 3.998e9
bytes; the process held 5.6e9, with the test's own B twice and its tensors. So
an iteration is a quarter of a minute there.

The whole program is no slower for this: at (9, 4, 69), its runs and the ones
of the code before it, one after the other twice, were 1.4 to 2.7 s and 1.9 to
2.5 s an evaluation on 4 threads.

## Results

Every array of every block against `reference/plan.py`'s evaluation of the
same plan, the largest miss over the array's norm, bar 1e-11:

| (nc, na, nv), electrons | `active` | `region_singles` | `first_order` | `heff` | `metric` |
|---|---|---|---|---|---|
| (3, 2, 4), 2 | 8.2e-16 | 2.6e-16 | 1.7e-16 | 3.2e-16 | 0 |
| (2, 4, 3), 4 | 8.9e-16 | 2.2e-16 | 1.9e-16 | 2.9e-16 | 0 |
| (2, 4, 3), 6 | 8.4e-16 | 2.2e-16 | 1.9e-16 | 2.9e-16 | 0 |
| (0, 2, 4), 2 | 2.5e-16 | 0 | 8.8e-17 | 7.6e-17 | 0 |
| (3, 2, 0), 2 | 4.3e-16 | 0 | 1.6e-16 | 2.2e-16 | 0 |
| (3, 0, 4), 0 | 2.1e-16 | 2.6e-16 | 6.4e-17 | 0 | 0 |

The tensors there are made up: each element is a hash of its place, the least
place among its images under the tensor's symmetries. Python and Rust make the
same ones, so only the results are committed
(`reference/data/execute/*.npy.gz`). The Γ are of no state; six electrons are
the case that reads Γ5. The plan itself is held to the term lists, with a real
CI vector, by `reference/plan.py --check`.

The program under a cap against the whole one, over made-up tensors and a
random B of 40 functions, whose `(pq|rs)` the test sums by itself; bar 1e-11.
Each at three caps on 1 and 4 threads, the least cap first, and at the largest
with slabs of 1 and of 4 orbitals:

| (nc, na, nv), electrons | `active` | `region_singles` | `heff` |
|---|---|---|---|
| (3, 2, 9), 2 | 6.2e-16 | 4.2e-16 | 3.0e-16 |
| (2, 4, 7), 4 | 5.1e-16 | 2.1e-16 | 2.9e-16 |
| (1, 2, 40), 2 (by halves) | 9.3e-16 | 4.0e-16 | 5.0e-16 |

At each the bits are the same on 1 and on 4 threads, the counted peak is at
most the cap, and one byte less than the least cap is refused. A slab's part of
a factor taken from the wrong place, a and b exchanged in the halves, and a
sweep's own arrays left out of the simulation each fail it. The first passes
where one slab is every orbital, hence the runs at 1 and 4.

The checks see a mistake: a symmetry given to `t_Sijr`, which has none, misses
by half of `Si`'s norm; a factor 1.001 on the shared products of step 5 fails
the three cases with active and virtual orbitals; pieces added in the order the
threads finish them fail the test of the bits.
