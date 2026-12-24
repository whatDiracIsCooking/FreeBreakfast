# plan — the generated equations as data, and their reader

`reference/plan.py` turns `experimental/ic_mr_ccsd`'s committed term lists
into `reference/data/plan.json.gz`, and `src/plan.rs` reads it (#6313). No
equation is written by hand. This page is all that an executor needs. "The
prototype's note" is `../../../ic_mr_ccsd/note/ic_mr_ccsd.md`.

## The five blocks

A block makes named arrays. With `R` the raw residual through the second
commutator, `⟨0|τ_ρ† H̄|0⟩`, and `C[h]` its terms with no active label (they
are only on `ia` and `Sijrs`):

| Block | Arrays | Value |
|---|---|---|
| `active` | the eleven classes | `R[h] − C[h + f_active]` |
| `region_singles` | `ia` | `C[h]` of the `ia` projection |
| `first_order` | the eleven classes | `R[h]` at no amplitudes, all of it |
| `heff` | `W0` to `W4` | H_eff's coefficients through the second commutator, `W0` less the closed-shell scalar at `h + f_active` |
| `metric` | `"<bra>,<ket>"` | the raw metric `⟨0|τ_ρ† τ_σ|0⟩` |

**`active` and the sign of `f_active`.** The Hamiltonian is linear in h, so
`C[h + f] = C[h] + C₁[f]`, C₁ the terms of C with an h in them, f put there.
With A the terms that have an active label,

    R[h] = C[h] + A = C[h + f] + (A − C₁[f]).

`active` is the bracket. Its 22 terms with `f_active` are C₁'s with their
coefficients already reversed, so an executor adds every term as it stands,
and **`f_active` is passed with a plus sign: it is what the closed-shell part's
one-electron matrix has over h**,

    f_active[p, q] = Σ_tu Γ1[t, u] ((pq|tu) − ½ (pt|qu)),

the active electrons' field at the reference's own c. The identity holds at
any symmetric f_active, as long as the closed-shell part used the same one. So
when c relaxes, Γ changes and f_active stays, until F⁰ is made again.

`../../ccsd` takes `F⁰ = h + f_active + Σ_k [2 (pq|kk) − (pk|qk)]` for its Fock
matrix and is complete: `C[h + f_active]` and its third and higher
commutators. Those have no h, so C₁ is complete at the second order and
nothing else moves.

**`region_singles` is `C[h]`, and is wanted at `h + f_active`.** The region's
own whole `ia` residual is `active`'s `ia` plus this block run with
**`h + f_active` passed as `h`**. Passed the bare h, C₁[f] is missing.

**`first_order`** is with the bare h, the closed-shell terms of `ia` and
`Sijrs` in it: it needs no `f_active` and no amplitude.

**`heff`.** With `e^{p1..pn}_{q1..qn}` the normal-ordered generators,

    P_CAS H̄ P_CAS = E₀ + W0 + Σ_n Σ W_n[p1, q1, …, pn, qn] e^{p1..pn}_{q1..qn},
    E₀ = the terms of H̄'s scalar with no active label, at h + f_active
       = Σ_i 2 (h + f_active)_ii + Σ_ij [2 (ii|jj) − (ij|ij)] + E_CCSD,

E_CCSD the closed-shell correlation energy at F⁰ and the same amplitudes,
complete, as no higher commutator adds to it. E₀ is not in the block; `W0`
holds the scalar's terms with an active label (summed over it) and minus the two
terms linear in h, `−2 Σ_i f_ii` and `−2 Σ_ia f_ia t_ia`. W_n is not
symmetrised over its pairs, and one with n over the electron count acts as
zero and can be left out.

**`metric`** has each class with itself and (`ia`, `Sir`), (`it`, `Si`),
(`at`, `Sr`), the bra's axes and then the ket's. The other orders are the
transposes, and every other pair of classes is zero. It is quadratic in the
class's size: run it on representatives, at most two core and two virtual
orbitals.

## The tensors

Every one is real; a block asks for a tensor by its name and its labels.

| Name | Axes | Must be |
|---|---|---|
| `h`, `f_active` | two orbitals of any spaces | symmetric |
| `g` | `(pq\|rs)`, four of any spaces | eight-fold symmetric |
| `gamma1` to `gamma5` | p1, q1, p2, q2, …, active | the prototype's Γn: normal-ordered, spin-summed; unchanged when pairs are exchanged or every pair is turned |
| `t_<class>` | below | `Sijrs`, `Srs`, `Sij` symmetric under the swap of their two operators, `t[i,j,r,s] = t[j,i,s,r]` |
| `1` | none | the number |

The grouping has used each symmetry, so a tensor without its own gives a wrong
number and no error. h is the one-electron matrix with the field of every
doubly occupied orbital that is **not** among the nc core ones: the frozen
core's, and in a region that of the LMOs outside it.

The file writes `h`, `f_active` and `g` with their spaces in the order core,
active, virtual as far as the symmetry allows. So h has six blocks, `f_active`
three (cc, cv, vv), and g 21:

    cccc ccca cccv ccaa ccav ccvv caca cacv caaa caav cavv
    cvcv cvaa cvav cvvv aaaa aaav aavv avav avvv vvvv

The classes' axes, for amplitudes and residuals alike:

| `ia` | `it` | `at` | `Sijrs` | `Sijr` | `Srsi` | `Srs` | `Sij` | `Sir` | `Sr` | `Si` |
|---|---|---|---|---|---|---|---|---|---|---|
| cv | ca | va | ccvv | ccva | vvca | vvaa | ccaa | cv**k**aa | vaaa | caaa |

k is `Sir`'s operator, 0 or 1. `t_Sijrs` is half of the closed-shell
`t_ij^rs`; the prototype's note, "The operators", has each τ.

## The file

Gzipped JSON:

    {"format": 1, "nominal": [9, 4, 69], "blocks": {<block>: {
      "outputs": [[name, labels, node], ...],
      "nodes":   [[labels, fixed, leaves, products], ...]}}}
    leaf    = [coefficient, tensor, labels]
    product = [tensor, labels, node]

`labels` is a string of two characters an axis: the space (`c`, `a`, `v`) and
a hexadecimal digit that tells it from the others of its space, or `k0`, `k1`.
A node is named by its place in its block's list, from 0.

**A node's value** is an array over its `labels`, all different and none a k:

    node = Σ_leaves coefficient × tensor + Σ_products tensor × node'

- A leaf's or a product's label that the node does not have is **summed** over
  its space. In a product that is after both factors are multiplied, and
  such a label can be on the tensor alone or on both.
- A label on both factors of a product and on the node is a batch index: it
  is neither summed nor doubled.
- A label twice on one tensor is its diagonal, `h[c1,c1]`; summed, if the node
  does not have it.
- `k0`, `k1` on `t_Sir` is that entry of the axis.
- Labels link a node to what it names: a child's labels are the ones the
  product calls it by. What a child sums is its own, and may use a digit that
  its parent uses for something else.
- Every label of a child is on the product's tensor or on the node, so a
  product is one matrix product, after the tensor's own diagonals and sums.
- The leaf `1` is only on a node without labels, in `metric`.

**An output** adds one node into the array `name`. Its labels are the array's
axes: `k0` picks the entry; a label twice is a diagonal, the δ of two axes; a
label the node lacks repeats the node's value along it. So `["it,it",
"c0a0c0a0", n]` adds node n, a scalar, to every `S[i,t,i,t]`. Outputs of one
name are summed (`Sir` has two, one a k; `metric` one a pattern of δ).

**The order and the sharing.** A node comes after the ones it names. Equal
nodes are one, so a node may be in several products and outputs. Every node is
used.

**`fixed`** is 1 where no amplitude is anywhere in the node: it depends on h,
g, f_active and Γ alone, and is made once a CI vector. (`region_singles`' four
are h's and g's only, at the h that block is run with.)

**What drops out.** The sizes are not in the equations, so one file serves
every (nc, na, nv). A sum over an empty space is zero, an output with such an axis
is empty, and Γn is zero for n over the electron count, with every leaf and
product it is in.

**The grouping** is `contracted._factor` at (9, 4, 69), whatever sizes are
run: terms that share a tensor on the same labels are summed over the rest
first. No node's array at those sizes is larger than 30,000 elements unless
one of its terms has no smaller way.

## The counts

By order, the number of amplitudes in a term: 0, 1, 2. A node's order is that
of the highest term through it.

| Block | Terms | Nodes | Fixed | Products |
|---|---|---|---|---|
| `active` | 65, 3,431, 84,347 | 0, 124, 28,656 | 17,461 | 53,973 |
| `region_singles` | 3, 18, 15 | 0, 4, 15 | 4 | 19 |
| `first_order` | 69, 0, 0 | 42, 0, 0 | 42 | 31 |
| `heff` | 5, 63, 388 | 0, 4, 219 | 107 | 299 |
| `metric` | 53, 0, 0 | 30, 0, 0 | 30 | 0 |

The residual's lists have 88,037 terms, 87,821 with an active label and 216
without; `active` is the first and 22 with `f_active`. Before equal nodes were
made one, `active` had 58,550 nodes, 41,390 of them fixed (planning: 58,516
for the whole residual). The sharing saves few products an evaluation, and
more than half of the fixed arrays to keep.

The file is 2.8 MB of JSON, 457 kB packed.

## The reader

`plan::committed()` reads the file, which is compiled in; `plan::read(bytes)`
any other. A `Plan` has the five `Block`s, `Block { outputs, nodes }` as above,
with `Tensor`, `Class`, `Space` and `Label` in place of the strings. `read`
refuses a file that breaks anything "The file" says of names, spaces, labels,
order, use or `fixed`, naming the block and the node, so an executor need not
check again.

## Results

`tests/plan.rs`: the counts above, the terms' against the lists' own; the
spaces, names and labels along every node; the integrals' blocks; and 22
files with one mistake each, all refused.

`reference/plan.py --check` makes the file again (the same content) and
evaluates it in Python at seeded random h, g, `f_active`, c and amplitudes. The
largest miss, over the norm of each array (bar 1e-11):

| (nc, na, nv), α + β electrons | `active` | `region_singles` | `first_order` | `heff` | `metric` |
|---|---|---|---|---|---|
| (3, 2, 4), 1 + 1 | 2.3e-15 | 2.6e-16 | 9.7e-17 | 6.4e-16 | 7.2e-17 |
| (2, 4, 3), 2 + 2 | 3.3e-15 | 4.1e-16 | 1.1e-16 | 6.3e-16 | 1.3e-16 |
| (2, 4, 3), 3 + 3 | 6.7e-15 | 4.1e-16 | 3.4e-16 | 6.5e-16 | 3.4e-16 |
| (0, 2, 4), 1 + 1 | 3.7e-16 | 0 | 1.3e-17 | 1.5e-16 | 0 |
| (3, 2, 0), 1 + 1 | 1.4e-15 | 0 | 0 | 6.5e-16 | 1.6e-16 |
| (3, 0, 4), 0 + 0 | 6.0e-16 | 1.9e-16 | 0 | 3.8e-16 | 0 |

The check sees a mistake: with the sign of `f_active` turned `active` misses
by 1.4, and with one `t_Si` factor's t and u exchanged by 2.8e-3.

`active` is held to `contracted.Residual`, the committed terms without an
active label evaluated at `h + f_active` added; `heff` to `terms/heff.py` the
same way; `first_order` to `contracted.Residual` at order 0; `metric` to
`terms/metric.py`. `region_singles` is held in the sum it is for: with
`active`'s `ia`, the whole `ia` residual. Three electrons a spin in four
orbitals is the case that reaches Γ5.
