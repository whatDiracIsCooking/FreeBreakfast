# equations — closed-shell CCSD, T1-dressed and density-fitted

What `src/dense.rs` evaluates (#5733) and every PNO-basis module is checked
against. Orbitals are orthonormal and otherwise arbitrary: i, j, k, l
valence occupied, a, b, c, d virtual, and no Fock block is assumed
diagonal. The frozen core enters through the SCF's Fock matrix alone.

Amplitudes are spin-adapted closed-shell ones: `T₁ = Σ t_i^a E_ai`,
`T₂ = ½ Σ t_ij^ab E_ai E_bj`, `t_ij^ab = t_ji^ba`, with a on i and b on j.

    u_ij^ab = 2 t_ij^ab − t_ij^ba
    (pq|rs) = Σ_K B^K_pq B^K_rs,   B^K_pq = Σ_L (L⁻¹)_KL (L|pq),   V = L Lᵀ
    L_pqrs  = 2 (pq|rs) − (ps|rq)

## The dressing

`e^{−T₁} H e^{T₁}` is a Hamiltonian of the same form whose integrals carry
the singles. Its creation operators mix as `a†_a → a†_a − Σ_i t_i^a a†_i`
and its annihilation operators as `a_i → a_i + Σ_a t_i^a a_a`; the others
do not change. In a dressed quantity the **first** index of each orbital
pair is the creation operator's, the second the annihilation operator's:
with `X = 1 − t₁` (its `[a, i]` element `−t_i^a`) and `Y = 1 + t₁ᵀ` (its
`[i, a]` element `t_i^a`), `B̃ = X B Yᵀ`. In blocks:

    B̃_kc = B_kc
    B̃_ki = B_ki + Σ_c t_i^c B_kc
    B̃_ac = B_ac − Σ_k t_k^a B_kc
    B̃_ai = B_ai + Σ_c B_ac t_i^c − Σ_k t_k^a B̃_ki

The Fock matrix first takes the mean field of the singles, then the same
transformation:

    F'_pq = F_pq + Σ_kc t_k^c [2 (pq|kc) − (pc|kq)],     F̃ = X F' Yᵀ

(from `F̃_pq = h̃_pq + Σ_k [2 (pq|kk)~ − (pk|kq)~]`: only the ket pair's
second k, dressed as `k + Σ_c t_k^c c`, adds to the bare sum; the core
orbitals have no singles). Neither B̃ nor F̃ is symmetric. In code, the
Coulomb part is one vector over the fitting functions,
`J^K = Σ_kc B^K_kc t_k^c`, and the exchange part goes through
`W^K_pk = Σ_c B^K_pc t_k^c`.

With a tilde for a dressed integral, `(kc|ld)` needs none.

## The doubles residual

It has the form of CCD's with dressed integrals. `P` adds the same
expression with (a, i) and (b, j) exchanged. `R_ij^ab = fock + ladder +
ring`, zero at the solution.

**`fock`** (`dense::fock_term`):

    (ai|bj)~ + P[ Σ_c t_ij^ac A_bc − Σ_k t_ik^ab G_kj ]
             + Σ_kl t_kl^ab W_kl,ij

    A_bc    = F̃_bc − Σ_dkl u_kl^bd (ld|kc)
    G_kj    = F̃_kj + Σ_cdl u_lj^cd (kd|lc)
    W_kl,ij = (ki|lj)~ + Σ_cd t_ij^cd (kc|ld)

**`ladder`** (`dense::ladder_term`):

    Σ_cd t_ij^cd (ac|bd)~

**`ring`** (`dense::ring_term`):

    P[ −½ Σ_kc t_kj^bc C_ai,kc − Σ_kc t_ki^bc C_aj,kc
       + ½ Σ_kc u_jk^bc D_ai,kc ]

    C_ai,kc = (ki|ac)~ − ½ Σ_dl t_li^ad (kd|lc)
    D_ai,kc = 2 (ai|kc)~ − (ac|ki)~ + ½ Σ_dl u_il^ad L_ldkc

`A` and `G` hold the T2-dependent parts of the one-index terms, so `fock`
is everything contracted over one orbital or over two occupied ones,
`ladder` over two virtual ones, `ring` over one of each. Each is covariant
on its own.

## The singles residual

**`r1`** (`dense::singles_residual`):

    R_i^a = F̃_ai + Σ_kc u_ik^ac F̃_kc
          + Σ_kcd u_ki^cd (ad|kc)~ − Σ_klc u_kl^ac (ki|lc)~

Both three-index terms go through `M^K_di = Σ_kc B^K_kc u_ki^cd`:
`+Σ_Kd B̃^K_ad M^K_di` and `−Σ_Kk M^K_ak B̃^K_ki`.

## The energy

    E = Σ_ijab (t_ij^ab + t_i^a t_j^b) [2 (ia|jb) − (ib|ja)] + 2 Σ_ia F_ia t_i^a

with undressed integrals. The last term is zero over the SCF's orbitals.

## In the PNO spaces

A sum over a virtual index of an amplitude `t_kl` runs over PNO(kl), where
the amplitude lives. The two-electron integrals of the T2-dependent parts
of A, G, C and D are all exchange integrals `(kc|ld)` of a **pair**, so
each is taken in that pair's own PNOs, the space built to hold it, and
carried by the PNO–PNO overlaps; `notes/r2_fock.md` and `notes/r2_ring.md`
say which space each index is in. The oracle has complete spaces, where no
choice matters.

## The solver

Jacobi over the Fock diagonals, `t_i^a −= R_i^a / (F_aa − F_ii)` and
`t_ij^ab −= R_ij^ab / (F_aa + F_bb − F_ii − F_jj)`, extrapolated by mp2's
DIIS over the last 8 updates. Off-diagonal Fock elements are in the
residual through `A` and `G`, so in LMOs the same iteration converges to
the same energy, in a few more steps.

## Results

| Molecule | Orbitals | \|E − golden\| (Eh) | Iterations |
|---|---|---|---|
| h2o | canonical / LMOs | 6.7e-10 / 6.9e-10 | 14 / 19 |
| h2o_dimer | canonical / LMOs | 7.1e-11 / 6.7e-11 | 19 / 23 |
| butane | canonical / LMOs | 8.7e-11 / 7.8e-11 | 17 / 20 |

At the goldens' amplitudes the largest residual element is 3.3e-9 for
both waters, the generator's own figure. The rotated terms agree to
3e-15 relative.
