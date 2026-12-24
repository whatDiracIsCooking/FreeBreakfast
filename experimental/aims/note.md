# The crude mode's equations

What `experimental/aims` adds to the working equations of
[`experimental/dynamics/note.md`](../dynamics/note.md), which stays its
milestones' record and is cited here as "toy §n". Its notation holds
throughout, with one mass `m_k` a coordinate. Sections are numbered in the
order they were added, each naming its issue; the literature is at the end.
Atomic units.

## 1. Pair elements from each TBF's own linear expansion (#6206)

`src/crude.rs`. It takes the place of toy §3's `S`, `H` and `Ṡ`; the TBFs'
motion (toy §4) does not change.

**The electronic function.** TBF i's is its adiabatic state frozen at its own
centre, not the adiabatic state at each nuclear point as in toy §1:

```
Ψ(r, t) = Σ_j c_j(t) χ_j(r; t) φ_{I_j}(R_j(t))
```

These are crude adiabatic functions whose reference point moves with the TBF.
Nothing of r is left in them, so `∇²` acts on `χ_j` alone: no derivative
coupling and no second-derivative coupling comes from the kinetic operator,
and none is dropped. In exchange `φ_{I_j}(R_j)` is no eigenfunction of
`Ĥ_el(r)` away from `R_j`, and two centres' states are not orthogonal. Both
are read from the N x N state overlap of the pair,

```
O_KL = ⟨φ_K(R_i)|φ_L(R_j)⟩
```

with the bra's convention on its rows and the ket's on its columns: a
backend's raw overlap `⟨φ_K(R_i)|φ_L(R_j)⟩` is multiplied by TBF i's sign of K
and TBF j's sign of L. The two conventions need not be related.

**Overlap.**

```
S_ij = O_{I_i I_j} S^χ_ij
```

`O` is the identity at `i = j`, so `S_ii = 1`. `S` is not block diagonal by state.

**One row of the Hamiltonian.** At its centre TBF i knows, on its own states,
the matrix element of `Ĥ_el(r)` between its state I and each K. At `R_i` it is
`δ_KI E_I`. Its gradient, the states being held at `R_i`, is by
Hellmann–Feynman `⟨φ_I|∇Ĥ_el|φ_K⟩ = ∇E_I` for `K = I` and
`(E_K − E_I) d_IK` otherwise. (Differentiate `⟨φ_I|Ĥ_el|φ_K⟩ = 0`:
`⟨∇φ_I|φ_K⟩ E_K + ⟨φ_I|∇Ĥ_el|φ_K⟩ + E_I d_IK = 0`, and
`⟨∇φ_I|φ_K⟩ = d_KI = −d_IK`.) To first order in `r − R_i`:

```
row_i,K(r) = δ_{K I_i} [ E_{I_i} + (r − R_i)·∇E_{I_i} ]
           + (1 − δ_{K I_i}) (r − R_i)·(E_K − E_{I_i}) d_{I_i K}          (all at R_i)
```

`(E_K − E_I) d_IK` is finite where `d` is not: it is the numerator of `d`. Only
the TBF's own gradient enters, no other state's, and these are the
quantities a TBF of mode `Vector` already stores.

**The potential.** With the identity over the N states put beside either
state,

```
⟨φ_{I_i}(R_i)|Ĥ_el(r)|φ_{I_j}(R_j)⟩ = Σ_K ⟨φ_{I_i}(R_i)|Ĥ_el(r)|φ_K(R_i)⟩ O_{K I_j}  ≈  Σ_K row_i,K(r) O_{K I_j}
                                    = Σ_K O_{I_i K} ⟨φ_K(R_j)|Ĥ_el(r)|φ_{I_j}(R_j)⟩  ≈  Σ_K O_{I_i K} row_j,K(r)
```

Each is one centre's expansion. **Choice:** their mean, which makes `H`
Hermitian:

```
V_ij = ½ [ Σ_K ⟨χ_i|row_i,K|χ_j⟩ O_{K I_j} + Σ_K O_{I_i K} ⟨χ_i|row_j,K|χ_j⟩ ]
H_ij = O_{I_i I_j} T_ij + V_ij
```

The nuclear integral of a linear function is its value at the complex centre
of `χ_i* χ_j` (toy §2), `⟨χ_i|(r − R)_k|χ_j⟩ = S^χ_ij (z_k − R_k)` for either
centre `R`. No centroid is evaluated. Swapping i and j transposes `O`,
conjugates `z` and `S^χ`, and exchanges the two terms, so `H_ji = H_ij*`.

*Diagonal:* `z = R_i` and `O = 1`, so `V_ii = E_{I_i}(R_i)` and
`H_ii = T_ii + E_{I_i}(R_i)`, as in every other mode.

**What is approximate.** Two things: the second and higher orders of
`Ĥ_el(r)` in `r − R`, and the states beyond the N. A model whose diabatic `W`
is linear in r and N x N has neither, so there `S` and `H` are the exact
integrals, whatever the separation: `crude.rs`'s test measures 2e-15 of the
largest term, and 1.8 with the `d` terms left out. In a molecule a state L
beyond the N is missed in `Σ_K row_i,K O_{K I_j}` by
`(r − R_i)·(E_L − E_I) d_IL O_{L I_j}`, second order as `O_{L I_j}` is itself
first order in `R_i − R_j`.

**The time derivative.** The ket's electronic function moves with its centre:

```
Ṡ_ij = O_{I_i I_j} ⟨χ_i|∂_t χ_j⟩ + S^χ_ij ⟨φ_{I_i}(R_i)|∂_t φ_{I_j}(R_j)⟩
⟨φ_{I_i}(R_i)|∂_t φ_{I_j}(R_j)⟩ = Σ_K O_{I_i K} τ⁽ʲ⁾_{K I_j},        τ⁽ʲ⁾_{K J} = d_KJ(R_j)·Ṙ_j
```

The ket stores `d_{I_j K} = −d_{K I_j}`, so the sum is
`−Σ_{K ≠ I_j} O_{I_i K} d_{I_j K}·Ṙ_j`. Here `d` itself enters, not its
numerator, so `Ṡ` grows as the inverse gap at a TBF's centre; no element
has it at a centroid. On the diagonal the sum is zero.

**The norm.** `dO_KL/dt = Σ_M O_KM τ⁽ʲ⁾_ML + Σ_M τ⁽ⁱ⁾_MK O_ML`, and
`(Ṡ†)_ij = Ṡ_ji*` supplies the second sum and `⟨∂_t χ_i|χ_j⟩`, so
`dS/dt = Ṡ + Ṡ†` and the exact flow keeps `c†Sc` (toy §3). With N states of a
larger space each sum misses what `∂_t φ_J` has outside the other centre's N,
and the equality holds only up to that.

**Signs.** Flipping state K in TBF i flips row K of `O` and `d_{I_i K}`: for
`K ≠ I_i` they meet only as a product. Flipping `I_i` flips every term once.
So an element changes by its two TBFs' own states' signs and nothing else,
which `c` absorbs, and a geometric phase needs no
convention: it is in the overlaps.

### Beside the other modes

- **The toy's hybrid mode** (toy §10) is this at zeroth order: with `z` put
  at each centre in turn the rows leave `E` alone,
  `V_ij = ½ O_{I_i I_j} (E_{I_i} + E_{I_j}) S^χ_ij`. It drops both the
  gradients and the `d` terms.
- **Mode `Vector`** (toy §3, §5, §6) has the same Ψ only for a complete basis. Its
  states follow r, its `S` is block diagonal, and its coupling is
  `−d_IJ(R_c)·∇/m` at the centroid; here the coupling is the d terms and `O`.

### Where the form is from

- **Moving crude adiabatic states.** Joubert-Doriol, Sivasubramanium,
  Ryabinkin and Izmaylov (2017) propose adiabatic states depending on the
  Gaussians' centres for on-the-fly dynamics, and Joubert-Doriol and Izmaylov (2018)
  develop them variationally. The 2018 paper computes the Hamiltonian
  between two centres exactly, from the electron-nuclear integrals of the two
  centres' transition density, and names Taylor expansions about the centres
  as an uncontrolled approximation. This section is that expansion, and
  propagates neither centres nor states variationally.
- **The bra-ket averaged Taylor expansion (BAT).** Makhov, Glover, Martínez
  and Shalashilin (2014) average the first-order expansions of `E_I(r)` about
  the two TBFs' centres, to spare the centroid's evaluation. There the states
  are the global adiabatic ones: the expansion is of one surface, and the
  coupling is `d_IJ` taken at zeroth order with `∇` on the Gaussian.
- **The two together.** Fernandez-Alberti, Makhov, Tretiak and Shalashilin
  (2016) use each Gaussian's own states at its centre (their time-dependent
  diabatic basis) with BAT, on Ehrenfest trajectories. `S` and `Ṡ` above are
  theirs (their eqs 13 and 17 to 20). Their final potential element (eq 16)
  keeps `½ O_IJ [E_I(R_i) + E_J(R_j) + (r − R_i)·∇E_I + (r − R_j)·∇E_J]` and no
  term in `(E_K − E_I) d_IK`.
- **What differs here:** the `d` terms of the rows, which make the element
  exact for a linear `W`, and adiabatic trajectories, one state a TBF. We
  know of no paper that writes the element of this section in this form.

## Literature

- D. V. Makhov, W. J. Glover, T. J. Martínez and D. V. Shalashilin, "Ab
  initio multiple cloning algorithm for quantum nonadiabatic molecular
  dynamics", J. Chem. Phys. 141, 054110 (2014).
- S. Fernandez-Alberti, D. V. Makhov, S. Tretiak and D. V. Shalashilin,
  "Non-adiabatic excited state molecular dynamics of phenylene ethynylene
  dendrimer using a multiconfigurational Ehrenfest approach", Phys. Chem.
  Chem. Phys. 18, 10028 (2016).
- L. Joubert-Doriol, J. Sivasubramanium, I. G. Ryabinkin and A. F. Izmaylov,
  "Topologically correct quantum nonadiabatic formalism for on-the-fly
  dynamics", J. Phys. Chem. Lett. 8, 452 (2017).
- L. Joubert-Doriol and A. F. Izmaylov, "Variational nonadiabatic dynamics in
  the moving crude adiabatic representation: Further merging of nuclear
  dynamics and electronic structure", J. Chem. Phys. 148, 114102 (2018).
