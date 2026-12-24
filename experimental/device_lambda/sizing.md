# Λ and B on the device: sized against 80 and 96 GB

Written by `sizing.py` from the carried step's plan, `free-breakfast --budget-only` with no card (`README.md` says how). Bytes are the plan's printed cells (two decimals, `fb_core_gpu::budget::bytes`) or products of the counts it printed; none typed in. Card: none read; each cap is the defaulted rule's, at an 80 GB card as this box's H100 PCIe (x86) reads (81559 MiB) and at a 96 GiB one.

## The verdict

**GO at 80 GB**, margin 49.29 GiB: Λ whole on the device at all 3 seeds (16.19 GiB) beside everything the step declares today, B's resident rows kept whole, is 49.29 GiB under the 80 GB card's defaulted cap (75.65 GiB); 52.00 GiB without the elastic remainder. Today's margin is 65.48 GiB. No class needs its rows alone: Srsi's and Sijrs' corners fit with the rest.

**GO at 80 GB for every resident claim at once** (#6013): today's 10.17 GiB, Λ whole 16.19 GiB, #5981's stores and partner 21.58 GiB and B in the MO basis 5.40 GiB peak at 53.33 GiB, a margin of 22.31 GiB under the 80 GB card's 75.65 GiB (37.87 GiB at 96 GB). On a card that cannot hold them all, Λ whole, every seed (3 n_aux n_mo², #5980) goes first (the fewest seconds a GiB, 0.56), and B's MO rows last (1.20 s a GiB).

Acceptance:

- L-RSB's "today" peak, 10.17 GiB, is the plan's printed device 0 `total`, 10.17 GiB, exactly: pass
- a go or no-go line at 80 GB with its margin in GiB: the verdict above, GO: pass
- lrsb: the 3 Λ's product, 16.19 GiB, is within 1% under `nevpt2_response`'s printed heap, 16.21 GiB (Λ is that `Output`'s; the rest its n_mo² arrays): pass
- decapentaene: the 3 Λ's product, 0.87 GiB, is within 1% under `nevpt2_response`'s printed heap, 896.91 MiB (Λ is that `Output`'s; the rest its n_mo² arrays): pass

## The tables

### L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT

The plan: `free-breakfast experimental/step_tolerances/carried_step.toml --budget-only`, memory budget accepted; cards: none read, a defaulted device cap none and a solver work buffer 0. 530 AOs (= orbitals), 2578 aux functions, 1 GPU; the frame 87 core, 12 active, 431 virtual; 3 seeds (`[gradient] roots` and `[nac]`), tile cap 256 MiB.

#### The tensors

| Tensor | Shape | A seed | At the step's seeds | Where it lies today |
|---|---|---|---|---|
| Λ, whole | n_aux n_mo² | 5.40 GiB | 16.19 GiB (3) | the heap, `nevpt2_response`'s `Output` |
| Λ's cv + vc corners, what the walks' drains write | 2 n_aux n_core n_virt | 1.44 GiB | 4.32 GiB (3) | the heap, inside Λ |
| Λ's cv corner alone (Λ_L symmetrized, so vc folded onto it) | n_aux n_core n_virt | 0.72 GiB | 2.16 GiB (3) | the heap |
| B in the MO basis, the walks' source | n_aux n_mo² | 5.40 GiB | one, every seed's | the pinned host end `EriManager::transform` fills |
| B_cv (and B_vc), the streamed blocks | n_aux n_core n_virt | 0.72 GiB each | one, every seed's | inside B's host end |
| A walk slot (four: two source, two bar) | `streamed_scratch` at 256 MiB | 0.12 GiB | 0.50 GiB the four; at 3 seeds a bar slot is 1/3 of one | `nevpt2_response`'s scratch on gpu0 |

#### What holds device 0 while the walks run, by tenant (the plan's cells)

| Tenant | device 0 | pinned 0 | heap |
|---|---|---|---|
| casscf | 15.17 MiB | - | 6.44 KiB |
| core_hamiltonian | 2.14 MiB | - | - |
| densities | 4.29 MiB | - | 12.86 MiB |
| df_gradient | - | - | 21.74 GiB |
| eri | 1.05 GiB | 338.64 MiB | 0 B |
| gradient | - | - | 2.88 KiB |
| guess | 2.14 MiB | - | - |
| metric | 50.71 MiB | - | - |
| nac | - | - | 4.34 KiB |
| nevpt2_response | 66.81 MiB | - | 16.21 GiB |
| one_electron_gradient | - | - | 14.30 KiB |
| orthogonalizer | 2.14 MiB | - | - |
| overlap | 2.14 MiB | - | - |
| scf | 4.29 MiB | - | 4.29 MiB |
| outputs (sum) | 1.19 GiB | 338.64 MiB | 37.97 GiB |
| scratch (packed) | 6.14 GiB | 7.79 GiB | - |
| plain sum | 11.53 GiB | 9.07 GiB | - |
| lower bound | 6.14 GiB | 7.79 GiB | - |
| blas workspace | 128.00 MiB | - | - |
| remainder | 2.71 GiB | - | - |
| **total** | **10.17 GiB** | 8.12 GiB | 37.97 GiB |

Device 0's scratch pool, packed (each step's region; packed regions overlap, so a step's is held only through its own body): packed 6.14 GiB, plain sum 11.53 GiB, lower bound 6.14 GiB (nevpt2_response).

| Step's region | Bytes |
|---|---|
| casscf | 3.33 GiB |
| core_hamiltonian | 1.07 MiB |
| df_gradient | 1.77 GiB |
| eri | 220.41 MiB |
| metric | 25.36 MiB |
| nevpt2_response | 6.14 GiB |
| orthogonalizer | 4.29 MiB |
| overlap | 1.07 MiB |
| scf | 51.44 MiB |

The remainder: eri takes 2578 of 2578 units of 1129784 bytes, 2.71 GiB. It is elastic: `eri` claims B's resident rows in what every other charge leaves under the cap, so on a card it takes the room nobody declared, and a device-resident Λ would come out of it, B's rows streaming instead.

#### The device peak, today and with Λ resident

Each with Λ's bytes added to today's whole total (the remainder's B rows kept whole), and beside it the floor: the declared charges without the elastic remainder. A card's cap is its memory less the larger of 4 GiB and 5% (`docs/memory.md`, "Caps and margins"). Margin = cap less peak; negative is past it.

| Device 0 | Peak | Floor (no B rows) | 80 GB margin | 80 GB floor margin | 96 GB margin | 96 GB floor margin |
|---|---|---|---|---|---|---|
| today | **10.17 GiB** | 7.46 GiB | 65.48 GiB | 68.19 GiB | 81.03 GiB | 83.74 GiB |
| Λ whole, every seed | 26.36 GiB | 23.65 GiB | 49.29 GiB | 52.00 GiB | 64.84 GiB | 67.55 GiB |
| Λ's cv + vc corners, every seed | 14.49 GiB | 11.78 GiB | 61.16 GiB | 63.87 GiB | 76.71 GiB | 79.42 GiB |
| Λ's cv corner alone, every seed | 12.33 GiB | 9.62 GiB | 63.32 GiB | 66.03 GiB | 78.87 GiB | 81.58 GiB |
| Λ's cv + vc corners, one seed at a time | 11.61 GiB | 8.90 GiB | 64.04 GiB | 66.75 GiB | 79.59 GiB | 82.30 GiB |

#### Every resident claim at once (#6013)

Today's whole total with each claim added in turn, the remainder's B rows kept whole. Margin = cap less peak.

| Device 0 | Adds | Peak | 80 GB margin | 96 GB margin |
|---|---|---|---|---|
| today | | 10.17 GiB | 65.48 GiB | 81.03 GiB |
| + Λ whole, every seed (3 n_aux n_mo², #5980) | 16.19 GiB | 26.36 GiB | 49.29 GiB | 64.84 GiB |
| + #5981's Γ stores and partner T^w (4 n_aux n_ao²) | 21.58 GiB | 47.94 GiB | 27.71 GiB | 43.26 GiB |
| + B in the MO basis (n_aux n_mo², #6013) | 5.40 GiB | 53.33 GiB | 22.31 GiB | 37.87 GiB |

The order a card that cannot hold every claim gives them up in, fewest seconds saved a GiB first:

| Claim | GiB | Seconds saved on x86 (by) | s / GiB | What it keeps when cut | Kept GiB |
|---|---|---|---|---|---|
| Λ whole, every seed (3 n_aux n_mo², #5980) | 16.19 GiB | 9.076 (`scatter.md`: Srsi's and Sijrs' drains, 9.341 to 0.265 s) | 0.56 | its cv + vc corners at every seed, the rows the walks' drains write | 4.32 GiB |
| #5981's Γ stores and partner T^w (4 n_aux n_ao²) | 21.58 GiB | 16.336 (#5748: the store, fit and rows up, 21.254 to 4.918 s (p)) | 0.76 | any part: a claim of aux rows, those past the grant on today's host path | - |
| B in the MO basis (n_aux n_mo², #6013) | 5.40 GiB | 6.484 (`fetch.md`: the walks' fetches and z^c's gathers, 6.688 to 0.204 s) | 1.20 | B_cv and B_vc alone, the walks' source (1.711 s); z^c's batches go up from the host end by one 2D copy (`fetch.md`: 1.059 s for its 4.801) | 1.44 GiB |

### Decapentaene π SA(2)-CAS(10,10), cc-pVDZ / cc-pVDZ-JKFIT

The plan: `free-breakfast experimental/step_redundancy/step.toml --budget-only`, memory budget accepted; cards: none read, a defaulted device cap none and a solver work buffer 0. 200 AOs (= orbitals), 976 aux functions, 1 GPU; the frame 31 core, 10 active, 159 virtual; 3 seeds (`[gradient] roots` and `[nac]`), tile cap 256 MiB.

#### The tensors

| Tensor | Shape | A seed | At the step's seeds | Where it lies today |
|---|---|---|---|---|
| Λ, whole | n_aux n_mo² | 0.29 GiB | 0.87 GiB (3) | the heap, `nevpt2_response`'s `Output` |
| Λ's cv + vc corners, what the walks' drains write | 2 n_aux n_core n_virt | 0.07 GiB | 0.22 GiB (3) | the heap, inside Λ |
| Λ's cv corner alone (Λ_L symmetrized, so vc folded onto it) | n_aux n_core n_virt | 0.04 GiB | 0.11 GiB (3) | the heap |
| B in the MO basis, the walks' source | n_aux n_mo² | 0.29 GiB | one, every seed's | the pinned host end `EriManager::transform` fills |
| B_cv (and B_vc), the streamed blocks | n_aux n_core n_virt | 0.04 GiB each | one, every seed's | inside B's host end |
| A walk slot (four: two source, two bar) | `streamed_scratch` at 256 MiB | 0.04 GiB | 0.14 GiB the four; at 3 seeds a bar slot is 1/3 of one | `nevpt2_response`'s scratch on gpu0 |

#### What holds device 0 while the walks run, by tenant (the plan's cells)

| Tenant | device 0 | pinned 0 | heap |
|---|---|---|---|
| casscf | 1.27 MiB | - | 3.17 KiB |
| core_hamiltonian | 312.50 KiB | - | - |
| densities | 625.00 KiB | - | 1.83 MiB |
| df_gradient | - | - | 1.19 GiB |
| eri | 1020.69 MiB | 257.03 MiB | 0 B |
| gradient | - | - | 1.05 KiB |
| guess | 312.50 KiB | - | - |
| metric | 7.27 MiB | - | - |
| nac | - | - | 1.59 KiB |
| nevpt2_response | 5.11 MiB | - | 896.91 MiB |
| one_electron_gradient | - | - | 5.16 KiB |
| orthogonalizer | 312.50 KiB | - | - |
| overlap | 312.50 KiB | - | - |
| scf | 626.56 KiB | - | 626.56 KiB |
| outputs (sum) | 1.01 GiB | 257.03 MiB | 2.06 GiB |
| scratch (packed) | 1.94 GiB | 977.63 MiB | - |
| plain sum | 2.81 GiB | 1.14 GiB | - |
| lower bound | 1.94 GiB | 977.63 MiB | - |
| blas workspace | 128.00 MiB | - | - |
| remainder | 151.13 MiB | - | - |
| **total** | **3.23 GiB** | 1.21 GiB | 2.06 GiB |

Device 0's scratch pool, packed (each step's region; packed regions overlap, so a step's is held only through its own body): packed 1.94 GiB, plain sum 2.81 GiB, lower bound 1.94 GiB (nevpt2_response).

| Step's region | Bytes |
|---|---|
| casscf | 419.77 MiB |
| core_hamiltonian | 157.25 KiB |
| df_gradient | 361.99 MiB |
| eri | 90.89 MiB |
| metric | 3.64 MiB |
| nevpt2_response | 1.94 GiB |
| orthogonalizer | 626.75 KiB |
| overlap | 157.25 KiB |
| scf | 7.32 MiB |

The remainder: eri takes 976 of 976 units of 162368 bytes, 151.13 MiB. It is elastic: `eri` claims B's resident rows in what every other charge leaves under the cap, so on a card it takes the room nobody declared, and a device-resident Λ would come out of it, B's rows streaming instead.

#### The device peak, today and with Λ resident

Each with Λ's bytes added to today's whole total (the remainder's B rows kept whole), and beside it the floor: the declared charges without the elastic remainder. A card's cap is its memory less the larger of 4 GiB and 5% (`docs/memory.md`, "Caps and margins"). Margin = cap less peak; negative is past it.

| Device 0 | Peak | Floor (no B rows) | 80 GB margin | 80 GB floor margin | 96 GB margin | 96 GB floor margin |
|---|---|---|---|---|---|---|
| today | **3.23 GiB** | 3.08 GiB | 72.42 GiB | 72.57 GiB | 87.97 GiB | 88.12 GiB |
| Λ whole, every seed | 4.10 GiB | 3.96 GiB | 71.54 GiB | 71.69 GiB | 87.10 GiB | 87.24 GiB |
| Λ's cv + vc corners, every seed | 3.45 GiB | 3.30 GiB | 72.20 GiB | 72.35 GiB | 87.75 GiB | 87.90 GiB |
| Λ's cv corner alone, every seed | 3.34 GiB | 3.19 GiB | 72.31 GiB | 72.46 GiB | 87.86 GiB | 88.01 GiB |
| Λ's cv + vc corners, one seed at a time | 3.30 GiB | 3.15 GiB | 72.35 GiB | 72.49 GiB | 87.90 GiB | 88.05 GiB |

#### Every resident claim at once (#6013)

Today's whole total with each claim added in turn, the remainder's B rows kept whole. Margin = cap less peak.

| Device 0 | Adds | Peak | 80 GB margin | 96 GB margin |
|---|---|---|---|---|
| today | | 3.23 GiB | 72.42 GiB | 87.97 GiB |
| + Λ whole, every seed (3 n_aux n_mo², #5980) | 0.87 GiB | 4.10 GiB | 71.54 GiB | 87.10 GiB |
| + #5981's Γ stores and partner T^w (4 n_aux n_ao²) | 1.16 GiB | 5.27 GiB | 70.38 GiB | 85.93 GiB |
| + B in the MO basis (n_aux n_mo², #6013) | 0.29 GiB | 5.56 GiB | 70.09 GiB | 85.64 GiB |
