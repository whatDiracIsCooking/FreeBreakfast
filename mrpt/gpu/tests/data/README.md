# The reference data

Reference data `fb-mrpt`'s tests read and no case of `fb-mcscf` does, never
hand-edited. A row here names a file's generator and its command, run from
the checkout root. What both crates' cases read is `fb-mcscf`'s, under
`mcscf/gpu/tests/data/`, whose README has its rows: a path here that names
no directory of this one (`caspt2/`, `nevpt2_hessian/`, `nevpt2_cubic/`,
`nevpt2_cubic_point/`, `nevpt2_points/`, `dw_qd_nevpt2/`, a `casscf_*` or
`scf*` file) is there.

| Data | Read by | Written by |
|---|---|---|
| `nevpt2_hessian_tangents_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_hessian_tangents_device.rs`: the five-point difference of f's core–core and virtual–virtual off-diagonal pairs along two coordinates' t_x of random (h^x, τ^x, W^x, λ^x) at `fb_mcscf::testing::water`'s canonical point, and f's blocks there with t_x's projections on fixed random weights, its guard | `mrpt/gpu/tests/device/nevpt2_hessian_tangents_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_hessian_tangents_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_reference_point_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_reference_point_device.rs`: the five-point difference of f's core–core and virtual–virtual off-diagonal pairs along each of `nh3_cs_sto3g`'s symmetry-adapted coordinates' physical t at its reference point, in `common::reference_point`'s gauge, and f's blocks there with t's projections on fixed random weights, its guard | `mrpt/gpu/tests/device/nevpt2_reference_point_device.rs`'s `writes_the_difference_references`: `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_reference_point_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_hessian_product_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_hessian_product_device.rs`: under `sphere`, `sc_hessian_product`'s three directions (ḣ, Ḃ, ċ) with a share of ċ along c: the five-point difference at h = 2⁻¹⁴ of F's c-gradient P(ĉ) y(ĉ) / |c|, y that of `sc_adjoint` plus `zc::adjoint` at ĉ = c / |c|, and last the seven-point second difference at 2⁻¹⁰ of F = E_corr + Φ at ĉ, with the class energies and Φ its guard; under `sc`, the five-point difference at h = 2⁻¹⁴ of `sc_adjoint` plus `zc::adjoint`'s (E_corr + Φ at fixed multipliers z seeded on the host) h̄ and y whole, Λ at 256 elements seeded on the host, Λ against a fixed random weight, and X = 2 h h̄ + 2 B Λ and A = X − Xᵀ whole, formed on the host, along four random directions, two (ḣ, Ḃ, 0), one (0, 0, u) and one (ḣ, Ḃ, u), ḣ, Ḃ and u of unit norm, u a singlet orthogonal to the root (the raw functional, c + s u unnormalized), at `fb_mcscf::testing::water`'s mixed point (no canonicalization; h and B carried to the mixed C on the host, the root's sign fixed on the host); and the eight SC class energies with the base adjoint's contractions on fixed weights, its guard | `mrpt/gpu/tests/device/nevpt2_hessian_product_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_hessian_product_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_sc_adjoint_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_sc_adjoint_device.rs`: the five-point difference at h = 3.90625e-6 along two random directions moving every `EnergyInputs` field and B of the SC correlation energy (`class_energies`' sum) on `nevpt2/`'s N₂ cc-pVDZ CAS(8,8), CAS(4,4) and DF-CASSCF CAS(4,4) with its lowest core orbital frozen, the two CAS(4,4) with their core and virtual orbitals mixed by a fixed random rotation; of each of SC's Sijrs, Sijr, Srsi, Srs and Sij class energies on CAS(4,4) and CAS(8,8), and of Sr, Si and Sir on CAS(8,8); of Srs and Sij on CAS(4,4) with dm1 scaled to two active electrons and two active holes; and each energy there, its guard | `mrpt/gpu/tests/device/nevpt2_sc_adjoint_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_sc_adjoint_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_adjoint_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_adjoint_device.rs`: the five-point difference at h = 3.90625e-6 along two random directions of L = Σ_MN W̄_MN C_MN, C SC-QD's couplings (`sc_effective_hamiltonian`) and W̄ a fixed random non-symmetric n × n, moving every shared field, every state's own RDMs, every ordered pair's transition dm1, dm2 and dm3 and B, on `qd_nevpt2/`'s `h6_631g_sa2` and `h8_ring_sto3g_sa3_polished` with their core and virtual orbitals mixed by a fixed random rotation and B and the `h1e_v` displaced by a fixed random 1e-2 off the symmetric point; and L there, its guard. Under `pc/` (the round-off cut) and `pc_floored/` (a floor of 2e-3): the same for PC-QD's couplings (`pc_effective_hamiltonian`) at the same points, every RDM the signed CI's (`fb_ci::rdm`'s), along each direction's shared fields and B with the RDMs held and then along each root's normalized CI vector moved alone, orthogonal to every root; and L and every state's dropped counts, its guard | `mrpt/gpu/tests/device/nevpt2_qd_adjoint_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_adjoint_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_hvp_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_hvp_device.rs`: at two W over `qd_nevpt2/`'s `h6_631g_sa2` (a projector u uᵀ, u a fixed random unit vector, and a fixed random symmetric W), the five-point difference at h = 3.90625e-6 along each of two random directions d_a of ⟨bars, d_b⟩, the bars `sc_effective_hamiltonian_adjoint`'s of L = Σ_MN W_MN C_MN, each direction moving every shared field, every state's own RDMs, every ordered pair's transition dm1, dm2 and dm3 and B; at the point `nevpt2_qd_adjoint_device_fd.json` takes (its core and virtual orbitals mixed by a fixed random rotation, B and the `h1e_v` displaced by a fixed random 1e-2), every input host-seeded; and L there, its guard | `mrpt/gpu/tests/device/nevpt2_qd_hvp_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_hvp_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_pc_qd_hvp_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_pc_qd_hvp_device.rs`: at two W over `qd_nevpt2/`'s `h6_631g_sa2` (a projector u uᵀ, u a fixed random unit vector, and a fixed random symmetric W), at `[hessian] pc_floor`'s default 1e-10, the five-point difference at h = 2.5e-6 along each of two random directions d_a of ⟨bars, d_b⟩, the bars `pc_effective_hamiltonian_adjoint`'s of L = Σ_MN W_MN C_MN, each direction moving every input but the states' own dm1, dm2 and dm3; at the point `nevpt2_qd_hvp_device_fd.json` takes, every input host-seeded; and L there, its guard (#3357) | `mrpt/gpu/tests/device/nevpt2_pc_qd_hvp_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_pc_qd_hvp_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_pc_qd_second_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_pc_qd_second_device.rs`: over `qd_nevpt2/`'s `h8_ring_sto3g_sa3_polished` (three roots) at a seeded symmetric W (seed 52321) and the floor 2e-3, the five-point difference at h = 2⁻¹⁸ of `qd_hvp::pc_effective_hamiltonian_hvp`'s bars, the handed transition bars and Λ at x + s ẋ + s²/2 ẍ along ẋ + s ẍ, contracted with the random direction of seed 52320, ẋ and ẍ the random directions of seeds 54931 and 54932 moving every input, every pair's RDM fields scaled by 2⁻⁶, every ket's dropped counts constant over the stencils; and the sum of the base walks' class energies and the contracted first tangent at the point, their guard | `mrpt/gpu/tests/device/nevpt2_pc_qd_second_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_pc_qd_second_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_pc_couplings_hvp_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_pc_couplings_hvp_device.rs`: over `qd_nevpt2/`'s `h6_631g_sa2` at a fixed random non-symmetric W̄ (seed 41163), per ket, both orders of the pair and each class with a solve, at 1e-10, the five-point difference at h = 2.5e-6 along two random directions (seed 41160) of `pc_adjoint::class_couplings_walk`'s bars with its bra, contracted with a fixed random unit weight, each direction moving every input but the states' own dm1, dm2 and dm3; and the class energy and the contraction there, its guard (#4116) | `mrpt/gpu/tests/device/nevpt2_pc_couplings_hvp_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_pc_couplings_hvp_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_pc_couplings_second_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_pc_couplings_second_device.rs`: over `qd_nevpt2/`'s `h8_ring_sto3g_sa3_polished` (three roots, two bras a ket) at a seeded symmetric W̄ (seed 54933), per ket at the floor 1e-10 for Sijr, Srsi and Srs and at 2e-3 for every class with a solve, the five-point difference at h = 2⁻¹⁸ of `pc_hvp::class_couplings_hvp_at`'s bars at x + s ẋ + s²/2 ẍ along ẋ + s ẍ, the kept span's rotation taken, contracted with a fixed random unit weight (seed 54930), ẋ and ẍ the random directions of seeds 54931 and 54932 moving every input, every pair's RDM fields scaled by 2⁻⁶; and the class energy and the contracted first tangent at the point, their guard | `mrpt/gpu/tests/device/nevpt2_pc_couplings_second_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_pc_couplings_second_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_pc_adjoint_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_pc_adjoint_device.rs`: the five-point difference at h = 5e-6 of each of PC's Sijrs, Sijr, Srsi, Srs and Sij class energies along two random directions moving every `EnergyInputs` field and B, on `nevpt2/`'s N₂ cc-pVDZ CAS(4,4) from the CASCI's and the CASSCF's orbitals, and each energy and its dropped count there, its guard; of the PC correlation energy (`class_energies`' sum) along two curves, the RDMs on an active rotation and the rest of the fields and B raw, on CAS(4,4) from the CASCI's orbitals, CAS(4,4) from the CASSCF's with its lowest core orbital frozen, and CAS(8,8) at a conditioning floor of 3.5e-3, and the total and every class's dropped count there, its guard; every count constant over the stencil | `mrpt/gpu/tests/device/nevpt2_pc_adjoint_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_pc_adjoint_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_adjoint_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_adjoint_device.rs`: the five-point difference at h = 3.90625e-6 of `sc_energy`, the SC correlation energy as E(h, B, c), along two random directions each moving h_MO and every B_L by symmetric directions over every orbital and the CI vector by a random one, on `casscf_fock.json`'s water CAS(4,4) with its correlated core and virtuals mixed by fixed rotations, all-electron and with the lowest core orbital frozen (`energy/frozen0`, `energy/frozen1`); the same along C → C (1 + θ) for one random θ over every orbital pair, h_MO and B_MO rebuilt on the host from the moved C and the manager's B, the CI vector held (`orbitals/frozen0`, `orbitals/frozen1`); and the eight class energies there, their guard | `mrpt/gpu/tests/device/nevpt2_adjoint_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_adjoint_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_pc_cubic_product_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_pc_cubic_product_device.rs`: `nevpt2_sc_cubic_product_device_fd.json`'s quantities at its point with the core and virtual orbital energies 2 hartree further from the active ones (`SPREAD`), its lines and multipliers, with PC's product, `pc_hessian_product` at the raised floor 1e-3 (a real mode of Srs and of Sij and two of Sir dropped), in its place, every class's dropped count the point's at every rung | `mrpt/gpu/tests/device/nevpt2_pc_cubic_product_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_pc_cubic_product_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_sc_cubic_product_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_sc_cubic_product_device.rs`: per line (seeds 52331 and 52332; (ḣ, Ḃ, {ċ_r}) and (0, 0, {ċ_r}), ḣ and Ḃ `nevpt2_sc_cubic_product_device`'s whole line's, each ċ_r a unit singlet plus 0.3 of the other root, raw), the five-point difference at h = 2⁻¹⁰ of the raw first tangent's ḣ̄, Λ̇, ẏ, Ẋ and Ȧ, whole, along the line at the inputs moved by s along it straight (E\[W\]'s by `qd_adjoint_tangent`, Φ^SA's by the odd stencil over `zc::adjoint`, Ẋ and Ȧ by `source_tangent`); the nine-point third difference of E\[W\] + Φ^SA along the straight line at h₃ = 2⁻⁷ and at 2h₃; and E\[W\] and Φ^SA at the point, their guard; at `nevpt2_sc_cubic_product_device`'s point and z with a second orthonormal seeded singlet root, weights (0.6, 0.4) and a seeded symmetric W (seed 5273), tr W ≠ 0 | `mrpt/gpu/tests/device/nevpt2_qd_sc_cubic_product_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_sc_cubic_product_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_sc_cubic_product_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_sc_cubic_product_device.rs`: per line (seeds 52231 and 52232; (ḣ, Ḃ, ċ) and (0, 0, ċ), ḣ and Ḃ symmetric and of unit norm, ċ a unit singlet orthogonal to the root plus 0.3 c), the five-point difference at h = 2⁻¹⁰ of `sc_hessian_product`'s ḣ̄, Λ̇, ẏ, Ẋ and Ȧ, whole, along the line at the inputs moved by s along it, taken at ĉ = (c + s ċ) / λ along (ḣ, Ḃ, ċ / λ) with ẏ over λ, λ = |c + s ċ|; the nine-point third difference of E_corr + Φ at (h + s ḣ, B + s Ḃ, ĉ(s)) at h₃ = 2⁻⁷ and at 2h₃; and E_corr and Φ at the point, their guard; at a seeded point off stationarity (`COUNTS`, all-electron, CAS(4,4) of four electrons, h with a diagonal of orbital energies under noise of 0.05, B of order 0.1, the root a seeded unit singlet) and fixed multipliers z (seed 5253) | `mrpt/gpu/tests/device/nevpt2_sc_cubic_product_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_sc_cubic_product_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_sc_hvp_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_sc_hvp_device.rs`: the five-point difference of SC's class bars (`class_energy_adjoint`'s, every field and Λ) contracted with a fixed random unit weight (seed 3345), along two random directions moving every `EnergyInputs` field and B, and Sijrs's also along the first's orbital energies alone and its B alone: of Sijrs, Sijr, Srsi, Srs and Sij at h = 2⁻¹⁰ and of Sr and Sir at h / 256 on `nevpt2/`'s N₂ cc-pVDZ DF-CASSCF CAS(4,4), all-electron, its core and virtual orbitals mixed by `nevpt2_sc_adjoint_device.rs`'s fixed rotations; of Sr, Si and Sir at h / 16 on the DF-RHF CAS(8,8), mixed the same way; of Srs and Sij at h on CAS(4,4) with dm1 scaled to two active electrons and two active holes; and the class energy and the contraction there, its guard; and the nine-point second difference at 2h of the eight class energies' sum along each of the two directions on the mixed CAS(8,8), halved, with that sum there its guard (`cas88_mixed/walk`) | `mrpt/gpu/tests/device/nevpt2_sc_hvp_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_sc_hvp_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_sc_hvp_empty_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_sc_hvp_empty_device.rs`: the nine-point second difference at k = 2⁻⁸, halved, of SC's Si class energy along `nevpt2_sc_hvp_device.rs`'s first random direction (seed 33451) on `nevpt2/`'s N₂ cc-pVDZ DF-CASSCF CAS(4,4), all-electron, its core and virtual orbitals mixed by `nevpt2_sc_adjoint_device.rs`'s fixed rotations, where every Si perturber is empty; and the eight class energies' sum there, its guard (`cas44_casscf_mixed/Si`) | `mrpt/gpu/tests/device/nevpt2_sc_hvp_empty_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_sc_hvp_empty_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_sc_second_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_sc_second_device.rs`: per class (Sijrs, Sijr, Srsi, Srs and Sij on `nevpt2/`'s N₂ cc-pVDZ DF-CASSCF CAS(4,4), all-electron, its core and virtual orbitals mixed by `nevpt2_sc_adjoint_device.rs`'s fixed rotations; Sr, Si and Sir on its DF-RHF CAS(8,8), mixed the same way; Srs and Sij also on CAS(4,4) with dm1 scaled to two active electrons and two active holes), the five-point difference at h = 2⁻¹² of `sc_hvp`'s product at x + s ẋ + s²/2 ẍ along ẋ + s ẍ, contracted with a fixed random unit weight (seed 5203), ẋ and ẍ the random directions of seeds 52031 and 52032 moving every `EnergyInputs` field and B (`tangent`); the nine-point third difference of the class energy along ẋ at each class's step h₃ (2⁻⁹, Srs at two active electrons 2⁻⁶) and at 2h₃ (`third`); and the class energy and the contracted product at the point, their guard | `mrpt/gpu/tests/device/nevpt2_sc_second_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_sc_second_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_pc_second_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_pc_second_device.rs`: per class (Sijr, Srsi, Srs and Sij on `nevpt2/`'s N₂ cc-pVDZ DF-CASSCF CAS(4,4), all-electron, its core and virtual orbitals mixed by `nevpt2_sc_adjoint_device.rs`'s fixed rotations, no mode dropped), the five-point difference at h = 2⁻²⁰ of `pc_hvp`'s product at x + s ẋ + s²/2 ẍ along ẋ + s ẍ, the kept span's rotation off, contracted with a fixed random unit weight (seed 5212), ẋ and ẍ the random directions of seeds 52121 and 52122 moving every `EnergyInputs` field and B (`tangent`); the nine-point third difference of the class energy along ẋ with its RDM fields scaled by 2⁻⁶, at each class's step h₃ (Sijr and Srsi 2⁻⁶, Srs 2⁻¹⁰, Sij 2⁻¹¹) and at 2h₃ (`third`); for Sir, Sr and Si, which drop their null modes, the same five-point difference with the kept span's rotation taken along ẋ and ẍ with their RDM fields zero (`tangent`); and the class energy and the contracted product at the point, their guard | `mrpt/gpu/tests/device/nevpt2_pc_second_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_pc_second_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_pc_second_span_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_pc_second_span_device.rs`: per class with a solve on `nevpt2_pc_hvp_walk_device.rs`'s point (N₂ cc-pVDZ DF-CASSCF CAS(4,4), its core and virtual orbitals mixed) at that file's raised floor 2e-3 and at the default floor 1e-10, along two lines x + s ẋ + s²/2 ẍ, ẋ and ẍ that file's two directions with the CI moving (seeds 33531 and 33532) in one order and the other, the five-point difference at h = 2⁻¹³ of `pc_hvp`'s product with the kept span's rotation taken at x(s) along ẋ + s ẍ, contracted with `nevpt2_pc_hvp_device.rs`'s fixed random unit weight (seed 3350); and the class energy and the contracted product at the point, their guard | `mrpt/gpu/tests/device/nevpt2_pc_second_span_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_pc_second_span_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_second_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_second_device.rs`: over `qd_nevpt2/`'s `h8_ring_sto3g_sa3_polished` (three roots) at the point `nevpt2_qd_adjoint_device_fd.json` takes (its core and virtual orbitals mixed by a fixed random rotation, B and the `h1e_v` displaced by a fixed random 1e-2), every input host-seeded, and a fixed random symmetric W (seed 5227), the five-point difference at h = 2⁻¹⁸ of `sc_effective_hamiltonian_hvp`'s product at x + s ẋ + s²/2 ẍ along ẋ + s ẍ, contracted with a fixed random direction (seed 5227) over every bar, the handed transition bars and Λ, ẋ and ẍ the random directions of seeds 52271 and 52272 moving every shared field, every state's own RDMs, every ordered pair's transition dm1, dm2 and dm3 and B (`tangent`); the nine-point third difference of E[W] = Σ_MN W_MN C_MN along ẋ at h₃ = 2⁻¹⁴ and at 2h₃ (`third`); and E[W] and the contracted product at the point, their guard | `mrpt/gpu/tests/device/nevpt2_qd_second_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_second_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_hvp_empty_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_hvp_empty_device.rs`: the nine-point second difference at k = 2⁻⁷, halved, of E[W] = Σ_MN W_MN C_MN, C SC-QD's couplings (`sc_effective_hamiltonian`) and W = v vᵀ, v a fixed random unit vector (seed 40631), along a random direction of B alone (seed 40631's B), every other input held, on `qd_nevpt2/`'s `h2co_ccpvdz_sa2` at its golden point, unmoved, where tuples are empty for both roots; and E[W] there, its guard (`h2co_ccpvdz_sa2/projector`) | `mrpt/gpu/tests/device/nevpt2_qd_hvp_empty_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_hvp_empty_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_hessian_product_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_hessian_product_device.rs`: under `weights`, the five-point difference at h = 2⁻¹² along the weights' direction ẇ_a alone (a unit vector of two weights from seed 40881, its mean taken off so it sums to 0; h, B and the roots held) of `qd_adjoint` (SC's pair walk at W = R Rᵀ, R = (0.8, 0.6)) plus `zc::adjoint` (Φ^SA at the shifted weights, fixed multipliers z seeded on the host)'s h̄ and every root's raw ȳ_r whole, Λ at 256 elements seeded on the host (seed 40880), Λ against a fixed random weight, X = 2 h h̄ + 2 B Λ and A = X − Xᵀ whole, formed on the host, and N_r = ⟨γ̄_SA, γ_r⟩ + ⟨c_r, y^c_r⟩ / 2 w_r a root, at `common::water::Sa`'s SA2 (0.5, 0.5) point, its correlated core and virtuals mixed by `MIXED_SEEDS` (h and B carried on the host), in `Sa::gauged`'s fixed gauge (#3988, seeds 40883 and 40884); and every pair walk element's eight class energies, Φ^SA, N and the base adjoint's contractions on fixed weights, its guard | `mrpt/gpu/tests/device/nevpt2_qd_hessian_product_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_hessian_product_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_hessian_product_fd_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_hessian_product_fd_device.rs`: under `qd`, the five-point difference at h = 2⁻¹⁴ of `qd_adjoint` (SC's pair walk at W = R Rᵀ, R = (0.8, 0.6)) plus `zc::adjoint` (Φ^SA at the weights, fixed multipliers z seeded on the host)'s h̄ and every root's raw ȳ_r whole, Λ at 256 elements seeded on the host, Λ against a fixed random weight, and X = 2 h h̄ + 2 B Λ and A = X − Xᵀ whole, formed on the host, along four random directions, two (ḣ, Ḃ, 0), one (0, 0, {u_r}) and one (ḣ, Ḃ, {u_r}), ḣ, Ḃ and each u_r of unit norm, u_r a singlet orthogonal to every root (the raw functional, c_r + s u_r unnormalized), at `common::water::Sa`'s SA2 (0.5, 0.5) point, its correlated core and virtuals mixed by `MIXED_SEEDS` (h and B carried on the host), in `Sa::gauged`'s fixed gauge (#3988: each canonical orbital's and each root's sign read off a fixed random vector, seeds 40910 and 40911); and every pair walk element's eight class energies, Φ^SA and the base adjoint's contractions on fixed weights, its guard | `mrpt/gpu/tests/device/nevpt2_qd_hessian_product_fd_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_hessian_product_fd_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_partner_weight_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_partner_weight_device.rs`: under `weights`, the five-point difference at h = 2⁻¹² along the weights' direction ẇ_a alone (a unit vector of two weights from seed 42311, its mean taken off so it sums to 0; h, B and the roots held) of `qd_adjoint` (SC's pair walk at W = R Rᵀ, R = (0.8, 0.6)) plus `zc::adjoint` (Φ^SA at the shifted weights, `nevpt2_qd_hessian_product_device.rs`'s seeded multipliers z)'s h̄ and every root's raw ȳ_r whole, Λ at 256 elements seeded on the host (seed 40880), Λ against a fixed random weight, X = 2 h h̄ + 2 B Λ and A = X − Xᵀ whole, formed on the host, and N_r = ⟨γ̄_SA, γ_r⟩ + ⟨c_r, y^c_r⟩ / 2 w_r a root, at `common::water::Sa`'s SA2 (0.5, 0.5) point at its canonical C2v orbitals, unmixed (root 0's Sijr tuple empty by symmetry), in `Sa::gauged`'s fixed gauge (#3988, seeds 40883 and 40884); and every pair walk element's eight class energies, Φ^SA, N and Λ's contraction at the point, its guard | `mrpt/gpu/tests/device/nevpt2_qd_partner_weight_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_partner_weight_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_pc_hessian_product_fd_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_pc_hessian_product_fd_device.rs`: under `qd`, `nevpt2_qd_hessian_product_fd_device_fd.json`'s difference at the same point, W, z, directions, samples and step, over PC's pair walk (`pc_effective_hamiltonian_adjoint` at `common::water::SA_PC_FLOOR`, 2e-2) in SC's place, every element's dropped counts asserted the point's at every stencil point; and every pair walk element's eight class energies, Φ^SA, the base adjoint's contractions on fixed weights and the dropped counts, its guard | `mrpt/gpu/tests/device/nevpt2_qd_pc_hessian_product_fd_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_pc_hessian_product_fd_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_coupling_hessian_product_fd_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_coupling_hessian_product_fd_device.rs`: under `sc` and `pc`, `nevpt2_qd_hessian_product_fd_device_fd.json`'s and `nevpt2_qd_pc_hessian_product_fd_device_fd.json`'s differences at the same point, z, directions, samples and step, at a coupling's trace-0 W^PQ = ½ (R_P R_Qᵀ + R_Q R_Pᵀ), R_P = (0.8, 0.6), R_Q = (−0.6, 0.8), in W = R Rᵀ's place, PC's dropped counts asserted the point's at every stencil point; and each's guard there | `mrpt/gpu/tests/device/nevpt2_qd_coupling_hessian_product_fd_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_coupling_hessian_product_fd_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_tangent_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_tangent_device.rs`: the five-point difference at h = 0.0625, exact on these outputs (each a polynomial of degree at most four in the step), of the contraction of each of `builders_tangent`'s twenty outputs a reader sees (`NAMES`) with a fixed random unit weight (seed 3344), along two random directions each moving h_MO and every B_L by symmetric directions over every orbital and the CI vector by a random one, on `casscf_fock.json`'s water CAS(4,4) with its correlated core and virtuals mixed by fixed rotations, all-electron; and each contraction there, its guard | `mrpt/gpu/tests/device/nevpt2_tangent_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_tangent_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_builders_second_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_builders_second_device.rs`: the five-point second difference at h = 0.125, exact on these outputs (each a polynomial of degree at most five in the step), of the contraction of each output a reader sees of `builders_tangent` (`NAMES`, the first root alone) and of `qd_builders_tangent` over three roots at weights 0.5 / 0.3 / 0.2 (`qd_names`) with a fixed random unit weight (seed 5206), along two random directions (seeds 52061 and 52062) of unit ḣ, Ḃ and ċ_r and a ẇ of norm one half, at a seeded random point (seed 52060: h_MO and B_MO symmetric with elements of order one, three orthonormal CI vectors, CAS(4,4) with two electrons of each spin, 2 core, 5 virtual and 12 aux functions, all-electron); and the contractions there, its guard (#5206) | `mrpt/gpu/tests/device/nevpt2_builders_second_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_builders_second_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_rotation_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_cubic_rotation_device.rs`: the mixed third difference ∂_A ∂_B ∂_C of the module's pairing f(s), the forward one-index transforms and the roots' exponential to third order on the host, over every ordered triple of three coordinates, the eight corners at h = 1/4 and 1/2 by Richardson's (4 D(h) − D(2h)) / 3, exact on f (a polynomial of degree five), at a seeded random point (seed 5213: h_MO and B_MO symmetric with elements of order one, 1 core, 2 active and 3 virtual orbitals and 5 aux functions, seven determinants, one and two orthonormal CI vectors), the coordinates' I^A, unit κ^A and raw ċ^A (seed 52131) and first-order adjoints (seed 52132); and f(0), its guard (#5213) | `mrpt/gpu/tests/device/nevpt2_cubic_rotation_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_rotation_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_functional_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_functional_device.rs`: the five-point difference at h = 3.90625e-6 of E[W] = Σ_MN W_MN H_MN, W a fixed random symmetric 2 × 2, over `qd_adjoint::builders` and SC-QD's forward walk (`sc/`) or PC-QD's at a floor of 1e-8 (`pc/`), on `casscf_fock.json`'s water CAS(4,4) with its correlated core and virtuals mixed by fixed rotations and the CASCI's two lowest singlets at weights 0.6 and 0.4, all-electron and with the lowest core orbital frozen: SC's along two random directions each moving h_MO and every B_L by symmetric directions and every root by a random one, PC's along the first direction's h_MO and B with the roots held and along each root's normalized curve toward a random singlet direction orthogonal to every root; under `weights/`, each walk's in each weight alone; and the n² elements there, with PC's every dropped count, their guard; every count constant over the stencil | `mrpt/gpu/tests/device/nevpt2_qd_functional_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_functional_device::writes_the_difference_references --test-threads=1` |
| `caspt2_lagrangian_stationarity_device_fd.json` | `mrpt/gpu/tests/device/caspt2_lagrangian_stationarity_device.rs`: the five-point differences at h = 2⁻¹² of what the single-state CASPT2 Lagrangian L = E_cas + E2 + Z · g_orb + z · g_ci + ⟨z^c, f⟩ is made of, no multiplier among them, at `common/caspt2_point.rs`'s one-root skew water, CAS(4,4), cc-pVDZ, root signed largest component positive: `casscf` E_cas, g_orb over the packed pairs, g_ci in the full layout and f's lower triangle by columns, `all_electron` and `frozen_core` E2 with no core orbital and with the O 1s frozen; along C → C exp(t κ), κ a unit antisymmetric matrix over the non-redundant, the core–core, the virtual–virtual and the active–active pairs in turn (seed 72600), then along (c + t d) / ‖c + t d‖, d a unit singlet orthogonal to the root (seed 72601); and E_cas and each E2 there, their guard | `mrpt/gpu/tests/device/caspt2_lagrangian_stationarity_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact caspt2_lagrangian_stationarity_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_lagrangian_stationarity_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_lagrangian_stationarity_device.rs`: the five-point difference at h = 2⁻¹² of the single-state NEVPT2 Lagrangian L = E_cas + E_corr + Z · g_orb + z · g_ci + ⟨z^c, f⟩ (`src/testing/water.rs`'s `Moved`), its multipliers `lagrangian::Tenants::lagrangian`'s at the point and held, on `casscf_fock.json`'s water CAS(4,4) with its correlated core and virtuals mixed by fixed rotations and canonicalized over f at the root's γ, SC (`sc`) and PC at a floor of 1e-5 (`pc`): along C → C exp(t κ), κ a random unit antisymmetric matrix over every pair (seed 35080), and along (c + t d) / ‖c + t d‖, d a random unit singlet direction orthogonal to the root (seed 35081), L's difference and each term's; and L and E_corr there, their guard | `mrpt/gpu/tests/device/nevpt2_lagrangian_stationarity_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_lagrangian_stationarity_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_coupling_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_coupling_device.rs`: the five-point difference at h = 2⁻¹² of h_PQ's Lagrangian, the QD-NEVPT2 Lagrangian at W^PQ = ½ (R_P R_Qᵀ + R_Q R_Pᵀ) of trace 0 (`src/testing/water.rs`'s `QdMoved`), at each pair (P, Q) of the three QD states, P < Q, R H_eff's eigenvectors from `nevpt2::state`'s QD energy at the point (the contraction's own, PC at floor 0), over the roots signed largest component positive and each column of R likewise, its multipliers `nevpt2::nac::numerator`'s at the point and held, on `src/testing/water.rs`'s state-averaged water (`Sa`) at SA3 of equal weights (1/3 each, every pair a ζ pair) (`sa3_equal_sc_01` … `sa3_equal_pc_12`, the pair's indices last), PC walked at a floor of 2e-2 (`water::SA_PC_FLOOR`): along C → C exp(t κ), κ a random unit antisymmetric matrix over every pair (seed 33321), along each root's (c_r + t d_r) / ‖c_r + t d_r‖, d_r a random unit singlet direction orthogonal to every root (seed 33322 + r), and along each root pair's rotation (cos t, sin t), L's difference and each term's (E_cas, E_corr, Z · g_SA, the CI terms, the pairs' terms, ⟨z^c, f^SA⟩); and L and E[W^PQ] there, their guard | `mrpt/gpu/tests/device/nevpt2_qd_coupling_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_coupling_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_lagrangian_stationarity_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_lagrangian_stationarity_device.rs`: the five-point difference at h = 2⁻¹² of the QD-NEVPT2 Lagrangian L = E[W] + Z · g_SA + Σ_r 2 w_r z_r · (H − E_r) c_r + Σ_{r<s} (2 (w_r − w_s) Θ_sr + ζ_sr) ⟨c_s|H|c_r⟩ + ⟨z^c, f^SA⟩ (`src/testing/water.rs`'s `QdMoved`), its multipliers `lagrangian::Tenants::qd_lagrangian`'s at the point and held, at a seeded symmetric W of trace 1 (seed 35330) over the roots signed largest component positive, on `src/testing/water.rs`'s state-averaged water (`Sa`: `casscf_fock.json`'s geometry, CAS(4,4), converged in the test, core and virtuals canonicalized over f^SA) at SA2 (0.5, 0.5) (`sa2_sc`, `sa2_pc`) and SA3 (0.5, 0.3, 0.2) (`sa3_sc`, `sa3_pc`), PC at a floor of 2e-2 (`water::SA_PC_FLOOR`): along C → C exp(t κ), κ a random unit antisymmetric matrix over every pair (seed 35331), along each root's (c_r + t d_r) / ‖c_r + t d_r‖, d_r a random unit singlet direction orthogonal to every root (seed 35332 + r), and along each root pair's rotation (cos t, sin t), L's difference and each term's (E_cas, E_corr, Z · g_SA, the CI terms, the pairs' terms, ⟨z^c, f^SA⟩); and L and E[W] there, their guard | `mrpt/gpu/tests/device/nevpt2_qd_lagrangian_stationarity_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_lagrangian_stationarity_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_lagrangian_dynamic_stationarity_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_lagrangian_dynamic_stationarity_device.rs`: the five-point difference at h = 2⁻¹² of the dynamically weighted QD-NEVPT2 Lagrangian with the weights moving with the roots, L = E[W] + Z · g_SA(w) + Σ_r 2 w_r z_r · (H − E_r) c_r + Σ_{r<s} (2 (w_r − w_s) Θ_sr + ζ_sr) ⟨c_s|H|c_r⟩ + ⟨z^c, f^SA(w)⟩ at w = w(E) of the roots' energies at each point (`src/testing/water.rs`'s `QdMoved::lagrangian_dynamic`), its multipliers `lagrangian::Tenants::qd_lagrangian_dynamic`'s at the point and held, at a seeded symmetric W of trace 1 (seed 35330) over the roots signed largest component positive, on `src/testing/water.rs`'s state-averaged water converged at its own dynamic weights (`Sa::dynamic`: `casscf_fock.json`'s geometry, CAS(4,4), three roots at β = 3 Eh⁻¹, converged in the test, core and virtuals canonicalized over f^SA) (`sa3_sc`, `sa3_pc`), PC at a floor of 2e-2 (`water::SA_PC_FLOOR`): along C → C exp(t κ), κ a random unit antisymmetric matrix over every pair (seed 35331), L's difference and each term's (E_cas, E_corr, Z · g_SA, the CI terms, the pairs' terms, ⟨z^c, f^SA⟩), first at the dynamic multipliers, then, the control, at `Tenants::qd_lagrangian`'s fixed-weight ones; and L and E[W] there, their guard | `mrpt/gpu/tests/device/nevpt2_qd_lagrangian_dynamic_stationarity_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_lagrangian_dynamic_stationarity_device::writes_the_difference_references --test-threads=1` |
| `caspt2_xdw_lagrangian_dynamic_device_fd.json` | `mrpt/gpu/tests/device/caspt2_xdw_lagrangian_dynamic_device.rs`: the five-point differences at h = 2⁻¹² of what the Lagrangian of XDW- and RMS-CASPT2's E[W] is made of, no multiplier among them, as `caspt2_xdw_lagrangian_stationarity_device_fd.json`'s and in its order, at `mrpt/gpu/tests/common/caspt2_point.rs`'s skew H₂CO SA-3, CAS(4,3), cc-pVDZ, real shift 0.2, at dynamic weights moving with the roots, β = 3 (`sa3_dynamic`), under `_xdw` (ζ = 50) and `_rms`; along C → C exp(t κ), κ a random unit antisymmetric matrix over every pair (seed 72730), each root's (c_r + t d_r) / ‖c_r + t d_r‖, d_r a random unit singlet orthogonal to every root (seed 72731 + r), and each root pair's rotation; and the roots' energies and H_eff's eigenvalues there, their guard | `mrpt/gpu/tests/device/caspt2_xdw_lagrangian_dynamic_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact caspt2_xdw_lagrangian_dynamic_device::writes_the_difference_references --test-threads=1` |
| `caspt2_xdw_lagrangian_stationarity_device_fd.json` | `mrpt/gpu/tests/device/caspt2_xdw_lagrangian_stationarity_device.rs`: the five-point differences at h = 2⁻¹² of what the Lagrangian of XDW- and RMS-CASPT2's E[W] is made of, no multiplier among them, at the skew water cation's SA-3 of doublets, CAS(5,4), STO-3G, real shift 0.2, at equal weights (`doublet_sa3`) and at 0.5 / 0.3 / 0.2 (`doublet_sa3_unequal`), under `_xdw` (ζ = 50) and `_rms`, the roots signed largest component positive: in turn U H_eff Uᵀ at the point's U, g_SA over the packed pairs, each root's 2 w_s (H − E_s) c_s in the full layout, ⟨c_s\|H\|c_r⟩ and 2 (w_r − w_s) times it a pair r < s, f^SA, and each rotated state's f(D_I) in the CASSCF's orbitals, the frames R_I the point's and held, the symmetric ones by the lower triangle; along C → C exp(t κ), κ a unit antisymmetric matrix (seed 72710), each root's (c_r + t d_r) / ‖c_r + t d_r‖, d_r a unit doublet orthogonal to every root (seed 72711 + r), and the rotation of roots 1 and 2, κ and d_r within the reflections of the cation's plane; and the roots' energies and H_eff's eigenvalues there, their guard | `mrpt/gpu/tests/device/caspt2_xdw_lagrangian_stationarity_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact caspt2_xdw_lagrangian_stationarity_device::writes_the_difference_references --test-threads=1` |
| `caspt2_root_lagrangian_device_fd.json` | `mrpt/gpu/tests/device/caspt2_root_lagrangian_device.rs`: the eleven-point difference at h = 2⁻⁸ of the CASPT2 Lagrangian of a root r of a state average, L = E_r + E2_r + Z · g_SA + Σ_s 2 w_s z_s · (H − E_s) c_s + Σ_{t<s} (2 (w_t − w_s) Θ_st + ζ_st) ⟨c_s\|H\|c_t⟩ + ⟨z^c, R_rᵀ f(γ_r) R_r⟩ (`QdMoved::root_lagrangian`), unshifted, its multipliers and frame R_r `caspt2::lagrangian::Tenants::root_lagrangian`'s at the point and held, at `mrpt/gpu/tests/common/caspt2_point.rs`'s skew H₂CO SA-3, CAS(4,3), cc-pVDZ, at equal (`equal_root<r>`, every root), unequal (`unequal_root<r>`, every root) and dynamic weights moving with the roots (`dynamic_root<r>`, every root): along C → C exp(t κ), κ a random unit antisymmetric matrix over every pair (seed 72620), each root's (c_s + t d_s) / ‖c_s + t d_s‖, d_s a random unit singlet direction orthogonal to every root (seed 72621 + s), and each root pair's rotation, L's difference and each term's (E_r, E2_r, Z · g_SA, the CI terms, the pairs' terms, ⟨z^c, f⟩); at dynamic weights then the control, κ again at the fixed-weight multipliers; and L, E_r + E2_r, ‖Z‖, ‖z‖, ‖z^c‖ and ‖(Θ, ζ)‖ there, their guard | `mrpt/gpu/tests/device/caspt2_root_lagrangian_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact caspt2_root_lagrangian_device::writes_the_difference_references --test-threads=1` |
| `caspt2_xms_lagrangian_dynamic_device_fd.json` | `mrpt/gpu/tests/device/caspt2_xms_lagrangian_dynamic_device.rs`: the five-point differences at h = 2⁻¹² of what the XMS-CASPT2 Lagrangian L = E[W] + Z · g_SA + Σ_s 2 w_s z_s · (H − E_s) c_s + Σ_{r<s} (2 (w_r − w_s) Θ_sr + ζ_sr − 2 V_rs) ⟨c_s\|H\|c_r⟩ + ⟨z^c, f^SA⟩ is made of, no multiplier among them (`mrpt/gpu/tests/common/caspt2_stationarity.rs`), at the real shift of 0.2, at `mrpt/gpu/tests/common/caspt2_point.rs`'s skew H₂CO SA-3, CAS(4,3), cc-pVDZ, at dynamic weights moving with the roots, β = 3 (`sa3_dynamic`), each root signed largest component positive: end to end the lower triangle of U H_eff Uᵀ, U the base's, g_SA over the packed pairs, each root's 2 w_s (H − E_s) c_s, each pair r < s's ⟨c_s\|H\|c_r⟩ and 2 (w_r − w_s) ⟨c_s\|H\|c_r⟩, and f^SA's lower triangle; along C → C exp(t κ), κ a random unit antisymmetric matrix over every pair (seed 72690), each root's (c_s + t d_s) / ‖c_s + t d_s‖, d_s a random unit singlet direction orthogonal to every root (seed 72691 + s), and each root pair's rotation; and the roots' energies and H_eff's eigenvalues there, their guard | `mrpt/gpu/tests/device/caspt2_xms_lagrangian_dynamic_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact caspt2_xms_lagrangian_dynamic_device::writes_the_difference_references --test-threads=1` |
| `caspt2_xms_lagrangian_stationarity_device_fd.json` | `mrpt/gpu/tests/device/caspt2_xms_lagrangian_stationarity_device.rs`: the eleven-point differences at h = 2⁻¹² of what XMS-CASPT2's Lagrangian of E[W] is made of (`common/caspt2_stationarity.rs`'s `generated_by`), no multiplier among them, at the real shift of 0.2 and `common/caspt2_point.rs`'s skew water cation's SA-3 of doublets, CAS(5,4), STO-3G, at equal weights (`doublet_sa3`): U H_eff Uᵀ, g_SA over the packed pairs, each root's CI gradient, ⟨c_s\|H\|c_r⟩ and f^SA; along C → C exp(t κ), κ a random unit antisymmetric matrix over every pair (seed 72670), each root's (c_s + t d_s) / ‖c_s + t d_s‖, d_s a random unit direction of the roots' spin orthogonal to every root (seed 72671 + s), and each root pair's rotation, within the reflections of the plane; and the roots' energies and H_eff's eigenvalues there, their guard. The step: every direction is flat at 2⁻¹² and 2⁻¹³, root 1's own CI direction at 0.17 of the bar at 2⁻¹¹ and falling as h¹⁰ | `mrpt/gpu/tests/device/caspt2_xms_lagrangian_stationarity_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact caspt2_xms_lagrangian_stationarity_device::writes_the_difference_references --test-threads=1` |
| `caspt2_xms_lagrangian_h2co_stationarity_device_fd.json` | `mrpt/gpu/tests/device/caspt2_xms_lagrangian_h2co_stationarity_device.rs`: the eleven-point differences at h = 2⁻⁸ of what XMS-CASPT2's Lagrangian of E[W] is made of (`common/caspt2_stationarity.rs`'s `generated_by`), no multiplier among them, at the real shift of 0.2 and `common/caspt2_point.rs`'s skew H₂CO's SA-3, CAS(4,3), cc-pVDZ, at equal weights (`sa3_equal`) and at 0.5 / 0.3 / 0.2 (`sa3_unequal`): U H_eff Uᵀ, g_SA over the packed pairs, each root's CI gradient, ⟨c_s\|H\|c_r⟩ and f^SA; along C → C exp(t κ), κ a random unit antisymmetric matrix over every pair (seed 72670), each root's (c_s + t d_s) / ‖c_s + t d_s‖, d_s a random unit direction of the roots' spin orthogonal to every root (seed 72671 + s), and each root pair's rotation; and the roots' energies and H_eff's eigenvalues there, their guard. The step: every direction is flat at 2⁻⁸ and 2⁻⁹, between root 0's truncation at 2⁻⁷ and root 1's scatter from 2⁻¹⁰ down | `mrpt/gpu/tests/device/caspt2_xms_lagrangian_h2co_stationarity_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact caspt2_xms_lagrangian_h2co_stationarity_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_zc_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_zc_device.rs`: the five-point difference at h = 2⁻¹⁰ of Φ = ⟨z, f(γ_SA)⟩ (`zc::adjoint`) at a fixed random symmetric z over the inactive pairs, on `casscf_fock.json`'s water CAS(4,4) with its correlated core and virtuals mixed by fixed rotations, at the CASCI's lowest root alone (`adjoint/roots1`) and its three lowest singlets at weights 0.5, 0.3 and 0.2 (`adjoint/roots3`), along two random directions each moving h_MO and every B_L by symmetric directions and every root by a random one, and along C → C (1 + θ) for one random θ, h_MO and B_MO moved in the MO basis, Φ their guard; and at the three roots' point with the core and virtuals canonicalized over f, z = `zc::multipliers` of a random antisymmetric A and the canonical ε, the difference along each inactive pair's rotation exp(κ_pq) (`stationarity/roots3`), z on those pairs its guard | `mrpt/gpu/tests/device/nevpt2_zc_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_zc_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_multiplier_gcas_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_cubic_multiplier_gcas_device.rs`: the g_cas share (Z·D_ab g_orb + z·D_ab g_ci) of the NEVPT2 cubic harness's multiplier term λ·D_ab g (`common::nevpt2_cubic::multiplier`) at the harness's one-root point (the skew water, cc-pVDZ / cc-pVDZ-JKFIT) and its own multipliers (Z, z, z^c), SC and PC, along the pairs (0, 1) and (1, 2) of the straight set's unit directions (seeds 52270, 52271, 52272; under SC in the molecule's plane): the mixed second central difference of g = (g_orb, g_ci, f) along (a, x^a) and (b, x^b) at h = 2⁻⁹ bohr, 2h and 4h, Richardson's R = (4 D(h) − D(2h)) / 3, and its bar |R(h) − R(2h)| + 1.5 σ / h², each pair's row; and g at the point itself, the root's energy, Z·g_orb + z·g_ci and |(Z, z)|², its guard (#7671) | `mrpt/gpu/tests/device/nevpt2_cubic_multiplier_gcas_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_multiplier_gcas_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_cubic_multiplier_f_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_cubic_multiplier_f_device.rs`: the f share (⟨z^c, D_ab f⟩) of the NEVPT2 cubic harness's multiplier term λ·D_ab g (`common::nevpt2_cubic::multiplier`) at the harness's one-root point (the skew water, cc-pVDZ / cc-pVDZ-JKFIT) and its own multipliers (Z, z, z^c), SC and PC, along the pairs (0, 1) and (1, 2) of the straight set's unit directions (seeds 52270, 52271, 52272; under SC in the molecule's plane): the mixed second central difference of g = (g_orb, g_ci, f) along (a, x^a) and (b, x^b) at h = 2⁻⁹ bohr, 2h and 4h, Richardson's R = (4 D(h) − D(2h)) / 3, and its bar |R(h) − R(2h)| + 1.5 σ / h², each pair's row; and g at the point itself, the root's energy, ⟨z^c, f⟩ and |z^c|², its guard (#7671) | `mrpt/gpu/tests/device/nevpt2_cubic_multiplier_f_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_cubic_multiplier_f_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_pc_hvp_turning_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_pc_hvp_turning_device.rs`: every solved class's five-point second difference at h = 2e-4 of `pc::class_energies`' class energy at the raised floor 2e-3 along the first of the file's two turning lines (seeds 5172 and 5173: every shared field, B, f3ca and f3ac by a unit vector each, dm1, dm2 and dm3 each along itself by a seeded share) at `qd_nevpt2/h8_sto3g_sa3_polished`'s root 0, written only where the dropped counts are constant over the stencil; and the class energy at the point, its guard (#7671) | `mrpt/gpu/tests/device/nevpt2_pc_hvp_turning_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_pc_hvp_turning_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_uniform_hvp_frame_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_uniform_hvp_frame_device.rs`: every active class's five-point second difference at h = 2e-4 of ⟨W̄, C⟩ (`pc_effective_hamiltonian_uniform`'s class, at the raised floor 2e-3) along the first of the file's two directions (seeds 5137 and 5138: every shared field, B and every pair's f3ca and f3ac by a unit vector each, every pair's dm1, dm2 and dm3 each along itself by a seeded share, and h by a full symmetric unit ḣ) at `qd_nevpt2/h8_sto3g_sa3_polished`'s three roots and `nevpt2_uniform_adjoint_device.rs`'s seeded non-diagonal h and W̄ (seed 4872), written only where the dropped counts are constant over the stencil; and ⟨W̄, C⟩ at the point, its guard (#7671) | `mrpt/gpu/tests/device/nevpt2_uniform_hvp_frame_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_uniform_hvp_frame_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_uniform_hvp_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_uniform_hvp_device.rs`: the five-point second difference of E\[W\] (`pc_effective_hamiltonian_uniform`'s totals at h whole, `active_hamiltonian`'s at each point of the line, contracted with the seeded symmetric W, seed 4881) along the first of the file's two directions (seeds 4879 and 4880, each direction's integrals projected so its ḣ is diagonal), at three cases: `default`, `qd_nevpt2/h8_sto3g_sa3_polished` at the floor 1e-10 with every pair's RDMs held, h = 2.5e-5; `cation`, `qd_nevpt2/h2o_skew_cation_sto3g_sa3` the same way; `raised`, the first at the floor 2e-3 with each pair's RDMs moved along themselves, h = 2e-4; each written only where every class's dropped count is constant over the stencil; and E\[W\] at the point, its guard (#7671) | `mrpt/gpu/tests/device/nevpt2_qd_uniform_hvp_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_uniform_hvp_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_qd_pc_uniform_hessian_product_device_fd.json` | `mrpt/gpu/tests/device/nevpt2_qd_pc_uniform_hessian_product_device.rs`: the five-point difference at h = 3.125e-5 along each of the file's three directions b of G_a(t) = ⟨ḣ_a, h̄⟩ + ⟨Ḃ_a, Λ⟩ + ⟨ċ_a, ȳ⟩ + ⟨ẇ_a, p⟩, each direction a's, the gradient-level adjoint of the uniform E\[W\] + Φ^SA (`qd_adjoint_uniform_streamed` over `pc_effective_hamiltonian_uniform_adjoint` plus `zc::adjoint`, PC's floor 1e-8) at (h + t ḣ_b, B + t Ḃ_b, c + t ċ_b, w + t ẇ_b), at `nevpt2_qd_uniform_tangent_device.rs`'s point (`qd_nevpt2/h2o_skew_cation_sto3g_sa3`, h and B seeded around its golden blocks, seed 4883, the roots turned so that the model space's h is diagonal, equal weights, a seeded symmetric W and z, seed 5368), the directions three combinations of six seeded ones (seeds from 5398) whose ḣ_rs cancel, written only where every class's dropped count is the point's at every stencil point; and G_a at the point, its guard (#7671) | `mrpt/gpu/tests/device/nevpt2_qd_pc_uniform_hessian_product_device.rs`'s `writes_the_difference_references` (`src/testing/fd.rs`'s command): `FB_WRITE_FD_REFERENCES=1 cargo test --profile fd --locked -p fb-mrpt --test device -- --include-ignored --exact nevpt2_qd_pc_uniform_hessian_product_device::writes_the_difference_references --test-threads=1` |
| `nevpt2_gradient_open_shell/nevpt2_gradient_open_shell.json` | The open-shell NEVPT2 gradient's tests (#3335): `qd_nevpt2_open_shell.json`'s `h2o_skew_cation_sto3g_sa3` geometry (the skew water cation, a doublet, CAS(5,4) at N_α = 3, N_β = 2 from the DF-ROHF, STO-3G / cc-pVDZ-JKFIT), this tree's own `[nevpt2]` run by the `fbf` binary, SC and PC over one CASSCF: state-specific over one root (`ss`, each contraction's total), and QD over the SA-3 of the three lowest doublets at equal weights (`qd`; the lowest two are of different Cs irreps, so a QD over them alone would not couple; at R0 the golden's QD energies at 1e-7, H_eff, its eigenvalues and vectors). Along one committed rigid-free unit displacement d: each state's d · ∇E, and under QD the coupling's numerator d · h_PQ and d · (d^NEV + d^CAS), by five-point differences at h = 2.5e-4 bohr, each with its three-point value, its five-point value at 2h and the error estimate \|five(h) − five(2h)\| + 1e-10 / h, under 1e-6; roots matched by CI overlap and H_eff states by their vectors, a swap refused. No brute-force d^PT2. `tests/pytest/test_nevpt2_gradient_open_shell_reference.py` holds the file to the generator's schema and checks | `tools/emit/dw_qd_nevpt2_derivative_reference.py --case open_shell`, on one CUDA card holding its locks, the binary built release, 28 runs in about 25 s: `OMP_NUM_THREADS=6 uv run --frozen --group tools python tools/emit/dw_qd_nevpt2_derivative_reference.py --case open_shell` |
| `caspt2_gradient/{h2o_skew_ccpvdz,h2co_skew_ccpvdz_sa3,h2co_skew_ccpvdz_sa3_w532}.json` | The CASPT2 gradient's references ([`caspt2_gradient.md`](../../../../docs/caspt2_gradient.md)), whose device readers are `mrpt/gpu/tests/device/caspt2_lagrangian_device.rs`, of `h2o_skew_ccpvdz`, `mrpt/gpu/tests/device/caspt2_root_lagrangian_device.rs`, of `h2co_skew_ccpvdz_sa3`'s `ss`, `steps/tests/device/caspt2_gradient_device.rs`, of the water's, and `caspt2_root_gradient_device.rs` beside it, of the others' `ss`, and `caspt2_xms_gradient_device.rs` there and `mrpt/gpu/tests/device/caspt2_xms_lagrangian_device.rs`, of `xms_shift`: this tree's `[caspt2]` total energy differenced along every Cartesian component by the five-point rule at 2.5e-3 bohr, the value, and at 5e-3; per state the gradient (n_atom × 3, hartree/bohr), the value at the larger step, the error estimate (the two steps' disagreement + 1e-10 hartree / 2.5e-3 bohr) at most 1e-7, the sum over atoms within 1e-7 of zero, R0's energies (the guard) and every displaced energy, with each method's config, the largest coupled-solve residual and the measured noise; the CASSCF's roots differenced beside. All cc-pVDZ / cc-pVDZ-JKFIT, `[casscf] conv_tol_grad = 1e-10`. `h2o_skew_ccpvdz`: the skew H₂O of `qd_nevpt2_gradient/single_state_h2o_skew_ccpvdz.json`, CAS(4,4) at `active = [2, 3, 5, 6]`, one root: `ss`, `frozen_core = true`, `shift = 0.2`, `imaginary_shift = 0.2`. `h2co_skew_ccpvdz_sa3`: the skew H₂CO of `qd_nevpt2_gradient/h2co_skew_ccpvdz_sa3.json`, CAS(4,3), SA-3 at equal weights: `ss`, each root's state-specific energy, unshifted, and `xms_shift`, each state's at `multistate = "xms"`, `shift = 0.2`; `h2co_skew_ccpvdz_sa3_w532`: `ss` and `xms_shift` at weights (0.5, 0.3, 0.2). **XMS is at the real shift alone**, `caspt2_point/`'s: unshifted, the third state's Si denominator is −3.0e-3 hartree at equal weights, which the step refuses as an intruder, and 9.2e-3 at the unequal ones, too near the pole to difference. Each method records its least denominator, at least 0.02. Held to its schema by `tests/pytest/test_caspt2_gradient_reference.py`, whose slow case makes one component again where `FB_REFERENCE_BINARY` names a release `fbf` | `tools/emit/caspt2_gradient_reference.py`, CUDA, on one card holding its locks, the binary built release (its docstring; each file's `provenance` has the commit, the binary's hash and the card): `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/caspt2_gradient_reference.py --binary target/cuda/release/fbf` |
| `caspt2_gradient_dw/{h2co_skew_ccpvdz_sa3,h2co_skew_ccpvdz_sa3_dw,h2o_skew_cation_sto3g,h2o_skew_cation_sto3g_sa3}.json` | The CASPT2 gradient's references at dynamic weights, of XDW and RMS and of a doublet ([`caspt2_gradient.md`](../../../../docs/caspt2_gradient.md)), whose device readers are `mrpt/gpu/tests/device/caspt2_xdw_lagrangian_device.rs`, of `h2co_skew_ccpvdz_sa3`, `steps/tests/device/caspt2_root_gradient_device.rs`, of the dynamic average's `ss`, and beside it `caspt2_xms_gradient_device.rs`, of its `xms`, and `caspt2_doublet_gradient_device.rs`, of the cation's two: this tree's `[caspt2]` total energy differenced along every Cartesian component by the five-point rule at 2.5e-3 bohr, the value, and at 5e-3; per state the gradient (n_atom × 3, hartree/bohr), the value at the larger step, the error estimate (the two steps' disagreement + 1e-10 hartree / 2.5e-3 bohr) at most 1e-7, the sum over atoms within 1e-7 of zero, R0's energies (the guard) and every displaced energy, the largest move of an energy and the least gap, with each method's config, the largest coupled-solve residual, the least denominator and the measured noise; the CASSCF's roots differenced beside, and the least overlap of a point's active space with R0's. All over cc-pVDZ-JKFIT, `[casscf] conv_tol_grad = 1e-11`; **every average's rotated states at `shift = 0.2`**, `caspt2_point/`'s, since the H₂CO's third XMS state is an intruder unshifted. `h2co_skew_ccpvdz_sa3`: `caspt2_point/`'s `sa3_equal`: `xdw` (ζ = 50) and `rms`. `h2co_skew_ccpvdz_sa3_dw`: its `sa3_dynamic` (β = 3): `xms`, `xdw`, `rms` and `ss`, each root's state-specific energy, unshifted. `h2o_skew_cation_sto3g`: the skew water cation, a doublet, CAS(5,4), one root: `ss`, unshifted. `h2o_skew_cation_sto3g_sa3`: its `doublet_sa3`: `xms`. Each displaced CASSCF of these two starts from R0's (`start = "input"`), since a second solution lies within 1e-4 hartree, and the average's step and noise bound are its own, 1.5625e-4 bohr and 1e-11 hartree, its energies strongly anharmonic beside that solution. Held to its schema, and to `caspt2_point/`'s energies, by `tests/pytest/test_caspt2_gradient_reference_dw.py`, whose slow case makes one component again where `FB_REFERENCE_BINARY` names a release `fbf` | `tools/emit/caspt2_gradient_reference_dw.py`, CUDA, on one card holding its locks, the binary built release, 572 runs in about 5 min on a GH200 (each file's `provenance` has the commit, the binary's hash and the card): `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/caspt2_gradient_reference_dw.py --binary target/cuda/release/fbf` |
| `caspt2_nac_dw/{h2co_skew_ccpvdz_sa3_dw_xms,h2co_skew_ccpvdz_sa3_xdw,h2co_skew_ccpvdz_sa3_dw_xdw,h2co_skew_ccpvdz_sa3_rms,h2o_skew_cation_ccpvdz_sa3_xms}.json` | The CASPT2 coupling's second set (the doublets' read by `steps/tests/device/caspt2_nac_device.rs`, `dw_xms` by `caspt2_nac_dynamic_device.rs` and the others by `caspt2_xdw_nac_device.rs` beside it; [`caspt2_gradient.md`](../../../../docs/caspt2_gradient.md), "The coupling"): `heff_coupling` h_PQ = R_Pᵀ (∇H_eff) R_Q and `rotation_coupling` (Uᵀ∇U)_IJ for every pair of three states, `tools/emit/caspt2_nac_reference.py`'s definitions, signs, refusals and schema, at `shift = 0.2`, all-electron, `[casscf] conv_tol_grad = 1e-11`; each file holds its config. Over the skew H₂CO of `qd_nevpt2_gradient/h2co_skew_ccpvdz_sa3.json`, SA-3 CAS(4,3), cc-pVDZ / cc-pVDZ-JKFIT, at 2.5e-3 bohr and twice it: `dw_xms`, `multistate = "xms"` at `dynamic_weights_beta = 3.0`, each point at its own weights; `xdw`, `"xdw"` at `zeta = 50.0`, and `rms`, `"rms"`, both at equal weights, whose U is XMS's; `dw_xdw`, that XDW at `dw_xms`'s weights and U. `h2o_skew_cation_ccpvdz_sa3_xms`: XMS of the three lowest doublets of `qd_nevpt2/qd_nevpt2_open_shell.json`'s skew water cation, CAS(5,4), equal weights, **in cc-pVDZ and at 1.25e-3 bohr**: in STO-3G, `caspt2_point/doublet_sa3_xms`'s basis, H_eff and U are too anharmonic along the oxygen's x, the two steps at 2.5e-3 bohr apart by 5e-3 hartree/bohr and 3e-2 bohr⁻¹. Its displaced points start from R0's CASSCF (`[casscf] start = "input"`), since in STO-3G an SCF's start reaches another solution; here the two starts' couplings agree to 3e-10. Its first state is of the other reflection, so its pairs (0, 1) and (0, 2) are zero and (1, 2) is the case's. Error estimates \|value − value at twice the step\| + 1e-10 / step, h_PQ's (hartree/bohr) and UᵀdU's (bohr⁻¹), under the bar 1e-7: 4.1e-8 and 4.6e-8 (`dw_xms`), 4.4e-8 and 6.4e-8 (`xdw`), 4.2e-8 and 4.6e-8 (`dw_xdw`), 4.5e-8 and 6.4e-8 (`rms`), 8.2e-8 and 9.6e-8 (the doublets, 8.0e-8 of each the noise bound's); each sum over atoms at most 2.0e-9; an element's spread over rigid translations at most 9.1e-12; h_PQ − h_QP at most 2.8e-17; the least CI overlap 0.997, the least of a point's active space with R0's 0.998 (under 0.95 refused). Held to its schema by `tests/pytest/test_caspt2_nac_reference_dw.py`, whose slow case makes one component again where `FB_REFERENCE_BINARY` names a release `fbf` | `tools/emit/caspt2_nac_reference_dw.py` (the binary built release, on one CUDA card holding its lock; 362 runs: 201 s on a GH200 for all but `dw_xdw`, whose 76 took 72 s on an RTX 3080), `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/caspt2_nac_reference_dw.py --binary target/cuda/release/fbf` |
| `caspt2_outside/` (`caspt2_outside.json`, `<frame>/{h1,b_packed,ci}.npy`) | `mrpt/gpu/tests/device/caspt2_outside_device.rs`: the DF-CASSCF references of the workspace's `tests/data/caspt2_outside/` (water, N₂, ethylene SA-3, NH₂ doublet, at its geometries, cc-pVDZ and spaces, cc-pVDZ-JKFIT and ethylene's cc-pVTZ-JKFIT), each in its SA-CASSCF's orbitals and, as `<ref>_ipea` where f_tu is not already diagonal, in OpenMolcas's quasi-canonical active basis: h, B over every orbital packed by pairs p ≥ q ((Q, p (p + 1) / 2 + q)), the roots ((roots, n_α, n_β)); the manifest the counts, CASSCF energies beside OpenMolcas's, natural occupations, frames and each molecule's DF-MP2 fitting error; and for its RAS rows (`ras_references`) each RAS molecule's DF-MP2 fitting error (6-31G, cc-pVDZ-JKFIT) and `nh3_str2_ras121_ipea/` (`h1`, `b_packed`, `ci_ras`, the root in block order), `caspt2/raspt2/nh3_str2_631g_ras121` turned within each RAS subspace to diagonalize its f there, OpenMolcas's frame for the IPEA case | `tools/emit/caspt2_outside_reference.py`: `OMP_NUM_THREADS=10 uv run --frozen --group tools python tools/emit/caspt2_outside_reference.py` |
| `caspt2_point/` (`<reference>.toml`, `<reference>/caspt2.json`; over an average `<reference>_xms` too) | `mrpt/gpu/tests/device/caspt2_point_device.rs`: the `[caspt2]` step's roots' reference energies and totals, state-specific and unshifted, and its XMS weights and eigenvalues at a real shift of 0.2, at each reference of `mrpt/gpu/tests/common/caspt2_point.rs`: the skew water's one root, the skew H₂CO's SA-3 at equal, (0.5, 0.3, 0.2) and dynamic weights (β = 3), and the skew water cation's SA-3 of doublets; each run from its own DF-SCF, screen off, its CASSCF to ‖g‖ 1e-11 | the `fbf` binary on each config, on CUDA (a GH200, at 76dfb091f), `caspt2.json` alone kept of the `output` directory it writes beside the config, which must not exist: `cargo run -p fb-steps --bin fbf -- mrpt/gpu/tests/data/caspt2_point/<reference>.toml` |
| `nevpt2/` (`<case>/<array>.npy`, `nevpt2_cases.json`, `nevpt2_df_frozen_core.json`) | `fb_mrpt::nevpt2`'s tests: N2's DF-NEVPT2 inputs (B blocks, CI, RDMs, h1eff and the external integral blocks) and answers, PySCF's SC and block2's PC per class, at CAS(4,4) to (10,10); frozen-core SC and PC on `h2o_ccpvdz` and `h2co_ccpvdz_sa2` ("`nevpt2/`" below has the layouts and gates) | `tools/emit/nevpt2_reference.py`, carried from `cpp-final:tools/emit/nevpt2_reference.py` and `nevpt2_golden.py`: `OMP_NUM_THREADS=12 uv run --frozen --group tools python tools/emit/nevpt2_reference.py` |
| `qd_nevpt2/` (`<case>/<array>.npy`, `<case>/pair_<I>_<J>/<array>.npy`, `qd_nevpt2.json`) | `fb_mrpt::nevpt2`'s quasi-degenerate tests: per case the shared DF inputs (B blocks, h1eff, orbital energies), the signed CI vectors, every ordered pair's transition dm1, dm2, dm3, f3ca and f3ac, per class the transition norms and SC and PC couplings, and SC's and PC's H_eff, eigenvalues and eigenvectors; H₂CO SA-2 at equal and unequal weights, the skew H₂CO SA-3 at equal and at dynamic weights (β = 3), and three hydrogen cases checked by the brute force over every determinant ("`qd_nevpt2/`" below has the layouts and gates) | `tools/emit/qd_nevpt2_reference.py`, carried from `cpp-final:tools/emit/qd_nevpt2_reference.py` and `nevpt2_transition_golden.py`: `OMP_NUM_THREADS=12 uv run --frozen --group tools python tools/emit/qd_nevpt2_reference.py` |
| `qd_nevpt2_uniform/` (`qd_nevpt2_uniform.json`, `<case>/{heff,couplings,dropped}.npy`, for every `qd_nevpt2/` case, the open-shell doublets and triplets at their (N_α, N_β) among them) | `mrpt/gpu/tests/device/nevpt2_qd_device.rs`'s `the_uniform_heff_is_the_generators`: the uniform PC-QD-NEVPT2 (one perturber space for every root, `fb_mrpt::nevpt2::pc`'s "The uniform solve") over the case's committed pair RDMs, roots and blocks at h = diag(`casci_energies`): H_eff (n × n), each class's coupling C[M, N, k] (bra M, ket N, `Class::ALL`'s order) and each class's dropped count of the union solve; the manifest the cases, files, bars and each case's gate misses (#4427, #4684, #4688) | `tools/emit/qd_nevpt2_uniform_reference.py` over `tools/emit/qd_nevpt2_uniform.py`: `OMP_NUM_THREADS=7 uv run --frozen --group tools python tools/emit/qd_nevpt2_uniform_reference.py` (about two minutes); gated by the committed RDMs equal to a fresh `transition_rdms` (1e-12), the block restriction equal to the committed `pc_couplings` and `pc_heff2` (1e-10) and, on the three hydrogen cases and the two open shells, the RDM-level solve equal to the union brute force over every determinant of the rebuilt state (1e-10); guarded by `tests/pytest/test_qd_nevpt2_uniform_reference.py` |
| `qd_nevpt2_uniform/separability/` (a `qd_nevpt2/` case's inputs and `pair_{0,1}_{0,1}/` RDMs) and `qd_nevpt2_uniform.json`'s `properties` | `mrpt/gpu/tests/device/nevpt2_uniform_properties_device.rs`: two non-interacting H₄ (STO-3G, 1 inactive / CAS(2,2) / 1 virtual each, each fragment's (pq\|rs) factored exactly into B and the two stacked over disjoint auxiliary rows, so every integral between them is zero) and the model space {0_A, 1_A} ⊗ 0_B, the supersystem's inputs with fragment A's two uniform eigenvalues and B's single-state PC energy; and on `qd_nevpt2/h8_sto3g_sa3_polished` each root's state-specific and uniform C_NN, the roots whose uniform denominators are all positive, and per class its metric dimension d, the union's kept count and each root's (#4689) | the same generator, `--only properties --out <dir>` for the properties alone (about 25 s); gated by the supersystem equal to the fragments (1e-10), each qualifying root's state-specific C_NN at or above its uniform one (1e-12), the Weyl bound on the metric spectra (1e-12 of σ₁) and the kept counts equal to the solves' dropped ones; guarded by the same pytest file |
| `qd_nevpt2_uniform_nac/` (`qd_nevpt2_uniform_nac.json`, `<case>/pt2_density.npy`, on `h6_631g_sa2`, `h8_sto3g_sa3_polished` and `h8_ring_sto3g_sa3_polished`) | The uniform PT2 transition density's test (#4875; no test reads it yet): the uniform PC-QD-NEVPT2's first-order wave functions Ψ⁽¹⁾_M (one perturber space for every root) built in the full determinant space of the case's rebuilt state by the union brute force, and [M, N, x, y] = ⟨Ψ⁽¹⁾_M\|E_xy\|N⟩, E_xy spin summed, every ordered pair with the diagonal, over all n_mo orbitals, (n, n, n_mo, n_mo) `'<f8'` in Fortran order, `qd_nevpt2_nac/brute_force/`'s layout and phase rule over `qd_nevpt2/`'s committed roots; the manifest the cases, bars and each case's gate misses (#4871) | `tools/emit/qd_nevpt2_uniform_reference.py --only pt2_density` (about 45 s on 6 threads, the H6 solve most of it; a full run writes it too): `OMP_NUM_THREADS=6 uv run --frozen --group tools python tools/emit/qd_nevpt2_uniform_reference.py --only pt2_density`; gated by the rebuilt roots equal to the committed ones (1e-10, which signs them alike; at most 1.1e-11) and those keeping the phase rule, ⟨M\|V\|Ψ⁽¹⁾_N⟩ class by class equal to `qd_nevpt2_uniform/`'s committed `couplings` (1e-10; at most 1.5e-14), and every element outside the (t, i), (a, t) and (a, i) blocks exactly zero |
| `dyall_offroot/` (`dyall_offroot.json`, `<case>/pair_<I>_<J>/k_<class>.npy`, and `random_4o4e_seed7/`'s `h1e`, `h2e`, `ci` and `pair_<I>_<J>/{dm1,dm2,dm3,f3ca,f3ac}`) | `mrpt/gpu/tests/device/nevpt2_dyall_offroot_device.rs`: each class's Dyall block K^(I,J) = ⟨I\|μ† [H_act, ν]\|J⟩ (Sr, Si, Sijr, Srsi, Srs, Sij, Sir; row-major d × d in `pc_dyall`'s layout, Sir's the 2 × 2 blocks of its two spin couplings) over every ordered pair of roots, as plain inner products of the explicit FCI vectors μ\|I⟩ and ν\|J⟩ in the active space, on a seeded random CAS(4,4) (two singlet roots, its inputs written here) and `qd_nevpt2/`'s `h8_sto3g_sa3_polished` (its h1e, h2e, roots and pair RDMs read from there, not copied); gated by the oracle equal to `pc_dyall` on a root (1e-10) and H₈'s committed RDMs to a fresh `transition_rdms` over its committed roots (1e-12) (#4426) | `tools/emit/dyall_offroot_reference.py`, the port of `experimental/invariant_nevpt2/oracle.py`'s K: `OMP_NUM_THREADS=6 uv run --frozen --group tools python tools/emit/dyall_offroot_reference.py` (seconds) |
| `nevpt2/nevpt2_open_shell.json`, `nevpt2/h2o_cation_ccpvdz_cas54/`, `nevpt2/ch2_triplet_ccpvdz_cas65/` | `fb_mrpt::nevpt2`'s open-shell tests (#3285): `nevpt2/`'s arrays, dm3, f3ca and f3ac among them, for the lowest root of the molecule's spin S at M_S = S, `nelecas` [N_α, N_β], over a DF-CASSCF from the DF-ROHF polished to \|g\| < 1e-10: the water cation (`examples/water_cation.xyz`, a doublet, CAS(5,4)) and methylene (`casscf_gradient_reference.METHYLENE`, a triplet, CAS(6,5)), cc-pVDZ over cc-pVDZ-JKFIT; PySCF's SC at `nelecas = (n_alpha, n_beta)` and block2's PC at the same spin, `nevpt2/`'s gates and two more: ⟨S²⟩ = S(S+1) to 1e-8, and the spin-summed dm1, dm2 and dm3 equal to the dense M_S = S − 1 component's to 1e-10 (#3275) | `tools/emit/nevpt2_reference.py`: `OMP_NUM_THREADS=12 uv run --frozen --group tools python tools/emit/nevpt2_reference.py --only open_shell` |
| `qd_nevpt2/qd_nevpt2_open_shell.json`, `qd_nevpt2/h2o_skew_cation_sto3g_sa3/`, `qd_nevpt2/ch2_triplet_sto3g_sa3/` | `fb_mrpt::nevpt2`'s open-shell quasi-degenerate tests (#3285): `qd_nevpt2/`'s arrays and pairs for an SA-3 over the lowest roots of the molecule's spin S at M_S = S from the DF-ROHF, the record's `nelecas` the total and `nelecas_alpha_beta` [N_α, N_β]: the water cation (CAS(5,4)) and methylene (CAS(6,5)) in STO-3G over cc-pVDZ-JKFIT, at `casscf_gradient_reference`'s `WATER_SKEW` and `METHYLENE`, both off their symmetry (at `examples/water_cation.xyz`'s C2v geometry the SA-3 breaks the mirror and lands in either of two mirror-image minima), one virtual each, so both are checked by the brute force over every determinant; unlike the closed shells, the active orbitals are the SA-CASSCF's state-averaged natural orbitals by descending occupation, each signed so its first AO coefficient within 1e-8 of its largest is positive, since the SA-CASSCF's own active gauge moves between threaded runs and flips the couplings' signs; `qd_nevpt2/`'s gates, ⟨S²⟩ and the M_S comparison among them (#3275) | `tools/emit/qd_nevpt2_reference.py`: `OMP_NUM_THREADS=12 uv run --frozen --group tools python tools/emit/qd_nevpt2_reference.py --only open_shell` |
| `nevpt2_gradient/nevpt2_gradient.json` | The single-state SC- and PC-NEVPT2 gradient's tests (#3327): skew H₂O CAS(4,4) and H₂CO CAS(6,6) in cc-pVDZ, the numerical gradients of PySCF's DF SC-NEVPT2 and block2's PC-NEVPT2 total energies and of the DF-CASSCF's, each re-converged at every displaced geometry, Richardson values with error bars ("`nevpt2_gradient/`" below) | Carried unedited from `cpp-final:test/gtest/data/nevpt2_gradient/nevpt2_gradient.json`, written by `cpp-final:tools/emit/nevpt2_gradient_reference.py` (PySCF and block2; not ported, the data is frozen) |
| `nevpt2_gradient/nevpt2_gradient_frozen_core.json` | The single-state SC- and PC-NEVPT2 gradient's frozen-core test (#3531): `nevpt2_gradient.json`'s skew H₂O with its O 1s frozen (`frozen_core = 1`), the same differences of the frozen-core energies ("`nevpt2_gradient/`" below) | `tools/emit/nevpt2_gradient_reference.py` (PySCF and block2; the port of the tag's generator with a frozen-core mode), `OMP_NUM_THREADS=12 uv run --frozen --group tools python tools/emit/nevpt2_gradient_reference.py`, about 75 s |
| `caspt2_nac/h2co_skew_ccpvdz_sa3.json` | The CASPT2 coupling's h_PQ, read by `mrpt/gpu/tests/device/caspt2_coupling_device.rs`, and d^XMS, by `mrpt/gpu/tests/device/caspt2_nac_rotation_device.rs` (`docs/caspt2_gradient.md`, "The coupling"): five-point differences at 2.5e-3 bohr, along every Cartesian component, of this tree's own H_eff and U (`caspt2.json`'s `heff` and `rotation`) for the XMS of `qd_nevpt2_gradient/h2co_skew_ccpvdz_sa3.json`'s skew H₂CO, SA-3 CAS(4,3) at equal weights, cc-pVDZ / cc-pVDZ-JKFIT, **at `shift = 0.2`**: unshifted the third rotated state's Si has a denominator of −0.003 hartree, which the energy refuses as an intruder. `heff_coupling` h_PQ = R_Pᵀ (∇H_eff) R_Q for P < Q (h_QP = h_PQ; not divided by E_Q − E_P), R by columns over the rotated states at R0; `rotation_coupling` (Uᵀ∇U)_IJ for I < J (antisymmetric), U by columns over the roots, which no shift enters; each an n_atom × 3 with its value at 5e-3 bohr and its error estimate, up to the two states' signs; `displaced` the H_eff and U of every point in R0's signs. Every matrix is by rows. At every point each root's sign is its CI overlap's with its own at R0 and each rotated state's (U0ᵀ S U)'s, an overlap under 0.99 refused (the least 0.998). Error estimates \|value − value at 5e-3\| + 1e-10 / 2.5e-3 at most 4.4e-8 hartree/bohr and 6.4e-8 bohr⁻¹ under the bar 1e-7, the two steps apart by at most 3.9e-9 and 2.4e-8; an element's spread over rigid translations 5.3e-13 hartree (H_eff) and 1.4e-12 (U), the CASSCF to ‖g‖ 1e-11; antisymmetry 5.2e-10, the Hellmann-Feynman form of ∇E_K 7.5e-11 and each sum over atoms at most 1.8e-9. The geometry, weights, shift and convergence are `mrpt/gpu/tests/common/caspt2_point.rs`'s `sa3_equal` | `tools/emit/caspt2_nac_reference.py` (the binary built release, on one CUDA card holding its lock; 76 runs, 54 s on a GH200), `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/caspt2_nac_reference.py` |
| `caspt2_nac/pt2_transition_density/` (`pt2_transition_density.json`, `h2o_skew_631g_cas44_sa3/{h1,b,ci,pt2_density}.npy`) | `mrpt/gpu/tests/device/caspt2_nac_device.rs`: the CASPT2 transition density: `pt2_density` [M, N, x, y] = ⟨Ψ⁽¹⁾_M̃\|E_xy\|Ñ⟩, bra M̃, ket Ñ, both XMS rotated states, E_xy = Σ_σ x†_σ y_σ, every ordered pair with the diagonal, x and y over all n_mo orbitals, (n, n, n_mo, n_mo): nonzero on (t, i) from Si, (a, t) from Sr and (a, i) from Sir alone. Not antisymmetrized, no T in it and nothing summed over M and N. Ψ⁽¹⁾_M̃ is `caspt2_reference.py`'s coupled first-order function in determinants (the density over it `caspt2_transition_density.py`'s), **unshifted** (its amplitudes solve H0 − E0 against −V with no shift, at the energy's own metric cut), on the skew water's SA-3 CAS(4,4) at equal weights, 6-31G over cc-pVDZ-JKFIT, whose least denominator is 0.17 hartree; the inputs `h1` (n_mo, n_mo), `b` (n_aux, n_mo, n_mo) and `ci` (n_roots, n_α, n_β), `caspt2/`'s layouts, in the SA-CASSCF's orbitals with the core and virtuals canonical over the average's Fock, and `pt2_density` in the same orbitals; every array `'<f8'` in Fortran order. The manifest has U by rows, each column's largest component positive, which signs M̃ and Ñ: an element carries s_M s_N | `tools/emit/caspt2_nac_reference.py --pt2-density` (no card, about a minute on 8 threads): `OMP_NUM_THREADS=8 uv run --frozen --group tools python tools/emit/caspt2_nac_reference.py --pt2-density`; gated by every gate of the oracle's passes, exact zero outside each class's block (1e-12) and covariance under a seeded active rotation (1e-10; 6e-14) |
| `qd_nevpt2_gradient/<case>.json`, `qd_nevpt2_gradient/single_state_h2o_skew_ccpvdz.json` | The SC- and PC-QD-NEVPT2 gradient's tests (#3330): central differences of this tree's own QD-NEVPT2 energies, every H_eff eigenstate, and of each DF-SA-CASSCF root's, along three seeded directions (every Cartesian component on two cases), Richardson values with error bars that carry the energies' noise; and the single-state cross-check against `nevpt2_gradient.json` ("`qd_nevpt2_gradient/`" below) | Carried unedited from `cpp-final:test/gtest/data/qd_nevpt2_gradient/`, written by `cpp-final:tools/qd_nevpt2_gradient/` (`free-breakfast-qd-nevpt2-gradient`, C++ on a GPU; not ported, the data is frozen) |
| `qd_nevpt2_gradient/qd_nevpt2_frozen_core.json` | The frozen-core QD-NEVPT2 gradient's case (#3330): SC- and PC-QD-NEVPT2 with the lowest SA-canonical core orbitals frozen on `qd_nevpt2/`'s `h2co_ccpvdz_sa2` and `h2co_skew_ccpvdz_sa3`, per class the diagonal couplings, H_eff, its eigenvalues and eigenvectors ("`qd_nevpt2_gradient/`" below) | Carried unedited from `cpp-final:test/gtest/data/qd_nevpt2/qd_nevpt2_frozen_core.json`, written by `cpp-final:tools/emit/qd_nevpt2_reference.py --frozen-core` (PySCF's class functions over the sliced integrals, block2's `frozen`; #3272 ported that generator without this mode) |
| `qd_nevpt2_gradient/h2co_skew_ccpvdz_sa3_frozen_core.json` | `mrpt/gpu/tests/device/nevpt2_qd_device.rs`'s `frozen_core_states_are_the_differences` (#3794): `qd_nevpt2.json`'s `h2co_skew_ccpvdz_sa3` geometry (the skew H₂CO SA-3, CAS(4,3), equal weights, cc-pVDZ / cc-pVDZ-JKFIT) at `[nevpt2] frozen_core = true` (the C and O 1s), this tree's own `[nevpt2] quasi_degenerate` run by the `fbf` binary, SC and PC over one CASSCF, at R0 (H_eff, its eigenvalues and vectors, the guard's energies; `qd_nevpt2_frozen_core.json`'s QD energies at 1e-7) and along one committed rigid-free unit displacement d: each QD state's d · ∇E_K, its five-point difference at h = 2.5e-4 bohr with its error estimate under 1e-6, beside its Hellmann-Feynman form and the H_eff and overlap couplings; held to its schema by `tests/pytest/test_qd_nevpt2_gradient_frozen_core_reference.py` | `tools/emit/dw_qd_nevpt2_derivative_reference.py --case frozen_core` (the binary built release, on one card holding its locks): `OMP_NUM_THREADS=6 uv run --frozen --group tools python tools/emit/dw_qd_nevpt2_derivative_reference.py --case frozen_core` |
| `qd_nevpt2_uniform_gradient/h2co_skew_ccpvdz_sa3.json`, `qd_nevpt2_uniform_gradient/h2o_skew_cation_sto3g_sa3.json`, `qd_nevpt2_uniform_gradient/psb3_meci_ccpvdz_sa3.json` | The uniform PC-QD-NEVPT2 gradient's and coupling's physical points (#4870; `docs/nevpt2.md`, "The uniform perturber space"), for #4878, #4880 and #4881, and `mrpt/gpu/tests/device/nevpt2_qd_uniform_point_device.rs`'s forward (#5160): each case's CASSCF roots and R0 uniform QD energies at 1e-7 and its dropped counts exactly, the water cation's open shell among them: this tree's own `[nevpt2] perturbers = "uniform"` run by the `fbf` binary, one PC run a point, on `qd_nevpt2.json`'s skew H₂CO SA-3 (CAS(4,3), cc-pVDZ / cc-pVDZ-JKFIT) at equal weights (`equal`), at `dynamic_weights_beta = 3` (`beta3`) and with the C and O 1s frozen (`frozen`); on `qd_nevpt2_open_shell.json`'s skew water cation SA-3 of the three lowest doublets (STO-3G, `qd`); and on PSB3 at its CASSCF S1/S0 intersection (`experimental/invariant_nevpt2/systems/psb3_meci/meci.xyz`, charge +1, CAS(6,6) SA-3 at equal weights, cc-pVDZ / cc-pVDZ-JKFIT, the CASSCF gap 4.7e-7 Eh at R0, `conv_tol_grad` 5e-10 where its CI solve stalls under 1e-10's), `gradient` alone. At R0 H_eff, its eigenvalues and vectors and the weights, and where `qd_nevpt2_uniform.json` has the case (equal, β = 3, the water cation) its uniform QD energies at 1e-7 (at most 2.2e-11 as written). Along one committed rigid-free unit displacement d: each QD state's d · ∇E_K beside its Hellmann-Feynman form R_Kᵀ (d · ∇H_eff) R_K, and but at PSB3 the coupling's numerator d · h_PQ and d · (d^NEV + d^CAS), by five-point differences at h = 2.5e-4 bohr, each with its three-point value, its five-point value at 2h and the error estimate \|five(h) − five(2h)\| + 1e-10 / h, under 1e-6 (the largest 7.3e-7, the water cation's), the Hellmann-Feynman form and the overlap coupling's antisymmetry within 1e-6 (at most 3.9e-8 and 1.2e-8). Roots matched by CI overlap but at PSB3, whose degenerate pair turns freely between points and whose H_eff is carried into R0's roots by the overlaps, S H_eff Sᵀ; the QD states matched over the span by R_K(R0)ᵀ S R_K(R) over 0.99, a swap refused, and the union solve's dropped counts fixed | `tools/emit/dw_qd_nevpt2_derivative_reference.py --case uniform`, `--case uniform_open_shell`, `--case uniform_psb3` (the binary built release, on one CUDA card holding its locks; 34 runs in about 40 s of binary time on an RTX 3080): `OMP_NUM_THREADS=6 uv run --frozen --group tools python tools/emit/dw_qd_nevpt2_derivative_reference.py --case uniform` |
| `qd_nevpt2_nac/brute_force/<case>.json`, `qd_nevpt2_nac/brute_force/<case>/{sc,pc}_pt2_density.npy` | The PT2 transition density's tests (#3317) and the QD-NEVPT2 coupling's (#3334): on `qd_nevpt2/`'s three hydrogen cases, the first-order wave functions built in the full determinant space, the PT2 transition density ⟨Ψ⁽¹⁾_M\|E_xy\|N⟩ over every ordered pair, and central differences of the whole coupling d_PQ and of d^PT2 alone along three seeded directions (every Cartesian component on the ring), Richardson values with error bars ("`qd_nevpt2_nac/`" below) | Carried unedited from `cpp-final:test/gtest/data/qd_nevpt2_nac/brute_force/`, written by `cpp-final:tools/emit/qd_nevpt2_nac_reference.py` (PySCF, one thread; not ported, the data is frozen) |
| `qd_nevpt2_nac/coupling/<case>.json` | The QD-NEVPT2 coupling's tests (#3334): central differences of the interstate coupling h_PQ (its reference and PT2 parts apart), of the zeroth-order coupling d^NEV + d^CAS and of the roots' own overlaps (QD off), every pair of H_eff's eigenstates, SC and PC, on skew H₂CO SA-3 at equal and 0.4/0.4/0.2 weights and the H₈ ring, Richardson values with error bars ("`qd_nevpt2_nac/`" below) | Carried unedited from `cpp-final:test/gtest/data/qd_nevpt2_nac/coupling/`, written by `cpp-final:tools/qd_nevpt2_gradient/` (`free-breakfast-qd-nevpt2-gradient --coupling`, C++ on a GPU; not ported, the data is frozen) |

## `nevpt2/`

The DF-NEVPT2 references `fb_mrpt::nevpt2`'s tests read: strongly
contracted NEVPT2 by PySCF (`pyscf.mrpt.NEVPT` over `dfnevpt2`'s fitted
integrals) and partially contracted by block2
(`pyblock2.icmr.icnevpt2_full.WickICNEVPT2`, over the same integrals),
written by `tools/emit/nevpt2_reference.py`, the port of
`cpp-final:tools/emit/nevpt2_reference.py` and `nevpt2_golden.py`. No file
here is hand-edited.

### Cases

N2 at 1.1 Å along z, every orbital and integral over this tree's
`data/basis` and `data/aux_basis` JSON (not PySCF's library sets), with
D2h symmetry so that each degenerate π pair is split by irrep. SC-NEVPT2
contracts per virtual pair, so an arbitrary split of a degenerate pair
would move Srs by up to 5e-6. Everything two-electron is fitted: the
DF-RHF, the DFCASCI and every integral block. The state is the lowest
singlet's CASCI vector, refined until |H c − E c| < 1e-9. It is
canonicalized as `NEVPT.kernel` does it: core and virtuals over its own
Fock, the active space its natural orbitals (`cas_natorb=True`).
`nevpt2_cases.json` records each case's space, energies, the generator's
measured gate misses and its provenance.

| case | basis / aux basis | orbitals | ncore | CAS (e, o) | nvirt | naux | dm3/f3 |
|---|---|---|---:|---|---:|---:|---|
| `n2_ccpvdz_cas44_df` | cc-pVDZ / cc-pVDZ-JKFIT | DF-RHF | 5 | (4, 4) | 19 | 140 | yes |
| `n2_ccpvdz_cas44_casscf_df` | cc-pVDZ / cc-pVDZ-JKFIT | DF-CASSCF, polished to \|g\| < 1e-10 | 5 | (4, 4) | 19 | 140 | yes |
| `n2_ccpvdz_cas88_df` | cc-pVDZ / cc-pVDZ-JKFIT | DF-RHF | 3 | (8, 8) | 17 | 140 | yes |
| `n2_ccpvdz_cas1010_df` | cc-pVDZ / cc-pVDZ-JKFIT | DF-RHF | 2 | (10, 10) | 16 | 140 | no |
| `n2_ccpvtz_cas1010_df` | cc-pVTZ / cc-pVTZ-JKFIT | DF-RHF | 2 | (10, 10) | 48 | 158 | no |
| `h2o_stretched_ccpvdz_cas22_df` | cc-pVDZ / cc-pVDZ-JKFIT | DF-RHF | 4 | (2, 2) | 18 | 116 | yes |

`h2o_stretched_ccpvdz_cas22_df` is water, not N2: `scf_reference.py`'s
`WATER` with both O–H bonds stretched 1.5 times (bohr, C2v, recorded as
the case's `geometry_bohr`), its active 3a1 and 4a1 at natural
occupations 1.955 and 0.045. A closed-shell CAS(2,2) has two active
electrons and two active holes, so its SC Srs and Sij are one-function
classes, which no N2 case reaches. N2's own CAS(2,2) over the DF-RHF
would take one orbital of each degenerate π pair, the HOMO's irrep a
rounding's choice; water at its equilibrium has 2e-4 active holes, its Si
energy (7e-8 hartree) under the tests' 1e-7 bar.

**dm3, f3ca and f3ac are written only up to CAS(8,8).** Each is n_act⁶
doubles, 8 MB at CAS(10,10), over the 3 MB per-file
`check-added-large-files` limit. Past it a test builds them from `ci`.

### Files

One `<case>/<array>.npy` per array, `'<f8'`, Fortran order past one index
(`np.load` returns the logically indexed tensor). Index names: `c` core,
`a`/`p q r s` active, `v` virtual, `L` auxiliary. Each external block is
exactly the slice and transpose PySCF's class function takes from its
`eris` (`pyscf/mrpt/nevpt2.py`, the `eris` branch of `Sr` … `Sir`).

| array | shape | what |
|---|---|---|
| `ci` | (na, nb) | the CI vector, PySCF `cistring` order |
| `dm1`, `dm2` | a², a⁴ | `fci.rdm.make_dm123('FCI3pdm_kern_sf', ...)` |
| `dm3` | a⁶ | the same call's third, raw (**not** `reorder_dm123`ed) |
| `f3ca`, `f3ac` | a⁶ | `mrpt.nevpt2._contract4pdm('NEVPTkern_cedf_aedf' / 'NEVPTkern_aedf_ecdf', aaaa, ...)`, `aaaa = ppaa[a, a]` |
| `h1e` | (a, a) | `h1eff[a, a]` |
| `h2e` | a⁴ | physicist: `h2e[p,q,r,s] = (pr\|qs)`, `ppaa[a, a].transpose(0,2,1,3)` |
| `e_core`, `e_virt` | (c,), (v,) | canonical orbital energies (sorted within each irrep) |
| `h1e_v_Sr` | (v, a) | `h1eff[v, a] - einsum('mbbn->mn', h2e_v_Sr)` |
| `h1e_v_Si`, `h1e_v_Sir` | (a, c), (v, c) | `h1eff[a, c]`, `h1eff[v, c]` |
| `h2e_v_Sr` | (v, a, a, a) | `ppaa[v, a].transpose(0,2,1,3)` |
| `h2e_v_Si` | (a, a, c, a) | `ppaa[a, c].transpose(0,2,1,3)` |
| `cvcv` | (c, v, c, v) | `(cv\|cv)` |
| `h2e_v_Sijr` | (v, a, c, c) | `pacv[c].transpose(3,1,2,0)` |
| `h2e_v_Srsi` | (v, v, c, a) | `pacv[v].transpose(3,0,2,1)` |
| `h2e_v_Srs` | (v, v, a, a) | `papa[v, :, v].transpose(0,2,1,3)` |
| `h2e_v_Sij` | (a, a, c, c) | `papa[c, :, c].transpose(1,3,0,2)` |
| `h2e_v1_Sir` | (v, a, c, a) | `ppaa[v, c].transpose(0,2,1,3)` |
| `h2e_v2_Sir` | (v, a, a, c) | `papa[v, :, c].transpose(0,3,1,2)` |
| `B_aa`, `B_ca`, `B_va`, `B_cv` | (L, ·, ·) | MO three-index blocks, `(pq\|rs) = Σ_L B[L,p,q] B[L,r,s]` (metric folded in) |
| `class_norms`, `class_energies` | (8,) | PySCF's per-class SC answer, order Sr, Si, Sijrs, Sijr, Srsi, Srs, Sij, Sir |
| `e_nevpt2_total` | (1,) | the SC correlation energy, the sum of `class_energies` |
| `pc_class_energies` | (8,) | block2's PC per-class answer, the same order |
| `e_pc_total` | (1,) | the PC correlation energy |

Every integral array is built from the written B blocks alone. The
generator computes PySCF's eight class functions over integrals made from
those four blocks, with every other block NaN, and requires them to give
the kernel's norms and energies (1e-12). It also requires the B blocks to
reproduce `dfnevpt2._ERIS`'s (1e-12).

### `nevpt2/nevpt2_df_frozen_core.json`

Frozen-core SC and PC per root on `casscf_df.json`'s `h2o_ccpvdz` and
`h2co_ccpvdz_sa2`. Each starts from the same orbitals over cc-pVDZ /
cc-pVDZ-JKFIT, goes through `casscf_gradient_reference.py`'s `minimum`
(mc1step and mc2step, each polished to |g| < 1e-10), and is checked against
`casscf_df.json`'s energies. Over that minimum is a multi-root DFCASCI whose
roots are the dense singlets. Each `frozen_core` value is recorded as the
`[nevpt2]` key spells it (0 is the all-electron answer, `"auto"` PySCF's
`chemcore`, a count the lowest canonical core orbitals). For each value
and root the file has the eight SC classes' norms and energies, `e_corr`,
`energy` and block2's PC per class with `e_pc_total`. PySCF's NEVPT has no
frozen core, so SC is its class functions with the frozen orbitals sliced
out of `dfnevpt2._ERIS`'s integrals and orbital energies. `h1eff` stays
over the whole core, as block2's `frozen` and BAGEL's SMITH take it. PC is
block2's `frozen=n` over the same integrals.

### The gates

The generator writes nothing on a miss:

- SC's total is the sum of its classes (1e-12), and NEVPT took its DF
  branch.
- SC and PC are invariant to an active-orbital rotation. Each is computed
  again with the active orbitals mixed by a fixed random rotation and the
  CI vector carried along, and must agree per class to 1e-10 (rounding
  over the class sums).
- block2's SC equals PySCF's per class, and PC's Sijrs SC's, to 1e-10.
- No two canonical core or virtual orbitals of one irrep lie within 1e-6.
- Frozen core: the class functions at n = 0 equal PySCF's kernel, and
  frozen Sr and Srs (no core index) the all-electron ones, to 1e-12.

`tests/pytest/test_nevpt2_reference.py` holds the files to this table with
the standard library. With the `tools` group, it also reruns the generator
on `n2_ccpvdz_cas44_df` and compares every SC and PC class energy to 1e-8
hartree. CI's fast tier skips that half, and the nightly runs it.

### Regenerating

```sh
OMP_NUM_THREADS=12 uv run --frozen --group tools python \
    tools/emit/nevpt2_reference.py
```

`--only <case>` (an N2 case, or `frozen_core`) with `--out <dir>` writes
one. A rerun agrees to threaded rounding, not byte for byte; the sign of an
orbital, and with it of a B block or the CI vector, is the eigensolver's.

## `qd_nevpt2/`

The SC- and PC-QD-NEVPT2 references `fb_mrpt::nevpt2`'s quasi-degenerate
tests read, written by `tools/emit/qd_nevpt2_reference.py`, the port of
`cpp-final:tools/emit/qd_nevpt2_reference.py` and
`nevpt2_transition_golden.py` (whose transition RDMs and checks every pair
here carries). Neither PySCF nor block2 implements QD-NEVPT2, so the
reference is this tree's own, over PySCF's `mrpt.nevpt2` class arithmetic
and `dfnevpt2`'s fitted integrals, checked by PySCF's and block2's diagonal
and by the brute force over every determinant. No file here is
hand-edited.

### Cases

Every case is a density-fitted SA-CASSCF over this tree's `data/basis` and
`data/aux_basis` JSON (cc-pVDZ-JKFIT throughout), singlets: mc1step from
the RHF's frontier orbitals, polished by Newton steps to |g| < 1e-10, then
a multi-root DFCASCI over its orbitals whose roots are the dense singlets.
A case carried in `casscf_df.json` or `casscf_nac.json` reproduces its
energies (each root 1e-6, the weighted energy 1e-9). `qd_nevpt2.json` has
each case's geometry (bohr), space, weights, CASSCF and CASCI energies,
both H_eff and spectra, the largest off-diagonal and its ratio to its
roots' gap, PC's cut counts, and every gate's measured miss.

| case | basis | ncore | CAS (e, o) | nvirt | naux | weights | why |
|---|---|---:|---|---:|---:|---|---|
| `h2co_ccpvdz_sa2` | cc-pVDZ | 6 | (4, 3) | 29 | 186 | [0.5, 0.5] | `casscf_df.json`'s; C2v, roots 1A1 and 1A2, so every off-diagonal is zero by symmetry |
| `h2co_ccpvdz_sa2_weighted` | cc-pVDZ | 6 | (4, 3) | 29 | 186 | [0.7, 0.3] | the same at unequal weights: the SA Fock, and so every number, moves |
| `h2co_skew_ccpvdz_sa3` | cc-pVDZ | 6 | (4, 3) | 29 | 186 | equal | `casscf_nac.json`'s; C1, no coupling vanishes |
| `h2co_skew_ccpvdz_sa3_dw` | cc-pVDZ | 6 | (4, 3) | 29 | 186 | dynamic, β = 3 Eh⁻¹: (0.489, 0.406, 0.106) | the same at `dynamic_weights_beta = 3`; max \|H_IJ\| 0.032 Eh, every \|H_IJ\| under 7% of its roots' gap |
| `h6_631g_sa2` | 6-31G | 2 | (2, 3) | 7 | 138 | [0.5, 0.5] | brute force: H₆, C1, 48 400 determinants over all 12 orbitals |
| `h8_sto3g_sa3_polished` | STO-3G | 2 | (4, 4) | 2 | 184 | equal | brute force and near-degenerate: roots 1 and 2 coupled by about a quarter of their gap; 4 900 determinants |
| `h8_ring_sto3g_sa3_polished` | STO-3G | 1 | (6, 4) | 3 | 184 | equal | brute force and near-degenerate: H₈ on a distorted ring, roots 0 and 2 coupled by about a quarter of their gap; 4 900 determinants |

The C++ tree's unpolished H₈ cases and its two gradient-oracle cases are
not carried; the hydrogen cases keep its names. **The dynamically weighted
case** is the skew H₂CO SA-3 at the weights a `dynamic_weights_beta = 3`
CASSCF converges to, whose solution is the fixed-weight state average at
those held weights (`docs/casscf.md`, "Dynamic weights"). It is reached as
`tools/emit/dw_casscf_reference.py` reaches its own: the fixed-weight
solve, polished, in an outer loop that resets
w_r = sech²(β (E_r − E_0)) / Σ_s sech²(β (E_s − E_0)) from its roots until
no weight moves by 1e-10. `qd_nevpt2.json` records β
(`dynamic_weights_beta`), the held `weights`, the outer iterations and the
weights' miss against the function of the roots' energies; past the
weights it is a fixed-weight case.

### The states and orbitals

Each CI vector is **signed** so that its first coefficient (row-major,
alpha string then beta string) within 1e-8 of its largest is positive
(`casscf_nac_reference.signed`). The core and virtual orbitals are
canonicalized over the **state-averaged** Fock at the case's weights and
are shared by every root; the active orbitals are **not** rotated, so the
CI vectors are the SA-CASSCF's. Every integral and RDM is over these
orbitals.

### Conventions

- **Bra and ket.** For an ordered pair (I, J), I is the bra and J the ket:
  `pair_I_J/dm1[p, q]` = ⟨I|E_pq|J⟩, `dm2[p, q, r, s]` = ⟨I|E_pq E_rs|J⟩,
  `dm3[p, q, r, s, t, u]` = ⟨I|E_pq E_rs E_tu|J⟩ (`make_dm123`'s order,
  **not** reordered). `pair_I_I` is root I's own.
- **dm1 is the transpose of `make_dm123`'s**, which at I ≠ J is
  ⟨I|E_qp|J⟩ at [p, q] (as `trans_rdm1`'s is) while its dm2 and dm3 are in
  the order above. Here dm1 is in dm2's order, which the norm einsums read.
- **f3ca, f3ac** are the transition 4-RDM (`make_dm1234('FCI4pdm_kern_sf',
  I, J)`, raw) contracted with h2e as `make_a16`'s comments give them:
  `f3ca = einsum('kcij,rpqbajki->rpqbac', h2e, dm4)`,
  `f3ac = einsum('ijka,rpqbjcik->rpqbac', h2e, dm4)`, h2e physicist. At
  I = J they are PySCF's `_contract4pdm`.
- **Classes** are PySCF's order: Sr, Si, Sijrs, Sijr, Srsi, Srs, Sij, Sir.
  A perturber t is one of PySCF's tuples in a class.
- **Transition norms.** `t_norms[I, J, k]` = Σ_{t ∈ k} ⟨I|V P_t V|J⟩,
  symmetric in I and J: per t the class's PySCF norm einsum over the
  transition RDMs, with its zero-body terms (hdm1's 2δ, dm1_h's, hdm2's δδ,
  Sir's h1e_v·h1e_v and the whole of Sijrs) times ⟨I|J⟩ = δ_IJ, and the
  mean of the einsum over (I, J) and over (J, I): Sr's, Si's and Sir's
  one-electron cross terms fold two Hermitian conjugates into one, which
  holds only at I = J. `qd_nevpt2.json`'s `norm_einsum_asymmetry` gives the
  largest per-perturber |einsum(I, J) − einsum(J, I)| per class.
- **SC couplings.** `couplings[I, J, k]` = ⟨I|V|Ψ_J⁽¹⁾⟩ from class k =
  −Σ_{t ∈ k} T^t_IJ / (Δ_t + H^J_t / N^J_t), Δ_t, H^J_t and N^J_t the
  ket's own, over the t with |N^J_t| > 1e-14 (`_norm_to_energy`'s guard;
  Sijrs unguarded, H = 0). Not symmetric. `class_norms[I, k]` and
  `class_energies[I, k]` (= `couplings[I, I, k]`) are root I's own, PySCF's
  `mrpt.NEVPT(casci, root=I)` on these orbitals.
- **PC couplings.** `pc_couplings[I, J, k]` = −Σ_t b_{I←J,t}ᵀ (K_J +
  Δ_t S_J)⁺ b_{J,t}, S_J, K_J and S₁_J state J's own as
  `nevpt2::pc_class_energies` lays them out, solved as `solve_class`: S and
  K symmetrized, S's eigenvalues at or below max(1e-13, 100 ε √d) of its
  largest dropped (`pc_dropped[J, k]` counts them, as `'<f8'`),
  K′ = Xᵀ K X over X = V_kept σ_kept^−½, K′ = W λ Wᵀ, U = X W, y = Uᵀ b.
  b_{J,t} = S_J x_t + S₁_J h1_t; b_{I←J,t} the same formulas over
  `pair_J_I`'s RDMs (bra J, ket I), unsymmetrized (S₁ must come from that
  orientation). Sijr's and Srsi's 2 direct − exchange is the bilinear
  Σ_t (2 y_{I,t} y_{J,t} − y_{I,t} y_{J,t′}) / (λ + Δ_t), t′ the exchange
  partner; Srs and Sij keep ½. Nothing is averaged, and Sijrs is SC's. A
  class with no positive metric eigenvalue, a denominator λ + Δ at
  round-off or an amplitude over 1 refuses the case; none is refused.
- **H_eff.** `heff2[I, J]` = Σ_k `couplings[I, J, k]`; `heff` =
  diag(`casci_energies`) + `heff2`, row bra, column ket, unsymmetrized;
  `heff_sym` = ½(`heff` + `heff`ᵀ); `eigenvalues` (ascending) and
  `eigenvectors` (columns, each signed so its largest-magnitude component
  is positive) are `heff_sym`'s: the QD-NEVPT2 energies and states in the
  CASCI basis. The `pc_` arrays are PC's the same way.

### Files

One `<case>/<array>.npy` per array, `'<f8'`, Fortran order past one index
(`np.load` returns the logically indexed tensor). Index names: `c` core,
`a` active, `v` virtual, `L` auxiliary, `n` roots.

| array | shape | what |
|---|---|---|
| `B_aa`, `B_ca`, `B_va`, `B_cv` | (L, ·, ·) | MO three-index blocks, (pq\|rs) = Σ_L B[L,p,q] B[L,r,s] (metric folded in) |
| `h1e`, `h2e` | (a, a), a⁴ | `h1eff`'s active block; physicist, `h2e[p,q,r,s]` = (pr\|qs) |
| `e_core`, `e_virt` | (c,), (v,) | SA-canonical orbital energies |
| `h1e_v_Sr`, `h1e_v_Si`, `h1e_v_Sir` | (v, a), (a, c), (v, c) | as in "`nevpt2/`" |
| `ci` | (n, na, nb) | the signed CI vectors, PySCF `cistring` order |
| `casci_energies`, `weights` | (n,) | the roots' total CASCI energies; the SA weights (the held ones at dynamic weights) |
| `pair_I_J/dm1`, `dm2`, `dm3` | a², a⁴, a⁶ | transition RDMs, bra I |
| `pair_I_J/f3ca`, `f3ac` | a⁶ | transition f3ca, f3ac, bra I |
| `t_norms`, `couplings` | (n, n, 8) | [I, J, k], above |
| `class_norms`, `class_energies` | (n, 8) | each root's own |
| `heff2`, `heff`, `heff_sym` | (n, n) | above |
| `eigenvalues`, `eigenvectors` | (n,), (n, n) | `heff_sym`'s |
| `pc_couplings` | (n, n, 8) | [I, J, k], PC |
| `pc_class_energies`, `pc_dropped` | (n, 8) | each root's own PC class energies (block2's) and its metrics' cut counts |
| `pc_heff2`, `pc_heff`, `pc_heff_sym` | (n, n) | PC's, as SC's |
| `pc_eigenvalues`, `pc_eigenvectors` | (n,), (n, n) | `pc_heff_sym`'s, signed as SC's |

The orbitals enter as these MO-basis blocks; no AO coefficients are
written. The external four-index blocks are not written either: the slabs
come from B.

### The gates

The generator writes nothing of a case on a miss:

- Each root's SC class norms and energies equal PySCF's
  `mrpt.NEVPT(casci, root=I)` on the SA-canonical orbitals, its DF branch,
  and its PC class energies block2's `WickICNEVPT2` over the same
  integrals, to 1e-10.
- dm1–dm4 equal explicit products of the spin-summed excitation operators
  on the CI vectors, and `make_dm123`'s dm1–dm3 `make_dm1234`'s, to 1e-12;
  f3ca and f3ac at I = J PySCF's `_contract4pdm`, to 1e-12; the B blocks
  reproduce `dfnevpt2._ERIS`'s, to 1e-12.
- **The brute force** (`h6_631g_sa2`, `h8_sto3g_sa3_polished`,
  `h8_ring_sto3g_sa3_polished`), over all orbitals and every determinant,
  with H from the same h1 and the fitted (pq|rs) = Σ B B and the Dyall
  Hamiltonian H_D = Σ_c ε_c n_c + Σ_r ε_r n_r + H_cas applied explicitly.
  SC: V|J⟩ restricted to each external occupation pattern t is H|J⟩
  restricted to it, so N^J_t, ⟨I|V P_t V|J⟩ and ⟨H_D⟩_t − ⟨J|H_D|J⟩
  give every class's `t_norms` and `couplings`. PC: per ket, class and
  tuple, the span of the class's spin-free E_pq E_rs on |J⟩,
  orthonormalized with the same cut, gives ⟨I|V|Ψ_J⁽¹⁾⟩_t =
  −(Qᵀ V|I⟩)ᵀ (Qᵀ (H_D − ⟨J|H_D|J⟩) Q)⁻¹ Qᵀ V|J⟩, every class's
  `pc_couplings`, and on the tuples with distinct external indices the
  span's null dimension is `pc_dropped`. Each element and both H_eff to
  1e-10: the same sums over the same determinants.
- At dynamic weights, the held weights are the function of the roots'
  energies to 1e-10.

`tests/pytest/test_qd_nevpt2_reference.py` holds the files to this
section with the standard library (each H_eff's diagonal against its
roots' energies and its trace against its eigenvalues, the dynamic
weights against β's function of the CASSCF energies). With the `tools`
group, it also reruns the generator on `h8_sto3g_sa3_polished` and
compares every class energy, H_eff and eigenvalue, SC and PC, to 1e-8
hartree. CI's fast tier skips that half, and the nightly runs it.

### Regenerating

```sh
OMP_NUM_THREADS=12 uv run --frozen --group tools python \
    tools/emit/qd_nevpt2_reference.py
```

`--only <case>` with `--out <dir>` writes one. A rerun agrees to threaded
rounding, not byte for byte; the sign of an orbital, and with it of a B
block, is the eigensolver's.

## `nevpt2_gradient/`

`nevpt2_gradient.json`, the single-state NEVPT2 gradient's oracle, carried
unedited from `cpp-final:test/gtest/data/nevpt2_gradient/` and written there
by `cpp-final:tools/emit/nevpt2_gradient_reference.py`: the data is frozen,
its bytes pinned, and the port (#3531) writes only the frozen-core file
beside it. No reference program has a NEVPT2 nuclear gradient, so
the oracle is the numerical gradient of re-converged energies, over the
same fitting set as the tree (`docs/nevpt2/nevpt2.tex`, "Verification").
The bar an analytic gradient is held to is **1e-6 hartree/bohr**, not 1e-7,
because the oracle is itself a difference; every error bar here is under
4e-9. The C++ tree's `nevpt2_optimize.json` beside it is not carried: it
is `[optimize]`'s, which no NEVPT2 issue ports.

| Key | Meaning |
|---|---|
| `provenance` | PySCF, block2 and numpy versions, `threads` (1), the command that wrote it at the tag |
| `guard` | The continuity guard's bounds (below): `prediction_bound` (hartree/bohr²), `subspace_tol`, `ci_tol`, `degenerate` (hartree, how close two canonical core or virtual energies may be), `pc_tau` and `pc_min_gap` (PC's cut and gap) |
| `tolerances` | The generator's checks before writing: `richardson` (against the finest central difference), `ladder` and `ladder_floor`, `translation`, `analytic` (hartree/bohr) |
| `cases` | One per molecule (below) |

Per case:

| Key | Meaning |
|---|---|
| `name`, `basis`, `aux_basis`, `charge`, `atoms`, `electrons`, `nao` | The reference geometry, `coord` in bohr |
| `ncore`, `ncas`, `nelecas`, `active`, `weights` | The CASSCF: `active` its start, 0-based RHF orbital indices as `[casscf] active` takes them; one state, weight 1 |
| `energies` | `casscf`, `sc`, `pc`: the three total energies at the reference geometry |
| `e_corr` | `sc`, `pc`: `energies[x] − energies.casscf` |
| `classes` | Eight, PySCF's order: `name`, SC's `norm` and `energy`, block2's `pc_energy` |
| `inactive_gaps` | `core`, `virtual`: the smallest gap between two canonical orbital energies of the root's own Fock, the quantity SC's z^c divides by |
| `pc_kept_modes` | The modes PC's per-tuple solves keep, summed over every solve |
| `casscf_gradient` | PySCF's analytic DF-CASSCF gradient at the reference, n_atom × 3 |
| `steps` | The three central-difference steps h (bohr), halving |
| `gradients` | Per quantity (`casscf`, `sc`, `pc`): `central`, one n_atom × 3 gradient per step, D(h) = (E(+h) − E(−h)) / 2h; `richardson`, (4 D(h/2) − D(h)) / 3 over the two finest, **the gradient to test against**; `error_bar`, its distance from the same Richardson step over the two coarser |
| `displaced` | One per component, atom-major: `atom`, `axis`, and per quantity one `[E(−h), E(+h)]` pair per step |
| `guard` | The worst guard values over every displacement: `prediction`, `subspace`, `ci`, `inactive_gap` |
| `checks` | Per quantity the generator's measured checks; `reference_point`, `nevpt2_reference.py`'s at the reference |

| Case | CAS | steps (bohr) | smallest inactive gap | fragment |
|---|---|---|---|---|
| `h2o_skew_ccpvdz` | (4,4) over RHF orbitals 2, 3, 5, 6 | 5e-4, 2.5e-4, 1.25e-4 | virtual 3.0e-3 | `h2o_skew_ccpvdz.toml` |
| `h2co_ccpvdz` | (6,6) over RHF orbitals 5–10 | 2e-3, 1e-3, 5e-4 | virtual 0.016, core 0.24 | none: `scf.json`'s `h2co_ccpvdz` row (#3792) |

**The energies.** At every geometry the DF-CASSCF is PySCF's `mc1step`,
started from the reference's orbitals (Löwdin in the displaced overlap)
and polished to \|g\| < 1e-10; then SC by PySCF's `mrpt.NEVPT` and PC by
block2's `WickICNEVPT2` over the same fitted integrals, the core and
virtuals canonical over the root's Fock, the active orbitals unrotated.
**The continuity guard**: each displaced CASSCF must sit within
`prediction_bound` · h² of E₀ + g · ΔR, keep its active space (smallest
singular value of the overlap within 1e-3 of 1) and CI vector (overlap
within 1e-3 of 1), and PC must keep exactly `pc_kept_modes`; none missed.
**Measured**: Richardson against the finest difference within 1.4e-7, error
bars at most 3.5e-9, translational sums under 8.3e-9, the CASSCF's
Richardson gradient within 2.0e-9 of PySCF's analytic one.

`nevpt2_gradient_frozen_core.json` is the same schema plus `frozen_core`
per case (the count, the lowest canonical core orbitals of the root's
Fock, the core canonicalized whole), written by this tree's port,
`tools/emit/nevpt2_gradient_reference.py`: `h2o_skew_ccpvdz` with its O 1s
frozen, on the carried case's steps and fragment. Its energies are SC by
`nevpt2_reference.py`'s `sc_classes(..., nfrozen)` and PC by its
`block2(..., frozen=)` over `dfnevpt2`'s integrals, the modes
`nevpt2/nevpt2_df_frozen_core.json` is written by; its provenance drops
`threads` (the rerun agrees to threaded rounding), its `guard` keeps
`pc_tau` alone and its `tolerances` add `error_bar` (1e-7, each error bar's
bound). **Measured**: Richardson against the finest difference within
6.7e-8, error bars at most 3.4e-9, translational sums under 1.0e-9, the
CASSCF's Richardson gradient within 2.5e-9 of PySCF's analytic one and
1.8e-9 of the carried file's; freezing the 1s moves SC's and PC's gradient
by 7.1e-4.

| Case | frozen_core | steps (bohr) | fragment |
|---|---|---|---|
| `h2o_skew_ccpvdz` | 1 (the O 1s) | 5e-4, 2.5e-4, 1.25e-4 | `h2o_skew_ccpvdz.toml`, `frozen_core` added by the test |

Neither case is shared with `nevpt2/`, whose frozen-core water is
`casscf_df.json`'s symmetric one: that water's two lowest canonical
virtuals are 1.4e-3 hartree apart and of different C₂ᵥ symmetry, and SC,
not invariant to their mixing, has no converging ladder along a
symmetry-breaking step. `qd_nevpt2_gradient/single_state_h2o_skew_ccpvdz.json`
reproduces `h2o_skew_ccpvdz`'s energies through the C++ tree's own chain.

## `qd_nevpt2_gradient/`

The QD-NEVPT2 gradient's oracle, carried unedited from
`cpp-final:test/gtest/data/qd_nevpt2_gradient/`, written there by
`cpp-final:tools/qd_nevpt2_gradient/` (`free-breakfast-qd-nevpt2-gradient`,
C++ over the C++ tree's pipeline on a GPU), which is not ported: the data
is frozen. Numerical nuclear gradients of the SC- and PC-QD-NEVPT2 energies
E_K (every eigenstate K of the symmetrized H_eff), and of each DF-SA-CASSCF
root's energy. No other program has a QD-NEVPT2 energy, so the energy
differenced is the tree's own: the same B, the core and virtuals canonical
over the state-averaged Fock, the same PC cut. Its reference energies are
`qd_nevpt2/`'s (below), so the functional differenced is the one the Rust
energy computes. The bar an analytic gradient is held to is **1e-6
hartree/bohr**; every error bar here is under 1e-7.

| case | roots, weights | SC/PC | steps (bohr) | inactive gaps (core, virtual) | H_eff gaps SC (PC) | `qd_nevpt2/` case |
|---|---|---|---|---|---|---|
| `h2co_skew_ccpvdz_sa3` | 3, equal | both | 1e-3, 5e-4, 2.5e-4 | 0.072, 7.6e-3 | 0.1545, 0.1986 (0.1546, 0.1985) | `h2co_skew_ccpvdz_sa3` |
| `h8_ring_sto3g_sa3` | 3, equal | both | 1e-4, 5e-5, 2.5e-5 | —, 1.8e-3 | 0.1416, 4.7e-3 (0.1400, 6.0e-3) | `h8_ring_sto3g_sa3_polished` |
| `h6_631g_sa2` | 2, equal | both | 1e-3, 5e-4, 2.5e-4 | 0.28, 0.023 | 0.2907 (0.2898) | `h6_631g_sa2` |
| `h8_sto3g_sa3` | 3, equal | SC | 5e-4, 2.5e-4, 1.25e-4 | 0.039, 0.10 | 0.7512, 0.0152 | `h8_sto3g_sa3_polished` |
| `h2co_ccpvdz_sa2` | 2, equal | both | 1e-3, 5e-4, 2.5e-4 | 0.020, 8.8e-5 | 0.1581 (0.1582) | `h2co_ccpvdz_sa2` |
| `h2co_ccpvdz_sa2_weighted` | 2, 0.7/0.3 | both | 1e-3, 5e-4, 2.5e-4 | 0.012, 2.0e-3 | 0.1589 (0.1587) | `h2co_ccpvdz_sa2_weighted` |
| `h2co_skew_ccpvdz_sa3_weighted` | 3, 0.4/0.4/0.2 | both | 1e-3, 5e-4, 2.5e-4 | 2.6e-3, 3.6e-3 | 0.1555, 0.2029 (0.1566, 0.1907) | none |
| `h8_ring12_ccpvdz_cas66_sa2` | 2, equal | both | 4e-4, 2e-4, 1e-4 | —, 2.2e-3 | 0.0867 (0.0861) | none |

Every case is a closed-shell singlet over cc-pVDZ-JKFIT, its active space
the RHF's frontier orbitals. The H₈ cases keep the C++ tree's names, and
their geometry, space and weights are `qd_nevpt2/`'s polished cases'; the
two with no `qd_nevpt2/` case are the C++ tree's gradient-oracle cases.
The inactive gaps are the smallest between two canonical core, or two
canonical virtual, orbital energies of the state-averaged Fock (— for a
core of one orbital): a near-degenerate pair is why the rings take small
steps, since SC is not invariant to the pair's rotation.

- **Directional** (every case): g · u along three unit vectors u in the
  3N space (`directions`, seeded by `seed`), translation and rotation
  projected out, each first projected onto the totally symmetric
  displacements of the geometry's symmetry (the C2v formaldehyde cases'
  directions are totally symmetric, where SC's mixing of near-degenerate
  virtuals of two irreps cannot enter).
- **Full** (`h2co_skew_ccpvdz_sa3`, `h8_ring12_ccpvdz_cas66_sa2`,
  `single_state_h2o_skew_ccpvdz`): every Cartesian component.
- **`h8_sto3g_sa3` is SC only**, as the C++ issue listed it.
- **`h8_ring12_ccpvdz_cas66_sa2`** is the one case over six active
  orbitals, where the index ranges of the 3-RDM and 4-RDM-digest
  contractions of the Sr and Si classes come apart.

**A point.** The reference is RHF, then the DF-SA-CASSCF from the RHF's
frontier orbitals at the case's weights to ‖g‖ < 1e-10 and |ΔE| < 1e-13,
then QD-NEVPT2 over it. A displaced point re-converges the DF-SA-CASSCF
from the reference's orbitals, Löwdin-orthonormalized in the displaced
overlap, at the same weights and bars. Each displaced root is matched to
the reference's by the largest CI overlap, and each eigenstate by the
overlap of its H_eff eigenvector; E_K is invariant to the signs. **The
continuity guard**: every point converged; each root's energy within
2.0 h² of E_r + g_r · ΔR; the active space's smallest overlap singular
value, each matched root's CI overlap and each matched eigenvector's
within 1e-3 of 1; and PC's cut counts the reference's at every point.

**The differences.** Per component, family (`casscf` per root, `sc` and
`pc` per eigenstate) and index: `central`, D(h) at each step; `richardson`,
(4 D(h/2) − D(h)) / 3 over the two finest, **the number to test against**;
`error_bar`, its distance from the Richardson step over the two coarser
**plus `energy_noise` / 2h** at the finest step (the GPU sums reassociate,
and each point's CASSCF stops at its own ‖g‖, so each energy carries noise
of its own, measured per case and recorded as `energy_noise`); and for
`casscf`, `analytic`, the C++ tree's analytic DF-SA-CASSCF gradient, g_r · u.
Before writing, every family and component had Richardson within 2e-7 of
the finest D, an error bar under 1e-7, the ladder ratio in (3.2, 4.8) where
a rung's change clears the noise, the full gradients' translational sums
within their error bars, and each root's CASSCF Richardson within its error
bar of the analytic gradient. **Measured**: error bars at most 9.4e-8
(`h2co_skew_ccpvdz_sa3_weighted`'s PC); CASSCF against analytic within
0.43 of the error bar; two full runs agree to 4.7e-8 hartree/bohr in any
Richardson gradient.

**The cross-check.** `single_state_h2o_skew_ccpvdz.json` is
`nevpt2_gradient.json`'s `h2o_skew_ccpvdz` (its steps, every Cartesian
component) through the same chain without `quasi_degenerate`. Its SC and PC
Richardson gradients match PySCF's and block2's per component within the
two error bars combined (`cross_check`: SC 5.1e-9, PC 4.3e-9, under 0.1 of
the bars).

**The frozen core.** `qd_nevpt2_frozen_core.json` is SC- and PC-QD-NEVPT2
with the lowest n_frozen SA-canonical core orbitals sliced out of
`dfnevpt2`'s integrals and orbital energies (h1eff over the whole core),
on `qd_nevpt2/`'s `h2co_ccpvdz_sa2` and `h2co_skew_ccpvdz_sa3`, the same
states: per variant each root's per-class diagonal couplings, the
symmetrized H_eff, its eigenvalues and eigenvectors ([state][root]), SC's
and PC's. Its gate at the tag: the diagonal against PySCF's class functions
over the same slices (1e-10) and block2's `WickICNEVPT2` with
`frozen = n_frozen` (1e-10). Each variant's `frozen_core` is the C++
tree's spelling, which `[nevpt2] frozen_core` (`docs/nevpt2.md`, "Config")
reads otherwise: `"auto"` (the chemical core, n_frozen 2) is `true`, and a
count is that count. The C++ tree's frozen-core QD gradient test read its
skew H₂CO at `"auto"`, QD state 1, whose energies it held to these
eigenvalues (1e-8) before differencing them.

**The config fragments.** Each case's geometry, basis, active space and
weights are `fb-steps`' `tests/data/nevpt2_gradient/<case>.toml` with its
`<case>.xyz` (`[molecule]`, `[basis]`, `[eri]`, `[scf]`, `[casscf]`,
`[nevpt2]`; a QD case's with `quasi_degenerate = true`), named by the case;
`single_state_h2o_skew_ccpvdz` reads `h2o_skew_ccpvdz.toml`, and the
frozen-core cases their QD case's with `frozen_core` added. A test adds
`[gradient]` and the contraction. `h2co_ccpvdz` has none: its fragment
went with its last `fb-steps` reader, and its gradient starts from
`scf.json`'s row (#3792); nor have `h6_631g_sa2` and
`h2co_skew_ccpvdz_sa3_weighted`, whose QD gradients and couplings start
from `scf.json`'s `h6_631g` and `h2co_skew_ccpvdz` rows (#3684, #3754).

`tests/pytest/test_nevpt2_gradient_reference.py` holds both directories to
this section with the standard library: each file's bytes to a pinned
SHA-256 (the data is frozen), its keys and shapes, each Richardson value
recomputed from its two finest central differences, every error bar under
1e-7; each shared case's reference energies (CASSCF roots and H_eff
eigenvalues, SC and PC) against `qd_nevpt2/`'s at 1e-7 hartree, the energy
goldens' own bar, the cross-check's against `nevpt2_gradient.json`'s, and
the frozen-core cases' CASSCF energies against `qd_nevpt2/`'s; and each
config fragment to its case.

## `qd_nevpt2_nac/`

The QD-NEVPT2 derivative coupling's oracle, d_PQ =
½ [⟨Ψ⁽⁰⁾_P|∇Ψ̃_Q⟩ + ⟨Ψ̃_P|∇Ψ⁽⁰⁾_Q⟩] (`docs/nevpt2_gradient.md`, "The
coupling"; Park 2020, Eqs. 45–54), SC and PC, carried unedited from
`cpp-final:test/gtest/data/qd_nevpt2_nac/` (its README there is the long
form: the noise measurements, the ladder ratios, the visibility tables and
the cross-backend study). Neither generator is ported: the data is frozen,
its bytes pinned. Two directories, two oracles:

- `brute_force/`, written by `cpp-final:tools/emit/qd_nevpt2_nac_reference.py`
  (PySCF, one thread): the first-order wave functions Ψ⁽¹⁾_M built
  explicitly in the full determinant space, the PT2 transition density, and
  central differences of the **whole** coupling and of d^PT2 = Σ_MN T^PQ_MN
  ⟨Ψ⁽¹⁾_M|∇N⟩ alone (Park Eq. 49), which no zeroth-order overlap sees. The
  differences are of that definition's terms, its ½ written in the
  generator, so they check the terms and not the choice of definition.
- `coupling/`, written by `cpp-final:tools/qd_nevpt2_gradient/`
  (`free-breakfast-qd-nevpt2-gradient --coupling`, C++ over the C++ tree's
  pipeline on a GPU): central differences of h_PQ (reference and PT2 parts
  apart) and of the zeroth-order coupling d^NEV + d^CAS (Eqs. 47 + 48)
  through the C++ tree's own DF-SA-CASSCF and QD-NEVPT2, the chain and
  continuity guard of `qd_nevpt2_gradient/` (above), every point polished
  to ‖g‖ < 3e-12.

Every case is a closed-shell singlet over cc-pVDZ-JKFIT. Its geometry,
weights, seed (696) and three directions are `qd_nevpt2_gradient/`'s case
of the same name, and its geometry, basis, space and weights `qd_nevpt2/`'s
case where #3272 carries one:

| directory | case | roots, weights | steps (bohr) | components | `qd_nevpt2/` case |
|---|---|---|---|---|---|
| `brute_force/` | `h6_631g_sa2` | 2, equal | 1e-3, 5e-4, 2.5e-4 | 3 directions | `h6_631g_sa2` |
| `brute_force/` | `h8_sto3g_sa3` | 3, equal | 5e-4, 2.5e-4, 1.25e-4 | 3 directions | `h8_sto3g_sa3_polished` |
| `brute_force/` | `h8_ring_sto3g_sa3` | 3, equal | 6e-5, 3e-5, 1.5e-5 | 3 directions and all 24 Cartesian | `h8_ring_sto3g_sa3_polished` |
| `coupling/` | `h2co_skew_ccpvdz_sa3` | 3, equal | 1e-3, 5e-4, 2.5e-4 | 3 directions and all 12 Cartesian | `h2co_skew_ccpvdz_sa3` |
| `coupling/` | `h2co_skew_ccpvdz_sa3_weighted` | 3, 0.4/0.4/0.2 | 2.5e-4, 1.25e-4, 6.25e-5 | 3 directions | none |
| `coupling/` | `h8_ring_sto3g_sa3` | 3, equal | 6e-5, 3e-5, 1.5e-5 | 3 directions | `h8_ring_sto3g_sa3_polished` |

The overlaps are taken over the full AO cross overlap, so both oracles'
couplings are **total** couplings, the CSF term included
(`use_etfs = false`): not translation-invariant, so no translational sum
of a coupling is checked (h_PQ's is). `h2co_ccpvdz_sa2` is no case: its
roots couple only along an A₂ displacement, which H₂CO has none of.

### The phase rule

d_PQ changes sign with Ψ_P's and with Ψ_Q's, so the phases are part of the
data:

- **CI vectors.** Each root's CI vector at R₀ has its first coefficient
  (row-major over (α string, β string)) within 1e-8 of its largest
  magnitude positive. `brute_force/`'s `reference.ci` holds them.
  `coupling/`'s roots are as the C++ tree's solver left them, and the file
  does not store them: its signs are read off its data (the ring's
  cross-check found s_P s_Q = +1 on every pair of the committed run).
- **H_eff's eigenvectors.** Each column of R has its largest component
  positive: `brute_force/`'s `reference.{sc,pc}_vectors` (n × n, column P),
  `coupling/`'s `reference.{sc,pc}_heff_vectors` (flat, column P at
  [P n, (P + 1) n)).
- **A displaced point** is matched to R₀ root by root (the largest
  \|⟨M(R₀)|N(R)⟩\|) and signed so that overlap is positive; its H_eff is
  carried into that basis and its eigenvectors matched and signed the same
  way against R(R₀).
- **A consumer whose phases differ** multiplies d_PQ (and h_PQ) by
  s_P s_Q, its own signs against these: s_P read off the overlap of its
  root vectors with the reference's, carried through R. Only P < Q is
  written (`pairs`); d_QP = −d_PQ. The bra is P and the ket Q, as in
  `fb_mcscf`'s CASSCF coupling.

### `brute_force/`

`<case>.json` and `<case>/{sc,pc}_pt2_density.npy`. The density is
[M, N, x, y] = ⟨Ψ⁽¹⁾_M|E_xy|N⟩, E_xy spin summed, every ordered pair (M, N)
with the diagonal, over all n_mo orbitals (core, active, virtual),
(n, n, n_mo, n_mo) `'<f8'` in Fortran order; it is zero outside the
(t,i), (a,t) and (a,i) blocks (x, y), to 8.3e-15 of its largest element.
**It is over the tag's `qd_nevpt2/` fixture states**, which this tree does
not carry byte for byte: #3272's regenerated `h6_631g_sa2` and the
`_polished` H₈ cases sit at the polished R₀ the differences are taken at
(H_eff eigenvalues within 1.6e-11 of `reference`), up to 5.2e-8 hartree in
H_eff and 1.4e-6 in a CI coefficient from the tag's unpolished fixtures.
The differences are over the polished R₀ (‖g‖ ≤ 1.0e-14) and its displaced
points (each polished, ‖g‖ ≤ 3.1e-14).

| Key | Meaning |
|---|---|
| `name`, `basis`, `aux_basis`, `atoms` (bohr), `ncore`, `ncas`, `nelecas`, `nmo`, `weights` | The case |
| `steps`, `seed`, `directions` | The three steps, halving; `directions` 3 × 3N, atom-major |
| `pairs` | P < Q, the order of every per-pair list |
| `noise`, `noise_measured` | Per scheme and term, per pair: three times the largest restart distance, at least 1e-14 |
| `fixture` | Ψ⁽¹⁾'s self-checks and the density's off-block maximum on the tag's fixture state, and its CI and H_eff against the tag's `qd_nevpt2/` |
| `reference` | The polished R₀: `gradient_norm`, `hessian_least_eigenvalue`, `casci_energies`, `ci` (signed), `inactive_gaps`, `psi1`, and per scheme `heff` (symmetrized), `energies`, `vectors` (R), `heff_gaps` |
| `directional`, `full` | Per scheme (`sc`, `pc`), per term (`zeroth` = d^NEV + d^CAS, `pt2` = d^PT2, `total`), a list over components of `central` (per step, per pair), `richardson`, `error_bar`, `richardson_minus_finest` (per pair) and `ratios`; `full` null but on the ring |
| `displaced` | Per family and component, per step the [−h, +h] pair of each scheme's overlap matrices, so every difference can be redone |
| `guard`, `checks`, `visibility`, `tolerances`, `provenance` | The generator's checks and bars, PySCF and numpy versions, the command |

`richardson` is (4 D(h/4) − D(h/2)) / 3 over the two finest steps, **the
number to test against**; `error_bar` is \|R(fine) − R(coarse)\| +
`noise` / 2h_finest. Every error bar is under 2e-7 (the largest, 1.7e-7, on
the ring's SC pair (1, 2), 4.7 mEh apart in H_eff); a consumer's bar is
twice it. d^PT2 is 7e-5 to 5e-2 of the whole coupling, which is why it is
differenced apart.

### `coupling/`

`<case>.json`. Per pair, the families differenced are `{sc,pc}_h_reference`
(Σ_r R_rP R_rQ E_r, h_PQ's reference part), `{sc,pc}_h_pt2`
(R_Pᵀ (H_eff − diag E) R_Q), `{sc,pc}_h` (h_PQ), `{sc,pc}_zeroth`
(Σ_MN R_MP(R₀) R_NQ(R) S_MN(R₀, R), d^NEV + d^CAS) and `casscf_zeroth`
(S_IJ(R₀, R), the roots' own coupling with QD off, with `analytic`, the
C++ tree's DF-CASSCF coupling); and from the Richardson values,
`{sc,pc}_d_nev` = h / (E_Q − E_P) and `{sc,pc}_d_cas`.

| Key | Meaning |
|---|---|
| `name`, `basis`, `aux_basis`, `atoms` (bohr), `ncore`, `ncas`, `nelecas`, `active`, `weights`, `schemes` | The case |
| `steps`, `energy_noise`, `noise` | Per family, with `noise.measured` the restarts' |
| `pairs`, `seed`, `directions` | As `brute_force/`'s |
| `reference` | The polished R₀: `casscf_energies`, `casscf_gaps`, `{sc,pc}_energies`, `{sc,pc}_heff` (n × n flat, the roots' basis), `{sc,pc}_heff_vectors` (R), `{sc,pc}_heff_gaps`, `gradient_norm`, `casscf_gradient`, `inactive_gaps`, `pc_dropped`, `agreement` (with the tag's `qd_nevpt2/`), `nac` (per pair the CASSCF coupling's `total`, `numerator`, `csf`) |
| `directional`, `full` (skew H₂CO SA-3 only) | Per family a list over pairs of `central` (per step), `richardson`, `error_bar` (one per direction, or n_atom × 3 rows); `checks`; `displaced`, per component and step every family's [−h, +h] values and ‖g‖ |
| `guard`, `visibility` | `qd_nevpt2_gradient/`'s guard with `polish_passes`; each term's size against its bar |
| `brute_force_cross_check` | The ring only: `zeroth` against `brute_force/`'s along the same directions |

Same `richardson` and `error_bar` as `brute_force/`'s, the noise per family.
Every error bar is under 5e-6, a bound and not a target: under 2e-7 but
for skew H₂CO's `zeroth` (5.6e-7), the weighted case's PC `zeroth` (3.9e-6)
and PC h (3.6e-7), and the ring's `zeroth` (5.2e-7 SC, 2.3e-7 PC, a bar
widened to carry a CUDA–HIP round-off offset in its SC pair (1, 2); the
tag's README has the study). The derived `d_nev` carries h's bar over the
gap, up to 7.2e-6 on the ring's pair (1, 2). The ring's `zeroth` agrees
with `brute_force/`'s within 0.10 (SC) and 0.06 (PC) of the two bars
combined.

### The guard

`tests/pytest/test_nevpt2_gradient_reference.py` holds both directories to
this section with the standard library: each file's bytes to a pinned
SHA-256 (the data is frozen); each case's keys, pairs and orthonormal
directions; every ladder's Richardson value recomputed from its two finest
central differences and its error bars under the directory's bound (2e-7,
5e-6); each density's shape, order and off-block zero; `d_nev` against
h over the eigenvalue gap; the ring's cross-check; the phase rule above on
every case; and each case's reference energies (CASSCF roots and H_eff
eigenvalues, SC and PC) against `qd_nevpt2/`'s at 1e-7 hartree on the cases
#3272 carries (the largest miss 1.6e-11) and against `qd_nevpt2_gradient/`'s
same case on all six (its seed and directions equal).

### Regenerating

Only at the tag, from its checkout:
`UV_PROJECT_ENVIRONMENT=$PWD/.venv uv run --group tools tools/emit/qd_nevpt2_nac_reference.py [case ...]`
(a few minutes) for `brute_force/`, and
`build-hip/tools/qd_nevpt2_gradient/free-breakfast-qd-nevpt2-gradient test/gtest/data --coupling [case ...]`
on a GPU for `coupling/`. A file regenerated there is a new file here, its
pinned bytes changed with it.
