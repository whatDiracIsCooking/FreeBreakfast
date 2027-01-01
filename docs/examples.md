# The examples

## Running one

A calculation is one TOML config, and `examples/` holds one for each
calculation the `fbf` binary can run. Each opens with a comment
saying what it computes and which files it writes, and carries its keys with
their defaults and what each one does. `fb-steps`' tests plan every one of
them, and run `rhf.toml` and `qd_nevpt2_dw_nac.toml` on the push gate and the
rest in the nightly ([`testing.md`](testing.md), "Levels: how much of the DAG
a test covers").

```sh
cargo run -p fb-steps --release --bin fbf -- examples/<config>.toml
```

A run writes its files into `fbf_output`, beside the config.

## The calculations

| Calculation | Example |
|---|---|
| Density-fitted RHF and ROHF energies, from a SAD guess | `rhf.toml`, `rohf.toml` |
| RHF and ROHF over the conventional four-index ERI | `conventional_rhf.toml`, `conventional_rohf.toml` |
| Analytic DF-RHF nuclear gradient | `gradient.toml` |
| Analytic DF-RHF Hessian and harmonic frequencies | `hessian.toml` |
| Analytic DF-RHF cubic force constants, Cartesian and in the normal modes | `cubic.toml` |
| Closed-shell DF-MP2 energy over the SCF's own fit, frozen core by default | `mp2.toml` |
| Closed-shell DF-MP2 analytic nuclear gradient over the SCF's own fit, frozen core included | `mp2_gradient.toml` |
| Closed-shell DF-MP2 analytic Hessian and harmonic frequencies over the SCF's own fit, frozen core included | `mp2_hessian.toml` |
| Closed-shell DF-CCSD energy over the SCF's own fit through the MO store, t1-dressed, frozen core by default | `ccsd.toml` |
| Closed-shell DF-CCSD analytic nuclear gradient over the SCF's own fit, Λ over the t1-dressed blocks, frozen core included | `ccsd_gradient.toml` |
| Closed-shell DF-CCSD analytic Hessian and harmonic frequencies over the SCF's own fit, frozen core included | `ccsd_hessian.toml` |
| Closed-shell DF-EOM-EE-CCSD singlet excitation energies over the DF-CCSD amplitudes, by Davidson, and their oscillator strengths | `eom_ccsd.toml`, `eom_ccsd_properties.toml` |
| DF-CASCI over the RHF or ROHF orbitals, an active space by index, the lowest roots of the molecule's spin | `casci.toml` |
| DF-RASCI: the CASCI over a restricted active space, RAS1, RAS2 and RAS3 at most `max_holes` holes in RAS1 and `max_electrons` electrons in RAS3 | `rasci.toml` |
| Core-excited states from a DF-RASSCF ground state: the DF-RASCI under `min_holes`, its transition dipoles | `hexs_ground.toml`, then `hexs.toml` |
| State-specific, state-averaged and dynamically weighted DF-RASSCF: the CASSCF over a restricted active space, with the rotations across its subspaces, from the RHF or ROHF orbitals or an earlier run's | `rasscf.toml`, `rasscf_sa.toml`, `rasscf_dw.toml` |
| State-specific, state-averaged and dynamically weighted DF-CASSCF from the RHF or ROHF orbitals, or from an earlier run's, an active space by index | `casscf.toml`, `casscf_sa.toml`, `casscf_dw.toml` |
| Analytic nuclear gradient of a state-specific DF-CASSCF over the SCF's own fit, from the RHF or ROHF orbitals | `casscf_gradient.toml` |
| Analytic nuclear gradient of one root of a state-averaged DF-CASSCF at any fixed weights, its Z-vector first | `casscf_sa_gradient.toml` |
| Analytic nuclear gradient of one root of a dynamically weighted DF-CASSCF, one Z-vector a root and the weights' correction | `casscf_dw_gradient.toml` |
| Nonadiabatic coupling ⟨I\|∂J/∂R⟩ between two roots of a state-averaged DF-CASSCF at fixed weights, with PySCF's `mult_ediff` and `use_etfs` | `casscf_nac.toml` |
| Nonadiabatic coupling between two roots of a dynamically weighted DF-CASSCF, the weights' correction in its Z-vector | `casscf_dw_nac.toml` |
| Analytic nuclear Hessian, harmonic frequencies and IR intensities of a state-specific DF-CASSCF over the SCF's own fit, its CP-CASSCF columns and the field's one block solve | `casscf_hessian.toml` |
| Analytic nuclear Hessian, harmonic frequencies and IR intensities of one root of a state-averaged DF-CASSCF at fixed weights, its Z-vector first | `casscf_sa_hessian.toml` |
| Analytic nuclear Hessian and harmonic frequencies of one root of a dynamically weighted DF-CASSCF, its CP columns by Woodbury and the weights' W′ and W″ corrections | `casscf_dw_hessian.toml` |
| Analytic cubic force constants of one root of a state-specific DF-CASSCF, Cartesian and in the normal modes | `casscf_cubic.toml` |
| The same of one root of a state-averaged DF-CASSCF at weights that differ, its z^x beside the Hessian's CP columns | `casscf_sa_cubic.toml` |
| The same with two weights alike, their pair eliminated beside a rotating root | `casscf_sa_equal_cubic.toml` |
| The same of one root of a dynamically weighted DF-CASSCF, eq. dw's sum over each root's third derivative and path scalars | `casscf_dw_cubic.toml` |
| Analytic cubic force constants of the SC- or PC-NEVPT2 energy of a one-root DF-CASSCF, all-electron, Cartesian and in the NEVPT2 Hessian's normal modes, over the Hessian's tangents and one set of first-order multiplier responses, PC's every part at the Hessian's floor | `nevpt2_cubic.toml`, `nevpt2_pc_cubic.toml` |
| The same of one SC- or PC-QD-NEVPT2 state of a state-averaged DF-CASSCF at unequal weights, term (i) and the eigenvalue's terms in every pair's couplings | `qd_nevpt2_cubic.toml`, `qd_nevpt2_pc_cubic.toml` |
| The same at equal weights, a ζ for every pair of roots | `qd_nevpt2_equal_cubic.toml`, `qd_nevpt2_pc_equal_cubic.toml` |
| The same at dynamic weights, their tangents ẇ and multiplier μ beside | `qd_nevpt2_dw_cubic.toml`, `qd_nevpt2_pc_dw_cubic.toml` |
| SC- and PC-NEVPT2 of every root of a DF-CASSCF or a DF-CASCI, closed or open shell, and the SC- and PC-QD-NEVPT2 effective Hamiltonian of a state-averaged DF-CASSCF's roots, each root's perturber space its own or one for all, over the SCF's own fit, frozen core optional | `nevpt2.toml`, `nevpt2_casci.toml`, `nevpt2_open_shell.toml`, `qd_nevpt2.toml`, `qd_nevpt2_dw.toml`, `qd_nevpt2_uniform.toml`, `qd_nevpt2_dw_uniform.toml` |
| The PC-QD-NEVPT2 energies with the classes over the natural auxiliary functions | `qd_nevpt2_naf.toml` |
| Analytic nuclear gradient of the SC- or PC-NEVPT2 energy of a one-root DF-CASSCF, or of one SC- or PC-QD-NEVPT2 state of a state-averaged or dynamically weighted DF-CASSCF, closed or open shell, its Lagrangian's one Z-vector and one derivative pass, frozen core optional | `nevpt2_gradient.toml`, `qd_nevpt2_gradient.toml`, `qd_nevpt2_dw_gradient.toml`, `qd_nevpt2_uniform_gradient.toml` |
| Analytic nuclear Hessian and harmonic frequencies of the SC- or PC-NEVPT2 energy of a one-root DF-CASSCF, or of one SC- or PC-QD-NEVPT2 state of a state-averaged or dynamically weighted DF-CASSCF, closed or open shell, all-electron, over the gradient's own multipliers and the CASSCF Hessian's CP columns | `nevpt2_hessian.toml`, `qd_nevpt2_hessian.toml`, `qd_nevpt2_dw_hessian.toml`, `qd_nevpt2_uniform_hessian.toml` |
| Derivative coupling ⟨P\|∂Q/∂R⟩ between two SC- or PC-QD-NEVPT2 states of a state-averaged or dynamically weighted DF-CASSCF, closed or open shell, h_PQ, d^CAS and d^PT2 apart or summed, with `mult_ediff` and `use_etfs`; beside one or several QD states' gradients in one run, one Lagrangian point for all | `qd_nevpt2_nac.toml`, `qd_nevpt2_dw_nac.toml`, `qd_nevpt2_gradient_nac.toml`, `qd_nevpt2_roots_nac.toml`, `qd_nevpt2_uniform_nac.toml` |
| The state-specific, fully internally contracted CASPT2 of every root of a DF-CASSCF or a DF-CASCI over the SCF's own fit, with the real and imaginary shifts and the IPEA shift, frozen core optional | `caspt2.toml`, `caspt2_casci.toml` |
| Analytic nuclear gradient of the state-specific CASPT2 energy of a one-root DF-CASSCF, with either shift, frozen core optional | `caspt2_gradient.toml` |
| Analytic nuclear gradient of one root's state-specific CASPT2 energy of a state-averaged DF-CASSCF, at equal, fixed or dynamic weights | `caspt2_sa_gradient.toml` |
| Analytic nuclear gradients of one or several XMS-CASPT2 states of a state-averaged DF-CASSCF at fixed weights, closed or open shell, and of one state at dynamic weights; XDW- and RMS-CASPT2's the same | `xms_caspt2_gradient.toml`, `caspt2_doublet_gradient.toml`, `xms_caspt2_dw_gradient.toml`, `xdw_caspt2_gradient.toml` |
| Derivative coupling ⟨P\|∂Q/∂R⟩ between two XMS-CASPT2 states of a state-averaged or dynamically weighted DF-CASSCF, closed or open shell, h_PQ, d^CAS, d^XMS and d^PT2 apart or summed; between two XDW- or RMS-CASPT2 ones the same | `xms_caspt2_nac.toml`, `xms_caspt2_dw_nac.toml` |
| The state-specific RASPT2 of a DF-RASSCF's root, H0 over the active Fock zeroed between the RAS subspaces, the internal space omitted | `raspt2.toml` |
| XMS-RASPT2 of a state-averaged DF-RASSCF's two roots at equal weights, U over the average's Fock whole, H0 over it zeroed between the RAS subspaces, H_eff over the rotated roots | `xms_raspt2.toml` |
| XMS-CASPT2 of a state-averaged DF-CASSCF's two roots at equal weights, closed or open shell, and XDW-CASPT2 over a dynamically weighted one, H_eff over the rotated roots | `xms_caspt2.toml`, `caspt2_doublet.toml`, `xdw_caspt2_dw.toml` |
| RHF stability check, singlet and triplet | `stability.toml` |
| Multipole moments of the SCF density through the octupole | `multipoles.toml` |
| Pipek-Mezey localization of the occupied orbitals | `localization.toml` |
| Spin-resolved IAO populations and charges of high-spin [FeCl₆]³⁻, and Fe's d-block occupations and oxidation state | `population.toml` |
| Mixed-precision SCF: fp32 J/K calls first, then fp64 | `mixed.toml` |
| A run's resources written out: its GPUs, threads, memory caps and the ERI's buffer | `resources.toml` |
| A run split over two or more GPUs | `two_gpus.toml` |
| One step alone, its files loadable by a later run | `overlap.toml`, `guess.toml` |
