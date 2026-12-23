# pairs — the crude and fine passes and the pair classes

`src/pairs.rs` (#5735), checked by `tests/pairs.rs`: paper II's two-pass
classification, over mp2's pipeline stages (`../../mp2/notes/energy.md`,
"The stages").

## The passes

| Step | Thresholds | A pair leaves as | Its energy |
|---|---|---|---|
| dipole prescreening | `t_cut_pre`, `t_cut_do_ij` | prescreened | `ΔE_DIP` |
| crude pass over the rest | `t_cut_do` × `crude_do_scale`, `t_cut_mkn` × `crude_mkn_scale` | dropped, below `t_cut_pairs_mp2` | `ΔE_crude` |
| fine pass over the rest | the plain ones | weak, when its crude or its fine energy is below `t_cut_pairs` | `E_weak` |
| | | strong, otherwise | CCSD |

A pair's energy in both passes is the semicanonical local MP2 one
(SC-LMP2): `t = −K / (ε_a + ε_b − F_ii − F_jj)` in the pair domain's
quasi-canonical PAOs, with no coupling between pairs. The fine pass builds
its maps, `(i μ̃|K)`, domains and PNOs over strong and weak pairs together,
since the CCSD residual couples the two.

## Decisions

- **A diagonal pair is always strong**, whatever its energy: the singles
  live in its PNOs.
- **A pair the crude pass called weak stays weak**, even if its fine energy
  is past `t_cut_pairs`, as the issue has it: strong needs both.
- **A weak pair's energy is the full-PAO one**, `energy_pao`, so it has no
  PNO truncation error and no `ΔE_PNO` of its own. Its amplitudes, which
  the strong pairs' residuals read, are the semicanonical ones in its PNOs.
- **No pass is skipped at zero thresholds**, where the crude and the fine
  pass are the same computation.

## Octane and butane at the defaults

| | Prescreened | Dropped | Weak | Strong (diagonal) | `ΔE_crude` | `E_weak` | `ΔE_PNO` | PNOs, strong / weak |
|---|---|---|---|---|---|---|---|---|
| butane | 0 | 0 | 9 | 82 (13) | 0 | −2.780e-4 | −4.956e-4 | 22.5 / 7.4 |
| octane | 0 | 88 | 47 | 190 (25) | −3.032e-4 | −1.360e-3 | −1.220e-3 | 21.9 / 7.1 |

The pair energies at zero thresholds are the dense ones to 8.8e-14. The
60-bohr dimer's 16 intermolecular pairs all leave at the prescreening:
their dipole sum is −3.347e-10 Eh, the golden's.
