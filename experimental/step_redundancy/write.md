# The carried step's writes, a row a file

Written by `ledger.py write` from `runs/`: of `previous` (cold) and `step`
(carried), each run's files a step writes, in write order. A file's
seconds are its mtime less its step's file before it, so each row is that
file's own write as the binary's writer made it (`fb_io::npy::write_npy`,
a device array's download before it); a step's first file has no mtime
before it and is in its step's framing row, the step's `write`
(`timing.json`) less its files' span. The last column is whether the next
step's `[nevpt2_response] start = "input"` or `[casscf] start = "input"`
reads the file from its `input`, at the cited line; an unread array's
in-memory reader on the carried path (`gradient`, `nac`, `df_gradient`
read the `Output`, never the file) is named beside it. A row's seconds
are good to the clock's tick, 1 ms here.

#5411's runs: one H100 PCIe 80GB behind an x86 host, the card's lock held,
the release binary at 391cff945, one run each.

### Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT

#### `previous`: 0.750 s of writes

| Step | File | Bytes | s | GB/s | The next start |
|---|---|---|---|---|---|
| scf | `orbital_energies.npy` | 1,728 |  |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| scf | `orbitals.npy` | 320,128 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| scf | `scf.json` | 281 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| casscf | `casscf.json` | 427 |  |  | read: `steps/src/steps/casscf/record.rs:80`, `steps/src/steps/casscf/body.rs:146` |
| casscf | `casscf_orbital_energies.npy` | 1,728 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| casscf | `casscf_orbitals.npy` | 320,128 | 0.000 |  | read: `steps/src/steps/casscf/body.rs:148`, `steps/src/steps/casscf/body.rs:159`, `steps/src/steps/nevpt2/response/start.rs:290` |
| casscf | `casscf_ci.npy` | 1,016,192 | 0.001 | 1.02 | read: `steps/src/steps/casscf/body.rs:170`, `steps/src/steps/nevpt2/response/start.rs:291` |
| casscf | `casscf_rdm1.npy` | 1,728 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nevpt2_response | `nevpt2_response.json` | 4,791 |  |  | read: `steps/src/steps/nevpt2/response/start.rs:122`, `steps/src/steps/nevpt2/response/start.rs:279` |
| nevpt2_response | `nevpt2_hpq_z_orbital.npy` | 54,760 | 0.000 |  | read: `steps/src/steps/nevpt2/response/start.rs:320` |
| nevpt2_response | `nevpt2_hpq_z_ci.npy` | 1,016,192 | 0.001 | 1.02 | read: `steps/src/steps/nevpt2/response/start.rs:321` |
| nevpt2_response | `nevpt2_hpq_inactive.npy` | 320,128 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nevpt2_response | `nevpt2_hpq_adjoint_h.npy` | 320,128 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| nevpt2_response | `nevpt2_hpq_adjoint_lambda.npy` | 312,320,128 | 0.256 | 1.22 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| nevpt2_response | `nevpt2_hpq_adjoint_x.npy` | 320,128 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| nevpt2_response | `nevpt2_nac_z_orbital.npy` | 109,392 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nevpt2_response | `nevpt2_nac_z_ci.npy` | 2,032,256 | 0.002 | 1.02 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nevpt2_response | `nevpt2_nac_motion.npy` | 640,128 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/nevpt2/nac.rs:237` |
| nevpt2_response | `nevpt2_z_orbital.npy` | 109,392 | 0.000 |  | read: `steps/src/steps/nevpt2/response/start.rs:308` |
| nevpt2_response | `nevpt2_z_ci.npy` | 2,032,256 | 0.002 | 1.02 | read: `steps/src/steps/nevpt2/response/start.rs:312` |
| nevpt2_response | `nevpt2_inactive.npy` | 640,128 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nevpt2_response | `nevpt2_adjoint_h.npy` | 640,128 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| nevpt2_response | `nevpt2_adjoint_lambda.npy` | 624,640,128 | 0.484 | 1.29 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| nevpt2_response | `nevpt2_adjoint_x.npy` | 640,128 | 0.001 | 0.64 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| gradient | `gradient.json` | 1,566 |  |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| gradient | `gradient.npy` | 1,184 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nac | `nac.json` | 558 |  |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nac | `nac.npy` | 656 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| scf | its first file and the write's framing (no mtime before it) | | 0.001 | | |
| casscf | its first file and the write's framing (no mtime before it) | | 0.001 | | |
| nevpt2_response | its first file and the write's framing (no mtime before it) | | 0.001 | | |
| gradient | its first file and the write's framing (no mtime before it) | | 0.000 | | |
| nac | its first file and the write's framing (no mtime before it) | | 0.000 | | |

The response's unread files: 11, 942,622,800 bytes, 0.743 s of `previous`'s 0.747 s response write.

#### `step`: 0.679 s of writes

| Step | File | Bytes | s | GB/s | The next start |
|---|---|---|---|---|---|
| scf | `scf.json` | 281 |  |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| scf | `orbital_energies.npy` | 1,728 | 0.001 | 0.00 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| scf | `orbitals.npy` | 320,128 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| casscf | `casscf.json` | 428 |  |  | read: `steps/src/steps/casscf/record.rs:80`, `steps/src/steps/casscf/body.rs:146` |
| casscf | `casscf_orbital_energies.npy` | 1,728 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| casscf | `casscf_orbitals.npy` | 320,128 | 0.000 |  | read: `steps/src/steps/casscf/body.rs:148`, `steps/src/steps/casscf/body.rs:159`, `steps/src/steps/nevpt2/response/start.rs:290` |
| casscf | `casscf_ci.npy` | 1,016,192 | 0.001 | 1.02 | read: `steps/src/steps/casscf/body.rs:170`, `steps/src/steps/nevpt2/response/start.rs:291` |
| casscf | `casscf_rdm1.npy` | 1,728 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nevpt2_response | `nevpt2_response.json` | 4,793 |  |  | read: `steps/src/steps/nevpt2/response/start.rs:122`, `steps/src/steps/nevpt2/response/start.rs:279` |
| nevpt2_response | `nevpt2_hpq_z_orbital.npy` | 54,760 | 0.000 |  | read: `steps/src/steps/nevpt2/response/start.rs:320` |
| nevpt2_response | `nevpt2_hpq_z_ci.npy` | 1,016,192 | 0.001 | 1.02 | read: `steps/src/steps/nevpt2/response/start.rs:321` |
| nevpt2_response | `nevpt2_hpq_inactive.npy` | 320,128 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nevpt2_response | `nevpt2_hpq_adjoint_h.npy` | 320,128 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| nevpt2_response | `nevpt2_hpq_adjoint_lambda.npy` | 312,320,128 | 0.225 | 1.39 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| nevpt2_response | `nevpt2_hpq_adjoint_x.npy` | 320,128 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| nevpt2_response | `nevpt2_nac_z_orbital.npy` | 109,392 | 0.001 | 0.11 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nevpt2_response | `nevpt2_nac_z_ci.npy` | 2,032,256 | 0.002 | 1.02 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nevpt2_response | `nevpt2_nac_motion.npy` | 640,128 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/nevpt2/nac.rs:237` |
| nevpt2_response | `nevpt2_z_orbital.npy` | 109,392 | 0.000 |  | read: `steps/src/steps/nevpt2/response/start.rs:308` |
| nevpt2_response | `nevpt2_z_ci.npy` | 2,032,256 | 0.002 | 1.02 | read: `steps/src/steps/nevpt2/response/start.rs:312` |
| nevpt2_response | `nevpt2_inactive.npy` | 640,128 | 0.001 | 0.64 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nevpt2_response | `nevpt2_adjoint_h.npy` | 640,128 | 0.001 | 0.64 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| nevpt2_response | `nevpt2_adjoint_lambda.npy` | 624,640,128 | 0.440 | 1.42 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| nevpt2_response | `nevpt2_adjoint_x.npy` | 640,128 | 0.001 | 0.64 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| gradient | `gradient.json` | 1,565 |  |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| gradient | `gradient.npy` | 1,184 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nac | `nac.json` | 560 |  |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nac | `nac.npy` | 656 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| scf | its first file and the write's framing (no mtime before it) | | -0.000 | | |
| casscf | its first file and the write's framing (no mtime before it) | | 0.001 | | |
| nevpt2_response | its first file and the write's framing (no mtime before it) | | 0.001 | | |
| gradient | its first file and the write's framing (no mtime before it) | | 0.000 | | |
| nac | its first file and the write's framing (no mtime before it) | | 0.000 | | |

The response's unread files: 11, 942,622,800 bytes, 0.671 s of `step`'s 0.675 s response write.

A bulk re-write of `step`'s Λ files (`ledger.py write --bulk`: the bytes in one `write()`, then a rename), beside the binary's:

| File | Bytes | Bulk s | Bulk GB/s |
|---|---|---|---|
| `nevpt2_hpq_adjoint_lambda.npy` | 312,320,128 | 0.179 | 1.75 |
| `nevpt2_adjoint_lambda.npy` | 624,640,128 | 0.363 | 1.72 |

Acceptance (`ledger.py write`'s check):

- Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT `previous`: the file rows sum to the writes' 0.750 s within 0.003 s (bar 0.5 s): PASS
- Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT `previous`: every file marked read or unread by a cited line, 28 of 28 citations hold: PASS
- Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT `step`: the file rows sum to the writes' 0.679 s within 0.003 s (bar 0.5 s): PASS
- Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT `step`: every file marked read or unread by a cited line, 28 of 28 citations hold: PASS

### L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT

#### `previous`: 13.310 s of writes

| Step | File | Bytes | s | GB/s | The next start |
|---|---|---|---|---|---|
| scf | `scf.json` | 282 |  |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| scf | `orbitals.npy` | 2,247,328 | 0.003 | 0.75 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| scf | `orbital_energies.npy` | 4,368 | 0.001 | 0.00 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| casscf | `casscf.json` | 424 |  |  | read: `steps/src/steps/casscf/record.rs:80`, `steps/src/steps/casscf/body.rs:146` |
| casscf | `casscf_orbitals.npy` | 2,247,328 | 0.001 | 2.25 | read: `steps/src/steps/casscf/body.rs:148`, `steps/src/steps/casscf/body.rs:159`, `steps/src/steps/nevpt2/response/start.rs:290` |
| casscf | `casscf_orbital_energies.npy` | 4,368 | 0.001 | 0.00 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| casscf | `casscf_ci.npy` | 13,660,544 | 0.011 | 1.24 | read: `steps/src/steps/casscf/body.rs:170`, `steps/src/steps/nevpt2/response/start.rs:291` |
| casscf | `casscf_rdm1.npy` | 2,432 | 0.001 | 0.00 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nevpt2_response | `nevpt2_response.json` | 4,775 |  |  | read: `steps/src/steps/nevpt2/response/start.rs:122`, `steps/src/steps/nevpt2/response/start.rs:279` |
| nevpt2_response | `nevpt2_hpq_z_orbital.npy` | 349,832 | 0.000 |  | read: `steps/src/steps/nevpt2/response/start.rs:320` |
| nevpt2_response | `nevpt2_hpq_z_ci.npy` | 13,660,544 | 0.008 | 1.71 | read: `steps/src/steps/nevpt2/response/start.rs:321` |
| nevpt2_response | `nevpt2_hpq_inactive.npy` | 2,247,328 | 0.002 | 1.12 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nevpt2_response | `nevpt2_hpq_adjoint_h.npy` | 2,247,328 | 0.002 | 1.12 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| nevpt2_response | `nevpt2_hpq_adjoint_lambda.npy` | 5,793,281,728 | 3.849 | 1.51 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| nevpt2_response | `nevpt2_hpq_adjoint_x.npy` | 2,247,328 | 0.002 | 1.12 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| nevpt2_response | `nevpt2_nac_z_orbital.npy` | 699,536 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nevpt2_response | `nevpt2_nac_z_ci.npy` | 27,320,960 | 0.029 | 0.94 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nevpt2_response | `nevpt2_nac_motion.npy` | 4,494,528 | 0.007 | 0.64 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/nevpt2/nac.rs:237` |
| nevpt2_response | `nevpt2_z_orbital.npy` | 699,536 | 0.002 | 0.35 | read: `steps/src/steps/nevpt2/response/start.rs:308` |
| nevpt2_response | `nevpt2_z_ci.npy` | 27,320,960 | 0.035 | 0.78 | read: `steps/src/steps/nevpt2/response/start.rs:312` |
| nevpt2_response | `nevpt2_inactive.npy` | 4,494,528 | 0.005 | 0.90 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nevpt2_response | `nevpt2_adjoint_h.npy` | 4,494,528 | 0.004 | 1.12 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| nevpt2_response | `nevpt2_adjoint_lambda.npy` | 11,586,563,328 | 9.339 | 1.24 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| nevpt2_response | `nevpt2_adjoint_x.npy` | 4,494,528 | 0.004 | 1.12 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| gradient | `gradient.json` | 1,563 |  |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| gradient | `gradient.npy` | 3,056 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nac | `nac.json` | 557 |  |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nac | `nac.npy` | 1,592 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| scf | its first file and the write's framing (no mtime before it) | | -0.000 | | |
| casscf | its first file and the write's framing (no mtime before it) | | 0.002 | | |
| nevpt2_response | its first file and the write's framing (no mtime before it) | | 0.003 | | |
| gradient | its first file and the write's framing (no mtime before it) | | 0.000 | | |
| nac | its first file and the write's framing (no mtime before it) | | 0.000 | | |

The response's unread files: 11, 17,432,585,648 bytes, 13.243 s of `previous`'s 13.291 s response write.

#### `step`: 12.641 s of writes

| Step | File | Bytes | s | GB/s | The next start |
|---|---|---|---|---|---|
| scf | `scf.json` | 282 |  |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| scf | `orbital_energies.npy` | 4,368 | 0.003 | 0.00 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| scf | `orbitals.npy` | 2,247,328 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| casscf | `casscf.json` | 427 |  |  | read: `steps/src/steps/casscf/record.rs:80`, `steps/src/steps/casscf/body.rs:146` |
| casscf | `casscf_orbital_energies.npy` | 4,368 | 0.002 | 0.00 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| casscf | `casscf_orbitals.npy` | 2,247,328 | 0.000 |  | read: `steps/src/steps/casscf/body.rs:148`, `steps/src/steps/casscf/body.rs:159`, `steps/src/steps/nevpt2/response/start.rs:290` |
| casscf | `casscf_ci.npy` | 13,660,544 | 0.008 | 1.71 | read: `steps/src/steps/casscf/body.rs:170`, `steps/src/steps/nevpt2/response/start.rs:291` |
| casscf | `casscf_rdm1.npy` | 2,432 | 0.001 | 0.00 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nevpt2_response | `nevpt2_response.json` | 4,772 |  |  | read: `steps/src/steps/nevpt2/response/start.rs:122`, `steps/src/steps/nevpt2/response/start.rs:279` |
| nevpt2_response | `nevpt2_hpq_z_orbital.npy` | 349,832 | 0.001 | 0.35 | read: `steps/src/steps/nevpt2/response/start.rs:320` |
| nevpt2_response | `nevpt2_hpq_z_ci.npy` | 13,660,544 | 0.011 | 1.24 | read: `steps/src/steps/nevpt2/response/start.rs:321` |
| nevpt2_response | `nevpt2_hpq_inactive.npy` | 2,247,328 | 0.002 | 1.12 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nevpt2_response | `nevpt2_hpq_adjoint_h.npy` | 2,247,328 | 0.002 | 1.12 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| nevpt2_response | `nevpt2_hpq_adjoint_lambda.npy` | 5,793,281,728 | 3.481 | 1.66 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| nevpt2_response | `nevpt2_hpq_adjoint_x.npy` | 2,247,328 | 0.001 | 2.25 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| nevpt2_response | `nevpt2_nac_z_orbital.npy` | 699,536 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nevpt2_response | `nevpt2_nac_z_ci.npy` | 27,320,960 | 0.017 | 1.61 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nevpt2_response | `nevpt2_nac_motion.npy` | 4,494,528 | 0.002 | 2.25 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/nevpt2/nac.rs:237` |
| nevpt2_response | `nevpt2_z_orbital.npy` | 699,536 | 0.000 |  | read: `steps/src/steps/nevpt2/response/start.rs:308` |
| nevpt2_response | `nevpt2_z_ci.npy` | 27,320,960 | 0.017 | 1.61 | read: `steps/src/steps/nevpt2/response/start.rs:312` |
| nevpt2_response | `nevpt2_inactive.npy` | 4,494,528 | 0.003 | 1.50 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nevpt2_response | `nevpt2_adjoint_h.npy` | 4,494,528 | 0.002 | 2.25 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| nevpt2_response | `nevpt2_adjoint_lambda.npy` | 11,586,563,328 | 9.079 | 1.28 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| nevpt2_response | `nevpt2_adjoint_x.npy` | 4,494,528 | 0.004 | 1.12 | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`); in memory, `steps/src/steps/casscf/gradient/shared.rs:71` |
| gradient | `gradient.json` | 1,563 |  |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| gradient | `gradient.npy` | 3,056 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nac | `nac.json` | 559 |  |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| nac | `nac.npy` | 1,592 | 0.000 |  | unread (`steps/src/steps/nevpt2/response/start.rs:279`–`321`, `steps/src/steps/casscf/body.rs:146`–`170`; `load = true` alone, `steps/src/files.rs:329`) |
| scf | its first file and the write's framing (no mtime before it) | | 0.000 | | |
| casscf | its first file and the write's framing (no mtime before it) | | 0.001 | | |
| nevpt2_response | its first file and the write's framing (no mtime before it) | | 0.003 | | |
| gradient | its first file and the write's framing (no mtime before it) | | 0.000 | | |
| nac | its first file and the write's framing (no mtime before it) | | 0.000 | | |

The response's unread files: 11, 17,432,585,648 bytes, 12.593 s of `step`'s 12.625 s response write.

A bulk re-write of `step`'s Λ files (`ledger.py write --bulk`: the bytes in one `write()`, then a rename), beside the binary's:

| File | Bytes | Bulk s | Bulk GB/s |
|---|---|---|---|
| `nevpt2_hpq_adjoint_lambda.npy` | 5,793,281,728 | 3.332 | 1.74 |
| `nevpt2_adjoint_lambda.npy` | 11,586,563,328 | 6.771 | 1.71 |

Acceptance (`ledger.py write`'s check):

- L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT `previous`: the file rows sum to the writes' 13.310 s within 0.005 s (bar 0.5 s): PASS
- L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT `previous`: every file marked read or unread by a cited line, 28 of 28 citations hold: PASS
- L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT `step`: the file rows sum to the writes' 12.641 s within 0.006 s (bar 0.5 s): PASS
- L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT `step`: every file marked read or unread by a cited line, 28 of 28 citations hold: PASS
