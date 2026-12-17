# Ethylene's DF-SA3-CASSCF(4,4) at the loop points: three local minima (#4384)

At #4332's loop point 03, `../cas44/` follows one SA-CASSCF solution, and
PySCF's polished solution (`../cut/`, #4353) is a different one. Its roots 0
and 1 are 1.7e-3 Eh lower; root 2 is 2.9e-3 Eh higher.

## Finding

**Not a solver defect: there are three local minima, and they differ in their
active space.** All three keep the π/π* pair (the RHF's HOMO and LUMO, occupied
1.00/1.00). They differ in the weakly correlated pair, occupied 1.98 and 0.02.
That pair moves the SA energy only by a few 1e-4 Eh, so the surface has several
minima within 3.1e-4 Eh of each other.

| solution at loop point 03 | how reached | SA energy (Eh) | roots (Eh) | ‖g‖ | orbital Hessian, lowest three | the 1.98 / 0.02 natural orbitals, mostly |
|---|---|---|---|---|---|---|
| **chain** (#4332's loop) | the default start at the CAS(2,2) MECI (`close0`), carried by `input` through `close1`, `close2` to the loop | −77.886640 | −77.901524, −77.901334, −77.857063 | 7e-9 | 0.026, 0.045, 0.045 | RHF 3/4 (ε −0.77, −0.60) / RHF 10, 14 |
| **pyscf** | the generator's mc1step from the RHF, polished | −77.886782 | −77.903226, −77.902999, −77.854121 | 5e-11 | 0.028, 0.030, 0.031 | RHF 6/5 (ε −0.56, −0.58) / RHF 19, 20 |
| **default** | the tree's default start (`[casscf] start = "scf"`) at point 03 itself | **−77.886945** | −77.903498, −77.903077, −77.854259 | 6e-9 | 0.029, 0.030, 0.032 | RHF 6/5 / RHF 20, 19 |

- **Each is a minimum.** The orbital Hessian, with the CI held (`gen_g_hop`,
  doubled), is positive at each solution. Its lowest eigenvalue is 0.026 to
  0.029; there is no saddle.
- **The active spaces differ.** The singular values of the active-space overlap
  are, against `pyscf`: chain (1.00, 1.00, 0.026, 0.018) and default (1.00,
  1.00, 0.105, 0.020).
- **The solver is right.** Started from PySCF's orbitals (`[casscf] start =
  "input"`, `conv_tol_grad` 1e-10), the tree converges in 2 macro iterations to
  SA −77.8867819744, against PySCF's −77.8867819744. That is 3e-11 Eh apart, and
  every root agrees to 1e-10.
- **What the default start finds depends on the geometry.**
  - At the CAS(2,2) MECI (`meci.xyz` = `close0.xyz`), the default start from the
    SCF finds the chain's family: SA −77.885487 in 26 to 33 macro iterations.
    The loop carries that solution from point to point.
  - At loop point 03, the same default start finds the lowest of the three
    (−77.886945).
  - PySCF's mc1step from the same RHF stops at a third.
  - Which σ pair the first TRAH steps leave active is decided by the start, not
    by the energy, since the pairs are nearly degenerate.

So the #4332 loop is a valid, smooth solution family. It is not the lowest at
these points. A loop started from the lowest would need every point carried
from a point-03-like start, and #4353's thin Sir mode belongs to the chain's
family. Whether to restart the loop is a guess change, so it goes to the
coordinator first: this study changes no start and no code.

## Commands

From the repository root. PySCF ran on the host (about 70 s). The tree ran on
the gfx1200, in short holds, with a release build at 27c1c461d.

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \
        experimental/invariant_nevpt2/systems/ethylene_meci/solutions/solutions.py \
        loop0.02_03 <tree run output dir> <out dir>
    free-breakfast <out dir>/from_pyscf.toml   # loop0.02_03.energy.toml with
        # input = "pyscf_start", conv_tol_grad = 1e-10
    free-breakfast default.toml                # loop0.02_03.energy.toml with no
        # input and no start, conv_tol_grad = 1e-10

The tree run output directory is the `free-breakfast` output of
`../cas44/runs/loop0.02_03.energy.toml`, after its chain. The natural orbitals'
RHF characters (the table's last column) come from projecting each solution's
SA natural orbitals on the RHF's canonical orbitals.
