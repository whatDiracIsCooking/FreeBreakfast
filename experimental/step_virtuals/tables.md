# The tables

Written by `virtuals.py page` from `virtuals.json`;
[`README.md`](README.md) reads them. Every run is one card's: the
gfx1200, HIP, at e30e0c360, a cut's with `virtuals.patch`
on it. A difference is against the same cut's run at k = 0.

## Checks

- PSB3 SA3-CAS(6,6), QD states 0 and 1, canonical, k = 0 against the unpatched run: the QD energies 8.5e-14 hartree against 1e-12, the classes 5.9e-15: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, canonical, 5 %: Si and Sij, which have no external index, move 8.9e-15 hartree; no class gains energy: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, canonical, 10 %: Si and Sij, which have no external index, move 6.8e-15 hartree; no class gains energy: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, canonical, 20 %: Si and Sij, which have no external index, move 7.1e-15 hartree; no class gains energy: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, canonical, 30 %: Si and Sij, which have no external index, move 9.1e-15 hartree; no class gains energy: pass
- PSB3 SA3-CAS(6,6), QD states 0 and 1, canonical, 40 %: Si and Sij, which have no external index, move 3.3e-15 hartree; no class gains energy: pass
- Decapentaene SA2-CAS(10,10), canonical, k = 0 against the unpatched run: the QD energies 0.0e+00 hartree against 1e-12, the classes 4.7e-15: pass
- Decapentaene SA2-CAS(10,10), canonical, 5 %: Si and Sij, which have no external index, move 4.3e-18 hartree; no class gains energy: pass
- Decapentaene SA2-CAS(10,10), canonical, 10 %: Si and Sij, which have no external index, move 1.1e-17 hartree; no class gains energy: pass
- Decapentaene SA2-CAS(10,10), canonical, 20 %: Si and Sij, which have no external index, move 5.4e-17 hartree; no class gains energy: pass
- Decapentaene SA2-CAS(10,10), canonical, 30 %: Si and Sij, which have no external index, move 1.2e-17 hartree; no class gains energy: pass
- Decapentaene SA2-CAS(10,10), canonical, 40 %: Si and Sij, which have no external index, move 2.1e-17 hartree; no class gains energy: pass
- The L-RSB geometry at SA2-CAS(10,10), canonical, k = 0 against the unpatched run: the QD energies 2.3e-13 hartree against 1e-12, the classes 1.6e-14: pass
- The L-RSB geometry at SA2-CAS(10,10), canonical, 5 %: Si and Sij, which have no external index, move 9.7e-17 hartree; no class gains energy: pass
- The L-RSB geometry at SA2-CAS(10,10), canonical, 10 %: Si and Sij, which have no external index, move 1.0e-16 hartree; no class gains energy: pass
- The L-RSB geometry at SA2-CAS(10,10), canonical, 20 %: Si and Sij, which have no external index, move 1.8e-16 hartree; no class gains energy: pass
- The L-RSB geometry at SA2-CAS(10,10), canonical, 30 %: Si and Sij, which have no external index, move 6.9e-17 hartree; no class gains energy: pass
- The L-RSB geometry at SA2-CAS(10,10), canonical, 40 %: Si and Sij, which have no external index, move 1.2e-16 hartree; no class gains energy: pass

## PSB3 SA3-CAS(6,6), QD states 0 and 1: 99 virtuals

| Cut | Share | k | Last kept, first dropped, hartree | E0, hartree | E1, hartree | E2, hartree | ΔE0, mhartree | ΔE1, mhartree | ΔE2, mhartree | Gap 0–1, hartree | Gap 0–2, hartree | Δgap 0–1, meV | Δgap 0–2, meV | H_eff's element 0, 1, mhartree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical | 0 % | 0 |  | -248.95519507 | -248.95518643 | -248.83172779 | +0.000 | +0.000 | +0.000 | 0.0000086 | 0.1234673 | +0.000 | +0.000 | 0.0545 |
| Canonical | 5 % | 5 | 2.798, 2.847 | -248.93142711 | -248.93070160 | -248.80796727 | +23.768 | +24.485 | +23.761 | 0.0007255 | 0.1234598 | +19.507 | -0.202 | 0.0646 |
| Canonical | 10 % | 10 | 2.464, 2.486 | -248.90660846 | -248.90501296 | -248.78311278 | +48.587 | +50.173 | +48.615 | 0.0015955 | 0.1234957 | +43.181 | +0.773 | 0.0703 |
| Canonical | 20 % | 20 | 2.158, 2.219 | -248.85899371 | -248.85563450 | -248.73536741 | +96.201 | +99.552 | +96.360 | 0.0033592 | 0.1236263 | +91.174 | +4.327 | 0.0552 |
| Canonical | 30 % | 30 | 1.821, 1.853 | -248.81390310 | -248.81044016 | -248.68962900 | +141.292 | +144.746 | +142.099 | 0.0034629 | 0.1242741 | +93.996 | +21.955 | 0.1513 |
| Canonical | 40 % | 40 | 1.613, 1.634 | -248.76090392 | -248.75628959 | -248.63651170 | +194.291 | +198.897 | +195.216 | 0.0046143 | 0.1243922 | +125.327 | +25.169 | 0.1390 |

The walks and the run:

| Run | k | The walks forward, s | of k = 0 | Slabs, calls, s | Solves, calls, s | MO blocks, s | The step, s | The run, s | Plan's peak | Load |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unpatched | 0 | 0.41 | 100 % | 78, 0.01 | 63, 0.14 | 0.01 | 0.47 | 2.4 | 561.07 MiB | 11.5 |
| Canonical, 0 % | 0 | 0.42 | 100 % | 78, 0.01 | 63, 0.14 | 0.01 | 0.48 | 2.4 | 561.07 MiB | 11.7 |
| Canonical, 5 % | 5 | 0.43 | 102 % | 78, 0.01 | 63, 0.14 | 0.01 | 0.50 | 2.6 | 554.46 MiB | 11.0 |
| Canonical, 10 % | 10 | 0.37 | 89 % | 78, 0.01 | 63, 0.14 | 0.01 | 0.43 | 2.3 | 548.14 MiB | 11.0 |
| Canonical, 20 % | 20 | 0.36 | 85 % | 78, 0.01 | 63, 0.14 | 0.01 | 0.43 | 2.4 | 536.33 MiB | 10.7 |
| Canonical, 30 % | 30 | 0.30 | 71 % | 78, 0.01 | 63, 0.14 | 0.01 | 0.36 | 2.3 | 525.66 MiB | 10.5 |
| Canonical, 40 % | 40 | 0.25 | 60 % | 78, 0.01 | 63, 0.13 | 0.01 | 0.31 | 2.1 | 516.12 MiB | 10.3 |

Root 0's classes that move: hartree at k = 0, then
the change in mhartree:

| Cut | Share | Sr | Sijrs | Sijr | Srsi | Srs | Sir | Correlation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical | 0 % | -0.010054 | -0.435207 | -0.033366 | -0.159602 | -0.015652 | -0.117282 | -0.776449 |
| Canonical | 5 % | +0.006 | +18.155 | +0.069 | +3.728 | +0.572 | +1.231 | +23.760 |
| Canonical | 10 % | +0.031 | +36.293 | +0.543 | +8.577 | +1.058 | +2.076 | +48.579 |
| Canonical | 20 % | +0.076 | +67.621 | +1.972 | +20.199 | +2.328 | +3.998 | +96.193 |
| Canonical | 30 % | +0.230 | +95.643 | +3.431 | +31.981 | +3.423 | +6.578 | +141.285 |
| Canonical | 40 % | +0.531 | +130.453 | +4.890 | +43.082 | +4.587 | +10.739 | +194.283 |

Root 1's classes that move: hartree at k = 0, then
the change in mhartree:

| Cut | Share | Sr | Sijrs | Sijr | Srsi | Srs | Sir | Correlation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical | 0 % | -0.024711 | -0.435207 | -0.033459 | -0.161458 | -0.024269 | -0.146958 | -0.836443 |
| Canonical | 5 % | +0.010 | +18.155 | +0.082 | +4.104 | +0.997 | +1.140 | +24.487 |
| Canonical | 10 % | +0.064 | +36.293 | +0.454 | +9.445 | +1.843 | +2.071 | +50.170 |
| Canonical | 20 % | +0.198 | +67.621 | +1.640 | +22.114 | +3.943 | +4.022 | +99.537 |
| Canonical | 30 % | +0.413 | +95.643 | +3.229 | +33.254 | +5.704 | +6.491 | +144.734 |
| Canonical | 40 % | +1.086 | +130.453 | +4.653 | +44.678 | +7.507 | +10.491 | +198.869 |

Root 2's classes that move: hartree at k = 0, then
the change in mhartree:

| Cut | Share | Sr | Sijrs | Sijr | Srsi | Srs | Sir | Correlation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical | 0 % | -0.010044 | -0.435207 | -0.033957 | -0.163834 | -0.014036 | -0.106503 | -0.768470 |
| Canonical | 5 % | +0.007 | +18.155 | +0.068 | +3.769 | +0.569 | +1.198 | +23.766 |
| Canonical | 10 % | +0.030 | +36.293 | +0.540 | +8.694 | +1.042 | +2.027 | +48.626 |
| Canonical | 20 % | +0.074 | +67.621 | +1.970 | +20.525 | +2.273 | +3.920 | +96.384 |
| Canonical | 30 % | +0.236 | +95.643 | +3.462 | +32.898 | +3.240 | +6.639 | +142.118 |
| Canonical | 40 % | +0.531 | +130.453 | +4.950 | +44.332 | +4.306 | +10.680 | +195.252 |

## Decapentaene SA2-CAS(10,10): 159 virtuals

| Cut | Share | k | Last kept, first dropped, hartree | E0, hartree | E1, hartree | ΔE0, mhartree | ΔE1, mhartree | Gap 0–1, hartree | Δgap 0–1, meV | H_eff's element 0, 1, mhartree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical | 0 % | 0 |  | -386.96247305 | -386.79804182 | +0.000 | +0.000 | 0.1644312 | +0.000 | -2.0609 |
| Canonical | 5 % | 8 | 3.063, 3.069 | -386.93463138 | -386.77015890 | +27.842 | +27.883 | 0.1644725 | +1.123 | -2.0614 |
| Canonical | 10 % | 16 | 2.634, 2.636 | -386.90085679 | -386.73634545 | +61.616 | +61.696 | 0.1645113 | +2.180 | -2.0758 |
| Canonical | 20 % | 32 | 2.366, 2.394 | -386.83120568 | -386.66640750 | +131.267 | +131.634 | 0.1647982 | +9.985 | -2.1826 |
| Canonical | 30 % | 48 | 2.007, 2.028 | -386.75611320 | -386.59056999 | +206.360 | +207.472 | 0.1655432 | +30.259 | -2.2391 |
| Canonical | 40 % | 64 | 1.784, 1.808 | -386.66798019 | -386.50195567 | +294.493 | +296.086 | 0.1660245 | +43.356 | -2.3452 |

The walks and the run:

| Run | k | The walks forward, s | of k = 0 | Slabs, calls, s | Solves, calls, s | MO blocks, s | The step, s | The run, s | Plan's peak | Load |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unpatched | 0 | 2.99 | 100 % | 36, 0.02 | 28, 1.83 | 0.03 | 3.38 | 6.0 | 2.02 GiB | 6.9 |
| Canonical, 0 % | 0 | 3.01 | 100 % | 36, 0.03 | 28, 1.82 | 0.04 | 3.40 | 5.7 | 2.02 GiB | 6.1 |
| Canonical, 5 % | 8 | 2.89 | 96 % | 36, 0.02 | 28, 1.82 | 0.04 | 3.28 | 5.5 | 2.00 GiB | 3.1 |
| Canonical, 10 % | 16 | 2.79 | 93 % | 36, 0.02 | 28, 1.82 | 0.04 | 3.18 | 5.3 | 1.99 GiB | 2.0 |
| Canonical, 20 % | 32 | 2.60 | 87 % | 36, 0.02 | 28, 1.81 | 0.03 | 2.99 | 5.2 | 1.99 GiB | 1.9 |
| Canonical, 30 % | 48 | 2.40 | 80 % | 36, 0.02 | 28, 1.77 | 0.03 | 2.78 | 4.8 | 1.98 GiB | 1.8 |
| Canonical, 40 % | 64 | 2.26 | 75 % | 36, 0.01 | 28, 1.77 | 0.03 | 2.64 | 4.8 | 1.97 GiB | 1.7 |

Root 0's classes that move: hartree at k = 0, then
the change in mhartree:

| Cut | Share | Sr | Sijrs | Sijr | Srsi | Srs | Sir | Correlation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical | 0 % | -0.011912 | -0.704696 | -0.040102 | -0.243624 | -0.028134 | -0.195500 | -1.229703 |
| Canonical | 5 % | +0.000 | +23.424 | +0.000 | +3.238 | +0.190 | +0.990 | +27.842 |
| Canonical | 10 % | +0.000 | +51.474 | +0.000 | +7.280 | +0.505 | +2.357 | +61.617 |
| Canonical | 20 % | +0.073 | +101.082 | +1.464 | +21.299 | +1.561 | +5.792 | +131.270 |
| Canonical | 30 % | +0.211 | +148.290 | +3.790 | +39.452 | +3.665 | +10.956 | +206.364 |
| Canonical | 40 % | +0.878 | +204.138 | +6.590 | +59.794 | +5.877 | +17.223 | +294.500 |

Root 1's classes that move: hartree at k = 0, then
the change in mhartree:

| Cut | Share | Sr | Sijrs | Sijr | Srsi | Srs | Sir | Correlation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical | 0 % | -0.015538 | -0.704696 | -0.041003 | -0.247540 | -0.025985 | -0.194042 | -1.234098 |
| Canonical | 5 % | -0.000 | +23.424 | +0.000 | +3.309 | +0.183 | +0.967 | +27.883 |
| Canonical | 10 % | -0.000 | +51.474 | +0.000 | +7.388 | +0.480 | +2.353 | +61.696 |
| Canonical | 20 % | +0.076 | +101.082 | +1.484 | +21.859 | +1.525 | +5.606 | +131.631 |
| Canonical | 30 % | +0.258 | +148.290 | +3.741 | +40.747 | +3.588 | +10.843 | +207.467 |
| Canonical | 40 % | +1.062 | +204.138 | +6.572 | +61.695 | +5.746 | +16.866 | +296.079 |

## The L-RSB geometry at SA2-CAS(10,10): 432 virtuals

| Cut | Share | k | Last kept, first dropped, hartree | E0, hartree | E1, hartree | ΔE0, mhartree | ΔE1, mhartree | Gap 0–1, hartree | Δgap 0–1, meV | H_eff's element 0, 1, mhartree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical | 0 % | 0 |  | -987.59796231 | -987.52783650 | +0.000 | +0.000 | 0.0701258 | +0.000 | -11.0268 |
| Canonical | 5 % | 22 | 2.804, 2.820 | -987.50493316 | -987.43488717 | +93.029 | +92.949 | 0.0700460 | -2.172 | -10.8485 |
| Canonical | 10 % | 43 | 2.645, 2.653 | -987.41848052 | -987.34851242 | +179.482 | +179.324 | 0.0699681 | -4.292 | -10.6223 |
| Canonical | 20 % | 86 | 2.281, 2.283 | -987.25041061 | -987.18043552 | +347.552 | +347.401 | 0.0699751 | -4.101 | -10.4609 |
| Canonical | 30 % | 130 | 1.979, 1.984 | -987.04838077 | -986.97826239 | +549.582 | +549.574 | 0.0701184 | -0.202 | -10.4129 |
| Canonical | 40 % | 173 | 1.786, 1.792 | -986.79850315 | -986.72824024 | +799.459 | +799.596 | 0.0702629 | +3.731 | -10.3501 |

The walks and the run:

| Run | k | The walks forward, s | of k = 0 | Slabs, calls, s | Solves, calls, s | MO blocks, s | The step, s | The run, s | Plan's peak | Load |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unpatched | 0 | 70.19 | 100 % | 130, 53.01 | 28, 1.83 | 1.08 | 75.65 | 97.7 | 6.35 GiB | 3.3 |
| Canonical, 0 % | 0 | 69.89 | 100 % | 130, 52.76 | 28, 1.82 | 1.07 | 75.31 | 97.8 | 6.35 GiB | 2.8 |
| Canonical, 5 % | 22 | 62.49 | 89 % | 108, 49.41 | 28, 1.82 | 1.03 | 67.89 | 90.1 | 6.34 GiB | 2.1 |
| Canonical, 10 % | 43 | 56.72 | 81 % | 102, 45.08 | 28, 1.82 | 1.02 | 62.11 | 84.2 | 6.33 GiB | 2.0 |
| Canonical, 20 % | 86 | 45.57 | 65 % | 88, 34.94 | 28, 1.81 | 0.95 | 50.90 | 73.0 | 6.32 GiB | 2.2 |
| Canonical, 30 % | 130 | 35.38 | 51 % | 72, 27.23 | 28, 1.81 | 0.91 | 40.65 | 62.8 | 6.30 GiB | 2.1 |
| Canonical, 40 % | 173 | 26.62 | 38 % | 64, 18.90 | 28, 1.80 | 0.86 | 31.84 | 53.5 | 6.28 GiB | 2.2 |

Root 0's classes that move: hartree at k = 0, then
the change in mhartree:

| Cut | Share | Sr | Sijrs | Sijr | Srsi | Srs | Sir | Correlation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical | 0 % | -0.018161 | -2.772547 | -0.081734 | -0.310817 | -0.031999 | -0.233050 | -3.457471 |
| Canonical | 5 % | +0.007 | +85.177 | +0.324 | +5.998 | +0.357 | +1.110 | +92.973 |
| Canonical | 10 % | +0.013 | +165.837 | +0.687 | +10.273 | +0.713 | +1.832 | +179.354 |
| Canonical | 20 % | +0.078 | +312.982 | +2.461 | +24.997 | +1.935 | +4.922 | +347.373 |
| Canonical | 30 % | +0.221 | +487.824 | +5.192 | +43.936 | +3.651 | +8.561 | +549.385 |
| Canonical | 40 % | +0.499 | +709.580 | +8.240 | +62.896 | +5.192 | +12.833 | +799.239 |

Root 1's classes that move: hartree at k = 0, then
the change in mhartree:

| Cut | Share | Sr | Sijrs | Sijr | Srsi | Srs | Sir | Correlation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical | 0 % | -0.016730 | -2.772547 | -0.083225 | -0.315909 | -0.031085 | -0.231397 | -3.460288 |
| Canonical | 5 % | +0.007 | +85.177 | +0.324 | +6.027 | +0.345 | +1.126 | +93.006 |
| Canonical | 10 % | +0.013 | +165.837 | +0.697 | +10.322 | +0.682 | +1.901 | +179.451 |
| Canonical | 20 % | +0.076 | +312.982 | +2.460 | +25.243 | +1.810 | +5.009 | +347.580 |
| Canonical | 30 % | +0.218 | +487.824 | +5.226 | +44.355 | +3.403 | +8.745 | +549.771 |
| Canonical | 40 % | +0.485 | +709.580 | +8.291 | +63.602 | +4.877 | +12.982 | +799.816 |
