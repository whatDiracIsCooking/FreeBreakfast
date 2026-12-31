# `data/basis/`

The basis sets compiled into the `fbf` binary, as
[Basis Set Exchange](https://www.basissetexchange.org/) (BSE) JSON — the one
on-disk basis format this tree reads (`io/src/basis/`, `fb_io::basis`).

These files are **input to the build**, not data installed beside the
executable: `fb_io::basis` `include_str!`s each one verbatim into its table
`BUILTIN`, and `resolve_basis("sto-3g")` parses it out of the binary. The
reasoning was the C++ tree's (`cpp-final:src/io/basis/builtin_basis.cpp.in`);
the short version is that this project installs nothing of its own, so a runtime data directory would mean inventing
an install rule and a search path, and a name that resolves inside the binary
cannot be misplaced. Adding a set is a rebuild — and `resolve_basis` also
takes a plain file path, so a basis this build does not carry needs no rebuild
at all.

The density-fitting sets are compiled in the same way but live in
`data/aux_basis/`, not here: every set in this directory is one the SAD guess
carries baked densities for (`data/sad/`), and a fitting set needs none.

## What is here

| File | BSE name | Elements | Notes |
|---|---|---|---|
| `sto-3g.json` | `STO-3G` | Z 1–36 (H–Kr) | |
| `6-31g.json` | `6-31G` | Z 1–36 (H–Kr) | d relabelled spherical from K up; see below |
| `6-31gstar.json` | `6-31G*` | Z 1–36 (H–Kr) | d relabelled spherical from Li up; see below |
| `6-31gstarstar.json` | `6-31G**` | Z 1–36 (H–Kr) | d relabelled spherical from Li up; see below |
| `6-31plusgstar.json` | `6-31+G*` | Z 1–18 (H–Ar) | diffuse sp on Li–Ar; d relabelled spherical from Li up; see below |
| `6-31plusplusgstar.json` | `6-31++G*` | Z 1–18 (H–Ar) | 6-31+G\* and a diffuse s on H, He; d relabelled as there |
| `6-311plusgstar.json` | `6-311+G*` | Z 1–20 (H–Ca) | diffuse sp on Li–Ca; d relabelled spherical on Na–Ar only; see below |
| `6-311plusplusgstarstar.json` | `6-311++G**` | Z 1, 3–20 (H, Li–Ca) | no He; d relabelled as 6-311+G\*'s |
| `def2-SVP.json` | `def2-SVP` | Z 1–36 (H–Kr) | all-electron to Kr; the ECPs start at Rb |
| `def2-SVPD.json` | `def2-SVPD` | Z 1–36 (H–Kr) | def2-SVP with Rappoport and Furche's diffuse functions; ECPs from Rb |
| `def2-TZVP.json` | `def2-TZVP` | Z 1–36 (H–Kr) | all-electron to Kr; the ECPs start at Rb |
| `cc-pVDZ.json` | `cc-pVDZ` | Z 1–18, 20–36 | no K |
| `cc-pVDZ-no-H-p.json` | none | Z 1–18, 20–36 | **not a BSE set**: cc-pVDZ without hydrogen's p shell, opt-in; see below |
| `cc-pVTZ.json` | `cc-pVTZ` | Z 1–18, 20–36 | no K |
| `aug-cc-pVDZ.json` | `aug-cc-pVDZ` | Z 1–18, 21–36 | no K or Ca |
| `aug-cc-pVTZ.json` | `aug-cc-pVTZ` | Z 1–18, 21–36 | no K or Ca |
| `d-aug-cc-pVDZ.json` | `d-aug-cc-pVDZ` | Z 1, 2, 5–10 (H, He, B–Ne) | doubly augmented; all BSE defines |
| `cc-pCVDZ.json` | `cc-pCVDZ` | Z 1–18, 20 | core-valence; no K, nothing past Ca; H and He are cc-pVDZ's; see below |
| `cc-pCVTZ.json` | `cc-pCVTZ` | Z 1–18, 20 | core-valence; no K, nothing past Ca; H and He are cc-pVTZ's; see below |
| `minao.json` | `MINAO` | Z 1–18, 20–36 | **not from BSE**: converted from PySCF; see below |

Filenames are whatever `tools/basis/bse_download.py` (or, for MINAO,
`tools/minao_from_pyscf.py`, and for cc-pVDZ-no-H-p, the script in its section)
writes, so the regeneration commands below
reproduce this directory byte for byte. The name a user writes
in a config is **not** the filename: it is the `name` field inside the
document, matched with `-`, `_` and spaces dropped and case ignored, so
`cc-pVDZ`, `cc-pvdz` and `ccpvdz` are one name.

## Regenerating

```bash
tools/basis/bse_download.py sto-3g -o data/basis --elements 1-36 --force
tools/basis/bse_download.py 6-31g -o data/basis --elements 1-36 --force
tools/basis/cartesian_to_spherical.py data/basis/6-31g.json
tools/basis/bse_download.py '6-31g*' '6-31g**' -o data/basis --elements 1-36 --force
tools/basis/cartesian_to_spherical.py data/basis/6-31gstar.json
tools/basis/cartesian_to_spherical.py data/basis/6-31gstarstar.json
tools/basis/bse_download.py '6-31+g*' '6-31++g*' -o data/basis --elements 1-18 --force
tools/basis/cartesian_to_spherical.py data/basis/6-31plusgstar.json
tools/basis/cartesian_to_spherical.py data/basis/6-31plusplusgstar.json
tools/basis/bse_download.py '6-311+g*' -o data/basis --elements 1-20 --force
tools/basis/bse_download.py '6-311++g**' -o data/basis --elements 1,3-20 --force
tools/basis/cartesian_to_spherical.py data/basis/6-311plusgstar.json
tools/basis/cartesian_to_spherical.py data/basis/6-311plusplusgstarstar.json
tools/basis/bse_download.py def2-SVP def2-SVPD def2-TZVP -o data/basis --elements 1-36 --force
tools/basis/bse_download.py d-aug-cc-pVDZ -o data/basis --elements 1,2,5-10 --force
tools/basis/bse_download.py cc-pVDZ cc-pVTZ -o data/basis --elements 1-18,20-36 --force
tools/basis/bse_download.py aug-cc-pVDZ aug-cc-pVTZ -o data/basis --elements 1-18,21-36 --force
tools/basis/bse_download.py cc-pCVDZ cc-pCVTZ -o data/basis --elements 3-18,20 --force
tools/basis/add_elements.py data/basis/cc-pCVDZ.json --from data/basis/cc-pVDZ.json --elements 1,2
tools/basis/add_elements.py data/basis/cc-pCVTZ.json --from data/basis/cc-pVTZ.json --elements 1,2
UV_PROJECT_ENVIRONMENT=$PWD/.venv uv run --group tools tools/minao_from_pyscf.py
```

`cc-pVDZ-no-H-p.json` is then cut from `cc-pVDZ.json` by the script in its
section below.

The eighteen BSE sets are each BSE's latest version: version 1 for thirteen
(the five 6-31 sets and `sto-3g` revised 2018-06-19, the three def2 sets
2018-09-07, the four cc-pVXZ and aug-cc-pVXZ sets 2018-10-03) and version 0
for five, of which BSE has no later one: `6-311+G*` revised 2015-02-27, and
`6-311++G**`, `d-aug-cc-pVDZ` and the two core-valence sets 2007-01-15. All
but the seven Pople files and the two core-valence ones are written as BSE
serves them. Each document keeps its BSE header —
`description`, `references`, `revision_date` — so provenance travels with the
data rather than living only here.

## Why the cc ranges skip potassium

**`cc-pVDZ` and `cc-pVTZ` define no potassium**, and **`aug-cc-pVDZ` and
`aug-cc-pVTZ` define neither potassium nor calcium.** BSE simply has no such
element for those sets, and asking for one 404s the whole request. Everything
else through Kr is present.

## The core-valence sets: Li–Ar and Ca from BSE, H and He from cc-pVXZ

`cc-pCVDZ` and `cc-pCVTZ` are cc-pVDZ and cc-pVTZ with tight functions added
to correlate the core (Woon and Dunning for B–Ne, Peterson and Dunning for
Al–Ar; each element's `references` has the citation): on carbon 1s 1p more
in DZ (18 functions against 14) and 2s 2p 1d more in TZ (43 against 30).
They are what an all-electron correlated calculation, with no frozen core,
should run in.

**BSE defines them for Li–Ar and Ca only** (Z 3–18 and 20: 17 elements). No
potassium, as in every cc set here, and nothing from Sc on: for the 3d
elements and Ga–Kr the published core-valence sets are the weighted
cc-pwCVXZ, which this tree does not carry.

**H and He have no core, so BSE's documents leave them out**, and a molecule
with a hydrogen in it would not resolve. Every program reads cc-pCVXZ on H
and He as cc-pVXZ, and these files say so themselves:
`tools/basis/add_elements.py` copies the two elements, shells and
`references`, from `cc-pVDZ.json` and `cc-pVTZ.json` (BSE downloads too), and
appends `Z = 1, 2 taken from cc-pVDZ by tools/basis/add_elements.py` to the
`revision_description`. No exponent or coefficient is edited. It refuses an
element the document already has, so it never overwrites and a second run
fails instead of changing the file. A PySCF reference reads these two
documents, as for every other set, never PySCF's own `cc-pcvdz` table.

## cc-pVDZ-no-H-p: cc-pVDZ without hydrogen's p shell

**This is not BSE's cc-pVDZ, nor any published set.** It is `cc-pVDZ.json`
with one shell deleted, hydrogen's p (exponent 0.727), so hydrogen has 2
functions instead of 5. Every other element, helium and its p among them, is
cc-pVDZ's shell for shell; `fb_io::basis`'
`the_set_without_hydrogens_p_is_cc_pvdz_elsewhere` holds that.

**It is for trajectories, by request only.** No default, example or reference
uses it. The full L-RSB model has 422 functions in it against cc-pVDZ's 530.
What that changes in one PC-QD-NEVPT2 step, against cc-pVDZ, the larger of the
two states' values, with cc-pVDZ-JKFIT as the auxiliary set of both
([`experimental/step_basis/`](../../experimental/step_basis/README.md)):

| System | Gap, meV | Largest gradient change, hartree/bohr | Mean along X-H bonds | Coupling, largest change |
|---|---:|---:|---:|---:|
| PSB3 | -5.1 | 4.4e-3 | -3.4e-3 | 2.0 % |
| Decapentaene | +8.9 | 3.2e-3 | -2.7e-3 | 0.4 % |
| The L-RSB geometry, CAS(10,10) | +2.6 | 3.2e-3 | -2.9e-3 | 0.6 % |

- **Keep one set for a whole trajectory**, and never pool its runs with
  cc-pVDZ's: it is a different surface, and the two sets' absolute energies
  differ by up to 0.35 hartree. At PSB3's ground-state minimum its C-H bonds
  are up to 0.0054 Å longer, its N-H bonds up to 0.0069 Å and the others up to
  0.0021 Å
  ([measured](../../experimental/step_basis/README.md#bond-lengths)).
- **cc-pVDZ-JKFIT serves its RHF energy and its gaps as well as cc-pVDZ's**,
  which it was made for: on PSB3 the RHF energy's fit error is 322 µhartree against 364, and
  def2-universal-JKFIT in its place moves the gap by 0.26 meV against 0.23. The total
  NEVPT2 energy moves 1.9 times as far
  ([measured](../../experimental/step_basis/README.md#the-unmatched-auxiliary-set)).
- **Not measured:** vibrations, barriers and where an intersection lies.

It is written from `cc-pVDZ.json`, from the repository root, by

```python
import json
from pathlib import Path

basis = Path("data/basis")
document = json.loads((basis / "cc-pVDZ.json").read_text())
hydrogen = document["elements"]["1"]
hydrogen["electron_shells"] = [
    s for s in hydrogen["electron_shells"] if s["angular_momentum"] == [0]
]
document["name"] = "cc-pVDZ-no-H-p"
document["names"] = [document["name"]]
document["description"] = "cc-pVDZ without hydrogen's p shell"
document["revision_description"] += "; hydrogen's p shell left out (data/basis/README.md)"
text = json.dumps(document, indent=2) + "\n"
(basis / "cc-pVDZ-no-H-p.json").write_text(text)
```

## 6-31G from potassium on: Cartesian, carried spherical

BSE defines 6-31G through Kr, but from K (Z = 19) up its two d shells are
tagged `gto_cartesian`, and this tree is spherical-only: every `ShellStamp`
means `2l+1` real solid harmonics, and `fb_io::basis` rejects
`gto_cartesian` at any l by design. `parse_basis` walks the whole document,
so one Cartesian shell anywhere makes the entire file unreadable — not just
the element that carries it.

So `tools/basis/cartesian_to_spherical.py` relabels those shells
`gto_spherical` after the download, keeping every exponent and coefficient:
the "5D" re-contraction other codes do on request. BSE coefficients multiply
normalized primitives, whose radial part is the same in either convention,
so one contraction serves both. What changes is the space: each d shell's
six Cartesians hold x²+y²+z², an s-like function, and the five pure d drop
it. K–Kr each have 27 functions here where BSE's 6D set has 29.

**This is not the basis BSE publishes**, and energies from K up will not
match a program running 6-31G Cartesian (Gaussian's default for Pople sets)
or this same file read 6D. H–Ar are unaffected: they have no shell above p,
and the tool changes nothing there. The document keeps the name `6-31G`, and
its `revision_description` records the relabelling, so the change travels
with the file. Running the tool again is a no-op.

**`6-31G*` and `6-31G**` are carried the same way**, by the same tool, and
there it reaches further: their d polarization functions are `gto_cartesian`
for every element from Li up, not just K–Kr. So from Li on these are not the
sets most published 6-31G* numbers mean — those are 6D, the convention the
exponents were optimized in and Gaussian's default — and C is 14 functions
here where 6D would be 15. That was decided, not fallen into: a spherical-only
tree either carries them 5D or not at all, and 5D is what other codes give on
request. The two differ only in H and He, where `**` adds a p shell.

## The diffuse sets: what BSE defines, and how the Pople ones are carried

These six are the diffuse sets of the cyclobutanone 200 nm studies this tree
compares against (6-31++G\*, 6-31+G\*, 6-311+G\*, 6-311++G\*\*, def2-SVPD),
and `d-aug-cc-pVDZ`, the convergence check on the 3s Rydberg state's tail.
Each range is all of Z 1–36 that BSE defines for the set, and asking BSE for
an element it lacks 404s the whole request, so the commands above list them:

- **`6-31+G*` and `6-31++G*` stop at Ar**, as BSE's do. `+` adds one diffuse
  sp shell to every atom from Li; `++` adds a diffuse s to H and He as well.
  On C each is 18 functions (6-31G\*'s 14 and an sp).
- **`6-311+G*` runs to Ca, and `6-311++G**` has no He** in BSE (Z 1, 3–20).
  C is 22 functions in both (4s 3p 1d and an sp); `**` puts 3s 1p on H and
  `++` a fourth s, 7 functions.
- **`def2-SVPD` is def2-SVP and Rappoport and Furche's property-optimized
  diffuse functions** (J. Chem. Phys. 133, 134105 (2010)), through Kr
  all-electron: C 20 functions against def2-SVP's 14.
- **`d-aug-cc-pVDZ` is H, He and B–Ne alone**: BSE has no Li, Be or anything
  past Ne for it. It is aug-cc-pVDZ with a second even-tempered diffuse shell
  per l, C 32 functions against 23.

**The four diffuse Pople sets are carried 5D, by the same tool as 6-31G\*.**
In `6-31+G*` and `6-31++G*` BSE tags every d shell, Li–Ar,
`gto_cartesian`, as in 6-31G\*. The 6-311 sets differ: BSE tags their d
`gto_spherical` already on Li–Ne and K–Ca and `gto_cartesian` on Na–Ar
alone (McLean and Chandler's elements), so the tool relabels only Na–Ar's.
None of the four has an f shell in range. As for 6-31G\*, the two 6-31 files
are not the 6D sets most published numbers in them mean (Gaussian's default
for the 6-31 family); the 6-311 family Gaussian runs 5D by default, so there
the two conventions agree. The `revision_description` of each file records
the relabelling. `def2-SVPD` and `d-aug-cc-pVDZ` are
spherical in BSE and are written as it serves them.

## MINAO, the one set taken from PySCF

`minao.json` is the free-atom minimal basis of the intrinsic atomic orbitals
(Knizia, J. Chem. Theory Comput. 9, 4834 (2013), Appendix B): for each element,
the first n_occ contracted functions of each angular momentum of cc-pVTZ,
which are spherically averaged ground-state Hartree–Fock AOs. Molpro
introduced it under that name. It is there to be the IAOs' B2, not to run an
SCF in, though nothing stops one.

**The Basis Set Exchange does not serve it.** Its `mini` is Huzinaga's MINI,
a different set. So `tools/minao_from_pyscf.py` converts PySCF's copy of
Molpro's table, `pyscf/gto/basis/minao.py`, into the same BSE JSON the other
files are. PySCF's own `lo.iao` defaults to that table, so a PySCF oracle and
this tree build their IAOs over one B2, bit for bit.

- **Provenance travels in the file**: `revision_description` names the PySCF
  version it came from (2.14.0, the one `uv.lock` pins), and every element's
  `references` entry names the table. PySCF is Apache-2.0.
- **The values are PySCF's doubles exactly**, each written as its shortest
  round-trip decimal, so the reader parses back what PySCF holds. Running the
  tool twice gives the same bytes.
- **The element range is the cc sets'**. PySCF's table has no potassium,
  since cc-pVTZ has none. From rubidium on, it is cut from cc-pVTZ-PP, a
  valence set for an effective core potential, and this all-electron tree has
  no use for that.
- **Against `cc-pVTZ.json`**, the BSE copy in this directory, MINAO is exactly
  its first n_occ columns for every element but five. These five match only
  to rounding, because Molpro's cc-pVTZ table and BSE's are rounded
  differently: one Ca coefficient differs by 5e-8, and Ga, Ge, As and Kr carry
  exponents with fewer digits, at most 4.4e-7 relative. That is why this file
  is converted from PySCF rather than cut from `cc-pVTZ.json`: cutting would
  give a B2 that differs from the oracle's in those elements.

After a PySCF bump, re-run the tool. If the diff is not empty, regenerate
`data/sad/` too.

## Adding a set

1. `tools/basis/bse_download.py <name> -o data/basis --elements <range>`
2. **Check the harmonic types**, or the build will compile in a file that
   never parses. Every shell must be `gto_spherical`, or bare `gto`/untagged
   at l ≤ 1. A Cartesian set can be relabelled with
   `tools/basis/cartesian_to_spherical.py`, but that makes it a different
   basis (see 6-31G above): decide that, and say so here, rather than doing
   it to get a file to parse. `fb_io::basis`'s
   `every_compiled_in_set_parses_and_covers_its_elements` catches it, which
   is the point of that case.
3. Add it to `fb_io::basis`'s table `BUILTIN` (`io/src/basis/mod.rs`), an
   `include_str!` of the file; `the_table_is_data_basis` fails until the
   table and the directory agree.
4. **Regenerate `data/sad/`** (its README has the commands), so the new set's
   SAD guess is baked rather than computed on every run. The same goes for
   re-downloading a set: the stamps were computed over the old shells, and
   `fb-stamps`' `baked_matches_computed_for_hco` fails until they are
   regenerated.
