//! The NEVPT2 cubic harness's physical point (`docs/nevpt2_cubic.md`,
//! "The 2n+1 form", "The one parametrization at third order"), the one
//! every stationarity-dependent set reads.
//!
//! - **The case** ([`Case`]): by default [`WATER`], `scf.json`'s
//!   `h2o_skew_ccpvdz`, the skew water of `nevpt2_gradient.json`
//!   (`tests/data/h2o_skew.xyz`), Cs (planar), cc-pVDZ / cc-pVDZ-JKFIT (24
//!   AOs, 116 aux functions), CAS(4,4) over the SCF's orbitals [2, 3, 5,
//!   6], 3 core and 17 virtual orbitals; or [`DOUBLET`], the skew water
//!   cation's lowest doublet ([`Point::on`]); [`H2CO`] is the QD points'
//!   (`super::qd`). Every electron correlated,
//!   one root, the Schwarz screen off (`water::run_on`'s manager), so no
//!   shell pair enters or leaves between displacements.
//! - **The point** ([`Point::build`]): the one-root DF-CASSCF solved in the
//!   run from the case's committed point ([`START`], `nevpt2_reference`'s,
//!   solved to |g| < 1e-11) by [`water::Sa`] at weight 1 to
//!   [`water::SA_POINT_TOL_GRAD`], the core and the virtuals canonical over
//!   f, in `reference_point`'s gauge ([`GAUGE`]); there the contraction's
//!   Lagrangian ([`PointLagrangian::under`], PC's at [`PC_FLOOR`]) with its
//!   multipliers and extra MO adjoint, the CP columns x^A and the total
//!   tangents t_A of every Cartesian coordinate ([`Physical`]), and the
//!   NEVPT2 nuclear gradient from the Lagrangian (`point_lagrangian`'s pass
//!   and sum).
//! - **The one parametrization** ([`Point::inputs_at`]): at R₀ + ΔR and the
//!   parameters (K, ċ), the orbitals C(R) = C₀ (C₀ᵀ S(R) C₀)^−½ e^K, the
//!   connection first (eq. tau3 in closed form), B over them turned into
//!   the symmetric-square-root gauge, O B with O = (L₀⁻¹ M(R) L₀⁻ᵀ)^−½
//!   L₀⁻¹ L(R) (eq. mu3; L the metric's Cholesky factor, L₀ R₀'s), and the
//!   root on the sphere, e^𝒦 c with 𝒦 = ċ cᵀ − c ċᵀ (eq. ci3). Along a
//!   coordinate direction d the parameters are s x^d ([`Point::along`]'s
//!   κ, the total κ_nr + κ_oo, and ċ), so f's inactive blocks stay
//!   diagonal to first order.

#![expect(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use fb_basis::BasisSet;
use fb_basis::molecule::atom::Atom;
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy};
use fb_core::dense::{jacobi, matmul};
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::{permuted, symmetrize, unpack_lower};
use fb_core::types::Double3;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, Span};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_core_gpu::testing::{download_at, upload_at};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::gradient;

use super::super::nevpt2_reference_point::{
    self as reference_point, GAUGE, Inputs as Responses, Physical, Tangent,
};
use super::super::nevpt2_water::{self as water, Cas, Contraction, EriS, Run, Sa, Shared, Water};
use super::super::point_lagrangian::{self, Multipliers, PointLagrangian};
use super::super::rotated;

/// The case, `scf.json`'s row.
pub(crate) const CASE: &str = "h2o_skew_ccpvdz";
/// The committed start under `tests/data/`, `<START>_{c,ci}.npy`: the
/// solve's C before the canonicalization, in the space's order (core,
/// active, the rest), and its root.
pub(crate) const START: &str =
    "nevpt2_points/scf_h2o_skew_ccpvdz_core3_cas4_2a2b_orbitals2-3-5-6_w1";
/// The orbital and the fitting sets, by name.
pub(crate) const BASES: (&str, &str) = ("cc-pvdz", "cc-pvdz-jkfit");
/// PC's floor, of each metric's largest eigenvalue: `[hessian]
/// pc_floor`'s default, the cubic's (`docs/nevpt2_cubic.md`, "Config").
pub(crate) const PC_FLOOR: f64 = 1e-10;

/// A point's case: what [`Point::on`] builds the point of.
pub(crate) struct Case {
    /// `scf.json`'s row, the committed start (as [`START`] names it) and
    /// the two sets by name.
    pub name: &'static str,
    pub start: &'static str,
    pub bases: (&'static str, &'static str),
    /// The two sets' documents under the repository's `data/`.
    pub(crate) documents: (&'static str, &'static str),
    /// The geometry under `tests/data/` (Å), its charge and multiplicity.
    pub(crate) geometry: (&'static str, i32, i32),
    /// The core and active orbitals, and the active electrons of each spin.
    pub(crate) space: (usize, usize),
    pub(crate) electrons: (usize, usize),
    /// Whether the start's active orbitals are turned into σ's irreps
    /// ([`Case::water`]): a Cs point whose active space holds both.
    pub(crate) adapted: bool,
}

/// The module's case, the default.
pub(crate) const WATER: Case = Case {
    name: CASE,
    start: START,
    bases: BASES,
    documents: ("basis/cc-pVDZ.json", "aux_basis/cc-pVDZ-JKFIT.json"),
    geometry: ("h2o_skew.xyz", 0, 1),
    space: (3, 4),
    electrons: water::ELECTRONS,
    adapted: false,
};

/// The doublet: `scf.json`'s `water_cation_skew_sto3g`, the skew water
/// cation of `qd_nevpt2_open_shell.json`'s `h2o_skew_cation_sto3g_sa3`
/// (`tests/data/water_cation_skew.xyz`), Cs, STO-3G / cc-pVDZ-JKFIT (7 AOs),
/// CAS(5,4) at N_α = 3, N_β = 2 over the frontier orbitals, 2 core and 1
/// virtual, one root, its lowest at M_S = ½, from `nevpt2_points/`'
/// one-root solve of that row's DF-ROHF.
pub(crate) const DOUBLET: Case = Case {
    name: "water_cation_skew_sto3g",
    start: "nevpt2_points/scf_water_cation_skew_sto3g_core2_cas4_3a2b_w1",
    bases: ("sto-3g", "cc-pvdz-jkfit"),
    documents: ("basis/sto-3g.json", "aux_basis/cc-pVDZ-JKFIT.json"),
    geometry: ("water_cation_skew.xyz", 1, 2),
    space: (2, 4),
    electrons: (3, 2),
    adapted: true,
};

/// The skew H₂CO: `scf.json`'s `h2co_skew_ccpvdz` (`tests/data/h2co_skew.xyz`),
/// C₁, cc-pVDZ / cc-pVDZ-JKFIT (38 AOs), CAS(4,3) over the frontier
/// orbitals, 6 core and 29 virtual, the QD points' (`super::qd`), from
/// `nevpt2_points/`' SA-3 solve at weights (0.5, 0.3, 0.2).
pub(crate) const H2CO: Case = Case {
    name: "h2co_skew_ccpvdz",
    start: "nevpt2_points/scf_h2co_skew_ccpvdz_core6_cas3_2a2b_w0.5-0.3-0.2",
    bases: BASES,
    documents: ("basis/cc-pVDZ.json", "aux_basis/cc-pVDZ-JKFIT.json"),
    geometry: ("h2co_skew.xyz", 0, 1),
    space: (6, 3),
    electrons: (2, 2),
    adapted: false,
};

fn data() -> PathBuf {
    crate::common::mcscf_data_dir()
}

/// The water's files ([`Case::inputs`]).
pub(crate) fn inputs() -> Vec<PathBuf> {
    WATER.inputs()
}

/// The water at R₀ ([`Case::water`]).
///
/// # Panics
/// [`Case::water`]'s.
pub(crate) fn water() -> Water {
    WATER.water()
}

impl Case {
    /// The files the point is built from: the geometry, the committed
    /// start's C and root, and the two sets' documents.
    pub(crate) fn inputs(&self) -> Vec<PathBuf> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        vec![
            data().join(self.geometry.0),
            data().join(format!("{}_c.npy", self.start)),
            data().join(format!("{}_ci.npy", self.start)),
            root.join(self.documents.0),
            root.join(self.documents.1),
        ]
    }

    /// The case at R₀ from the committed start; when [`Case::adapted`], its
    /// active orbitals turned among themselves onto the eigenvectors of h's
    /// active block, ascending. h commutes with the plane's reflection σ, so
    /// over a spectrum without a degeneracy its eigenvectors are σ's: each
    /// active orbital is then a′ or a″, h_MO blocks by irrep and
    /// `b::cross_irrep` reads them off it. The turn is a redundant one of
    /// the CASSCF, whose solve finds its own root over the turned orbitals,
    /// and the symmetric gradient keeps them pure.
    ///
    /// # Panics
    /// If a file is missing or the start's extent is not the case's.
    pub(crate) fn water(&self) -> Water {
        let (xyz, charge, multiplicity) = self.geometry;
        let molecule = fb_io::xyz::read_xyz(&data().join(xyz), charge, multiplicity).unwrap();
        let c = fb_io::npy::read_npy(&data().join(format!("{}_c.npy", self.start)))
            .expect("the committed start")
            .data;
        let mut water = self.water_at(molecule, c);
        assert_eq!(water.c.len(), water.n_mo.pow(2), "the start is n_ao × n_ao");
        if self.adapted {
            let (n, nc, a) = (water.n_mo, water.n_core, water.n_act);
            let active = water.c[n * nc..n * (nc + a)].to_vec();
            let mut block = mul(
                &active,
                (a, n),
                true,
                &mul(&water.h, (n, n), false, &active, a),
                a,
            );
            let mut u = vec![0.0; a * a];
            jacobi(&mut block, &mut u, a);
            let mut order: Vec<usize> = (0..a).collect();
            order.sort_by(|&i, &j| block[i + a * i].total_cmp(&block[j + a * j]));
            let u: Vec<f64> = order
                .iter()
                .flat_map(|&j| u[a * j..a * (j + 1)].to_vec())
                .collect();
            let turned = mul(&active, (n, a), false, &u, a);
            water.c[n * nc..n * (nc + a)].copy_from_slice(&turned);
        }
        water
    }

    /// The orbital and the fitting sets placed on `molecule`.
    fn bases(&self, molecule: &Molecule) -> (BasisSet, BasisSet) {
        let place =
            |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(molecule).unwrap();
        (
            place(fb_io::basis::resolve_basis(self.bases.0).unwrap()),
            place(fb_io::basis::resolve_aux_basis(self.bases.1).unwrap()),
        )
    }

    /// The orbital inputs at `at`'s R₀ + `r` (bohr, `3 A + k`) and the
    /// orbital parameters `kappa` ([`Point::inputs_at`]'s, `at` the point's
    /// R₀ and C₀): one plan at R for B; the root left empty.
    ///
    /// # Panics
    /// If the plan fails.
    pub(crate) fn moved(&self, at: &Water, r: &[f64], kappa: &[f64]) -> Inputs {
        let w = at;
        let (n, m) = (w.c.len() / w.n_mo, w.n_mo);
        let atoms: Vec<Atom> = (w.molecule.atoms().iter().enumerate())
            .map(|(a, atom)| Atom {
                position: Double3 {
                    x: atom.position.x + r[3 * a],
                    y: atom.position.y + r[3 * a + 1],
                    z: atom.position.z + r[3 * a + 2],
                },
                ..*atom
            })
            .collect();
        let molecule = Molecule::new(atoms, w.molecule.charge(), w.molecule.multiplicity());
        let (basis, aux) = self.bases(&molecule);
        let s = square(&fb_integrals_host::s_overlap::overlap(&basis), n);
        let carried = mul(&w.c, (m, n), true, &mul(&s, (n, n), false, &w.c, m), m);
        let connected = mul(&w.c, (n, m), false, &inverse_sqrt(&carried, m), m);
        let c = rotated(&connected, n, m, kappa, 1.0);

        // O = (L₀⁻¹ M L₀⁻ᵀ)^−½ L₀⁻¹ L.
        let (_, aux0) = self.bases(&w.molecule);
        let q = aux.nao_sphe() as usize;
        let metric = |aux: &BasisSet| square(&fb_integrals_host::df_metric::metric(aux), q);
        let l0_inv = lower_inverse(&cholesky(&metric(&aux0), q), q);
        let moved = metric(&aux);
        let turned = mul(
            &l0_inv,
            (q, q),
            false,
            &mul(
                &moved,
                (q, q),
                false,
                &permuted(&l0_inv, &[q, q], &[1, 0]),
                q,
            ),
            q,
        );
        let gauge = mul(
            &inverse_sqrt(&turned, q),
            (q, q),
            false,
            &mul(&l0_inv, (q, q), false, &cholesky(&moved, q), q),
            q,
        );

        let water = self.water_at(molecule, c);
        let h_mo = water::host_h_mo(n, &water.h, &water.c, m);
        let e_nuc = water.e_nuc;
        let c = water.c.clone();
        let plan = water::run_on(water, self.bases, MovedB, ());
        let b = plan.output(MovedB).b.clone();
        let b_mo = mul(&gauge, (q, q), false, &b, m * m);
        Inputs {
            c,
            h_mo,
            b_mo,
            root: Vec::new(),
            e_nuc,
        }
    }

    /// The case at `molecule` with the orbitals `c` (`n_ao × n_mo`): the AO
    /// core Hamiltonian and V_nn there.
    pub(super) fn water_at(&self, molecule: Molecule, c: Vec<f64>) -> Water {
        let (basis, _) = self.bases(&molecule);
        let n = basis.nao_sphe() as usize;
        let charges = point_charges(&molecule);
        let h = (square(&fb_integrals_host::t_kinetic::kinetic(&basis), n).iter())
            .zip(square(
                &fb_integrals_host::v_potential_en::potential_en(&basis, &charges),
                n,
            ))
            .map(|(t, v)| t + v)
            .collect();
        Water {
            e_nuc: nuclear_repulsion_energy(&molecule),
            molecule,
            n_mo: n,
            n_core: self.space.0,
            n_act: self.space.1,
            c,
            h,
            electrons: self.electrons,
        }
    }
}

/// The lower triangle of a symmetric matrix, packed by rows, square.
fn square(packed: &[f64], n: usize) -> Vec<f64> {
    let mut out = packed.to_vec();
    out.resize(n * n, 0.0);
    unpack_lower(n, &mut out);
    out
}

/// `op(A) B`, A `rows × inner` (transposed when `t`, then stored `inner ×
/// rows`), B `inner × cols`, column-major.
fn mul(a: &[f64], (rows, inner): (usize, usize), t: bool, b: &[f64], cols: usize) -> Vec<f64> {
    if t {
        matmul(&permuted(a, &[rows, inner], &[1, 0]), b, rows, inner, cols)
    } else {
        matmul(a, b, rows, inner, cols)
    }
}

/// `a^{-1/2}` of the positive `n × n` `a`, symmetric to rounding (a
/// congruence as [`mul`] leaves it), taken as its symmetric half: a rotation
/// of [`jacobi`] zeroes `a[p, q]` only when `a[q, p]` is its equal, so over
/// an asymmetry the sweeps may never meet their stop.
fn inverse_sqrt(a: &[f64], n: usize) -> Vec<f64> {
    let mut d = a.to_vec();
    symmetrize(&mut d, n);
    let mut u = vec![0.0; n * n];
    jacobi(&mut d, &mut u, n);
    let mut scaled = u.clone();
    for j in 0..n {
        let f = d[j + n * j].sqrt().recip();
        scaled[n * j..n * (j + 1)].iter_mut().for_each(|v| *v *= f);
    }
    mul(&scaled, (n, n), false, &permuted(&u, &[n, n], &[1, 0]), n)
}

/// The lower Cholesky factor of the symmetric positive `n × n` `a`.
fn cholesky(a: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0_f64; n * n];
    for j in 0..n {
        let d = a[j + n * j] - (0..j).map(|k| l[j + n * k].powi(2)).sum::<f64>();
        l[j + n * j] = d.sqrt();
        for i in j + 1..n {
            let s = a[i + n * j] - (0..j).map(|k| l[i + n * k] * l[j + n * k]).sum::<f64>();
            l[i + n * j] = s / l[j + n * j];
        }
    }
    l
}

/// `L⁻¹` of the lower `n × n` `l`, by forward substitution.
fn lower_inverse(l: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for c in 0..n {
        for i in c..n {
            let rhs = f64::from(u8::from(i == c));
            let s = rhs - (c..i).map(|k| l[i + n * k] * out[k + n * c]).sum::<f64>();
            out[i + n * c] = s / l[i + n * i];
        }
    }
    out
}

/// The point (the module's doc), on the host.
pub(crate) struct Point {
    pub case: &'static Case,
    pub contraction: Contraction,
    /// R₀, the sizes, C₀ the canonical orbitals in the gauge (`n_ao ×
    /// n_mo`), h_AO and V_nn.
    pub water: Water,
    /// The unit root over the full layout's determinants.
    pub root: Vec<f64>,
    /// h_MO (`n_mo²`) and B_MO (`n_aux n_mo²`, `[p][q][Q]`) at C₀.
    pub h_mo: Vec<f64>,
    pub b_mo: Vec<f64>,
    /// E_cas, V_nn included, and the solve's ‖g‖ over the packed pairs.
    pub e_cas: f64,
    pub gradient_norm: f64,
    /// The Lagrangian's z^c, (Z, z), extra MO adjoint and report.
    pub multipliers: Multipliers,
    /// The CP columns x^A and the derivative's MO integrals, every
    /// Cartesian coordinate's.
    pub responses: Responses,
    /// t_A, every Cartesian coordinate's, coordinate `3 A + k` at block
    /// `3 A + k` of each stack.
    pub tangents: Tangent,
    /// The NEVPT2 nuclear gradient, `n_atom × 3`.
    pub nuclear_gradient: Vec<f64>,
    /// f^SA = F^I + F^A at C₀, `n_mo²` column-major, its diagonal the
    /// orbital energies ε.
    pub f_sa: Vec<f64>,
}

/// The inputs at a moved point ([`Point::inputs_at`]).
pub(crate) struct Inputs {
    /// The orbitals C(R) e^K, `n_ao × n_mo`.
    pub c: Vec<f64>,
    /// h_MO (`n_mo²`), B_MO in the gauge (`n_aux n_mo²`, `[p][q][Q]`) and
    /// the unit root.
    pub h_mo: Vec<f64>,
    pub b_mo: Vec<f64>,
    pub root: Vec<f64>,
    /// V_nn at R.
    pub e_nuc: f64,
}

impl Point {
    /// The point under `contraction`: one plan, the manager's step and a
    /// probe (the module's doc), built once a process and shared by every
    /// case that asks (`docs/testing.md`, "Levels: how much of the DAG a
    /// test covers"): host arrays alone, no device memory held.
    ///
    /// # Panics
    /// If the plan fails, the Lagrangian or a CP solve among it.
    pub(crate) fn build(contraction: Contraction) -> &'static Self {
        static POINTS: [OnceLock<Point>; 2] = [OnceLock::new(), OnceLock::new()];
        POINTS[usize::from(contraction == Contraction::Pc)]
            .get_or_init(|| Self::on(&WATER, contraction, &[]).0)
    }

    /// The point under `contraction` and the coupled CASSCF operator's
    /// products at it, the one the CP solve inverts
    /// (`RelaxedHessian::apply_coupled` of the point's H̃, solving
    /// nothing): each of `columns` (κ_nr over the packed pairs, then the
    /// CI part off the root in the full layout) into its orbital rows
    /// `H x_o + H_oc x_c` and its CI rows `P (H′(x_o) c + (H₀ − E) x_c)`,
    /// unweighted, stacked in the same layout.
    ///
    /// # Panics
    /// [`Point::build`]'s, and a product's failure.
    pub(crate) fn build_with(
        contraction: Contraction,
        columns: &[Vec<f64>],
    ) -> (Self, Vec<Vec<f64>>) {
        Self::on(&WATER, contraction, columns)
    }

    /// [`Point::build_with`] at `case`'s point.
    ///
    /// # Panics
    /// [`Point::build_with`]'s.
    pub(crate) fn on(
        case: &'static Case,
        contraction: Contraction,
        columns: &[Vec<f64>],
    ) -> (Self, Vec<Vec<f64>>) {
        let plan = water::run_on(
            case.water(),
            case.bases,
            Probe,
            (contraction, columns.to_vec()),
        );
        let got =
            (plan.output(Probe).got.lock().expect("unpoisoned").take()).expect("the probe ran");
        let mut water = case.water();
        water.c = got.c;
        let point = Self {
            case,
            contraction,
            water,
            root: got.root,
            h_mo: got.h_mo,
            b_mo: got.b_mo,
            e_cas: got.e_cas,
            gradient_norm: got.gradient_norm,
            multipliers: got.multipliers,
            responses: got.responses,
            tangents: got.tangents,
            nuclear_gradient: got.nuclear_gradient,
            f_sa: got.f_sa,
        };
        (point, got.products)
    }

    /// The `3 n_atom` Cartesian coordinates.
    pub(crate) fn coordinates(&self) -> usize {
        3 * self.water.molecule.natoms() as usize
    }

    /// Along the Cartesian direction `d`: x^d = Σ_A d_A x^A, its total κ
    /// (`n_mo²`, column-major, κ_nr + κ_oo) and ċ, and t_d = Σ_A d_A t_A,
    /// its ḣ and Ḃ, every input linear in the displacement.
    pub(crate) fn along(&self, d: &[f64]) -> Tangent {
        self.tangents.along(d)
    }

    /// The case at R₀ + `r` (bohr, `3 A + k`) with the orbitals `c`
    /// (`n_ao × n_mo`): its AO core Hamiltonian and V_nn there, as a plan
    /// at R takes it.
    pub(crate) fn water_at(&self, r: &[f64], c: Vec<f64>) -> Water {
        let w = &self.water;
        let atoms: Vec<Atom> = (w.molecule.atoms().iter().enumerate())
            .map(|(a, atom)| Atom {
                position: Double3 {
                    x: atom.position.x + r[3 * a],
                    y: atom.position.y + r[3 * a + 1],
                    z: atom.position.z + r[3 * a + 2],
                },
                ..*atom
            })
            .collect();
        let molecule = Molecule::new(atoms, w.molecule.charge(), w.molecule.multiplicity());
        self.case.water_at(molecule, c)
    }

    /// The inputs at R₀ + `r` (bohr, `3 A + k`) and the parameters
    /// `(kappa, c_dot)` (the module's "The one parametrization"): one plan
    /// at R for B.
    ///
    /// # Panics
    /// If the plan fails.
    pub(crate) fn inputs_at(&self, r: &[f64], (kappa, c_dot): (&[f64], &[f64])) -> Inputs {
        let moved = self.case.moved(&self.water, r, kappa);

        // e^𝒦 c: c cos|u| + û sin|u|, u = ċ − (c·ċ) c.
        let along: f64 = self.root.iter().zip(c_dot).map(|(a, b)| a * b).sum();
        let u: Vec<f64> = (c_dot.iter().zip(&self.root))
            .map(|(d, c)| d - along * c)
            .collect();
        let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
        let (cos, sinc) = match norm > 0.0 {
            true => (norm.cos(), norm.sin() / norm),
            false => (1.0, 1.0),
        };
        let root = (self.root.iter().zip(&u))
            .map(|(c, u)| cos * c + sinc * u)
            .collect();
        Inputs { root, ..moved }
    }
}

/// The probe's extra: the contraction and the columns
/// [`Point::build_with`] takes.
type Columns = (Contraction, Vec<Vec<f64>>);

/// What the probe reads off the point, on the host.
struct Got {
    c: Vec<f64>,
    root: Vec<f64>,
    h_mo: Vec<f64>,
    b_mo: Vec<f64>,
    e_cas: f64,
    gradient_norm: f64,
    multipliers: Multipliers,
    responses: Responses,
    tangents: Tangent,
    nuclear_gradient: Vec<f64>,
    f_sa: Vec<f64>,
    products: Vec<Vec<f64>>,
}

struct ProbeOutput {
    pass: Option<gradient::Spans>,
    sa: Sa,
    physical: Physical,
    lagrangian: PointLagrangian,
    /// Z, z, D and W on gpu0.
    on_gpu: [DeviceBuf<f64>; 4],
    /// The products' x_o, x_c, y_o and y_c on gpu0.
    columns: [DeviceBuf<f64>; 4],
    got: std::sync::Mutex<Option<Got>>,
}

/// The point's probe.
#[derive(Clone, Copy)]
struct Probe;

/// Every step's `load` and `write`: the bus neither loads nor writes.
macro_rules! no_files {
    ($bus:ty) => {
        fn load(
            _: &mut Self::Output,
            _: &View<'_, $bus, Self>,
            _: &mut Held<'_>,
            _: &StepStreams,
            _: &Lease<'_>,
        ) -> Status {
            unreachable!("the bus never loads {}", Self::NAME)
        }
        fn write(
            _: &Self::Output,
            _: &View<'_, $bus, Self>,
            _: &mut Held<'_>,
            _: &StepStreams,
            _: &WriteScratch<'_>,
        ) -> Status {
            Ok(())
        }
    };
}

impl Step<Run<ProbeOutput, Columns>> for Probe {
    const NAME: &'static str = "point";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<ProbeOutput, Columns>) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Columns>) -> Placement {
        Placement::AllGpus
    }

    fn demands(
        s: &Shared<Columns>,
        gpus: usize,
        on: &mut Demands<'_, Run<ProbeOutput, Columns>, Self>,
    ) {
        let w = &s.water;
        let calls = [
            Cas::demands(s),
            reference_point::least(s),
            gradient::adjoint_least(&s.dims, &s.aux, (w.n_core + w.n_act, w.n_mo), gpus),
        ];
        let (device, pinned) =
            (calls.into_iter()).fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)));
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Columns>, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let w = &s.water;
        let (n, m, nc, a) = (s.dims.n_ao, w.n_mo, w.n_core, w.n_act);
        let (dim, count) = (s.dim(), s.count());
        gradient::adjoint_fits(
            &s.dims,
            &s.aux,
            (nc + a, m),
            budget.gpus(),
            (None, u64::MAX),
            1,
        )?;
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        // The pass's tenants first, where its manager calls take them.
        let pass = gradient::Spans::lagrangian(
            &s.dims,
            s.basis.natoms() as usize,
            (m, nc, a),
            (1, dim),
            1,
        );
        let (d, p) = pass.gpu0();
        let _: Span<u8> = device.span(d);
        let _: Span<u8> = pinned.span(p);
        let sa = Sa::new(s, budget, (&mut device, &mut pinned), &[1.0])?
            .started_at(w.c.clone())
            .converged_to(water::SA_POINT_TOL_GRAD)
            .gauged(GAUGE);
        let physical = Physical::new(s, budget, (&mut device, &mut pinned))?;
        let floor = match s.extra.0 {
            Contraction::Sc => 0.0,
            Contraction::Pc => PC_FLOOR,
        };
        let lagrangian =
            PointLagrangian::under(s, budget, (&mut device, &mut pinned), (s.extra.0, floor))?;
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        crate::common::lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            pass: Some(pass),
            sa,
            physical,
            lagrangian,
            on_gpu: [count, dim, n * n, n * n].map(|len| budget.device(0, len)),
            columns: [count, dim, count, dim].map(|len| budget.device(0, len)),
            got: std::sync::Mutex::new(None),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run<ProbeOutput, Columns>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let w = &s.water;
        let (m, nc, a, dim, count) = (w.n_mo, w.n_core, w.n_act, s.dim(), s.count());
        let n3 = 3 * w.molecule.natoms() as usize;
        let ProbeOutput {
            pass: spans,
            sa,
            physical,
            lagrangian,
            on_gpu,
            columns,
            got,
        } = out;
        let mut tenants = spans.take().expect("laid out once").carve(lease)?;
        let mut scratch = lease.device(0, physical.scratch());
        let point = sa.run(s, manager, held, lease, |held, mut p| {
            let responses = physical.run(s, manager, held, lease, &mut p)?;
            let identity: Vec<Vec<f64>> = (0..n3)
                .map(|x| (0..n3).map(|y| f64::from(u8::from(x == y))).collect())
                .collect();
            let tangents = physical.along(s, held, &p, &responses, &identity, &mut scratch)?;
            let multipliers = lagrangian.run(s, manager, held, lease, &mut p)?;
            let [z_o, z_c, d, w_ao] = on_gpu;
            let passed = point_lagrangian::pass(
                (manager, held),
                &mut tenants,
                (&s.dims, &s.basis, &s.aux),
                ((p.c, m), (nc, a)),
                (p.sets, part(&p.roots, 0, dim), p.weights),
                (
                    part(&p.fock.inactive, 0, m * m),
                    p.ppaa_papa.0,
                    p.ppaa_papa.1,
                ),
                (
                    (&[1.0], None),
                    (&multipliers.z_o, &multipliers.z_c, &[]),
                    &multipliers.adjoint(),
                ),
                [z_o, z_c, d, w_ao],
                p.staging,
            )?;
            let end = p.staging.take().expect("the staging is home");
            let (root, end) = download_at(held.gpu(0).stream(), &p.roots, (0, dim), end)?;
            *p.staging = Some(end);
            let mut products = Vec::new();
            let [x_o, x_c, y_o, y_c] = columns;
            for v in &s.extra.1 {
                let mut end = p.staging.take().expect("the staging is home");
                for (from, to) in [
                    (&v[..count], &mut *x_o),
                    (&v[count..count + dim], &mut *x_c),
                ] {
                    end = upload_at(held.gpu(0).stream(), from, to, 0, end)?;
                }
                p.relaxed.apply_coupled(
                    held,
                    1,
                    (&part(x_o, 0, count), &part(x_c, 0, dim), &[]),
                    (
                        &mut part_mut(y_o, 0, count),
                        &mut part_mut(y_c, 0, dim),
                        &mut [],
                    ),
                )?;
                let mut product = Vec::with_capacity(count + dim);
                for (from, len) in [(&*y_o, count), (&*y_c, dim)] {
                    end = (held.gpu(0).stream())
                        .download(end, &part(from, 0, len))?
                        .sync()?;
                    product.extend_from_slice(&end[..len]);
                }
                *p.staging = Some(end);
                products.push(product);
            }
            Ok(Got {
                c: p.host_c.to_vec(),
                root,
                h_mo: p.host_h.to_vec(),
                b_mo: p.host_b.to_vec(),
                e_cas: p.energies[0],
                gradient_norm: p.gradient.iter().map(|g| g * g).sum::<f64>().sqrt(),
                multipliers,
                responses,
                tangents,
                nuclear_gradient: point_lagrangian::sum((&s.basis, &s.aux, &w.molecule), &passed),
                f_sa: p.f_sa.clone(),
                products,
            })
        })?;
        *got.get_mut().expect("unpoisoned") = Some(point);
        Ok(())
    }

    no_files!(Run<ProbeOutput, Columns>);
}

/// B over a moved point's orbitals: the manager's rows read back whole,
/// over the shared water's C on the host.
struct MovedOutput {
    b: Vec<f64>,
}

#[derive(Clone, Copy)]
struct MovedB;

impl Step<Run<MovedOutput, ()>> for MovedB {
    const NAME: &'static str = "moved";
    type Output = MovedOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<MovedOutput, ()>) -> &Slot<MovedOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<()>) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(_: &Shared<()>, budget: &Budget<'_>) -> Result<MovedOutput> {
        crate::common::lock_eri_and_every_gpu(budget);
        Ok(MovedOutput { b: Vec::new() })
    }

    fn compute(
        out: &mut MovedOutput,
        view: &View<'_, Run<MovedOutput, ()>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (rows, _) = view.read(EriS).manager.b_whole()?;
        out.b = water::host_b_mo(&s.dims, &s.basis, &rows, &s.water.c, s.water.n_mo);
        Ok(())
    }

    no_files!(Run<MovedOutput, ()>);
}
