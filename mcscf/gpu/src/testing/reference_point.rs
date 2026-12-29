//! A carried NEVPT2 Hessian golden's reference point
//! (`docs/nevpt2_hessian.md`, "The parameter response and the tangent"),
//! with the physical total tangent t of each coordinate: what a test of a
//! Hessian part along a real nuclear coordinate takes.
//!
//! - **The point** ([`Golden::load`]): the golden's molecule
//!   (`tests/data/nevpt2_hessian/<case>.json`, bohr) in its basis over
//!   cc-pVDZ-JKFIT, the AO core Hamiltonian from the host's integrals, and
//!   the committed start `nevpt2_point_<case>_c.npy`
//!   (`tools/emit/nevpt2_reference_point.py`: PySCF's DF-CASSCF at the
//!   golden's `active`, polished to |g| < 1e-10, in PySCF's AO order, its
//!   rows taken to the tree's by [`super::pyscf_rows`]). The test converges
//!   the one-root DF-CASSCF again from it with this tree's solver
//!   ([`water::Sa`] at weight 1, from [`water::Sa::started_at`]), the CI the
//!   solver's own lowest root, and canonicalizes the core and the virtuals
//!   over f.
//! - **The gauge is the point's** ([`water::Sa::gauged`] at [`GAUGE`]):
//!   each canonical orbital's sign and the root's are read off fixed
//!   random vectors before the integrals at the canonical orbitals are
//!   taken, an active orbital's carried into the root and the RDMs so the
//!   point stays the solve's, so h_MO, B_MO, λ^x and t are the
//!   same on every card, and a
//!   consumer's committed reference holds on both.
//! - **t per coordinate** ([`Physical::run`]): S^x and h^x of every atom
//!   on the host, M¹, the derivative's right-hand sides
//!   (`derivative::Tenants::run`) and its MO integrals' derivatives
//!   (`derivative::Tenants::integrals`: h^x, τ^x, W^x), the CP-CASSCF's
//!   λ^x by the block solve over the point's H̃, a column at a time (its
//!   response is laid out for one), at the response tolerance
//!   1e-10, then [`Physical::along`] combines each input along a
//!   coordinate's row Q (q = Σ_x Q_x R_x, every input linear in the
//!   displacement) and hands them to `hessian_tangents::tangents`.
//! - **Over a state average** ([`Physical::sa`]): the same at the point's
//!   roots and weights, the walk's right-hand sides those of every root
//!   and of Θ, the rotating pairs' (`zvector::rotating_pairs`), the block
//!   solve over the roots with Θ, and `hessian_tangents::qd_tangents` in
//!   place of `tangents`, ċ_r = ξ_r + Σ_s θ_sr c_s.
//! - **At dynamic weights** ([`Physical::run_dynamic`];
//!   `docs/nevpt2_hessian.md`, "Dynamic weights": the responses): the
//!   orbital rows gain Σ_rs W′_rs E_s^(x) g_r, E_s^(x) the walk's H̃^x
//!   diagonal plus V_nn^x (`df_hessian`'s `combine`), the block solve
//!   takes Woodbury's term over the roots' G and Z-vectors, and each
//!   root's dE_s/dx = E_s^(x) + g_s·λ^x gives the weight slot ẇ^x = W′
//!   dE/dx (`weight_tangents`), which [`Physical::along`] hands to
//!   `qd_tangents`.

use crate::derivative::{self, Point, Stacks};
use crate::dynamic_hessian::right_hand_side;
use crate::nevpt2::hessian_tangents::{
    qd_tangents, qd_tangents_scratch, tangents, tangents_scratch, weight_tangents,
};
use crate::zvector::{BlockSpans, Dynamic, Lambda, rotating_pairs};
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::{Molecule, nuclear_repulsion_energy, nuclear_repulsion_gradient};
use fb_ci::sigma::SigmaSpans;
use fb_core::error_handling::Result;
use fb_core::primitives::unpack_lower;
use fb_core::types::Double3;
use fb_core_gpu::budget::{Budget, DeviceBuf, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::testing::{download_at, upload_at};
use fb_integrals::df_eri::EriManager;
use fb_integrals_host::df_metric_hessian::metric_derivative_into;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::point_charges;
use serde_json::Value;

use super::pyscf_rows;
use super::water::{self, SaPoint, Shared, Water};

/// The gauge's seeds: the orbitals' reference vector over the AOs, the
/// root's over its determinants.
pub const GAUGE: [u64; 2] = [40_310, 40_311];

/// A carried golden's case: its document, the basis's name, the CASSCF
/// energy it records and that energy's bar (its `tolerances.analytic`),
/// and its coordinates' rows over the `3 n_atom` Cartesians, with their
/// labels and irreps.
pub struct Golden {
    /// The case.
    pub name: String,
    /// Its document.
    pub doc: Value,
    /// The basis's name.
    pub basis: String,
    /// The CASSCF energy the document records.
    pub energy: f64,
    /// That energy's bar, the document's `tolerances.analytic`.
    pub bar: f64,
    /// The coordinates' rows over the `3 n_atom` Cartesians.
    pub coordinates: Vec<Vec<f64>>,
    /// The coordinates' labels.
    pub labels: Vec<String>,
    /// The coordinates' irreps.
    pub irreps: Vec<String>,
}

impl Golden {
    /// `name`'s golden and its point as a [`Water`]: the molecule, the
    /// sizes, the committed start in the tree's AO order, h and E_nuc.
    ///
    /// # Panics
    /// If a file or a key is missing, or the start's extent is not the
    /// golden's.
    pub fn load(name: &str) -> (Golden, Water) {
        let path = super::data_dir().join(format!("nevpt2_hessian/{name}.json"));
        let doc: Value = serde_json::from_str(&std::fs::read_to_string(&path).expect("the golden"))
            .expect("the golden's JSON");
        let floats = |v: &Value| -> Vec<f64> {
            v.as_array()
                .expect("an array")
                .iter()
                .map(|x| x.as_f64().expect("a number"))
                .collect()
        };
        let atoms: Vec<Atom> = (doc["atoms"].as_array().expect("atoms").iter())
            .map(|a| {
                let at = floats(&a["coord"]);
                Atom {
                    position: Double3 {
                        x: at[0],
                        y: at[1],
                        z: at[2],
                    },
                    element: Element::from_symbol(a["symbol"].as_str().expect("a symbol")),
                }
            })
            .collect();
        let molecule = Molecule::new(atoms, 0, 1);
        let basis_name = doc["basis"]["name"]
            .as_str()
            .expect("a basis")
            .to_lowercase();
        let basis = fb_io::basis::resolve_basis(&basis_name)
            .unwrap()
            .primitive_normalized()
            .place(&molecule)
            .unwrap();
        let size = |key: &str| doc[key].as_u64().expect("a size") as usize;
        let (n, n_core, n_act, electrons) =
            (size("nao"), size("ncore"), size("ncas"), size("nelecas"));
        let pyscf =
            fb_io::npy::read_npy(&super::data_dir().join(format!("nevpt2_point_{name}_c.npy")))
                .expect("the committed start")
                .data;
        assert_eq!(pyscf.len(), n * n, "the start is n_ao × n_mo");
        let mut c = pyscf.clone();
        for (to, &from) in pyscf_rows(&basis).iter().enumerate() {
            for i in 0..n {
                c[to + n * i] = pyscf[from + n * i];
            }
        }
        let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
        let charges = point_charges(&molecule);
        let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
        let mut h: Vec<f64> = kinetic.iter().zip(&potential).map(|(t, v)| t + v).collect();
        h.resize(n * n, 0.0);
        unpack_lower(n, &mut h);
        let coordinates = &doc["coordinates"];
        let strings = |v: &Value| -> Vec<String> {
            (v.as_array().expect("an array").iter())
                .map(|x| x.as_str().expect("a string").to_owned())
                .collect()
        };
        let golden = Golden {
            name: name.to_owned(),
            energy: doc["energies"]["casscf"]
                .as_f64()
                .expect("the CASSCF energy"),
            bar: doc["tolerances"]["analytic"].as_f64().expect("the bar"),
            coordinates: (coordinates["vectors"].as_array().expect("the rows").iter())
                .map(floats)
                .collect(),
            labels: strings(&coordinates["labels"]),
            irreps: strings(&coordinates["irreps"]),
            basis: basis_name,
            doc,
        };
        let e_nuc = nuclear_repulsion_energy(&molecule);
        let water = Water {
            molecule,
            n_mo: n,
            n_core,
            n_act,
            c,
            h,
            e_nuc,
            electrons: (electrons / 2, electrons - electrons / 2),
        };
        (golden, water)
    }
}

/// The first derivatives of S and of `T + V` over every atom.
pub fn one_electron<E>(s: &Shared<E>) -> (Vec<f64>, Vec<f64>) {
    let n = s.dims.n_ao;
    let atoms = 0..s.water.molecule.natoms() as usize;
    let len = 3 * atoms.len() * n * n;
    let (mut sx, mut tx, mut vx) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
    overlap_derivative_into(&s.basis, atoms.clone(), &mut sx);
    kinetic_derivative_into(&s.basis, atoms.clone(), &mut tx);
    let charges = point_charges(&s.water.molecule);
    potential_en_derivative_into(&s.basis, &charges, atoms, &mut vx);
    for (t, v) in tx.iter_mut().zip(&vx) {
        *t += v;
    }
    (sx, tx)
}

/// What [`Physical::run`] reads off the point, every Cartesian
/// coordinate's: the derivative's MO integrals (h^x and τ^x `n_mo²` a
/// coordinate, W^x `n_aux n_mo²`), the CP columns (λ_o over the packed
/// pairs, λ_c over every root's determinants, root r's at `r dim` of a
/// coordinate, and Θ, a rotating pair each, none at one root), each
/// column's products and unreduced residual.
#[derive(Default)]
pub struct Inputs {
    /// h^x, `n_mo²` a coordinate.
    pub h_x: Vec<f64>,
    /// τ^x, `n_mo²` a coordinate.
    pub tau: Vec<f64>,
    /// W^x, `n_aux n_mo²` a coordinate.
    pub w: Vec<f64>,
    /// λ_o over the packed pairs, a coordinate's after another's.
    pub z_o: Vec<f64>,
    /// λ_c over every root's determinants, root r's at `r dim` of a
    /// coordinate.
    pub z_c: Vec<f64>,
    /// Θ, a rotating pair each, none at one root.
    pub theta: Vec<f64>,
    /// Each column's products.
    pub products: Vec<usize>,
    /// Each column's unreduced residual.
    pub residuals: Vec<f64>,
    /// At dynamic weights ([`Physical::run_dynamic`]; empty at fixed),
    /// each root's dE_s/dx = E_s^(x) + V_nn^x + g_s·λ^x and the weight
    /// slot ẇ^x, `R × 3 n_atom` at `s + R x` each.
    pub total: Vec<f64>,
    /// The weight slot ẇ^x beside `total`, in its layout.
    pub w_dot: Vec<f64>,
}

/// The total tangent along each of a set of coordinates
/// ([`Physical::along`]): ḣ and κ `n_mo²` a coordinate (κ column-major),
/// Ḃ `n_aux n_mo²` in B_MO's layout, ċ every root's determinants.
#[derive(Default)]
pub struct Tangent {
    /// ḣ, `n_mo²` a coordinate.
    pub h_dot: Vec<f64>,
    /// Ḃ, `n_aux n_mo²` a coordinate in B_MO's layout.
    pub b_dot: Vec<f64>,
    /// κ, `n_mo²` a coordinate, column-major.
    pub kappa: Vec<f64>,
    /// ċ, every root's determinants.
    pub c_dot: Vec<f64>,
    /// At dynamic weights the weight slot ẇ, `R` a coordinate (empty at
    /// fixed).
    pub w_dot: Vec<f64>,
    /// PC's recorded pairs (none under SC), and the largest |κ_oo|.
    pub recorded: usize,
    /// The largest |κ_oo|.
    pub max_kappa_oo: f64,
}

impl Tangent {
    /// Along the Cartesian direction `d` of a run of every Cartesian
    /// coordinate's (`3 n_atom` blocks a stack, `d` one weight a block):
    /// Σ_A d_A t_A, every input linear in the displacement.
    pub fn along(&self, d: &[f64]) -> Tangent {
        let n3 = d.len();
        let combine = |from: &[f64]| -> Vec<f64> {
            let per = from.len() / n3;
            let mut out = vec![0.0; per];
            for (x, w) in d.iter().enumerate() {
                for (o, v) in out.iter_mut().zip(&from[x * per..(x + 1) * per]) {
                    *o += w * v;
                }
            }
            out
        };
        Tangent {
            h_dot: combine(&self.h_dot),
            b_dot: combine(&self.b_dot),
            kappa: combine(&self.kappa),
            c_dot: combine(&self.c_dot),
            w_dot: if self.w_dot.is_empty() {
                Vec::new()
            } else {
                combine(&self.w_dot)
            },
            recorded: self.recorded,
            max_kappa_oo: self.max_kappa_oo,
        }
    }
}

/// The tenants and buffers of the physical tangents past [`water::Sa`]'s:
/// the derivative's walk and the block solve laid out for every atom in
/// one run and every coordinate in one batch, `tangents`' scratch (over a
/// state average `qd_tangents`') at `3 n_atom` coordinates, and on gpu0
/// M¹, the inputs and the stacks.
pub struct Physical {
    walk: Option<derivative::Spans>,
    block: Option<BlockSpans>,
    scratch: Option<Span<f64>>,
    m1: DeviceBuf<f64>,
    h_x: DeviceBuf<f64>,
    tau: DeviceBuf<f64>,
    w: DeviceBuf<f64>,
    z_o: DeviceBuf<f64>,
    z_c: DeviceBuf<f64>,
    /// ḣ's stack.
    pub h_dot: DeviceBuf<f64>,
    /// Ḃ's stack.
    pub b_dot: DeviceBuf<f64>,
    /// κ's stack.
    pub kappa: DeviceBuf<f64>,
    /// ċ over a state average, `qd_tangents`' (empty at one root).
    c_dot: DeviceBuf<f64>,
    /// The host end of every read and upload, and `tangents`'.
    pub host: Option<PinnedBuf<f64>>,
}

/// The manager's least for [`Physical::run`]'s calls past the point's.
pub fn least<E>(s: &Shared<E>) -> (usize, usize) {
    let w = &s.water;
    let (m, nc, a) = (w.n_mo, w.n_core, w.n_act);
    let calls = [
        water::Cas::demands(s),
        derivative::least(&s.dims, &s.aux, (m, nc, a)),
        EriManager::transform_derivative_least(&s.dims, &s.aux, (m, m)),
    ];
    calls
        .into_iter()
        .fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)))
}

impl Physical {
    /// The tenants after what `device` and `pinned` hold, and the buffers
    /// from `budget`, at one root.
    ///
    /// # Errors
    /// [`Physical::sa`]'s.
    pub fn new<E>(
        s: &Shared<E>,
        budget: &Budget<'_>,
        layouts: (&mut Layout, &mut Layout),
    ) -> Result<Physical> {
        Physical::sa(s, budget, layouts, 1)
    }

    /// [`Physical::new`] over a state average of `roots` roots.
    ///
    /// # Errors
    /// The sigma's sizing's and `tangents_scratch`'s, or over a state
    /// average `qd_tangents_scratch`'s.
    pub fn sa<E>(
        s: &Shared<E>,
        budget: &Budget<'_>,
        (device, pinned): (&mut Layout, &mut Layout),
        roots: usize,
    ) -> Result<Physical> {
        let w = &s.water;
        let f = s.functional();
        let (m, nc, a, q) = (w.n_mo, w.n_core, w.n_act, s.dims.n_aux);
        let (dim, count) = (s.dim(), s.count());
        let n3 = 3 * w.molecule.natoms() as usize;
        let sizing = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let walk = derivative::Spans::new(
            (device, pinned),
            &s.dims,
            &sizing,
            (m, nc, a),
            (roots, n3 / 3),
        );
        let block = BlockSpans::new(device, pinned, (count, roots, dim), 1);
        let (need, host) = match roots {
            1 => tangents_scratch(&f, dim, n3)?,
            _ => qd_tangents_scratch(&f, dim, roots, n3)?,
        };
        let scratch = device.span(need);
        let dev = |len: usize| budget.device(0, len.max(1));
        let (m2, qm2) = (m * m, q * m * m);
        Ok(Physical {
            walk: Some(walk),
            block: Some(block),
            scratch: Some(scratch),
            m1: dev(3 * q * q),
            h_x: dev(n3 * m2),
            tau: dev(n3 * m2),
            w: dev(n3 * qm2),
            z_o: dev(n3 * count),
            z_c: dev(n3 * roots * dim),
            h_dot: dev(n3 * m2),
            b_dot: dev(n3 * qm2),
            kappa: dev(n3 * m2),
            c_dot: dev(if roots > 1 { n3 * roots * dim } else { 0 }),
            host: Some(budget.pinned(0, host.max(n3 * qm2).max(3 * q * q).max(n3 * roots * dim))),
        })
    }

    fn down(
        held: &mut Held<'_>,
        host: &mut Option<PinnedBuf<f64>>,
        from: &impl DeviceSlice<f64>,
        len: usize,
    ) -> Result<Vec<f64>> {
        let end = host.take().expect("the host end is home");
        let (got, end) = download_at(held.gpu(0).stream(), from, (0, len), end)?;
        *host = Some(end);
        Ok(got)
    }

    fn up(
        held: &mut Held<'_>,
        host: &mut Option<PinnedBuf<f64>>,
        from: &[f64],
        to: &mut DeviceBuf<f64>,
    ) -> Result<()> {
        let end = host.take().expect("the host end is home");
        let end = upload_at(held.gpu(0).stream(), from, to, 0, end)?;
        *host = Some(end);
        Ok(())
    }

    /// Every Cartesian coordinate's inputs at the point `p` (the module's
    /// "t per coordinate", over its roots): the right-hand sides and the MO
    /// integrals' derivatives in one run of every atom, then the CP columns.
    ///
    /// # Errors
    /// The walk's, the solve's, an upload's or a read's.
    pub fn run<E>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        lease: &Lease<'_>,
        p: &mut SaPoint<'_, '_, '_>,
    ) -> Result<Inputs> {
        self.run_dynamic(s, manager, held, lease, p, None)
    }

    /// [`Physical::run`] at dynamic weights (the module's "At dynamic
    /// weights") when `dynamic` gives W′'s function at the point's
    /// energies, the roots' G and their Z-vectors: the W′ term on the
    /// right-hand sides, Woodbury's in the solve, and dE/dx and ẇ^x in the
    /// inputs.
    ///
    /// # Errors
    /// [`Physical::run`]'s, and `weight_tangents`' for a converged weight
    /// under its floor.
    ///
    /// # Panics
    /// If called after a run: its tenants are carved once.
    #[allow(
        clippy::too_many_lines,
        reason = "the walk, the W′ term, the solve, then the weight slot"
    )]
    pub fn run_dynamic<E>(
        &mut self,
        s: &Shared<E>,
        manager: &EriManager,
        held: &mut Held<'_>,
        lease: &Lease<'_>,
        p: &mut SaPoint<'_, '_, '_>,
        dynamic: Option<&Dynamic<'_>>,
    ) -> Result<Inputs> {
        let w = &s.water;
        let (m, q) = (w.n_mo, s.dims.n_aux);
        let (dim, count) = (s.dim(), s.count());
        let (nr, n_rot) = (
            p.weights.len(),
            rotating_pairs(p.weights).filter(|&r| r).count(),
        );
        let n_atom = w.molecule.natoms() as usize;
        let n3 = 3 * n_atom;
        let (m2, qm2) = (m * m, q * m * m);
        let (sx, hx) = one_electron(s);
        let mut m1 = vec![0.0; 3 * q * q];
        metric_derivative_into(&s.aux, &mut m1);
        Self::up(held, &mut self.host, &m1, &mut self.m1)?;
        let mut walk = self.walk.take().expect("laid out once").carve(lease);
        let point = Point {
            c: p.c,
            h: p.h_ao,
            fock: p.fock,
            integrals: p.ppaa_papa,
            rdms: p.rdms,
            roots: p.roots,
            weights: p.weights,
        };
        let (mut fock_x, mut rhs_o, mut rhs_c, mut rhs_t, mut ham) = (
            vec![0.0; n3 * m2],
            vec![0.0; n3 * count],
            vec![0.0; n3 * nr * dim],
            vec![0.0; n3 * n_rot],
            vec![0.0; n3 * nr * nr],
        );
        walk.run(
            manager,
            (&s.dims, (&s.basis, &s.aux)),
            held,
            (&mut *p.spare, p.sets),
            0..n_atom,
            (&sx, &hx),
            part(&self.m1, 0, 3 * q * q),
            &point,
            &mut Stacks {
                fock: &mut fock_x,
                rhs_orbital: &mut rhs_o,
                rhs_ci: &mut rhs_c,
                rhs_theta: &mut rhs_t,
                hamiltonian: &mut ham,
            },
        )?;
        walk.integrals(
            manager,
            (&s.dims, (&s.basis, &s.aux)),
            held,
            0..n_atom,
            (&sx, &hx),
            part(&self.m1, 0, 3 * q * q),
            p.c,
            (
                &mut part_mut(&mut self.h_x, 0, n3 * m2),
                &mut part_mut(&mut self.tau, 0, n3 * m2),
                &mut part_mut(&mut self.w, 0, n3 * qm2),
            ),
        )?;
        let mut got = Inputs {
            z_o: vec![0.0; n3 * count],
            z_c: vec![0.0; n3 * nr * dim],
            theta: vec![0.0; n3 * n_rot],
            products: vec![0; n3],
            residuals: vec![0.0; n3],
            ..Inputs::default()
        };
        // At dynamic weights: E_s^(x) + V_nn^x, G, and Σ_rs W′_rs E_s^(x) g_r
        // on the orbital rows.
        let at_dynamic = match dynamic {
            Some(d) => {
                let vnn = nuclear_repulsion_gradient(&w.molecule);
                let energy_x: Vec<f64> = (0..nr * n3)
                    .map(|at| {
                        let (r, x) = (at % nr, at / nr);
                        ham[x * nr * nr + r + nr * r] + vnn[x]
                    })
                    .collect();
                let g = Self::down(held, &mut self.host, &d.gradients, nr * count)?;
                let coefficients = right_hand_side(d.weights.0, d.weights.1, &energy_x);
                for x in 0..n3 {
                    let rows = &mut rhs_o[x * count..(x + 1) * count];
                    for (r, g_r) in g.chunks_exact(count).enumerate() {
                        let c = coefficients[r + nr * x];
                        rows.iter_mut().zip(g_r).for_each(|(to, g)| *to += c * g);
                    }
                }
                Some((d.weights, energy_x, g))
            }
            None => None,
        };
        let mut block = self.block.take().expect("laid out once").carve(lease);
        block.solve(
            held,
            p.relaxed,
            (&rhs_o, &rhs_c, &rhs_t),
            &p.diagonal,
            water::TOLERANCE,
            dynamic,
            None,
            &mut Lambda {
                orbital: &mut got.z_o,
                ci: &mut got.z_c,
                theta: &mut got.theta,
                products: &mut got.products,
                residuals: &mut got.residuals,
            },
        )?;
        got.h_x = Self::down(held, &mut self.host, &self.h_x, n3 * m2)?;
        got.tau = Self::down(held, &mut self.host, &self.tau, n3 * m2)?;
        got.w = Self::down(held, &mut self.host, &self.w, n3 * qm2)?;
        if let Some(((weights, energies), energy_x, g)) = at_dynamic {
            got.total = (0..nr * n3)
                .map(|at| {
                    let (r, x) = (at % nr, at / nr);
                    let (g_r, l) = (&g[r * count..][..count], &got.z_o[x * count..][..count]);
                    energy_x[at] + g_r.iter().zip(l).map(|(u, v)| u * v).sum::<f64>()
                })
                .collect();
            got.w_dot = vec![0.0; nr * n3];
            weight_tangents(Some(weights), energies, &got.total, &mut got.w_dot)?;
        }
        Ok(got)
    }

    /// `tangents`' scratch, its span laid out once, for the caller to
    /// carve once and hand to every [`Physical::along`].
    ///
    /// # Panics
    /// If it was taken before.
    pub fn scratch(&mut self) -> Span<f64> {
        self.scratch.take().expect("laid out once")
    }

    /// t along each of `rows` (each `3 n_atom` long, a coordinate q =
    /// Σ_x Q_x R_x) at the point `p` from the Cartesian `inputs`: each
    /// input combined on the host along the row, up, and
    /// `hessian_tangents::tangents` (over a state average `qd_tangents`
    /// at the point's weights and energies, Θ the CP columns' and, from
    /// [`Physical::run_dynamic`]'s inputs, the weight slot ẇ) over the
    /// run of `rows.len()` coordinates under SC's rule in `scratch`
    /// ([`Physical::scratch`]'s); the stacks on gpu0 ([`Physical`]'s
    /// `h_dot`, `b_dot`, `kappa`, the rows' first) and read back.
    ///
    /// # Errors
    /// `tangents`' or `qd_tangents`', and an upload's or a read's.
    #[allow(
        clippy::too_many_arguments,
        reason = "the point, the inputs, the rows and the scratch"
    )]
    pub fn along<E>(
        &mut self,
        s: &Shared<E>,
        held: &mut Held<'_>,
        p: &SaPoint<'_, '_, '_>,
        inputs: &Inputs,
        rows: &[Vec<f64>],
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Tangent> {
        let f = s.functional();
        let (m, q) = (f.n_mo(), f.counts.aux);
        let (dim, count) = (s.dim(), s.count());
        let nr = p.weights.len();
        let (m2, qm2, k) = (m * m, q * m * m, rows.len());
        let combine = |from: &[f64], per: usize| -> Vec<f64> {
            let mut out = vec![0.0; k * per];
            for (j, row) in rows.iter().enumerate() {
                for (x, weight) in row.iter().enumerate() {
                    if *weight == 0.0 {
                        continue;
                    }
                    for (o, v) in out[j * per..(j + 1) * per].iter_mut().zip(&from[x * per..]) {
                        *o += weight * v;
                    }
                }
            }
            out
        };
        for (from, per, to) in [
            (&inputs.h_x, m2, &mut self.h_x),
            (&inputs.tau, m2, &mut self.tau),
            (&inputs.w, qm2, &mut self.w),
            (&inputs.z_o, count, &mut self.z_o),
            (&inputs.z_c, nr * dim, &mut self.z_c),
        ] {
            Self::up(held, &mut self.host, &combine(from, per), to)?;
        }
        if nr > 1 {
            let cp = combine(
                &inputs.theta,
                rotating_pairs(p.weights).filter(|&r| r).count(),
            );
            let w_dot = (!inputs.w_dot.is_empty()).then(|| combine(&inputs.w_dot, nr));
            let response = qd_tangents(
                held.gpu(0),
                &f,
                (p.weights, &p.energies),
                (p.h_mo, p.b_mo),
                p.sets,
                &p.roots,
                (
                    part(&self.h_x, 0, k * m2),
                    part(&self.tau, 0, k * m2),
                    part(&self.w, 0, k * qm2),
                ),
                (
                    part(&self.z_o, 0, k * count),
                    part(&self.z_c, 0, k * nr * dim),
                    &cp,
                    w_dot.as_deref(),
                ),
                (0, false),
                (
                    &mut part_mut(&mut self.h_dot, 0, k * m2),
                    &mut part_mut(&mut self.b_dot, 0, k * qm2),
                    &mut part_mut(&mut self.c_dot, 0, k * nr * dim),
                    &mut part_mut(&mut self.kappa, 0, k * m2),
                ),
                &mut self.host,
                scratch,
            )?;
            return Ok(Tangent {
                h_dot: Self::down(held, &mut self.host, &self.h_dot, k * m2)?,
                b_dot: Self::down(held, &mut self.host, &self.b_dot, k * qm2)?,
                kappa: Self::down(held, &mut self.host, &self.kappa, k * m2)?,
                c_dot: Self::down(held, &mut self.host, &self.c_dot, k * nr * dim)?,
                w_dot: w_dot.unwrap_or_default(),
                recorded: response.inactive.degenerate.len(),
                max_kappa_oo: response.inactive.max_kappa_oo,
            });
        }
        let response = tangents(
            held.gpu(0),
            &f,
            (p.h_mo, p.b_mo),
            p.sets,
            &p.roots,
            (
                part(&self.h_x, 0, k * m2),
                part(&self.tau, 0, k * m2),
                part(&self.w, 0, k * qm2),
            ),
            (part(&self.z_o, 0, k * count), part(&self.z_c, 0, k * dim)),
            (0, false),
            (
                &mut part_mut(&mut self.h_dot, 0, k * m2),
                &mut part_mut(&mut self.b_dot, 0, k * qm2),
                &mut part_mut(&mut self.kappa, 0, k * m2),
            ),
            &mut self.host,
            scratch,
        )?;
        Ok(Tangent {
            h_dot: Self::down(held, &mut self.host, &self.h_dot, k * m2)?,
            b_dot: Self::down(held, &mut self.host, &self.b_dot, k * qm2)?,
            kappa: Self::down(held, &mut self.host, &self.kappa, k * m2)?,
            c_dot: combine(&inputs.z_c, dim),
            w_dot: Vec::new(),
            recorded: response.degenerate.len(),
            max_kappa_oo: response.max_kappa_oo,
        })
    }
}
