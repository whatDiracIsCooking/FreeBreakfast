//! The CASSCF's `df_hessian`'s body (`docs/casscf_hessian.md`, "Steps", "The
//! state-specific Hessian", "The state-averaged Hessian"): its scratch on
//! gpu0 ([`BodySpans`]) and the body itself ([`body`]), the active space,
//! the RDMs and Fock matrices at the weights, the derivative's walk in
//! runs of atoms, the field's columns, the explicit and connection passes
//! and, at a state average's root, z's part. The step declares the spans
//! in its `mem_budget`, carves its lease, fills the host's first
//! derivatives ([`FirstDerivatives`]) from its store and calls [`body`].

use std::ops::Range;

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet, StringSpans};
use fb_core::error_handling::{Result, Status};
use fb_core::{eq, le};
use fb_core_gpu::budget::{DeviceBuf, DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager};
use fb_integrals_host::pool::HostPool;
use fb_integrals_host::v_potential_en::point_charges;

use super::{
    Field, FieldSpans, GPU0, HessianStacks, PointRdms, Root, RootSpans, Targets, Which, combine,
    fold_run, matrices, mix_rdms, stack_columns,
};
use crate::derivative::{self, Point};
use crate::dynamic_weights::DynamicWeights;
use crate::exy::{self, Connection};
use crate::fock::{self, Matrices};
use crate::hessian_explicit::{self, Pieces};
use crate::orbital_pairs::Pairs;
use crate::root_rotation;
use crate::zeta_terms::{self, Polarized};
use crate::zvector::rotating_pairs;

/// The body's scratch on gpu0, one layout for `mem_budget`'s declaration
/// and the body's carving: [`hessian_explicit::Spans`]' first (its fit's
/// and pass's resident scratch at the start of each kind, as on every
/// other GPU), then [`exy::Spans`]' and [`derivative::Spans`]' (each with
/// its manager's records first), then the active-space integrals, γ and
/// Γ, the four Fock matrices, the Fock's and the RDMs' scratch, M¹, both
/// strings, the derivative's sigma and the active-space call's scratch;
/// pinned, the strings' staging, the half-transform's slab, the energy's
/// two sums, the host ends of γ, Γ and M¹, S^x of every coordinate, a
/// run's h^x and V^x, which h^x sums, and with dynamic weights z's orbital
/// and CI parts, which each root's fold reads; the field's
/// ([`FieldSpans`]).
pub struct BodySpans {
    device: Layout,
    pinned: Layout,
    explicit: hessian_explicit::Spans,
    connection: exy::Spans,
    derivative: derivative::Spans,
    h_eff: Span<f64>,
    eri: Span<f64>,
    ppaa: Span<f64>,
    papa: Span<f64>,
    gamma: Span<f64>,
    gamma2: Span<f64>,
    matrices: [Span<f64>; 4],
    fock: Span<f64>,
    rdm: Span<f64>,
    m1: Span<f64>,
    strings: StringSpans,
    sigma: SigmaSpans,
    active_space: ActiveSpaceScratch<Span<f64>>,
    h_slab: Span<f64>,
    h_energy: Span<f64>,
    h_gamma: Span<f64>,
    h_gamma2: Span<f64>,
    h_m1: Span<f64>,
    h_sx: Span<f64>,
    h_hx: Span<f64>,
    h_vx: Span<f64>,
    /// With dynamic weights z_o and z_c's host ends, empty otherwise.
    h_z: [Span<f64>; 2],
    /// A state average's root's own ([`RootSpans`]); none for one root.
    root: Option<RootSpans>,
    /// The field's ([`FieldSpans`]).
    field: FieldSpans,
    /// ζ's shares' ([`BodySpans::with_zeta`]); none without them.
    zeta: Option<ZetaSpans>,
}

/// ζ's shares' tenants past the body's own: [`zeta_terms::Spans`]', and
/// pinned the polarized halves ([`Polarized`]: γ^ζ, Γ^ζ, F^\[x\], the
/// orbital and CI right-hand sides and H̃^x over every coordinate) and the
/// skeleton share's pieces ([`Connection`]'s three and its D^AO and W,
/// [`Pieces`]' four and its W_PQ).
struct ZetaSpans {
    share: zeta_terms::Spans,
    polarized: [Span<f64>; 6],
    pieces: Span<f64>,
}

/// Where ζ's shares go ([`body_with_zeta`]), on the host:
/// [`zeta_terms::Tenants::lxy`]'s ∂²T/∂R∂R, `3 n_atom × 3 n_atom`, and
/// [`zeta_terms::Tenants::lxl`]'s ∂²T/∂R∂λ, a column of `count + dim
/// n_roots + n_roots (n_roots − 1) / 2` a coordinate, each in its
/// function's convention.
pub struct ZetaOut<'a> {
    /// ∂²T/∂R∂R at `x · 3 n_atom + y`, hartree/bohr².
    pub skeleton: &'a mut [f64],
    /// ∂²T/∂R∂λ, a column a coordinate.
    pub mixed: &'a mut [f64],
}

impl BodySpans {
    /// The spans over `n_atom` atoms of the core and active orbitals `(nc,
    /// a)` and the strings `sets`, the derivative and the connection's `R
    /// Γ` in runs of at most `most` atoms, at the average's `weights`: one
    /// root's, or past one a state average's root's, the explicit pass's,
    /// the connection's and the derivative's rotations laid out with
    /// [`RootSpans`], one set of RDMs and Fock matrices at fixed weights
    /// and with `dynamic` weights one a root. They are the next tenants of
    /// `device` and `pinned` on gpu0: the explicit pass's resident scratch
    /// starts past what those hold, on every GPU, and the two then hold
    /// [`Self::bytes`]; [`Self::with_zeta`]'s tenants extend the spans
    /// alone.
    ///
    /// # Errors
    /// [`Pairs::new`]'s, for a space that does not fit the orbitals, and
    /// [`SigmaSpans::new`]'s.
    #[allow(clippy::too_many_lines, reason = "one tenant a line")]
    pub fn new(
        layouts: (&mut Layout, &mut Layout),
        (eri, n_atom): (&EriDims, usize),
        (nc, a): (usize, usize),
        sets: &(StringSet, StringSet),
        most: usize,
        (weights, dynamic): (&[f64], bool),
    ) -> Result<BodySpans> {
        let (mut device, mut pinned) = (std::mem::take(layouts.0), std::mem::take(layouts.1));
        let start = (device.bytes(), pinned.bytes());
        let (n, q) = (eri.n_ao, eri.n_aux);
        let m = n;
        let orbitals = (m, nc, a);
        let dim = sets.0.count() * sets.1.count();
        let count = Pairs::new(m, nc, a)?.count();
        let roots = weights.len();
        let averaged = roots > 1;
        let explicit = hessian_explicit::Spans::past(start, eri, n_atom, orbitals, most);
        let explicit = if averaged {
            explicit.with_rotation()
        } else {
            explicit
        };
        let (d0, p0) = explicit.gpu0();
        let _: Span<u8> = device.span(d0 - start.0);
        let _: Span<u8> = pinned.span(p0 - start.1);
        let connection = exy::Spans::new((&mut device, &mut pinned), eri, n_atom, orbitals, most);
        let connection = if averaged {
            connection.with_rotation(&mut device)
        } else {
            connection
        };
        let sigma = SigmaSpans::new(&mut device, &sets.0, &sets.1)?;
        let derivative = derivative::Spans::new(
            (&mut device, &mut pinned),
            eri,
            &sigma,
            orbitals,
            (roots, most),
        );
        let derivative = if averaged {
            derivative.with_rotation((&mut device, &mut pinned))
        } else {
            derivative
        };
        let (m2a2, a4) = (m * m * a * a, a.pow(4));
        // The run's h^x and V^x, or every coordinate's at a state average.
        let hx = 3 * if averaged { n_atom } else { most } * n * n;
        let root = if averaged {
            Some(RootSpans::new(
                (&mut device, &mut pinned),
                eri,
                (n, orbitals),
                (dim, weights),
                (most, n_atom),
                count,
                dynamic,
            )?)
        } else {
            None
        };
        let field = FieldSpans::new((&mut device, &mut pinned), (n, m), (true, averaged));
        let folds = averaged && dynamic;
        let h_z = [count, roots * dim].map(|len| pinned.span(if folds { len } else { 0 }));
        let spans = BodySpans {
            h_eff: device.span(a * a),
            eri: device.span(a4),
            ppaa: device.span(m2a2),
            papa: device.span(m2a2),
            gamma: device.span(a * a),
            gamma2: device.span(a4),
            matrices: [m * m, m * m, m * m, count].map(|len| device.span(len)),
            fock: device.span(fock::scratch_len(n, m, a)),
            rdm: device.span(rdm::scratch_len(a, dim)),
            m1: device.span(3 * q * q),
            strings: StringSpans::new(&mut device, &mut pinned, sets, true),
            active_space: EriManager::active_space_scratch(&mut device, eri, (m, a)),
            h_slab: pinned.span(q * a * m),
            h_energy: pinned.span(2),
            h_gamma: pinned.span(a * a),
            h_gamma2: pinned.span(a4),
            h_m1: pinned.span(3 * q * q),
            h_sx: pinned.span(3 * n_atom * n * n),
            h_hx: pinned.span(hx),
            h_vx: pinned.span(hx),
            h_z,
            root,
            field,
            zeta: None,
            sigma,
            device,
            pinned,
            explicit,
            connection,
            derivative,
        };
        let _: Span<u8> = layouts.0.span(spans.device.bytes());
        let _: Span<u8> = layouts.1.span(spans.pinned.bytes());
        Ok(spans)
    }

    /// The spans with ζ's shares' tenants laid past the body's own
    /// ([`body_with_zeta`]), for a state average of `n_roots` roots over
    /// the manager `eri` and `n_atom` atoms, the core and active orbitals
    /// `(nc, a)`, `dim` determinants a root and the derivative's runs of at
    /// most `most` atoms, as [`Self::new`] took them: [`zeta_terms::Spans`]'
    /// on gpu0 and pinned, then pinned the polarized halves and the
    /// skeleton share's pieces.
    ///
    /// # Errors
    /// [`zeta_terms::Spans::new`]'s.
    #[debug_requires(
        le!(2, n_roots) && le!(1, most) && le!(most, n_atom),
        "a state average, and a run within the molecule"
    )]
    pub fn with_zeta(
        mut self,
        (eri, n_atom): (&EriDims, usize),
        (nc, a): (usize, usize),
        (dim, n_roots): (usize, usize),
        most: usize,
    ) -> Result<BodySpans> {
        let (n, q) = (eri.n_ao, eri.n_aux);
        let (device, pinned) = (&mut self.device, &mut self.pinned);
        let share = zeta_terms::Spans::new(
            (device, pinned),
            eri,
            (n, nc, a),
            (dim, n_roots),
            (most, n_atom),
        )?;
        let count = Pairs::new(n, nc, a)?.count();
        let n3 = 3 * n_atom;
        let polarized = [
            a * a,
            a.pow(4),
            n3 * n * n,
            n3 * count,
            n3 * dim * n_roots,
            n3 * n_roots * n_roots,
        ]
        .map(|len| pinned.span(len));
        let pieces = pinned.span(7 * n3 * n3 + 2 * n * n + q * q);
        self.zeta = Some(ZetaSpans {
            share,
            polarized,
            pieces,
        });
        Ok(self)
    }

    /// The device and pinned bytes on gpu0.
    #[must_use]
    pub fn bytes(&self) -> (usize, usize) {
        (self.device.bytes(), self.pinned.bytes())
    }

    /// The device and pinned bytes on every other GPU: the explicit pass's
    /// resident scratch there ([`hessian_explicit::Spans::others`]).
    #[must_use]
    pub fn others(&self) -> (usize, usize) {
        self.explicit.others()
    }
}

/// The host's first derivatives the body reads, which the caller takes
/// from its store or builds: M¹ and every coordinate's S^x, and a run of
/// atoms' h^x = T^x + V^x. Each is called inside the body's host pool.
pub trait FirstDerivatives: Sync {
    /// M¹ into `m1`, `3 n_aux²`, and every coordinate's S^x into `s_x`,
    /// `3 n_atom n_ao²`.
    fn metric_and_overlap(&self, m1: &mut [f64], s_x: &mut [f64]);

    /// h^x of the run `atoms` into `hx` and V^x, which it sums, into `vx`,
    /// each `3 s n_ao²`.
    fn core(&self, atoms: &Range<usize>, hx: &mut [f64], vx: &mut [f64]);
}

/// What [`body`] reads: the method's inputs, the CASSCF's solution and,
/// at a state average's root, `casscf_response`'s z.
pub struct BodyInputs<'a> {
    /// The orbital basis and the aux basis.
    pub basis: (&'a BasisSet, &'a BasisSet),
    /// The molecule, whose nuclear repulsion a dynamically weighted root's
    /// combination takes.
    pub molecule: &'a Molecule,
    /// The core and active orbitals.
    pub space: (usize, usize),
    /// The strings of the active space, α then β.
    pub sets: &'a (StringSet, StringSet),
    /// The atoms a run of the derivative takes.
    pub most: usize,
    /// h, `n_ao²`, and C, `n_ao × n_mo`, on gpu0.
    pub h_c: (Part<'a, f64>, Part<'a, f64>),
    /// The roots on gpu0, `dim × n_roots`, the CASSCF's weights (`[1.0]`
    /// for one root) and its energies.
    pub roots: (Part<'a, f64>, &'a [f64], &'a [f64]),
    /// The nuclear repulsion energy.
    pub e_nuc: f64,
    /// The origin the field's dipole integrals are taken about.
    pub origin: [f64; 3],
    /// The metric on gpu0, `n_aux²`.
    pub metric: Part<'a, f64>,
    /// Root I's one-hot weights, or a QD state's ρ = diag W, a mixture
    /// (`docs/nevpt2_hessian.md`, "The QD Hessian"): the root's RDMs, F^\[x\]
    /// and own right-hand sides are taken at them, its Θ rows over the pairs
    /// that rotate there.
    pub one_hot: &'a [f64],
    /// Whether the weights are dynamic, as [`BodySpans::new`] took them.
    pub dynamic: bool,
    /// At a state average's root, `casscf_response`'s z.
    pub z: Option<ResponseZ<'a>>,
    /// With dynamic weights the mix v and, unless the corrections are off,
    /// the weights' parameters the combination takes.
    pub mix: Option<(&'a [f64], Option<DynamicWeights>)>,
}

/// `casscf_response`'s z (beside a QD `[nevpt2]` `nevpt2_response`'s),
/// which a state average's root reads, and with dynamic weights each
/// root's fold, its z·G_s^x.
#[derive(Clone, Copy)]
pub struct ResponseZ<'a> {
    /// z_o and z_c on gpu0.
    pub device: (&'a DeviceBuf<f64>, &'a DeviceBuf<f64>),
    /// Θ, every pair r < s with dynamic weights.
    pub theta: &'a [f64],
}

/// Where [`body`] writes: the derivative's stacks, the seven pieces, W_PQ,
/// D and W, and the gradient's store and its partner.
pub struct BodyOut<'a> {
    /// The stacks ([`HessianStacks`]). At fixed weights a state average's
    /// Θ stack, the average's or the root's, holds the pairs that rotate
    /// at its weights, or, sized for every pair r < s, every pair, zero
    /// where one does not rotate there: a root's at e_s over the average's
    /// pairs, as [`super::root_path`] reads it.
    pub stacks: HessianStacks<'a>,
    /// The seven pieces, `9 n_atom²` each: the explicit pass's
    /// `three_center`, `coulomb_cross`, `exchange_cross` and
    /// `active_cross`, then the connection's `connection_second`,
    /// `connection_fock` and `connection_twice`.
    pub terms: &'a mut [f64],
    /// W_PQ, `n_aux²`.
    pub w_pq: &'a mut [f64],
    /// D at `[0, n_ao²)`, W at `[n_ao², 2 n_ao²)`.
    pub densities: &'a mut [f64],
    /// The gradient's store and its partner.
    pub store: (&'a mut [f64], &'a mut [f64]),
}

/// The CASSCF's `df_hessian`'s body on gpu0 under the manager's lock and every
/// GPU's, its scratch `spans` carved from `scratch` (`docs/casscf_hessian.md`,
/// "The state-specific Hessian", "The state-averaged Hessian"): refuses
/// a state average whose eliminated pairs' gaps close
/// ([`root_rotation::gaps`]) before any device work; then the active
/// space, the RDMs and Fock matrices at the weights (at a state average
/// root I's one-hot set or the caller's mixture `input.one_hot`, with dynamic weights every root's), the host's
/// γ and Γ of the root, `first`'s M¹ and S^x (and at a state average
/// every coordinate's h^x); the derivative's walk over runs of `most`
/// atoms, one root's, or the average's and root I's one-hot, or with
/// dynamic weights each root's folded as it ends ([`fold_run`]); the
/// field's columns; with dynamic weights their combination
/// ([`combine`]); then of one root the explicit pass and the connection,
/// and of a state average's root z's passes ([`super::Root::passes`]) and
/// the field's connection at the relaxed D ([`super::Field::relaxed`]).
///
/// # Errors
/// [`root_rotation::gaps`]', the calls' failures.
#[allow(
    clippy::too_many_arguments,
    reason = "the manager, the guards, the lease and its spans, the host's derivatives, \
              the inputs and the outputs"
)]
pub fn body(
    manager: &EriManager,
    (eri, n_atom): (&EriDims, usize),
    held: &mut Held<'_>,
    (spans, scratch): (BodySpans, &Lease<'_>),
    (pool, first): (&HostPool, &dyn FirstDerivatives),
    input: &BodyInputs<'_>,
    out: BodyOut<'_>,
) -> Status {
    body_with_zeta(
        manager,
        (eri, n_atom),
        held,
        (spans, scratch),
        (pool, first),
        input,
        (out, None),
    )
}

/// [`body`], and at a state average's root ζ's skeleton and mixed shares
/// of a QD Lagrangian's T = Σ_{r<s} ζ_sr ⟨c_s|H|c_r⟩ (`docs/nevpt2_hessian.md`,
/// "The Z terms") from the same pass: after z's passes and the field's
/// connection, [`zeta_terms::Tenants::lxy`] then [`zeta_terms::Tenants::lxl`]
/// at the average's point over the body's own active space, walk, strings
/// and explicit and connection tenants, into `zeta`'s [`ZetaOut`]. ζ is a
/// value a pair r < s ([`zeta_terms`]' layout); `spans` laid out by
/// [`BodySpans::with_zeta`]. With `zeta` none it is [`body`], every output
/// the same; the body's other outputs do not see ζ. One
/// [`BodySpans::carve`] and one `BodyTenants::run`.
///
/// # Errors
/// [`body`]'s, and the shares'.
#[allow(
    clippy::too_many_arguments,
    reason = "the manager, the guards, the lease and its spans, the host's derivatives, \
              the inputs and the outputs"
)]
pub fn body_with_zeta(
    manager: &EriManager,
    (eri, n_atom): (&EriDims, usize),
    held: &mut Held<'_>,
    (spans, scratch): (BodySpans, &Lease<'_>),
    (pool, first): (&HostPool, &dyn FirstDerivatives),
    input: &BodyInputs<'_>,
    out: (BodyOut<'_>, Option<(&[f64], ZetaOut<'_>)>),
) -> Status {
    let mut tenants = spans.carve(scratch, held, input.sets)?;
    tenants.run(manager, (eri, n_atom), held, (pool, first), input, out)
}

/// The body's scratch carved once from a lease ([`BodySpans::carve`]),
/// which [`Self::run`] reuses run after run: every tenant of
/// [`BodySpans`], each host end handed back home as a run ends.
pub struct BodyTenants<'l> {
    strings: (DeviceStringSet<'l>, Option<DeviceStringSet<'l>>),
    /// The strings' counts, α then β, which every run's sets carry.
    counts: (usize, usize),
    h_eff: DeviceScratch<'l, f64>,
    eri_act: DeviceScratch<'l, f64>,
    ppaa: DeviceScratch<'l, f64>,
    papa: DeviceScratch<'l, f64>,
    slab: PinnedScratch<'l, f64>,
    active_space: ActiveSpaceScratch<DeviceScratch<'l, f64>>,
    rdm_scratch: DeviceScratch<'l, f64>,
    fock_scratch: DeviceScratch<'l, f64>,
    h_energy: Option<PinnedScratch<'l, f64>>,
    gamma: DeviceScratch<'l, f64>,
    gamma2: DeviceScratch<'l, f64>,
    matrices: [DeviceScratch<'l, f64>; 4],
    root: Option<(Vec<PointRdms<'l>>, Root<'l>)>,
    h_gamma: [Option<PinnedScratch<'l, f64>>; 2],
    h_m1: Option<PinnedScratch<'l, f64>>,
    h_sx: PinnedScratch<'l, f64>,
    h_hx: PinnedScratch<'l, f64>,
    h_vx: PinnedScratch<'l, f64>,
    m1: DeviceScratch<'l, f64>,
    h_z: [Option<PinnedScratch<'l, f64>>; 2],
    sigma: Sigma<'l>,
    derivative: derivative::Tenants<'l>,
    field: Field<'l>,
    explicit: hessian_explicit::Tenants<'l>,
    connection: exy::Tenants<'l>,
    zeta: Option<ZetaTenants<'l>>,
}

/// ζ's shares' tenants ([`ZetaSpans`] carved).
struct ZetaTenants<'l> {
    share: zeta_terms::Tenants<'l>,
    polarized: [PinnedScratch<'l, f64>; 6],
    pieces: PinnedScratch<'l, f64>,
}

impl BodySpans {
    /// Every tenant carved from `scratch` on gpu0, the strings of `sets`
    /// uploaded on its stream.
    ///
    /// # Errors
    /// The strings' upload's enqueue.
    pub fn carve<'l>(
        self,
        scratch: &'l Lease<'_>,
        held: &mut Held<'_>,
        sets: &(StringSet, StringSet),
    ) -> Result<BodyTenants<'l>> {
        let t = self;
        let dev = |span| scratch.device(GPU0, span);
        let pin = |span| scratch.pinned(GPU0, span);
        let strings = (t.strings).carve(held.gpu(GPU0).stream(), sets, scratch)?;
        Ok(BodyTenants {
            strings,
            counts: (sets.0.count(), sets.1.count()),
            h_eff: dev(t.h_eff),
            eri_act: dev(t.eri),
            ppaa: dev(t.ppaa),
            papa: dev(t.papa),
            slab: pin(t.h_slab),
            active_space: t.active_space.carve(scratch),
            rdm_scratch: dev(t.rdm),
            fock_scratch: dev(t.fock),
            h_energy: Some(pin(t.h_energy)),
            gamma: dev(t.gamma),
            gamma2: dev(t.gamma2),
            matrices: t.matrices.map(dev),
            root: t.root.map(|s| s.carve(scratch)),
            h_gamma: [Some(pin(t.h_gamma)), Some(pin(t.h_gamma2))],
            h_m1: Some(pin(t.h_m1)),
            h_sx: pin(t.h_sx),
            h_hx: pin(t.h_hx),
            h_vx: pin(t.h_vx),
            m1: dev(t.m1),
            h_z: t.h_z.map(|span| Some(pin(span))),
            sigma: t.sigma.carve(scratch, GPU0),
            derivative: t.derivative.carve(scratch),
            field: t.field.carve(scratch),
            explicit: t.explicit.carve(scratch),
            connection: t.connection.carve(scratch),
            zeta: t.zeta.map(|z| ZetaTenants {
                share: z.share.carve(scratch),
                polarized: z.polarized.map(pin),
                pieces: pin(z.pieces),
            }),
        })
    }
}

/// A host end taken from its home for a call that hands it back.
fn home<'l>(end: &mut Option<PinnedScratch<'l, f64>>, what: &str) -> PinnedScratch<'l, f64> {
    end.take()
        .unwrap_or_else(|| panic!("{what} host end is home: no earlier run failed partway"))
}

/// A host end at home, read.
fn at_home<'a>(end: &'a Option<PinnedScratch<'_, f64>>) -> &'a [f64] {
    end.as_deref().unwrap_or_default()
}

impl BodyTenants<'_> {
    /// [`body_with_zeta`]'s run over these tenants: the same inputs give
    /// the same outputs at every run, the strings `input.sets` those
    /// [`BodySpans::carve`] took.
    ///
    /// # Errors
    /// [`body_with_zeta`]'s.
    ///
    /// # Panics
    /// If ζ is given and the spans were not laid out by
    /// [`BodySpans::with_zeta`], or an earlier run failed partway.
    #[debug_requires(
        zeta.as_ref().is_none_or(|(z, _)| input.one_hot.len() > 1
            && z.len() == input.one_hot.len() * (input.one_hot.len() - 1) / 2),
        "ζ only at a state average's root, a value a pair"
    )]
    #[debug_requires(
        eq!(self.counts, (input.sets.0.count(), input.sets.1.count())),
        "the run's strings are the carve's"
    )]
    #[allow(
        clippy::too_many_lines,
        reason = "the solution's pieces, then the walk and the passes, one root or a state average's, then ζ's"
    )]
    #[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    pub fn run(
        &mut self,
        manager: &EriManager,
        (eri, n_atom): (&EriDims, usize),
        held: &mut Held<'_>,
        (pool, first): (&HostPool, &dyn FirstDerivatives),
        input: &BodyInputs<'_>,
        (out, zeta): (BodyOut<'_>, Option<(&[f64], ZetaOut<'_>)>),
    ) -> Status {
        let BodyInputs {
            basis: (basis, aux),
            space: (nc, a),
            most,
            h_c: (h, c),
            roots: (roots, weights, energies),
            ..
        } = *input;
        let BodyTenants {
            strings,
            h_eff,
            eri_act,
            ppaa,
            papa,
            slab,
            active_space,
            rdm_scratch,
            fock_scratch,
            h_energy: energy_home,
            gamma,
            gamma2,
            matrices: [inactive, active, generalized, g_packed],
            root,
            h_gamma: gamma_homes,
            h_m1: m1_home,
            h_sx,
            h_hx,
            h_vx,
            m1,
            h_z: z_homes,
            sigma,
            derivative: run,
            field,
            explicit,
            connection,
            zeta: zeta_tenants,
            counts: _,
        } = self;
        let r = input.one_hot.len();
        let averaged = r > 1;
        root_rotation::gaps(weights, &energies[..weights.len()])?; // before any device work
        let (n, q) = (eri.n_ao, eri.n_aux);
        let (m, n2) = (n, n * n);
        let (m2, a2, a4) = (m * m, a * a, a.pow(4));
        let dim = input.sets.0.count() * input.sets.1.count();
        let count = Pairs::new(m, nc, a)?.count();
        let mix = input.mix.map(|(v, _)| v);
        // A root's fold reads z on the host: its device parts come down once.
        let [home_o, home_c] = z_homes;
        if let (Some(z), Some(_)) = (input.z, mix) {
            let (h_z_o, h_z_c) = (home(home_o, "z_o's"), home(home_c, "z_c's"));
            let on = held.gpu(GPU0).stream();
            let (o, c) = (h_z_o.len(), h_z_c.len());
            let reads = on
                .download(h_z_o, &part(z.device.0, 0, o))?
                .join(on.download(h_z_c, &part(z.device.1, 0, c))?)?;
            let (h_z_o, h_z_c) = turn_read!(reads)?;
            (*home_o, *home_c) = (Some(h_z_o), Some(h_z_c));
        }
        let (h_z_o, h_z_c) = (at_home(home_o), at_home(home_c));
        let folds = input.z.zip(mix).map(|(z, v)| (v, [h_z_o, h_z_c, z.theta]));

        let integrals = scope!(info, "integrals");
        let sets = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(h_eff, 0, a2),
            eri: part_mut(eri_act, 0, a4),
            ppaa: part_mut(ppaa, 0, m2 * a2),
            papa: part_mut(papa, 0, m2 * a2),
        };
        let e_core = manager.active_space(
            eri,
            basis,
            held,
            (h, c, m),
            (nc, a),
            input.e_nuc,
            (active_space, slab),
            &mut into,
        )?;
        let mut matrices_at = Matrices {
            inactive: part_mut(inactive, 0, m2),
            active: part_mut(active, 0, m2),
            generalized: part_mut(generalized, 0, m2),
            gradient: part_mut(g_packed, 0, count),
        };
        rdm::rdm12(
            held.gpu(GPU0),
            sets,
            CiLayout::Full,
            weights,
            &roots,
            gamma,
            gamma2,
            rdm_scratch,
        )?;
        let (_, mut h_energy) = fock::build(
            manager,
            (eri, basis),
            held,
            (h, c, m),
            (nc, a),
            (e_core, &into),
            (part(&*gamma, 0, a2), part(&*gamma2, 0, a4)),
            (&mut *fock_scratch, home(energy_home, "the energy's")),
            &mut matrices_at,
        )?;
        // A state average's sets: root I's one-hot weights, or with dynamic
        // weights every root's.
        let mut no_points = Vec::new();
        let (sets_t, mut rt) = match root {
            Some((points, rest)) => (points, Some(rest)),
            None => (&mut no_points, None),
        };
        if let Some(rt) = &mut rt {
            h_energy = rt.points(
                manager,
                (eri, basis),
                held,
                (h, c, (nc, a), count),
                (e_core, &into),
                (sets, &roots),
                (input.one_hot, mix),
                (&mut *rdm_scratch, &mut *fock_scratch, h_energy),
                sets_t,
            )?;
        }
        *energy_home = Some(h_energy);
        // The root's γ and Γ on the host: one root's, root I's, or with
        // dynamic weights the mix's, summed from every root's.
        let on = held.gpu(GPU0).stream();
        let (from, from2) = match sets_t.last() {
            Some(p) => (part(&p.gamma, 0, a2), part(&p.gamma2, 0, a4)),
            None => (part(&*gamma, 0, a2), part(&*gamma2, 0, a4)),
        };
        let [home_g, home_g2] = gamma_homes;
        let reads = on
            .download(home(home_g, "γ's"), &from)?
            .join(on.download(home(home_g2, "Γ's"), &from2)?)?;
        let (mut h_gamma, mut h_gamma2) = turn_read!(reads)?;
        if let (Some(rt), Some(v)) = (&mut rt, mix) {
            let into = (&mut h_gamma[..], &mut h_gamma2[..]);
            mix_rdms(&mut rt.h_rdms, held, &*sets_t, v, into)?;
        }
        let (h_gamma, h_gamma2) = (&**home_g.insert(h_gamma), &**home_g2.insert(h_gamma2));
        // M¹ and every coordinate's S^x.
        let mut h_m1 = home(m1_home, "M¹'s");
        pool.install(|| first.metric_and_overlap(&mut h_m1, h_sx));
        *m1_home = Some(turn_read!(held.gpu(GPU0).stream().upload(&mut *m1, h_m1)?)?);
        let h_sx: &[f64] = h_sx;
        // A state average's z_c and z_o read every coordinate's h^x.
        if averaged {
            let every = 0..n_atom;
            pool.install(|| first.core(&every, h_hx, h_vx));
        }
        drop(integrals);

        let walk = scope!(info, "derivative");
        let integrals = (part(&into.ppaa, 0, m2 * a2), part(&into.papa, 0, m2 * a2));
        let point = Point {
            c,
            h,
            fock: &matrices_at,
            integrals,
            rdms: (part(&*gamma, 0, a2), part(&*gamma2, 0, a4)),
            roots,
            weights,
        };
        // Each run's point and where it writes (the `walk` module's).
        let (set_weights, run_scratch): (&[f64], (&mut [f64], &mut [f64])) = match &mut rt {
            Some(rt) => (
                &rt.h_weights[..],
                (&mut rt.h_fock[..], &mut rt.h_hamiltonian[..]),
            ),
            None => (&[], (&mut [], &mut [])),
        };
        let sets_m: Vec<_> = (sets_t.iter_mut())
            .map(|p| (matrices(&mut p.matrices, (m, count)), &p.gamma, &p.gamma2))
            .collect();
        let one_hot = |k: usize| Point {
            c,
            h,
            fock: &sets_m[k].0,
            integrals,
            rdms: (part(sets_m[k].1, 0, a2), part(sets_m[k].2, 0, a4)),
            roots,
            weights: &set_weights[k * r..(k + 1) * r],
        };
        let hot: Vec<Point> = (0..sets_m.len()).map(one_hot).collect();
        let runs: Vec<(Which, &Point)> = match (averaged, input.dynamic) {
            (false, _) => Vec::from([(Which::Single, &point)]),
            (true, false) => Vec::from([(Which::Average, &point), (Which::Root, &hot[0])]),
            (true, true) => (0..r).map(|s| (Which::OneHot(s), &hot[s])).collect(),
        };
        let BodyOut {
            mut stacks,
            terms,
            w_pq,
            densities,
            store: (h_store, h_partner),
        } = out;
        // At fixed weights a Θ stack laid for every pair r < s takes the
        // runs' rows of the pairs that rotate at its point, cut, and is
        // spread again after the field's columns.
        let nx = stack_columns(n_atom);
        let fixed = averaged && !input.dynamic;
        let wide = [
            fixed && wide(stacks.rhs_theta.len(), nx, weights),
            fixed && wide(stacks.root_rhs[2].len(), nx, input.one_hot),
        ];
        let mut cut = stacks.reborrow();
        if wide[0] {
            let rows = nx * rotating(weights);
            cut.rhs_theta = &mut std::mem::take(&mut cut.rhs_theta)[..rows];
        }
        if wide[1] {
            let rows = nx * rotating(input.one_hot);
            cut.root_rhs[2] = &mut std::mem::take(&mut cut.root_rhs[2])[..rows];
        }
        let mut targets = Targets::new(cut, run_scratch, nx);
        for first_atom in (0..n_atom).step_by(most) {
            let atoms = first_atom..(first_atom + most).min(n_atom);
            let (x0, x1) = (3 * atoms.start, 3 * atoms.end);
            let w = x1 - x0;
            let hx: &[f64] = if averaged {
                &h_hx[x0 * n2..x1 * n2]
            } else {
                let (hx, vx) = (&mut h_hx[..w * n2], &mut h_vx[..w * n2]);
                pool.install(|| first.core(&atoms, hx, vx));
                &h_hx[..w * n2]
            };
            for (which, at) in &runs {
                run.run(
                    manager,
                    (eri, (basis, aux)),
                    held,
                    (&mut *sigma, sets),
                    atoms.clone(),
                    (&h_sx[x0 * n2..x1 * n2], hx),
                    part(&*m1, 0, 3 * q * q),
                    at,
                    &mut targets.stacks(*which, &(x0..x1), (m2, r * r)),
                )?;
                if let Which::OneHot(s) = which {
                    fold_run(targets.out(), *s, &(x0..x1), weights, folds);
                }
            }
        }
        drop(walk);
        // The field's columns and of one root its connection (`field`'s),
        // with dynamic weights each root's folded as its run ends.
        let fold = |out: &mut HessianStacks<'_>, s, x: &_| fold_run(out, s, x, weights, folds);
        let on = (&mut *run, &mut *sigma, sets, &runs[..]);
        let at = (basis, pool, input.origin, n_atom);
        field.stacks(at, held, &mut targets, on, h_sx, (&c, n, m), fold)?;
        if wide[0] {
            spread(stacks.rhs_theta, nx, weights);
        }
        if wide[1] {
            spread(stacks.root_rhs[2], nx, input.one_hot);
        }
        if let (Some(rt), Some((_, dw))) = (&rt, input.mix) {
            let g = rt.h_gradients.as_deref().unwrap_or_default();
            combine(&mut stacks, (input.molecule, dw), (r, energies), g);
        }
        let x2 = 9 * n_atom * n_atom;
        let mut chunks = terms.chunks_exact_mut(x2);
        let mut piece = || chunks.next().unwrap_or_default();
        let (three_center, cross_coulomb, cross_exchange, cross_active) =
            (piece(), piece(), piece(), piece());
        let (second, fock_term, twice) = (piece(), piece(), piece());
        let (density, weight) = densities.split_at_mut(n2);
        let fit = (input.metric, part(&*m1, 0, 3 * q * q));
        let fock_x = &*stacks.fock;
        let Some(rt) = &mut rt else {
            let rdms = (h_gamma, h_gamma2, 1.0);
            let explicit_scope = scope!(info, "explicit");
            explicit.build(
                manager,
                (eri, (basis, aux)),
                held,
                (c, m),
                (nc, a),
                rdms,
                fit,
                (h_store, h_partner),
                Pieces {
                    three_center,
                    cross_coulomb,
                    cross_exchange,
                    cross_active,
                    w: w_pq,
                },
            )?;
            drop(explicit_scope);
            let _connection = scope!(info, "connection");
            return connection.build(
                manager,
                (eri, basis),
                held,
                (c, m),
                (nc, a),
                rdms,
                h,
                (h_sx, &fock_x[..3 * n_atom * m2]),
                Connection {
                    second,
                    fock: fock_term,
                    twice,
                    density,
                    weight,
                },
            );
        };

        // A state average's root: z in the operator's layout, then z_c's
        // transition densities, the connection at root I's and z_c's, and
        // z_o's pass with them as its base.
        let Some(ResponseZ {
            device: (z_o, z_c),
            theta,
            ..
        }) = input.z
        else {
            return Ok(());
        };
        rt.passes(
            manager,
            (eri, (basis, aux)),
            held,
            (&mut *run, &mut *sigma, sets),
            (h_sx, &h_hx[..], fit),
            &point,
            (e_core, &into),
            ((z_o, z_c, theta), (count, dim, r), (nc, a)),
            (h_gamma, h_gamma2, fock_x),
            (&mut *explicit, &mut *connection),
            (
                Connection {
                    second,
                    fock: fock_term,
                    twice,
                    density: &mut *density,
                    weight,
                },
                Pieces {
                    three_center,
                    cross_coulomb,
                    cross_exchange,
                    cross_active,
                    w: w_pq,
                },
            ),
        )?;
        // A state average's field connection, at the passes' relaxed D.
        let d = &*density;
        field.relaxed(
            (basis, pool),
            held,
            (d, stacks.field_connection),
            h_sx,
            (&c, n, m),
        )?;
        let Some((zeta, ZetaOut { skeleton, mixed })) = zeta else {
            return Ok(());
        };
        // ζ's shares at the average's point, over the body's own tenants.
        let ZetaTenants {
            share,
            polarized: [gamma_z, gamma2_z, fock_z, orbital_z, ci_z, hamiltonian_z],
            pieces,
        } = zeta_tenants
            .as_mut()
            .expect("the spans were laid out with ζ's");
        let _zeta = scope!(info, "zeta");
        let mut polarized = Polarized {
            gamma: gamma_z,
            gamma2: gamma2_z,
            stacks: derivative::Stacks {
                fock: fock_z,
                rhs_orbital: orbital_z,
                rhs_ci: ci_z,
                rhs_theta: &mut [],
                hamiltonian: hamiltonian_z,
            },
        };
        let nn = 9 * n_atom * n_atom;
        let (z_second, rest) = pieces.split_at_mut(nn);
        let (z_fock, rest) = rest.split_at_mut(nn);
        let (z_twice, rest) = rest.split_at_mut(nn);
        let (z_density, rest) = rest.split_at_mut(n2);
        let (z_weight, rest) = rest.split_at_mut(n2);
        let (z_three, rest) = rest.split_at_mut(nn);
        let (z_coulomb, rest) = rest.split_at_mut(nn);
        let (z_exchange, rest) = rest.split_at_mut(nn);
        let (z_active, z_w) = rest.split_at_mut(nn);
        let charges = point_charges(input.molecule);
        let fit = (input.metric, part(&*m1, 0, 3 * q * q));
        share.lxy(
            manager,
            (eri, (basis, aux)),
            held,
            (&mut *run, &mut *sigma, sets),
            (&mut *connection, &mut *explicit),
            (h_sx, &h_hx[..], &charges),
            fit,
            &point,
            (e_core, &into),
            zeta,
            (
                &mut polarized,
                (
                    Connection {
                        second: z_second,
                        fock: z_fock,
                        twice: z_twice,
                        density: z_density,
                        weight: z_weight,
                    },
                    Pieces {
                        three_center: z_three,
                        cross_coulomb: z_coulomb,
                        cross_exchange: z_exchange,
                        cross_active: z_active,
                        w: &mut z_w[..q * q],
                    },
                ),
            ),
            skeleton,
        )?;
        share.lxl(
            manager,
            (eri, (basis, aux)),
            held,
            (&mut *run, &mut *sigma, sets),
            (h_sx, &h_hx[..]),
            fit.1,
            &point,
            zeta,
            &polarized,
            mixed,
        )
    }
}

/// The pairs r < s that rotate at `weights`.
fn rotating(weights: &[f64]) -> usize {
    rotating_pairs(weights).filter(|&p| p).count()
}

/// Whether a Θ stack of `len` over `nx` columns is laid for every pair
/// r < s of `weights`' roots, more than rotate at them.
fn wide(len: usize, nx: usize, weights: &[f64]) -> bool {
    let r = weights.len();
    let every = r * (r - 1) / 2;
    len == nx * every && rotating(weights) < every
}

/// A Θ stack over `nx` columns, its rows of the pairs that rotate at
/// `weights` at its head, laid out again over every pair r < s a column,
/// zero where a pair does not rotate.
fn spread(theta: &mut [f64], nx: usize, weights: &[f64]) {
    let (every, own) = (theta.len() / nx, rotating(weights));
    // Back to front: a row moves to a place at or past its own, so none is
    // overwritten before it is read.
    for x in (0..nx).rev() {
        let mut k = own;
        for p in (0..every).rev() {
            theta[x * every + p] = if rotating_pairs(weights).nth(p) == Some(true) {
                k -= 1;
                theta[x * own + k]
            } else {
                0.0
            };
        }
    }
}
