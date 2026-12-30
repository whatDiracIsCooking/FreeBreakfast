//! Runs the roots' stages over the body's tenants: the state-specific
//! classes root by root, and QD-NEVPT2's couplings and effective
//! Hamiltonian.

use contracts::debug_requires;
use fb_ci::rdm::{self, rdm3, rdm3_scratch_len, trans_rdm3, trans_rdm3_f3};
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Status};
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{
    DeviceSlice, OP_N, OP_T, Part, blas_extent, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::ActiveSpaceInto;
use fb_mcscf::canonical;
use fb_mcscf::fock::{self, Matrices};
use fb_recipes::congruence;
use fb_recipes::einsum::{Block, contract, permute};

#[cfg(doc)]
use super::Spans;
use super::coupled::Coupled;
use super::{GPU0, QdResults, Reference, Results, Shape, Tenants};
use crate::class::Batch;
use crate::integrals::{BHost, Counts, HostBlock, MoBlocks, Streamed, h2e, mo_blocks};
use crate::intermediates::reversed_f3;
use crate::nevpt2::adjoint::tile_of;
use crate::nevpt2::sc::EnergyInputs;
use crate::nevpt2::{pc, qd_adjoint, sc};

/// The walks' source over the shared blocks ([`Streamed`]): B_aa, B_ca
/// and B_va whole on gpu0, B_cv on the transforms' host end `h_mo`, where
/// [`mo_blocks`] left it, and B_vc the same doubles with its pair
/// swapped, streamed through `slots` and `h_stage`.
fn source<'s, 'l>(
    counts: &Counts,
    resident: &'s [DeviceScratch<'_, f64>; 3],
    h_mo: &'s Option<PinnedScratch<'_, f64>>,
    slots: &'s mut [DeviceScratch<'_, f64>; 2],
    h_stage: &'s mut Option<PinnedScratch<'l, f64>>,
) -> Streamed<'s, PinnedScratch<'l, f64>> {
    let (q, nv) = (counts.aux, counts.virt);
    let data = h_mo.as_deref().expect("the transforms' host end is home");
    let data = &data[..counts.lens().cv];
    let [aa, ca, va] = resident;
    let [s0, s1] = slots;
    let (l0, l1) = (s0.len(), s1.len());
    Streamed::new(
        [whole(aa), whole(ca), whole(va)],
        (
            BHost::Lent(data),
            [
                HostBlock {
                    at: 0,
                    strides: [nv * q, q],
                },
                HostBlock {
                    at: 0,
                    strides: [q, nv * q],
                },
            ],
        ),
        [part_mut(s0, 0, l0), part_mut(s1, 0, l1)],
        h_stage,
    )
}

/// All of `x`, as a [`Part`].
fn whole<'a>(x: &'a DeviceScratch<'_, f64>) -> Part<'a, f64> {
    part(x, 0, x.len())
}

impl Tenants<'_> {
    /// Every root's classes into `results` (the module's stages), over
    /// `reference` with the GPU guards and the manager's in `held`, its CI
    /// vectors over `alpha` and `beta`, the device copies of the sets the
    /// spans were laid out for.
    ///
    /// # Errors
    /// The manager calls', an enqueue's, a read's, the canonicalization's
    /// (`Numerical` for an eigensolve's flag), `rdm3`'s and the walks':
    /// PC's refusal of a class among them, the step's error.
    ///
    /// # Panics
    /// If an earlier read failed, which took a host end with it.
    #[debug_requires(
        eq!(results.correlation.len(), self.spans.shape.roots)
            && eq!(results.classes.len(), 8 * self.spans.shape.roots)
            && eq!(results.norms.len(), 8 * self.spans.shape.roots)
            && eq!(results.dropped.len(), 8 * self.spans.shape.roots),
        "an energy a root, eight classes a root"
    )]
    pub fn roots(
        self,
        reference: &Reference<'_>,
        held: &mut Held<'_>,
        sets: (&DeviceStringSet, &DeviceStringSet),
        results: &mut Results<'_>,
    ) -> Status {
        self.run(reference, held, sets, results, None)
    }

    /// QD-NEVPT2 of the roots together (`docs/nevpt2.md`, "QD-NEVPT2"),
    /// over tenants laid out by [`Spans::quasi_degenerate`]: the core and
    /// the virtuals canonicalized once over the state-averaged Fock F^I +
    /// F^A(Σ_r w_r γ_r) at `weights`, one set of orbitals, blocks and
    /// h2e every root shares (a frozen core frozen as the module's "The
    /// frozen core" has it); each root's own RDMs; the diagonal call
    /// ([`crate::nevpt2::qd::sc_effective_hamiltonian`] or
    /// [`crate::nevpt2::qd::pc_effective_hamiltonian`]) once, its elements each
    /// root's classes on the shared orbitals, into `results`; then per
    /// unordered pair I < J the transition dm1, dm2 and dm3 of (I, J) by
    /// `trans_rdm3` and of (J, I) as their indices reversed ([`qd_adjoint::reversed`](crate::nevpt2::qd_adjoint)),
    /// and the pair's call with the kets passed back; and
    /// H_eff = E_I δ_IJ + ½ (C_IJ + C_JI), E the reference's `energies`,
    /// and its eigensolve, into `qd`. Over [`Spans::uniform`]'s tenants
    /// the diagonal call and the pairs' are one: per unordered pair I < J
    /// the transition dm1, dm2, dm3, f3ca and f3ac of (I, J) by
    /// `trans_rdm3_f3`, and of (J, I) the RDMs reversed and the f3s by
    /// [`crate::intermediates`]' reversal, over no determinant, then
    /// [`crate::nevpt2::qd::pc_effective_hamiltonian_uniform`] at the model
    /// space's h whole ([`qd_adjoint::active_hamiltonian`]
    /// over every pair), each root's classes its diagonal element's.
    ///
    /// # Errors
    /// [`Self::roots`]', `trans_rdm3`'s, the couplings' (a PC refusal
    /// naming the class and the state among them), and `Numerical` for
    /// H_eff's eigensolve flag.
    ///
    /// # Panics
    /// If the tenants were not laid out by [`Spans::quasi_degenerate`], or
    /// an earlier read failed, which took a host end with it.
    #[debug_requires(
        eq!(weights.len(), self.spans.shape.roots)
            && eq!(energies.len(), self.spans.shape.roots),
        "a weight and an energy a root"
    )]
    #[debug_requires(
        eq!(qd.heff.len(), self.spans.shape.roots.pow(2))
            && eq!(qd.eigenvalues.len(), self.spans.shape.roots)
            && eq!(qd.eigenvectors.len(), self.spans.shape.roots.pow(2)),
        "H_eff and its eigenvectors n², its eigenvalues n"
    )]
    pub fn quasi_degenerate(
        self,
        reference: &Reference<'_>,
        held: &mut Held<'_>,
        sets: (&DeviceStringSet, &DeviceStringSet),
        (weights, energies): (&[f64], &[f64]),
        results: &mut Results<'_>,
        qd: &mut QdResults<'_>,
    ) -> Status {
        self.run(
            reference,
            held,
            sets,
            results,
            Some((weights, energies, qd)),
        )
    }

    /// [`Self::roots`]' and [`Self::quasi_degenerate`]'s body: QD's where
    /// `qd` holds its weights, energies and results.
    #[expect(clippy::too_many_lines, reason = "the module's stages, in order")]
    #[expect(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
    fn run(
        self,
        reference: &Reference<'_>,
        held: &mut Held<'_>,
        sets: (&DeviceStringSet, &DeviceStringSet),
        results: &mut Results<'_>,
        qd: Option<(&[f64], &[f64], &mut QdResults<'_>)>,
    ) -> Status {
        let (scratch, me) = (self.scratch, self.spans);
        let Shape {
            n,
            nc,
            nf,
            a,
            v,
            dim,
            roots,
            tile,
            ..
        } = me.shape;
        let m = n;
        let counts = me.shape.counts();
        let (dims, basis) = (reference.dims, reference.basis);
        let dev = |span| scratch.device(GPU0, span);

        // Once: the active-space integrals, F^I and δ.
        let once = scope!(info, "integrals");
        let (h, c) = (reference.h, reference.c);
        let (mut h_eff, mut eri) = (dev(me.h_eff), dev(me.eri));
        let (mut ppaa, mut papa) = (dev(me.ppaa), dev(me.papa));
        let e_core = {
            let mut into = ActiveSpaceInto {
                h_eff: part_mut(&mut h_eff, 0, a * a),
                eri: part_mut(&mut eri, 0, a.pow(4)),
                ppaa: part_mut(&mut ppaa, 0, m * m * a * a),
                papa: part_mut(&mut papa, 0, m * m * a * a),
            };
            let mut slab = scratch.pinned(GPU0, me.h_slab);
            reference.manager.active_space(
                dims,
                basis,
                held,
                (h, c, m),
                (nc, a),
                reference.e_nuc,
                (&mut me.active_space.carve(scratch), &mut slab),
                &mut into,
            )?
        };
        let (mut gamma, mut gamma2, mut rdm) = (dev(me.gamma), dev(me.gamma2), dev(me.rdm));
        let rdm12 = |held: &mut Held<'_>,
                     r: usize,
                     gamma: &mut DeviceScratch<'_, f64>,
                     gamma2: &mut DeviceScratch<'_, f64>,
                     rdm: &mut DeviceScratch<'_, f64>| {
            let vector = part(&reference.vectors, r * dim, dim);
            rdm::rdm12(
                held.gpu(GPU0),
                sets,
                CiLayout::Full,
                &[1.0],
                &vector,
                gamma,
                gamma2,
                rdm,
            )
        };
        rdm12(held, 0, &mut gamma, &mut gamma2, &mut rdm)?;
        let [inactive, active, generalized, g_packed] = me.matrices;
        let mut inactive = dev(inactive);
        {
            let (mut active, mut generalized) = (dev(active), dev(generalized));
            let mut g_packed = dev(g_packed);
            let count = g_packed.len();
            let mut matrices = Matrices {
                inactive: part_mut(&mut inactive, 0, m * m),
                active: part_mut(&mut active, 0, m * m),
                generalized: part_mut(&mut generalized, 0, m * m),
                gradient: part_mut(&mut g_packed, 0, count),
            };
            let into = ActiveSpaceInto {
                h_eff: part_mut(&mut h_eff, 0, a * a),
                eri: part_mut(&mut eri, 0, a.pow(4)),
                ppaa: part_mut(&mut ppaa, 0, m * m * a * a),
                papa: part_mut(&mut papa, 0, m * m * a * a),
            };
            fock::build(
                reference.manager,
                (dims, basis),
                held,
                (h, c, m),
                (nc, a),
                (e_core, &into),
                (whole(&gamma), whole(&gamma2)),
                (&mut dev(me.fock), scratch.pinned(GPU0, me.h_energy)),
                &mut matrices,
            )?;
        }
        let mut delta = dev(me.delta);
        {
            let mut host = scratch.pinned(GPU0, me.h_delta);
            for (k, x) in host.iter_mut().enumerate() {
                *x = if k / a == k % a { 1.0 } else { 0.0 };
            }
            // Dropped: its host end is a tenant of the lease, and what
            // reads δ is on the same stream.
            drop(held.gpu(GPU0).stream().upload(&mut delta, host)?);
        }
        drop(once);

        let (mut f, mut rot, mut c_r) = (dev(me.f), dev(me.r), dev(me.c_r));
        let (mut canonical, mut info) = (dev(me.canonical), scratch.device(GPU0, me.info));
        let (mut t, mut fi) = (dev(me.t), dev(me.fi));
        let mut resident = me.blocks.map(dev);
        let mut slots = me.slots.map(dev);
        let mut h_stage = Some(scratch.pinned(GPU0, me.h_stage));
        let mut mo = dev(me.mo);
        let (mut h2e_out, mut h2e_s) = (dev(me.h2e), dev(me.h2e_scratch));
        let [h1e, sr, si, sir] = me.one;
        let (mut h1e, mut sr, mut si, mut sir) = (dev(h1e), dev(sr), dev(si), dev(sir));
        let mut contraction = dev(me.contraction);
        let mut dm2 = dev(me.dm2);
        let [dm3, f3ca, f3ac] = me.dm3;
        let (mut dm3, mut f3ca, mut f3ac) = (dev(dm3), dev(f3ca), dev(f3ac));
        let (mut walk, mut walk_info) = (dev(me.walk), scratch.device(GPU0, me.walk_info));
        let mut h_canonical = Some(scratch.pinned(GPU0, me.h_canonical));
        let mut h_info = Some(scratch.pinned(GPU0, me.h_info));
        let mut epsilon = scratch.pinned(GPU0, me.h_epsilon);
        let mut h_mo = Some(scratch.pinned(GPU0, me.h_mo));
        let mut h_walk = Some(scratch.pinned(GPU0, me.h_walk));
        let mut h_walk_info = Some(scratch.pinned(GPU0, me.h_walk_info));
        let ai = blas_extent("nevpt2 state: n_act²", a * a)?;
        let mm = blas_extent("nevpt2 state: n_mo²", m * m)?;
        let square = [m, m];

        let (mut own, qd_spans) = match me.qd {
            Some(q) => {
                let own: Vec<[DeviceScratch<'_, f64>; 5]> =
                    q.own.into_iter().map(|o| o.map(dev)).collect();
                let rest = (q.pair, q.zeros, q.heff, q.eigenvalues, q.work, q.info);
                (Some(own), Some((rest, (q.h_heff, q.h_info), q.uniform)))
            }
            None => (None, None),
        };
        for r in 0..roots {
            let root = scope!(info, "root");
            // 1–3: the root's RDMs, its Fock and the orbitals over it; for
            // QD once, over the state average.
            let shared = qd.is_none() || r == 0;
            let stage = scope!(info, "rdms");
            match (&qd, shared) {
                (Some((w, _, _)), true) => rdm::rdm12(
                    held.gpu(GPU0),
                    sets,
                    CiLayout::Full,
                    w,
                    &reference.vectors,
                    &mut gamma,
                    &mut gamma2,
                    &mut rdm,
                )?,
                _ => rdm12(held, r, &mut gamma, &mut gamma2, &mut rdm)?,
            }
            stage.end([held.gpu(GPU0).stream()])?;
            if shared {
                let stage = scope!(info, "fock");
                let gpu = held.gpu(GPU0);
                let on = gpu.stream();
                on.copy_device(&mut f, &part(&inactive, 0, m * m))?;
                gpu.gemv(OP_N, mm, ai, 1.0, &ppaa, mm, &gamma, 1.0, &mut f)?;
                gpu.gemv(OP_N, mm, ai, -0.5, &papa, mm, &gamma, 1.0, &mut f)?;
                on.copy_device(&mut c_r, &c)?;
                let (up, back) = canonical::canonicalize(
                    gpu,
                    n,
                    (m, nc, a),
                    &f,
                    &mut c_r,
                    &mut rot,
                    &mut canonical,
                    &mut info,
                    h_canonical
                        .take()
                        .expect("the canonicalization's host end is home"),
                    h_info.take().expect("the flags' host end is home"),
                    &mut epsilon[..m],
                )?;
                h_info = Some(back);
                h_canonical = Some(turn_read!(up)?);

                // 4: Rᵀ F^I R and the one-electron blocks.
                congruence(
                    gpu,
                    (m, m, m, m),
                    (OP_T, &rot),
                    &inactive,
                    (OP_N, &rot),
                    (1.0, 0.0),
                    &mut t,
                    &mut fi,
                )?;
                for (at, extent, to) in [
                    ([nc, nc], [a, a], &mut h1e),
                    ([nc + a, nc], [v, a], &mut sr),
                    ([nc, nf], [a, nc - nf], &mut si),
                    ([nc + a, nf], [v, nc - nf], &mut sir),
                ] {
                    let from = Block::of(&square, &at, &extent);
                    permute(gpu, 1.0, (&fi, &from), 0.0, (to, &Block::whole(&extent)))?;
                }
                stage.end([gpu.stream()])?;

                // 5: the MO blocks over C_r, and h2e.
                let stage = scope!(info, "mo blocks");
                {
                    // B_cv and B_vc empty: left on the host end.
                    let [aa, ca, va] = &mut resident;
                    let (aa, mut none) = split_at_mut(aa, aa.len());
                    let (cv, vc) = split_at_mut(&mut none, 0);
                    let mut out = MoBlocks {
                        aa,
                        ca: part_mut(ca, 0, ca.len()),
                        va: part_mut(va, 0, va.len()),
                        cv,
                        vc,
                    };
                    mo_blocks(
                        reference.manager,
                        (dims, basis),
                        held,
                        part(&c_r, n * nf, n * (m - nf)),
                        &counts,
                        &mut h_mo,
                        &mut mo,
                        &mut out,
                    )?;
                }
                let gpu = held.gpu(GPU0);
                let [aa, _, va] = &resident;
                let blocks = MoBlocks {
                    aa: whole(aa),
                    ca: part(aa, 0, 0),
                    va: whole(va),
                    cv: part(aa, 0, 0),
                    vc: part(aa, 0, 0),
                };
                h2e(gpu, &counts, &blocks, &mut h2e_out, &mut h2e_s)?;
                if v > 0 {
                    contract(
                        gpu,
                        -1.0,
                        "rbq,baq->ra",
                        (va, &Block::whole(&[v, a, counts.aux])),
                        (aa, &Block::whole(&[a, a, counts.aux])),
                        1.0,
                        (&mut sr, &Block::whole(&[v, a])),
                        &mut contraction,
                    )?;
                }
                stage.end([gpu.stream()])?;
            }
            let stage = scope!(info, "rdms");
            if qd.is_some() && r == 0 {
                // The state average's RDMs gave the Fock; root 0's own now.
                rdm12(held, 0, &mut gamma, &mut gamma2, &mut rdm)?;
            }
            let gpu = held.gpu(GPU0);

            // 6: dm2 = Γ + δ_qr γ_ps; dm3, f3ca and f3ac, QD's in the
            // root's own, with its γ beside them.
            let [dm1_r, dm2_r, dm3_r, f3ca_r, f3ac_r] = match own.as_mut() {
                Some(own) => {
                    let [d1, d2, d3, ca, ac] = &mut own[r];
                    gpu.stream().copy_device(d1, &gamma)?;
                    [d1, d2, d3, ca, ac]
                }
                None => [&mut gamma, &mut dm2, &mut dm3, &mut f3ca, &mut f3ac],
            };
            gpu.stream().copy_device(dm2_r, &gamma2)?;
            let row = Block::whole(&[a, 1, 1, a]);
            for k in 0..a {
                let at = Block::of(&[a, a, a, a], &[0, k, k, 0], &[a, 1, 1, a]);
                permute(gpu, 1.0, (&*dm1_r, &row), 1.0, (&mut *dm2_r, &at))?;
            }
            rdm3(
                gpu,
                sets,
                (&part(&reference.vectors, r * dim, dim), reference.parity),
                &eri,
                dm3_r,
                f3ca_r,
                f3ac_r,
                &mut tile_of(tile, &mut walk, dim, |w| {
                    rdm3_scratch_len(a, dim, w, reference.parity)
                }),
            )?;
            stage.end([gpu.stream()])?;
            if qd.is_some() {
                drop(root);
                continue;
            }

            // 7: the classes.
            let inputs = EnergyInputs {
                h1e: whole(&h1e),
                h2e: whole(&h2e_out),
                h1e_v_sr: whole(&sr),
                h1e_v_si: whole(&si),
                h1e_v_sir: whole(&sir),
                dm1: whole(&gamma),
                dm2: whole(&dm2),
                dm3: whole(&dm3),
                f3ca: whole(&f3ca),
                f3ac: whole(&f3ac),
                delta: whole(&delta),
                e_core: &epsilon[nf..nc],
                e_virt: &epsilon[nc + a..m],
            };
            let blocks = source(&counts, &resident, &h_mo, &mut slots, &mut h_stage);
            let at = r * 8;
            let stage = scope!(info, "classes");
            if me.pc {
                let classes = pc::class_energies(
                    gpu,
                    &counts,
                    &blocks,
                    &inputs,
                    Batch::Budget,
                    0.0,
                    &mut h_walk,
                    &mut h_walk_info,
                    &mut walk,
                    &mut walk_info,
                )?;
                for (k, class) in classes.classes.iter().enumerate() {
                    results.classes[at + k] = class.energy;
                    results.dropped[at + k] = class.dropped as u64;
                }
                results.correlation[r] = classes.total;
            } else {
                let classes = sc::class_energies(
                    gpu,
                    &counts,
                    &blocks,
                    &inputs,
                    Batch::Budget,
                    &mut h_walk,
                    &mut walk,
                )?;
                for (k, class) in classes.classes.iter().enumerate() {
                    results.classes[at + k] = class.energy;
                    results.norms[at + k] = class.norm;
                }
                results.correlation[r] = classes.total;
            }
            stage.end([gpu.stream()])?;
            drop(root);
        }
        let (Some((_, energies, out)), Some((spans, (h_heff, h_info), uniform)), Some(own)) =
            (qd, qd_spans, own)
        else {
            return Ok(());
        };
        let (pair_spans, zeros_span, heff_span, w_span, work_span, info_span) = spans;

        // QD: the diagonal once, then each pair with the kets passed back.
        let couplings = scope!(info, "couplings");
        let n_roots = roots;
        let base = EnergyInputs {
            h1e: whole(&h1e),
            h2e: whole(&h2e_out),
            h1e_v_sr: whole(&sr),
            h1e_v_si: whole(&si),
            h1e_v_sir: whole(&sir),
            dm1: whole(&delta),
            dm2: whole(&dm2),
            dm3: whole(&dm3),
            f3ca: whole(&f3ca),
            f3ac: whole(&f3ac),
            delta: whole(&delta),
            e_core: &epsilon[nf..nc],
            e_virt: &epsilon[nc + a..m],
        };
        let mut pairs: Vec<Option<EnergyInputs<'_>>> =
            (0..n_roots * n_roots).map(|_| None).collect();
        for (k, o) in own.iter().enumerate() {
            pairs[k * n_roots + k] = Some(EnergyInputs {
                dm1: whole(&o[0]),
                dm2: whole(&o[1]),
                dm3: whole(&o[2]),
                f3ca: whole(&o[3]),
                f3ac: whole(&o[4]),
                ..base
            });
        }
        // C_IJ, row-major, from each element's total.
        let mut c = (0..n_roots * n_roots).map(|_| 0.0).collect::<Vec<f64>>();
        let gpu = held.gpu(GPU0);
        let blocks = source(&counts, &resident, &h_mo, &mut slots, &mut h_stage);
        let vector = |k: usize| part(&reference.vectors, k * dim, dim);
        if let Some(u) = uniform {
            // The uniform perturber space: every ordered pair's transition
            // RDMs and f3s, (I, J)'s built and (J, I)'s reversed from them,
            // then one solve over every pair.
            let stage = scope!(info, "transition rdms");
            let mut off: Vec<[DeviceScratch<'_, f64>; 5]> =
                u.pairs.into_iter().map(|p| p.map(dev)).collect();
            let mut solve = dev(u.scratch);
            // Each ordered pair's place in `off`, row-major without the diagonal.
            let slot = |i: usize, j: usize| i * (n_roots - 1) + j - usize::from(j > i);
            for i in 0..n_roots {
                for j in i + 1..n_roots {
                    let (front, back) = off.split_at_mut(slot(j, i));
                    // (i, j) comes before (j, i), whose slot leads `back`.
                    let [d1, d2, d3, ca, ac] = &mut front[slot(i, j)];
                    let [e1, e2, e3, eca, eac] = &mut back[0];
                    trans_rdm3_f3(
                        gpu,
                        sets,
                        (&vector(i), &vector(j)),
                        (reference.parity, reference.parity),
                        &eri,
                        (d1, d2, d3),
                        (ca, ac),
                        &mut tile_of(tile, &mut walk, dim, |w| {
                            rdm3_scratch_len(a, dim, w, reference.parity)
                        }),
                    )?;
                    // The reversal's scratch: the solve's, idle until the
                    // solve and declared at least its need.
                    let work = &mut solve;
                    {
                        let mut tmp = part_mut(work, 0, a.pow(6));
                        for (from, to) in [(&*d1, &mut *e1), (&*d2, &mut *e2), (&*d3, &mut *e3)] {
                            qd_adjoint::reversed(gpu, a, from, &mut tmp, to)?;
                        }
                    }
                    reversed_f3(
                        gpu,
                        a,
                        (whole(&eri), whole(&delta)),
                        (whole(&*d3), whole(&*ca), whole(&*ac)),
                        (eca, eac),
                        work,
                    )?;
                }
            }
            stage.end([gpu.stream()])?;
            let ordered = (0..n_roots * n_roots).filter(|at| at / n_roots != at % n_roots);
            for (at, o) in ordered.zip(&off) {
                pairs[at] = Some(EnergyInputs {
                    dm1: whole(&o[0]),
                    dm2: whole(&o[1]),
                    dm3: whole(&o[2]),
                    f3ca: whole(&o[3]),
                    f3ac: whole(&o[4]),
                    ..base
                });
            }
            let stage = scope!(info, "uniform");
            let mut host = Some(scratch.pinned(GPU0, u.host));
            // h whole, the functional the uniform gradient differentiates.
            let given: Vec<EnergyInputs<'_>> = pairs.iter().flatten().copied().collect();
            let h = qd_adjoint::active_hamiltonian(gpu, &given, &mut host)?;
            let got = crate::nevpt2::qd::pc_effective_hamiltonian_uniform(
                gpu,
                &counts,
                &blocks,
                &pairs,
                (&h, false),
                Batch::Budget,
                0.0,
                &mut host,
                &mut h_walk_info,
                &mut solve,
                &mut walk_info,
            )?;
            for k in 0..n_roots {
                let e = &got[k * n_roots + k];
                for (j, class) in e.classes.iter().enumerate() {
                    results.classes[k * 8 + j] = class.energy;
                    results.dropped[k * 8 + j] = class.dropped as u64;
                }
                results.correlation[k] = e.total;
            }
            for (at, e) in got.iter().enumerate() {
                c[at] = e.total;
            }
            stage.end([gpu.stream()])?;
        } else {
            let stage = scope!(info, "diagonal");
            let diagonal = Coupled::of(
                me.pc,
                gpu,
                (&counts, &blocks, &pairs),
                None,
                (&mut h_walk, &mut h_walk_info),
                (&mut walk, &mut walk_info),
            )?;
            for k in 0..n_roots {
                let at = k * 8;
                match &diagonal {
                    Coupled::Sc(d) => {
                        let e = d[k * n_roots + k].as_ref().expect("the diagonal's element");
                        for (j, class) in e.classes.iter().enumerate() {
                            results.classes[at + j] = class.energy;
                            results.norms[at + j] = class.norm;
                        }
                        (results.correlation[k], c[k * n_roots + k]) = (e.total, e.total);
                    }
                    Coupled::Pc(d) => {
                        let e = d[k * n_roots + k].as_ref().expect("the diagonal's element");
                        for (j, class) in e.classes.iter().enumerate() {
                            results.classes[at + j] = class.energy;
                            results.dropped[at + j] = class.dropped as u64;
                        }
                        (results.correlation[k], c[k * n_roots + k]) = (e.total, e.total);
                    }
                }
            }
            stage.end([gpu.stream()])?;
            let kets = diagonal.kets(n_roots);
            let pairs_stage = scope!(info, "pairs");
            let mut pair: Vec<DeviceScratch<'_, f64>> = pair_spans.into_iter().map(dev).collect();
            let mut zeros = dev(zeros_span);
            gpu.stream().zero(&mut zeros)?;
            for i in 0..n_roots {
                for j in i + 1..n_roots {
                    let [d1, d2, d3, e1, e2, e3] = &mut pair[..] else {
                        unreachable!("six spans")
                    };
                    let stage = scope!(info, "transition rdms");
                    trans_rdm3(
                        gpu,
                        sets,
                        (&vector(i), &vector(j)),
                        (reference.parity, reference.parity),
                        (d1, d2, d3),
                        &mut tile_of(tile, &mut walk, dim, |w| {
                            rdm3_scratch_len(a, dim, w, reference.parity)
                        }),
                    )?;
                    // (J, I)'s as (I, J)'s reversed, through the walk's front.
                    let mut tmp = part_mut(&mut walk, 0, a.pow(6));
                    for (from, to) in [(&*d1, &mut *e1), (&*d2, &mut *e2), (&*d3, &mut *e3)] {
                        qd_adjoint::reversed(gpu, a, from, &mut tmp, to)?;
                    }
                    stage.end([gpu.stream()])?;
                    let stage = scope!(info, "transition walks");
                    let mut off: Vec<Option<EnergyInputs<'_>>> =
                        (0..n_roots * n_roots).map(|_| None).collect();
                    let transition = |d1, d2, d3| EnergyInputs {
                        dm1: d1,
                        dm2: d2,
                        dm3: d3,
                        f3ca: whole(&zeros),
                        f3ac: whole(&zeros),
                        ..base
                    };
                    off[i * n_roots + j] = Some(transition(whole(d1), whole(d2), whole(d3)));
                    off[j * n_roots + i] = Some(transition(whole(e1), whole(e2), whole(e3)));
                    let got = Coupled::of(
                        me.pc,
                        gpu,
                        (&counts, &blocks, &off),
                        Some(&kets),
                        (&mut h_walk, &mut h_walk_info),
                        (&mut walk, &mut walk_info),
                    )?;
                    for at in [i * n_roots + j, j * n_roots + i] {
                        c[at] = got.total(at);
                    }
                    stage.end([gpu.stream()])?;
                }
            }
            pairs_stage.end([gpu.stream()])?;
        }
        drop(couplings);

        // H_eff and its eigensolve on gpu0, read once.
        for i in 0..n_roots {
            for j in 0..n_roots {
                let e = if i == j { energies[i] } else { 0.0 };
                out.heff[i * n_roots + j] = e + 0.5 * (c[i * n_roots + j] + c[j * n_roots + i]);
            }
        }
        let mut heff = dev(heff_span);
        let (mut w, mut work) = (dev(w_span), dev(work_span));
        let mut flag = scratch.device(GPU0, info_span);
        let mut host = scratch.pinned(GPU0, h_heff);
        host[..n_roots * n_roots].copy_from_slice(out.heff);
        let host = turn_read!(gpu.stream().upload(&mut heff, host)?)?;
        gpu.syevd(n_roots, &mut heff, &mut w, &mut work, &mut flag)?;
        let flags = turn_read!((gpu.stream()).download(scratch.pinned(GPU0, h_info), &flag)?)?;
        if flags[0] != 0 {
            return Err(Error::numerical(format!(
                "nevpt2 QD: H_eff's eigensolve returned flag {}",
                flags[0]
            )));
        }
        let host = turn_read!(gpu.stream().download(host, &heff)?)?;
        out.eigenvectors.copy_from_slice(&host[..n_roots * n_roots]);
        let host = turn_read!(gpu.stream().download(host, &w)?)?;
        out.eigenvalues.copy_from_slice(&host[..n_roots]);
        // Each column signed so its largest-magnitude component is positive.
        for column in out.eigenvectors.chunks_mut(n_roots) {
            let largest = column
                .iter()
                .copied()
                .fold(0.0_f64, |l, x| if x.abs() > l.abs() { x } else { l });
            if largest < 0.0 {
                column.iter_mut().for_each(|x| *x = -*x);
            }
        }
        Ok(())
    }
}
