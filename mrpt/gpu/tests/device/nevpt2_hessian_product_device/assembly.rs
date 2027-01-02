//! The one-root SC Hessian's assembly from its tangents (tier 4,
//! `docs/nevpt2_hessian.md`, "The single-state assembly"), at the parent
//! module's point and multipliers, over seeded stacks:
//! [`the_assembly_is_symmetric_and_its_rotation_terms_are_the_hosts`].

#![expect(
    clippy::disallowed_macros,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use common::fd;
use common::nevpt2_water::{self as water, BATCH, Cas, EriS, Run, Shared};
use fb_ci::rdm::Parity;
use fb_ci::sigma::SigmaSpans;
use fb_core::dense::matmul;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::max_abs;
use fb_core::testing::max_abs_diff;
use fb_core_gpu::budget::{Budget, DeviceBuf, Kind, Layout, Lease, PinnedBuf, Span};
use fb_core_gpu::device::{part, part_mut, split_at_mut};
use fb_core_gpu::flow::{Demands, Held, Placement, Slot, Step, StepStreams, View, WriteScratch};
use fb_mrpt::nevpt2::adjoint::sc_adjoint;
use fb_mrpt::nevpt2::hessian::{
    Coordinates, MIX_STEP, PartneredPairs, ScPoint, ScRun, Tangent, accumulate, breaking_pairs,
    mixing_step, rotation_scratch, rotation_terms, rotation_x,
};
use fb_mrpt::nevpt2::hessian_product::{
    product_len, sc_hessian_product, sc_hessian_product_scratch,
};
use fb_mrpt::nevpt2::hessian_tangents::{one_index, one_index_adjoint};
use fb_mrpt::nevpt2::sc_adjoint::class_energies_adjoint;
use fb_mrpt::zc;

use super::{
    TAKEN, Write, ci_direction, direction, download, host_source, multipliers, root, upload,
};
use crate::common;
use crate::common::nevpt2_water::Shape as _;

/// The assembly's Cartesian coordinates and its coordinates: six
/// host-seeded Cartesian tangents taken into three orthonormal rows.
const N_X: usize = 6;
const ASSEMBLY_K: usize = 3;
/// The assembly's asymmetry before symmetrizing, of its largest element.
const ASYMMETRY: f64 = 1e-9;
/// The rotation terms and the coordinates' stacks against the host's, of
/// each one's largest element: the same sums in another order.
const HOST: f64 = 1e-12;
/// Λ̇'s skew part, of its largest element: a few units of the last bit, as
/// the product's last step symmetrizes each Λ̇_Q and Φ's share is added to
/// it symmetric.
const ROUND_OFF: f64 = 1e-14;

/// The assembly's inputs and outputs on the host.
#[derive(Default)]
struct AssemblyGot {
    /// The Cartesian chunks and Q, the coordinates' stacks the device
    /// accumulated, and the host's of them.
    chunks: [Vec<f64>; 5],
    q: Vec<f64>,
    stacks: [Vec<f64>; 5],
    /// h and B at the point, and the adjoint of E_corr + Φ there.
    h: Vec<f64>,
    b: Vec<f64>,
    h_bar: Vec<f64>,
    lambda: Vec<f64>,
    /// Σ ⟨t_i, product(t_j)⟩ and the rotation terms, k × k.
    hvp: Vec<f64>,
    pairs: Vec<(usize, usize)>,
    /// The elements (0, 1) and (1, 0) as each other's partners.
    partnered: [f64; 2],
    tau: Vec<f64>,
    kappa: Vec<f64>,
    kappa_oo: Vec<f64>,
    /// The smallest t_mix.
    mix_step: f64,
    /// Each direction's Λ̇, and ⟨t, O*_B(Λ̇)⟩ beside ⟨O(B, t), Λ̇⟩ at a
    /// seeded t with no symmetry.
    lambda_dot: Vec<Vec<f64>>,
    duals: Vec<[f64; 2]>,
}

struct AssemblyBufs {
    h_mo: DeviceBuf<f64>,
    b_mo: DeviceBuf<f64>,
    vector: DeviceBuf<f64>,
    z: DeviceBuf<f64>,
    q_t: DeviceBuf<f64>,
    /// ḣ, Ḃ, ċ, κ and κ_nr: the Cartesian chunks, then the coordinates'.
    chunks: [DeviceBuf<f64>; 5],
    stacks: [DeviceBuf<f64>; 5],
    arrays: DeviceBuf<f64>,
    bars: DeviceBuf<f64>,
    h_bar: DeviceBuf<f64>,
    lambda: DeviceBuf<f64>,
    y: DeviceBuf<f64>,
    w_act: DeviceBuf<f64>,
    product: DeviceBuf<f64>,
    /// One direction's, a partnered pair's.
    pair: DeviceBuf<f64>,
    work: Vec<f64>,
    host: Option<PinnedBuf<f64>>,
}

struct AssemblyOutput {
    cas: Cas,
    scratch: Option<Span<f64>>,
    bufs: AssemblyBufs,
    got: AssemblyGot,
}

#[derive(Clone, Copy)]
struct Assembly;

/// The rows a stack of each field holds a coordinate: ḣ, Ḃ, ċ, κ, κ_nr.
fn field_rows(m2: usize, qm2: usize, dim: usize) -> [usize; 5] {
    [m2, qm2, dim, m2, m2]
}

/// A Cartesian coordinate's κ_nr and κ_oo, column-major, from `seed`:
/// κ_nr on the non-redundant pairs at 0.1, κ_oo on the core–core and the
/// virtual–virtual ones at 0.05, each antisymmetric.
fn kappa_parts(seed: u64, m: usize, nc: usize, v0: usize) -> (Vec<f64>, Vec<f64>) {
    let r = fd::direction(seed, m * m);
    let (mut nr, mut oo) = (vec![0.0; m * m], vec![0.0; m * m]);
    let space = |p: usize| u8::from(p >= nc) + u8::from(p >= v0);
    for q in 0..m {
        for p in 0..q {
            let x = m as f64 * r[p + m * q];
            let (to, scale) = match space(p) == space(q) {
                true if space(p) == 1 => continue,
                true => (&mut oo, 0.05),
                false => (&mut nr, 0.1),
            };
            to[p + m * q] = scale * x;
            to[q + m * p] = -scale * x;
        }
    }
    (nr, oo)
}

impl Step<Run<AssemblyOutput, Write>> for Assembly {
    const NAME: &'static str = "assembly";
    type Output = AssemblyOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run<AssemblyOutput, Write>) -> &Slot<AssemblyOutput> {
        &bus.probe
    }

    fn placement(_: &Shared<Write>) -> Placement {
        Placement::AllGpus
    }

    fn demands(
        s: &Shared<Write>,
        _: usize,
        on: &mut Demands<'_, Run<AssemblyOutput, Write>, Self>,
    ) {
        let (device, pinned) = Cas::demands(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared<Write>, budget: &Budget<'_>) -> Result<AssemblyOutput> {
        let f = s.functional();
        let (m, q, dim) = (f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2) = (m * m, q * m * m);
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let cas = Cas::new(s, budget, (&mut device, &mut pinned))?;
        let spans = SigmaSpans::new(&mut Layout::new(), &s.alpha, &s.beta)?;
        let (terms, terms_host, work) = sc_hessian_product_scratch(&f, &spans, ASSEMBLY_K, BATCH)?;
        let product = ASSEMBLY_K * product_len(&f, dim);
        let (rotation, rotation_host) = rotation_scratch(&f, ASSEMBLY_K);
        let scratch = device.span(terms.max(ASSEMBLY_K * m2 + rotation));
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        common::lock_eri_and_every_gpu(budget);
        let dev = |len: usize| budget.device(0, len);
        let rows = field_rows(m2, qm2, dim);
        Ok(AssemblyOutput {
            cas,
            scratch: Some(scratch),
            bufs: AssemblyBufs {
                h_mo: dev(m2),
                b_mo: dev(qm2),
                vector: dev(dim),
                z: dev(m2),
                q_t: dev(ASSEMBLY_K * N_X),
                chunks: rows.map(|r| dev(N_X * r)),
                stacks: rows.map(|r| dev(ASSEMBLY_K * r)),
                arrays: dev(f.arrays_len()),
                bars: dev(f.arrays_len()),
                h_bar: dev(m2),
                lambda: dev(qm2),
                y: dev(dim),
                w_act: dev(f.counts.act.pow(2)),
                product: dev(product),
                pair: dev(product / ASSEMBLY_K),
                work: vec![0.0; work],
                host: Some(
                    budget.pinned(
                        0,
                        [terms_host, rotation_host, N_X * qm2, product]
                            .into_iter()
                            .fold(0, usize::max),
                    ),
                ),
            },
            got: AssemblyGot::default(),
        })
    }

    #[expect(clippy::too_many_lines, reason = "the probe, step by step")]
    fn compute(
        out: &mut AssemblyOutput,
        view: &View<'_, Run<AssemblyOutput, Write>, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let manager = &view.read(EriS).manager;
        let f = s.functional();
        let (n, m, q, dim) = (s.dims.n_ao, f.n_mo(), f.counts.aux, s.dim());
        let (m2, qm2, k) = (m * m, q * m * m, ASSEMBLY_K);
        let (nc, v0) = (f.counts.core, f.counts.core + f.counts.act);
        let w = &s.water;
        let (b_rows, _) = manager.b_whole()?;
        let host_b = water::host_b_mo(&s.dims, &s.basis, &b_rows, &w.c, m);
        let host_h = water::host_h_mo(n, &w.h, &w.c, m);
        let mut scratch = lease.device(0, out.scratch.take().expect("laid out once"));
        let (bufs, got) = (&mut out.bufs, &mut out.got);
        out.cas.run(s, manager, held, lease, |held, p| {
            let c = root(held, &p.vector, dim, &mut bufs.host)?;
            upload(held, &c, &mut bufs.vector, &mut bufs.host)?;
            upload(held, &host_h, &mut bufs.h_mo, &mut bufs.host)?;
            upload(held, &host_b, &mut bufs.b_mo, &mut bufs.host)?;
            upload(held, &multipliers(m, nc, v0), &mut bufs.z, &mut bufs.host)?;
            (got.h, got.b) = (host_h.clone(), host_b.clone());

            // The Cartesian chunks, seeded on the host, and Q: the first
            // three rows of a random orthogonal 6 × 6.
            for x in 0..N_X {
                let seed = TAKEN.seed + 60 + 10 * x as u64;
                let (h, b) = direction(seed, m, q);
                let cd: Vec<f64> = ci_direction(s, &c, seed + 1)
                    .iter()
                    .zip(&c)
                    .map(|(u, c)| u + 0.3 * c)
                    .collect();
                let (nr, oo) = kappa_parts(seed + 2, m, nc, v0);
                let kappa: Vec<f64> = nr.iter().zip(&oo).map(|(a, b)| a + b).collect();
                for (field, v) in [h, b, cd, kappa, nr].into_iter().enumerate() {
                    got.chunks[field].extend(v);
                }
            }
            got.q = water::rotation(TAKEN.seed + 59, N_X)[..k * N_X].to_vec();
            let coordinates = Coordinates::new(got.q.clone(), N_X)?;
            upload(held, coordinates.rows(), &mut bufs.q_t, &mut bufs.host)?;
            let rows = field_rows(m2, qm2, dim);
            for (field, &r) in rows.iter().enumerate() {
                upload(
                    held,
                    &got.chunks[field],
                    &mut bufs.chunks[field],
                    &mut bufs.host,
                )?;
                held.gpu(0).stream().zero(&mut bufs.stacks[field])?;
                // Two chunks of three Cartesian coordinates.
                for x0 in [0, 3] {
                    accumulate(
                        held.gpu(0),
                        (part(&bufs.q_t, 0, k * N_X), N_X),
                        (x0, 3),
                        (part(&bufs.chunks[field], x0 * r, 3 * r), r),
                        &mut part_mut(&mut bufs.stacks[field], 0, k * r),
                    )?;
                }
                got.stacks[field] = download(held, &bufs.stacks[field], 0, k * r, &mut bufs.host)?;
            }

            // E_corr + Φ's adjoint at the point, and ε.
            let gpu = held.gpu(0);
            let counts = f.counts;
            let (_, epsilon) = sc_adjoint(
                gpu,
                &f,
                (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                p.sets,
                (&part(&bufs.vector, 0, dim), Parity::None),
                |x, bars, lambda, host, scratch| {
                    class_energies_adjoint(
                        gpu,
                        &counts,
                        &x.blocks(),
                        &x.inputs(),
                        BATCH,
                        bars,
                        lambda,
                        host,
                        scratch,
                    )
                },
                (&mut bufs.arrays, &mut bufs.bars),
                (
                    &mut part_mut(&mut bufs.h_bar, 0, m2),
                    &mut part_mut(&mut bufs.lambda, 0, qm2),
                    &mut part_mut(&mut bufs.y, 0, dim),
                ),
                &mut bufs.host,
                &mut scratch,
            )?;
            zc::adjoint(
                gpu,
                &f,
                (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                (&mut *p.spare, p.sets),
                (&[1.0], part(&bufs.vector, 0, dim)),
                part(&bufs.z, 0, m2),
                (
                    &mut part_mut(&mut bufs.h_bar, 0, m2),
                    &mut part_mut(&mut bufs.lambda, 0, qm2),
                    &mut part_mut(&mut bufs.y, 0, dim),
                    &mut bufs.w_act,
                ),
                (&mut bufs.host, &mut bufs.work),
                &mut scratch,
            )?;
            got.h_bar = download(held, &bufs.h_bar, 0, m2, &mut bufs.host)?;
            got.lambda = download(held, &bufs.lambda, 0, qm2, &mut bufs.host)?;
            got.mix_step =
                mixing_step(&got.stacks[3], &got.stacks[4], &epsilon, (nc, f.counts.act))?;

            // Σ ⟨t_i, product(t_j)⟩, and the rotation terms.
            let gpu = held.gpu(0);
            let stack = |field: usize| part(&bufs.stacks[field], 0, k * rows[field]);
            let none = part(&bufs.z, 0, 0);
            let len = k * product_len(&f, dim);
            let product = sc_hessian_product(
                gpu,
                &f,
                (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2)),
                (&mut *p.spare, p.sets),
                part(&bufs.vector, 0, dim),
                part(&bufs.z, 0, m2),
                BATCH,
                (stack(0), stack(1), stack(2)),
                (none, none, none),
                (&mut part_mut(&mut bufs.product, 0, len), false),
                (&mut bufs.host, &mut bufs.work),
                &mut scratch,
            )?;
            got.pairs = breaking_pairs(&product.reports);
            let made = download(held, &bufs.product, 0, len, &mut bufs.host)?;
            got.hvp = host_pairing(&got.stacks, &made, &rows[..3]);
            let point = ScPoint {
                f: &f,
                h_mo: part(&bufs.h_mo, 0, m2),
                b_mo: part(&bufs.b_mo, 0, qm2),
                vector: part(&bufs.vector, 0, dim),
                strings: p.sets,
                z: part(&bufs.z, 0, m2),
                batch: BATCH,
            };
            let tangents = [0, 1].map(|c| Tangent {
                h_dot: part(&bufs.stacks[0], c * m2, m2),
                b_dot: part(&bufs.stacks[1], c * qm2, qm2),
                c_dot: part(&bufs.stacks[2], c * dim, dim),
            });
            let mut taken = PartneredPairs::default();
            let mut through = ScRun {
                sigma: &mut *p.spare,
                host: &mut bufs.host,
                work: &mut bufs.work,
                product: &mut bufs.pair,
                scratch: &mut scratch,
            };
            let elements = taken.take(held.gpu(0), &point, [0, 1], tangents, &mut through)?;
            got.partnered = elements.expect("no perturber is empty");
            assert!(taken.defect()?.to_bits() == 0, "no perturber is empty");
            got.lambda_dot = (made[k * m2..k * (m2 + qm2)].chunks(qm2))
                .map(<[f64]>::to_vec)
                .collect();
            let gpu = held.gpu(0);
            let mo = (part(&bufs.h_mo, 0, m2), part(&bufs.b_mo, 0, qm2));
            let adjoint = (part(&bufs.h_bar, 0, m2), part(&bufs.lambda, 0, qm2));
            let (mut x_t, mut rest) = split_at_mut(&mut scratch, k * m2);
            rotation_x(gpu, &f, adjoint.0, adjoint.1, stack(0), stack(1), &mut x_t)?;
            let stacks = (part(&x_t, 0, k * m2), stack(3), stack(4));
            let rotation = rotation_terms(gpu, &f, mo, adjoint, stacks, &mut bufs.host, &mut rest)?;
            (got.tau, got.kappa, got.kappa_oo) = (rotation.tau, rotation.kappa, rotation.kappa_oo);

            // O and its adjoint at each Λ̇ and a seeded t, over the tenants
            // the terms are done with.
            for j in 0..k {
                let t = fd::direction(TAKEN.seed + 50 + j as u64, m2);
                upload(held, &t, &mut bufs.z, &mut bufs.host)?;
                let gpu = held.gpu(0);
                let lambda = part(&bufs.product, k * m2 + j * qm2, qm2);
                let (b, z) = (part(&bufs.b_mo, 0, qm2), part(&bufs.z, 0, m2));
                one_index_adjoint(gpu, &f, &b, &lambda, &mut part_mut(&mut bufs.h_bar, 0, m2))?;
                let adjoint = download(held, &bufs.h_bar, 0, m2, &mut bufs.host)?;
                let gpu = held.gpu(0);
                gpu.stream().zero(&mut bufs.lambda)?;
                let (h_out, b_out) = (&mut bufs.h_bar, &mut bufs.lambda);
                let h = part(&bufs.h_mo, 0, m2);
                one_index(
                    gpu,
                    &f,
                    h,
                    b,
                    &z,
                    &mut part_mut(h_out, 0, m2),
                    &mut part_mut(b_out, 0, qm2),
                )?;
                let moved = download(held, &bufs.lambda, 0, qm2, &mut bufs.host)?;
                let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
                got.duals
                    .push([dot(&t, &adjoint), dot(&moved, &got.lambda_dot[j])]);
            }
            Ok(())
        })
    }

    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run<AssemblyOutput, Write>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run<AssemblyOutput, Write>, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// Σ ⟨t_i, product(t_j)⟩ over the coordinates' `stacks` of ḣ, Ḃ and ċ and
/// the products `made`, field by field of `rows` each, (i, j) at i + k j.
fn host_pairing(stacks: &[Vec<f64>; 5], made: &[f64], rows: &[usize]) -> Vec<f64> {
    let k = ASSEMBLY_K;
    let (mut hvp, mut from) = (vec![0.0; k * k], 0);
    for (stack, &r) in stacks.iter().zip(rows) {
        for (j, field) in made[from..from + k * r].chunks(r).enumerate() {
            for (i, t) in stack.chunks(r).enumerate() {
                hvp[i + k * j] += t.iter().zip(field).map(|(a, b)| a * b).sum::<f64>();
            }
        }
        from += k * r;
    }
    hvp
}

/// The rotation terms on the host (the module's "The rotation cross terms
/// and the κ_oo rows" of `fb_mrpt::nevpt2::hessian`): X(M), Y_i, V_i and
/// the three Gram matrices, symmetrized as the device's.
fn host_rotation(
    got: &AssemblyGot,
    (h, b): (&[f64], &[f64]),
    (m, q): (usize, usize),
) -> [Vec<f64>; 3] {
    let (m2, k) = (m * m, ASSEMBLY_K);
    let x_of = |mh: &[f64], mb: &[f64]| host_source((mh, &got.h_bar), (mb, &got.lambda), (m, q)).0;
    let x_n = x_of(h, b);
    let (mut x_i, mut y, mut v, mut oo) = (vec![], vec![], vec![], vec![]);
    for i in 0..k {
        let kappa = &got.stacks[3][i * m2..(i + 1) * m2];
        let nr = &got.stacks[4][i * m2..(i + 1) * m2];
        let xt = x_of(
            &got.stacks[0][i * m2..(i + 1) * m2],
            &got.stacks[1][i * q * m2..(i + 1) * q * m2],
        );
        // κᵀ X_N, then 2 (h κ) h̄ + 2 Σ_Q (B_Q κ) Λ_Q through host_source,
        // its operands [x][r] row-major.
        let kt: Vec<f64> = (0..m2).map(|e| kappa[(e % m) * m + e / m]).collect();
        let mut yi = matmul(&kt, &x_n, m, m, m);
        let mut hk = vec![0.0; m2];
        for xx in 0..m {
            for r in 0..m {
                hk[xx * m + r] = (0..m).map(|s| h[xx * m + s] * kappa[s + m * r]).sum();
            }
        }
        let mut bk = vec![0.0; q * m2];
        for xx in 0..m {
            for r in 0..m {
                for s in 0..m {
                    let ksr = kappa[s + m * r];
                    if ksr == 0.0 {
                        continue;
                    }
                    for l in 0..q {
                        bk[l + q * (r + m * xx)] += b[l + q * (s + m * xx)] * ksr;
                    }
                }
            }
        }
        for (y, e) in yi.iter_mut().zip(x_of(&hk, &bk)) {
            *y += e;
        }
        let a = matmul(&x_n, nr, m, m, m);
        let bb = matmul(nr, &x_n, m, m, m);
        v.push(a.iter().zip(&bb).map(|(a, b)| a - b).collect::<Vec<f64>>());
        x_i.push(xt.iter().zip(&yi).map(|(a, b)| a - b).collect::<Vec<f64>>());
        oo.push(
            kappa
                .iter()
                .zip(nr)
                .map(|(a, b)| a - b)
                .collect::<Vec<f64>>(),
        );
        y.push(yi);
    }
    let kap = |i: usize| &got.stacks[3][i * m2..(i + 1) * m2];
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let gram = |a: &dyn Fn(usize) -> Vec<f64>, b: &[Vec<f64>], scale: f64| -> Vec<f64> {
        let g: Vec<f64> = (0..k * k).map(|at| dot(&a(at % k), &b[at / k])).collect();
        (0..k * k)
            .map(|at| scale * (g[at] + g[(at % k) * k + at / k]))
            .collect()
    };
    [
        gram(&|i| kap(i).to_vec(), &x_i, 1.0),
        gram(&|i| kap(i).to_vec(), &y, 0.5),
        gram(&|i| oo[i].clone(), &v, 0.5),
    ]
}

/// The assembly's parts on the water mixed point: the coordinates'
/// stacks against Q's sum on the host, the rotation terms against the
/// host's Gram sums, Σ ⟨t, product t⟩ + τκ + κκ + the κ_oo rows symmetric
/// before symmetrizing, the mixing check passing at the inputs' κ_oo, and
/// with no perturber empty a pair's two elements the same as each other's
/// partners, and each Λ̇_Q symmetric in its orbital pair, so that `one_index_adjoint` is
/// the one-index transform's adjoint there.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_assembly_is_symmetric_and_its_rotation_terms_are_the_hosts() {
    let plan = water::run(Assembly, false);
    let s = &plan.bus().shared;
    let got = &plan.output(Assembly).got;
    let f = s.functional();
    let (m, q, dim, k) = (f.n_mo(), f.counts.aux, s.dim(), ASSEMBLY_K);
    let rows = field_rows(m * m, q * m * m, dim);
    // The stacks: t_i = Σ_x Q_ix t_x.
    for (field, &r) in rows.iter().enumerate() {
        let mut want = vec![0.0; k * r];
        for i in 0..k {
            for x in 0..N_X {
                let qx = got.q[i * N_X + x];
                for e in 0..r {
                    want[i * r + e] += qx * got.chunks[field][x * r + e];
                }
            }
        }
        let (off, scale) = (max_abs_diff(&got.stacks[field], &want), max_abs(&want));
        assert!(
            off <= HOST * scale,
            "field {field}: the stack is {off:e} off Q's sum, of {scale:e}"
        );
    }
    // The rotation terms against the host's.
    let host = host_rotation(got, (&got.h, &got.b), (m, q));
    for (what, device, want) in [
        ("τκ", &got.tau, &host[0]),
        ("κκ", &got.kappa, &host[1]),
        ("κ_oo rows", &got.kappa_oo, &host[2]),
    ] {
        let (off, scale) = (max_abs_diff(device, want), max_abs(want));
        println!("{what}: off the host's by {off:.1e} of {scale:.3e}");
        assert!(
            off <= HOST * scale,
            "{what}: {off:e} off the host's, past {:e}",
            HOST * scale
        );
    }
    // The sum, before symmetrizing.
    let sum: Vec<f64> = (0..k * k)
        .map(|at| got.hvp[at] + got.tau[at] + got.kappa[at] + got.kappa_oo[at])
        .collect();
    let scale = max_abs(&sum);
    let asymmetry = (0..k * k).fold(0.0_f64, |a, at| {
        a.max((sum[at] - sum[(at % k) * k + at / k]).abs())
    });
    println!(
        "the sum: asymmetry {asymmetry:.1e} of its largest {scale:.3e}; pairs {:?}",
        got.pairs
    );
    assert!(
        asymmetry <= ASYMMETRY * scale,
        "the sum is asymmetric by {asymmetry:e}, past {:e}",
        ASYMMETRY * scale
    );
    assert!(
        got.pairs.is_empty(),
        "no perturber is empty at the mixed point"
    );
    // A pair as each other's partners, where a partner changes nothing.
    for (element, at) in got.partnered.iter().zip([k, 1]) {
        let (alone, scale) = (got.hvp[at], max_abs(&got.hvp));
        assert!(
            (element - alone).abs() <= HOST * scale,
            "{element:e} with its partner, {alone:e} alone, of {scale:e}"
        );
    }
    // Λ̇'s symmetry, and the adjoint that rests on it.
    for (j, (lambda, [adjoint, tangent])) in got.lambda_dot.iter().zip(&got.duals).enumerate() {
        let scale = max_abs(lambda);
        let skew = (0..m * m).fold(0.0_f64, |s, at| {
            let (p, r) = (at / m, at % m);
            (0..q).fold(s, |s, l| {
                s.max((lambda[l + q * (r + m * p)] - lambda[l + q * (p + m * r)]).abs())
            })
        });
        println!(
            "direction {j}: |Λ̇ − Λ̇ᵀ| {skew:.1e} of {scale:.3e}; ⟨t, O*Λ̇⟩ {adjoint:.15e}, \
             ⟨O t, Λ̇⟩ {tangent:.15e}"
        );
        assert!(
            skew <= ROUND_OFF * scale,
            "direction {j}: Λ̇ is not symmetric by {skew:e} of {scale:e}"
        );
        assert!(
            (adjoint - tangent).abs() <= HOST * tangent.abs(),
            "direction {j}: ⟨t, O*Λ̇⟩ {adjoint:e} against ⟨O t, Λ̇⟩ {tangent:e}"
        );
    }
    println!("the smallest t_mix: {:.3e} bohr", got.mix_step);
    assert!(got.mix_step >= MIX_STEP, "the inputs' κ_oo mixes no pair");
}
