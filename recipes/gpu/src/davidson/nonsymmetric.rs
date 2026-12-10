//! The nonsymmetric multi-root Davidson: [`Davidson::nonsymmetric`]'s
//! layout and [`Eigensolver::solve_nonsymmetric`], the lowest k real
//! eigenvalues of an operator known only as the caller's product, by right
//! vectors (the left problem is the caller passing the transpose's
//! product). EOM-CCSD's solver (`docs/eom_ccsd.md`, "The solver").
//!
//! It shares the symmetric solve's [`Start`], [`Preconditioner`] and device
//! layout, V and AV on gpu0 within the caller's lease, and its turn: one
//! iteration
//!
//! 1. appends the new block (after the collapse's transform, when the last
//!    iteration collapsed), forms `G = Vᵀ A V` and hands it to
//!    [`hessenberg_qr`] on gpu0, whose k eigenpairs of least real part,
//!    real parts ascending, a complex pair `θ ± iη` adjacent as its
//!    eigenvector's real and imaginary parts `u` and `v`, are the iteration's
//!    selection. G never comes down;
//! 2. forms the Ritz vectors `X = V Y`, `AX = AV Y` and the residuals
//!    `R = AX − V (G Y)`, which is `AX − X diag(θ)` for a real pair and the
//!    pair's own `A u − θ u + η v`, `A v − θ v − η u` for a complex one,
//!    with no θ on the device; their norms, the corrections and their Gram
//!    matrix S as the symmetric solve forms them, and the Ritz vectors' Gram
//!    matrix `XᵀX = YᵀY`; reads, in the turn's one host read, the norms, S,
//!    the k Ritz values' real and imaginary parts, `YᵀY` and the kernel's
//!    flag (a [`Preconditioner::Shifted`] solve's corrections in a turn of
//!    their own after it, at the real parts, as the symmetric solve's);
//! 3. orthonormalizes the corrections on the host into Z as the symmetric
//!    solve does. When the subspace is full it collapses to X, which,
//!    unlike a symmetric operator's, is not orthonormal: V's and AV's
//!    first columns take X and AX, and the next iteration's upload carries,
//!    after Z, the transform C orthonormalizing them, from `YᵀY` as a new
//!    block's from S, which V and AV take before the new block is appended.
//!    The corrections were projected off a V that held X, so `[X C, T Z]`
//!    is orthonormal.
//!
//! No `m²` object comes down and no coefficients of V go up. Its order cap
//! is the kernel's, [`FB_HESSENBERG_QR_MAX_ORDER`], refused at the layout:
//! there is no host solver and no vendor path, since neither backend has a
//! portable `geev`.

use contracts::{debug_requires, requires};
use fb_core::error_handling::{Error, Result, Status};
use fb_core::{eq, fits_i32, le};
use fb_core_gpu::budget::Layout;
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;

use super::{
    Davidson, Eigensolver, GPU0, LEFT, OP_N, OP_T, Preconditioner, Start, corrections, dots,
    new_block,
};
use crate::{
    FB_DEVICE_ALIGNMENT, FB_HESSENBERG_QR_MAX_ORDER, hessenberg_qr, hessenberg_qr_workspace_bytes,
};

/// A selected pair's imaginary part, relative to its real part, above
/// which a converged solve is a status: the pair is complex.
const REAL: f64 = 1e-10;

impl Davidson {
    /// The nonsymmetric solve's tenants ([`Eigensolver::solve_nonsymmetric`]),
    /// after what `device` and `pinned` already hold: [`Davidson::new`]'s V,
    /// AV, X's products, the residuals, the corrections, the projection's
    /// coefficients (also `G Y`), G and the 1.0; the eigenvectors, `subspace
    /// × k`; the scalars (the norms, S, the Ritz values' real and imaginary
    /// parts and `YᵀY`); Z and the collapse's transform, `2 k²`;
    /// [`hessenberg_qr`]'s workspace, [`hessenberg_qr_workspace_bytes`] at
    /// the subspace and [`FB_DEVICE_ALIGNMENT`] more, which the solve aligns
    /// it by, its flag and the flag's pinned end; pinned, the scalars', Z's
    /// and the 1.0's host ends. [`Davidson::shifted`] adds a shifted
    /// preconditioner's, as to the symmetric layout.
    ///
    /// # Errors
    /// `InvalidConfig` for a subspace past the kernel's order,
    /// [`FB_HESSENBERG_QR_MAX_ORDER`], naming it.
    #[requires(fits_i32!(n.checked_mul(subspace)), "the subspace's vectors fit a 32-bit index")]
    #[debug_requires(
        le!(1, k) && le!(k, subspace) && le!(subspace, n),
        "a pair, a subspace that holds k, an operator that holds the subspace"
    )]
    pub fn nonsymmetric(
        device: &mut Layout,
        pinned: &mut Layout,
        n: usize,
        k: usize,
        subspace: usize,
    ) -> Result<Davidson> {
        let s = subspace;
        let cap = FB_HESSENBERG_QR_MAX_ORDER as usize;
        if s > cap {
            return Err(Error::config(format!(
                "a nonsymmetric Davidson's subspace of {s} vectors passes its projected \
                 problem's device solver, of order at most FB_HESSENBERG_QR_MAX_ORDER = {cap}"
            )));
        }
        // The read: the norms, S, the Ritz values' two parts and YᵀY.
        let read = 4 * k + 2 * k * k;
        let (v, av) = (device.span(n * s), device.span(n * s));
        let (ax, w, t) = (device.span(n * k), device.span(n * k), device.span(n * k));
        let projection = device.span(s * k);
        let (g, y) = (device.span(s * s + s), device.span(s * k));
        let scalars = device.span(read);
        let (z, one) = (device.span(2 * k * k), device.span(1));
        // s is at most the cap, an i32.
        let bytes = hessenberg_qr_workspace_bytes(s as i32) + FB_DEVICE_ALIGNMENT;
        let work = device.span(bytes.div_ceil(size_of::<f64>()));
        let hessenberg = Some((work, device.span(1), pinned.span(1)));
        Ok(Davidson {
            n,
            k,
            subspace,
            v,
            av,
            ax,
            w,
            t,
            projection,
            g,
            y,
            scalars,
            z,
            one,
            vendor: None,
            hessenberg,
            shift: None,
            h_scalars: pinned.span(read.max(s * s + s)),
            h_z: pinned.span(2 * k * k),
            h_one: pinned.span(1),
        })
    }
}

impl Eigensolver<'_> {
    /// The lowest `values.len()` real eigenvalues of a nonsymmetric
    /// operator, by real part, and their right vectors: the eigenvalues
    /// into `values`, each pair's residual norm `‖A x − θ x‖` into
    /// `residuals`, the Ritz vectors into `vectors`, `n` each side by side,
    /// a real pair's of unit norm; and the iterations run. The start, the
    /// block, the operator and the preconditioner are
    /// [`Eigensolver::solve`]'s, and so are the
    /// corrections and the collapse but for the module doc's step 3. It
    /// stops when every reported residual is at or below `tolerance`. A
    /// converged eigenvalue is within about `‖r‖ ‖s‖ / |lᵀx|` of the
    /// operator's, `s` the left residual of the subspace's left Ritz vector
    /// and `l` the left eigenvector: of the residual's order times the
    /// eigenvalue's condition, and of its square where V holds the left
    /// vector as well as the right one.
    ///
    /// # Errors
    /// `Numerical`, naming `step`, when a reported pair has converged with
    /// an imaginary part above `1e-10 |θ|` (a complex pair, named with its
    /// parts), when [`hessenberg_qr`]'s flag is nonzero, when the solve
    /// stagnates or a start of vectors spans fewer directions than the
    /// pairs asked for (as [`Eigensolver::solve`]), or when a collapse
    /// leaves fewer than k directions; `MaxIterationsExceeded`, naming
    /// `step` and the largest residual, when a pair is still above the
    /// tolerance after `max_iterations` iterations; or the operator's, an
    /// enqueue's or a read's failure.
    ///
    /// # Panics
    /// If an earlier solve's read failed, which took a host end with it.
    #[debug_requires(
        le!(1, values.len())
            && le!(values.len(), start.width(self.n))
            && le!(start.width(self.n), self.k)
            && eq!(values.len(), residuals.len())
            && le!(self.n * start.width(self.n), vectors.len())
            && le!(self.n, diagonal.into().len()),
        "a pair and at most the block, a block of at most k, a residual a pair, vectors and \
         diagonal hold them"
    )]
    #[debug_requires(start.fits(self.n), "the start lies within the operator")]
    #[debug_requires(
        matches!(diagonal.into(), Preconditioner::Fixed(_))
            || (self.shift.is_some() && !matches!(start, Start::Units(_, Some(_)))),
        "a shifted preconditioner has the layout's shifted tenants and no dense start"
    )]
    #[debug_requires(self.hessenberg.is_some(), "the layout is Davidson::nonsymmetric's")]
    #[allow(
        clippy::too_many_arguments,
        reason = "the problem, its start, its stop, its results and its operator"
    )]
    #[allow(clippy::too_many_lines, reason = "the iteration, turn for turn")]
    pub fn solve_nonsymmetric<'p>(
        &mut self,
        held: &mut Held<'_>,
        step: &str,
        diagonal: impl Into<Preconditioner<'p>> + Copy,
        start: Start<'_>,
        (tolerance, max_iterations): (f64, usize),
        (values, residuals): (&mut [f64], &mut [f64]),
        vectors: &mut impl DeviceSliceMut<f64>,
        mut op: impl FnMut(&mut Held<'_>, &Part<'_, f64>, &mut PartMut<'_, f64>) -> Status,
    ) -> Result<usize> {
        let Eigensolver {
            n,
            k: layout_k,
            subspace,
            v,
            av,
            ax,
            w,
            t,
            projection,
            g,
            y,
            scalars,
            z,
            one,
            vendor: _,
            hessenberg,
            shift,
            h_shift: home_shift,
            h: home,
            h_z: home_z,
            h_info: home_info,
            h_one: home_one,
            projected: _,
            m: kept_m,
        } = self;
        let (n, s, want, lk) = (*n, *subspace, values.len(), *layout_k);
        let diagonal = diagonal.into();
        let (work, flag) = hessenberg
            .as_mut()
            .expect("the layout is the nonsymmetric one: the contract");
        // The workspace aligned for the kernel: the layout gave it
        // FB_DEVICE_ALIGNMENT bytes more than the query at the subspace.
        let address = work.as_ptr().addr();
        let skip = (address.next_multiple_of(FB_DEVICE_ALIGNMENT) - address) / size_of::<f64>();
        let work = &mut part_mut(work, skip, work.len() - skip);
        // The scalars' layout: the residuals' and corrections' squared
        // norms, `lk` each, S, `lk × lk`, the Ritz values' real parts and
        // then their imaginary ones, k each from at_l, and YᵀY at at_y.
        let (at_t, at_s, at_l, at_y) = (lk, 2 * lk, 2 * lk + lk * lk, 4 * lk + lk * lk);
        let mut h = home
            .take()
            .expect("the scalars' host end is home: no earlier read failed");
        let mut h_z = home_z
            .take()
            .expect("Z's host end is home: no earlier read failed");
        let mut h_flag = home_info
            .take()
            .expect("the flag's host end is home: no earlier read failed");
        // Every exit puts the host ends home: `return home!(result)`.
        macro_rules! home {
            ($e:expr) => {{
                *home = Some(h);
                *home_z = Some(h_z);
                *home_info = Some(h_flag);
                $e
            }};
        }
        // In range: `new` refused an n × subspace past i32, and k, m and the
        // new block are at most the subspace.
        let ni = n as i32;
        #[allow(
            clippy::disallowed_macros,
            reason = "the corrections' and the Ritz vectors' Gram matrices and their transforms, \
                      at most k² doubles each"
        )]
        let (mut gram, mut basis, mut ritz, mut transform) = (
            vec![0.0; lk * lk],
            vec![0.0; lk * lk],
            vec![0.0; lk * lk],
            vec![0.0; lk * lk],
        );

        // The 1.0 and the start, as the symmetric solve's.
        let gpu = &*held.gpu(GPU0);
        if let Some(mut h_one) = home_one.take() {
            h_one[0] = 1.0;
            drop(gpu.stream().upload(one, h_one)?);
        }
        let (k, mut m, mut c, mut b) = match start {
            Start::Units(units, dense) => {
                let k = units.len() + usize::from(dense.is_some());
                let nk = n * k;
                gpu.stream().zero(&mut part_mut(v, 0, nk))?;
                for (j, &i) in units.iter().enumerate() {
                    gpu.stream()
                        .copy_device(&mut part_mut(v, i + n * j, 1), &part(&*one, 0, 1))?;
                }
                if let (Some(scale), Preconditioner::Fixed(diagonal)) = (dense, diagonal) {
                    let d = part(&diagonal, 0, n);
                    let column = &mut part_mut(v, n * (k - 1), n);
                    gpu.geam(OP_N, OP_N, ni, 1, scale, &d, ni, 0.0, &d, ni, column, ni)?;
                    for &i in units {
                        gpu.stream().zero(&mut part_mut(v, n * (k - 1) + i, 1))?;
                    }
                }
                op(held, &part(&*v, 0, nk), &mut part_mut(av, 0, nk))?;
                (k, k, 0, 0)
            }
            Start::Vectors(block) => {
                let k0 = block.len() / n;
                let (ki0, nk0) = (k0 as i32, n * k0);
                gpu.stream()
                    .copy_device(&mut part_mut(t, 0, nk0), &part(&block, 0, nk0))?;
                let tk = part(&*t, 0, nk0);
                gpu.gemm(
                    OP_T,
                    OP_N,
                    ki0,
                    ki0,
                    ni,
                    1.0,
                    &tk,
                    ni,
                    &tk,
                    ni,
                    0.0,
                    &mut part_mut(scalars, at_s, k0 * k0),
                    ki0,
                )?;
                let read = gpu
                    .stream()
                    .download(h, &part(&*scalars, 0, at_s + k0 * k0))?;
                h = turn_read!(read)?;
                gram[..k0 * k0].copy_from_slice(&h[at_s..at_s + k0 * k0]);
                let diagonal: Vec<f64> = (0..k0).map(|j| gram[j + k0 * j]).collect();
                #[allow(
                    clippy::disallowed_macros,
                    reason = "the start's open residuals, k doubles"
                )]
                let open = vec![f64::INFINITY; k0];
                let (candidates, kept) = new_block(
                    (&gram[..k0 * k0], &diagonal, &open),
                    (tolerance, k0),
                    &mut basis,
                    &mut h_z[..k0 * k0],
                );
                if kept < want {
                    return home!(Err(Error::numerical(format!(
                        "{step}: the Davidson's {k0} starting vectors span {kept} directions, \
                         fewer than the {want} pairs asked for"
                    ))));
                }
                for (p, &j) in candidates.iter().enumerate() {
                    if p != j {
                        let (mut head, tail) = split_at_mut(t, n * j);
                        gpu.stream()
                            .copy_device(&mut part_mut(&mut head, n * p, n), &part(&tail, 0, n))?;
                    }
                }
                let c = candidates.len();
                op(held, &part(&*t, 0, n * c), &mut part_mut(ax, 0, n * c))?;
                (kept, 0, c, kept)
            }
        };
        let (ki, nk) = (k as i32, n * k);
        #[allow(
            clippy::disallowed_macros,
            reason = "per pair, its θ, η, ‖r‖², ‖t‖² and ‖r‖: 5 k doubles"
        )]
        let (mut lambda, mut eta, mut r2, mut t2, mut norms) = (
            vec![0.0; k],
            vec![0.0; k],
            vec![0.0; k],
            vec![0.0; k],
            vec![0.0; k],
        );
        // The collapse's directions, its transform C waiting in h_z after
        // Z's k² for the next iteration's upload; 0 when none waits.
        let mut collapsed = 0;

        let mut iterations = 0;
        loop {
            // 1. Z (and C) up; V and AV collapsed by C; the new block
            // appended; G = Vᵀ AV and its k eigenpairs of least real part
            // by the kernel, on gpu0.
            let gpu = &*held.gpu(GPU0);
            let up = if collapsed > 0 {
                k * k + k * collapsed
            } else {
                c * b
            };
            let staged = gpu.stream().upload(&mut part_mut(z, 0, up), h_z)?;
            if collapsed > 0 {
                let (kc, nc) = (collapsed as i32, n * collapsed);
                let c_dev = part(&*z, k * k, k * collapsed);
                for to in [&mut *v, &mut *av] {
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        ni,
                        kc,
                        ki,
                        1.0,
                        &part(&*to, 0, nk),
                        ni,
                        &c_dev,
                        ki,
                        0.0,
                        &mut part_mut(w, 0, nc),
                        ni,
                    )?;
                    gpu.stream()
                        .copy_device(&mut part_mut(to, 0, nc), &part(&*w, 0, nc))?;
                }
                collapsed = 0;
            }
            if b > 0 {
                let (bi, ci, nb) = (b as i32, c as i32, n * b);
                let z_dev = part(&*z, 0, c * b);
                for (from, to) in [(&*t, &mut *v), (&*ax, &mut *av)] {
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        ni,
                        bi,
                        ci,
                        1.0,
                        &part(from, 0, n * c),
                        ni,
                        &z_dev,
                        ci,
                        0.0,
                        &mut part_mut(to, n * m, nb),
                        ni,
                    )?;
                }
                m += b;
            }
            let (mi, mm) = (m as i32, m * m);
            let (v_m, av_m) = (part(&*v, 0, n * m), part(&*av, 0, n * m));
            gpu.gemm(
                OP_T,
                OP_N,
                mi,
                mi,
                ni,
                1.0,
                &v_m,
                ni,
                &av_m,
                ni,
                0.0,
                &mut part_mut(g, 0, mm),
                mi,
            )?;
            *kept_m = m;
            hessenberg_qr(
                gpu,
                mi,
                &part(&*g, 0, mm),
                mi,
                ki,
                &mut part_mut(scalars, at_l, 2 * k),
                &mut part_mut(y, 0, m * k),
                mi,
                &mut *flag,
                &mut *work,
            )?;
            iterations += 1;

            // 2. X = V Y, AX = AV Y, R = AX − V (G Y), the corrections, YᵀY;
            // the one read with the flag and Z's upload.
            let y_dev = part(&*y, 0, m * k);
            let x = &mut part_mut(vectors, 0, nk);
            gpu.gemm(
                OP_N, OP_N, ni, ki, mi, 1.0, &v_m, ni, &y_dev, mi, 0.0, x, ni,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                ki,
                mi,
                1.0,
                &av_m,
                ni,
                &y_dev,
                mi,
                0.0,
                &mut part_mut(ax, 0, nk),
                ni,
            )?;
            gpu.gemm(
                OP_N,
                OP_N,
                mi,
                ki,
                mi,
                1.0,
                &part(&*g, 0, mm),
                mi,
                &y_dev,
                mi,
                0.0,
                &mut part_mut(projection, 0, m * k),
                mi,
            )?;
            gpu.stream()
                .copy_device(&mut part_mut(t, 0, nk), &part(&*ax, 0, nk))?;
            gpu.gemm(
                OP_N,
                OP_N,
                ni,
                ki,
                mi,
                -1.0,
                &v_m,
                ni,
                &part(&*projection, 0, m * k),
                mi,
                1.0,
                &mut part_mut(t, 0, nk),
                ni,
            )?;
            dots(gpu, n, k, &*t, &mut part_mut(scalars, 0, k))?;
            gpu.gemm(
                OP_T,
                OP_N,
                ki,
                ki,
                mi,
                1.0,
                &y_dev,
                mi,
                &y_dev,
                mi,
                0.0,
                &mut part_mut(scalars, at_y, k * k),
                ki,
            )?;
            if let Preconditioner::Fixed(diagonal) = diagonal {
                gpu.dgmm(
                    LEFT,
                    ni,
                    ki,
                    &part(&*t, 0, nk),
                    ni,
                    &diagonal,
                    &mut part_mut(w, 0, nk),
                    ni,
                )?;
                corrections(gpu, (n, m, k), &v_m, w, projection, scalars, (at_t, at_s))?;
            }
            let read = gpu
                .stream()
                .download(h, &part(&*scalars, 0, at_y + k * k))?
                .join(staged)?;
            let flagged = gpu.stream().download(h_flag, &part(&*flag, 0, 1))?;
            ((h, h_z), h_flag) = turn_read!(read.join(flagged)?)?;
            let unconverged = h_flag[0];
            if unconverged != 0 {
                return home!(Err(Error::numerical(format!(
                    "{step}: the Davidson's hessenberg_qr of its projected problem, of order {m}, \
                     at iteration {iterations}: unconverged = {unconverged}"
                ))));
            }
            for j in 0..k {
                (r2[j], t2[j]) = (h[j], h[at_t + j]);
                (lambda[j], eta[j]) = (h[at_l + j], h[at_l + k + j]);
                norms[j] = r2[j].max(0.0).sqrt();
            }
            residuals.copy_from_slice(&norms[..want]);
            values.copy_from_slice(&lambda[..want]);
            for q in 0..k {
                gram[k * q..k * (q + 1)].copy_from_slice(&h[at_s + k * q..at_s + k * (q + 1)]);
            }
            let open: usize = residuals
                .iter()
                .filter(|&&r| r > tolerance || r.is_nan())
                .count();
            if open == 0 {
                if let Some(j) = (0..want).find(|&j| eta[j].abs() > REAL * lambda[j].abs()) {
                    return home!(Err(Error::numerical(format!(
                        "{step}: the Davidson's pair {j} converged complex, θ = {:.12e} {} \
                         {:.3e} i, at iteration {iterations}",
                        lambda[j],
                        if eta[j] < 0.0 { '−' } else { '+' },
                        eta[j].abs()
                    ))));
                }
                return home!(Ok(iterations));
            }
            if iterations == max_iterations {
                let largest = residuals.iter().fold(0.0_f64, |l, &r| l.max(r));
                return home!(Err(Error::max_iterations_exceeded(format!(
                    "{step}: {open} of {want} eigenpairs above the tolerance {tolerance:.1e} after \
                     {max_iterations} iterations, the largest |r| {largest:.3e}"
                ))));
            }

            // 2'. The shifted preconditioner's corrections at the real
            // parts, in a turn of their own, as the symmetric solve's.
            if let Preconditioner::Shifted(d, floor) = diagonal {
                let gpu = &*held.gpu(GPU0);
                let p = shift
                    .as_mut()
                    .expect("a shifted solve has the layout's shifted tenants");
                let mut h_p = home_shift
                    .take()
                    .expect("the shift's host end is home: no earlier read failed");
                for j in 0..k {
                    for (to, &di) in h_p[n * j..n * (j + 1)].iter_mut().zip(&d[..n]) {
                        let e = di - lambda[j];
                        *to = 1.0 / e.abs().max(floor).copysign(e);
                    }
                }
                let up = gpu.stream().upload(&mut part_mut(p, 0, nk), h_p)?;
                for j in 0..k {
                    gpu.dgmm(
                        LEFT,
                        ni,
                        1,
                        &part(&*t, n * j, n),
                        ni,
                        &part(&*p, n * j, n),
                        &mut part_mut(w, n * j, n),
                        ni,
                    )?;
                }
                let v_m = part(&*v, 0, n * m);
                corrections(gpu, (n, m, k), &v_m, w, projection, scalars, (at_t, at_s))?;
                let read = gpu
                    .stream()
                    .download(h, &part(&*scalars, 0, at_l))?
                    .join(up)?;
                let h_p;
                (h, h_p) = turn_read!(read)?;
                *home_shift = Some(h_p);
                t2.copy_from_slice(&h[at_t..at_t + k]);
                for q in 0..k {
                    gram[k * q..k * (q + 1)].copy_from_slice(&h[at_s + k * q..at_s + k * (q + 1)]);
                }
            }

            // 3. The new block, as the symmetric solve's; YᵀY kept before
            // a residual turn reuses the read's host end.
            for q in 0..k {
                ritz[k * q..k * (q + 1)].copy_from_slice(&h[at_y + k * q..at_y + k * (q + 1)]);
            }
            let (mut candidates, mut kept) = new_block(
                (&gram, &t2, &norms),
                (tolerance, k),
                &mut basis,
                &mut h_z[..k * k],
            );
            let gpu = &*held.gpu(GPU0);
            let residual = kept == 0;
            if residual {
                let v_m = part(&*v, 0, n * m);
                for _ in 0..2 {
                    gpu.gemm(
                        OP_T,
                        OP_N,
                        mi,
                        ki,
                        ni,
                        1.0,
                        &v_m,
                        ni,
                        &part(&*t, 0, nk),
                        ni,
                        0.0,
                        &mut part_mut(projection, 0, m * k),
                        mi,
                    )?;
                    gpu.gemm(
                        OP_N,
                        OP_N,
                        ni,
                        ki,
                        mi,
                        -1.0,
                        &v_m,
                        ni,
                        &part(&*projection, 0, m * k),
                        mi,
                        1.0,
                        &mut part_mut(t, 0, nk),
                        ni,
                    )?;
                }
                gpu.gemm(
                    OP_T,
                    OP_N,
                    ki,
                    ki,
                    ni,
                    1.0,
                    &part(&*t, 0, nk),
                    ni,
                    &part(&*t, 0, nk),
                    ni,
                    0.0,
                    &mut part_mut(scalars, at_s, k * k),
                    ki,
                )?;
                let read = gpu
                    .stream()
                    .download(h, &part(&*scalars, 0, at_s + k * k))?;
                h = turn_read!(read)?;
                for q in 0..k {
                    gram[k * q..k * (q + 1)].copy_from_slice(&h[at_s + k * q..at_s + k * (q + 1)]);
                }
                (candidates, kept) = new_block(
                    (&gram, &r2, &norms),
                    (tolerance, k),
                    &mut basis,
                    &mut h_z[..k * k],
                );
            }
            if m + kept > s {
                // The subspace is full: V and AV take X and AX, and C,
                // orthonormalizing X from YᵀY, waits after Z for the next
                // iteration's upload.
                gpu.stream()
                    .copy_device(&mut part_mut(v, 0, nk), &part(&*vectors, 0, nk))?;
                gpu.stream()
                    .copy_device(&mut part_mut(av, 0, nk), &part(&*ax, 0, nk))?;
                let lengths: Vec<f64> = (0..k).map(|j| ritz[j + k * j]).collect();
                #[allow(
                    clippy::disallowed_macros,
                    reason = "the Ritz vectors as open candidates, k doubles"
                )]
                let open = vec![f64::INFINITY; k];
                let (columns, kc) = new_block(
                    (&ritz, &lengths, &open),
                    (tolerance, k),
                    &mut basis,
                    &mut transform,
                );
                let to = &mut h_z[k * k..k * k + k * kc];
                to.fill(0.0);
                let cc = columns.len();
                for q in 0..kc {
                    for (p, &j) in columns.iter().enumerate() {
                        to[j + k * q] = transform[p + cc * q];
                    }
                }
                (m, collapsed) = (kc, kc);
            }
            (c, b) = (candidates.len(), kept.min(s - m));
            if b == 0 {
                return home!(Err(Error::numerical(format!(
                    "{step}: the Davidson stagnated at iteration {iterations}: {open} of {k} \
                     eigenpairs above the tolerance {tolerance:.1e} and neither a correction nor \
                     a residual outside the subspace"
                ))));
            }
            if m + b < k {
                return home!(Err(Error::numerical(format!(
                    "{step}: the Davidson's collapse at iteration {iterations} kept {m} directions \
                     of its {k} Ritz vectors, and the new block {b}: fewer than its {k} pairs"
                ))));
            }
            for (p, &j) in candidates.iter().enumerate() {
                if !residual {
                    gpu.stream()
                        .copy_device(&mut part_mut(t, n * p, n), &part(&*w, n * j, n))?;
                } else if p != j {
                    let (mut head, tail) = split_at_mut(t, n * j);
                    gpu.stream()
                        .copy_device(&mut part_mut(&mut head, n * p, n), &part(&tail, 0, n))?;
                }
            }
            op(held, &part(&*t, 0, n * c), &mut part_mut(ax, 0, n * c))?;
        }
    }
}
