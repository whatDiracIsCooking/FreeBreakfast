//! The DF-MP2 gradient's Lagrangian, the Z-vector's right-hand side and
//! what it is formed from (`docs/mp2_gradient.md`, "The Lagrangian"):
//! [`Lagrangian`], its tenants of the caller's step scratch on gpu0 and
//! the one function that forms it from Γ, the unrelaxed density's two
//! blocks and the SCF's orbitals, by the manager's two passes and one J/K
//! call. Written from the safe wrappers alone.

#![forbid(unsafe_code)]

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result};
use fb_core::le;
use fb_core_gpu::budget::{Layout, Lease, Span};
use fb_core_gpu::device::{DeviceSlice, part, part_mut, wwr_blas_operation};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals::df_eri::{Density, EriDims, EriManager, JkSum};

const GPU0: usize = 0;
const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// The Lagrangian's tenants of the caller's scratch on gpu0 at `n` AOs and
/// `o` occupied orbitals, frozen and active: the one layout `mem_budget`
/// declares and `run` carves ([`Lagrangian::run`]). On the device P⁰ in
/// the MO basis, `C P⁰` (then `G C_occ` in its head), P⁰_AO, `G(P⁰_AO)`
/// and `C_virᵀ G C_occ`; pinned, P⁰'s host end and the last three's.
pub struct Lagrangian {
    n: usize,
    o: usize,
    p_mo: Span<f64>,
    half: Span<f64>,
    p_ao: Span<f64>,
    g_ao: Span<f64>,
    g_vo: Span<f64>,
    h_p_mo: Span<f64>,
    h_p_ao: Span<f64>,
    h_g_ao: Span<f64>,
    h_g_vo: Span<f64>,
}

/// `Cᵀ Λ` on the host: `out`, `p × l` column-major, from the `p` columns
/// of `c` and the `l` of `lambda`, each `n` long.
fn project(n: usize, c: &[f64], lambda: &[f64], out: &mut [f64]) {
    let p = c.len() / n;
    for (l, column) in lambda.chunks_exact(n).enumerate() {
        for (orbital, y) in c.chunks_exact(n).zip(&mut out[p * l..p * (l + 1)]) {
            *y = orbital.iter().zip(column).map(|(c, x)| c * x).sum();
        }
    }
}

/// A gemm's dimension in step `step`.
///
/// # Errors
/// `Unsupported` past an `i32`, naming the step.
pub(crate) fn dim(step: &str, n: usize) -> Result<i32> {
    i32::try_from(n)
        .map_err(|_| Error::unsupported(format!("{step}: {n} is past a gemm's dimension")))
}

impl Lagrangian {
    /// The tenants, after what `device` and `pinned` already hold: with
    /// `n_vir = n − o`, `4 n² + n_vir o` doubles of gpu0's device scratch
    /// and as many of its pinned.
    #[debug_requires(le!(o, n), "no more occupied orbitals than AOs")]
    pub fn new(device: &mut Layout, pinned: &mut Layout, (n, o): (usize, usize)) -> Lagrangian {
        let vo = (n - o) * o;
        Lagrangian {
            n,
            o,
            p_mo: device.span(n * n),
            half: device.span(n * n),
            p_ao: device.span(n * n),
            g_ao: device.span(n * n),
            g_vo: device.span(vo),
            h_p_mo: pinned.span(n * n),
            h_p_ao: pinned.span(n * n),
            h_g_ao: pinned.span(n * n),
            h_g_vo: pinned.span(vo),
        }
    }

    /// The Lagrangian into `out`, its tenants carved from `scratch` on
    /// gpu0, and the aux batches Λ° and Λᵛ ran at, in rows of B: Λ° from Γ
    /// as it lies and Λᵛ from its transposed host copy
    /// ([`EriManager::lambda`] of `manager` at the ERI's dimensions `dims`
    /// and the orbital basis `basis`, which leaves each on the host); the
    /// four projections and the frozen-active block on the host; then on
    /// gpu0 `P⁰_AO = C P⁰ Cᵀ`, one [`EriManager::build_jk`] over it as a
    /// dense density, and `C_virᵀ G C_occ`, read once after the last
    /// enqueue; and ℓ. The caller holds the manager's lock and every
    /// GPU's, as any reader of the manager.
    ///
    /// With `frozen` frozen orbitals of the layout's `o` occupied ones,
    /// `a = o − frozen` active and `v = n − o` virtual: `scf` is the SCF's
    /// C on the host, `n × n_mo` column-major, its orbital energies, and C
    /// on gpu0; `density` the density phase's Γ_ia, laid out as B_ia
    /// (`n_aux × v × a`), P_ij (`a × a`) and P_ab (`v × v`). `out` is, in
    /// order, ℓ (`v × o`), P⁰'s occupied block (`o × o`), P⁰_AO and
    /// `G(P⁰_AO)` (`n × n` each), Y^oo (`o × a`), Y^ov (`o × v`) and Y^vv
    /// (`v × v`); `work` Y^vo (`v × a`), Γ transposed (`n_aux × a × v`),
    /// Λ° (`n × a`) and Λᵛ (`n × v`), each column-major.
    ///
    /// # Errors
    /// `Unsupported`, naming `step`, for a dimension past a gemm's; the
    /// manager's ([`EriManager::lambda`], [`EriManager::build_jk`]), a
    /// gemm's or a copy's failure.
    ///
    /// # Panics
    /// If a span meets a tenant already carved from `scratch`: the layout
    /// is carved twice in one run.
    #[allow(
        clippy::too_many_arguments,
        reason = "the guard, the scratch, the manager, the orbitals, the density, the Lagrangian and its work arrays"
    )]
    pub fn run<C: DeviceSlice<f64>>(
        self,
        held: &mut Held<'_>,
        scratch: &Lease<'_>,
        step: &str,
        (manager, dims, basis): (&EriManager, &EriDims, &BasisSet),
        frozen: usize,
        (c, eps, c_device): (&[f64], &[f64], &C),
        (gamma, p_ij, p_ab): (&[f64], &[f64], &[f64]),
        out: [&mut [f64]; 7],
        work: [&mut [f64]; 4],
    ) -> Result<[usize; 2]> {
        let (n, o, q) = (self.n, self.o, dims.n_aux);
        let (a, v) = (o - frozen, n - o);
        let [lagrangian, p_occupied, out_p_ao, out_g_ao, y_oo, y_ov, y_vv] = out;
        let [y_vo, gamma_t, lambda_o, lambda_v] = work;

        // Γ with its indices exchanged, each (j, a) column where Λᵛ's pass
        // reads it.
        let stage = scope!("transpose");
        for i in 0..a {
            for b in 0..v {
                gamma_t[q * (i + a * b)..][..q].copy_from_slice(&gamma[q * (b + v * i)..][..q]);
            }
        }
        drop(stage);
        let mut widths = [0; 2];
        // Each call's Λ is on the host when it returns.
        let stage = scope!("lambda occupied");
        widths[0] = manager.lambda(
            dims,
            basis,
            held,
            ((None, gamma), a),
            (part(c_device, n * o, n * v), v),
            lambda_o,
        )?;
        drop(stage);
        let stage = scope!("lambda virtual");
        widths[1] = manager.lambda(
            dims,
            basis,
            held,
            ((None, gamma_t), v),
            (part(c_device, n * frozen, n * a), a),
            lambda_v,
        )?;
        drop(stage);

        // The four projections, from the SCF's host copy of C.
        let stage = scope!("projections");
        let (c_occ, c_vir) = c[..n * n].split_at(n * o);
        project(n, c_occ, lambda_o, y_oo);
        project(n, c_vir, lambda_o, y_vo);
        project(n, c_occ, lambda_v, y_ov);
        project(n, c_vir, lambda_v, y_vv);

        // P⁰'s occupied block: P_ij among the active orbitals and the
        // frozen-active block from Y^oo's frozen rows.
        p_occupied.fill(0.0);
        for j in 0..a {
            for i in 0..a {
                p_occupied[frozen + i + o * (frozen + j)] = p_ij[i + a * j];
            }
            for core in 0..frozen {
                let p = 2.0 * y_oo[core + o * j] / (eps[frozen + j] - eps[core]);
                p_occupied[core + o * (frozen + j)] = p;
                p_occupied[frozen + j + o * core] = p;
            }
        }

        drop(stage);

        // P⁰ in the MO basis, its two diagonal blocks, on its way up.
        let stage = scope!("separable");
        let mut staged = scratch.pinned(GPU0, self.h_p_mo);
        staged.fill(0.0);
        for p in 0..o {
            staged[n * p..n * p + o].copy_from_slice(&p_occupied[o * p..o * (p + 1)]);
        }
        for b in 0..v {
            staged[n * (o + b) + o..n * (o + b + 1)].copy_from_slice(&p_ab[v * b..v * (b + 1)]);
        }
        let (dn, d_occ, d_vir) = (dim(step, n)?, dim(step, o)?, dim(step, v)?);
        let mut p_mo = scratch.device(GPU0, self.p_mo);
        let mut half = scratch.device(GPU0, self.half);
        let mut p_ao = scratch.device(GPU0, self.p_ao);
        let mut g_ao = scratch.device(GPU0, self.g_ao);
        let mut g_vo = scratch.device(GPU0, self.g_vo);
        {
            let gpu = held.gpu(GPU0);
            drop(gpu.stream().upload(&mut p_mo, staged)?);
            // P⁰_AO = (C P⁰) Cᵀ.
            gpu.gemm(
                OP_N, OP_N, dn, dn, dn, 1.0, c_device, dn, &p_mo, dn, 0.0, &mut half, dn,
            )?;
            gpu.gemm(
                OP_N, OP_T, dn, dn, dn, 1.0, &half, dn, c_device, dn, 0.0, &mut p_ao, dn,
            )?;
        }
        // G(P⁰_AO) = J − ½ K: one pass, one dense density.
        manager.build_jk(
            dims,
            basis,
            held,
            (&[Density::Dense(part(&p_ao, 0, n * n))], false),
            &mut [JkSum {
                j: &[1.0],
                k: &[-0.5],
                into: part_mut(&mut g_ao, 0, n * n),
            }],
        )?;
        let gpu = held.gpu(GPU0);
        // C_virᵀ (G C_occ), `n_vir × n_occ`.
        gpu.gemm(
            OP_N,
            OP_N,
            dn,
            d_occ,
            dn,
            1.0,
            &g_ao,
            dn,
            &part(c_device, 0, n * o),
            dn,
            0.0,
            &mut part_mut(&mut half, 0, n * o),
            dn,
        )?;
        gpu.gemm(
            OP_T,
            OP_N,
            d_vir,
            d_occ,
            dn,
            1.0,
            &part(c_device, n * o, n * v),
            dn,
            &part(&half, 0, n * o),
            dn,
            0.0,
            &mut g_vo,
            d_vir,
        )?;
        let stream = gpu.stream();
        let read = stream
            .download(scratch.pinned(GPU0, self.h_p_ao), &p_ao)?
            .join(stream.download(scratch.pinned(GPU0, self.h_g_ao), &g_ao)?)?
            .join(stream.download(scratch.pinned(GPU0, self.h_g_vo), &g_vo)?)?;
        #[allow(
            clippy::disallowed_methods,
            reason = "the mp2_lagrangian step reads P⁰_AO, G and its virtual-occupied block on the host, to form ℓ and hold them for the response, after its last enqueue (docs/gpu_layer.md, \"The runtime\")"
        )]
        let ((h_p_ao, h_g_ao), h_g_vo) = read.sync()?;
        drop(stage);
        out_p_ao.copy_from_slice(&h_p_ao);
        out_g_ao.copy_from_slice(&h_g_ao);

        // ℓ: a frozen column has no Y^vo term.
        for i in 0..o {
            for b in 0..v {
                let three_index = if i < frozen {
                    0.0
                } else {
                    -2.0 * y_vo[b + v * (i - frozen)]
                };
                lagrangian[b + v * i] =
                    three_index + 2.0 * y_ov[i + o * b] - 2.0 * h_g_vo[b + v * i];
            }
        }
        Ok(widths)
    }
}
