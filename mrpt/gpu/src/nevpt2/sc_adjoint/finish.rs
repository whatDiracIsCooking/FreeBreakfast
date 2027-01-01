//! Runs a class's finish backwards on the host from its seed, and puts
//! Sijrs's denominator bars onto the orbital energies.

use std::ops::DerefMut;

use fb_core::error_handling::{Result, Status};
use fb_core_gpu::device::{
    GpuResources, HostSliceMut, OP_N, OP_T, Part, PartMut, part, part_mut, split_at_mut,
};
use fb_core_gpu::turn_read;

#[cfg(doc)]
use super::classes::{fixed, fixed_into};
use super::sc::{NUMERICAL_ZERO, one_function};
use crate::class::Class;
use crate::inputs::EnergyInputs;
use crate::integrals::Counts;
use crate::intermediates::adjoint::dispatch;

/// What a class's finish backwards is seeded with.
#[derive(Clone, Copy)]
pub(in crate::nevpt2) enum Seed<'s> {
    /// The state's own entry: its energy's bars at `weight`, and `a` the
    /// bar on each perturber's denominator D = Δ + H / N (or Δ + η), in
    /// the amplitudes' order, that the couplings with this ket put there
    /// (empty: none).
    Own { weight: f64, a: &'s [f64] },
    /// A transition entry: the bar on each perturber's packed norm, in
    /// the amplitudes' order.
    Transition(&'s [f64]),
    /// The finish at multipliers the caller gives, in the amplitudes'
    /// order (`cpp-final`'s `fixed_adjoint`): `p` on each perturber's N,
    /// `q` on its H and `r` on its Δ, a short slice zero past its end; and
    /// a one-function class's bars on its blocks through η, `a Y` on X and
    /// `a X + b Y` on Y (the state's own entry's are `a = η̄ / S` and `b =
    /// −2η a`). Nothing is recomputed from the tables, so at fixed
    /// multipliers the bars are polynomials in the inputs. `one` holds
    /// whether the class is one function, a line's rungs' at the point's
    /// ([`takes_one_function`]), whatever they make of dm1's trace; none
    /// asks the inputs.
    Fixed {
        p: &'s [f64],
        q: &'s [f64],
        r: &'s [f64],
        eta: (f64, f64),
        one: Option<bool>,
    },
}

/// Whether `class` is one function at `inputs`: the forward's test on
/// dm1's trace, two active electrons for Srs and two active holes for Sij
/// ([`super::sc`], "The walk"). No other class reads it.
#[track_caller]
#[expect(
    clippy::float_cmp,
    reason = "a rounded count is a whole number, compared exactly"
)]
pub(in crate::nevpt2) fn takes_one_function<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    inputs: &EnergyInputs<'_>,
    host: &mut Option<H>,
) -> Result<bool> {
    if one_function(class).is_none() {
        return Ok(false);
    }
    let n = counts.act;
    let end = fb_mcscf::home(host, "nevpt2 SC reverse's");
    let end = turn_read!(gpu.stream().download(end, &inputs.dm1)?)?;
    let electrons: f64 = (0..n).map(|p| end[p * n + p]).sum();
    *host = Some(end);
    let one = if class == Class::Srs {
        electrons
    } else {
        2.0 * n as f64 - electrons
    };
    Ok(one.round() == 2.0)
}

/// What a class's finish read at fixed multipliers, perturber by
/// perturber in the amplitudes' order: its packed N, H and Δ, and a
/// one-function class's ⟨X, Y⟩ and ⟨Y, Y⟩ (none for any other class).
/// Its rows are `B`'s: a `Vec` by default, [`fixed`]'s, or a caller's
/// rows, what [`fixed_into`] writes.
#[derive(Default)]
pub(in crate::nevpt2) struct Report<B = Vec<f64>> {
    pub(in crate::nevpt2) norm: B,
    pub(in crate::nevpt2) h: B,
    pub(in crate::nevpt2) delta: B,
    pub(in crate::nevpt2) eta: Option<(f64, f64)>,
}

/// One state's own energy, its bars at weight one: SC's reverse.
pub(super) const OWN: Seed<'static> = Seed::Own {
    weight: 1.0,
    a: &[],
};

/// The finish backwards' sums over a class's reads.
pub(super) struct Finish<'s, 'o> {
    pub(super) seed: Seed<'s>,
    /// The perturbers finished so far, in the amplitudes' order.
    at: usize,
    pub(super) sums: (f64, f64),
    /// Each perturber's amplitude, or a transition entry's packed norm,
    /// written where given: the class's perturbers long, or empty.
    amplitudes: &'o mut [f64],
    pub(super) core_bar: Vec<f64>,
    pub(super) virt_bar: Vec<f64>,
    /// A one-function class's η, and the bar summed onto it.
    pub(super) eta: Option<f64>,
    pub(super) eta_bar: f64,
    /// What a fixed seed's finish read, each perturber's N, H and Δ,
    /// written where given: the class's perturbers long, or empty.
    read: [&'o mut [f64]; 3],
    /// A one-function class's ⟨X, Y⟩ and ⟨Y, Y⟩.
    pub(super) read_eta: Option<(f64, f64)>,
}

impl<'s, 'o> Finish<'s, 'o> {
    #[expect(
        clippy::disallowed_macros,
        reason = "the orbital energies' bars, a double an orbital"
    )]
    pub(super) fn new(
        counts: &Counts,
        seed: Seed<'s>,
        amplitudes: &'o mut [f64],
        read: [&'o mut [f64]; 3],
    ) -> Self {
        Finish {
            seed,
            at: 0,
            sums: (0.0, 0.0),
            amplitudes,
            core_bar: vec![0.0; counts.core],
            virt_bar: vec![0.0; counts.virt],
            eta: None,
            eta_bar: 0.0,
            read,
            read_eta: None,
        }
    }

    /// One read's perturbers, packed as the forward's finish packs them
    /// (Sijr over `(r, j ≤ i)`, Srsi over `(r ≤ s, i)`, the pair's two
    /// entries each at its scale, Srs over `(r, s)` and Sij over `(i,
    /// j)`), over the batch `[b0, b1)`: their sums and amplitudes, and the
    /// multipliers `p` on the norm table and `q` on H's, and the orbital
    /// energies' bars (the module's "The walk backwards"). Of a transition
    /// entry, each packed norm in place of its amplitude and its seed's bar
    /// onto `p`, and nothing else.
    pub(super) fn walk(
        &mut self,
        class: Class,
        inputs: &EnergyInputs<'_>,
        b0: usize,
        b1: usize,
        tables: Tables<'_>,
    ) {
        let (nc, nv) = (inputs.e_core.len(), inputs.e_virt.len());
        let (ec, ev) = (inputs.e_core, inputs.e_virt);
        let half = |same: bool| if same { 0.5 } else { 1.0 };
        let mut walking = Walking {
            finish: self,
            tables,
        };
        // (the two entries, the scale, Δ, its virtuals, its core).
        let mut each = |a: usize, b: usize, s: f64, d: f64, virt: &[usize], core: &[usize]| {
            walking.perturber(a, b, s, d, virt, core);
        };
        match class {
            Class::Sijr => {
                let at = |r: usize, j: usize, i: usize| (r * nc + j) * nc + i;
                for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                    for (j, &e_j) in ec.iter().enumerate() {
                        for (i, &e_i) in ec.iter().enumerate().skip(j) {
                            let d = e_r - e_j - e_i;
                            each(
                                at(r, j, i),
                                at(r, i, j),
                                half(i == j),
                                d,
                                &[b0 + r],
                                &[j, i],
                            );
                        }
                    }
                }
            }
            Class::Srsi => {
                let at = |r: usize, s: usize, i: usize| (r * nv + s) * nc + i;
                for (r, &e_r) in ev.iter().enumerate() {
                    for (s, &e_s) in ev.iter().enumerate().skip(r) {
                        for (i, &e_i) in ec.iter().enumerate() {
                            let d = e_r + e_s - e_i;
                            each(at(r, s, i), at(s, r, i), half(r == s), d, &[r, s], &[i]);
                        }
                    }
                }
            }
            Class::Srs => {
                for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                    for (s, &e_s) in ev.iter().enumerate() {
                        let k = r * nv + s;
                        each(k, k, 0.5, e_r + e_s, &[b0 + r, s], &[]);
                    }
                }
            }
            Class::Sij => {
                for (i, &e_i) in ec[b0..b1].iter().enumerate() {
                    for (j, &e_j) in ec.iter().enumerate() {
                        let k = i * nc + j;
                        each(k, k, 0.5, -(e_i + e_j), &[], &[b0 + i, j]);
                    }
                }
            }
            Class::Sr => {
                for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                    each(r, r, 0.5, e_r, &[b0 + r], &[]);
                }
            }
            Class::Si => {
                for (i, &e_i) in ec[b0..b1].iter().enumerate() {
                    each(i, i, 0.5, -e_i, &[], &[b0 + i]);
                }
            }
            Class::Sir => {
                let nb = b1 - b0;
                for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                    for (i, &e_i) in ec.iter().enumerate() {
                        each(i * nb + r, i * nb + r, 0.5, e_r - e_i, &[b0 + r], &[i]);
                    }
                }
            }
            Class::Sijrs => {}
        }
    }
}

/// One read's norm and H tables, and the multipliers `p` on the norm's
/// and `q` on H's that its finish backwards adds onto.
pub(super) struct Tables<'t> {
    pub(super) norm: &'t [f64],
    pub(super) h: &'t [f64],
    pub(super) p: &'t mut [f64],
    pub(super) q: &'t mut [f64],
}

/// A finish at one read's tables.
struct Walking<'f, 's, 'o, 't> {
    finish: &'f mut Finish<'s, 'o>,
    tables: Tables<'t>,
}

impl Walking<'_, '_, '_, '_> {
    /// One perturber backwards: its tables' two entries `a` and `b` at the
    /// scale `s`, its Δ `d`, and the virtuals and the core orbitals Δ
    /// reads; what [`Finish::walk`] sums, perturber by perturber.
    fn perturber(&mut self, a: usize, b: usize, s: f64, d: f64, virt: &[usize], core: &[usize]) {
        let n_k = s * (self.tables.norm[a] + self.tables.norm[b]);
        self.finish.sums.0 += n_k;
        let k = self.finish.at;
        self.finish.at += 1;
        // What it read, for fixed multipliers' caller alone.
        if matches!(self.finish.seed, Seed::Fixed { .. }) {
            let [norm_at, h_at, delta_at] = &mut self.finish.read;
            for (to, v) in [
                (norm_at.get_mut(k), n_k),
                (h_at.get_mut(k), s * (self.tables.h[a] + self.tables.h[b])),
                (delta_at.get_mut(k), d),
            ] {
                if let Some(to) = to {
                    *to = v;
                }
            }
        }
        let (w, share) = match self.finish.seed {
            Seed::Own { weight, a } => (weight, a.get(k).copied().unwrap_or(0.0)),
            Seed::Fixed {
                p: pk,
                q: qk,
                r: rk,
                ..
            } => {
                let at = |m: &[f64]| m.get(k).copied().unwrap_or(0.0);
                for at_ in [a, b] {
                    self.tables.p[at_] += s * at(pk);
                    self.tables.q[at_] += s * at(qk);
                }
                for &v in virt {
                    self.finish.virt_bar[v] += at(rk);
                }
                for &i in core {
                    self.finish.core_bar[i] -= at(rk);
                }
                return;
            }
            Seed::Transition(bar) => {
                if let Some(to) = self.finish.amplitudes.get_mut(k) {
                    *to = n_k;
                }
                // A ket short of a perturber is refused by the caller.
                let bar = bar.get(k).copied().unwrap_or(0.0);
                for at in [a, b] {
                    self.tables.p[at] += s * bar;
                }
                return;
            }
        };
        // Park Eqs. 36–38 at `w`, and the couplings' share through D:
        // −share H / N² on N, share / N on H, share on Δ (and on η).
        let (c, dn, dh, dd) = match self.finish.eta {
            Some(eta) => {
                let c = -1.0 / (d + eta);
                let dd = w * n_k * c * c + share;
                self.finish.eta_bar += dd;
                (c, w * c, 0.0, dd)
            }
            None if n_k.abs() > NUMERICAL_ZERO => {
                let h_k = s * (self.tables.h[a] + self.tables.h[b]);
                let t = -1.0 / (d + h_k / n_k);
                (
                    t,
                    w * (2.0 * t + d * t * t) - share * h_k / (n_k * n_k),
                    w * (t * t) + share / n_k,
                    w * (n_k * t * t) + share,
                )
            }
            None => {
                if let Some(to) = self.finish.amplitudes.get_mut(k) {
                    *to = 0.0;
                }
                return;
            }
        };
        self.finish.sums.1 += n_k * c;
        if let Some(to) = self.finish.amplitudes.get_mut(k) {
            *to = c;
        }
        for at in [a, b] {
            self.tables.p[at] += s * dn;
            self.tables.q[at] += s * dh;
        }
        for &v in virt {
            self.finish.virt_bar[v] += dd;
        }
        for &i in core {
            self.finish.core_bar[i] -= dd;
        }
    }
}

/// `p`, one slab's share of ∂E/∂D laid `[j][i][a][b]` over the core batch
/// `b0..b0 + nb`, summed onto the orbital energies' bars `e_bar` (core,
/// then virtual) through the slab's partial sums `sums` by gemms against
/// `one`, at least `n_core × nb × n_virt` ones: `+` onto ε_a and ε_b, `−`
/// onto ε_i and ε_j.
#[track_caller]
pub(in crate::nevpt2) fn onto_energies(
    gpu: &GpuResources,
    (nc, nv): (usize, usize),
    (b0, nb): (usize, usize),
    p: &Part<'_, f64>,
    one: &Part<'_, f64>,
    (sum_b, sum_ab): (&mut PartMut<'_, f64>, &mut PartMut<'_, f64>),
    e_bar: &mut PartMut<'_, f64>,
) -> Status {
    let (nc32, nb32, nv32) = (
        dispatch("n_core", nc)?,
        dispatch("a batch", nb)?,
        dispatch("n_virt", nv)?,
    );
    let (cbv, cb) = (
        dispatch("a run", nc * nb * nv)?,
        dispatch("a run", nc * nb)?,
    );
    let (mut core_bar, mut virt_bar) = split_at_mut(e_bar, nc);
    // ε_b += Σ_{j,i,a} P.
    gpu.gemm(
        OP_N,
        OP_N,
        nv32,
        1,
        cbv,
        1.0,
        p,
        nv32,
        one,
        cbv,
        1.0,
        &mut virt_bar,
        nv32,
    )?;
    // S[j, i, a] = Σ_b P; ε_a += Σ_{j,i} S.
    let mut sb = part_mut(sum_b, 0, nc * nb * nv);
    gpu.gemm(
        OP_T, OP_N, cbv, 1, nv32, 1.0, p, nv32, one, nv32, 0.0, &mut sb, cbv,
    )?;
    let sb = part(&sb, 0, nc * nb * nv);
    gpu.gemm(
        OP_N,
        OP_N,
        nv32,
        1,
        cb,
        1.0,
        &sb,
        nv32,
        one,
        cb,
        1.0,
        &mut virt_bar,
        nv32,
    )?;
    // U[j, i] = Σ_a S; ε_i −= Σ_j U, ε_j −= Σ_i U.
    let mut u = part_mut(sum_ab, 0, nc * nb);
    gpu.gemm(
        OP_T, OP_N, cb, 1, nv32, 1.0, &sb, nv32, one, nv32, 0.0, &mut u, cb,
    )?;
    let u = part(&u, 0, nc * nb);
    let mut ci = part_mut(&mut core_bar, b0, nb);
    gpu.gemm(
        OP_N, OP_N, nb32, 1, nc32, -1.0, &u, nb32, one, nc32, 1.0, &mut ci, nb32,
    )?;
    gpu.gemm(
        OP_T,
        OP_N,
        nc32,
        1,
        nb32,
        -1.0,
        &u,
        nb32,
        one,
        nb32,
        1.0,
        &mut core_bar,
        nc32,
    )?;
    Ok(())
}
