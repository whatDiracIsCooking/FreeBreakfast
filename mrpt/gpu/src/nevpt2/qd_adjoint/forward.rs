//! Builds every pair's inputs of E\[W\] from `(h, B)` and the roots: the
//! shared arrays, each root's own RDMs and each ordered pair's transition
//! ones (the parent module's "The functional").

use std::ops::DerefMut;

use contracts::debug_requires;
use fb_ci::rdm::{Parity, rdm3, rdm3_scratch_len, trans_rdm3};
use fb_ci::strings::DeviceStringSet;
use fb_core::eq;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSliceMut, Part, PartMut, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::scope;
use fb_mcscf::cut;
use fb_recipes::einsum::{Block, permute};

use super::super::sc_adjoint::transition_len;
use super::adjoint::{
    BUILDS, Build, Built, Dims, Field, From, Holds, Shape, read, runs_forward, split, terms,
};
use super::dm3_traces::traces;
use super::reversal::{off_diagonal, reversed};
use super::sizes::{arrays_len, own_len, own_lens, streamed_lens};
#[cfg(doc)]
use super::uniform::uniform_f3s;
use crate::functional::Functional;
use crate::inputs::EnergyInputs;
use crate::integrals::{BMo, MoBlocks, tile_of};
use crate::intermediates::{einsum, quadratic};

/// `arrays` once [`builders`] has written them, and ε_SA on the host: the
/// shared arrays, each root's own RDMs and each ordered pair's transition
/// ones.
pub struct QdBuilt<'a> {
    pub(in crate::nevpt2) built: Built<'a>,
    pub(in crate::nevpt2) rdms: Part<'a, f64>,
    pub(in crate::nevpt2) roots: usize,
}

impl QdBuilt<'_> {
    /// The class walks' five blocks, [`Built::blocks`]'.
    #[must_use]
    pub fn blocks(&self) -> MoBlocks<Part<'_, f64>> {
        self.built.blocks()
    }

    /// ε_SA over every orbital, `n_mo`: the state-averaged Fock's diagonal
    /// at every core and virtual orbital, the frozen core's included, 0 on
    /// the active.
    #[must_use]
    pub fn epsilon(&self) -> &[f64] {
        self.built.epsilon()
    }

    /// Root `r`'s own run `k`: dm1, dm2, dm3, f3ca, f3ac.
    pub(super) fn own(&self, r: usize, k: usize) -> Part<'_, f64> {
        let lens = own_lens(self.built.shape.a);
        let at = r * own_len(self.built.shape.a) + lens[..k].iter().sum::<usize>();
        part(&self.rdms, at, lens[k])
    }

    /// The transition dm1, dm2 and dm3 of the pair (bra, ket), bra ≠ ket.
    pub(super) fn pair(&self, bra: usize, ket: usize) -> [Part<'_, f64>; 3] {
        let (a, n) = (self.built.shape.a, self.roots);
        let k = bra * (n - 1) + ket - usize::from(ket > bra);
        let at = n * own_len(a) + k * transition_len(a);
        [
            part(&self.rdms, at, a * a),
            part(&self.rdms, at + a * a, a.pow(4)),
            part(&self.rdms, at + a * a + a.pow(4), a.pow(6)),
        ]
    }

    /// The walk's inputs, n × n row-major (the module's "The functional"):
    /// entry `(I, I)` root I's own RDMs, entry `(I, J)` the transition
    /// ⟨I|…|J⟩'s dm1, dm2 and dm3 beside the shared f3s, zeroed, which no
    /// transition entry reads; every entry over the shared fields and
    /// ε_SA, as `sc_effective_hamiltonian` and `pc_effective_hamiltonian`
    /// take them.
    #[must_use]
    pub fn pairs(&self) -> Vec<EnergyInputs<'_>> {
        let n = self.roots;
        let base = self.built.inputs();
        (0..n * n)
            .map(|k| {
                let (i, j) = (k / n, k % n);
                if i == j {
                    EnergyInputs {
                        dm1: self.own(i, 0),
                        dm2: self.own(i, 1),
                        dm3: self.own(i, 2),
                        f3ca: self.own(i, 3),
                        f3ac: self.own(i, 4),
                        ..base
                    }
                } else {
                    let [dm1, dm2, dm3] = self.pair(i, j);
                    EnergyInputs {
                        dm1,
                        dm2,
                        dm3,
                        ..base
                    }
                }
            })
            .collect()
    }

    /// [`Self::pairs`] under the uniform perturber space (the module's
    /// "The uniform perturber space"): each transition entry's f3ca and
    /// f3ac its pair's, from `f3s` as [`uniform_f3s`] writes them.
    #[must_use]
    pub fn uniform_pairs<'s>(&'s self, f3s: &'s impl DeviceSlice<f64>) -> Vec<EnergyInputs<'s>> {
        let (n, a6) = (self.roots, self.built.shape.a.pow(6));
        let mut pairs = self.pairs();
        for (p, (bra, ket)) in off_diagonal(n).enumerate() {
            let entry = &mut pairs[bra * n + ket];
            entry.f3ca = part(f3s, 2 * p * a6, a6);
            entry.f3ac = part(f3s, (2 * p + 1) * a6, a6);
        }
        pairs
    }
}

/// One build of the table forward over `runs`, from `h_mo`: its output
/// written from its block of h or zeroed, then each term added
/// ([`super::adjoint`], "The builders", step 4).
fn build_forward(
    gpu: &GpuResources,
    s: &Shape,
    build: &'static Build,
    runs: &mut [PartMut<'_, f64>],
    h_mo: Part<'_, f64>,
    per_electron: f64,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let m = s.m();
    let out_dims = s.dims(build.out);
    let (out, others) = split(runs, build.out);
    match build.from {
        From::Zero => gpu.stream().zero(out)?,
        From::H(rows, cols) => {
            let ((r0, nr), (k0, nk)) = (s.space(rows), s.space(cols));
            let from = Block::of(&[m, m], &[r0, k0], &[nr, nk]);
            permute(
                gpu,
                1.0,
                (&h_mo, &from),
                0.0,
                (out, &Block::whole(&[nr, nk])),
            )?;
        }
        From::Diagonal(space) => {
            let (p0, n) = s.space(space);
            let from = Block::of(&[m, m + 1], &[p0, 0], &[n, 1]);
            permute(gpu, 1.0, (&h_mo, &from), 0.0, (out, &Block::whole(&[n, 1])))?;
        }
    }
    for t in terms(build, s.held) {
        let dims: Vec<Dims> = t.ops.iter().map(|&o| s.dims(o)).collect();
        let operands: Vec<(Part<'_, f64>, &[usize])> = t
            .ops
            .iter()
            .zip(&dims)
            .map(|(&o, d)| (others.get(o), d.s()))
            .collect();
        let scale = match t.per_electron {
            true => t.scale * per_electron,
            false => t.scale,
        };
        if t.batched {
            let delta = others.get(Field::DeltaA);
            quadratic(gpu, t.spec, &operands, delta, scale, out, scratch)?;
        } else {
            let delta = t.delta.map(|d| others.get(d));
            einsum(
                gpu,
                t.spec,
                &operands,
                delta,
                scale,
                (out, out_dims.s()),
                scratch,
            )?;
        }
    }
    Ok(())
}

/// Builds every pair's inputs of E\[W\] over `weights.len()` roots from
/// `h_mo`, `b_mo` and the unit CI vectors `vectors` into `arrays`, on
/// `gpu`'s stream (the module's "The functional").
///
/// `h_mo` is `Cᵀ h C`, `n_mo²` row-major; `b_mo` is B over every orbital,
/// [`BMo`], whole on gpu0 or on its host end; `vectors` are over `alpha`
/// and `beta` in the full layout, root r at `[r n_det, (r + 1) n_det)`, each
/// of the swap `parity` its caller declares (`rdm3`'s and `trans_rdm3`'s,
/// `fb_ci::rdm::Parity`). `arrays` takes its first [`arrays_len`] doubles,
/// with `scratch` of
/// [`Functional::builders_scratch`]'s doubles and a host end of its pinned
/// ones. γ_SA is `Σ_r weights[r] γ_r`. It waits on the stream for ε_SA,
/// which it returns on the host with views of the arrays.
///
/// # Errors
/// `InvalidConfig`, before anything is enqueued, for no weights, `vectors`
/// not one vector a weight or `arrays` under [`arrays_len`]'s;
/// [`super::adjoint::builders`]', `rdm3`'s, `trans_rdm3`'s, and an
/// einsum's, a permute's or a copy's failure.
///
/// # Panics
/// [`super::adjoint::builders`]'.
#[debug_requires(eq!(h_mo.len(), f.n_mo() * f.n_mo()), "h_mo is n_mo²")]
#[debug_requires(
    eq!(Into::<BMo<'_>>::into(b_mo).len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "b_mo is n_mo² n_aux"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn builders<'a, 'b, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    (h_mo, b_mo): (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    arrays: &'a mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<QdBuilt<'a>> {
    let at = Inputs {
        gpu,
        f,
        weights,
        h_mo,
        strings,
        vectors,
        parity,
    };
    build(&at, false, b_mo.into(), arrays, host, scratch)
}

/// Runs [`builders`] with B_cv, B_vc and B_cc never on gpu0
/// (`docs/nevpt2_gradient.md`, "What it holds"), as
/// [`super::adjoint::builders_streamed`] is [`super::adjoint::builders`].
///
/// `b_mo` is B over every orbital on the host, `[p][q][Q]`, the shared
/// arrays are [`super::adjoint::builders_streamed`]' over no state (the
/// module's "The functional"), and `arrays` holds [`streamed_lens`]' first
/// count. γ_SA's rebuild of g and ε adds ε's terms over B_cc and B_cv
/// again a run of the whole core's rows at a time, the runs
/// [`super::adjoint::builders_streamed`] took. [`QdBuilt::blocks`]' B_cv
/// and B_vc are empty: a walk reads them streamed from B's host end
/// ([`qd_adjoint_streamed`]). `scratch` and the host end hold
/// [`Functional::streamed_scratch`]'s doubles.
///
/// # Errors
/// [`builders`]', [`super::adjoint::builders_streamed`]' in place of
/// [`super::adjoint::builders`]', and `arrays` against [`streamed_lens`]'.
///
/// # Panics
/// [`builders`]'.
#[debug_requires(eq!(h_mo.len(), f.n_mo() * f.n_mo()), "h_mo is n_mo²")]
#[debug_requires(
    eq!(b_mo.len(), f.n_mo() * f.n_mo() * f.counts.aux),
    "b_mo is n_mo² n_aux"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
#[track_caller]
pub fn builders_streamed<'a, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    f: &Functional,
    weights: &[f64],
    (h_mo, b_mo): (Part<'_, f64>, &[f64]),
    strings: (&DeviceStringSet, &DeviceStringSet),
    (vectors, parity): (&impl DeviceSlice<f64>, Parity),
    arrays: &'a mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<QdBuilt<'a>> {
    let at = Inputs {
        gpu,
        f,
        weights,
        h_mo,
        strings,
        vectors,
        parity,
    };
    build(&at, true, BMo::Host(b_mo), arrays, host, scratch)
}

/// What a QD build and its reverse read of the problem: the functional,
/// the weights, h and the roots' vectors.
pub(super) struct Inputs<'r, 'd, V> {
    pub(super) gpu: &'r GpuResources,
    pub(super) f: &'r Functional,
    pub(super) weights: &'r [f64],
    /// `Cᵀ h C`, `n_mo²` row-major.
    pub(super) h_mo: Part<'r, f64>,
    pub(super) strings: (&'r DeviceStringSet<'d>, &'r DeviceStringSet<'d>),
    /// The roots' unit CI vectors, root r at `[r n_det, (r + 1) n_det)`.
    pub(super) vectors: &'r V,
    /// The roots' swap parity.
    pub(super) parity: Parity,
}

impl<V: DeviceSlice<f64>> Inputs<'_, '_, V> {
    /// The determinants a root's vector holds.
    pub(super) fn n_det(&self) -> usize {
        self.strings.0.strings().len() * self.strings.1.strings().len()
    }

    /// Root `r`'s vector.
    fn vector(&self, r: usize) -> Part<'_, f64> {
        let n_det = self.n_det();
        part(self.vectors, r * n_det, n_det)
    }

    /// The traces' factor, one over the electrons.
    fn per_electron(&self) -> f64 {
        1.0 / self.f.electrons as f64
    }

    /// Each root's own RDMs into `rest`, a root's block after another:
    /// dm3 and its two f3s by `rdm3` over `eri`, then dm1 and dm2 by the
    /// traces.
    fn own_rdms(
        &self,
        a: usize,
        eri: Part<'_, f64>,
        delta: Part<'_, f64>,
        rest: &mut impl DeviceSliceMut<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let Inputs { gpu, f, parity, .. } = *self;
        let (n, n_det) = (self.weights.len(), self.n_det());
        let (n2, n6) = (a * a, a.pow(6));
        let own = own_len(a);
        let own_scope = scope!("own rdms");
        for r in 0..n {
            let mut block = part_mut(rest, r * own, own);
            let (mut dm12, mut rdms) = split_at_mut(&mut block, n2 + a.pow(4));
            let (mut dm3, mut f3) = split_at_mut(&mut rdms, n6);
            let (mut f3ca, mut f3ac) = split_at_mut(&mut f3, n6);
            rdm3(
                gpu,
                self.strings,
                (&self.vector(r), parity),
                &eri,
                &mut dm3,
                &mut f3ca,
                &mut f3ac,
                &mut tile_of(f.tile_bytes, scratch, n_det, |w| {
                    rdm3_scratch_len(a, n_det, w, parity)
                }),
            )?;
            traces(
                gpu,
                (a, self.per_electron()),
                delta,
                part(&dm3, 0, n6),
                &mut dm12,
                scratch,
            )?;
        }
        own_scope.end([gpu.stream()])
    }

    /// Each ordered pair's transition RDMs into `rest`, after the roots'
    /// own: a pair (J, I) with J > I its (I, J)'s dm3 reversed where the
    /// scratch holds the reversal's a⁶, else built; the traces of either.
    fn transition_rdms(
        &self,
        a: usize,
        delta: Part<'_, f64>,
        rest: &mut impl DeviceSliceMut<f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let Inputs { gpu, f, parity, .. } = *self;
        let (n, n_det) = (self.weights.len(), self.n_det());
        let (n2, n6) = (a * a, a.pow(6));
        let own = own_len(a);
        let pairs_scope = scope!("transition rdms");
        let pair = transition_len(a);
        for (k, (bra, ket)) in off_diagonal(n).enumerate() {
            let (before, mut from_k) = split_at_mut(rest, n * own + k * pair);
            let mut block = part_mut(&mut from_k, 0, pair);
            let (mut dm12, mut dm3) = split_at_mut(&mut block, n2 + a.pow(4));
            if bra > ket && scratch.len() >= n6 {
                let mirror = n * own + (ket * (n - 1) + bra - 1) * pair + n2 + a.pow(4);
                let from = part(&before, mirror, n6);
                let mut tmp = part_mut(scratch, 0, n6);
                let mut dm3 = part_mut(&mut dm3, 0, n6);
                reversed(gpu, a, &from, &mut tmp, &mut dm3)?;
            } else {
                let (mut dm1, mut dm2) = split_at_mut(&mut dm12, n2);
                trans_rdm3(
                    gpu,
                    self.strings,
                    (&self.vector(bra), &self.vector(ket)),
                    (parity, parity),
                    (&mut dm1, &mut dm2, &mut dm3),
                    &mut tile_of(f.tile_bytes, scratch, n_det, |w| {
                        rdm3_scratch_len(a, n_det, w, parity)
                    }),
                )?;
            }
            traces(
                gpu,
                (a, self.per_electron()),
                delta,
                part(&dm3, 0, n6),
                &mut dm12,
                scratch,
            )?;
        }
        pairs_scope.end([gpu.stream()])
    }

    /// γ_SA into `shared`'s dm1 from the roots' own in `rest`, and g and ε
    /// built again over it; streamed (`b_host`), ε's terms over B_cc and
    /// B_cv again, by the core's runs.
    fn state_average<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
        &self,
        s: &Shape,
        b_host: Option<&[f64]>,
        shared: &mut impl DeviceSliceMut<f64>,
        rest: &impl DeviceSlice<f64>,
        host: &mut Option<H>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let Inputs {
            gpu, weights, h_mo, ..
        } = *self;
        let a = s.a;
        let (n2, own) = (a * a, own_len(a));
        let per_electron = self.per_electron();
        let lens = s.lens();
        let shared_len: usize = lens.iter().sum();
        cut(
            part_mut(shared, 0, shared_len),
            &lens,
            Vec::new(),
            |runs: &mut [PartMut<'_, f64>]| -> Status {
                let square = Block::whole(&[a, a]);
                {
                    let gamma = &mut runs[Field::Dm1 as usize];
                    gpu.stream().zero(gamma)?;
                    for (r, &w) in weights.iter().enumerate() {
                        let dm1 = part(rest, r * own, n2);
                        permute(gpu, w, (&dm1, &square), 1.0, (gamma, &square))?;
                    }
                }
                for build in BUILDS
                    .iter()
                    .filter(|b| matches!(b.out, Field::G | Field::EpsC | Field::EpsV))
                {
                    build_forward(gpu, s, build, runs, h_mo, per_electron, scratch)?;
                }
                // Streamed, ε's terms over B_cc and B_cv again, by the
                // core's runs.
                if let Some(b) = b_host {
                    let eps = [Field::EpsC, Field::EpsV];
                    runs_forward(gpu, s, (b, Some(&eps[..])), runs, host, scratch)?;
                }
                Ok(())
            },
        )
    }
}

/// [`builders`]' and [`builders_streamed`]' body, the streamed layout
/// with `streamed`.
#[track_caller]
pub(super) fn build<'a, H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    at: &Inputs<'_, '_, impl DeviceSlice<f64>>,
    streamed: bool,
    b_mo: BMo<'_>,
    arrays: &'a mut impl DeviceSliceMut<f64>,
    host: &mut Option<H>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Result<QdBuilt<'a>> {
    let Inputs {
        gpu,
        f,
        weights,
        h_mo,
        strings,
        vectors,
        parity,
    } = *at;
    let n = weights.len();
    let n_det = at.n_det();
    let (len, _) = match streamed {
        true => streamed_lens(f, n),
        false => arrays_len(f, n),
    };
    if n == 0 || vectors.len() != n * n_det || arrays.len() < len {
        return Err(Error::config(format!(
            "nevpt2 QD builders: {n} roots take a vector of {n_det} determinants each and {len} \
             doubles of arrays, and are given {} and {} doubles",
            vectors.len(),
            arrays.len()
        )));
    }
    let b_host = match (streamed, b_mo) {
        (false, _) => None,
        (true, BMo::Host(b)) => Some(b),
        (true, BMo::Device(_)) => {
            return Err(Error::config(
                "nevpt2 QD streamed builders: B is whole on gpu0, not on its host end",
            ));
        }
    };
    let s = match streamed {
        true => Shape::of(f).holding(Holds::Streamed),
        false => Shape::of(f),
    };
    let a = s.a;
    let shared_len: usize = s.lens().iter().sum();
    {
        let (mut shared, mut rest) = split_at_mut(arrays, shared_len);
        // The shared arrays with no state's RDMs: each root's own are
        // built below, and γ_SA's g and ε after them.
        let shared_scope = scope!("shared builders");
        let need = match streamed {
            true => f.streamed_scratch(1, parity)?,
            false => f.builders_scratch(1)?,
        };
        super::adjoint::build(
            gpu,
            (f, s, need),
            (h_mo, b_mo),
            strings,
            None::<(&Part<'_, f64>, Parity)>,
            &mut shared,
            host,
            scratch,
        )
        .map(drop)?;
        {
            let get = |field: Field| {
                let (at, l) = s.run(field);
                part(&shared, at, l)
            };
            let (eri, delta) = (get(Field::Eri), get(Field::DeltaA));
            shared_scope.end([gpu.stream()])?;
            at.own_rdms(a, eri, delta, &mut rest, scratch)?;
            at.transition_rdms(a, delta, &mut rest, scratch)?;
        }
        at.state_average(&s, b_host, &mut shared, &rest, host, scratch)?;
    }

    // ε_SA down to the host.
    let arrays: &'a _ = arrays;
    let view = part(arrays, 0, shared_len);
    let (at_c, len_c) = s.run(Field::EpsC);
    let (at_v, len_v) = s.run(Field::EpsV);
    let core = read(gpu, host, &part(&view, at_c, len_c))?;
    let virt = read(gpu, host, &part(&view, at_v, len_v))?;
    let active = std::iter::repeat_n(0.0, a);
    let epsilon = core.into_iter().chain(active).chain(virt).collect();
    Ok(view_of(s, n, arrays, len, epsilon))
}

/// The [`QdBuilt`] views of `arrays` as a QD forward's build left them
/// over `n` roots, streamed ([`builders_streamed`]') or resident
/// ([`builders`]'), with that build's ε_SA `epsilon`: what a later reader
/// of the same build takes in place of building again.
///
/// # Errors
/// `InvalidConfig` for `arrays` under the build's length or `epsilon` not
/// `n_mo`.
pub(in crate::nevpt2) fn held<'a>(
    f: &Functional,
    streamed: bool,
    n: usize,
    arrays: &'a impl DeviceSlice<f64>,
    epsilon: Vec<f64>,
) -> Result<QdBuilt<'a>> {
    let (s, (len, _)) = match streamed {
        true => (Shape::of(f).holding(Holds::Streamed), streamed_lens(f, n)),
        false => (Shape::of(f), arrays_len(f, n)),
    };
    if arrays.len() < len || epsilon.len() != f.n_mo() {
        return Err(Error::config(format!(
            "nevpt2 QD adjoint: the forward's arrays are {} doubles and its ε {}, for the {len} \
             and {} {n} roots take",
            arrays.len(),
            epsilon.len(),
            f.n_mo()
        )));
    }
    Ok(view_of(s, n, arrays, len, epsilon))
}

/// The [`QdBuilt`] views of `arrays` as [`build`] leaves them over `n`
/// roots in the layout `s`, its first `len` doubles, with its ε_SA.
fn view_of(
    s: Shape,
    n: usize,
    arrays: &impl DeviceSlice<f64>,
    len: usize,
    epsilon: Vec<f64>,
) -> QdBuilt<'_> {
    let shared_len: usize = s.lens().iter().sum();
    QdBuilt {
        built: Built {
            shape: s,
            arrays: part(arrays, 0, shared_len),
            epsilon,
        },
        rdms: part(arrays, shared_len, len - shared_len),
        roots: n,
    }
}
