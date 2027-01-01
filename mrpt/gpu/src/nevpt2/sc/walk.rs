//! Walks one class over its batches on gpu0: its intermediates, each batch's
//! slabs and tables, Sijrs's fold and a one-function class's η.

use std::ops::{DerefMut, Range};

use Intermediate as I;
use Src::{Dm1, Dm2, Dm3, H1eV, Made, Slab};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, HostSlice, HostSliceMut, OP_N, Part, part, part_mut,
    split_at_mut,
};
use fb_core_gpu::turn_read;
use fb_recipes::divide_t1;
use fb_recipes::einsum::{Block, permute};

use super::finish::{Tables, Tally, finish, sijrs_nearest};
use super::plan::{fit, plan};
use super::tables::{
    Src, Term, builds, extent, h_terms, h1e_v_dims, norm_builds, norm_terms, one_function,
    perturbers, reads_state, slab_dims, slabs, table_count, walked, whole_count,
};
use super::{ClassEnergy, NUMERICAL_ZERO};
use crate::class::{Batch, Class};
use crate::inputs::EnergyInputs;
use crate::integrals::{BlockSource, Counts, ExtBlock, slab};
use crate::intermediates::{Intermediate, make, quadratic};

/// [`class_energy`]'s body, of the state's own entry (`own`) or of a
/// transition's, whose amplitudes are its packed norms, written into the
/// caller's `into` when given and else into its own; beside it the
/// smallest of the denominators it forms ([`class_energies_nearest`]),
/// infinite of a transition's.
#[expect(
    clippy::disallowed_macros,
    reason = "the amplitudes the caller did not give a home, a double a perturber"
)]
#[track_caller]
pub(super) fn walk<H: HostSliceMut<f64> + DerefMut<Target = [f64]>>(
    gpu: &GpuResources,
    class: Class,
    counts: &Counts,
    blocks: &impl BlockSource,
    entry: Entry<'_, '_>,
    batch: Batch,
    tenants: Tenants<'_, H, impl DeviceSliceMut<f64>>,
) -> Result<(ClassEnergy, f64)> {
    let Entry { inputs, own, into } = entry;
    let Tenants { host, scratch } = tenants;
    let count = perturbers(class, counts);
    if let Some(into) = &into
        && into.len() != count
    {
        return Err(Error::config(format!(
            "nevpt2 {class:?}: its {count} perturbers' amplitudes are given {} doubles",
            into.len()
        )));
    }
    if !walked(class, counts) {
        return Ok((ClassEnergy::none(), f64::INFINITY));
    }
    let host_len = host.as_ref().map_or(0, HostSlice::len);
    let width = match batch {
        Batch::Width(w) => w,
        Batch::Budget => fit(class, counts, (scratch.len(), host_len), |w| {
            plan(class, counts, w)
        })?,
    };
    let plan = plan(class, counts, width)?;
    if scratch.len() < plan.device || host_len < plan.pinned {
        return Err(Error::config(format!(
            "nevpt2 {class:?}: its scratch is {} doubles and its host end {}, under the {} and {} \
             it takes",
            scratch.len(),
            host_len,
            plan.device,
            plan.pinned
        )));
    }
    let mut walk = Walk {
        gpu,
        counts,
        inputs,
        own,
        host,
    };
    if class == Class::Sijrs {
        let nearest = if own {
            sijrs_nearest(inputs.e_core, inputs.e_virt)
        } else {
            f64::INFINITY
        };
        return Ok((walk.sijrs(blocks, plan.step, scratch)?, nearest));
    }
    let mut kept = None;
    let amplitudes = match into {
        Some(into) => into,
        None => &mut kept.insert(vec![0.0; count])[..],
    };
    let (mut energy, nearest) = walk.class(class, blocks, plan.step, amplitudes, scratch)?;
    energy.amplitudes = kept.unwrap_or_default();
    Ok((energy, nearest))
}

/// One walk's entry: the state it reads, whose entry it is and where its
/// amplitudes go.
pub(super) struct Entry<'e, 'a> {
    pub(super) inputs: &'e EnergyInputs<'a>,
    /// The state's own entry, or a transition's.
    pub(super) own: bool,
    /// The caller's home of the amplitudes, or none: the walk's own.
    pub(super) into: Option<&'e mut [f64]>,
}

/// The two tenants a walk takes: its host end and its scratch on gpu0.
pub(super) struct Tenants<'t, H, S> {
    pub(super) host: &'t mut Option<H>,
    pub(super) scratch: &'t mut S,
}

/// A class's intermediates, built: which, how long each is and their run
/// of the scratch.
struct Built<'m> {
    which: &'static [Intermediate],
    lens: Vec<usize>,
    made: Part<'m, f64>,
    /// `n_act`.
    n: usize,
}

impl Built<'_> {
    /// `which`'s run of the built.
    fn get(&self, which: Intermediate) -> Part<'_, f64> {
        let at: usize = self
            .which
            .iter()
            .zip(&self.lens)
            .take_while(|(b, _)| **b != which)
            .map(|(_, len)| len)
            .sum();
        part(&self.made, at, which.len(self.n))
    }
}

/// What each batch of one class's walk reads beside its slabs.
struct Pass<'m> {
    class: Class,
    built: Built<'m>,
    /// A one-function class's η, or none.
    eta: Option<f64>,
    /// H's terms, none of a transition entry.
    h_terms: &'static [Term],
    /// Srsi's whole tables' values, each; 0 of any other class.
    whole: usize,
}

/// What every step of a walk reads.
struct Walk<'w, 'a, H> {
    gpu: &'w GpuResources,
    counts: &'w Counts,
    inputs: &'w EnergyInputs<'a>,
    /// The state's own entry, or a transition's.
    own: bool,
    host: &'w mut Option<H>,
}

impl<H: HostSliceMut<f64> + DerefMut<Target = [f64]>> Walk<'_, '_, H> {
    /// `f` of `src` read back through the host end.
    #[track_caller]
    fn read<R>(&mut self, src: &impl DeviceSlice<f64>, f: impl FnOnce(&[f64]) -> R) -> Result<R> {
        let end = fb_mcscf::home(self.host, "nevpt2 SC's");
        let end = turn_read!(self.gpu.stream().download(end, src)?)?;
        let out = f(&end[..src.len()]);
        *self.host = Some(end);
        Ok(out)
    }

    /// `values`, `dst.len()` of them, up into `dst` through the host end.
    #[track_caller]
    fn put(
        &mut self,
        dst: &mut impl DeviceSliceMut<f64>,
        values: impl Iterator<Item = f64>,
    ) -> Status {
        let mut end = fb_mcscf::home(self.host, "nevpt2 SC's");
        for (to, v) in end[..dst.len()].iter_mut().zip(values) {
            *to = v;
        }
        *self.host = Some(turn_read!(self.gpu.stream().upload(dst, end)?)?);
        Ok(())
    }

    /// Sijrs: per slab, `g` permuted to `[j, i, a, b]`, θ, its norm, θ
    /// over D, its energy (the module's table).
    #[track_caller]
    fn sijrs(
        &mut self,
        blocks: &impl BlockSource,
        step: usize,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<ClassEnergy> {
        let gpu = self.gpu;
        let (nc, nv) = (self.counts.core, self.counts.virt);
        let len = step * nv * nc * nv;
        let (mut slab_buf, mut rest) = split_at_mut(scratch, len);
        let (mut gp, mut rest) = split_at_mut(&mut rest, len);
        let (mut w, mut rest) = split_at_mut(&mut rest, nc * nv * nv);
        let (mut eps, mut acc) = split_at_mut(&mut rest, nc);
        // The "virtual" energy of each (i, a, b): ε_a + ε_b − ε_i.
        let (e_core, e_virt) = (self.inputs.e_core, self.inputs.e_virt);
        let values = e_core.iter().flat_map(|&ei| {
            e_virt
                .iter()
                .flat_map(move |&ea| e_virt.iter().map(move |&eb| ea + eb - ei))
        });
        self.put(&mut w, values)?;
        self.put(&mut eps, e_core.iter().copied())?;
        gpu.stream().zero(&mut part_mut(&mut acc, 0, 2))?;
        let mut b0 = 0;
        while b0 < nc {
            let b1 = (b0 + step).min(nc);
            let nb = b1 - b0;
            let len = nb * nv * nc * nv;
            // Not `blas_extent`, whose refusal is `Unsupported`.
            let k = i32::try_from(len).map_err(|_| {
                Error::config(format!(
                    "nevpt2 Sijrs: a slab of {len} is past the BLAS's 32-bit dispatch"
                ))
            })?;
            let mut g = part_mut(&mut slab_buf, 0, len);
            slab(
                gpu,
                self.counts,
                blocks,
                ExtBlock::Sijrs,
                b0..b1,
                &mut g,
                &mut part_mut(&mut gp, 0, 0),
            )?;
            // gp[j, i, a, b] = g[i, a, j, b]; θ = 2 gp − gp[j, i, b, a],
            // into the slab's buffer.
            let laid = Block::whole(&[nc, nb, nv, nv]);
            let from = Block::whole(&[nb, nv, nc, nv]).permuted(&[2, 0, 1, 3]);
            let mut gpl = part_mut(&mut gp, 0, len);
            permute(gpu, 1.0, (&g, &from), 0.0, (&mut gpl, &laid))?;
            let gpr = part(&gpl, 0, len);
            permute(gpu, 2.0, (&gpr, &laid), 0.0, (&mut g, &laid))?;
            let swapped = laid.permuted(&[0, 1, 3, 2]);
            permute(gpu, -1.0, (&gpr, &swapped), 1.0, (&mut g, &laid))?;
            // Σ g θ, then θ / D, then Σ g θ / D, each a 1 × 1 gemm, not
            // `fb_recipes::dot`: it sums onto the slabs before, in its order.
            let mut norm = part_mut(&mut acc, 0, 1);
            gpu.gemm(OP_N, OP_N, 1, 1, k, 1.0, &gpr, 1, &g, k, 1.0, &mut norm, 1)?;
            let eps_vir = part(&w, b0 * nv * nv, nb * nv * nv);
            divide_t1(gpu, &part(&eps, 0, nc), &eps_vir, &mut g)?;
            let mut energy = part_mut(&mut acc, 1, 1);
            gpu.gemm(
                OP_N,
                OP_N,
                1,
                1,
                k,
                1.0,
                &gpr,
                1,
                &g,
                k,
                1.0,
                &mut energy,
                1,
            )?;
            b0 = b1;
        }
        let sums = self.read(&part(&acc, 0, 2), |a| [a[0], a[1]])?;
        Ok(ClassEnergy {
            norm: sums[0],
            energy: sums[1],
            amplitudes: Vec::new(),
        })
    }

    /// Any class but Sijrs: its intermediates, then its walk.
    #[track_caller]
    fn class(
        &mut self,
        class: Class,
        blocks: &impl BlockSource,
        step: usize,
        amplitudes: &mut [f64],
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<(ClassEnergy, f64)> {
        let gpu = self.gpu;
        let counts = self.counts;
        let n = counts.act;
        let own = self.own;
        let which = if own {
            builds(class)
        } else {
            norm_builds(class)
        };
        let lens: Vec<usize> = which.iter().map(|b| b.len(n)).collect();
        let made_len: usize = lens.iter().sum();
        let whole = whole_count(class, counts);
        let (mut made, mut rest) = split_at_mut(scratch, made_len);
        let (mut tables_whole, mut region) = split_at_mut(&mut rest, 2 * whole);
        self.intermediates(which, &lens, &mut made, &mut region)?;
        let made = part(&made, 0, made_len);
        let built = Built {
            which,
            lens,
            made,
            n,
        };
        let eta = match one_function(class) {
            Some((metric, dyall)) if own => {
                self.eta(class, built.get(metric), built.get(dyall), &mut region)?
            }
            _ => None,
        };
        let h_terms = if own { h_terms(class) } else { &[] };
        if whole > 0 {
            gpu.stream().zero(&mut tables_whole)?;
        }
        let pass = Pass {
            class,
            built,
            eta,
            h_terms,
            whole,
        };

        let extent = extent(class, counts);
        let mut tally = Tally {
            norm: 0.0,
            energy: 0.0,
            nearest: f64::INFINITY,
            amplitudes,
            written: 0,
        };
        let mut b0 = 0;
        while b0 < extent {
            let b1 = (b0 + step).min(extent);
            let rows = b0..b1;
            self.step(
                &pass,
                blocks,
                rows,
                &mut tables_whole,
                &mut region,
                &mut tally,
            )?;
            b0 = b1;
        }
        if whole > 0 {
            let tables = part(&tables_whole, 0, 2 * whole);
            self.finished(&pass, &tables, whole, 0, counts.virt, &mut tally)?;
        }
        let energy = ClassEnergy {
            norm: tally.norm,
            energy: tally.energy,
            amplitudes: Vec::new(),
        };
        Ok((energy, tally.nearest))
    }

    /// The intermediates `built`, each `lens`' long in `made` after those
    /// it reads, a transition entry's less its rows of δ alone.
    #[track_caller]
    fn intermediates(
        &self,
        built: &[Intermediate],
        lens: &[usize],
        made: &mut impl DeviceSliceMut<f64>,
        region: &mut impl DeviceSliceMut<f64>,
    ) -> Status {
        let gpu = self.gpu;
        let n = self.counts.act;
        let inputs = *self.inputs;
        let own = self.own;
        // The intermediates, each after those it reads.
        let mut at = 0;
        for (k, &which) in built.iter().enumerate() {
            let (done, mut tail) = split_at_mut(made, at);
            let mut offset = 0;
            let earlier: Vec<(Intermediate, Part<'_, f64>)> = built[..k]
                .iter()
                .zip(lens)
                .map(|(&b, &len)| {
                    offset += len;
                    (b, part(&done, offset - len, len))
                })
                .collect();
            let mut out = part_mut(&mut tail, 0, lens[k]);
            make(gpu, which, n, &inputs, &earlier, &mut out, region)?;
            if !own {
                without_overlap(gpu, which, n, inputs.delta, &mut out, region)?;
            }
            at += lens[k];
        }
        Ok(())
    }

    /// One batch `rows` of the class's batch axis: its slabs, its `h1e_v`
    /// and its norm and H tables, which any class but Srsi reads back and
    /// finishes into `tally`.
    #[track_caller]
    fn step(
        &mut self,
        pass: &Pass<'_>,
        blocks: &impl BlockSource,
        rows: Range<usize>,
        tables_whole: &mut impl DeviceSliceMut<f64>,
        region: &mut impl DeviceSliceMut<f64>,
        tally: &mut Tally<'_>,
    ) -> Status {
        let gpu = self.gpu;
        let counts = self.counts;
        let (n, nc) = (counts.act, counts.core);
        let inputs = *self.inputs;
        let own = self.own;
        let (class, whole) = (pass.class, pass.whole);
        let (b0, b1) = (rows.start, rows.end);
        let first = slabs(class)[0];
        let nb = b1 - b0;
        let dims: Vec<[usize; 4]> = slabs(class)
            .iter()
            .map(|&b| slab_dims(b, counts, nb))
            .collect();
        let lens: Vec<usize> = dims.iter().map(|d| d.iter().product()).collect();
        let (mut x, mut rest) = split_at_mut(region, lens[0]);
        let (mut y, mut rest) = split_at_mut(&mut rest, lens.get(1).copied().unwrap_or(0));
        let (h1e_dims, copy) = h1e_v_dims(class, counts, nb);
        let (mut h1e_copy, mut rest) = split_at_mut(&mut rest, copy);
        let count = table_count(class, counts, nb);
        let (mut tables_step, mut work) = split_at_mut(&mut rest, 2 * count);
        slab(gpu, counts, blocks, first, b0..b1, &mut x, &mut work)?;
        if let Some(&second) = slabs(class).get(1) {
            slab(gpu, counts, blocks, second, b0..b1, &mut y, &mut work)?;
        }
        // The batch's h1e_v: Si's columns laid dense, the others' rows.
        let h1e_v = match class {
            Class::Si => {
                let from = Block::of(&[n, nc], &[0, b0], &[n, nb]);
                let to = Block::whole(&[n, nb]);
                permute(
                    gpu,
                    1.0,
                    (&inputs.h1e_v_si, &from),
                    0.0,
                    (&mut h1e_copy, &to),
                )?;
                part(&h1e_copy, 0, copy)
            }
            Class::Sr => part(&inputs.h1e_v_sr, b0 * n, nb * n),
            Class::Sir => part(&inputs.h1e_v_sir, b0 * nc, nb * nc),
            _ => part(&h1e_copy, 0, 0),
        };
        let slab_parts = [part(&x, 0, lens[0]), part(&y, 0, y.len())];
        let all = [n; 6];
        let resolve = |src: Src| -> (Part<'_, f64>, &[usize]) {
            match src {
                Slab(k) => (slab_parts[k], &dims[k][..]),
                H1eV => (h1e_v, &h1e_dims[..]),
                Made(i) => (pass.built.get(i), &all[..i.rank()]),
                Dm1 => (inputs.dm1, &all[..2]),
                Dm2 => (inputs.dm2, &all[..4]),
                Dm3 => (inputs.dm3, &all[..6]),
            }
        };
        // This step's norm and H tables: Srsi's rows of its whole ones.
        let (norm_at, h_at, mut tab) = if whole > 0 {
            let row = b0 * counts.virt * nc;
            (row, whole + row, part_mut(tables_whole, 0, 2 * whole))
        } else {
            gpu.stream().zero(&mut tables_step)?;
            (0, count, part_mut(&mut tables_step, 0, 2 * count))
        };
        let (_, mut from) = split_at_mut(&mut tab, norm_at);
        // Each target is written within its table's first rows.
        let (mut t_norm, mut t_h) = split_at_mut(&mut from, h_at - norm_at);
        for (terms, table) in [(norm_terms(class), &mut t_norm), (pass.h_terms, &mut t_h)] {
            for &(spec, alpha, srcs) in terms.iter().filter(|t| own || reads_state(t.2)) {
                let operands: Vec<(Part<'_, f64>, &[usize])> =
                    srcs.iter().map(|&s| resolve(s)).collect();
                quadratic(gpu, spec, &operands, inputs.delta, alpha, table, &mut work)?;
            }
        }
        if whole == 0 {
            let tables = part(&tables_step, 0, 2 * count);
            self.finished(pass, &tables, count, b0, b1, tally)?;
        }
        Ok(())
    }

    /// The norm and H tables `tables`, `count` values each, read back and
    /// finished over the batch `[b0, b1)` into `tally`.
    #[track_caller]
    fn finished(
        &mut self,
        pass: &Pass<'_>,
        tables: &impl DeviceSlice<f64>,
        count: usize,
        b0: usize,
        b1: usize,
        tally: &mut Tally<'_>,
    ) -> Status {
        let counts = self.counts;
        let inputs = self.inputs;
        let own = self.own;
        self.read(tables, |t| {
            let (norm, h) = t.split_at(count);
            let tables = Tables {
                class: pass.class,
                own,
                b0,
                b1,
                norm,
                h,
                eta: pass.eta,
            };
            finish(counts, inputs.e_core, inputs.e_virt, &tables, tally);
        })
    }

    /// A one-function class's η, or none (the module's "The walk"): Srs at
    /// two active electrons, X a7 and Y rm2 read `pqba`; Sij at two active
    /// holes, X a9 and Y hdm2. The electrons are tr dm1, rounded; ⟨X, Y⟩
    /// and ⟨Y, Y⟩ two gemm dots into `scratch`, Srs's Y permuted there
    /// first.
    #[track_caller]
    #[expect(
        clippy::float_cmp,
        reason = "a rounded count is a whole number, compared exactly"
    )]
    fn eta(
        &mut self,
        class: Class,
        m_norm: Part<'_, f64>,
        m_h: Part<'_, f64>,
        scratch: &mut impl DeviceSliceMut<f64>,
    ) -> Result<Option<f64>> {
        let gpu = self.gpu;
        let n = self.counts.act;
        if !matches!(class, Class::Srs | Class::Sij) {
            return Ok(None);
        }
        let dm1 = self.inputs.dm1;
        let electrons = self.read(&dm1, |d| (0..n).map(|p| d[p * n + p]).sum::<f64>())?;
        let holes = 2.0 * n as f64 - electrons;
        let one = if class == Class::Srs {
            electrons
        } else {
            holes
        };
        if one.round() != 2.0 {
            return Ok(None);
        }
        let n4 = n.pow(4);
        // Not `blas_extent`, whose refusal is `Unsupported`.
        let k = i32::try_from(n4).map_err(|_| {
            Error::config(format!(
                "nevpt2 {class:?}: n_act⁴ is past the BLAS's 32-bit dispatch"
            ))
        })?;
        let (mut laid, mut acc) = split_at_mut(scratch, n4);
        let y = if class == Class::Srs {
            let whole = Block::whole(&[n, n, n, n]);
            let from = (&m_norm, &whole.permuted(&[0, 1, 3, 2]));
            permute(gpu, 1.0, from, 0.0, (&mut laid, &whole))?;
            part(&laid, 0, n4)
        } else {
            m_norm
        };
        let mut acc = part_mut(&mut acc, 0, 2);
        gpu.stream().zero(&mut acc)?;
        // 1 × 1 gemms, not `fb_recipes::dot`, which sums in another order.
        for (at, x) in [(0, m_h), (1, y)] {
            let mut to = part_mut(&mut acc, at, 1);
            gpu.gemm(OP_N, OP_N, 1, 1, k, 1.0, &x, 1, &y, k, 1.0, &mut to, 1)?;
        }
        let [xy, yy] = self.read(&part(&acc, 0, 2), |a| [a[0], a[1]])?;
        Ok((yy > NUMERICAL_ZERO).then(|| xy / yy))
    }
}

/// A transition entry's `which`, built whole into `out`, less its rows
/// that read δ alone, whose factor is ⟨I|J⟩ = 0: hdm1's `2δ`, and hdm2's
/// `−2 δ_il δ_jk + 4 δ_ik δ_jl` from δ ⊗ δ, a rank-one gemm into
/// `scratch`'s first `n_act⁴`, permuted twice. Any other intermediate has
/// none. Enqueue-only.
///
/// # Errors
/// `InvalidConfig` for `n_act²` past the BLAS's 32-bit dispatch; a
/// permute's or the gemm's failure.
#[track_caller]
pub(in crate::nevpt2) fn without_overlap(
    gpu: &GpuResources,
    which: Intermediate,
    n: usize,
    delta: Part<'_, f64>,
    out: &mut impl DeviceSliceMut<f64>,
    scratch: &mut impl DeviceSliceMut<f64>,
) -> Status {
    match which {
        I::Hdm1 => {
            let two = Block::whole(&[n, n]);
            permute(gpu, -2.0, (&delta, &two), 1.0, (out, &two))
        }
        I::Hdm2 => {
            // Not `blas_extent`, whose refusal is `Unsupported`.
            let n2 = i32::try_from(n * n).map_err(|_| {
                Error::config("nevpt2 Hdm2: n_act² is past the BLAS's 32-bit dispatch")
            })?;
            let n4 = n.pow(4);
            let mut outer = part_mut(scratch, 0, n4);
            // outer[i, j, k, l] = δ_ij δ_kl.
            gpu.gemm(
                OP_N, OP_N, n2, n2, 1, 1.0, &delta, n2, &delta, 1, 0.0, &mut outer, n2,
            )?;
            let outer = part(&outer, 0, n4);
            let four = Block::whole(&[n; 4]);
            // δ_il δ_jk = outer[i, l, j, k]; δ_ik δ_jl = outer[i, k, j, l].
            permute(
                gpu,
                2.0,
                (&outer, &four.permuted(&[0, 2, 3, 1])),
                1.0,
                (out, &four),
            )?;
            permute(
                gpu,
                -4.0,
                (&outer, &four.permuted(&[0, 2, 1, 3])),
                1.0,
                (out, &four),
            )
        }
        _ => Ok(()),
    }
}
