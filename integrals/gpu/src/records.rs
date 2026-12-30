//! The shell-pair records on one GPU: what an integral family over bra
//! records reads first. The basis's shell table and each class's pair
//! tables, written in pinned scratch in the layout
//! `fb_integrals_sys::mmd_records` takes (its `shells_len`, `centre_at`,
//! `tables_len` and the table offsets); each class's records, formed on
//! the device from them; and the screen's verdict on each shell pair,
//! from the records' summed bounds carried to the spherical functions.
//! Every count comes in as an argument, none from a family's own
//! dimensions.

use fb_basis::{BasisSet, SolidHarmonics};
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::Stream;
use fb_integrals_sys::{
    ao_offset_at, bra_at, centre_at, ket_at, mmd_records, rank_at, rec_begin_at, record_bound,
};

use crate::df_eri::{ClassDim, EriDims, for_each_pair};

/// The records' scratch: the shell table, each class's records tables,
/// records and record bounds, and the pair prefixes and diagonal flags.
pub(crate) struct RecordsLayout {
    pub(crate) shells: Span<f64>,
    pub(crate) h_shells: Span<f64>,
    pub(crate) tables: Vec<Span<i32>>,
    pub(crate) h_tables: Vec<Span<i32>>,
    pub(crate) rec_f: Vec<Span<f64>>,
    pub(crate) rec_i: Vec<Span<i32>>,
    pub(crate) bounds: Vec<Span<f64>>,
    pub(crate) h_bounds: Vec<Span<f64>>,
    pub(crate) h_prefix: Span<i32>,
    pub(crate) h_diagonal: Span<i32>,
}

/// The bra records once formed: each class's first pair, the record
/// prefix and diagonal flag of every pair, each class's records on the
/// device, whether the screen keeps each shell pair, and the dropped
/// pairs' bound.
pub(crate) struct BraRecords<'a> {
    pub(crate) first_pair: Vec<usize>,
    pub(crate) prefix: PinnedScratch<'a, i32>,
    pub(crate) diagonal: PinnedScratch<'a, i32>,
    pub(crate) rec_f: Vec<DeviceScratch<'a, f64>>,
    pub(crate) kept: Vec<bool>,
    /// Each dropped pair's summed bound, carried to its spherical
    /// functions ([`spherical_factor`]), times its spherical columns,
    /// summed: at least the 2-norms of the columns of B the screen zeroes,
    /// a fitted column's norm at most its `sqrt((mn|mn))`. 0 when nothing
    /// is dropped.
    pub(crate) dropped_bound: f64,
    /// Each shell pair's summed bound, in the classes' order (class `c`'s
    /// pair `k` at `first_pair[c] + k`): at least `sqrt((mn|mn))` for every
    /// Cartesian `m`, `n` of the pair. Empty at a threshold of 0, which
    /// forms none.
    pub(crate) bounds: Vec<f64>,
}

/// The screen's scratch: each class's record bounds on the device, and
/// their host ends.
struct BoundSpans {
    device: Vec<Span<f64>>,
    pinned: Vec<Span<f64>>,
}

/// The index of class `(la, lb)` in `classes`.
pub(crate) fn class_of(classes: &[ClassDim], la: i32, lb: i32) -> usize {
    classes
        .iter()
        .position(|c| (c.la, c.lb) == (la, lb))
        .expect("every pair's class was counted")
}

/// The factor carrying a pair's Cartesian bound to its spherical
/// functions, for each of `d`'s classes `(la, lb)`
/// ([`spherical_factor`]).
pub(crate) fn spherical_factors(d: &EriDims) -> Vec<f64> {
    d.classes.iter().map(spherical_factor).collect()
}

/// The factor carrying a pair of class `c`'s Cartesian bound to its
/// spherical functions: the largest absolute row sum of `la`'s
/// harmonics' coefficients over its Cartesians, times the largest
/// absolute coefficient of `lb`'s.
///
/// A record's bound is `max_{i ∈ a} Σ_{k ∈ b} Σ_p |s E^{ik}_p| I_p`, the
/// max over the bra shell's Cartesians `χ_i` of a sum over the ket's
/// `χ_k` ([`fb_integrals_sys::record_bound`]), and the product of
/// spherical functions `φ_m = Σ_i c_{mi} χ_i`, `ψ_n = Σ_k d_{nk} χ_k` is
/// `Σ_{ik} c_{mi} d_{nk} χ_i χ_k`, so by the triangle inequality its
/// Coulomb norm is at most `Σ_i |c_{mi}| · max_k |d_{nk}|` times the
/// record's bound, summed over the pair's records: the pair's bound times
/// this factor is at least `sqrt((φψ|φψ))` for every spherical `φ`, `ψ`
/// of the pair. B's screen drops a pair by it, so a dropped column's
/// 2-norm, at most its `sqrt((φψ|φψ))` (the fit a projection), is under
/// the threshold; the conventional slabs' screen carries its bound
/// products by it, so `|(mn|ls)| <= Q_mn Q_ls` for the spherical
/// functions they hold (the Cauchy-Schwarz inequality of the Coulomb
/// metric). The coefficients are [`SolidHarmonics`]', the tree's
/// Cartesian normalization folded in, as the kernels transform. 1 through
/// p; above 1 from d.
fn spherical_factor(c: &ClassDim) -> f64 {
    let h = |l: i32| SolidHarmonics::new(l);
    let row_sum = |l: i32| {
        let h = h(l);
        (0..h.nsph())
            .map(|m| h.column(m).iter().map(|t| t.c.abs()).sum::<f64>())
            .fold(0.0, f64::max)
    };
    let largest = |l: i32| {
        let h = h(l);
        (0..h.nsph())
            .flat_map(|m| h.column(m).iter().map(|t| t.c.abs()))
            .fold(0.0, f64::max)
    };
    row_sum(c.la) * largest(c.lb)
}

/// The shell table, written in `h_shells`: each primitive's exponent and
/// coefficient, then each shell's centre, uploaded on `s0` into `shells`,
/// its device end, which is returned.
fn upload_shells<'a>(
    basis: &BasisSet,
    n_shell: usize,
    n_prim: usize,
    s0: &Stream,
    mut shells: DeviceScratch<'a, f64>,
    mut h_shells: PinnedScratch<'_, f64>,
) -> Result<DeviceScratch<'a, f64>> {
    let mut prim = 0;
    for (s, shell) in basis.shells().iter().enumerate() {
        let c = shell.center();
        for p in shell.primitives() {
            h_shells[prim] = p.exponent;
            h_shells[n_prim + prim] = p.coefficient;
            prim += 1;
        }
        for (axis, x) in [c.x, c.y, c.z].into_iter().enumerate() {
            h_shells[centre_at(n_shell, n_prim, axis) + s] = x;
        }
    }
    drop(s0.upload(&mut shells, h_shells)?);
    Ok(shells)
}

/// The count `n` as the tables' `i32`, its error naming `what` and `n`.
///
/// # Errors
/// `Unsupported` past `i32::MAX`: the launches read 32-bit tables.
fn table_extent(what: &str, n: usize) -> Result<i32> {
    i32::try_from(n)
        .map_err(|_| Error::unsupported(format!("{what} of {n} are past the launches' i32 tables")))
}

/// Each class's records tables, written in `tables`, and every pair's
/// record prefix and diagonal flag, in one walk over the pairs. Returns
/// each class's first pair.
fn pair_tables(
    basis: &BasisSet,
    classes: &[ClassDim],
    tables: &mut [PinnedScratch<'_, i32>],
    prefix: &mut [i32],
    diagonal: &mut [i32],
) -> Vec<usize> {
    let n_shell = basis.nshells() as usize;
    let first_pair: Vec<usize> = classes
        .iter()
        .scan(0, |at, c| {
            let first = *at;
            *at += c.n_pair;
            Some(first)
        })
        .collect();
    let mut rank_of_l = [0i32; 8];
    for (c, t) in tables.iter_mut().enumerate() {
        let mut p = 0i32;
        t[0] = 0;
        for (s, (id, shell)) in (0u32..).zip(basis.shells()).enumerate() {
            #[expect(
                clippy::cast_possible_wrap,
                reason = "BraRecords::form's checks: the primitives and the Cartesian functions are each an i32"
            )]
            let (n_prim, offset) = (shell.nprimitives() as i32, basis.ao_offset_cart(id) as i32);
            p += n_prim;
            t[s + 1] = p;
            t[ao_offset_at(n_shell) + s] = offset;
            if c == 0 {
                let l = shell.angular_momentum().unsigned_abs() as usize;
                t[rank_at(n_shell) + s] = rank_of_l[l];
                rank_of_l[l] += 1;
            }
        }
    }
    let ranks = rank_at(n_shell)..rec_begin_at(n_shell);
    for c in 1..tables.len() {
        let (head, tail) = tables.split_at_mut(c);
        tail[0][ranks.clone()].copy_from_slice(&head[0][ranks.clone()]);
    }
    let mut filled: Vec<usize> = classes.iter().map(|_| 0).collect();
    let mut records: Vec<i32> = classes.iter().map(|_| 0).collect();
    for c in 0..classes.len() {
        prefix[first_pair[c] + c] = 0;
    }
    for_each_pair(basis, |la, lb, bra, ket| {
        let c = class_of(classes, la, lb);
        let (k, n) = (filled[c], classes[c].n_pair);
        let t = &mut tables[c];
        let base = rec_begin_at(n_shell);
        t[base + k] = records[c];
        #[expect(
            clippy::cast_possible_wrap,
            reason = "BraRecords::form's checks: a class's records and the shells are each an i32"
        )]
        let (n_rec, bra_id, ket_id) = (
            (basis.shells()[bra as usize].nprimitives()
                * basis.shells()[ket as usize].nprimitives()) as i32,
            bra as i32,
            ket as i32,
        );
        records[c] += n_rec;
        t[base + k + 1] = records[c];
        t[bra_at(n_shell, n) + k] = bra_id;
        t[ket_at(n_shell, n) + k] = ket_id;
        prefix[first_pair[c] + c + k + 1] = records[c];
        diagonal[first_pair[c] + k] = i32::from(bra == ket);
        filled[c] += 1;
    });
    first_pair
}

impl<'a> BraRecords<'a> {
    /// The shell table, built in pinned scratch and uploaded on `s0`;
    /// each class of `classes`' records tables and pair prefixes, by one
    /// walk over `basis`' `n_shell` shells of `n_prim` primitives; each
    /// class's records, formed on the device from its tables, on `s0`;
    /// then the screen at `threshold`.
    #[expect(
        clippy::too_many_arguments,
        reason = "its callers are outside this file group"
    )]
    pub(crate) fn form(
        basis: &BasisSet,
        (n_shell, n_prim): (usize, usize),
        classes: &[ClassDim],
        threshold: f64,
        s0: &Stream,
        scratch: &'a Lease<'_>,
        g: usize,
        sl: RecordsLayout,
    ) -> Result<Self> {
        // What the tables hold as an i32: a shell's index, a function's
        // offset, and a prefix of the primitives or of a class's records.
        table_extent("shells", n_shell.max(basis.nshells() as usize))?;
        table_extent("primitives", n_prim)?;
        table_extent("functions", basis.nao_cart().max(basis.nao_sphe()) as usize)?;
        for class in classes {
            table_extent("a pair class's records", class.n_rec)?;
        }
        let (shells, h_shells) = (scratch.device(g, sl.shells), scratch.pinned(g, sl.h_shells));
        let shells = upload_shells(basis, n_shell, n_prim, s0, shells, h_shells)?;
        let mut prefix = scratch.pinned(g, sl.h_prefix);
        let mut diagonal = scratch.pinned(g, sl.h_diagonal);
        let mut tables: Vec<_> = sl
            .h_tables
            .into_iter()
            .map(|span| scratch.pinned(g, span))
            .collect();
        let first_pair = pair_tables(basis, classes, &mut tables, &mut prefix, &mut diagonal);
        let mut rec_f: Vec<_> = sl.rec_f.into_iter().map(|s| scratch.device(g, s)).collect();
        let mut rec_i: Vec<_> = sl.rec_i.into_iter().map(|s| scratch.device(g, s)).collect();
        for (c, ((t, span), (f, i))) in tables
            .into_iter()
            .zip(sl.tables)
            .zip(rec_f.iter_mut().zip(rec_i.iter_mut()))
            .enumerate()
        {
            let class = &classes[c];
            let mut t_dev = scratch.device(g, span);
            drop(mmd_records(
                s0,
                (n_shell, n_prim),
                &shells,
                (class.n_pair, class.n_rec),
                t,
                &mut t_dev,
                f,
                i,
            )?);
        }
        let mut records = BraRecords {
            first_pair,
            prefix,
            diagonal,
            rec_f,
            kept: Vec::new(),
            dropped_bound: 0.0,
            bounds: Vec::new(),
        };
        let spans = BoundSpans {
            device: sl.bounds,
            pinned: sl.h_bounds,
        };
        (records.kept, records.dropped_bound, records.bounds) =
            records.screen(classes, threshold, s0, scratch, g, spans)?;
        Ok(records)
    }

    /// The screen: each record's bound on the first stream, after its
    /// records, read on the host and summed per shell pair, before any
    /// batch's cells are written; a pair is kept when its sum times its
    /// class's [`spherical_factor`] is at least `threshold`. At 0 nothing
    /// is formed or read. Returns whether each shell pair is kept, the
    /// dropped pairs' bound ([`BraRecords::dropped_bound`]), and each
    /// pair's summed bound ([`BraRecords::bounds`]).
    fn screen(
        &self,
        classes: &[ClassDim],
        threshold: f64,
        s0: &Stream,
        scratch: &Lease<'_>,
        g: usize,
        spans: BoundSpans,
    ) -> Result<(Vec<bool>, f64, Vec<f64>)> {
        let n_shell_pair = classes.iter().map(|c| c.n_pair).sum();
        #[expect(
            clippy::disallowed_macros,
            reason = "small scratch: one flag per shell pair, a byte each, the size of the records' tables beside it"
        )]
        let mut kept = vec![true; n_shell_pair];
        let mut dropped_bound = 0.0;
        let mut sums = Vec::new();
        if threshold > 0.0 {
            #[expect(
                clippy::disallowed_macros,
                reason = "small scratch: one bound per shell pair, beside the flags"
            )]
            {
                sums = vec![0.0; n_shell_pair];
            }
            let mut downs = Vec::new();
            for (c, (span, h_span)) in spans.device.into_iter().zip(spans.pinned).enumerate() {
                let class = &classes[c];
                let mut bound = scratch.device(g, span);
                record_bound(
                    s0,
                    (class.la, class.lb),
                    class.n_rec,
                    &self.rec_f[c],
                    &mut bound,
                )?;
                downs.push(s0.download(scratch.pinned(g, h_span), &bound)?);
            }
            // Every class's bounds joined: one wait.
            let mut downs = downs.into_iter();
            let bounds: Vec<_> = match downs.next() {
                Some(first) => {
                    #[expect(
                        clippy::disallowed_methods,
                        reason = "the eri build's screen reads its record bounds through their downloads' joined `Pending`, on the first ring stream, before its first batch (docs/gpu_layer.md, \"The runtime\")"
                    )]
                    let (first, rest) = first.join_all(downs.collect())?.sync()?;
                    std::iter::once(first).chain(rest).collect()
                }
                None => Vec::new(),
            };
            for (c, bound) in bounds.into_iter().enumerate() {
                let base = self.first_pair[c] + c;
                let factor = spherical_factor(&classes[c]);
                for k in 0..classes[c].n_pair {
                    #[expect(
                        clippy::cast_sign_loss,
                        reason = "a pair's records in the class's bounds, whose bounds check refuses a negative offset"
                    )]
                    let (r0, r1) = (
                        self.prefix[base + k] as usize,
                        self.prefix[base + k + 1] as usize,
                    );
                    let sum: f64 = bound[r0..r1].iter().sum();
                    sums[self.first_pair[c] + k] = sum;
                    let spherical = sum * factor;
                    // A NaN bound keeps its pair.
                    let keep = spherical.is_nan() || spherical >= threshold;
                    kept[self.first_pair[c] + k] = keep;
                    if !keep {
                        dropped_bound += spherical * classes[c].sph() as f64;
                    }
                }
            }
        }
        Ok((kept, dropped_bound, sums))
    }
}
