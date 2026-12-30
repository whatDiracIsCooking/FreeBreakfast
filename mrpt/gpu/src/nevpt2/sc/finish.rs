//! Finishes a class's tables on the host into its norm, energy and amplitudes,
//! and finds the smallest denominator a walk forms.

use super::NUMERICAL_ZERO;
use crate::class::Class;
use crate::integrals::Counts;

/// The smaller of two smallest denominators, NaN where either is.
pub(in crate::nevpt2) fn nearer(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.min(b)
    }
}

/// Sijrs's smallest denominator, `min |ε_a + ε_b − ε_i − ε_j|` over every
/// `(i, j)` of the core energies `e_core` and `(a, b)` of the virtual
/// `e_virt` (the module's table; PySCF guards none of them): for each
/// hole pair and each `a`, the `b` nearest `ε_i + ε_j − ε_a` by a search
/// of the sorted virtual energies, `n_virt` doubles held. Infinite with
/// either empty, NaN with a NaN energy.
pub(in crate::nevpt2) fn sijrs_nearest(e_core: &[f64], e_virt: &[f64]) -> f64 {
    if e_core.iter().chain(e_virt).any(|e| e.is_nan()) {
        return f64::NAN;
    }
    let mut sorted = e_virt.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mut nearest = f64::INFINITY;
    for (i, &e_i) in e_core.iter().enumerate() {
        for &e_j in &e_core[i..] {
            let hole = e_i + e_j;
            for &e_a in &sorted {
                let at = sorted.partition_point(|&e_b| e_b < hole - e_a);
                for &e_b in &sorted[at.saturating_sub(1)..(at + 1).min(sorted.len())] {
                    nearest = nearest.min((e_a + e_b - hole).abs());
                }
            }
        }
    }
    nearest
}

/// One read's norm and H tables and where they sit in the class.
#[derive(Clone, Copy)]
pub(super) struct Tables<'t> {
    pub(super) class: Class,
    /// The state's own entry, or a transition's.
    pub(super) own: bool,
    /// The batch `[b0, b1)` of the class's batch axis the tables cover.
    pub(super) b0: usize,
    pub(super) b1: usize,
    pub(super) norm: &'t [f64],
    pub(super) h: &'t [f64],
    /// A one-function class's η, or none.
    pub(super) eta: Option<f64>,
}

/// What a class's finish sums into over its reads.
pub(super) struct Tally<'t> {
    /// `Σ_k N_k`.
    pub(super) norm: f64,
    /// `Σ_k N_k c_k`, a transition entry's 0.
    pub(super) energy: f64,
    /// The smallest denominator of the kept perturbers so far.
    pub(super) nearest: f64,
    /// Each perturber's amplitude, a transition entry's packed norm.
    pub(super) amplitudes: &'t mut [f64],
    /// How many of them are written.
    pub(super) written: usize,
}

/// One read's share of a class: its tables packed into perturbers
/// (Sijr's over `(r, j ≤ i)`, Srsi's over `(r ≤ s, i)`, each the sum of a
/// pair, the diagonal halved; Sir's `(i, r)` tables read over `(r, i)`),
/// each one's Δ over the batch `[b0, b1)` from the orbital energies `ec`
/// and `ev`, and PySCF's `_norm_to_energy` summed into `tally`, each
/// amplitude appended and each kept perturber's `|Δ + H / N|` (a
/// one-function class's `|Δ + η|`) taken into its `nearest`, the
/// smallest, a NaN kept; of a transition entry (not `own`), each
/// packed norm appended and summed alone.
pub(super) fn finish(
    counts: &Counts,
    ec: &[f64],
    ev: &[f64],
    read: &Tables<'_>,
    tally: &mut Tally<'_>,
) {
    let (nc, nv) = (counts.core, counts.virt);
    let Tables {
        class,
        own,
        b0,
        b1,
        norm,
        h,
        eta,
    } = *read;
    let mut add = |a: usize, b: usize, scale: f64, d: f64| {
        let n_k = scale * (norm[a] + norm[b]);
        tally.norm += n_k;
        let k = tally.written;
        tally.written += 1;
        if !own {
            tally.amplitudes[k] = n_k;
            return;
        }
        let h_k = scale * (h[a] + h[b]);
        let den = match eta {
            Some(eta) => Some(d + eta),
            None if n_k.abs() > NUMERICAL_ZERO => Some(d + h_k / n_k),
            None => None,
        };
        if let Some(den) = den {
            tally.nearest = nearer(tally.nearest, den.abs());
        }
        let c = den.map_or(0.0, |den| -1.0 / den);
        tally.energy += n_k * c;
        tally.amplitudes[k] = c;
    };
    let half = |same: bool| if same { 0.5 } else { 1.0 };
    match class {
        Class::Sijr => {
            let at = |r: usize, j: usize, i: usize| (r * nc + j) * nc + i;
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (j, &e_j) in ec.iter().enumerate() {
                    for (i, &e_i) in ec.iter().enumerate().skip(j) {
                        add(at(r, j, i), at(r, i, j), half(i == j), e_r - e_j - e_i);
                    }
                }
            }
        }
        Class::Srsi => {
            let at = |r: usize, s: usize, i: usize| (r * nv + s) * nc + i;
            for (r, &e_r) in ev.iter().enumerate() {
                for (s, &e_s) in ev.iter().enumerate().skip(r) {
                    for (i, &e_i) in ec.iter().enumerate() {
                        add(at(r, s, i), at(s, r, i), half(r == s), e_r + e_s - e_i);
                    }
                }
            }
        }
        // One perturber an element from here: the pair is the element
        // twice.
        Class::Srs => {
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (s, &e_s) in ev.iter().enumerate() {
                    let k = r * nv + s;
                    add(k, k, 0.5, e_r + e_s);
                }
            }
        }
        Class::Sij => {
            for (i, &e_i) in ec[b0..b1].iter().enumerate() {
                for (j, &e_j) in ec.iter().enumerate() {
                    let k = i * nc + j;
                    add(k, k, 0.5, -(e_i + e_j));
                }
            }
        }
        Class::Sr => {
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                add(r, r, 0.5, e_r);
            }
        }
        Class::Si => {
            for (i, &e_i) in ec[b0..b1].iter().enumerate() {
                add(i, i, 0.5, -e_i);
            }
        }
        Class::Sir => {
            let nb = b1 - b0;
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (i, &e_i) in ec.iter().enumerate() {
                    let k = i * nb + r;
                    add(k, k, 0.5, e_r - e_i);
                }
            }
        }
        Class::Sijrs => {}
    }
}

#[cfg(test)]
mod tests {
    use fb_core::testing::Seeded;

    use super::{Class, Counts, Tables, Tally, finish, nearer, sijrs_nearest};

    /// A constructed spread of `len` values in `[lo, lo + width)`, the
    /// same every run.
    fn spread(len: usize, seed: u64, (lo, width): (f64, f64)) -> Vec<f64> {
        let mut x = Seeded::lcg64(seed);
        (0..len)
            .map(|_| lo + width * (0.5 * (x.next_f64() + 1.0)))
            .collect()
    }

    /// A finish's sums before its first read, over `amplitudes`.
    fn fresh(amplitudes: &mut [f64]) -> Tally<'_> {
        Tally {
            norm: 0.0,
            energy: 0.0,
            nearest: f64::INFINITY,
            amplitudes,
            written: 0,
        }
    }

    fn relative(got: f64, want: f64) -> f64 {
        (got - want).abs() / want.abs()
    }

    /// The smallest denominator the finish reports
    /// equals a host recomputation over every kept perturber's
    /// `|Δ + H / N|`, a dropped one (`|N| ≤ 1e-14`) left out, and of a
    /// one-function class every `|Δ + η|`, at 1e-12 relative; Sijrs's
    /// merge equals the brute force over every `(i, j, a, b)`, the spectra
    /// overlapping, and a NaN is kept.
    #[test]
    fn the_smallest_denominator_is_the_walks_own() {
        let counts = Counts {
            aux: 0,
            core: 3,
            act: 2,
            virt: 4,
        };
        let (ec, ev) = (spread(3, 1, (-2.0, 1.5)), spread(4, 2, (-0.4, 1.6)));
        // Sir: perturber (r, i) at table i nb + r, Δ = ε_r − ε_i.
        let count = counts.core * counts.virt;
        let mut norm = spread(count, 3, (0.01, 0.2));
        let h = spread(count, 4, (-0.3, 0.6));
        norm[5] = 1e-15;
        let mut amplitudes = [0.0; 16];
        let mut tally = fresh(&mut amplitudes);
        let sir = Tables {
            class: Class::Sir,
            own: true,
            b0: 0,
            b1: counts.virt,
            norm: &norm,
            h: &h,
            eta: None,
        };
        finish(&counts, &ec, &ev, &sir, &mut tally);
        let nearest = tally.nearest;
        let mut want = f64::INFINITY;
        for (r, e_r) in ev.iter().enumerate() {
            for (i, e_i) in ec.iter().enumerate() {
                let k = i * counts.virt + r;
                if norm[k].abs() > 1e-14 {
                    want = want.min((e_r - e_i + h[k] / norm[k]).abs());
                }
            }
        }
        assert!(
            relative(nearest, want) < 1e-12,
            "Sir {nearest} against {want}"
        );
        // Srs as one function: every perturber (r, s) kept at ε_r + ε_s + η,
        // its norm zero and below the guard.
        let count = counts.virt * counts.virt;
        let (norm, h) = (spread(count, 7, (0.0, 0.0)), spread(count, 8, (0.0, 0.0)));
        let mut amplitudes = [0.0; 16];
        let mut tally = fresh(&mut amplitudes);
        let eta = -0.37;
        let srs = Tables {
            class: Class::Srs,
            own: true,
            b0: 0,
            b1: counts.virt,
            norm: &norm,
            h: &h,
            eta: Some(eta),
        };
        finish(&counts, &ec, &ev, &srs, &mut tally);
        let nearest = tally.nearest;
        let want = (ev.iter())
            .flat_map(|e_r| ev.iter().map(move |e_s| (e_r + e_s + eta).abs()))
            .fold(f64::INFINITY, f64::min);
        assert!(
            relative(nearest, want) < 1e-12,
            "Srs {nearest} against {want}"
        );
        // Sijrs, the virtual and core spectra overlapping.
        let (ec, ev) = (spread(5, 5, (-1.0, 1.2)), spread(6, 6, (-0.1, 1.0)));
        let mut want = f64::INFINITY;
        for e_i in &ec {
            for e_j in &ec {
                for e_a in &ev {
                    for e_b in &ev {
                        want = want.min((e_i + e_j - e_a - e_b).abs());
                    }
                }
            }
        }
        let got = sijrs_nearest(&ec, &ev);
        assert!(relative(got, want) < 1e-12, "Sijrs {got} against {want}");
        assert_eq!(sijrs_nearest(&[], &ev), f64::INFINITY);
        assert!(sijrs_nearest(&[f64::NAN], &ev).is_nan());
        assert!(nearer(f64::NAN, 1.0).is_nan() && nearer(2.0, f64::NAN).is_nan());
    }
}
