//! Finishes a batch on the host: its energy, amplitudes and poles from `y`, and a bra's coupling.

use std::ops::Range;

use fb_core::primitives::max_abs;

use super::super::sc::EnergyInputs;
use super::poles::Poles;
use crate::class::{Class, tuples};
use crate::integrals::Counts;

/// One read's share of a class: its `y` rows (Srsi's exchange rows after
/// them), each tuple's Δ over the batch `[b0, b1)`, the class's sum
/// `−c Σ_k y_tk² / (λ_k + Δ_t)` (Sijr's and Srsi's `2 y_t² − y_t y_t′`)
/// added into `energy`, each amplitude appended to `g` where one is given
/// (a walk backwards keeps none) and each mode added to `poles`.
#[expect(
    clippy::too_many_arguments,
    reason = "the class, its read and what it sums into"
)]
pub(in crate::nevpt2) fn finish(
    counts: &Counts,
    inputs: &EnergyInputs<'_>,
    class: Class,
    (b0, b1): (usize, usize),
    y: &[f64],
    lambda: &[f64],
    energy: &mut f64,
    g: Option<&mut Vec<f64>>,
    poles: &mut Poles,
) {
    let energies = (inputs.e_core, inputs.e_virt);
    let mut push = g.map(|g| move |_: usize, _: usize, v: f64| g.push(v));
    let push = push
        .as_mut()
        .map(|p| p as &mut dyn FnMut(usize, usize, f64));
    finish_over(
        counts,
        energies,
        class,
        (b0, b1),
        y,
        lambda,
        energy,
        push,
        None,
        poles,
    );
}

/// [`finish`] over the orbital energies `(e_core, e_virt)`, each
/// amplitude handed to `g` as `(t, k, g_tk)`, `t` the tuple within the
/// batch, and, with a bra's `y` rows `bra.0` (the module's "A transition
/// entry"), its coupling `−c Σ_tk y_{bra,tk} g_tk` (Sijr's and Srsi's
/// `−Σ_tk y_{bra,tk} (2 g_tk − g_t′k)`, the partner's amplitude from its
/// own row and the tuple's Δ, which it shares) added into `bra.1`. A
/// mode `poles` holds dead ([`Poles::uniform`]) adds nothing, its
/// amplitude 0.
#[expect(clippy::too_many_arguments, reason = "finish's, and the bra")]
pub(crate) fn finish_over(
    counts: &Counts,
    energies: (&[f64], &[f64]),
    class: Class,
    batch: (usize, usize),
    y: &[f64],
    lambda: &[f64],
    energy: &mut f64,
    g: Option<&mut dyn FnMut(usize, usize, f64)>,
    bra: Option<(&[f64], &mut f64)>,
    poles: &mut Poles,
) {
    finish_shifted(
        counts, energies, class, batch, y, lambda, energy, g, bra, None, poles,
    );
}

/// [`finish_over`] with each denominator `D = λ_k + Δ_t` moved by a
/// shift `σ(D)` where `shift` gives one (`docs/caspt2.md`, "The
/// shifts"): the energy, the amplitudes, the bra's coupling and `poles`
/// read `D + σ(D)`, and `c σ(D) g_tk²` (Sijr's and Srsi's
/// `σ(D) (2 g_tk² − g_tk g_t′k)`) is added into the shift's sum.
#[expect(
    clippy::too_many_arguments,
    reason = "its callers are outside this file group"
)]
pub(crate) fn finish_shifted(
    counts: &Counts,
    (ec, ev): (&[f64], &[f64]),
    class: Class,
    (b0, b1): (usize, usize),
    y: &[f64],
    lambda: &[f64],
    energy: &mut f64,
    g: Option<&mut dyn FnMut(usize, usize, f64)>,
    bra: Option<(&[f64], &mut f64)>,
    shift: Option<(&dyn Fn(f64) -> f64, &mut f64)>,
    poles: &mut Poles,
) {
    let mut sums = Sums {
        y,
        lambda,
        energy,
        g,
        bra,
        shift,
        poles,
    };
    walk_tuples(counts, ec, ev, class, b0..b1, |t, partner, c, delta| {
        sums.add(t, partner, c, delta);
    });
}

/// What a batch's finish reads and sums into.
struct Sums<'s, 'g> {
    /// The batch's `y` rows, `lambda.len()` a tuple.
    y: &'s [f64],
    lambda: &'s [f64],
    energy: &'s mut f64,
    /// What takes each amplitude, `(t, k, g_tk)`.
    g: Option<&'g mut (dyn FnMut(usize, usize, f64) + 'g)>,
    /// A bra's `y` rows and its coupling's sum.
    bra: Option<(&'s [f64], &'s mut f64)>,
    /// A shift `σ(D)` and its sum.
    shift: Option<(&'s (dyn Fn(f64) -> f64 + 's), &'s mut f64)>,
    poles: &'s mut Poles,
}

impl Sums<'_, '_> {
    /// Adds the modes of tuple `t` at `c` and Δ `delta`, `partner` its exchange partner's row.
    fn add(&mut self, t: usize, partner: Option<usize>, c: f64, delta: f64) {
        let (y, lambda) = (self.y, self.lambda);
        let m = lambda.len();
        let row = |t: usize| &y[t * m..(t + 1) * m];
        let own = row(t);
        let partner = partner.map(row);
        let scale = max_abs(own).max(partner.map_or(0.0, max_abs));
        let mut coupled = 0.0;
        for (k, (&yk, &l)) in own.iter().zip(lambda).enumerate() {
            if !self.poles.live(yk, partner.map(|p| p[k]), scale) {
                if let Some(g) = self.g.as_deref_mut() {
                    g(t, k, 0.0);
                }
                continue;
            }
            let mut den = l + delta;
            let sigma = self.shift.as_ref().map(|(sigma, _)| sigma(den));
            if let Some(sigma) = sigma {
                den += sigma;
            }
            *self.energy -= match partner {
                Some(p) => (2.0 * yk * yk - yk * p[k]) / den,
                None => c * yk * yk / den,
            };
            let gk = yk / den;
            if let (Some(sigma), Some((_, sum))) = (sigma, self.shift.as_mut()) {
                **sum += sigma
                    * match partner {
                        Some(p) => 2.0 * gk * gk - gk * p[k] / den,
                        None => c * gk * gk,
                    };
            }
            if let Some(g) = self.g.as_deref_mut() {
                g(t, k, gk);
            }
            self.poles.add(den, gk);
            if let Some((yb, _)) = &self.bra {
                coupled -= yb[t * m + k]
                    * match partner {
                        Some(p) => 2.0 * gk - p[k] / den,
                        None => c * gk,
                    };
            }
        }
        if let Some((_, sum)) = self.bra.as_mut() {
            **sum += coupled;
        }
    }
}

/// Walks the tuples of the batch `rows` in the class's order.
///
/// Each is handed as its row in the batch's `y`, its exchange partner's
/// row where the class pairs, its `c` and its Δ.
fn walk_tuples(
    counts: &Counts,
    ec: &[f64],
    ev: &[f64],
    class: Class,
    rows: Range<usize>,
    mut add: impl FnMut(usize, Option<usize>, f64, f64),
) {
    let (nc, nv) = (counts.core, counts.virt);
    let (b0, b1) = (rows.start, rows.end);
    match class {
        Class::Sijr => {
            let at = |r: usize, j: usize, i: usize| (r * nc + j) * nc + i;
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (j, &e_j) in ec.iter().enumerate() {
                    for (i, &e_i) in ec.iter().enumerate() {
                        add(at(r, j, i), Some(at(r, i, j)), 1.0, e_r - e_j - e_i);
                    }
                }
            }
        }
        Class::Srsi => {
            let exchange = (b1 - b0) * nv * nc;
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (s, &e_s) in ev.iter().enumerate() {
                    for (i, &e_i) in ec.iter().enumerate() {
                        let t = (r * nv + s) * nc + i;
                        add(t, Some(exchange + t), 1.0, e_r + e_s - e_i);
                    }
                }
            }
        }
        Class::Srs => {
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (s, &e_s) in ev.iter().enumerate() {
                    add(r * nv + s, None, 0.5, e_r + e_s);
                }
            }
        }
        Class::Sij => {
            for (i, &e_i) in ec[b0..b1].iter().enumerate() {
                for (j, &e_j) in ec.iter().enumerate() {
                    add(i * nc + j, None, 0.5, -(e_i + e_j));
                }
            }
        }
        Class::Sr => {
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                add(r, None, 1.0, e_r);
            }
        }
        Class::Si => {
            for (i, &e_i) in ec[b0..b1].iter().enumerate() {
                add(i, None, 1.0, -e_i);
            }
        }
        Class::Sir => {
            for (r, &e_r) in ev[b0..b1].iter().enumerate() {
                for (i, &e_i) in ec.iter().enumerate() {
                    add(r * nc + i, None, 1.0, e_r - e_i);
                }
            }
        }
        Class::Sijrs => {}
    }
}

/// One read's share of a transition entry's coupling against the ket's
/// amplitudes `g` (`m` modes a perturber, the tuples in the module's
/// order): `−c Σ_tk y_tk g_tk` over the batch `[b0, b1)`, Sijr's and
/// Srsi's `−Σ_tk y_tk (2 g_tk − g_t′k)`, t′ the exchange partner, (r, i, j)
/// of (r, j, i) and (s, r, i) of (r, s, i).
pub(super) fn couple(
    counts: &Counts,
    class: Class,
    (b0, b1): (usize, usize),
    y: &[f64],
    m: usize,
    g: &[f64],
) -> f64 {
    let (nc, nv) = (counts.core, counts.virt);
    let first = b0 * tuples(class, counts, 1);
    let count = (b1 - b0) * tuples(class, counts, 1);
    let dot =
        |t: usize, at: &dyn Fn(usize) -> f64| -> f64 { (0..m).map(|k| y[t * m + k] * at(k)).sum() };
    let gk = |t: usize, k: usize| g[t * m + k];
    let mut sum = 0.0;
    for t in 0..count {
        sum -= match class {
            Class::Sijr => {
                // t = (r, j, i) globally; its partner (r, i, j).
                let (r, j, i) = ((first + t) / (nc * nc), (t / nc) % nc, t % nc);
                let own = first + t;
                let partner = (r * nc + i) * nc + j;
                dot(t, &|k| 2.0 * gk(own, k) - gk(partner, k))
            }
            Class::Srsi => {
                // t = (r, s, i) globally; its partner (s, r, i).
                let at = first + t;
                let (r, s, i) = (at / (nv * nc), (at / nc) % nv, at % nc);
                let partner = (s * nv + r) * nc + i;
                dot(t, &|k| 2.0 * gk(at, k) - gk(partner, k))
            }
            Class::Srs | Class::Sij => 0.5 * dot(t, &|k| gk(first + t, k)),
            _ => dot(t, &|k| gk(first + t, k)),
        };
    }
    sum
}
