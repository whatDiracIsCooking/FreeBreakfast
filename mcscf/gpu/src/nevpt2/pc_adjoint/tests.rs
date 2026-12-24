//! Srsi's finish and terms on the device against the host loops they
//! replace (tier 4), at seeded inputs in three small shapes, one with no
//! bra and one at m = 1, walked in batches of three virtual orbitals:
//! every written row is the host's to the bit; the energy is within
//! `n u Σ|terms|` of [`finish_over`]'s, `n` its two terms a live mode, and
//! the poles and the live count are equal, under [`Poles::new`] and
//! [`Poles::uniform`]; the bars' and couplings' running sums over the
//! walk are within `n u Σ|terms|` of [`Terms::walk`]'s, `n` the `m + 1`
//! terms of each tuple a sum adds. In each batch tuple 0's rows are zero,
//! tuple 1's direct row is zero beside a live exchange row, and in the
//! uniform walk every third tuple has one mode at round-off.
//!
//! The case is the library's unit test, not one of `tests/device/`: the
//! host loops are the module's own, not the crate's API.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a test builds its inputs on the plain heap and reads its results back on the host: the harness allocates and waits, not a step's body"
)]

use fb_ci::srsi;
use fb_core_gpu::budget::{Backing, Budget, Caps, DeviceBuf, Ledger};
use fb_core_gpu::device::{GpuResources, Stream, part, part_mut};

use super::{Terms, deltas};
use crate::nevpt2::integrals::Counts;
use crate::nevpt2::pc::{Poles, finish_over};
use crate::nevpt2::sc::Class;
use crate::nevpt2::sc_adjoint::tests::{bits, uniform};

/// The unit round-off.
const U: f64 = f64::EPSILON / 2.0;

/// The virtual orbitals a batch walks.
const WIDTH: usize = 3;

/// `values` on GPU 0.
fn upload(budget: &Budget<'_>, stream: &Stream, values: &[f64]) -> DeviceBuf<f64> {
    let len = values.len().max(1);
    let mut buf = budget.device::<f64>(0, len);
    let mut staged = budget.pinned::<f64>(0, len);
    staged[..values.len()].copy_from_slice(values);
    drop(stream.upload(&mut buf, staged).unwrap().sync().unwrap());
    buf
}

/// The first `len` doubles of `of`, read back.
fn read(budget: &Budget<'_>, stream: &Stream, of: &DeviceBuf<f64>, len: usize) -> Vec<f64> {
    let end = budget.pinned::<f64>(0, len.max(1));
    let end = stream
        .download(end, &part(of, 0, len))
        .unwrap()
        .sync()
        .unwrap();
    end[..len].to_vec()
}

/// `n` seeded doubles in `[lo, hi)`.
fn within(seed: u64, n: usize, (lo, hi): (f64, f64)) -> Vec<f64> {
    uniform(seed, n)
        .into_iter()
        .map(|x| lo + (hi - lo) * (x + 1.0) / 2.0)
        .collect()
}

/// A batch's direct and exchange rows and each bra's, at `seed`, with
/// tuple 0's rows zero, tuple 1's direct row zero and, with `dead`, one
/// mode of every third tuple at round-off.
fn rows_of(seed: u64, (count, m, nbra): (usize, usize, usize), dead: bool) -> Vec<f64> {
    let rows = count * m;
    let mut y = within(seed, (2 + nbra) * rows, (-0.01, 0.01));
    for share in 0..2 + nbra {
        y[share * rows..share * rows + m.min(rows)].fill(0.0);
    }
    if count > 1 {
        y[m..2 * m].fill(0.0);
    }
    if dead {
        for t in (2..count).step_by(3) {
            y[t * m] = 1e-19;
            y[rows + t * m] = -1e-19;
        }
    }
    y
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn srsi_finish_and_terms_on_the_device_are_the_host_loops() {
    fb_core_gpu::check_library().unwrap();
    fb_ci::check_library().unwrap();
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);
    let budget = ledger.budget("test");
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let stream = gpu.stream();
    for (shape, &(nc, nv, m, nbra)) in [(5, 7, 6, 1), (3, 4, 40, 2), (2, 9, 1, 0)]
        .iter()
        .enumerate()
    {
        let counts = Counts {
            aux: 0,
            core: nc,
            act: 1,
            virt: nv,
        };
        let salt = 1000 * (shape as u64 + 1);
        let ec = within(salt, nc, (-15.746, -0.506));
        let ev = within(salt + 1, nv, (0.0686, 3.363));
        let lambda = within(salt + 2, m, (-0.568, 0.209));
        let (ec_d, ev_d, lambda_d) = (
            upload(&budget, stream, &ec),
            upload(&budget, stream, &ev),
            upload(&budget, stream, &lambda),
        );
        let terms = 1 + nbra;
        let sums_len = srsi::sums_len((nc, nv), nbra);
        let mut sums = upload(&budget, stream, &vec![0.0; sums_len]);
        let mut partials = budget.device::<f64>(0, srsi::finish_workspace_len((nc, nv), WIDTH));
        let mut fields = budget.device::<f64>(0, srsi::FINISH_FIELDS);
        let (mut core_bar, mut virt_bar) = (vec![0.0; terms * nc], vec![0.0; terms * nv]);
        let mut couplings = vec![0.0; nbra];
        let mut b0 = 0;
        while b0 < nv {
            let b1 = (b0 + WIDTH).min(nv);
            let at = format!("shape {shape} batch [{b0}, {b1})");
            let count = (b1 - b0) * nv * nc;
            let rows = count * m;
            for dead in [false, true] {
                let poles_of = || {
                    if dead {
                        Poles::uniform(2 * m)
                    } else {
                        Poles::new()
                    }
                };
                let y = rows_of(salt + 10 + b0 as u64, (count, m, 0), dead);
                let y_d = upload(&budget, stream, &y);
                let (mut energy, mut host) = (0.0, poles_of());
                let energies = (&ec[..], &ev[..]);
                let batch = (b0, b1);
                finish_over(
                    &counts,
                    energies,
                    Class::Srsi,
                    batch,
                    &y,
                    &lambda,
                    &mut energy,
                    None,
                    None,
                    &mut host,
                );
                let mut live = 0;
                for t in 0..count {
                    let (own, partner) = (&y[t * m..][..m], &y[rows + t * m..][..m]);
                    let scale = own
                        .iter()
                        .chain(partner)
                        .fold(0.0_f64, |a, x| a.max(x.abs()));
                    live += (0..m)
                        .filter(|&k| host.live(own[k], Some(partner[k]), scale))
                        .count();
                }
                srsi::finish(
                    &gpu,
                    (nc, nv),
                    batch,
                    &part(&y_d, 0, 2 * rows),
                    &part(&lambda_d, 0, m),
                    (&part(&ec_d, 0, nc), &part(&ev_d, 0, nv)),
                    poles_of().dead(),
                    &mut partials,
                    &mut fields,
                )
                .unwrap();
                let f = read(&budget, stream, &fields, srsi::FINISH_FIELDS);
                let mut device = poles_of();
                device.merge((f[3], f[4]), (f[5], f[6]), f[7]);
                let bar = 2.0 * f[2] * U * f[1];
                assert!(
                    (-f[0] - energy).abs() <= bar,
                    "{at}, dead {dead}: the energy {:e} on the device against {energy:e}, past {bar:e}",
                    -f[0]
                );
                assert_eq!(f[2], live as f64, "{at}, dead {dead}: the live count");
                let (got, want) = (device.bounds(), host.bounds());
                assert_eq!(
                    (got.0.to_bits(), got.1.to_bits(), got.2.to_bits()),
                    (want.0.to_bits(), want.1.to_bits(), want.2.to_bits()),
                    "{at}, dead {dead}: the poles {got:?} on the device against {want:?}"
                );
            }

            // The terms over the batch's rows and each bra's.
            let all = rows_of(salt + 20 + b0 as u64, (count, m, nbra), false);
            let (y, ys) = all.split_at(2 * rows);
            let (y_d, ys_d) = (upload(&budget, stream, y), upload(&budget, stream, ys));
            let (mut g, mut gb) = (vec![0.0; rows], vec![0.0; nbra * rows]);
            let (mut p, mut q, mut w) = (vec![0.0; rows], vec![0.0; nbra * rows], vec![0.0; rows]);
            Terms {
                g: &mut g,
                gb: &mut gb,
                p: &mut p,
                q: &mut q,
                w: &mut w,
                ys,
                couplings: &mut couplings,
                core_bar: &mut core_bar,
                virt_bar: &mut virt_bar,
            }
            .walk(&counts, (&ec, &ev), Class::Srsi, (b0, b1), y, &lambda);
            let mut delta = vec![0.0; count];
            deltas((&ec, &ev), Class::Srsi, (b0, b1), &mut delta);
            let mut a_terms = budget.device::<f64>(0, terms * rows);
            let mut y_terms = budget.device::<f64>(0, terms * rows);
            let mut w_d = budget.device::<f64>(0, rows);
            let mut delta_d = budget.device::<f64>(0, count);
            let mut dots = budget.device::<f64>(0, srsi::dots_len(count, nbra));
            srsi::terms(
                &gpu,
                (nc, nv),
                (b0, b1),
                nbra,
                (&part(&y_d, 0, 2 * rows), &part(&ys_d, 0, nbra * rows)),
                &part(&lambda_d, 0, m),
                (&part(&ec_d, 0, nc), &part(&ev_d, 0, nv)),
                (&mut a_terms, &mut y_terms),
                (&mut w_d, &mut delta_d),
                &mut dots,
                &mut part_mut(&mut sums, 0, sums_len),
            )
            .unwrap();
            let want_a: Vec<f64> = g.iter().chain(&gb).copied().collect();
            let want_y: Vec<f64> = p.iter().chain(&q).copied().collect();
            for (what, of, len, want) in [
                ("a's terms", &a_terms, terms * rows, &want_a),
                ("ȳ's terms", &y_terms, terms * rows, &want_y),
                ("w", &w_d, rows, &w),
                ("Δ", &delta_d, count, &delta),
            ] {
                let got = read(&budget, stream, of, len);
                assert_eq!(bits(&got), bits(want), "{at}: {what} on the device");
            }
            b0 = b1;
        }

        // The walk's sums: core i adds nv² tuples, virtual v 2 nv nc and
        // a coupling every one, nv² nc.
        let got = read(&budget, stream, &sums, sums_len);
        let (signed, scale) = got.split_at(sums_len / 2);
        let want: Vec<f64> = core_bar
            .iter()
            .chain(&virt_bar)
            .chain(&couplings)
            .copied()
            .collect();
        for (e, (&x, &want)) in signed.iter().zip(&want).enumerate() {
            let added = if e < terms * nc {
                nv * nv
            } else if e < terms * (nc + nv) {
                2 * nv * nc
            } else {
                nv * nv * nc
            };
            let bar = ((m + 1) * added) as f64 * U * scale[e];
            assert!(
                (x - want).abs() <= bar,
                "shape {shape}: sum {e} {x:e} on the device against {want:e}, past {bar:e}"
            );
        }
        assert!(
            signed.iter().any(|&x| x != 0.0),
            "shape {shape}: the sums are not all zero"
        );
    }
}
