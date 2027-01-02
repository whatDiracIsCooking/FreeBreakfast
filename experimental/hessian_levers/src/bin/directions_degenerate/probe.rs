//! One product at fixed inputs, called again: over scratch left as it is,
//! over scratch written with 1.0 and with NaN, and at another plan's B.

use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, GpuResources, part, part_mut, split_at_mut};
use fb_core_gpu::turn_read;
use fb_mrpt::class::{Batch, Class};
use fb_mrpt::nevpt2::hessian_product::{pc_hessian_product, product_len, qd_pc_hessian_product};
use fb_mrpt::nevpt2::pc_adjoint::HeldPool;

use crate::relative;
use crate::step::{State, up, whole};

/// What is written over the scratch before a product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill {
    Left,
    Ones,
    Nan,
}

/// Everything a product writes, and its own plan's operands.
pub struct Room<'a, 's> {
    pub sigma: &'a mut Sigma<'s>,
    pub strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    pub vectors: &'a DeviceScratch<'s, f64>,
    /// The operands and the product.
    pub tenants: &'a mut DeviceScratch<'s, f64>,
    pub work: &'a mut DeviceScratch<'s, f64>,
    pub info: &'a mut DeviceScratch<'s, i32>,
    pub io: &'a mut Option<PinnedScratch<'s, f64>>,
    pub end: &'a mut Option<PinnedScratch<'s, f64>>,
    pub h_info: &'a mut Option<PinnedScratch<'s, i32>>,
    pub h_work: &'a mut PinnedScratch<'s, f64>,
    /// The report's slabs: as they stand, of 1.0 and of NaN.
    pub pools: [&'a HeldPool; 3],
    pub lwork: usize,
}

/// (h, B) turned by π/4 within `(p, o)`, as `terms`' `turn` turns them.
fn turned(h: &[f64], b: &[f64], (m, q): (usize, usize), [p, o]: [usize; 2]) -> [Vec<f64>; 2] {
    let (sin, cos) = std::f64::consts::FRAC_PI_4.sin_cos();
    let (mut h, mut b) = (h.to_vec(), b.to_vec());
    let rotate = |x: &mut [f64], at: &dyn Fn(usize, usize) -> usize, n: usize| {
        for rest in 0..n {
            let (ip, io) = (at(p, rest), at(o, rest));
            (x[ip], x[io]) = (cos * x[ip] + sin * x[io], cos * x[io] - sin * x[ip]);
        }
    };
    rotate(&mut h, &|i, r| i * m + r, m);
    rotate(&mut h, &|i, r| r * m + i, m);
    rotate(&mut b, &|i, r| i * m * q + r, m * q);
    rotate(&mut b, &|i, r| ((r / q) * m + i) * q + r % q, m * q);
    [h, b]
}

impl Room<'_, '_> {
    /// The product at `(h, b)` along +1 at the pair's p and −1 at its q,
    /// and each element's and class's smallest kept mode.
    fn product(
        &mut self,
        gpu: &GpuResources,
        s: &State,
        [h, b]: &[Vec<f64>; 2],
        [p, o]: [usize; 2],
        floor: f64,
        fill: Fill,
    ) -> Result<(Vec<f64>, Vec<[f64; 8]>)> {
        let (m, ny) = (s.f.n_mo(), s.vectors.len());
        let (m2, bq) = (h.len(), b.len());
        let byte_fill = |x: &mut [f64]| match fill {
            Fill::Left => (),
            Fill::Ones => x.fill(1.0),
            Fill::Nan => x.fill(f64::NAN),
        };
        // 1.0 goes up a pinned end at a time; 0xFF is a NaN a double.
        let pool = self.pools[fill as usize];
        if fill != Fill::Left {
            byte_fill(self.end.as_mut().expect("home"));
            byte_fill(self.h_work);
            self.h_info.as_mut().expect("home").fill(7);
            gpu.stream().fill(self.info, 0xFF)?;
            for region in [&mut *self.work, &mut *self.tenants] {
                if fill == Fill::Nan {
                    gpu.stream().fill(region, 0xFF)?;
                    continue;
                }
                let len = region.len();
                let step = self.io.as_ref().expect("home").len();
                let ones = vec![1.0; step];
                for at in (0..len).step_by(step) {
                    let n = step.min(len - at);
                    up(gpu, &ones[..n], &mut part_mut(region, at, n), self.io)?;
                }
            }
        }
        let (mut point, mut rest) = split_at_mut(self.tenants, m2 + bq);
        let (mut along, mut out) = split_at_mut(&mut rest, m2 + bq + m2 + ny);
        up(gpu, h, &mut point, self.io)?;
        up(gpu, b, &mut part_mut(&mut point, m2, bq), self.io)?;
        gpu.stream().zero(&mut along)?;
        let mut direction = vec![0.0; m2];
        (direction[p * (m + 1)], direction[o * (m + 1)]) = (1.0, -1.0);
        up(gpu, &direction, &mut along, self.io)?;
        let point = (part(&point, 0, m2), part(&point, m2, bq));
        let t = (
            part(&along, 0, m2),
            part(&along, m2, bq),
            part(&along, m2 + bq + m2, ny),
        );
        let z = part(&along, m2 + bq, m2);
        let settings = (Batch::Budget, floor, self.lwork);
        let len = product_len(&s.f, ny);
        let mut out = part_mut(&mut out, 0, len);
        let ends = (
            &mut *self.end,
            &mut *self.h_info,
            &mut self.h_work[..],
            pool,
        );
        let sigma = (&mut *self.sigma, self.strings);
        let vectors = whole(self.vectors);
        let kept = match &s.qd {
            None => {
                let got = pc_hessian_product(
                    gpu, &s.f, point, sigma, vectors, z, settings, t, &mut out, ends, self.work,
                    self.info,
                )?;
                vec![got.energies.classes.each_ref().map(|c| c.kept)]
            }
            Some(qd) => {
                let none = part(&along, 0, 0);
                let got = qd_pc_hessian_product(
                    gpu,
                    &s.f,
                    point,
                    sigma,
                    (&s.weights, vectors),
                    (&qd.w, z),
                    settings,
                    (t.0, t.1, t.2, None),
                    (none, none, none),
                    &mut out,
                    ends,
                    self.work,
                    self.info,
                )?;
                let walked = &got.adjoint.walked;
                walked
                    .iter()
                    .map(|e| e.classes.each_ref().map(|c| c.kept))
                    .collect()
            }
        };
        let mut got = Vec::with_capacity(len);
        while got.len() < len {
            let end = self.io.take().expect("the host end is home");
            let n = end.len().min(len - got.len());
            let end = turn_read!(gpu.stream().download(end, &part(&out, got.len(), n))?)?;
            got.extend_from_slice(&end[..n]);
            *self.io = Some(end);
        }
        Ok((got, kept))
    }

    /// The products of every pair at `floor` over `(h, b)`, each against
    /// its first call; then the worst pair's with the smallest kept modes
    /// cut one after another.
    pub fn run(
        &mut self,
        gpu: &GpuResources,
        s: &State,
        (h, b, other): (&[f64], &[f64], &[f64]),
        floor: f64,
    ) -> Result<()> {
        let (m2, bq, mq) = (h.len(), b.len(), (s.f.n_mo(), s.f.counts.aux));
        let parts = |x: &[f64], y: &[f64]| -> [f64; 3] {
            let y_at = m2 + bq;
            [0..m2, m2..y_at, y_at..y.len()].map(|r| relative(&x[r.clone()], &y[r]))
        };
        println!(
            "another plan's B: {:.1e} of its largest element, {} of {bq} elements differ",
            relative(other, b),
            b.iter().zip(other).filter(|(x, y)| x != y).count()
        );
        let mut modes: Vec<(f64, usize, Class)> = Vec::new();
        for &pair in &s.pairs {
            let (at, there) = (turned(h, b, mq, pair), turned(h, other, mq, pair));
            let (first, kept) = self.product(gpu, s, &at, pair, floor, Fill::Left)?;
            for (what, point, fill) in [
                ("(a) scratch left", &at, Fill::Left),
                ("(b) scratch 1.0", &at, Fill::Ones),
                ("(c) scratch NaN", &at, Fill::Nan),
                ("(d) another plan's B", &there, Fill::Left),
            ] {
                let (got, _) = self.product(gpu, s, point, pair, floor, fill)?;
                let same = first.iter().zip(&got).filter(|(x, y)| x == y).count();
                let [h, l, y] = parts(&got, &first);
                println!(
                    "{pair:?} {what}: h̄̇ {h:.1e}, Λ̇ {l:.1e}, ẏ {y:.1e}; {same} of {} equal",
                    first.len()
                );
            }
            if modes.is_empty() {
                for (e, classes) in kept.iter().enumerate() {
                    for (c, &v) in Class::ALL.into_iter().zip(classes) {
                        if v > 0.0 {
                            modes.push((v, e, c));
                        }
                    }
                }
                modes.sort_by(|x, y| x.0.total_cmp(&y.0));
                let named: Vec<String> = (modes.iter().take(12))
                    .map(|(v, e, c)| format!("{c:?} of element {e} {v:.2e}"))
                    .collect();
                println!("the smallest kept modes: {}", named.join(", "));
            }
        }
        // Which class: each floor just past the smallest mode the last kept.
        let pair = s.pairs[0];
        let (at, there) = (turned(h, b, mq, pair), turned(h, other, mq, pair));
        let mut floor = floor;
        for _ in 0..4 {
            let (first, kept) = self.product(gpu, s, &at, pair, floor, Fill::Left)?;
            let (got, _) = self.product(gpu, s, &there, pair, floor, Fill::Left)?;
            let [h, l, y] = parts(&got, &first);
            let (least, e, c) = (kept.iter().enumerate())
                .flat_map(|(e, k)| k.iter().zip(Class::ALL).map(move |(&v, c)| (v, e, c)))
                .filter(|x| x.0 > 0.0)
                .min_by(|x, y| x.0.total_cmp(&y.0))
                .expect("a class with a metric");
            println!(
                "floor {floor:.2e}, least kept {least:.2e} ({c:?}, element {e}): another plan's B \
                 moves h̄̇ {h:.1e}, Λ̇ {l:.1e}, ẏ {y:.1e}"
            );
            floor = 1.01 * least;
        }
        Ok(())
    }
}
