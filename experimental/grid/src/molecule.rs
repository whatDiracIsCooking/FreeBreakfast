//! A molecule's grid, as `pyscf.dft.gen_grid` builds it before
//! `Grids.build` sorts and pads it: each atom's
//! [`AtomicGrid`](crate::atomic::AtomicGrid) moved onto its nucleus, each
//! point's weight its stamp weight times its parent's Becke weight
//! `w_A(r) = P_A(r) / Σ_B P_B(r)` ([`Becke`](crate::becke::Becke)), the cell
//! products by the grid's [`Scheme`](crate::becke::Scheme). The partition is
//! PySCF's, unscreened, unless the grid is built by
//! [`MolecularGrid::screened`](crate::molecule::MolecularGrid::screened).
//!
//! One stamp is built per distinct element, as the SAD stamps are: a
//! molecule pays for its elements, not its atoms. The atoms are in input
//! order and each atom's points in its stamp's order, never sorted. The
//! build is parallel over atoms and over each atom's points on the caller's
//! rayon pool, and each point's weight is computed alone, with nothing
//! reduced across threads, so the grid does not depend on the thread count.
//!
//! A grid can be cut down to a subset of its points
//! ([`MolecularGrid::restricted`](crate::molecule::MolecularGrid::restricted)), each kept point riding on its parent
//! with its own stamp offset and volume: what the SSF difference tests of
//! `tests/response.rs` integrate on, the subset fixed at the reference
//! geometry and taken unchanged at every displaced one.

use std::ops::Range;

use fb_core::error_handling::Result;
use rayon::prelude::*;

use crate::atomic::AtomicGrid;
use crate::becke::{Becke, Scheme, cell_sum, check_screen, screen};
use crate::becke_d1::Riding;

/// A molecule's grid at one level, the points of atom A at `ranges[A]`.
#[derive(Clone, Debug)]
pub struct MolecularGrid {
    /// The level, 0 to 9.
    pub level: usize,
    /// The partition's pair factor.
    pub scheme: Scheme,
    /// The partition's density screen τ ([`crate::becke`]'s module doc), 0
    /// for none.
    pub screen: f64,
    /// The nuclei's charges, in input order.
    pub charges: Vec<u32>,
    /// The nuclei in bohr, in input order.
    pub nuclei: Vec<[f64; 3]>,
    /// The points in bohr: atom by atom, each in its stamp's order.
    pub points: Vec<[f64; 3]>,
    /// One volume per point in bohr³: its stamp weight times its parent's
    /// Becke weight.
    pub weights: Vec<f64>,
    /// Each atom's points, contiguous and in input order.
    pub ranges: Vec<Range<usize>>,
    /// One grid per distinct element, in order of first appearance.
    stamps: Vec<AtomicGrid>,
    /// Each atom's index into `stamps`.
    stamp_of: Vec<usize>,
    /// Each point's index into its parent's stamp.
    index: Vec<usize>,
}

impl MolecularGrid {
    /// The grid at `level` of nuclei `charges` at `nuclei` (bohr),
    /// partitioned by `scheme`, each element's stamp as [`AtomicGrid::new`]
    /// builds it.
    ///
    /// # Errors
    ///
    /// [`AtomicGrid::new`]'s for the first element it refuses, or
    /// [`Becke::new`]'s.
    ///
    /// # Panics
    ///
    /// As [`Becke::new`]: if the two lengths differ or two nuclei coincide.
    pub fn new(charges: &[u32], nuclei: &[[f64; 3]], level: usize, scheme: Scheme) -> Result<Self> {
        Self::screened(charges, nuclei, level, scheme, 0.0)
    }

    /// [`new`](Self::new) under the density screen at `tau`
    /// ([`crate::becke`]'s module doc): the same points, each weight over
    /// the nuclei kept at it; at 0 [`new`](Self::new)'s own.
    ///
    /// The weights' first derivatives, and so the gradients, take a screened
    /// grid ([`crate::becke_d1`]); the second and third derivatives refuse
    /// it, being the exact partition's.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    ///
    /// # Panics
    ///
    /// As [`new`](Self::new), and [`check_screen`]'s.
    pub fn screened(
        charges: &[u32],
        nuclei: &[[f64; 3]],
        level: usize,
        scheme: Scheme,
        tau: f64,
    ) -> Result<Self> {
        check_screen(tau, nuclei.len());
        let becke = Becke::new(charges, nuclei, scheme)?;
        let mut stamps: Vec<AtomicGrid> = Vec::new();
        let mut stamp_of = Vec::with_capacity(charges.len());
        for &z in charges {
            let s = match stamps.iter().position(|s| s.z == z) {
                Some(s) => s,
                None => {
                    stamps.push(AtomicGrid::new(z, level)?);
                    stamps.len() - 1
                }
            };
            stamp_of.push(s);
        }

        let mut ranges = Vec::with_capacity(charges.len());
        let mut next = 0;
        for &s in &stamp_of {
            let n = stamps[s].points.len();
            ranges.push(next..next + n);
            next += n;
        }
        let mut points = vec![[0.0; 3]; next];
        let mut weights = vec![0.0; next];
        let index = ranges.iter().flat_map(|r| 0..r.len()).collect();

        // Each atom's block of the two outputs, split off in input order.
        let mut blocks = Vec::with_capacity(charges.len());
        let (mut p_rest, mut w_rest) = (points.as_mut_slice(), weights.as_mut_slice());
        for range in &ranges {
            let (p, p_tail) = p_rest.split_at_mut(range.len());
            let (w, w_tail) = w_rest.split_at_mut(range.len());
            blocks.push((p, w));
            (p_rest, w_rest) = (p_tail, w_tail);
        }

        let natm = nuclei.len();
        blocks
            .into_par_iter()
            .enumerate()
            .for_each(|(a, (p_block, w_block))| {
                let stamp = &stamps[stamp_of[a]];
                let nucleus = nuclei[a];
                p_block
                    .par_iter_mut()
                    .zip(w_block.par_iter_mut())
                    .zip(stamp.points.par_iter().zip(&stamp.weights))
                    .for_each_init(
                        || (vec![0.0; natm], vec![0.0; natm]),
                        |(distances, products), ((point, weight), (s, &volume))| {
                            *point = [nucleus[0] + s[0], nucleus[1] + s[1], nucleus[2] + s[2]];
                            becke.distances(*point, distances);
                            becke.cell_products(distances, products);
                            screen(products, tau);
                            *weight = volume * (products[a] / cell_sum(products));
                        },
                    );
            });

        Ok(Self {
            level,
            scheme,
            screen: tau,
            charges: charges.to_vec(),
            nuclei: nuclei.to_vec(),
            points,
            weights,
            ranges,
            stamps,
            stamp_of,
            index,
        })
    }

    /// The grid of the points `i` with `keep[i]`, in order: each kept
    /// point's position, weight, parent and stamp offset are its own, and
    /// each atom's kept points are again contiguous at `ranges[A]`. The
    /// points of two grids of the same charges and level correspond by
    /// index, whatever the nuclei, so one `keep` restricts every displaced
    /// grid of a difference to the same points: what the SSF difference
    /// tests of `tests/response.rs` integrate on.
    ///
    /// # Panics
    ///
    /// If `keep` is not one flag per point.
    pub fn restricted(&self, keep: &[bool]) -> Self {
        assert_eq!(keep.len(), self.points.len(), "one flag per point");
        let mut out = Self {
            points: Vec::new(),
            weights: Vec::new(),
            ranges: Vec::with_capacity(self.ranges.len()),
            index: Vec::new(),
            ..self.clone()
        };
        for range in &self.ranges {
            let start = out.points.len();
            for i in range.clone().filter(|&i| keep[i]) {
                out.points.push(self.points[i]);
                out.weights.push(self.weights[i]);
                out.index.push(self.index[i]);
            }
            out.ranges.push(start..out.points.len());
        }
        out
    }

    /// Every point as it rides on its parent, and its stamp volume, in the
    /// grid's order: what the weights' second and third derivatives are
    /// taken over.
    ///
    /// # Panics
    ///
    /// If the grid is screened: those derivatives are the exact
    /// partition's.
    pub(crate) fn riding(&self) -> (Vec<Riding>, Vec<f64>) {
        assert!(
            self.screen == 0.0,
            "a screened grid's weights have first derivatives alone"
        );
        self.riding_screened()
    }

    /// [`riding`](Self::riding) of a grid at any screen, for a caller that
    /// takes the lists at the grid's `screen` too.
    pub(crate) fn riding_screened(&self) -> (Vec<Riding>, Vec<f64>) {
        let mut riding = Vec::with_capacity(self.points.len());
        let mut volumes = Vec::with_capacity(self.points.len());
        for (parent, range) in self.ranges.iter().enumerate() {
            let stamp = self.stamp(parent);
            for &j in &self.index[range.clone()] {
                riding.push(Riding {
                    parent,
                    offset: stamp.points[j],
                });
                volumes.push(stamp.weights[j]);
            }
        }
        (riding, volumes)
    }

    /// Atom `atom`'s stamp: point `ranges[atom].start + j` is
    /// `nuclei[atom] + stamp(atom).points[j]`, so the stamp's points are the
    /// offsets the points were built from, each from its parent (of a grid
    /// [`MolecularGrid::new`] built; a [`restricted`](Self::restricted)
    /// one keeps a subset of them).
    pub fn stamp(&self, atom: usize) -> &AtomicGrid {
        &self.stamps[self.stamp_of[atom]]
    }
}
