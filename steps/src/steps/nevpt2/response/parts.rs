//! `nevpt2_response`'s scratch on gpu0 by group of tenants: what
//! [`Tenants::declare`] says of the `tenants` module's layout at `debug`
//! (`docs/nevpt2_gradient.md`, "What it holds").

use fb_core_gpu::budget::{Budget, Kind, Layout};

use super::tenants::Tenants;
use crate::steps::GPU0;

/// The layout's bytes by group of tenants, each the growth of the two
/// layouts since the last mark, so the groups sum to the layouts' bytes.
#[derive(Default)]
pub(super) struct Parts {
    at: (usize, usize),
    pub(super) named: Vec<(&'static str, usize, usize)>,
}

impl Parts {
    /// No group yet, its first mark counting from `device`'s and
    /// `pinned`'s bytes: a layout laid past another step's tenants.
    pub(super) fn past(device: &Layout, pinned: &Layout) -> Parts {
        Parts {
            at: (device.bytes(), pinned.bytes()),
            named: Vec::new(),
        }
    }

    /// What `device` and `pinned` grew by since the last mark, as `name`'s,
    /// added onto a group of that name.
    pub(super) fn mark(&mut self, name: &'static str, device: &Layout, pinned: &Layout) {
        let now = (device.bytes(), pinned.bytes());
        let grown = (now.0 - self.at.0, now.1 - self.at.1);
        self.at = now;
        match self.named.iter_mut().find(|p| p.0 == name) {
            Some(p) => (p.1, p.2) = (p.1 + grown.0, p.2 + grown.1),
            None => self.named.push((name, grown.0, grown.1)),
        }
    }
}

impl Tenants {
    /// Declares the layout on gpu0, the device and the pinned scratch, and
    /// says at `debug` what each group of tenants takes of it, the
    /// Lagrangian's largest by name and its one scratch by user
    /// ([`fb_mcscf::nevpt2::lagrangian::Spans::parts`]), in GiB.
    pub(in crate::steps) fn declare(&self, budget: &Budget<'_>) {
        budget.scratch(GPU0, Kind::Device, self.device.bytes());
        budget.scratch(GPU0, Kind::Pinned, self.pinned.bytes());
        let gib = |bytes: usize| bytes as f64 / f64::from(1u32 << 30);
        let of = |kind: fn(&(&str, usize, usize)) -> usize| {
            let named = self.parts.iter().filter(|p| kind(p) > 0);
            let named = named.map(|p| format!("{} {:.3}", p.0, gib(kind(p))));
            named.collect::<Vec<_>>().join(", ")
        };
        let inner = self
            .lagrangian
            .parts()
            .map(|(name, len)| format!("{name} {:.3}", gib(len * size_of::<f64>())));
        log::debug!(
            "nevpt2_response: gpu0's scratch, device {:.3} GiB: {}; the Lagrangian's {}, {}, \
             {} and its one scratch the most of {}; pinned {:.3} GiB: {}",
            gib(self.device.bytes()),
            of(|p| p.1),
            inner[0],
            inner[1],
            inner[2],
            inner[3..].join(", "),
            gib(self.pinned.bytes()),
            of(|p| p.2),
        );
    }
}
