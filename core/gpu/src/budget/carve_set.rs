//! The byte ranges carved from one run of memory, kept apart: a lease's
//! record of one region (`Lease::carve`), and a buffer's of its allocation
//! (`Tenancy`). The caller holds it under its own lock and names what met
//! in its own panic.

#![forbid(unsafe_code)]

/// The live carves of one run of bytes, each `begin..end`, no two meeting.
#[derive(Debug, Default)]
pub(crate) struct CarveSet(Vec<(usize, usize)>);

impl CarveSet {
    /// The recorded range `range` meets, if any.
    pub(crate) fn meets(&self, (begin, end): (usize, usize)) -> Option<(usize, usize)> {
        self.0.iter().copied().find(|&(b, e)| begin < e && b < end)
    }

    /// Record `range`.
    ///
    /// # Errors
    /// The recorded range it meets, recording nothing.
    pub(crate) fn insert(&mut self, range: (usize, usize)) -> Result<(), (usize, usize)> {
        if let Some(met) = self.meets(range) {
            return Err(met);
        }
        self.0.push(range);
        Ok(())
    }

    /// Clear the record of `range`, if it is one.
    pub(crate) fn remove(&mut self, range: (usize, usize)) {
        if let Some(i) = self.0.iter().position(|&r| r == range) {
            self.0.swap_remove(i);
        }
    }

    /// Whether every record is a non-empty run of `0..bytes`.
    pub(crate) fn within(&self, bytes: usize) -> bool {
        self.0.iter().all(|&(b, e)| b < e && e <= bytes)
    }
}
