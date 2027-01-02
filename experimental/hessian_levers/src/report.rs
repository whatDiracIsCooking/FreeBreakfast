//! The row a prototype's page is made of.

use fb_core::error_handling::Result;

/// One measurement: a case under a variant, today's among them. Device
/// bytes and counts come first, since they carry to another card.
#[derive(Clone, Debug, Default)]
pub struct Row {
    /// The molecule, method and size.
    pub case: String,
    /// `today`, or the lever's setting.
    pub variant: String,
    /// The bytes held on a card through the measured part, and its
    /// scratch's peak.
    pub device: (u64, u64),
    /// The host's bytes, pinned and heap together.
    pub host: u64,
    /// The operations, by name: products, sigmas, J/K passes, walks,
    /// flops.
    pub counts: Vec<(&'static str, f64)>,
    /// Seconds to the device's end of the work.
    pub seconds: f64,
    /// The largest difference from today's, relative to today's largest
    /// element; `None` on today's row.
    pub error: Option<f64>,
}

/// `rows` as the markdown table every page holds.
#[must_use]
pub fn table(rows: &[Row]) -> String {
    let mib = |b: u64| format!("{:.1}", b as f64 / f64::from(1 << 20));
    let mut out = String::from(
        "| Case | Variant | Device held, MiB | Device scratch, MiB | Host, MiB | Counts | \
         Seconds | Error |\n|---|---|---|---|---|---|---|---|\n",
    );
    for r in rows {
        let counts: Vec<String> = (r.counts.iter())
            .map(|(name, n)| match n.abs() < 1e7 {
                true => format!("{name} {n}"),
                false => format!("{name} {n:.3e}"),
            })
            .collect();
        out += &format!(
            "| {} | {} | {} | {} | {} | {} | {:.3} | {} |\n",
            r.case,
            r.variant,
            mib(r.device.0),
            mib(r.device.1),
            mib(r.host),
            counts.join(", "),
            r.seconds,
            r.error.map_or("—".into(), |e| format!("{e:.1e}")),
        );
    }
    out
}

/// The line over a page's table: the card, and the checkout's commit,
/// marked where the tree has changes.
///
/// # Errors
/// The runtime's, for a card it cannot name.
pub fn provenance() -> Result<String> {
    let commit = std::process::Command::new("git")
        .args(["describe", "--always", "--dirty", "--exclude=*"])
        .current_dir(crate::repository())
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map_or_else(
            || "an unknown commit".into(),
            |o| String::from_utf8_lossy(&o.stdout).trim().to_owned(),
        );
    Ok(format!("{}, {commit}", fb_core_gpu::device::name(0)?))
}
