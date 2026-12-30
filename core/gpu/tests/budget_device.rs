//! The budget on a card (tier 4): caps read from device 0, an `Output`'s
//! device and pinned buffers, a step's scratch of both kinds and the
//! handle workspace allocated by finish, and a round trip through
//! them on a stream; and tenants of an `Output`'s own buffers in a ring of
//! two, and one leaked with its copy's `Pending`.

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![expect(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use fb_core_gpu::budget::{Backing, Caps, DeviceTenant, Kind, Layout, Ledger, PinnedTenant, Span};
use fb_core_gpu::device::{DeviceSlice, HANDLE_WORKSPACE_BYTES, Pending, Stream, hold_the_card};

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_real_plan_allocates_and_its_buffers_round_trip() {
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    assert!(caps.device[0].used > 0 && caps.device[0].written.is_none());
    let ledger = Ledger::new(caps, Backing::Real, vec![0], false);

    let n = 1000;
    let mut layout = Layout::new();
    let staged = layout.span::<f64>(n);
    let budget = ledger.budget("step");
    budget.scratch(0, Kind::Pinned, layout.bytes());
    budget.scratch(0, Kind::Device, n * size_of::<f64>());
    let out = budget.pinned::<f64>(0, n);
    let device = budget.device::<f64>(0, n);
    assert!(out.iter().all(|x| x.is_nan()), "pinned memory is filled");
    ledger.finish(&["step"], &[vec![]]).unwrap();
    let workspace = ledger
        .take_workspace(0)
        .expect("an accepted real plan has one");
    assert_eq!(workspace.len(), HANDLE_WORKSPACE_BYTES);
    assert!(ledger.take_workspace(0).is_none(), "taken once");
    // Two buffers, two slabs and the workspace.
    assert_eq!(ledger.allocations(), 5);

    let lease = ledger.lease("step");
    let mut host = lease.pinned(0, staged);
    for (i, x) in host.iter_mut().enumerate() {
        *x = i as f64 * 0.5 - 3.0;
    }
    let mut scratch = lease.device(0, Layout::new().span::<f64>(n));
    let stream = Stream::new(0);
    let host = stream.upload(&mut scratch, host).unwrap();
    let out = stream.download(out, &scratch).unwrap();
    let (host, out) = (host.sync().unwrap(), out.sync().unwrap());
    assert_eq!(&out[..], &host[..]);
    drop(device);
}

/// A real ledger on device 0.
fn real() -> Ledger {
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Ledger::new(caps, Backing::Real, vec![0], false)
}

/// The panic message of `f`.
fn refusal(f: impl FnOnce()) -> String {
    let payload =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).expect_err("the call panics");
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default()
}

/// A ring of two ring buffers over one `Output`'s pinned staging and one
/// device buffer, as a manager's: each turn carves its ring buffer's pinned
/// and device tenants, writes the host end, uploads it on the ring buffer's
/// own stream and downloads it again into a second pinned tenant, and the
/// ring buffer's turn before is handed back by its two `Pending`s' syncs.
/// Four turns, every ring buffer used twice; every byte comes back as it
/// went.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_ring_of_two_round_trips_bytes_through_tenants() {
    const N: usize = 1000;
    let ledger = real();
    let budget = ledger.budget("ring");
    let (mut pin, mut dev) = (Layout::new(), Layout::new());
    let up: Vec<Span<f64>> = (0..2).map(|_| pin.span(N)).collect();
    let down: Vec<Span<f64>> = (0..2).map(|_| pin.span(N)).collect();
    let on_device: Vec<Span<f64>> = (0..2).map(|_| dev.span(N)).collect();
    let mut staging = budget.pinned::<u8>(0, pin.bytes());
    let mut buffer = budget.device::<u8>(0, dev.bytes());
    let streams = [Stream::new(0), Stream::new(0)];
    type Flight<'s> = (
        Pending<'s, PinnedTenant<f64>>,
        Pending<'s, PinnedTenant<f64>, false>,
        DeviceTenant<f64>,
    );
    let mut ring: [Option<Flight<'_>>; 2] = [None, None];
    for turn in 0..4 {
        let s = turn % 2;
        // The ring buffer's turn before: its two `Pending`s' syncs hand its
        // tenants back, and dropping them clears their record.
        if let Some((upload, download, _device)) = ring[s].take() {
            let (_up, back) = (upload.sync().unwrap(), download.sync().unwrap());
            let want: Vec<f64> = (0..N).map(|i| (turn - 2) as f64 * 1e3 + i as f64).collect();
            assert!(
                back.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "turn {} did not round-trip",
                turn - 2
            );
        }
        let mut host = staging.tenant(&up[s]);
        for (i, x) in host.iter_mut().enumerate() {
            *x = turn as f64 * 1e3 + i as f64;
        }
        let mut device = buffer.tenant(&on_device[s]);
        let upload = streams[s].upload(&mut device, host).unwrap();
        let download = streams[s]
            .download(staging.tenant(&down[s]), &device)
            .unwrap();
        ring[s] = Some((upload, download, device));
    }
    for (s, flight) in ring.into_iter().enumerate() {
        let (upload, download, _device) = flight.unwrap();
        drop(upload.sync().unwrap());
        let back = download.sync().unwrap();
        let turn = 2 + s;
        assert!(
            back.iter()
                .enumerate()
                .all(|(i, x)| x.to_bits() == (turn as f64 * 1e3 + i as f64).to_bits()),
            "turn {turn} did not round-trip"
        );
    }
    // Every tenant handed back: the whole is reached again.
    assert_eq!(staging.len(), pin.bytes());
}

/// A pinned tenant moved into an upload whose `Pending` is dropped unsynced
/// is leaked with it: its bytes stay carved, and a carve that meets them
/// panics, so the host cannot write bytes the copy may still read.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_tenant_leaked_with_its_pending_keeps_its_record() {
    let ledger = real();
    let budget = ledger.budget("leak");
    let mut layout = Layout::new();
    let span = layout.span::<f64>(64);
    let mut staging = budget.pinned::<u8>(0, layout.bytes());
    let mut device = budget.device::<f64>(0, 64);
    let stream = Stream::new(0);
    drop(stream.upload(&mut device, staging.tenant(&span)).unwrap());
    stream.sync().unwrap();
    let message = refusal(|| drop(staging.tenant(&span)));
    assert!(
        message.contains("a tenant of a pinned buffer carves bytes 0..512, which meet the tenant carved at 0..512"),
        "{message}"
    );
}

/// What tells the child of the exit cases what to do with its buffer.
const EXIT_CHILD: &str = "FB_EXIT_LEAK_CHILD";

/// The exit cases' device buffer, bytes.
const FORGOTTEN: usize = 12_345;

/// The exit cases' child: one device buffer made, and forgotten when
/// [`EXIT_CHILD`] says `forget`. Outside a child it does nothing.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn exit_child_makes_a_device_buffer() {
    let Ok(what) = std::env::var(EXIT_CHILD) else {
        return;
    };
    let ledger = real();
    let buffer = ledger.budget("exit").device::<u8>(0, FORGOTTEN);
    if what == "forget" {
        std::mem::forget(buffer);
    }
}

/// This binary re-run on the exit cases' child alone, told `what`: its
/// status and its stderr.
fn exit_child(what: &str) -> (std::process::ExitStatus, String) {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "exit_child_makes_a_device_buffer"])
        .args(["--test-threads=1", "--ignored"])
        .env(EXIT_CHILD, what)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    // A name that matches nothing runs no test and exits 0.
    assert!(stdout.contains("running 1 test"), "no test ran:\n{stdout}");
    assert!(stdout.contains("test result: ok. 1 passed"), "{stdout}");
    (
        out.status,
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// A process that forgot a device buffer fails as it exits, its one case
/// passed, and names the device and the buffer's bytes, exactly: each is
/// counted once when made and never uncounted.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_process_exiting_with_a_device_buffer_fails_and_names_its_bytes() {
    let (status, stderr) = exit_child("forget");
    assert!(!status.success(), "{status:?}\n{stderr}");
    let line = format!("leak: device 0 holds {FORGOTTEN} budget bytes at exit");
    assert!(stderr.lines().any(|l| l == line), "{line}:\n{stderr}");
}

/// The same process with its buffer dropped exits zero and says nothing.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_process_exiting_with_its_device_buffers_dropped_passes() {
    let (status, stderr) = exit_child("keep");
    assert!(status.success(), "{status:?}\n{stderr}");
    assert!(!stderr.contains("leak:"), "{stderr}");
}

/// Declares the hold cases' forgotten buffer planted when dropped: bound
/// before the hold, so after the hold's drop has read its counts.
struct Declared;

impl Drop for Declared {
    fn drop(&mut self) {
        fb_core_gpu::budget::planted(0, FORGOTTEN as u64);
    }
}

/// A case that forgot a device buffer under the card's hold panics as the
/// hold drops, on the device and the buffer's bytes, exactly.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[should_panic(
    expected = "leak: device 0 holds 12345 budget bytes more than the case holding the card found"
)]
fn a_case_dropping_the_card_with_a_device_buffer_forgotten_panics_on_its_bytes() {
    let _declared = Declared;
    let _card = hold_the_card();
    std::mem::forget(real().budget("held").device::<u8>(0, FORGOTTEN));
}

/// The hold's drop leaves a leak declared planted under it alone, and on
/// a panicking thread says nothing: the case's own panic is what unwinds.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_card_dropped_takes_a_planted_leak_and_adds_nothing_to_a_panic() {
    {
        let _card = hold_the_card();
        std::mem::forget(real().budget("planted").device::<u8>(0, FORGOTTEN));
        fb_core_gpu::budget::planted(0, FORGOTTEN as u64);
    }
    let message = refusal(|| {
        let _declared = Declared;
        let _card = hold_the_card();
        std::mem::forget(real().budget("panicking").device::<u8>(0, FORGOTTEN));
        panic!("the case's own");
    });
    assert_eq!(message, "the case's own");
}
