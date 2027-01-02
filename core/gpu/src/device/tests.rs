//! The module's tests: the copies and the event on a card (tier 4), and the
//! cuts' contracts on the host.

#![expect(clippy::let_underscore_must_use, reason = "a test module")]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "test sizes are literals"
)]
#![expect(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use contracts::contract_trait;

use super::stream::THREAD_WAITS;
use super::*;
use crate::device::slice::split_at_mut;

/// Device memory from `wwr_malloc`, freed on drop: a test's buffer, since
/// allocating is the budget's and this module has none.
pub(crate) struct DeviceBuf<T> {
    ptr: *mut T,
    len: usize,
    /// The device it says it is on: `on`'s, unless a case changes it.
    physical: i32,
}

impl<T> DeviceBuf<T> {
    pub(crate) fn new(len: usize) -> Self {
        Self::on(0, len)
    }

    /// `len` elements on device `physical`.
    #[expect(
        clippy::disallowed_methods,
        reason = "a test's own buffer, outside any plan: allocating is the budget's, and the test checks what is under it"
    )]
    pub(crate) fn on(physical: i32, len: usize) -> Self {
        let _current = ScopedDevice::new(physical);
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: writes one pointer through a valid local.
        let status = unsafe { wwr_sys::wwr_malloc(&mut ptr, len.max(1) * size_of::<T>()) };
        // Not through the fault seam: a fixture never takes a test's fault.
        assert_eq!(status, wwr_status::WWR_STATUS_SUCCESS);
        Self {
            ptr: ptr.cast(),
            len,
            physical,
        }
    }
}

impl<T> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        // SAFETY: allocated by `wwr_malloc` in `new`, freed once; every test
        // syncs its streams before its buffers drop.
        let status = unsafe { wwr_sys::wwr_free(self.ptr.cast()) };
        // Not through the fault seam: a fixture never takes a test's fault.
        assert_eq!(status, wwr_status::WWR_STATUS_SUCCESS);
    }
}

// SAFETY: `len` elements of device memory, live until the drop, which each
// test reaches only after syncing the streams that used it.
unsafe impl<T> DeviceSlice<T> for DeviceBuf<T> {
    fn as_ptr(&self) -> DevicePtr<T> {
        DevicePtr::new(self.ptr, self)
    }
    fn len(&self) -> usize {
        self.len
    }
    fn physical(&self) -> Option<i32> {
        Some(self.physical)
    }
}

// SAFETY: as above; a test hands it to one call at a time.
#[contract_trait]
unsafe impl<T> DeviceSliceMut<T> for DeviceBuf<T> {
    fn as_mut_ptr(&mut self) -> DevicePtr<T> {
        DevicePtr::new(self.ptr, self)
    }
}

/// Pinned host memory from `wwr_host_alloc`, so a copy of it is truly
/// asynchronous, freed on drop.
pub(crate) struct Pinned<T> {
    ptr: *mut T,
    len: usize,
}

impl<T: Copy> Pinned<T> {
    #[expect(
        clippy::disallowed_methods,
        reason = "a test's own buffer, outside any plan: allocating is the budget's, and the test checks what is under it"
    )]
    pub(crate) fn from(values: &[T]) -> Self {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let bytes = values.len().max(1) * size_of::<T>();
        // SAFETY: writes one pointer through a valid local.
        let status = unsafe { wwr_sys::wwr_host_alloc(&mut ptr, bytes, 0) };
        // Not through the fault seam: a fixture never takes a test's fault.
        assert_eq!(status, wwr_status::WWR_STATUS_SUCCESS);
        let ptr = ptr.cast::<T>();
        // SAFETY: `ptr` holds `values.len()` elements, just allocated.
        unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), ptr, values.len()) };
        Self {
            ptr,
            len: values.len(),
        }
    }

    /// The last element, read once the copies into it have run.
    pub(crate) fn last(&self) -> T {
        // SAFETY: `len` initialized elements; the test synced first.
        let all = unsafe { std::slice::from_raw_parts(self.ptr, self.len) };
        all[self.len - 1]
    }

    /// Every element set to `x`, once the copies of it have run.
    pub(crate) fn overwrite(&mut self, x: T) {
        // SAFETY: `len` elements, reached only through this value; the
        // test synced first.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }.fill(x);
    }

    /// The elements, read once the copies into them have run.
    pub(crate) fn read(&self) -> Vec<T> {
        // SAFETY: `len` initialized elements; the test synced first.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }.to_vec()
    }
}

impl<T> Drop for Pinned<T> {
    fn drop(&mut self) {
        // SAFETY: allocated by `wwr_host_alloc`, freed once, after the
        // test's syncs.
        let status = unsafe { wwr_sys::wwr_free_host(self.ptr.cast()) };
        // Not through the fault seam: a fixture never takes a test's fault.
        assert_eq!(status, wwr_status::WWR_STATUS_SUCCESS);
    }
}

// SAFETY: `len` elements of host memory, live until the drop and reached
// only through the value (`read`); a leaked one is never freed.
unsafe impl<T> HostSlice<T> for Pinned<T> {
    fn as_ptr(&self) -> *const T {
        self.ptr.cast_const()
    }
    fn len(&self) -> usize {
        self.len
    }
}

// SAFETY: as above.
#[contract_trait]
unsafe impl<T> HostSliceMut<T> for Pinned<T> {
    fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }
}

/// Doubles whose bits a conversion could change: NaNs with payloads, both
/// zeros, a subnormal, the infinities, and a ramp.
fn awkward(n: usize) -> Vec<f64> {
    let mut v = vec![
        f64::from_bits(0x7FF8_0000_DEAD_BEEF),
        f64::from_bits(0xFFF0_0000_0000_0001),
        -0.0,
        0.0,
        f64::from_bits(1),
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    v.extend((0..n).map(|i| (i as f64).sqrt() - 1e3));
    v.truncate(n);
    v
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Needs a GPU. Host to device to device to host is the identity on the
/// bits (exact: a copy). The upload reads the head of a longer host end;
/// the download writes the head of a longer one and leaves its tail; the
/// device copy reads a part; the three copies, joined, are one host wait
/// of this thread, counted in the meter.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_round_trip_through_each_copy_is_bitwise() {
    let n = 4099;
    let values = awkward(n);
    let stream = Stream::new(0);
    let mut longer = values.clone();
    longer.extend([1.0, 2.0, 3.0]);
    let src = Pinned::from(&longer);
    let mut a = DeviceBuf::<f64>::new(n);
    let mut b = DeviceBuf::<f64>::new(n);
    let whole = Pinned::from(&vec![7.0; n + 3]);
    let back = Pinned::from(&vec![0.0; n]);

    let src = stream.upload(&mut a, src).unwrap();
    let whole = stream.download(whole, &a).unwrap();
    stream.copy_device(&mut b, &part(&a, 0, n)).unwrap();
    let back = stream.download(back, &b).unwrap();
    let ((syncs, _), waits) = (sync_meter(), THREAD_WAITS.with(std::cell::Cell::get));
    let ((src, whole), back) = src.join(whole).unwrap().join(back).unwrap().sync().unwrap();
    assert!(sync_meter().0 > syncs);
    // This thread's count: the meter is the process's.
    assert_eq!(
        THREAD_WAITS.with(std::cell::Cell::get) - waits,
        1,
        "one wait for the three copies"
    );

    let whole = whole.read();
    assert_eq!(bits(&whole[..n]), bits(&values));
    assert_eq!(whole[n..], [7.0; 3]);
    assert_eq!(bits(&back.read()), bits(&values));
    assert_eq!(
        bits(&src.read()),
        bits(&longer),
        "the host end comes back as it went"
    );

    // Nothing is enqueued for an empty pair, and its `Pending` syncs.
    let mut empty = DeviceBuf::<f64>::new(0);
    let empty = stream.upload(&mut empty, Pinned::<f64>::from(&[])).unwrap();
    assert_eq!(empty.sync().unwrap().read(), [] as [f64; 0]);
}

/// Needs a GPU. `copy_2d` moves a 5 × 3 block, rows [2, 7) of columns
/// [1, 4) of a 9 × 4 matrix at leading dimension 9, into a 5 × 3 matrix at
/// leading dimension 6 bitwise (exact: a copy), and leaves the
/// destination's sixth row as it was; an empty block enqueues nothing.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_2d_copy_moves_the_block_and_leaves_the_gaps() {
    let (n, (rows, cols), ld) = (9, (5, 3), 6);
    let values = awkward(n * 4);
    let stream = Stream::new(0);
    let mut full = DeviceBuf::<f64>::new(n * 4);
    let mut block = DeviceBuf::<f64>::new(ld * cols);
    let up = stream.upload(&mut full, Pinned::from(&values)).unwrap();
    let gaps = stream
        .upload(&mut block, Pinned::from(&vec![7.0; ld * cols]))
        .unwrap();
    let from = 2 + n;
    let lower = part(&full, from, full.len() - from);
    stream
        .copy_2d(
            &mut block,
            ld as i32,
            &lower,
            n as i32,
            rows as i32,
            cols as i32,
        )
        .unwrap();
    stream
        .copy_2d(&mut block, ld as i32, &lower, n as i32, 0, cols as i32)
        .unwrap();
    let back = stream
        .download(Pinned::from(&vec![0.0; ld * cols]), &block)
        .unwrap();
    let ((_, _), back) = up.join(gaps).unwrap().join(back).unwrap().sync().unwrap();

    let back = back.read();
    for j in 0..cols {
        let column = &back[ld * j..ld * (j + 1)];
        let want = &values[from + n * j..from + n * j + rows];
        assert_eq!(bits(&column[..rows]), bits(want), "column {j}");
        assert_eq!(column[rows..], [7.0], "column {j}'s gap");
    }
}

/// Needs a GPU. `upload_2d` moves the runs of a strided host block, four
/// runs of 7 elements 11 apart from element 5 of the host end, into the
/// device bitwise as the host gather of the same runs and a flat upload
/// of it do (exact: a copy), packed; at a destination leading dimension
/// of 9 it leaves each column's two-element gap as it was; an empty block
/// enqueues nothing and hands the host end back.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_2d_upload_is_the_gather_and_the_flat_upload() {
    let (at, (rows, cols), ld) = (5, (7, 4), 11);
    let values = awkward(at + ld * cols);
    let gathered: Vec<f64> = (0..cols)
        .flat_map(|j| values[at + ld * j..at + ld * j + rows].to_vec())
        .collect();
    let stream = Stream::new(0);
    let (mut flat, mut strided) = (DeviceBuf::new(rows * cols), DeviceBuf::new(rows * cols));
    let flat_up = stream.upload(&mut flat, Pinned::from(&gathered)).unwrap();
    let strided_up = stream
        .upload_2d(
            &mut strided,
            rows as i32,
            (Pinned::from(&values), at),
            ld as i32,
            (rows as i32, cols as i32),
        )
        .unwrap();
    let mut gaps = DeviceBuf::<f64>::new(9 * cols);
    let gaps_up = stream
        .upload(&mut gaps, Pinned::from(&vec![7.0; 9 * cols]))
        .unwrap();
    let wide = stream
        .upload_2d(
            &mut gaps,
            9,
            (Pinned::from(&values), at),
            ld as i32,
            (rows as i32, cols as i32),
        )
        .unwrap();
    let empty = stream
        .upload_2d(
            &mut gaps,
            9,
            (Pinned::from(&values), at),
            ld as i32,
            (0, cols as i32),
        )
        .unwrap();
    let down = [&flat, &strided, &gaps].map(|d| {
        stream
            .download(Pinned::from(&vec![0.0; d.len()]), d)
            .unwrap()
    });
    let [flat_back, strided_back, gaps_back] = down;
    let (((((_, _), _), _), empty), flat_back) = flat_up
        .join(strided_up)
        .unwrap()
        .join(gaps_up)
        .unwrap()
        .join(wide)
        .unwrap()
        .join(empty)
        .unwrap()
        .join(flat_back)
        .unwrap()
        .sync()
        .unwrap();
    assert_eq!(
        empty.read().len(),
        values.len(),
        "the empty upload hands the host end back"
    );
    let flat_back = flat_back.read();
    let strided_back = strided_back.sync().unwrap().read();
    let gaps_back = gaps_back.sync().unwrap().read();
    assert_eq!(
        bits(&strided_back),
        bits(&gathered),
        "the strided upload is the gather"
    );
    assert_eq!(
        bits(&strided_back),
        bits(&flat_back),
        "the strided upload is the flat one"
    );
    for j in 0..cols {
        let column = &gaps_back[9 * j..9 * (j + 1)];
        assert_eq!(
            bits(&column[..rows]),
            bits(&gathered[rows * j..rows * (j + 1)]),
            "column {j}"
        );
        assert_eq!(column[rows..], [7.0, 7.0], "column {j}'s gap");
    }
}

/// Needs a GPU. A `Pending`'s sync waits for its copy: a 64 MiB download,
/// queued behind 200 device copies of the same size, synced through its
/// `Pending` alone with no sync of the stream, hands back every element
/// (exact), its last read first. Without the wait the host reads the
/// `-1.0` the buffer was made with.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_pendings_sync_waits_for_its_copy() {
    let n = 8 << 20;
    let stream = Stream::new(0);
    let mut a = DeviceBuf::<f64>::new(n);
    let mut b = DeviceBuf::<f64>::new(n);
    // Made first: a pinned allocation may wait for the device.
    let back = Pinned::from(&vec![-1.0; n]);
    stream.fill(&mut a, 0x3F).unwrap();
    for _ in 0..200 {
        stream.copy_device(&mut b, &a).unwrap();
    }
    let back = stream.download(back, &b).unwrap().sync().unwrap();
    let filled = 0x3F3F_3F3F_3F3F_3F3F;
    assert_eq!(back.last().to_bits(), filled, "the copy had not run");
    assert!(back.read().iter().all(|x| x.to_bits() == filled));
}

/// Needs a GPU. A join waits for every copy it holds, in one host wait of
/// this thread, whichever it was given first. Twice: a small upload, then
/// 200 device copies of 64 MiB, then two 64 MiB downloads, the upload
/// joined to the downloads (`join_all`); and a small download, the copies
/// again, and a 64 MiB download, the first joined to the second (`join`).
/// Each 64 MiB download hands back every element (exact), its last read
/// first. A join that kept its first copy's event would return once that
/// copy ran, and the host would read the later downloads' `-1.0`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_join_waits_once_for_every_copy() {
    let n = 8 << 20;
    let filled = 0x3F3F_3F3F_3F3F_3F3F;
    let stream = Stream::new(0);
    let mut a = DeviceBuf::<f64>::new(n);
    let mut b = DeviceBuf::<f64>::new(n);
    let mut c = DeviceBuf::<f64>::new(1);
    // Made first: a pinned allocation may wait for the device.
    let backs: Vec<Pinned<f64>> = (0..3).map(|_| Pinned::from(&vec![-1.0; n])).collect();
    let (staged, small) = (Pinned::from(&[0.5]), Pinned::from(&[-1.0]));
    stream.fill(&mut a, 0x3F).unwrap();
    stream.fill(&mut c, 0x3F).unwrap();
    let busy = |stream: &Stream, b: &mut DeviceBuf<f64>| {
        for _ in 0..200 {
            stream.copy_device(b, &a).unwrap();
        }
    };
    let mut backs = backs.into_iter();

    let up = stream.upload(&mut c, staged).unwrap();
    busy(&stream, &mut b);
    let downs: Vec<_> = backs
        .by_ref()
        .take(2)
        .map(|back| stream.download(back, &b).unwrap())
        .collect();
    let waits = THREAD_WAITS.with(std::cell::Cell::get);
    let (staged, downs) = up.join_all(downs).unwrap().sync().unwrap();
    assert_eq!(
        THREAD_WAITS.with(std::cell::Cell::get) - waits,
        1,
        "join_all: one wait for the three copies"
    );
    assert_eq!(staged.read(), [0.5]);
    for (i, back) in downs.into_iter().enumerate() {
        assert_eq!(back.last().to_bits(), filled, "download {i} had not run");
        assert!(back.read().iter().all(|x| x.to_bits() == filled));
    }

    let first = stream.download(small, &c).unwrap();
    busy(&stream, &mut b);
    let second = stream.download(backs.next().unwrap(), &b).unwrap();
    let waits = THREAD_WAITS.with(std::cell::Cell::get);
    let (small, back) = first.join(second).unwrap().sync().unwrap();
    assert_eq!(
        THREAD_WAITS.with(std::cell::Cell::get) - waits,
        1,
        "join: one wait for the two copies"
    );
    assert_eq!(small.read()[0].to_bits(), 0.5f64.to_bits());
    assert_eq!(
        back.last().to_bits(),
        filled,
        "the later download had not run"
    );
    assert!(back.read().iter().all(|x| x.to_bits() == filled));
}

/// Needs a GPU. A side stream forked from a parent runs after the
/// parent's queued work, and the parent's work after the join runs after
/// the side's: exact, every value through a pinned upload on the parent,
/// a device copy on the side and a device copy back on the parent. Each
/// order is held against a long run of device copies on the other stream
/// (64 MiB each, tens of ms in all), every buffer NaN-filled first: without
/// the fork's wait the side copies the parent's buffer while the parent's
/// 200 copies still run ahead of its upload, and without the join's wait
/// the parent copies the side's buffer back while the side's 50 copies
/// still run ahead of its own copy, so either missing wait reads NaN.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_fork_and_a_join_order_a_side_stream_against_its_parent() {
    let n = 8 << 20;
    let values: Vec<f64> = (0..n).map(|i| i as f64 + 0.5).collect();
    let (parent, side) = (Stream::new(0), ForkStream::new(0));
    // Made first: a pinned allocation may wait for the device.
    let src = Pinned::from(&values);
    let back = Pinned::from(&vec![-1.0; n]);
    let mut a = DeviceBuf::<f64>::new(n);
    let mut b = DeviceBuf::<f64>::new(n);
    let mut c = DeviceBuf::<f64>::new(n);
    let (mut delay, scratch) = (DeviceBuf::<f64>::new(n), DeviceBuf::<f64>::new(n));
    for buf in [&mut a, &mut b, &mut c, &mut delay] {
        parent.fill(buf, 0xFF).unwrap();
    }
    parent.copy_device(&mut delay, &scratch).unwrap();
    parent.sync().unwrap();

    for _ in 0..200 {
        parent.copy_device(&mut delay, &scratch).unwrap();
    }
    let src = parent.upload(&mut a, src).unwrap();
    side.fork_from(&parent).unwrap();
    for _ in 0..50 {
        side.stream().copy_device(&mut b, &scratch).unwrap();
    }
    side.stream().copy_device(&mut b, &a).unwrap();
    side.record_join().unwrap();
    side.join_into(&parent).unwrap();
    parent.copy_device(&mut c, &b).unwrap();
    let back = parent.download(back, &c).unwrap().sync().unwrap();
    side.stream().sync().unwrap();
    drop(src.sync().unwrap());

    assert!(
        bits(&back.read()) == bits(&values),
        "a stream ran ahead of the other's work it was forked from or joined to"
    );
}

/// One pinned host end uploaded to a buffer on each of `devices`' streams
/// in one `Pending`, synced through it alone: every later stream
/// has then run all it holds, and once the host end is overwritten every
/// buffer still holds its first bits (exact: a copy). Each later stream's
/// upload is queued behind 100 device copies of 64 MiB (tens of ms), so
/// without the join the `Pending`'s sync returns with that stream still busy
/// (the query's `NOT_READY`); the overwrite catches a runtime whose copy
/// reads the pinned bytes in flight (HIP stages them at the enqueue, so
/// on the gfx1200 only the query sees it).
fn broadcast_in_one_pending(devices: &[i32]) {
    let n = 8 << 20;
    let mut values = awkward(4099);
    values.extend((values.len()..n).map(|i| i as f64 + 0.5));
    let forks: Vec<ForkStream> = devices.iter().map(|&d| ForkStream::new(d)).collect();
    let streams: Vec<&Stream> = forks.iter().map(ForkStream::stream).collect();
    let mut bufs: Vec<DeviceBuf<f64>> = devices.iter().map(|&d| DeviceBuf::on(d, n)).collect();
    let scratch: Vec<DeviceBuf<f64>> = devices.iter().map(|&d| DeviceBuf::on(d, n)).collect();
    // Made first: a pinned allocation may wait for the device.
    let src = Pinned::from(&values);
    let backs: Vec<Pinned<f64>> = devices
        .iter()
        .map(|_| Pinned::from(&vec![-1.0; n]))
        .collect();
    for ((stream, buf), scratch) in streams.iter().zip(&mut bufs).zip(&scratch) {
        stream.fill(buf, 0xFF).unwrap();
        stream.copy_device(buf, scratch).unwrap();
        stream.sync().unwrap();
    }

    let (first, rest) = bufs.split_first_mut().unwrap();
    let mut copy = streams[0].upload(first, src).unwrap();
    for ((side, buf), scratch) in forks[1..].iter().zip(rest).zip(&scratch[1..]) {
        for _ in 0..100 {
            side.stream().copy_device(buf, scratch).unwrap();
        }
        copy = copy.and_upload(side, buf).unwrap();
    }
    let waits = THREAD_WAITS.with(std::cell::Cell::get);
    let mut src = copy.sync().unwrap();
    assert_eq!(
        THREAD_WAITS.with(std::cell::Cell::get) - waits,
        1,
        "the `Pending`'s one wait"
    );
    for stream in &streams[1..] {
        // SAFETY: a live stream.
        let idle = unsafe { wwr_sys::wwr_stream_query(stream.raw()) };
        assert_eq!(
            idle,
            wwr_status::WWR_STATUS_SUCCESS,
            "device {}: the stream's copies had not run when the `Pending` handed the host end back",
            stream.physical()
        );
    }
    assert!(
        bits(&src.read()) == bits(&values),
        "the host end comes back as it went"
    );
    src.overwrite(0.0);

    for ((stream, buf), back) in streams.iter().zip(&bufs).zip(backs) {
        let back = stream.download(back, buf).unwrap().sync().unwrap();
        assert!(
            bits(&back.read()) == bits(&values),
            "device {}: the copy had not run when the `Pending` handed the host end back",
            stream.physical()
        );
    }
}

/// Needs a GPU. One host end to two streams of the card in one `Pending`
/// (`broadcast_in_one_pending`).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn one_host_end_uploads_to_two_streams_in_one_pending() {
    broadcast_in_one_pending(&[0, 0]);
}

/// Needs two GPUs. One host end to a stream on each of the first two
/// devices in one `Pending`, gpu0's stream waiting on gpu1's copy
/// (`broadcast_in_one_pending`).
#[test]
#[ignore = "tier 5: needs two GPUs"]
fn tier5_one_host_end_uploads_to_two_gpus_in_one_pending() {
    broadcast_in_one_pending(&[0, 1]);
}

/// Needs a GPU. The runtime sees the card, its free memory is under its
/// total, and its name is the build's backend's vendor's: an NVIDIA card
/// on a CUDA build, never one on a HIP build, whatever other card the
/// host holds.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_card_its_memory_and_its_name_are_read() {
    assert!(device_count().unwrap() >= 1);
    let (free, total) = memory(0).unwrap();
    assert!(0 < free && free <= total, "{free} of {total}");
    let card = name(0).unwrap();
    assert_ne!(card, "");
    let nvidia = card.starts_with("NVIDIA");
    match env!("FB_KERNELS_BACKEND") {
        "CUDA" => assert!(nvidia, "a CUDA build's card is {card}"),
        _ => assert!(!nvidia, "a HIP build's card is {card}"),
    }
}

/// Needs a GPU. An upload past its host end panics before anything is
/// enqueued.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[should_panic(expected = "Pre-condition of upload violated: the host end holds the device end")]
fn an_upload_past_the_host_end_panics() {
    let stream = Stream::new(0);
    let mut a = DeviceBuf::<f64>::new(4);
    let _ = stream.upload(&mut a, Pinned::from(&[0.0; 3]));
}

/// Needs a GPU. An operand on another device than the call's stream is
/// refused by a copy at either end, an upload, a download, a fill, a BLAS
/// call, the eigensolver and the unpack, and nothing was enqueued: the
/// operands, all on device 0 whatever one says, hold what they held. An
/// empty operand passes wherever it says it is, as does one on the
/// stream's device.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_operand_on_another_device_is_refused_before_anything_is_enqueued() {
    let refused = |what: &str, call: &mut dyn FnMut() -> Status| {
        let payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(call))
            .expect_err("the call is refused");
        let message = payload.downcast_ref::<String>().expect("a message");
        assert!(message.contains(what), "{message}\n  wanted {what}");
    };
    let gpu = GpuResources::new(0, 0);
    let gpu = gpu.lock().unwrap();
    let on = gpu.stream();
    let held = [1.0, 2.0, 3.0, 4.0];
    let [mut here, mut away] = [DeviceBuf::<f64>::new(4), DeviceBuf::new(4)];
    for of in [&mut here, &mut away] {
        let _ = on.upload(of, Pinned::from(&held)).unwrap().sync().unwrap();
    }
    away.physical = 1;

    let both = "both ends are on the stream's device";
    refused(both, &mut || on.copy_device(&mut here, &away));
    refused(both, &mut || on.copy_device(&mut away, &here));
    refused(both, &mut || on.copy_2d(&mut here, 2, &away, 2, 2, 2));
    refused("fill violated: dst is on the stream's device", &mut || {
        on.zero(&mut away)
    });
    refused(
        "upload violated: dst is on the stream's device",
        &mut || on.upload(&mut away, Pinned::from(&[0.0; 4])).map(drop),
    );
    refused(
        "download violated: src is on the stream's device",
        &mut || on.download(Pinned::from(&[0.0; 4]), &away).map(drop),
    );
    refused("gemm: B is on device Some(1)", &mut || {
        let a = DeviceBuf::<f64>::new(4);
        gpu.gemm(OP_N, OP_N, 2, 2, 2, 1.0, &a, 2, &away, 2, 0.0, &mut here, 2)
    });
    refused("a, w, work and info are on this GPU's device", &mut || {
        let mut work = DeviceBuf::<f64>::new(gpu.syevd_lwork(2)?);
        let mut info = DeviceBuf::<i32>::new(1);
        gpu.syevd(2, &mut here, &mut away, &mut work, &mut info)
    });
    refused("packed and full are on the stream's device", &mut || {
        let packed = DeviceBuf::<f64>::new(3);
        crate::launch::unpack_lower(on, 2, &packed, &mut away)
    });

    let mut empty = DeviceBuf::<f64>::new(0);
    empty.physical = 1;
    on.zero(&mut empty).unwrap();
    on.copy_device(&mut here, &empty).unwrap();
    away.physical = 0;
    for of in [&here, &away] {
        let back = on.download(Pinned::from(&[0.0; 4]), of).unwrap();
        assert_eq!(back.sync().unwrap().read(), held);
    }
    on.copy_device(&mut here, &away).unwrap();
    on.sync().unwrap();
}

/// Host memory standing in for device memory: only the pointers and
/// lengths are looked at, and nothing is dereferenced.
struct Fake(Vec<f64>);

// SAFETY: never handed to a call that dereferences it.
unsafe impl DeviceSlice<f64> for Fake {
    fn as_ptr(&self) -> DevicePtr<f64> {
        DevicePtr::new(self.0.as_ptr(), self)
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    fn physical(&self) -> Option<i32> {
        None
    }
}

// SAFETY: as above.
#[contract_trait]
unsafe impl DeviceSliceMut<f64> for Fake {
    fn as_mut_ptr(&mut self) -> DevicePtr<f64> {
        DevicePtr::new(self.0.as_mut_ptr(), self)
    }
}

/// The cuts land where they say: a part at its offset, the two halves of
/// a split tiling the slice, a split at either end leaving one empty.
#[test]
fn the_cuts_land_where_they_say() {
    let mut slice = Fake(vec![0.0; 10]);
    let base = slice.as_ptr().addr();
    let at = |p: DevicePtr<f64>| (p.addr() - base) / 8;
    let p = part(&slice, 3, 7);
    assert_eq!((at(p.as_ptr()), p.len()), (3, 7));
    let q = part_mut(&mut slice, 10, 0);
    assert_eq!((at(q.as_ptr()), q.len()), (10, 0));
    let (mut head, tail) = split_at_mut(&mut slice, 4);
    assert_eq!((at(tail.as_ptr()), tail.len()), (4, 6));
    let (x, y) = split_at_mut(&mut head, 1);
    assert_eq!(
        (at(x.as_ptr()), x.len(), at(y.as_ptr()), y.len()),
        (0, 1, 1, 3)
    );
    let (all, empty) = split_at_mut(&mut slice, 10);
    assert_eq!((all.len(), empty.len()), (10, 0));
}

/// Quiet the logger when run as [`each_cut_past_the_end_panics_at_its_caller`]'s
/// child, so the panic hook writes its line to stderr.
pub(crate) fn as_child() {
    if std::env::var_os("FB_CONTRACT_CHILD").is_some() {
        log::set_level(LogLevel::Off);
    }
}

/// A part past the end panics: it would claim memory the slice never
/// promised.
#[test]
#[should_panic(expected = "Pre-condition of part violated: the run is inside the slice")]
fn a_part_past_the_end_panics() {
    as_child();
    let slice = Fake(vec![0.0; 10]);
    let _ = part(&slice, 4, 7); // MARK part
}

/// A writable part past the end panics, as a part does.
#[test]
#[should_panic(expected = "Pre-condition of part_mut violated: the run is inside the slice")]
fn a_writable_part_past_the_end_panics() {
    as_child();
    let mut slice = Fake(vec![0.0; 10]);
    let _ = part_mut(&mut slice, 11, 0); // MARK part_mut
}

/// A split past the end panics, as a part does.
#[test]
#[should_panic(expected = "Pre-condition of split_at_mut violated: mid is within the slice")]
fn a_split_past_the_end_panics() {
    as_child();
    let mut slice = Fake(vec![0.0; 10]);
    let _ = split_at_mut(&mut slice, 11); // MARK split_at_mut
}

/// A host end that writes through another address than it reads: what
/// [`HostSliceMut`]'s contract refuses in every implementor.
struct Skewed(Vec<f64>);

// SAFETY: never handed to a copy; only its addresses are compared.
unsafe impl HostSlice<f64> for Skewed {
    fn as_ptr(&self) -> *const f64 {
        self.0.as_ptr()
    }
    fn len(&self) -> usize {
        self.0.len()
    }
}

// SAFETY: as above.
#[contract_trait]
unsafe impl HostSliceMut<f64> for Skewed {
    fn as_mut_ptr(&mut self) -> *mut f64 {
        self.0.as_mut_ptr().wrapping_add(1)
    }
}

/// The trait's contract reaches an implementor: one whose write address
/// is not its read address panics where a copy asks for it, before the
/// copy could write past what `len()` describes.
#[cfg(debug_assertions)]
#[test]
#[should_panic(
    expected = "Post-condition of as_mut_ptr violated: the write address is the read address"
)]
fn a_host_end_writing_elsewhere_trips_the_traits_contract() {
    let _ = Skewed(vec![0.0; 2]).as_mut_ptr();
}

/// A device slice writing one element past its read address, as `Skewed`
/// is a host end.
struct SkewedDevice(Vec<f64>);

// SAFETY: never handed to a call that dereferences it; only its addresses
// are compared.
unsafe impl DeviceSlice<f64> for SkewedDevice {
    fn as_ptr(&self) -> DevicePtr<f64> {
        DevicePtr::new(self.0.as_ptr(), self)
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    fn physical(&self) -> Option<i32> {
        None
    }
}

// SAFETY: as above.
#[contract_trait]
unsafe impl DeviceSliceMut<f64> for SkewedDevice {
    fn as_mut_ptr(&mut self) -> DevicePtr<f64> {
        DevicePtr::new(self.0.as_mut_ptr().wrapping_add(1), self)
    }
}

/// `DeviceSliceMut`'s contract reaches an implementor as `HostSliceMut`'s
/// does: one whose write address is not its read address panics where a
/// call takes it, before a kernel or a copy could write past `len()`.
#[cfg(debug_assertions)]
#[test]
#[should_panic(
    expected = "Post-condition of as_mut_ptr violated: the write address is the read address"
)]
fn a_device_slice_writing_elsewhere_trips_the_traits_contract() {
    let _ = SkewedDevice(vec![0.0; 2]).as_mut_ptr();
}

/// Each cut's panic is located at the caller's line, `#[track_caller]`
/// reaching through `#[requires]`, and carries its operands' values
/// through `fb_core::log`'s panic hook. The hook's line is not the panic's
/// message, which `#[should_panic]` matches, so each case above is re-run
/// as a child and its stderr read.
#[test]
fn each_cut_past_the_end_panics_at_its_caller() {
    let source = include_str!("tests.rs");
    for (case, call, values) in [
        (
            "a_part_past_the_end_panics",
            "part",
            "the run is inside the slice: le! (offset, of.len()) && le! (len, of.len() - offset) \
             [len = 7, of.len() - offset = 6]",
        ),
        (
            "a_writable_part_past_the_end_panics",
            "part_mut",
            "the run is inside the slice: le! (offset, of.len()) && le! (len, of.len() - offset) \
             [offset = 11, of.len() = 10]",
        ),
        (
            "a_split_past_the_end_panics",
            "split_at_mut",
            "mid is within the slice: le! (mid, of.len()) [mid = 11, of.len() = 10]",
        ),
    ] {
        let name = format!("device::tests::{case}");
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &name, "--nocapture", "--test-threads=1"])
            .env("FB_CONTRACT_CHILD", "1")
            .output()
            .unwrap();
        let (stdout, stderr) = (
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        // A name that matches nothing runs no test and exits 0.
        assert!(
            stdout.contains("running 1 test"),
            "{case} ran no test:\n{stdout}"
        );
        assert!(out.status.success(), "{case}: {:?}\n{stderr}", out.status);
        let (line, text) = source
            .lines()
            .enumerate()
            .find(|(_, l)| l.contains(&format!("// MARK {call}")))
            .unwrap();
        let column = text.find(&format!("{call}(")).unwrap() + 1;
        let want = format!(
            "thread '{name}' panicked at {}:{}:{column}: Pre-condition of {call} violated: {values}",
            file!(),
            line + 1
        );
        assert!(
            stderr.lines().any(|l| l == want),
            "{stderr}\n  wanted {want}"
        );
    }
}
