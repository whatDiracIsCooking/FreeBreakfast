# Rust rebuild: memory

`fb_core_gpu::budget`, over `fb_core::pack` and `fb_core_gpu::device`, counts what
each step allocates, as it allocates it, against a cap per column, and packs
the steps' scratch by the DAG. A step's `mem_budget` allocates; its body,
`compute` or `load`, and its `write` are given no `Budget` and allocate nothing
([`step.md`](step.md), "The unchanged items").

## Words

One word for each concept of the budget. A name the code does not carry yet
is given with today's name beside it.

| Word | Means |
|---|---|
| **resident**, **streamed** | Rows held on a device for the run, as many whole units as the remainder grants; rows held on the host and uploaded through the pinned ring on every J/K call. Not "home", "placed" or "held" |
| **`Resident::Direct`**, **`Resident::ViaHost`** | How a build gets its resident rows onto the device: written straight to it, their host pages never written nor charged; or written to the host, uploaded, then released with `release_pages`, charged in full |
| **`HeapBuf`** | The heap buffer, beside `DeviceBuf` and `PinnedBuf`. **host** is pinned and heap together |
| **slab** | One of the ERI tensors, B, G or X, and nothing else |
| **`release_pages`** | A step's body releasing a range of a heap buffer's pages (`MADV_DONTNEED`), the buffer kept |
| **`Kind`** | The two kinds of scratch, `Device` and `Pinned`, and nothing else |
| **column** (`Column`) | Device, pinned or heap: what one counter of the table sums. Never a kind |
| **scratch**, **tenant** | A slice of a step's `Lease`, never a tenant; a slice of an `Output`'s buffer (`Tenancy`) |
| **scratch pool** | One gpu and kind's scratch, packed and allocated by finish. Never a slab |
| **row**, **line** | A tensor's row (of B, of a slab, of a resident heap buffer); a line of the budget table |
| **share** | A GPU's partition of a tensor's rows. Packed scratch **overlaps**; a tenant holds its allocation by an `Arc` |
| **live bytes** | The bytes of the budget's buffers allocated now, on a device or the host (`live_bytes`), and their peak |
| **finish**; **open**, **sealed** | The ledger's action (`Ledger::finish`); its states before and after it. "Final node" is `flow`'s word for the DAG's sink |
| **cap**, **limit** | A machine or config ceiling the ledger enforces, a plan **checked against** it, never "held to" it; a step's own sizing ceiling, never summed |
| **config table**, **budget table** | A table of the TOML config (`[eri]`); the ledger's printed table (`Ledger::table`, `budget.txt`) |
| **gpu**, **physical** | A device's logical index in the run; the runtime's device id |
| **J/K call**, **sweep**, **stage** | In sizing prose: one `build_jk`; one streaming read of a tensor; a numbered part of a derivative method |
| **exceeds** | The verb for bytes past a cap or a limit |

## The budget

A step's `mem_budget` allocates what its `Output` owns through a `Budget`,
the handle the ledger gives it, and `compute`, `load` and `write` are
given none, so execute mode allocates nothing. Each call, in order:

1. Adds the bytes to the column's atomic counter and to the step's line
   of the budget table.
2. Checks the counter against the cap. Past it, sets the ledger's `over`
   flag. It does not panic.
3. Allocates, unless the flag is set. Under the flag, or on a dry budget,
   the buffer is empty: length 0, nothing promised.

| Charge | Counter | What `Budget` hands back | Rule |
|---|---|---|---|
| Device | A sum, per gpu | `DeviceBuf<T>`, a fixed-size device buffer | An `Output`'s: read by other steps, or carried over a replay |
| Pinned | A sum, per gpu | `PinnedBuf<T>`, page-locked, filled with `0xFF` when made | As device |
| Heap | A sum, one for the host | `HeapBuf<T>`, a `Box<[T]>` | Cannot grow; pages touched in `mem_budget`; a buffer whose resident rows a device holds (`Budget::heap_resident`) is made by finish, charged its streamed rows alone under `Resident::Direct`, and released by the step's body under `Resident::ViaHost`, the buffer kept ("One declaration of resident rows") |
| Scratch | Packed, per gpu and kind | A `Lease` on the step's region for its body, and again for its `write` | "Step scratch" |
| Handle workspace | `fb_core_gpu::device::HANDLE_WORKSPACE_BYTES`, 128 MiB per gpu | A `DeviceBuf<u8>` the gpu's `GpuResources` takes (`Ledger::take_workspace`) and binds its handle to once | Allocated by finish |
| Remainder | What a gpu's device cap leaves once every step is budgeted, in whole units of the claim | A `Claim`, which the claiming step's `Output` owns, finish fills with the units granted and their `DeviceBuf<u8>`, and the `Output` takes once (`Claim::take`), whole or split at an exact byte offset into two buffers of one allocation (`DeviceBuf::split_at`, its cut inside the bytes and aligned to each part's type, always on) | Claimed in `mem_budget` (`Budget::claim`), one step a gpu; granted and allocated by finish ("Finish", "One declaration of resident rows") |
| ERI buffer | The device and pinned sums, per gpu | A `DeviceBuf<u8>` and a `PinnedBuf<u8>` the `EriManager` owns, carved into tenants ("Tenants of an Output's buffers") | Within `[eri] mem_per_gpu` (unset, within 2 GiB, or with a Hessian within the least its steps run at where that is more ([`hessian.md`](hessian.md), "What it holds"), a function of the plan, so the batch widths and accept or refuse need no device), charged at what the build's ring or a J/K call's uses, whichever is larger, and never under a later call's least the plan hands it, device and pinned each (a Hessian's batch: its derivative J/K run and its J/K call on response densities at one aux row); the batch widths are the widest that fit, a pinned ring buffer at most 64 MiB (build) or 128 MiB (J/K call); under the least that holds one batch the plan is refused, naming the key, its value and the bytes needed. What the limit leaves beside the buffer holds the GPU's resident rows of B, a second `DeviceBuf` of the manager's: whole rows, up to the GPU's share of them, charged at their bytes to `eri`'s device column and resident for the calculation, so a limit raised to keep B on the GPUs is memory later steps on them do not get. With the key unset the rows are not inside a limit: `eri` claims each gpu's remainder in rows of B, up to its share, and finish grants what the cap leaves, the budget table's `remainder` line. B is the manager's `HeapBuf`, at the unscreened bound; the pair batches partition its pair columns, checked when the list is made, and each GPU takes a contiguous run of them, so it writes its own columns of every row through slices `split_at_mut` cut, beside the other GPUs, with no shared pointer. On one GPU the host never holds a resident row: the build writes those rows to the device by a transposing `geam` of each fitted batch and downloads only the rows that stream, so no resident row crosses the bus and no J/K call fills them, and B is a `Resident::Direct` buffer, charged, made and touched outside them by finish, which knows the grant ("One declaration of resident rows"), so `eri`'s heap column is the streamed rows' bytes. On several each GPU's build writes its own columns of its resident rows by the same `geam` and downloads the rest, so the other GPUs' columns of them land on the host; the fill, the first reader of the resident rows after a build (a J/K call, a gradient sweep or a J/K derivative), uploads them, a run of each row before the GPU's own columns and one after, through the GPU's pinned staging with no peer copy, and then releases the resident rows' host pages, all of B's when every GPU holds its whole share (`Resident::ViaHost`, "One declaration of resident rows"); the heap column stays all of B, the build's peak. With `[eri] fp32_copy` B has an fp32 copy beside it, cast on the GPU in the build, its own `HeapBuf<f32>`, and each resident row is kept in both precisions, one allocation split where its f64 rows end: 12 bytes an element where B alone is 8, the same shares, the limit or the remainder holding fewer rows; both copies' resident rows are treated alike, never on the host on one GPU and released alike on several, the copy's resident rows cast on the device from B's after the last batch (on several GPUs the fill uploads both precisions' other columns over them), and the build's staging (each batch's streamed rows transposed, and their cast) is step scratch. An fp32 J/K call (`build_jk` given `fp32`, with the key) carves the same buffer by its own layout: its batch tenants (packed rows, squares, half-transforms, γ) in `f32`, the densities cast to `f32` once a call and one batch's J or K in `f32` beside the fp64 sums, which each batch is folded into; with the key the buffer also holds that call for `new`'s densities at twice the fp64 aux width, never past a share, whenever the limit does. Without the key the plan is the one without it |

**The total is a sum and so order-independent.** The steps budget in
parallel, in whatever order the executor runs them; the counters are
atomic, and the refusal is deferred to finish, so accept or refuse
is the same every run and the report is the whole table, not whichever
step crossed the cap first.

**The heap is a boxed slice, touched where it is made.** `Box<[T]>` has no
`push`, `reserve` or `extend`, so "no growing" is the type's, and only a
`Budget` makes a `HeapBuf`. Huge pages are asked for first (`madvise`,
advice only), then every page is touched: zeroed memory is handed out
lazily, and an untouched buffer would "succeed" and fail at first touch
mid-run. **The touch is a write with no read before it.** A read of a page
that is not there yet maps the kernel's shared zero page, the huge one
under the advice, and the write behind it then takes the memory 4 KiB at
a time: a buffer touched by a read and a write gets no huge page at all
("What the budget measured"). The host cap is checked at the call,
before the buffer exists, so one past it is counted, sets the flag and is
never touched. A resident heap buffer, whose streamed part finish
decides, is touched there, still
before any run ("One declaration of resident rows").

**Only a `Budget` allocates device, pinned and budgeted heap memory.**
The raw `wwr-sys` allocators are called in `fb_core_gpu::budget` alone, which
`clippy.toml` bans everywhere else, a test's own buffers each an `allow`
with its reason. Each buffer is one plain allocation, not the stream-ordered
pool; pinned memory takes the default flags, never mapped or
write-combined; and managed memory is not used, its calls on the same
list.

**Small host scratch is a policy, not a column.** A `Vec` or a `HashMap`
that lives within a step's body or its `write` is assumed small and is outside the budget: it
stays within O(n_ao²), and large host data is a `HeapBuf` on the bus. Two
checks hold it. In `fb-steps`, whose `clippy.toml` repeats the
workspace's list, `vec!`, `Vec::with_capacity`, `reserve`, `reserve_exact`,
`resize`, `extend_from_slice` and `String::with_capacity` are banned,
each exception an `allow` with its reason: setup's counts, the config's
defaults, a test's reference. And the allocation record,
`fb_core_gpu::budget::AllocationRecord`, a `#[global_allocator]` over the
system's that every test binary of the steps, and `fb-core-gpu`'s
`tests/flow_device.rs`, installs: the wrapper watches
each step's body and its `write`, and a step that made one allocation past
`fb_core_gpu::budget::RECORD_THRESHOLD`, 1 MiB, on the thread running it fails
the execute, named. The record records and never panics, since unwinding
out of a global allocator is undefined behaviour; it sees the thread
running the step and the threads of its `fan_out`s, each watched and folded
into the step's once joined, not a pool's. So a library that returns an O(n_ao²) `Vec`
is not called from a step: the host integrals and the SAD guess each have
an `_into` form that writes into a caller's slice, and a host step hands
them its pinned staging. The budget table prints an execute's peak heap
growth, as the record saw it, as its unbudgeted line: the largest rise of
the heap during the execute above the least it was before that rise, so
never less than the execute's largest single allocation. The growth is
the process's, so another thread's allocations meanwhile add to it, but
its frees cannot pull the growth under one of the execute's own
allocations; and a second execute's start does not reset it: an execute
that starts during another leaves the rise the other reads alone, so
several executes may share one binary.

**So is a pool thread's scratch.** A host integral gives each pool
thread one shell pair's buffers at the basis's highest momentum: a call
grows the heap by its threads times those beside its pair list, and
keeps nothing. The record watches no pool thread; the unbudgeted line
holds that growth, the host margin covers it.

**So is the einsum's lowering cache.** `fb_mrpt::intermediates`
keeps each lowering its thread made, a string's calls and scratch at its
extents, and replays it at that string's next call there, since a NEVPT2
Hessian product's planning asks the same few strings at every width it
tries. What it keeps is bookkeeping, never an array: at most
`LOWERED_KEPT` lowerings whatever the molecule, cleared as the
`Lowerings` that each step reaching the einsum, a NEVPT2 or a CASPT2
one, holds through its `mem_budget` and its body drops. A step's heap
rise is read against small scratch's bar with the cache set aside, by
hand: the guard clears the cache only as the step ends, so the rise
still holds it. The adjoints' two plan tables (`PLANS`) are bounded
only, at `PLANS_KEPT` plans each, and no guard clears them.

**The `fbf` binary installs the record to measure, not to
fail.** It makes the record report-only first thing
(`AllocationRecord::report_only`): no step past the 1 MiB threshold
fails a run, as one fails a test binary's execute, and the run writes
`budget.txt` again after execute with the execute's heap growth as its
unbudgeted line. The record sees Rust's heap alone, so a run's host
memory past its pinned and heap charge and that row is the driver's and
the GPU libraries' own (their module loads, their `malloc`), which
nothing in the budget counts; the host margin covers it ("Caps and
margins").

**A run's table ends with each card's budgeted peak beside its
charge.** After execute on devices, the run's table (`budget.txt`, and
what the binary prints) has a last line per card, `budgeted peak, device
<n>: <peak> against a charge of <charge>` (`Ledger::device_peaks`): the
peak of the budget's own live bytes on the card, counted as each buffer
is made and freed, beside the device bytes charged to its gpus.
So "a run's device bytes at or under the budget's charge" is read off
the run, not off the card's tools, which add the context, the handles,
the modules and the kernels' stack, left to the device margin ("Caps and
margins"). The peak is the process's, so it is the run's in the binary,
which makes one plan.

**Host-visible bytes are plain data.** A pinned buffer, a heap buffer, a
lease's scratch and every tenant are read as a `Plain` type, sealed to the
primitives every bit pattern of which is a value, so a NaN-filled or
reused region is still valid to hold. Pinned memory is filled with `0xFF`
when made, a host-backed plan's zeroed, so nothing the host reads is
uninitialised.

**The host end of a copy is held by the copy's `Pending`.** `PinnedBuf`,
`HeapBuf` and a lease's `PinnedScratch` implement `fb_core_gpu::device::HostSlice`
([`gpu_layer.md`](gpu_layer.md), "The runtime"), and are slices on
the host too. A copy takes one by value and returns a `Pending` holding it
until its wait on the event recorded after the copy, so the host cannot
touch the bytes meanwhile. Only a host end has one: device buffers are
borrowed by the calls that use them and kept alive by the step-end sync.
A `Pending` dropped unsynced leaks its host end: an owned buffer is never
freed, and a `PinnedScratch`'s bytes stay carved until its lease drops,
which for the body's is when the body returns, before the step-end sync.
No other step has them before that sync, and the step's own `write`, which
leases them again, has a slice of them only from a `WriteEnd::read`, which
has waited for the step's work
([`step.md`](step.md), "compute, load and write"). A host slice longer than its
pinned end goes through it a piece of the end's length at a time,
`Ring::upload_chunked` and `Ring::download_chunked`, each rewrite of the
end after `Ring::home`'s wait.

### One declaration of resident rows

**A heap buffer's resident rows are declared once, by how the build gets
them onto the device.** `Budget::heap_resident::<T>(len, Resident::…)`
declares a host buffer of `len` elements, and `Budget::claim(gpu, rank, at,
units)` a claim on a gpu's remainder at a rank ("Finish"), a list of units, each its device
bytes and the buffer elements it makes resident. Each hands back a handle
the step's `Output` owns and finish fills, a `HeapResident<T>`, reached
as its `HeapBuf<T>`, and a `Claim`, the units granted and their
`DeviceBuf<u8>`, so nothing of either comes off the `Lease`.

- **A claim a rank, many buffers.** Finish grants a claim the most
  leading units whose bytes the gpu's cap still holds, in rank order ("Finish"). Every `heap_resident` buffer of the step takes its resident
  ranges from the step's claims: from each claim's `at`, the first
  element of its gpu's run, the elements its granted units make
  resident. On N gpus they are N ranges of one buffer, at the start of
  each gpu's run.
- **Units are a list.** Equal units are equal entries. A unit of no
  device bytes leading its claim is granted with it: rows a limit already holds on the
  device. An empty list grants nothing and still claims its rank.
- **`Resident::Direct`: the build writes the rows straight to the
  device.** Finish charges the step's heap cell the streamed elements,
  outside the ranges, before the host check. On an accepted plan that
  allocates it makes the buffer whole, its length and offsets the rows',
  touches the streamed pages alone, and releases the ranges' pages
  should the allocator have touched them.
- **`Resident::ViaHost`: the build writes them to the host, then uploads
  them.** Charged in full at the call, as `Budget::heap` charges, and
  every page touched when finish makes it. The bytes that come back are
  the ranges', what the grants cover, and the body releases exactly
  those once nothing on the host reads them
  (`HeapResident::release_resident`, over `HeapBuf::release_pages`);
  `Ledger::released` counts them.
- **A body releases pages; it never frees or allocates them.**
  `HeapBuf::release_pages` gives a range's pages to the system: the
  buffer keeps its length and addresses, and a page is taken again at
  its next write, so a replay that rebuilds into the buffer allocates
  nothing, and the host's memory between the builds is not the
  calculation's. Released bytes stay in the step's heap cell, in the
  heap's total and against the host cap: the build holds them, so no
  plan is accepted because they go, and none that was refused becomes
  accepted.
- **The pages are not promised between the builds.** The budget is
  sealed, so nothing of this process takes them; a replay's build
  touches them again inside the cap it was accepted under. Another
  process can have taken the memory meanwhile, and the replay then meets
  the system's out-of-memory handling at the build, mid-run: the one
  place heap pages are first touched outside `mem_budget`. The margin of
  a defaulted host cap is the only cover.
- **Whole pages.** The pages inside a range go, so up to a page at each
  end stays, and a range under two pages releases nothing; where the
  system has no such call nothing is released and the buffer is as it
  was. The fill logs at `info` the bytes it released; the table's are
  the ranges' bytes.
- **The plan is the run's.** The grants, the ranges and the charges are
  the same on a dry budget checked against the run's caps, and the same under any
  budget order.
- **The table shows both.** A claim on memory prints the `remainder`
  line and a line of the units granted of its units, named by their
  bytes where they are equal (a claim of zero-byte units alone, rows a
  limit holds, prints neither). A `Direct` buffer prints its streamed
  bytes and its first rows when its one range is at its start, a row
  the units' elements where they are equal, and its ranges when there
  are several; none when no claim of its step makes anything resident.
  `ViaHost` buffers print, a line per step, their bytes and how many of
  them the body releases, with the remainder that is short where some
  stay, and the totals once released.
- **DF's B is `Direct` on one GPU and `ViaHost` on several.** On one the
  build places the resident rows on the device and writes only the
  streamed rows, so the host never holds a resident row and `eri`'s
  heap column is the streamed rows, both precisions. On several a GPU's
  resident rows span columns the other GPUs build, which land on the
  host, so B is charged whole and the fill, once it has uploaded those
  columns, releases each GPU's run of resident rows, never part of a
  row before it; the streamed rows, read on every J/K call, stay. With
  `[eri] write` or `load` its claims make no element resident, so B is
  whole on the host on any GPU count and nothing is released: `b.npy`
  is written from it and a load reads it there
  ([`step_files.md`](step_files.md), "B's layout").
- **The conventional ERI's slabs are `Direct` on any GPU count.** No
  GPU's resident rows reach the host, so each slab and its fp32 copy are
  charged and touched outside every GPU's range, and nothing is
  released ([`conventional_eri.md`](conventional_eri.md), "What it
  holds").

### Caps and margins

- **A defaulted device cap** is the gpu's free memory, read once after its
  handles exist, less the larger of 4 GiB and 5% of its total
  (`device_margin`); gpus sharing one device split both evenly.
- **A defaulted host cap** is the host's available memory, read once in
  setup, less the larger of 1 GiB and 5% (`host_margin`). The reading is
  the layer's own, `host_available`:
  `MemAvailable`, lowered by every cgroup v2 from the process's own to the
  mount whose `memory.max` less `memory.current` is smaller. Heap and
  pinned bytes are one counter against it.
- **Every cap is clamped to the reading.** An explicit cap is used as
  written, the user owning the margin, unless it is past the machine; then
  it is the reading itself, no margin taken. The table prints each cap as
  written beside the value used (`Cap::resolve`, `Caps::read`). Without the
  clamp an impossible cap ends in an abort at whichever allocation fails
  first, or in the OOM killer.
- **The margins are judgment, not measurement.** They cover what the
  budget leaves out: the device context, the handles' own memory, loaded
  modules, the kernels' stack, the collectives library's own buffers on a
  run with a clique, the driver's and the GPU libraries' own host memory,
  and small host allocations such as the geometry and the basis. An
  explicit cap leaves those to the user.
- **The clique's device memory is measured, and a twentieth of the margin.**
  A run makes one clique, in a fresh process, and pays 126 MiB a rank
  when the clique is made, with the handles and before the cap is read,
  so in the reading, and 76 MiB more at its first `reduce`, which the
  margin holds: 202 MiB a rank on two ranks, 226 MiB (150 and 76) on
  four. Of that the library's allocation report names only its transport
  buffers, eight of 48 MiB in all at the first `reduce`, fixed by the
  clique and not by the message, and a few KiB at init; about 98 MiB at
  init, while its init timings show it loading its kernels, and 28 MiB
  at the first `reduce` are paid once per process. A later clique in the
  same process reads 28 MiB at init on two ranks, 52 on four, and 48 MiB
  at its first `reduce` (NCCL 2.32.6 on A6000s: two ranks on an NVLink
  pair, by direct pointer; four with shared memory between the pairs;
  #2108). Nothing grows after the first collectives. The tier 5 case
  `core/gpu/src/device/ccl/tests.rs::tier5_the_cliques_device_memory_is_a_small_part_of_the_margin`
  reproduces the fresh-process figures, measuring in a child process of
  its own whatever ran before it, and holds the two together under an
  eighth of the 4 GiB floor on every visible device.
- **The kernel stack is not in the budget; the device margin absorbs
  it.** The runtime gives every kernel a per-thread stack for its locals
  (ROCm calls it scratch, CUDA local memory), sized at the kernel's bytes
  per lane times every lane the card can keep resident, not at the
  dispatch, and keeps it. No `mem_budget` declares it and no line of the
  table counts it: a kernel can be asked its bytes a lane, but not what
  its runtime will hold for them, and the bound that is true on HIP is
  too loose to plan by. "Scratch" in
  this document means only what a step declares, "Step scratch" below.
  - **HIP holds it per hardware queue.** There are up to
    `GPU_MAX_HW_QUEUES` of them (the runtime's environment variable,
    default 4), and a stream is not bound to one: it takes the
    least-loaded queue each time it goes from idle to busy, so one
    stream's successive batches land on different queues. Each queue
    keeps every allocation it has made, and a launch needing more than
    its queue holds takes a new one. Past the single-allocation ceiling,
    140 MiB, a launch is sized to its dispatch instead, and the next
    launch under the ceiling takes a new allocation again.
  - **CUDA holds one per context**, sized for the largest kernel run.
  - **The eri step launches its largest class first** on each ring
    stream (`stack_rank`, by `(la + lb, la)` and then the aux momentum,
    both descending; B is bitwise the same in either order). A queue
    that has run a larger launch runs every smaller one in what it
    holds, so the order takes away most of the staircase a rising order
    climbs. It bounds nothing: a queue whose first launch is a small one
    still climbs.
  - **A derivative pass launches each batch's largest stack first**, by
    the bytes a lane its kernel reports (`fb_three_center_hessian_stack`
    and its gradient, derivative and cubic siblings, the runtime's
    function attributes): the derivative kernels' stack does not follow
    `stack_rank` (nvcc for sm_90 gives `ssd2eri3<1, 1, 6>` 11,728 bytes
    and `<1, 1, 7>` 2,880). Each growth of CUDA's allocation costs about
    20 ms per KiB a lane of its new size on a GH200 (270,336 lanes), 230
    ms to 11,456 bytes, so a pass meeting its classes smallest first pays
    for every step of the staircase: LiH's SA-2 CASSCF cubic chain spent
    1.94 s in sixteen such launches, and 0.46 s in three, one a kernel,
    largest first (#6150).
  - **Measured on the gfx1200** (32,768 resident lanes; `ssperi3`'s
    stack per lane from 0 to 13,072 bytes, `<3, 3, 6>`), beyond the
    budget's allocation. Water's chain in cc-pVDZ / cc-pVDZ-JKFIT takes
    128.6 to 197.1 MiB in its first execute, by which queues its
    batches landed on, and a second execute can add the largest class's
    125 MiB on a queue that had not run it: 322 MiB. In the classes'
    order it took 492.6 MiB, 246 MiB on each of two streams. All 70
    classes on one stream took 950 MiB largest first and 3.7 GiB in the
    classes' order.
  - **The bound per queue is the whole ascending staircase**: the sum
    of the plan's distinct stack sizes under the ceiling, each times
    the resident lanes, reached when a queue meets them smallest first.
    For water that is 17,428 bytes per lane, 544.6 MiB a queue and
    2.1 GiB on four (`steps/tests/chain_vram.rs` asserts it of the
    first execute and a replay together).
  - **What the 4 GiB floor of `device_margin` covers**: every figure
    measured above, the estimate for CUDA at f, about 1.3 GiB in one
    allocation on an RTX 3080 (nvcc's local sizes were not read), and
    the derivative kernels' stack at g orbitals with an aux shell of
    l = 7 or 8: `ssgeri3` and `ssxeri3` at `<4, 4, 7>` and `<4, 4, 8>`
    take 21,120 to 24,496 bytes a lane on sm_86 in every form
    FelizJueves offers, at most about 2.38 GiB on an RTX 3080, under
    the floor's 41,120 bytes a lane there (4 GiB over 104,448 resident
    lanes) and past the 2 GiB it was before (20,560; #2473,
    [`hessian.md`](hessian.md), "The kernels").
    It is not sized for the bound, and it does not cover an f-shell
    plan on HIP in which every queue ends up holding the full range of
    classes: about 3.8 GiB from the one-stream figure, about 15 GiB in
    the classes' order on all four queues. `GPU_MAX_HW_QUEUES` in the
    environment lowers the queue count. An explicit cap takes no
    margin, so its user leaves the room.
  - **g orbitals with an aux shell of l = 8 take about half the floor
    on CUDA, or exceed it on the largest cards, a known limit of such
    runs.** The energy's `ssperi3` reaches `(gg|8)`,
    and its frames grow with the class: nvcc `-O3` for sm_86 gives
    7,888 bytes a lane at `<3, 3, 6>`, 11,136 at `<3, 4, 6>`, 15,648 at
    `<4, 4, 6>` and 19,144 at `<4, 4, 8>` (7,032 of them spills), and
    sm_90 about the same (18,872 at `<4, 4, 8>`). One allocation sized
    for `<4, 4, 8>` is about 1.86 GiB on an RTX 3080 (104,448 resident
    lanes) and 2.30 GiB on an A6000 (129,024), under the 4 GiB floor
    with 1.7 to 2.1 GiB of it left for the rest; and 4.82 GiB on an
    H100 or GH200 (270,336), past the floor. A run whose aux set stops at i (every carried set
    does) holds `<4, 4, 6>`'s 15,648 bytes, about 1.52 GiB on a 3080.
    Nothing here makes room for it; such a run lowers its device cap by
    the figure above. On HIP the g classes' stack is not measured.
  - **A derivative step's stack is larger than the energy's at the same
    momenta, and it is reached last.** At d orbitals over an f aux set
    (cc-pVDZ over cc-pVDZ-JKFIT) nvcc `-O3` for sm_86 gives the
    energy's `ssperi3` at most 2,128 bytes a lane and the gradient's
    `ssgeri3` at most 7,232 (`<1, 1, 2>`; 5,984 at `<0, 2, 2>`,
    5,136 at `<2, 2, 3>`), read with `cuobjdump
    --dump-resource-usage`. On an RTX 3080 a probe kernel of each size
    took 110, 496 and 618 MiB beyond a fresh context, so the gradient
    asks about 510 MiB more of the card than the energy did, at
    `df_gradient`'s first launches, after every step before it
    (#4134). An explicit cap that leaves the energy's room does not
    leave the gradient's: L-RSB's PC-QD-NEVPT2 gradient
    (C24H36N+) at `device_cap_mib = 8704`, which its energy had run
    at, failed at `ssgeri3<0, 2, 2>` after 35 minutes; a gradient run
    lowers its cap by the difference, there to 8000, whose plan the
    budget still accepts with fewer of B's rows resident.
  - **When the room is not there** the run fails with an out-of-memory
    error at the first launch of the kernel that needs it: the eri
    build's first launches, before the first SCF iteration, for the
    largest stack of an energy, and a derivative step's first launches
    for that step's (above). Lower the device cap, or `[eri]
    mem_per_gpu`, by what the stack needs. The error says so itself: a
    launch's out-of-memory status names the kernel stack and this
    remedy ([`gpu_layer.md`](gpu_layer.md), "Statuses").

## Step scratch

Memory a step needs during its body or its `write` and nothing reads afterwards: a
library call's work buffer, a solver's subspace, build intermediates, the
records and work lists. A step declares it in `mem_budget`,
`budget.scratch(gpu, kind, bytes)`, which records a line and charges and
allocates nothing; finish packs it, and the body is lent the region,
and `write` the same region again, nothing carved, as a `WriteScratch`
([`step.md`](step.md), "compute, load and write").

**Two steps' scratch overlaps only if they never run at once**: the
DAG orders them, one reaching the other, or both declare one lock, a
manager's or a GPU's (`fb_core::pack`). A finished node is finished
device work, so a path is a happens-before on the device as on the host,
under any schedule. A lock is the same promise without the order: the
wrapper takes it before the NaN fill and the body and releases it only
after the step-end sync, on every GPU the step has streams on, failed or
not ([`step.md`](step.md), "The wrapper and the locks"), so
whichever holder goes first, its device work is finished before the
next one's begins, and the two may overlap in every scratch pool, not
only the locked GPU's. The lock orders its holders and nothing they reach, so
a step that follows one holder still keeps apart from the other. Every
other pair is unordered here. The packer is first
fit, largest first and then by step name, each region at the lowest
offset clear of every unordered region already packed, so the offsets
are the same every run. Its quality is not its safety: any placement
that keeps unordered regions apart is safe, and a poorer one costs
bytes. Beside the peak it reports the plain sum and the lower bound, the
heaviest set of regions no two of which are ordered, so a DAG that packs
badly shows itself. That every packing keeps unordered regions apart,
ends each region by the peak and lies between the bound and the sum are
`pack`'s postconditions, and that the bound's set is such a set weighing
it `lower_bound`'s, checked on every packing a debug build makes.

**The step-end sync carries memory safety.** Pinned scratch needs it
whole: the host writes pinned bytes inside the body or `write`, and the device reads
them through copies done by the time the wrapper's sync returns. Any
change to the sync is a change to this rule.

**One layout per step.** A step's region holds several slices of
scratch. A `Layout` lays them out, each `Span` at the next 64-byte boundary;
`mem_budget` declares `Layout::bytes` and the body builds the same layout
and carves its spans from the `Lease`, `device` for a `DeviceScratch` and
`pinned` for a `PinnedScratch`. A span past what was declared is refused at
the carve, always on.

**A lease cannot escape, and its scratch never overlaps.** A lease
borrows the ledger for one call, the body's or `write`'s, and what it
carves borrows the lease, so no scratch can be stored in an `Output`. A
span is neither `Copy` nor `Clone`, each carve is recorded, and one that
meets scratch already carved panics, so two layouts over one region cannot hand out one byte
twice; a step holds one lease at a time. Only the step wrapper leases:
`Ledger::lend` is the crate's own, and the public `Ledger::lease` a test
build's (`fb-core-gpu`'s `test-support` feature). `lend` records each live
lease's regions and refuses, always on, one that meets another step's,
naming both: two steps that share bytes are leased one after the other,
which the DAG and the locks already hold every step to.

**A manager call made again carves once.** An ERI manager call whose
scratch is the step's lease and outlives the call (`fit`,
`three_center`, `hessian`, `transform_derivative`, `jk_derivative`)
takes it in a `ResidentScratch`, carved by its first call at the offset
the step names and reused by every later one, which zeroes or writes
each slice before it reads it. So a step that
walks a molecule a batch of atoms at a time makes each call once a batch
from one region, its bytes the call's `*_scratch` at that offset, not a
batch's count of them, and a call made again gives what it gives once.
One scratch serves one kind of call (`transform_derivative` and
`jk_derivative` are one, their records the same); a step that makes several lays
their regions one past another, each call's `past` the bytes before it.

**Addresses hold over a replay; contents do not.** A step gets the same
region on every run, and what is in it on entry is undefined. With the
ledger's `nan_fill`, the wrapper fills each lease's host regions with
`0xFF` before the body (`Lease::fill_host`), a NaN to every `f64` read before
it is written, and its device regions on the step's stream
(`Lease::fill_device`).

## Tenants of an Output's buffers

A manager reuses its own buffers: its rings carve the same pinned staging
and the same device buffer on every turn, typed pieces of one `Output`'s
bytes, as a step's body carves its lease. `PinnedBuf::tenant` and
`DeviceBuf::tenant` take a `Span` of a `Layout` over the buffer's bytes
and return a `PinnedTenant` (a host slice, and the host end of a copy) or
a `DeviceTenant` (a device slice), several live at once.

**Each carve is recorded in the buffer, always on, and a tenant's drop
clears it.** A carve that meets a live tenant panics at the caller's
line, so no two tenants overlap, and the same span is carved again
once its tenant is dropped. A pinned tenant moves into its copy's
`Pending` and comes back by its sync; a `Pending` dropped unsynced leaks it, its
record stays, and a carve that meets those bytes panics while the copy
may still read them.

**A tenant holds the allocation by an `Arc`, and the whole is not
reached beside it.** A tenant keeps the buffer's allocation alive, so a leaked one leaks
the memory rather than freeing bytes a copy may use. The carve takes the
buffer by `&mut`, so no slice of the whole is alive at it (a
`compile_fail,E0502` doctest), and while a carve is recorded, live or
leaked, every reach of the whole (the pinned slice, the device pointer a
call takes) panics. A device buffer split at a byte offset
(`DeviceBuf::split_at`) is two buffers of one allocation, each reached
whole and carved apart from the other: a reach panics only while a carve
meets its own bytes. A part starts where the cut is, not on a `Layout`'s
64 bytes, so a tenant that would not start aligned to its element type is
refused, always on.

**Every record is a run of the allocation's bytes**, never empty, an
invariant of the records checked around each carve, reach and release in
a debug build. The always-on carve check above is what keeps two
records apart.

## Finish

`Ledger::finish` is the budget DAG's last node, over the steps and what
each reads:

1. Takes the DAG's transitive closure and packs each gpu and kind's
   scratch into one scratch pool, regions in step-name order. Every
   region is checked inside its pool, always on, whatever the packer did.
2. Adds each packed peak to its counter, and the handle workspace to each
   gpu's device counter, and checks each against its cap again; checks
   heap and pinned, the packed pinned scratch included, against the host
   cap.
3. Seals the ledger: a `Budget` call after it panics, naming the step.
4. Refuses or accepts. Over any cap, it returns an `Allocation` error
   whose message is the whole table and allocates nothing more: the one
   place in the layer that error is a value
   ([`diagnostics.md`](diagnostics.md), "Allocation is a planning-time
   error"). Otherwise it allocates the scratch pools and each gpu's workspace,
   aborting as every create does if the machine refuses bytes the
   budget accepted, fills each claim and resident heap buffer, and logs
   the table at `info`.

Between steps 2 and 3, with the claims granted, it gives each resident
heap buffer its ranges and charges a `Resident::Direct` one its streamed
elements, before the host check ("One declaration of resident rows").
Step 4 makes those buffers and the claims' device memory on an accepted
plan.

**What it leaves is its postconditions.** Once it has run, every counter
is its table lines' sum and what the node added to it (its packed
scratch, and on a gpu's device column the handle workspace and the
remainder granted), and an accepted plan has every counter within its
cap; a claim's grant is its leading units within what the cap leaves,
the grant's postcondition. Each charge keeps its own column's sum: the line, the counter
and the `over` flag move under one lock, so a worker reading them under
it sees them agree. All are debug contracts of the ledger
([`testing.md`](testing.md), "Postconditions and invariants").

**The remainder is granted last, in rank order, and refuses nothing.**
A step whose `Output` can use any amount of device memory and needs none
of it (the `eri` step's resident rows of B, with `[eri] mem_per_gpu`
unset) claims a gpu's remainder in `mem_budget` at a `Rank`: a list of
units, each its bytes (`Budget::claim`). `Rank` declares the order, so
no claimant picks a number: `EriRows` (B's rows), `LambdaCore` (Λ's
leading orbital rows through the core, frozen and correlated, at every
seed), `BMoCorners` (B in the MO basis's B_cv rows, then B_vc's),
`BMoWhole` (B in the MO basis whole), `GammaStores` (the CASSCF
gradient's Γ stores and partner T^w, an orbital row of each a unit),
`LambdaRest` (Λ's other rows). A claim
charges nothing, so it is outside the sum and the plan is accepted or
refused without it. In step 2, with every other charge of the gpu
counted (the `Output`s, the packed scratch, the handle workspace),
finish grants the gpu's claims in rank order, each the leading units the
cap still holds, at most its own, and adds them to the counter, which so
never exceeds the cap. Strictly: once a claim is cut short every higher
rank is granted nothing, so a short card gives the claims up in the
reverse order. One claim a rank a gpu; a second panics, naming both
steps. One step may hold several ranks (Λ's two), each claim a range
of every one of the step's resident heap buffers. The memory is
allocated with the scratch pools into the claim the claimant's `Output`
holds (`Claim::take`); `Ledger::remainder` is the sum of the gpu's
grants. Units may be of unequal size (the conventional ERI's shell row
blocks, each the bytes it grows its batch's rectangles by, so the grant
may end inside a batch, which the claimant cuts there), and each states
the elements of the step's resident heap buffers it makes resident
("One declaration of resident rows").

- **It is exact at plan time.** The grants are a function of the cap
  used, the other charges and the ranks, so they are the same under any budget order, and a
  dry budget checked against the cap the run uses, with the run's
  charges, grants the same bytes, line for line of the table (a dry budget on the cards,
  below).
- **What a later step can count on** is what it declared, all of it:
  every step's `Output`s and scratch are charged before the remainder is
  granted, whichever step budgets first, so the claim takes nothing a
  step asked for. What it does take is the room under the cap nobody
  asked for, which is then gone for the calculation: on a card where the
  claim is not granted its most, the device total is within one unit of
  the cap. A step that needs device memory it does not declare has none,
  as before; the margin is outside the cap and untouched.
- **An explicit cap is filled to the cap.** A defaulted cap keeps its
  margin under the claim as under any charge. An explicit one takes no
  margin, so on a card it does not fit whole, the claim leaves the
  kernels' stack only what the cap's writer left ("Caps and margins");
  `[eri] mem_per_gpu`, set, bounds the rows as before.

**The table** opens with its state and its `cards:` line. Then comes a
line per step, a cell per column (device and pinned per gpu, the heap),
for what its `Output`s hold, and their sum. Then each scratch pool's
packed peak beside its plain sum and lower bound, the handle workspace,
and the remainder granted where a step claimed one. Then the totals, and
the totals once given back where a step declared heap its body gives
back. Each device cap used is beside its cap as written, and the host's
total is against its cap used and as written. A refused plan follows a
defaulted device cap that was read from its card with that reading, the
gpu's free memory and the margin taken from it, kept from setup and
never read again, so a refusal on a card another tenant holds says so;
a written cap prints as written. Below these, per gpu with
claims, a line per claim in rank order: its rank, the claimant, its units granted of its most, and a unit's
bytes. Per step whose body gives heap back, its bytes, exactly, and how
many of them are given back, with the remainder that is short where some
are kept. Per `Direct` buffer with resident rows, its streamed bytes and
its resident rows. Then each scratch pool's regions with their offsets,
and the locks each step declared. Steps are in name order, so the text
is the same under any budget order.

**A dry budget reads the cards it names.** `--budget-only` budgets
with no buffer allocated and nothing run, and where the runtime sees a
card it does so on the cards `[resources] devices` names
(`Backing::DryOnCards`): their handles and the clique are made as a run makes
them, each defaulted device cap is read after them ("Caps and margins")
and each solver's work buffer is asked of its handle, so its table is the
run's, the remainder, the resident rows and the heap streamed or given back with it.
With no card visible it reads none (`Backing::Dry`): a defaulted device
cap is `none`, so the claim is granted its most, and a solver's work
buffer counts as zero, so a run of a plan that holds one can grant fewer
units, by at most the buffer's bytes. The table's `cards:` line says
which, and its `cap used` line is the reading less the margin when cards
were read and the cap defaulted, `none` when none were, and the written
cap (clamped to the reading where there is one) when written. The
device-free tests budget over `Backing::Dry` with written caps.

**A lock's rank is its type's.** A step declares the locks the wrapper
takes for it (`Budget::locks`), each a `LockId`: every manager first, then the gpus by
index, `Ord` derived in that order. `Ledger::locks_of` hands a step's set
back in that order, for the wrapper to take ascending.

## Batched only

Every step over an O(N³) or O(N⁴) tensor has a batched path and no
other. The unbatched case is the batched one with a single batch on a
single GPU.

| What a step holds | Rule |
|---|---|
| Everything O(N²): the n_ao² matrices, the metric and its factor, the records | Resident whole on the GPUs it needs. It fits or the plan is refused: a dense eigensolve at n_ao cannot be batched |
| The O(N³) tensors: (μν\|P), B, a derivative of B | Built and contracted a batch at a time, and never required resident: every size runs with B on the host heap alone. A GPU keeps rows of B resident only inside the step limit, as many as it leaves beside the batches, or, the limit unset, in the remainder of its device cap; a sweep streams the rest |
| A run of atoms' fitted derivative blocks of B, `B^[x]` or `r^x`, `3 s n_aux n_left n_right` (`EriManager::transform_derivative`, `transform_derivative_response`; `n_mo²` at both factors C) | The caller's slab on gpu0 a run at a time, nothing held for every coordinate; the call's batches of B's rows are the ERI buffer's on every GPU, both gauges one body and one least, a plan under it refused by `transform_derivative_fits` naming `[eri] mem_per_gpu` |
| The O(N⁴) slabs of the conventional ERI: `G`, and `X` with an open shell, each a symmetric triangle over AO pairs, about n_ao⁴ bytes in fp64; and the explicit orbital Hessian, a symmetric triangle over the rotations ([`hessian.md`](hessian.md), "The explicit orbital Hessian") | As B: on the host heap in packed rows, built and swept a batch of rows at a time, never required resident. A GPU keeps resident only rows it built itself, inside the step limit, or, the limit unset, in the remainder of its device cap; a sweep streams the rest. No GPU's resident rows need another's columns, so nothing is filled ([`conventional_eri.md`](conventional_eri.md), "What it holds") |
| The kept exchange's blocks, the inner CPHF operator's ([`hessian.md`](hessian.md), "The kept exchange"): `n_vir²` in `f32` a kept localized occupied pair, with U and the store's `(ai\|Q)` in `f32` | Resident in the caller's device buffer, one a GPU, each GPU a run of the kept pairs and of the aux rows, `EriManager::kept_exchange_len` elements, in a plan made before the localization at `[scf.response] max_kept_pairs` pairs, absent the all-pairs bound: `hessian_response`'s step scratch on every GPU under `[scf.response] kept_pair_threshold`, gpu0's after the response part's own and the localization's, a plan past a device cap refused naming the key and the bytes; a buffer under the run the norms keep is refused, `Unsupported`, before a block is built, naming `max_kept_pairs` where it is set. Never required: the pairs a localization keeps grow as the molecule does, so the blocks are about `n_occ n_vir²`, under the explicit orbital Hessian's `(n_vir n_occ)²` (0.76 GB at gly5 against 2.29 GB, at most 7.4 GB at gly10 against 32.2 GB), and where they do not fit the caller keeps the store's product. Built a batch of pairs and of aux rows at a time, tenants of the ERI buffer |
| The batch width | The widest whose bytes fit the step limit, and no wider than its staging buffer holds, which bounds a batch by the rows it stages alone: a gradient batch that streams no row of B is past the J/K width ([`gradient.md`](gradient.md), "The batch's width"); none fits: refuse, naming the step's key, its value and its least bytes |
| The step limit | Covers the batches and their rings and the resident rows of B or of the conventional slabs, not the O(N²) residents, which the cap admits or refuses. A fixed constant by default, for the batches alone; the config overrides it, which is also how a test forces many batches on a small molecule. For `eri`, `[eri] mem_per_gpu`: unset, the batch widths are 2 GiB's and the resident rows are the remainder's ("Finish") |
| What is charged | What is used, never the limit. Limits need not sum to the cap |

- **Every GPU step is built batched and for every GPU, or not built.** A
  feature is not added until it runs on a single node's GPUs, one GPU
  being the case of one.
- **`[nevpt2]` is the one exception, by its milestone's decision.** Its
  class walks run on gpu0 alone; only the transforms and F^I's J/K call,
  the manager's, span every GPU, and dealing the walks over the GPUs is a
  later milestone's. Its `n_act⁶` arrays, dm3, f3ca and f3ac and their
  bars, are kept whole. Everything O(N³) is batched as above: B_cv and
  B_vc on the host, streamed through two slots or their thirds, and B_aa, B_ca and B_va
  whole on gpu0, `n_aux n_act` times an orbital count; its O(N⁴) slabs a
  batch at a time, never required whole ([`nevpt2.md`](nevpt2.md), "Where
  it runs and what it holds"). Its gradient holds B in the MO basis on
  the host and Λ a buffer a seed, with four ranked claims on gpu0 in the
  round's order: `LambdaCore` (Λ's core rows, which the walk's bars on
  B_cv and B_vc are added onto there), `BMoCorners` (B_cv's rows then
  B_vc's, which the walks fetch), `BMoWhole` (B whole, which z^c's
  batches read) and `LambdaRest` (Λ's other rows, which the orbital
  source reads), and none in a Hessian's or a cubic's plan. B's rows are
  resident rows, never required whole: a run outside the grant takes the
  host route, and the bars on rows past Λ's grant go down onto Λ's host
  rows a run at a time, and what works on them is batched under a cap
  ([`nevpt2_gradient.md`](nevpt2_gradient.md), "What it holds"). The
  derivative pass's Γ stores and partner, `df_gradient`'s, are whole on
  the heap, and its claim `GammaStores`, after `BMoWhole`, makes their
  leading orbital rows the pass's device part on gpu0, under the same
  condition; rows past the grant take the host path
  ([`casscf_gradient.md`](casscf_gradient.md), "The store and the
  pairs").
- **Width stops mattering early.** In the prototype's single-GPU build
  (`experimental/rust/df_batched`, removed after `b0935805`) the time is flat past about 20
  batches, and a width of one costs 5.6× to 11.6×. The Hessian's
  derivative J/K is the step it holds least for: a run of atoms builds
  only its own cells, but its kernel's launches cost the same however
  few cells they hold, so one atom a batch is 4.7× the widest at gly5 on
  the RTX 3080 ([`measured/hessian.md`](measured/hessian.md), "The atom batch's width").
- **No "what is left" in a width.** A width is a function of the step's
  own limit, so `mem_budget` stays local and order-free. What is left goes
  only to the claims on the remainder, which finish grants in rank order after
  every step has budgeted: they change no width and refuse no plan ("Finish").
- **The unset `[eri] mem_per_gpu` never costs a plan.** The plan is
  accepted or refused on the ERI buffer at 2 GiB's widths with no resident
  row. Whenever the plan with the rows 2 GiB would have kept resident fits its cap,
  the cap leaves at least those rows' bytes, so no fewer are resident; a
  cap the 2 GiB plan did not fit is accepted with the rows it does leave,
  down to none.
- **A width of one is logged at `warn`**; the user raises the limit.
- **The unset key widens no batch from the card.** With `[eri]
  mem_per_gpu` unset the Hessian's ERI buffer is the larger of 2 GiB and
  the plan's least ([`hessian.md`](hessian.md), "What it holds"), never
  the remainder, so a large molecule runs at the narrowest atom batch
  however much the card leaves; the run logs at `info` the batch it
  chose and that the key widens it, with the value that holds every atom.
  The rule takes no exception (#2428): widening from the remainder would
  be a width read off what is left. Its premise, that width stops
  mattering early, holds only in part for the derivative J/K: a run of
  atoms builds only the cells it reads (#2428), but still launches every
  aux block, so a one-atom batch costs about a walk's launches once an
  atom, 4.7 times the widest at gly5 on the RTX 3080, down from 10.9
  ([`measured/hessian.md`](measured/hessian.md), "The atom batch's width").
- **A size fixed only by an earlier step's run is allocated at the bound
  `Dims` gives**: a screened pair count, the orbital count after dropping
  linear dependencies. B's pair count is the count in the tree's own pair
  layout (270,497 pair columns on gly10, where n_ao(n_ao+1)/2 gives
  269,745). On a large sparse molecule that wastes host memory, and a
  replay can never outgrow its buffers.
- **A size a step chooses at run time is allocated at a bound set in
  setup.** No such step is built; the rule is for the first. AVAS's
  active space is bounded by its labels: at most twice the MINAO
  functions they name, capped by `avas_max_ncas`, as
  `cpp-final:src/pipeline/shape`'s `largest_active_space` does, and the CI is sized
  at the largest determinant count at or under that bound. A run that
  selects past the bound fails, as a `Result` naming the count it wanted;
  it never truncates, which would change the chemistry unannounced. A
  bound too large is refused in budget mode, before anything runs.

What can still be refused: a plan whose O(N²) data does not fit its GPUs,
whose B or conventional slabs do not fit the host, whose step limit holds no batch, or whose
`Output`s, each fitting alone, do not fit summed down a chain. The last
is the sum's price; the remedy is a narrower batch in the step concerned,
and past that `Output`s packed by the closure, built when a chain is
first refused.

### Adaptive widths

A width a step fits to its limit is one routine's, `fb_core_gpu::budget::widest`
(#1602), and a step hands it two things. **Its admissible widths**, ascending,
the last the most it wants: the widths its dimensions allow (each extent
of a batch within a 32-bit index), less any it rules out apart from
bytes. **Its bytes at a width**, device and pinned, read off the layout
it allocates at that width, never a second formula beside it, and
non-decreasing over the admissible widths in each kind. The routine
bisects and keeps the widest whose bytes are within the room in **both
kinds**; none when the least is not, and the step refuses, as the table
above has it.

- **The room is the step's own limit**, the same in both kinds where one
  key bounds them, never what is left of a cap at the step's place in the
  order: that would be a width read off what is left, which "No 'what is
  left' in a width" above declines (#2428).
- **The width is the step's to log**, in its line of widths
  ([`diagnostics.md`](diagnostics.md), "What a step says"), as before.
- **Widths need not be an interval.** A step that wants powers of two, or
  any width but those that cost the same as a narrower one, lists those.
- **Its users**: `hessian_response`'s atom batch (atoms 1 to `n_atom`,
  admissible where the batch's extents fit a 32-bit index and its J/K
  call on response densities fits the buffer made at its least, its bytes
  `batch_least`'s), its CPHF's column block over the triangle
  (coordinates `3 s` to `3 n_atom`, its bytes the layout's past the
  batch's block within a fixed 512 MiB room of its own,
  [`hessian.md`](hessian.md), "The CPHF's column block"), `df_cubic`'s coordinates, `df_hessian`'s cross-term
  columns (`hessian_least`'s) and `cubic_response`'s atoms, blocks and
  slabs (#3039), each moved with its plans unchanged. `df_cubic`'s bytes
  are still a formula beside its layout, `run_bytes`, until #3047. The
  DF-MP2 response phase still fits by hand. The ERI manager's batch
  widths bisect by the range form, `fb_core_gpu::budget::widest_in`,
  taking the least when none fits: they fit a share of a buffer already
  made, not a step's own limit.

### Demands

A step that calls into a manager another step owns needs the manager's
buffer to hold its call's least batch, and only the reader knows that
least. **The reader declares it, the planner folds it, the producer reads
it** ([`step.md`](step.md), "Demands and requests").

- **The reader declares** in `Step::demands`, once per step it reads and
  calls into: `Demands::bytes(step, device, pinned)`, the largest least,
  device and pinned per GPU, over the calls it makes. It is a function of
  the shared setup and the GPU count, never of the planned set, and it
  compiles only for a step in its `Reads`.
- **The planner folds.** Budget mode begins with every planned step's
  `demands`, in the DAG's one order, folded per producer: the largest
  device bytes and the largest pinned bytes, each with the name of the
  reader that set it (`fb_core_gpu::budget::Demand`). Then every
  `mem_budget`, each handed its fold on its `Budget`.
- **The producer reads** `Budget::demand()` in `mem_budget`: zero and no
  name where no reader declared. `eri` makes the manager at it and
  imports no reader's module, and its refusal of a set `[eri]
  mem_per_gpu` under the least names the reader whose demand set it.
- **The manager checks.** The `EriManager` keeps the least it was made
  at, and each orbital-block call with a least-batch function (the
  transform, the three-index density against B, the fitted Coulomb
  vector, the MO store, the explicit orbital Hessian and its product, and
  the MO store's two products) holds its own least within it, a debug
  contract: a reader that calls without declaring fails on water in every
  gate, where the default buffer, 2 GiB, would hold its batch and hide the
  omission. A derivative call (the derivative J/K, transform and
  three-index density, the three-centre pass and walk, the Hessian's
  cross terms, the cubic's first order), whose batch its caller picks,
  checks its least batch, one atom, one column, one GPU, and nothing
  past the derivative kernels' reach, where it refuses. The
  `ConventionalManager` has no least-batch function: its build and J/K
  call are sized at `new` from its own dimensions.

`mp2_pairs` is the model reader: it declares the transform's least of the
(active occupied, virtual) blocks. Every other step that calls the
manager declares its own calls' the same way.

## The MO store

The fitted tensor carried to the SCF's orbitals by blocks, the
`mo_store` step's `Output` (#2490), for the readers that work in the
orbital basis: the CPHF's product (#2483), the explicit orbital Hessian
(#2491), the gradient's `A` (#2583), the CCSD's dress phase (#3173).

| Block | Row `Q` | Doubles |
|---|---|---|
| `(ij\|Q)` | the occupied triangle, `i ≥ j` | `n_aux n_occ (n_occ + 1) / 2` |
| `(ai\|Q)` | every virtual against every occupied orbital, `n_vir × n_occ` column-major | `n_aux n_vir n_occ` |
| `(ab\|Q)` | the virtual triangle, `a ≥ b` | `n_aux n_vir (n_vir + 1) / 2` |

- **After the SCF, beside B.** The step reads `eri` and `scf` and runs
  once the orbitals are converged. AO B stays `eri`'s `Output`, read by
  every step that reads it today; the store overwrites nothing of it. The
  price is host memory: the three blocks are about one more packed B
  (0.995 of it at gly5), and the build's chunk an eighth of them more.
- **On the host, in aux rows.** Each block is `n_aux` rows, row `Q` one
  contiguous run, so a batch of aux rows is one slice, as it is of B's
  host copy; the triangles are packed by rows of the lower triangle, as
  PySCF packs a transformed `cderi`. Never required resident.
- **Built by the manager, batched over B's rows on every GPU.**
  `EriManager::mo_store` is a run of the manager's orbital-block
  transforms (`EriManager::transform`), each over every GPU's share of
  B's rows, its resident rows where they lie and the rest streamed, at
  the transform's aux batch inside `[eri] mem_per_gpu`: per aux row
  `B_Q C_left`, then `C_rightᵀ (B_Q C_left)`, about `2 n_ao³`
  multiply-adds a row. A transform takes as many left orbitals as the
  chunk holds against the right run their rows read (a triangle's left
  `p0..p1` against `0..p1`), and the host copies its aux-fastest chunk
  into the blocks' rows.
- **No resident MO row.** `eri`'s claim holds B's rows; the store
  claims nothing and keeps nothing on a GPU: every reader streams
  its rows. The CPHF's products stream every block once a product, an
  aux batch at a time through the ERI buffer. The explicit orbital
  Hessian reads the blocks once, in its build, and then streams its own triangle, never
  resident either ([`hessian.md`](hessian.md), "The explicit orbital
  Hessian"): at gly5 a sweep over the 2.29 GB triangle is short beside
  the fitted J/K call it replaces, so the remainder stays B's.
- **Every block, where it is wanted.** The plan holds `mo_store` exactly
  where `[ccsd]` reads it, a required read of `ccsd`, whose dress phase
  takes the three blocks each turn ([`ccsd.md`](ccsd.md), "The phases";
  #3173), and where `hessian_response`'s options request it; the step
  builds all three blocks: with `[scf.response] mo_store_product` (on by default; a plan
  the host cap refuses with the store is refused, naming the key, the
  store's bytes and the cap: the CPHF's products and G(D_S^x) read them,
  [`hessian.md`](hessian.md), "The CPHF's product from the MO store") or
  with `[scf.response] explicit_orbital_hessian`. `df_gradient` and
  `hessian_response` read it optionally, `Option<MoStoreStep>`
  ([`step.md`](step.md), "Reads and the optional read"), so
  where nothing requests it the plan does not hold it. The vir-vir block
  is the large one and only the response reads it, so a gradient alone
  plans no store. The occupied block is the
  gradient's `A` before its fit, held once: where a run built the
  store, the gradient reads `(ij|Q)` from it and skips its first pass
  (#2583, [`gradient.md`](gradient.md), "The passes"), rather than
  forming a second copy.
- **Its files are the blocks.** `mo_store_oo.npy`, `mo_store_vo.npy`
  and `mo_store_vv.npy`, each `n_pair × n_aux` in Fortran order, the
  rows' bytes as they are, so numpy's transpose is PySCF's transformed
  `cderi` and a written store is a direct check against it
  ([`step_files.md`](step_files.md), "Files"). Its `[mo_store]` config table
  holds `write` and `load`, under the Hessians' calculations and
  `[ccsd]`, and is refused where nothing requests the store; it writes
  nothing by default, and a load needs the SCF loaded from the same run,
  since the blocks are in its orbitals.
- **What the plan refuses**: a set `[eri] mem_per_gpu` under the store's
  least transform at one aux row (`EriManager::mo_store_fits`), and the
  blocks with the chunk past the host cap, naming their bytes, both in
  budget mode.

**What the build measured.** gly5 in cc-pVDZ over cc-pVDZ-JKFIT (379
AOs, 1861 aux functions, 80 occupied and 299 virtual orbitals), on the
RTX 3080 (CUDA), a release build, one run, `[eri]` at its defaults and
`[scf]` loosened to stop after a few iterations: `mo_store` took 1.79 s,
against `eri`'s 1.04 s and the SCF's 1.53 s, over eleven transforms (one
occupied, three vir-occ, seven virtual) at aux batches of at least 231
rows, every row of B resident. The store is 1.07 GB, 0.995 of packed B's
1.08 GB, and its chunk 134 MB.

The bar of the store's case is the two gemms' rounding against `C_pᵀ B_Q
C_q` summed on the host from the same run's B and C: `(2 n_ao + n_ao²) ε`
of the largest `Σ_mn |C_mp| |B_Q,mn| |C_nq|`, on water and carbon
monoxide, at forced batches and over two logical GPUs of one card
(`fb-steps`' `steps/src/steps/mo_store.rs`).

## What the budget measured

The prototype's numbers, of the design `fb_core_gpu::budget` and `fb-steps`
port: RTX A6000 (CUDA), 2026-11-26, a release build, one run each, cc-pVDZ
over cc-pVDZ-JKFIT; the chain's times are
[`programming_model.md`](programming_model.md)'s, "What the chain
measured".

**The budget against the old path's block.** One GPU, the same runs through
the Rust path the steps replaced, deleted since (#1875), which laid every
buffer out in one block per column (`schwarz_threshold = 0`, its blocks as it
logged them) and through the steps, at the default step
limit of 2 GiB and at the least `mem_per_gpu` each molecule accepts (budget
mode alone, the solver work buffers added from the default run).

| Molecule | Old path: device block | pinned block | heap block | The steps at 2 GiB: device | pinned | heap | The steps at the least limit: device | pinned |
|---|---|---|---|---|---|---|---|---|
| Water | 33.35 MiB | 322.00 KiB | 292.02 KiB | 130.73 MiB | 721.06 KiB | 301.00 KiB | 129.21 MiB | 213.34 KiB |
| Ethylene | 37.44 MiB | 1.19 MiB | 2.16 MiB | 143.09 MiB | 4.85 MiB | 2.19 MiB | 130.74 MiB | 663.62 KiB |
| Benzene | 62.26 MiB | 6.90 MiB | 28.39 MiB | 307.19 MiB | 59.86 MiB | 28.59 MiB | 140.05 MiB | 3.36 MiB |
| gly5 | 906.52 MiB | 263.87 MiB | 1.00 GiB | 1009.41 MiB | 293.24 MiB | 1.01 GiB | 251.22 MiB | 37.37 MiB |
| gly10 | 3.01 GiB | 989.67 MiB | 7.27 GiB | 1.31 GiB | 383.90 MiB | 7.28 GiB | 585.07 MiB | 140.30 MiB |

- **The heap is the same**: B, packed, on the host in both. (Measured
  before B's resident rows left the host; on one GPU the budgeted heap
  is now the rows that stream alone, "One declaration of resident rows".)
- **The device total is the batch widths, not the sum.** the steps' is the BLAS
  workspace (128 MiB against the old path's 32 MiB) and the ERI buffer, whose
  batches the staging bounds: 792 MiB at gly5, 881 MiB at gly10. The old
  block was its adaptive widths, chosen at planning.
- **What the sum can cost is what lies outside those two**: the other
  `Output`s and the packed scratch, 89 MiB at gly5 and 329 MiB at gly10. A
  fold over lifetimes could recover part of that and no more.
- **At the least limit the sum is under the old block** on the glycine
  chains, 3.6× and 5.3×. Less each path's workspace it is on the small ones
  too: 1.21 MiB against 1.35 MiB on water, 12.05 MiB against 30.26 MiB on
  benzene.

**Budget mode and the staging**, at gly10 (734 AOs, 3606 aux), where B
is 7.27 GiB:

- **Budget mode was B's pages, and they were small ones.** At gly10, 5.7 s
  on one GPU and 6.5 s on four: touching B's 7.27 GiB took 5.3 s with huge
  pages asked for (7.6 s without), about 1.4 GiB/s, and the rest was
  page-locking each GPU's 272 MiB of staging, about 0.3 s a GPU. The touch
  then read each page's first element and wrote it back, and the read is
  what cost the huge pages ("The budget"): B was backed 4 KiB at a
  time whatever the advice (#2589). The same touch on bare metal (a Ryzen
  9 5900X, kernel 6.8, the prototype's
  `experimental/rust/v0.0.4/examples/touch_probe.rs`, removed by
  `0eeaf1b1`) took 0.52 s with huge pages, 14 GiB/s, and 2.67 s without,
  which read as the VM's cost; it was the touch's.
- **Written first, B's touch is 0.7 s.** On a 2×A100-40GB VM (kernel 6.8,
  huge pages `madvise`, 2026-12-04, a one-off probe of a fresh 7.27 GiB
  buffer, twice in one process, the second as the first): 5.0 s read then
  written with the advice (no huge page granted, `AnonHugePages` 0) and
  6.8 s without it; 0.73 s written alone with the advice (the whole buffer
  in huge pages, 10 GiB/s) and 4.4 s without it. Threads do not recover
  what the read loses: 6.6 s on four and 3.4 s on twelve, read then
  written.
- **Setup and budget mode on one GPU and two**, the same VM, gly10, one
  run each, each stage timed by hand, before the touch was a write alone
  and after:

  | | DF-RHF, one GPU | DF-RHF, two | DF-MP2, one GPU | DF-MP2, two |
  |---|---|---|---|---|
  | Setup | 0.29 s, 0.20 s | 0.95 s, 1.08 s | 0.31 s, 0.29 s | 1.12 s, 0.97 s |
  | Budget mode | 0.35 s, 0.35 s | 6.12 s, 1.33 s | 1.88 s, 0.62 s | 7.85 s, 1.73 s |
  | of it, B's touch | none | 5.49 s, 0.70 s | none | 5.67 s, 0.71 s |
  | of it, B_ia's touch (1.77 GiB) | | | 1.42 s, 0.18 s | 1.34 s, 0.18 s |

  On one 40 GB card every row of B is resident, so the host holds none of
  it and budget mode touches none ("One declaration of resident rows"); on two
  B is whole on the host for the build, which
  is why the touch showed as a cost of the second GPU. What a second GPU
  still adds is the libraries': its context and handles, 0.13 to 0.18 s;
  the collectives library's communicator over the two devices, 0.50 to
  0.58 s, made in setup
  ([`gpu_layer.md`](gpu_layer.md), "The runtime"); and page-locking its
  272 MiB of staging and its pinned scratch, about 1 GiB/s, 0.25 to
  0.3 s and 0.01 to 0.14 s.
- **Staging is bounded: 64 MiB a buffer of the build's ring, 128 MiB a
  buffer of the J/K call's.** A GPU page-locks two of each, and the larger pair
  is what its pinned buffer holds. The build's time does not move with its
  bound.
- **Page-locking does not overlap.** With each GPU's staging page-locked on
  a thread of its own while another touched B, the locks finished one after
  another and the touch slowed beside them: 6.8 s on four GPUs against the
  6.5 s of taking them in turn. They are taken in turn.

## Open questions

- **Packing `Output`s too**, by the same closure from producer to last
  reader: deferred until a chain is refused for its sum
  ([`programming_model.md`](programming_model.md), "What the model
  covers").
- **The default step limit for `eri`**: the measured value in place of the
  2 GiB placeholder, now the batches' alone.
- **Packing quality** on real configs: the table's lower-bound line answers
  it on each.
- **Pinned pages and NUMA**: a pinned buffer is touched by whichever
  worker runs its step's `mem_budget`.
