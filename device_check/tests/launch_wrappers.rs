//! No launch wrapper of the workspace allocates, synchronizes, records or waits on
//! an event, copies, sets or reads the current device, or opens a profiler
//! range: a wrapper only enqueues (`docs/gpu_layer.md`, "Layering"). The
//! grep the design promises, over every `.cu` and `.cuh` of the workspace's
//! directories ([`workspace_dirs`]), with
//! comments removed, in every spelling a call can take: the vendors'
//! (`cudaMalloc`, `hipMalloc`), wwr's C++ (`wwrMalloc`) and its C ABI's
//! (`wwr_malloc`). Tier 3: it reads files and nothing else.

#![expect(clippy::unwrap_used, reason = "a test binary")]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// The forbidden calls, after a `cuda`, `hip` or `wwr` prefix (camel case).
const CAMEL: &[&str] = &[
    // Allocation.
    "Malloc",
    "Free",
    "HostAlloc",
    "HostRegister",
    "MemPool",
    // Synchronization, and the event calls.
    "DeviceSynchronize",
    "StreamSynchronize",
    "StreamQuery",
    "StreamWaitEvent",
    "Event",
    // Copies, a read-back among them.
    "Memcpy",
    // The current device.
    "SetDevice",
    "GetDevice",
    "DeviceReset",
    "DeviceSetLimit",
    // Capture: never a launch wrapper's.
    "StreamBeginCapture",
    "StreamEndCapture",
];

/// The same calls in the C ABI's spelling, after `wwr_`.
const SNAKE: &[&str] = &[
    "malloc",
    "free",
    "host_alloc",
    "host_register",
    "mem_pool",
    "device_synchronize",
    "stream_synchronize",
    "stream_query",
    "stream_wait_event",
    "event",
    "memcpy",
    "set_device",
    "get_device",
    "device_reset",
    "device_set_limit",
    "stream_begin_capture",
    "stream_end_capture",
];

/// Profiler ranges, NVTX's and rocTX's and wwr's.
const RANGES: &[&str] = &["nvtxRange", "roctxRange", "wwrTxRange", "wwr_tx_range"];

/// `source` with `//` and `/* */` comments blanked, newlines kept. It
/// copies whole spans up to the next `/` or `"`, each found by std's
/// search for one character, so the walk over the emitted kernels' tens of
/// megabytes is not a loop per character in a debug build.
fn strip_comments(source: &str) -> String {
    // The offset of the next `c` in `source` at or after `from`, else its
    // end.
    let next = |c: char, from: usize| source[from..].find(c).map_or(source.len(), |e| from + e);
    let mut out = String::with_capacity(source.len());
    let (mut at, mut slash, mut quote) = (0, next('/', 0), next('"', 0));
    loop {
        if slash < at {
            slash = next('/', at);
        }
        if quote < at {
            quote = next('"', at);
        }
        let stop = slash.min(quote);
        out.push_str(&source[at..stop]);
        let rest = &source[stop..];
        let taken = if let Some(r) = rest.strip_prefix("//") {
            2 + r.find('\n').unwrap_or(r.len())
        } else if let Some(r) = rest.strip_prefix("/*") {
            let end = r.find("*/").map_or(r.len(), |e| e + 2);
            out.extend(std::iter::repeat_n('\n', r[..end].matches('\n').count()));
            2 + end
        } else if let Some(r) = rest.strip_prefix('"') {
            // A string literal is kept whole, so a "//" inside one is not a
            // comment.
            let end = r.find(['"', '\n']).map_or(rest.len(), |e| e + 2);
            out.push_str(&rest[..end]);
            end
        } else if rest.is_empty() {
            return out;
        } else {
            out.push('/');
            1
        };
        at = stop + taken;
    }
}

/// Whether `c` continues an identifier.
fn word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Whether the identifier `word` is a forbidden call.
fn forbidden(word: &str) -> bool {
    let camel = ["cuda", "hip", "wwr"].iter().any(|p| {
        word.strip_prefix(p)
            .is_some_and(|rest| CAMEL.iter().any(|n| rest.starts_with(n)))
    });
    let snake = word
        .strip_prefix("wwr_")
        .is_some_and(|rest| SNAKE.iter().any(|n| rest.starts_with(n)));
    camel || snake || RANGES.iter().any(|r| word.starts_with(r))
}

/// Each forbidden call in `source`, with its line number, in the order they
/// appear. Every forbidden word starts with one of five prefixes, so only
/// the identifiers std's substring search finds starting with one are
/// read.
fn violations(source: &str) -> Vec<(usize, String)> {
    let text = strip_comments(source);
    let mut starts: Vec<usize> = ["cuda", "hip", "wwr", "nvtx", "roctx"]
        .iter()
        .flat_map(|p| text.match_indices(p).map(|(at, _)| at))
        .filter(|&at| !text[..at].ends_with(word_char))
        .collect();
    starts.sort_unstable();
    let (mut line, mut counted) = (1, 0);
    let mut found = Vec::new();
    for at in starts {
        let rest = &text[at..];
        let word = &rest[..rest.find(|c| !word_char(c)).unwrap_or(rest.len())];
        if forbidden(word) {
            line += text[counted..at].matches('\n').count();
            counted = at;
            found.push((line, word.to_owned()));
        }
    }
    found
}

/// The workspace's own directories under the repository root `root`: each
/// member's first path component (the workspace manifest's `members`), and
/// the shared device headers. The root also holds the submodules and the
/// experiments, whose device code is not the workspace's.
fn workspace_dirs(root: &Path) -> Vec<PathBuf> {
    let manifest = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();
    let list = manifest
        .split_once("members = [")
        .and_then(|(_, rest)| rest.split_once(']'))
        .map(|(list, _)| list)
        .expect("the workspace manifest's members list");
    let mut dirs: BTreeSet<PathBuf> = list
        .split('"')
        .skip(1)
        .step_by(2)
        .map(|m| root.join(m.split('/').next().unwrap()))
        .collect();
    dirs.insert(root.join("device_headers"));
    dirs.into_iter().collect()
}

/// Every `.cu` and `.cuh` under `dir`, skipping build and target trees.
fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy();
        if path.is_dir() {
            if !(name.starts_with("build") || name == "target" || name.starts_with('.')) {
                sources(&path, out);
            }
        } else if name.ends_with(".cu") || name.ends_with(".cuh") {
            out.push(path);
        }
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted: scans the launch wrappers"
)]
fn launch_wrappers_only_enqueue() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut files = Vec::new();
    for dir in workspace_dirs(&root) {
        sources(&dir, &mut files);
    }
    files.sort();
    // At least the triangular solve, so a walk that found nothing fails.
    assert!(
        files
            .iter()
            .any(|f| f.ends_with("recipes/kernels/trsm/trsm.cu")),
        "{files:?}"
    );
    let mut failures = Vec::new();
    for file in &files {
        let source = std::fs::read_to_string(file).unwrap();
        for (line, call) in violations(&source) {
            failures.push(format!("{}:{line}: {call}", file.display()));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The grep sees each kind of call in each spelling, even in a string with a
/// `//` in it, and nothing in a comment, a launch, or the status query.
#[test]
fn the_grep_sees_what_it_forbids() {
    let source = "\
        cudaMalloc(&p, n);\n\
        x = hipMallocAsync(&p, n, s);\n\
        wwr::wwrStreamSynchronize(s);\n\
        hipEventRecord(e, s);\n\
        cudaMemcpyAsync(d, h, n, k, s);\n\
        wwr_memcpy(d, h, n, k);\n\
        wwr_stream_synchronize(s);\n\
        cudaSetDevice(0);\n\
        nvtxRangePushA(\"x\");\n\
        // cudaMalloc in a comment\n\
        /* hipFree\n in a block */\n\
        puts(\"cudaFree // in a string\");\n\
        kernel<<<g, b, 0, s>>>(p);\n\
        return wwr_get_last_error();\n\
        wwrGetLastError();\n";
    let words: Vec<String> = violations(source).into_iter().map(|(_, w)| w).collect();
    assert_eq!(
        words,
        [
            "cudaMalloc",
            "hipMallocAsync",
            "wwrStreamSynchronize",
            "hipEventRecord",
            "cudaMemcpyAsync",
            "wwr_memcpy",
            "wwr_stream_synchronize",
            "cudaSetDevice",
            "nvtxRangePushA",
            "cudaFree",
        ]
    );
}
