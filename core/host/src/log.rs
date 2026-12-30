//! `cpp-final:src/core/log` (module `free_breakfast.core.log`): the logger
//! behind the [`log`](https://crates.io/crates/log) facade.
//!
//! Call sites use `log`'s macros (`log::info!`, `log::warn!`, ...) and this
//! crate's [`critical!`](crate::critical), each imported from where it is
//! defined: no other crate re-exports them. This module is the one backend they
//! reach, as spdlog is the one backend behind the C++ module, and nothing
//! outside it names how a line is written.
//!
//! Output goes to stdout, formatted
//! `[YYYY-MM-DD HH:MM:SS.mmm] [tid] [level] [file:line] message`, as the C++
//! pattern `[%Y-%m-%d %H:%M:%S.%e] [%t] [%l] [%s:%#] %v` writes it: local
//! time, the OS thread id (what gdb, `perf` and compute-sanitizer print, not
//! [`std::thread::ThreadId`]), and the file's base name. The level name is
//! coloured when stdout is a terminal, as spdlog's colour sink does; the file
//! sink never is. A line at info and above flushes its sink at once, so a
//! run killed by a signal or an abort, which skip the exit handler, keeps
//! every such line in both sinks; debug and trace stay buffered until
//! [`flush`], a line at info or above, or the process exits. Each line is
//! written whole, so a buffer that fills is flushed between lines, never
//! inside one.
//!
//! Three things differ from the C++, each because Rust does it for free or
//! cannot do it at all:
//!
//! - **No eager formatting.** `log::debug!("{x}")` checks the level before it
//!   formats anything, so the `FBF_LOG_*` rule (format only through the
//!   macros) is how every call already works.
//! - **The logger is installed, not built on first use.** `log` has a slot a
//!   backend fills once, and a C++ function-local static has no equivalent
//!   the facade will call. Until something here runs, `log`'s own macros
//!   discard everything. [`init`] installs it at level info, the C++ default;
//!   every other function here installs it too, so a binary that calls
//!   [`set_level`] first need not call [`init`].
//! - **The tail is flushed at exit by `atexit`.** A Rust static is never
//!   dropped, so a buffered sink in one would lose whatever was buffered
//!   when `main` returned, where the C++ runtime flushes `stdout` and closes
//!   the file. The handler runs on a normal exit and on
//!   [`std::process::exit`]; an abort or a signal skips it, which is why info
//!   and above flush at once. Under Miri, which cannot call `atexit`, the
//!   flush is not registered, so an interpreted run does not flush its tail
//!   at exit.
//!
//! **The warning counter counts warnings that were written.** It is bumped in
//! the backend, and `log::warn!` never reaches the backend when warn is
//! filtered out. That is how the C++ `FBF_LOG_WARN` counts. A bare C++
//! `log::warn` call counts even when filtered; there is no such call here.
//!
//! **The error counter counts error lines that were written,** the same way:
//! a failed destroy or free, which is logged and not raised
//! (`docs/diagnostics.md`, "`Drop` cannot fail"), and the boundary's own
//! line for the run's error. Nothing else writes at error, so a binary's
//! `completed: N errors` is [`error_count`]. A critical line is not counted:
//! the abort it precedes prints no summary.
//!
//! `log` has no critical level; it stops at error. A critical line goes
//! around the facade, straight to the sinks, labelled `critical`. It is
//! still filtered by [`set_level`]. The panic hook's line is the one exception
//! to losing it: filtered out, it goes to stderr.
//!
//! **A panic is logged at critical** (`docs/diagnostics.md`, "Panics and
//! profiles"). Installing the logger installs a panic hook in place of std's:
//! it writes the panic's message, located at the panic, as a critical line,
//! so it reaches the file sink and is flushed before a release build's abort
//! (which runs no exit handlers), then prints the backtrace to stderr (in a
//! test, which unwinds, std's hook follows it and prints that). At level
//! off, where the critical line is dropped, the hook writes the panic's
//! message to stderr instead, so an abort never leaves a bare backtrace. On
//! either path, a contract tripped by a [`check`] macro ends the line with
//! the check's operands, `[count = 5, data.len() = 4]`. Every
//! binary calls [`init`] first thing; a test binary gets the same hook from
//! its first call into this module. The C++ tree has no panic, and its
//! nearest thing, the abort tier, is a `critical` line and then
//! `std::abort()`; this hook makes a panic read the same.

use std::backtrace::Backtrace;
use std::cell::Cell;
use std::fmt;
use std::fs::File;
use std::io::{self, BufWriter, IsTerminal, Stdout, Write};
use std::panic::{Location, PanicHookInfo};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

pub mod check;
#[cfg(test)]
mod tests;

thread_local! {
    /// Whether this thread holds the sinks: a panic raised while it does
    /// (a `Display` that panics mid-line) must not lock them again.
    static WRITING: Cell<bool> = const { Cell::new(false) };
}

/// Severity levels for log filtering: `LogLevel`, with the C++ (and
/// spdlog's) values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(i32)]
pub enum LogLevel {
    /// Per-iteration / per-kernel, dev-only.
    Trace = 0,
    /// Algorithmic detail for diagnosing a wrong answer or slow convergence.
    Debug = 1,
    /// User-facing progress: what run this is, and how it went.
    Info = 2,
    /// Recoverable degradation: the run continues, not as requested.
    Warn = 3,
    /// A value-tier failure, logged once where it becomes an exit code.
    Error = 4,
    /// The abort tier: logged immediately before the process aborts.
    Critical = 5,
    /// Nothing is written.
    Off = 6,
}

impl LogLevel {
    fn from_log(level: ::log::Level) -> Self {
        match level {
            ::log::Level::Trace => Self::Trace,
            ::log::Level::Debug => Self::Debug,
            ::log::Level::Info => Self::Info,
            ::log::Level::Warn => Self::Warn,
            ::log::Level::Error => Self::Error,
        }
    }

    /// The facade's filter for this level. Critical and off both close it:
    /// the facade has nothing above error, and critical goes around it.
    fn filter(self) -> ::log::LevelFilter {
        match self {
            Self::Trace => ::log::LevelFilter::Trace,
            Self::Debug => ::log::LevelFilter::Debug,
            Self::Info => ::log::LevelFilter::Info,
            Self::Warn => ::log::LevelFilter::Warn,
            Self::Error => ::log::LevelFilter::Error,
            Self::Critical | Self::Off => ::log::LevelFilter::Off,
        }
    }

    /// spdlog's short names, which its `%l` writes, by level value.
    fn name(self) -> &'static str {
        [
            "trace", "debug", "info", "warning", "error", "critical", "off",
        ][self as usize]
    }

    /// spdlog's colour sink's escape for this level, by level value.
    fn colour(self) -> &'static str {
        [
            "\x1b[37m",
            "\x1b[36m",
            "\x1b[32m",
            "\x1b[33m\x1b[1m",
            "\x1b[31m\x1b[1m",
            "\x1b[1m\x1b[41m",
            "",
        ][self as usize]
    }
}

/// A line's level as its sink writes it: the name, wrapped in the level's
/// escape and a reset when the sink is coloured.
struct Tag {
    level: LogLevel,
    colour: bool,
}

impl fmt::Display for Tag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = self.level.name();
        if self.colour {
            write!(f, "{}{name}\x1b[0m", self.level.colour())
        } else {
            f.write_str(name)
        }
    }
}

struct Sinks {
    stdout: BufWriter<Stdout>,
    colour: bool,
    file: Option<(PathBuf, BufWriter<File>)>,
}

struct Logger {
    level: AtomicI32,
    warnings: AtomicU64,
    errors: AtomicU64,
    sinks: Mutex<Sinks>,
}

impl Logger {
    fn enabled_at(&self, level: LogLevel) -> bool {
        level != LogLevel::Off && level as i32 >= self.level.load(Ordering::Relaxed)
    }

    fn write(&self, level: LogLevel, file: &str, line: u32, args: &fmt::Arguments<'_>) {
        match level {
            LogLevel::Warn => self.warnings.fetch_add(1, Ordering::Relaxed),
            LogLevel::Error => self.errors.fetch_add(1, Ordering::Relaxed),
            _ => 0,
        };
        let time = jiff::Zoned::now().strftime("%Y-%m-%d %H:%M:%S%.3f");
        // SAFETY: gettid has no preconditions and cannot fail.
        let tid = unsafe { libc::gettid() };
        let base = file.rsplit('/').next().unwrap_or(file);
        // A poisoned lock means a write panicked mid-line; the sinks are
        // still usable, and losing the log over it would be worse.
        let mut sinks = self
            .sinks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _writing = Writing::enter();
        let Sinks {
            stdout,
            colour,
            file,
        } = &mut *sinks;
        // A failed write has nowhere to be reported; the line is lost.
        let tag = Tag {
            level,
            colour: *colour,
        };
        #[expect(
            clippy::let_underscore_must_use,
            reason = "a failed write of a log line has nowhere to be reported"
        )]
        let _ = put(
            stdout,
            level,
            format_args!("[{time}] [{tid}] [{tag}] [{base}:{line}] {args}"),
        );
        if let Some((_, f)) = file {
            let tag = Tag {
                level,
                colour: false,
            };
            #[expect(
                clippy::let_underscore_must_use,
                reason = "a failed write of a log line has nowhere to be reported"
            )]
            let _ = put(
                f,
                level,
                format_args!("[{time}] [{tid}] [{tag}] [{base}:{line}] {args}"),
            );
        }
    }
}

/// `line` and its newline into `sink` by one `write_all`, so a buffered
/// sink that fills flushes before the line, never inside it: `writeln!`
/// writes a line in pieces, and a flush between them left a stamp on one
/// line of the binary's stdout and its message lines later, past its
/// `println!`s. A line at info or above is then flushed, so a run
/// killed before its exit handler keeps it; debug and trace stay
/// buffered, being the many lines whose flushes would cost.
fn put(sink: &mut impl Write, level: LogLevel, line: fmt::Arguments<'_>) -> io::Result<()> {
    sink.write_all(format!("{line}\n").as_bytes())?;
    if level >= LogLevel::Info {
        sink.flush()?;
    }
    Ok(())
}

/// [`WRITING`] set for the guard's lifetime.
struct Writing;

impl Writing {
    fn enter() -> Self {
        WRITING.set(true);
        Self
    }
}

impl Drop for Writing {
    fn drop(&mut self) {
        // A thread being torn down has no flag left to clear.
        #[expect(
            clippy::let_underscore_must_use,
            reason = "a thread being torn down has no flag left to clear"
        )]
        let _ = WRITING.try_with(|w| w.set(false));
    }
}

impl Sinks {
    fn flush(&mut self) {
        #[expect(
            clippy::let_underscore_must_use,
            reason = "a failed flush of a log sink has nowhere to be reported"
        )]
        let _ = self.stdout.flush();
        if let Some((_, f)) = &mut self.file {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "a failed flush of a log sink has nowhere to be reported"
            )]
            let _ = f.flush();
        }
    }
}

impl ::log::Log for Logger {
    fn enabled(&self, metadata: &::log::Metadata<'_>) -> bool {
        self.enabled_at(LogLevel::from_log(metadata.level()))
    }

    fn log(&self, record: &::log::Record<'_>) {
        let level = LogLevel::from_log(record.level());
        if self.enabled_at(level) {
            let file = record.file().unwrap_or("?");
            self.write(level, file, record.line().unwrap_or(0), record.args());
        }
    }

    fn flush(&self) {
        self.sinks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .flush();
    }
}

/// The logger, once installed. A module-level static rather than one inside
/// [`installed`], so the exit handler can read it without installing one.
static LOGGER: OnceLock<Logger> = OnceLock::new();

/// Whether [`panic_hook`] is installed.
static HOOKED: AtomicBool = AtomicBool::new(false);

/// The installed logger, installing it (and the panic hook) on first use.
fn installed() -> &'static Logger {
    let mut fresh = false;
    let lg = LOGGER.get_or_init(|| {
        fresh = true;
        Logger {
            level: AtomicI32::new(LogLevel::Info as i32),
            warnings: AtomicU64::new(0),
            errors: AtomicU64::new(0),
            sinks: Mutex::new(Sinks {
                stdout: BufWriter::new(io::stdout()),
                colour: io::stdout().is_terminal(),
                file: None,
            }),
        }
    });
    if fresh {
        // Another backend already installed means this process logs through
        // that one; this logger then serves only log_at and critical lines.
        if ::log::set_logger(lg).is_ok() {
            ::log::set_max_level(LogLevel::Info.filter());
        }
        // Miri cannot make the foreign `atexit` call, so under Miri the
        // flush is not registered and the buffered tail is not flushed at
        // exit; the rest of the logger is interpreted as it runs.
        #[cfg(not(miri))]
        // SAFETY: `flush_at_exit` is an `extern "C" fn()` that never unwinds.
        unsafe {
            libc::atexit(flush_at_exit)
        };
    }
    // `set_hook` panics on a panicking thread, so a logger first touched by
    // a `Drop` during an unwind leaves the hook to the next call.
    if !HOOKED.load(Ordering::Relaxed)
        && !std::thread::panicking()
        && !HOOKED.swap(true, Ordering::Relaxed)
    {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            panic_hook(info);
            // Unwinding, the panic may be caught, and a test harness shows a
            // failing test's panic through std's hook, which it captures;
            // the critical line goes straight to stdout, past the capture.
            if cfg!(panic = "unwind") {
                previous(info);
            }
        }));
    }
    lg
}

/// The panic hook: the panic's message as a critical line located at the
/// panic, then, under `panic = "abort"` (a release build), the backtrace on
/// stderr, always, as the abort is the last chance to take one
/// (`docs/diagnostics.md`, "Panics and profiles"). Under unwinding (a test)
/// std's hook follows it, and prints the backtrace when `RUST_BACKTRACE`
/// asks.
///
/// A panic's message is never lost: when the critical line would not be
/// written (the level is off, or this thread holds the sinks and locking
/// them again would deadlock), the same message goes to stderr instead, as
/// `thread '<name>' panicked at <file>:<line>:<col>: <message>`.
///
/// On either path, when a [`check`] macro failed on this thread, the line
/// ends with its operands, ` [text = value, ...]`, and the slot they were in
/// is cleared, so the next panic carries only its own.
#[expect(
    clippy::print_stderr,
    reason = "the panic hook's line reaches stderr whatever the logger's level"
)]
fn panic_hook(info: &PanicHookInfo<'_>) {
    let message = info.payload_as_str().unwrap_or("Box<dyn Any>");
    let values = check::take().map(|v| format!(" [{v}]")).unwrap_or_default();
    let thread = std::thread::current();
    let name = thread.name().unwrap_or("<unnamed>");
    let location = info.location().unwrap_or(Location::caller());
    let holds_sinks = WRITING.try_with(Cell::get).unwrap_or(true);
    // The hook is installed only with the logger, so `LOGGER` is set.
    let emitted = LOGGER
        .get()
        .is_some_and(|lg| lg.enabled_at(LogLevel::Critical));
    if !holds_sinks && emitted {
        log_at(
            LogLevel::Critical,
            location,
            format_args!("thread '{name}' panicked: {message}{values}"),
        );
    } else {
        eprintln!("thread '{name}' panicked at {location}: {message}{values}");
    }
    if cfg!(panic = "abort") {
        eprintln!("stack backtrace:\n{}", Backtrace::force_capture());
    }
}

/// Flush the sinks as the process exits. `try_lock`, not `lock`: a thread
/// still holding the sinks would otherwise hang the exit.
#[cfg(not(miri))]
extern "C" fn flush_at_exit() {
    if let Some(lg) = LOGGER.get()
        && let Ok(mut sinks) = lg.sinks.try_lock()
    {
        sinks.flush();
    }
}

/// Install the logger at level info, and the panic hook, if they are not
/// installed yet.
///
/// Every other function here does this too; a binary calls
/// it first thing, so a panic anywhere in it is logged at critical.
pub fn init() {
    installed();
}

/// Set the global minimum log level: `set_level`.
pub fn set_level(level: LogLevel) {
    let lg = installed();
    lg.level.store(level as i32, Ordering::Relaxed);
    ::log::set_max_level(level.filter());
}

/// Would a line at `level` be written right now? `should_log`. A guard for
/// work done only to log, since the macros already guard their formatting.
pub fn should_log(level: LogLevel) -> bool {
    installed().enabled_at(level)
}

/// Flush every sink now: `flush`.
pub fn flush() {
    ::log::Log::flush(installed());
}

/// Write `args` at `level`, located at `location`.
///
/// The C++ level functions'
/// explicit-location form, for a location already held (an error's origin,
/// a wrapper's construction site). Filtered by [`set_level`] like any line.
pub fn log_at(level: LogLevel, location: &Location<'_>, args: fmt::Arguments<'_>) {
    let lg = installed();
    if lg.enabled_at(level) {
        lg.write(level, location.file(), location.line(), &args);
    }
}

/// Add a file sink beside stdout: `add_file_sink`. The file is appended to,
/// and its directory created, as spdlog's `basic_file_sink_mt` does.
///
/// One file sink per process: a second call with another path warns, at the
/// caller, and is ignored; one with the same path does nothing.
///
/// # Errors
/// The failure to create the file's directory or to open the file, which
/// the C++ one throws.
#[track_caller]
pub fn add_file_sink(path: impl AsRef<Path>) -> io::Result<()> {
    let path = path.as_ref();
    let lg = installed();
    let mut sinks = lg
        .sinks
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((registered, _)) = &sinks.file {
        if registered != path {
            let registered = registered.clone();
            drop(sinks);
            log_at(
                LogLevel::Warn,
                Location::caller(),
                format_args!(
                    "file sink already set to '{}', ignoring '{}'",
                    registered.display(),
                    path.display()
                ),
            );
        }
        return Ok(());
    }
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let file = File::options().create(true).append(true).open(path)?;
    sinks.file = Some((path.to_path_buf(), BufWriter::new(file)));
    Ok(())
}

/// Warnings written so far this process: `warning_count`.
pub fn warning_count() -> u64 {
    installed().warnings.load(Ordering::Relaxed)
}

/// Reset the warning counter to zero, for test isolation:
/// `reset_warning_count`.
pub fn reset_warning_count() {
    installed().warnings.store(0, Ordering::Relaxed);
}

/// Error lines written so far this process.
///
/// A failed destroy or free writes one each
/// (`docs/diagnostics.md`, "`Drop` cannot fail"), and the boundary its line
/// for the run's error. An error filtered out by [`set_level`] is not
/// written, so it does not count; a critical line does not count either.
pub fn error_count() -> u64 {
    installed().errors.load(Ordering::Relaxed)
}

/// Log at critical, located at the call: `FBF_LOG_CRITICAL`. Formats only
/// when critical would be written.
///
/// `log` stops at error, so this goes around the facade to
/// [`log_at`]. Critical is the abort tier: it
/// flushes at once, and is meant to come right before an abort.
#[macro_export]
macro_rules! critical {
    ($($arg:tt)+) => {
        $crate::log::log_at(
            $crate::log::LogLevel::Critical,
            ::std::panic::Location::caller(),
            ::std::format_args!($($arg)+),
        )
    };
}
