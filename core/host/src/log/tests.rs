//! The level's mapping onto the `log` facade and the tag a sink writes for
//! it, which need no logger installed: nothing here moves the process's
//! level or writes a line.

use std::io::{self, BufWriter, Write};

use super::{LogLevel, Tag, put};

const LEVELS: [LogLevel; 7] = [
    LogLevel::Trace,
    LogLevel::Debug,
    LogLevel::Info,
    LogLevel::Warn,
    LogLevel::Error,
    LogLevel::Critical,
    LogLevel::Off,
];

/// Catches a facade level mapped onto the wrong `LogLevel`, or a
/// `LogLevel`'s filter letting through a facade level other than its own:
/// each facade level comes back as its own filter, and critical and off
/// close the facade.
#[test]
fn each_facade_level_maps_onto_its_own_filter() {
    for level in ::log::Level::iter() {
        assert_eq!(
            LogLevel::from_log(level).filter(),
            level.to_level_filter(),
            "{level}"
        );
    }
    assert_eq!(LogLevel::Critical.filter(), ::log::LevelFilter::Off);
    assert_eq!(LogLevel::Off.filter(), ::log::LevelFilter::Off);
}

/// Catches a sink's tag that is not spdlog's: a level's name or escape
/// swapped with another's, a coloured tag with no reset after it, or an
/// escape in an uncoloured sink (the file sink, or a stdout that is not a
/// terminal).
#[test]
fn a_tag_is_spdlogs_name_in_its_colour_only_when_coloured() {
    let spdlog = [
        ("trace", "\x1b[37m"),
        ("debug", "\x1b[36m"),
        ("info", "\x1b[32m"),
        ("warning", "\x1b[33m\x1b[1m"),
        ("error", "\x1b[31m\x1b[1m"),
        ("critical", "\x1b[1m\x1b[41m"),
        ("off", ""),
    ];
    for (level, (name, escape)) in LEVELS.into_iter().zip(spdlog) {
        let plain = Tag {
            level,
            colour: false,
        };
        let coloured = Tag {
            level,
            colour: true,
        };
        assert_eq!(plain.to_string(), name, "{level:?}");
        assert_eq!(
            coloured.to_string(),
            format!("{escape}{name}\x1b[0m"),
            "{level:?}"
        );
    }
}

/// Every write a [`BufWriter`] passes on, kept apart.
struct Chunks(Vec<Vec<u8>>);

impl Write for Chunks {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.push(bytes.to_vec());
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Catches a line written in pieces, which a buffer that fills between
/// them flushes split: the stamp of gly10's `scf: converged in` on one
/// line of the binary's stdout and its message after the binary's own
/// lines. Through a small buffer, every write it passes on ends
/// at a line's end, the lines of every length about its capacity.
#[test]
fn a_full_buffer_flushes_between_lines_never_inside_one() {
    let mut sink = BufWriter::with_capacity(64, Chunks(Vec::new()));
    let mut lines = String::new();
    for len in (1..100).step_by(7) {
        let line = format!("[stamp] [{len}] {}", "x".repeat(len));
        put(
            &mut sink,
            LogLevel::Debug,
            format_args!("[stamp] [{len}] {}", "x".repeat(len)),
        )
        .unwrap();
        lines += &line;
        lines.push('\n');
    }
    let chunks = sink
        .into_inner()
        .map_err(io::IntoInnerError::into_error)
        .unwrap()
        .0;
    assert!(chunks.len() > 1, "the buffer never filled");
    for chunk in &chunks {
        assert_eq!(
            chunk.last(),
            Some(&b'\n'),
            "{}",
            String::from_utf8_lossy(chunk)
        );
    }
    assert_eq!(chunks.concat(), lines.into_bytes());
}

/// Catches a line at info or above left in the buffer, which a run killed
/// by a signal or an abort loses since neither runs the exit handler,
/// and a debug or trace line flushed, which is a flush per inner
/// loop's line: through a buffer far larger than any line, each level's
/// line reaches the sink with no `flush` exactly when it is info or above.
#[test]
fn a_line_at_info_and_above_reaches_the_sink_and_below_stays_buffered() {
    for level in LEVELS {
        let mut sink = BufWriter::with_capacity(1 << 16, Chunks(Vec::new()));
        put(&mut sink, level, format_args!("[stamp] {level:?}")).unwrap();
        let reached = sink.get_ref().0.concat();
        if level >= LogLevel::Info {
            assert_eq!(
                reached,
                format!("[stamp] {level:?}\n").into_bytes(),
                "{level:?}"
            );
        } else {
            assert!(reached.is_empty(), "{level:?} was flushed");
            assert_eq!(sink.buffer().len(), format!("[stamp] {level:?}\n").len());
        }
    }
}
