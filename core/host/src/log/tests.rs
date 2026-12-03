//! The level's mapping onto the `log` facade and the tag a sink writes for
//! it, which need no logger installed: nothing here moves the process's
//! level or writes a line.

use super::{LogLevel, Tag};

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
