//! How things look in the terminal. Colors disappear where they are not wanted: in files, in
//! pipes and with `NO_COLOR`.

use anstyle::{Ansi256Color, AnsiColor, Style};
use runner_protocol::manage::{FitVerdict, ModelFormat};
use std::fmt::Display;
use std::io::{IsTerminal, Write};

/// Copper, as in the dashboard.
pub const ACCENT: Style = Style::new().fg_color(Some(anstyle::Color::Ansi256(Ansi256Color(173))));
pub const STRONG: Style = Style::new().bold();
pub const DIM: Style = Style::new().dimmed();
pub const GOOD: Style = AnsiColor::Green.on_default();
pub const WARN: Style = AnsiColor::Yellow.on_default();
pub const BAD: Style = AnsiColor::Red.on_default();

pub const HELP: clap::builder::Styles = clap::builder::Styles::styled()
    .header(STRONG)
    .usage(STRONG)
    .literal(ACCENT)
    .placeholder(DIM)
    .error(AnsiColor::Red.on_default().bold())
    .valid(GOOD)
    .invalid(WARN);

/// Writes a line. Ends quietly if nobody reads any more, as in `pengby-runner catalog | head`.
pub fn line(text: impl Display) {
    if writeln!(anstream::stdout(), "{text}").is_err() {
        std::process::exit(0);
    }
}

/// Writes something that is not the result, such as progress.
pub fn note(text: impl Display) {
    let _ = writeln!(anstream::stderr(), "{text}");
}

pub fn paint(style: Style, text: impl Display) -> String {
    format!("{style}{text}{style:#}")
}

pub fn json(value: &impl serde::Serialize) {
    line(serde_json::to_string_pretty(value).unwrap_or_default());
}

pub fn bytes(value: u64) -> String {
    const GIB: f64 = (1u64 << 30) as f64;
    let value = value as f64;
    if value >= 100.0 * GIB {
        format!("{:.0} GB", value / GIB)
    } else if value >= GIB {
        format!("{:.1} GB", value / GIB)
    } else if value >= 1_048_576.0 {
        format!("{:.0} MB", value / 1_048_576.0)
    } else {
        format!("{:.0} KB", (value / 1024.0).ceil())
    }
}

/// 1234567 as 1,234,567.
pub fn count(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::new();
    for (n, digit) in digits.chars().enumerate() {
        if n > 0 && (digits.len() - n).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

pub fn milliseconds(value: f64) -> String {
    if value < 1000.0 { format!("{value:.0} ms") } else { format!("{:.2} s", value / 1000.0) }
}

pub fn speed(value: Option<f64>) -> String {
    value.map_or_else(|| "–".into(), |value| format!("{value:.1}"))
}

pub fn duration(seconds: u64) -> String {
    match seconds {
        0..60 => format!("{seconds} s"),
        60..3600 => format!("{} min {} s", seconds / 60, seconds % 60),
        3600..86400 => format!("{} h {} min", seconds / 3600, seconds % 3600 / 60),
        _ => format!("{} d {} h", seconds / 86400, seconds % 86400 / 3600),
    }
}

pub fn percent(part: u64, whole: u64) -> String {
    if whole == 0 { "–".into() } else { format!("{:.0}%", 100.0 * part as f64 / whole as f64) }
}

pub fn format_name(format: ModelFormat) -> &'static str {
    match format {
        ModelFormat::Gguf => "GGUF",
        ModelFormat::Mlx => "MLX",
    }
}

pub fn fit(verdict: FitVerdict) -> String {
    let (style, text) = match verdict {
        FitVerdict::FitsFast => (GOOD, "● Fits fast"),
        FitVerdict::FitsTight => (WARN, "● Fits tight"),
        FitVerdict::HybridOffload => (WARN, "◐ Hybrid"),
        FitVerdict::SsdStream => (WARN, "◐ Reads from disk"),
        FitVerdict::ClusterSplit => (ACCENT, "◆ Cluster"),
        FitVerdict::TooLarge => (BAD, "○ Too large"),
    };
    paint(style, text)
}

/// A bar that shows how much of something is used.
pub fn bar(used: u64, total: u64, width: usize) -> String {
    let share = if total == 0 { 0.0 } else { (used as f64 / total as f64).clamp(0.0, 1.0) };
    let full = (share * width as f64).round() as usize;
    format!("{}{}", paint(ACCENT, "━".repeat(full)), paint(DIM, "─".repeat(width - full)))
}

/// How many columns a text takes. Escape sequences take none.
fn width(text: &str) -> usize {
    anstream::adapter::strip_str(text).to_string().chars().count()
}

pub enum Side {
    Left,
    Right,
}

/// Prints rows under their titles, each column as wide as its widest cell.
pub fn table(columns: &[(&str, Side)], rows: &[Vec<String>]) {
    let widest = |n: usize| {
        let cells = rows.iter().map(|row| width(&row[n]));
        cells.chain([width(columns[n].0)]).max().unwrap_or(0)
    };
    let widths: Vec<usize> = (0..columns.len()).map(widest).collect();
    let print = |cells: Vec<String>| {
        let mut out = String::new();
        for (n, cell) in cells.iter().enumerate() {
            let space = " ".repeat(widths[n] - width(cell));
            let gap = if n == 0 { "" } else { "  " };
            match columns[n].1 {
                Side::Right => out.extend([gap, &space, cell]),
                Side::Left => out.extend([gap, cell, &space]),
            }
        }
        line(out.trim_end());
    };
    print(columns.iter().map(|(title, _)| paint(DIM, title)).collect());
    rows.iter().for_each(|row| print(row.clone()));
}

/// Prints names and what belongs to them, one pair in each line.
pub fn facts(list: &[(&str, String)]) {
    let widest = list.iter().map(|(name, _)| width(name)).max().unwrap_or(0);
    for (name, value) in list {
        line(format!("{}{}  {value}", paint(DIM, name), " ".repeat(widest - width(name))));
    }
}

/// One line that is written again and again. In a file it appears once for each new `stage`.
pub struct Live {
    terminal: bool,
    stage: String,
}

impl Live {
    pub fn new() -> Self {
        Self { terminal: std::io::stderr().is_terminal(), stage: String::new() }
    }

    pub fn show(&mut self, stage: &str, text: &str) {
        if self.terminal {
            // A line that wraps could not be written again.
            let most = terminal_size::terminal_size().map_or(80, |(width, _)| usize::from(width.0));
            let text = if width(text) < most {
                text.to_owned()
            } else {
                anstream::adapter::strip_str(text).to_string().chars().take(most.saturating_sub(1)).collect()
            };
            let _ = write!(anstream::stderr(), "\r\x1b[2K{text}");
            let _ = std::io::stderr().flush();
        } else if stage != self.stage {
            note(stage);
        }
        stage.clone_into(&mut self.stage);
    }

    pub fn clear(&mut self) {
        if self.terminal && !self.stage.is_empty() {
            let _ = write!(anstream::stderr(), "\r\x1b[2K");
            let _ = std::io::stderr().flush();
        }
        self.stage.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_readable() {
        assert_eq!([count(0), count(999), count(1000), count(1_234_567)], ["0", "999", "1,000", "1,234,567"]);
        assert_eq!([bytes(1), bytes(5 << 20), bytes(3 << 29), bytes(200 << 30)], ["1 KB", "5 MB", "1.5 GB", "200 GB"]);
        assert_eq!([duration(59), duration(61), duration(90_000)], ["59 s", "1 min 1 s", "1 d 1 h"]);
        assert_eq!([percent(1, 3), percent(0, 0)], ["33%", "–"]);
    }

    #[test]
    fn colors_take_no_space() {
        assert_eq!(width(&paint(ACCENT, "äb")), 2);
        assert_eq!(width(&bar(1, 2, 10)), 10);
        assert_eq!(width(&bar(9, 2, 10)), 10);
    }
}
