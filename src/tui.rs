//! btop-style dashboard: bordered panels, braille history graphs, per-core
//! meters, memory availability, local LLM fit and a filterable process table.
//! Every frame repaints from one snapshot into an off-screen grid.
use crate::output::{LlmView, gib, number, running, speed, tokens};
use crossterm::{
    cursor::{Hide, MoveTo, Show},
    event::{self, Event, KeyCode, KeyModifiers},
    execute, queue,
    style::{Attribute, Color, Print, ResetColor, SetAttribute, SetForegroundColor},
    terminal::{self, EnterAlternateScreen, LeaveAlternateScreen},
};
use ras::{
    llm::{FALLBACK_CONTEXT, KvType, Verdict},
    monitor::{Monitor, Snapshot},
};
use std::{
    collections::VecDeque,
    io::{self, IsTerminal, Write},
    time::{Duration, Instant},
};

struct Terminal;
impl Drop for Terminal {
    fn drop(&mut self) {
        let _ = execute!(io::stdout(), ResetColor, Show, LeaveAlternateScreen);
        let _ = terminal::disable_raw_mode();
    }
}

const MIN_W: usize = 80;
const MIN_H: usize = 24;
// Only the terminal's 16 ANSI colours, so the dashboard follows the user's
// palette. Bright black (ANSI 8) is too faint on dark translucent profiles,
// so labels use cyan and only empty meter cells stay subdued.
const LABEL: Color = Color::DarkCyan;
const VALUE: Color = Color::White;
const EMPTY: Color = Color::DarkBlue;

/// Pressure level colour: the kernel's own health signal, never capacity.
fn pressure_color(level: Option<&str>) -> Color {
    match level {
        Some("normal") => Color::Green,
        Some("warning") => Color::Yellow,
        Some("critical") => Color::Red,
        _ => Color::Grey,
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Style {
    fg: Color,
    bold: bool,
}

const fn fg(fg: Color) -> Style {
    Style { fg, bold: false }
}

#[derive(Clone, Copy)]
struct Rect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

impl Rect {
    fn inner(self) -> Self {
        Self {
            x: self.x + 1,
            y: self.y + 1,
            w: self.w.saturating_sub(2),
            h: self.h.saturating_sub(2),
        }
    }
    fn rows(self, from: usize) -> Self {
        Self {
            y: self.y + from,
            h: self.h.saturating_sub(from),
            ..self
        }
    }
}

/// Allow only scripts and symbols that occupy exactly one cell; wide (CJK,
/// emoji) and zero-width (combining, invisible) characters would shift the grid.
fn narrow(c: char) -> char {
    let one_cell = matches!(c as u32,
        0x20..=0x7E | 0xA0..=0x2FF | 0x370..=0x52F | 0x1E00..=0x1FFF | 0x2010..=0x2027
        | 0x2030..=0x205E | 0x2070..=0x22FF | 0x2300..=0x2319 | 0x2500..=0x25FC | 0x2800..=0x28FF);
    if one_cell { c } else { '?' }
}

struct Canvas {
    w: usize,
    h: usize,
    cells: Vec<(char, Style)>,
}

impl Canvas {
    fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            cells: vec![(' ', fg(Color::Reset)); w * h],
        }
    }

    fn set(&mut self, x: usize, y: usize, c: char, style: Style) {
        if x < self.w && y < self.h {
            self.cells[y * self.w + x] = (c, style);
        }
    }

    /// Text clipped to `limit` cells; returns the next column.
    fn text(&mut self, x: usize, y: usize, limit: usize, s: &str, style: Style) -> usize {
        let mut col = x;
        for c in s.chars() {
            if col >= x + limit {
                break;
            }
            self.set(col, y, narrow(c), style);
            col += 1;
        }
        col
    }

    /// Label/value pairs on one line, clipped to the rectangle width.
    fn spans(&mut self, r: Rect, row: usize, spans: &[(&str, Style)]) {
        if row >= r.h {
            return;
        }
        let mut x = r.x;
        for (s, style) in spans {
            let used = x - r.x;
            x = self.text(x, r.y + row, r.w.saturating_sub(used), s, *style);
        }
    }

    fn frame(&mut self, r: Rect, title: &str, extra: &str, color: Color) {
        if r.w < 4 || r.h < 2 {
            return;
        }
        let border = fg(color);
        for x in r.x + 1..r.x + r.w - 1 {
            self.set(x, r.y, '─', border);
            self.set(x, r.y + r.h - 1, '─', border);
        }
        for y in r.y + 1..r.y + r.h - 1 {
            self.set(r.x, y, '│', border);
            self.set(r.x + r.w - 1, y, '│', border);
        }
        self.set(r.x, r.y, '╭', border);
        self.set(r.x + r.w - 1, r.y, '╮', border);
        self.set(r.x, r.y + r.h - 1, '╰', border);
        self.set(r.x + r.w - 1, r.y + r.h - 1, '╯', border);
        let limit = r.w.saturating_sub(4);
        let mut x = self.text(
            r.x + 2,
            r.y,
            limit,
            title,
            Style {
                fg: VALUE,
                bold: true,
            },
        );
        if !extra.is_empty() && x + 3 < r.x + r.w - 2 {
            x = self.text(x, r.y, 1, " ", border);
            self.text(x, r.y, r.x + r.w - 2 - x, extra, fg(LABEL));
        }
    }

    /// Text inside the bottom border, right-aligned.
    fn footer(&mut self, r: Rect, s: &str) {
        let n = s.chars().count().min(r.w.saturating_sub(4));
        let x = r.x + r.w.saturating_sub(n + 2);
        self.text(x, r.y + r.h - 1, n, s, fg(LABEL));
    }

    fn flush(&self, out: &mut impl Write) -> io::Result<()> {
        let mut current: Option<Style> = None;
        let mut run = String::new();
        for y in 0..self.h {
            queue!(out, MoveTo(0, y as u16))?;
            for &(c, style) in &self.cells[y * self.w..(y + 1) * self.w] {
                if current != Some(style) {
                    if !run.is_empty() {
                        queue!(out, Print(&run))?;
                        run.clear();
                    }
                    queue!(
                        out,
                        SetAttribute(if style.bold {
                            Attribute::Bold
                        } else {
                            Attribute::NormalIntensity
                        }),
                        SetForegroundColor(style.fg)
                    )?;
                    current = Some(style);
                }
                run.push(c);
            }
            queue!(out, Print(&run))?;
            run.clear();
        }
        queue!(out, ResetColor, SetAttribute(Attribute::Reset))?;
        out.flush()
    }
}

/// Heat colour for a 0–1 load fraction.
fn heat(f: f64) -> Color {
    if f >= 0.85 {
        Color::Red
    } else if f >= 0.6 {
        Color::Yellow
    } else {
        Color::Green
    }
}

/// Horizontal meter with eighth-block resolution.
fn meter(c: &mut Canvas, x: usize, y: usize, w: usize, f: Option<f64>, color: Color) {
    const PARTS: [char; 8] = [' ', '▏', '▎', '▍', '▌', '▋', '▊', '▉'];
    let eighths = f.map_or(0, |f| (f.clamp(0., 1.) * (w * 8) as f64).round() as usize);
    for i in 0..w {
        let filled = eighths.saturating_sub(i * 8).min(8);
        let (ch, style) = match filled {
            8 => ('█', fg(color)),
            0 => ('·', fg(EMPTY)),
            n => (PARTS[n], fg(color)),
        };
        c.set(x + i, y, ch, style);
    }
}

struct History {
    points: VecDeque<Option<f64>>,
}

impl History {
    const LEN: usize = 512;
    fn new() -> Self {
        Self {
            points: VecDeque::with_capacity(Self::LEN),
        }
    }
    fn push(&mut self, v: Option<f64>) {
        if self.points.len() == Self::LEN {
            self.points.pop_front();
        }
        self.points.push_back(v);
    }
    /// The `n`-th most recent point.
    fn back(&self, n: usize) -> Option<f64> {
        let len = self.points.len();
        n.checked_add(1)
            .and_then(|k| len.checked_sub(k))
            .and_then(|i| self.points[i])
    }
    fn peak(&self, n: usize) -> f64 {
        (0..n).filter_map(|i| self.back(i)).fold(0., f64::max)
    }

    /// Braille area graph, newest sample at the right edge, two samples per cell.
    fn draw(&self, c: &mut Canvas, r: Rect, max: f64, color: Option<Color>) {
        const LEFT: [u32; 4] = [0x40, 0x04, 0x02, 0x01];
        const RIGHT: [u32; 4] = [0x80, 0x20, 0x10, 0x08];
        if r.w == 0 || r.h == 0 || max <= 0. {
            return;
        }
        let dots = r.h * 4;
        let level = |v: Option<f64>| {
            v.map_or(0, |v| {
                let n = (v / max).clamp(0., 1.) * dots as f64;
                if v > 0. {
                    (n.round() as usize).max(1)
                } else {
                    0
                }
            })
        };
        for col in 0..r.w {
            let age = 2 * (r.w - 1 - col);
            let (right, left) = (level(self.back(age)), level(self.back(age + 1)));
            for row in 0..r.h {
                let below = (r.h - 1 - row) * 4;
                let mut bits = 0;
                for (n, order) in [(left, LEFT), (right, RIGHT)] {
                    for bit in order.iter().take(n.saturating_sub(below).min(4)) {
                        bits |= bit;
                    }
                }
                if bits != 0 {
                    let tint = color.unwrap_or_else(|| heat((r.h - row) as f64 / r.h as f64));
                    let ch = char::from_u32(0x2800 + bits).unwrap_or(' ');
                    c.set(r.x + col, r.y + row, ch, fg(tint));
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Sort {
    Cpu,
    Memory,
    Rss,
    Gpu,
}

struct Dashboard {
    cpu: History,
    gpu: History,
    mem: History,
    rx: History,
    tx: History,
    sort: Sort,
    offset: usize,
    paused: bool,
    filter: String,
    typing: bool,
    show_llm: bool,
    llm: LlmView,
}

fn pct(v: Option<f64>) -> String {
    v.map_or_else(|| "n/a".into(), |v| format!("{v:.0}%"))
}

fn watts(v: Option<f64>) -> String {
    v.map_or_else(|| "n/a".into(), |v| format!("{v:.1} W"))
}

fn celsius(v: Option<f64>) -> String {
    v.map_or_else(|| "n/a".into(), |v| format!("{v:.0} °C"))
}

fn verdict_color(v: Verdict) -> Color {
    match v {
        Verdict::Fits => Color::Green,
        Verdict::Compresses => Color::Yellow,
        Verdict::Pressure => Color::DarkYellow,
        Verdict::CloseApps => Color::Magenta,
        Verdict::Outgrows => Color::DarkMagenta,
        Verdict::OverGpu => Color::DarkRed,
        Verdict::TooBig => Color::Red,
    }
}

impl Dashboard {
    fn record(&mut self, s: &Snapshot) {
        let m = &s.vm.memory;
        self.cpu.push(s.cpu.as_ref().and_then(|c| c.busy_pct));
        self.gpu.push(s.silicon.as_ref().and_then(|g| g.busy_pct));
        self.mem
            .push(Some(s.vm.budget.in_use as f64 * 100. / m.physical as f64));
        let net = s.network.as_ref();
        self.rx.push(net.and_then(|n| n.rx_bps));
        self.tx.push(net.and_then(|n| n.tx_bps));
    }

    fn draw(&mut self, s: &Snapshot, out: &mut impl Write) -> io::Result<()> {
        let (w, h) = terminal::size()?;
        let (w, h) = (usize::from(w), usize::from(h));
        let mut c = Canvas::new(w, h);
        if w < MIN_W || h < MIN_H {
            let msg = format!("Terminal {w}×{h}: RAS needs at least {MIN_W}×{MIN_H}. q quits.");
            c.text(0, 0, w, &msg, fg(Color::Yellow));
            return c.flush(out);
        }
        let compact = h < 32;
        let cpu_h = if compact {
            6
        } else {
            (h * 3 / 10).clamp(8, 13)
        };
        let mid_h = if compact {
            9
        } else {
            (h * 3 / 10).clamp(10, 14)
        };
        let gpu_h = if compact { 4 } else { mid_h / 2 };
        let rest = h - cpu_h - mid_h;
        let llm_rows = 1 + running(s).len() + self.llm.library.models.len().max(1);
        let llm_h = if self.show_llm && rest >= 9 {
            (llm_rows + 2).min((rest / 2).max(5)).min(rest - 5)
        } else {
            0
        };
        let mem_w = (w * 45 / 100).max(40);
        self.cpu_box(
            &mut c,
            Rect {
                x: 0,
                y: 0,
                w,
                h: cpu_h,
            },
            s,
        );
        self.mem_box(
            &mut c,
            Rect {
                x: 0,
                y: cpu_h,
                w: mem_w,
                h: mid_h,
            },
            s,
        );
        let right = Rect {
            x: mem_w,
            y: cpu_h,
            w: w - mem_w,
            h: mid_h,
        };
        self.gpu_box(&mut c, Rect { h: gpu_h, ..right }, s);
        self.sys_box(
            &mut c,
            Rect {
                y: cpu_h + gpu_h,
                h: mid_h - gpu_h,
                ..right
            },
            s,
        );
        if llm_h > 0 {
            self.llm_box(
                &mut c,
                Rect {
                    x: 0,
                    y: cpu_h + mid_h,
                    w,
                    h: llm_h,
                },
                s,
            );
        }
        self.proc_box(
            &mut c,
            Rect {
                x: 0,
                y: cpu_h + mid_h + llm_h,
                w,
                h: rest - llm_h,
            },
            s,
        );
        c.flush(out)
    }

    fn cpu_box(&self, c: &mut Canvas, r: Rect, s: &Snapshot) {
        let cpu = s.cpu.as_ref();
        let sensors = s.sensors.as_ref();
        let silicon = s.silicon.as_ref();
        let load = cpu
            .and_then(|c| c.load)
            .map_or_else(|| "n/a".into(), |[a, b, x]| format!("{a:.2} {b:.2} {x:.2}"));
        let ghz = |v: Option<f64>| v.map_or_else(|| "n/a".into(), |v| format!("{:.2}", v / 1000.));
        let extra = format!(
            "{} · load {load} · E {} P {} GHz{}",
            celsius(sensors.and_then(|x| x.cpu_c)),
            ghz(silicon.and_then(|x| x.ecpu_mhz)),
            ghz(silicon.and_then(|x| x.pcpu_mhz)),
            if self.paused { " · PAUSED" } else { "" }
        );
        c.frame(r, "cpu", &extra, Color::Green);
        let inner = r.inner();
        let cores = cpu.map_or(&[][..], |c| &c.cores[..]);
        let per_col = inner.h.max(1);
        let cols = cores.len().div_ceil(per_col);
        let core_w = 13;
        let cores_w = (cols * core_w).min(inner.w / 2);
        let graph_w = inner.w - cores_w;
        c.spans(
            inner,
            0,
            &[
                ("total ", fg(LABEL)),
                (&pct(cpu.and_then(|c| c.busy_pct)), fg(VALUE)),
                ("  user ", fg(LABEL)),
                (&pct(cpu.and_then(|c| c.user_pct)), fg(VALUE)),
                ("  sys ", fg(LABEL)),
                (&pct(cpu.and_then(|c| c.system_pct)), fg(VALUE)),
                ("  power ", fg(LABEL)),
                (&watts(silicon.and_then(|x| x.cpu_w)), fg(VALUE)),
            ],
        );
        self.cpu.draw(
            c,
            Rect {
                w: graph_w.saturating_sub(1),
                ..inner.rows(1)
            },
            100.,
            None,
        );
        for (i, v) in cores.iter().enumerate() {
            let (col, row) = (i / per_col, i % per_col);
            let x = inner.x + graph_w + col * core_w;
            if x + core_w > inner.x + inner.w + 1 {
                break;
            }
            let y = inner.y + row;
            c.text(x, y, 3, &format!("C{i:<2}"), fg(LABEL));
            meter(
                c,
                x + 3,
                y,
                6,
                v.map(|v| v / 100.),
                heat(v.unwrap_or(0.) / 100.),
            );
            c.text(
                x + 9,
                y,
                4,
                &format!("{:>3}", v.map_or("–".into(), |v| format!("{v:.0}"))),
                fg(VALUE),
            );
        }
    }

    fn mem_box(&self, c: &mut Canvas, r: Rect, s: &Snapshot) {
        let f = &s.vm;
        let (m, b) = (&f.memory, &f.budget);
        let pressure = f.pressure.unwrap_or("n/a");
        let alarm = matches!(pressure, "warning" | "critical");
        let prefix = format!("{} GiB · pressure ", gib(m.physical));
        c.frame(r, "mem", &format!("{prefix}{pressure}"), Color::Yellow);
        // Re-paint the level in its colour: "╭─mem " then the extra text.
        let x = r.x + 2 + "mem ".len() + prefix.chars().count();
        if x + pressure.len() < r.x + r.w - 1 {
            let style = Style {
                fg: pressure_color(f.pressure),
                bold: true,
            };
            c.text(x, r.y, pressure.len(), pressure, style);
        }
        let inner = r.inner();
        let frac = |n: u64| Some(n as f64 / m.physical as f64);
        let bar_w = inner.w.saturating_sub(22).min(30);
        let label = |text: &str| (text.to_owned(), fg(LABEL));
        let value = |text: String| (text, fg(VALUE));
        // Linux semantics: used = total − available; available = free + reclaimable cache.
        let onsets = m.pressure(b).forecast(m.physical, 0);
        let at = |n: Option<u64>| n.map_or_else(|| "–".into(), gib);
        let rows: [Vec<(String, Style)>; 6] = [
            vec![
                label("Used      "),
                value(format!("{:>6}", gib(b.in_use))),
                label(" GiB "),
            ],
            vec![
                label("  apps "),
                value(gib(m.anonymous.saturating_sub(b.purgeable))),
                label(" · wired "),
                value(gib(m.wired)),
                label(" · comp "),
                value(gib(m.compressor)),
            ],
            vec![
                label("Available "),
                (
                    format!("{:>6}", gib(b.available)),
                    Style {
                        fg: Color::Green,
                        bold: true,
                    },
                ),
                label(" GiB "),
            ],
            vec![
                label("  free "),
                value(gib(b.free)),
                label(" · cache "),
                value(gib(b.file_cache)),
                label(" · purg "),
                value(gib(b.purgeable)),
            ],
            vec![
                label("Room to compress "),
                value(at(onsets.compression_at)),
                label(" · swap "),
                value(at(onsets.swap_at)),
            ],
            vec![
                (
                    format!("● {pressure}"),
                    Style {
                        fg: pressure_color(f.pressure),
                        bold: true,
                    },
                ),
                label(" · swap "),
                (
                    f.swap.map_or_else(|| "n/a".into(), |x| gib(x.used)),
                    fg(if f.swap.is_some_and(|x| x.used > 0) {
                        Color::Yellow
                    } else {
                        VALUE
                    }),
                ),
                label(" · +"),
                value(b.compressible.map_or_else(|| "n/a".into(), gib)),
                label(" compress"),
            ],
        ];
        let shown = rows.len().min(inner.h);
        for (i, spans) in rows.iter().take(shown).enumerate() {
            let spans: Vec<(&str, Style)> = spans.iter().map(|(t, s)| (t.as_str(), *s)).collect();
            c.spans(inner, i, &spans);
        }
        let bar_x = inner.x + 21;
        if bar_w >= 4 {
            meter(
                c,
                bar_x,
                inner.y,
                bar_w,
                frac(b.in_use),
                heat(b.in_use as f64 / m.physical as f64),
            );
            if inner.h > 2 {
                meter(
                    c,
                    bar_x,
                    inner.y + 2,
                    bar_w,
                    frac(b.available),
                    Color::Green,
                );
            }
        }
        if inner.h > shown + 1 {
            let graph = inner.rows(shown);
            if alarm {
                c.spans(graph, 0, &[(crate::output::verdict(f), fg(Color::Red))]);
            }
            self.mem.draw(c, graph.rows(alarm as usize), 100., None);
        }
        c.footer(r, "used % (total − available)");
    }

    fn gpu_box(&self, c: &mut Canvas, r: Rect, s: &Snapshot) {
        let g = s.silicon.as_ref();
        let temp = s.sensors.as_ref().and_then(|x| x.gpu_c);
        let memory = g
            .and_then(|x| x.driver_in_use_bytes)
            .map_or_else(|| "n/a".into(), gib);
        c.frame(
            r,
            "gpu",
            &format!("{} · driver in use {memory} GiB", celsius(temp)),
            Color::Magenta,
        );
        let inner = r.inner();
        c.spans(
            inner,
            0,
            &[
                ("busy ", fg(LABEL)),
                (&pct(g.and_then(|x| x.busy_pct)), fg(VALUE)),
                (" · ", fg(LABEL)),
                (
                    &g.and_then(|x| x.gpu_mhz)
                        .map_or_else(|| "n/a".into(), |v| format!("{v:.0} MHz")),
                    fg(VALUE),
                ),
                (" · ", fg(LABEL)),
                (&watts(g.and_then(|x| x.gpu_w)), fg(VALUE)),
            ],
        );
        self.gpu.draw(c, inner.rows(1), 100., None);
        if let Some(ws) = g.and_then(|x| x.metal_bytes) {
            c.footer(r, &format!("Metal working set {} GiB", gib(ws)));
        }
    }

    fn sys_box(&self, c: &mut Canvas, r: Rect, s: &Snapshot) {
        let sensors = s.sensors.as_ref();
        let net = s.network.as_ref();
        let disk = s.disk.as_ref();
        let battery = s.battery.as_ref();
        c.frame(
            r,
            "sys",
            net.and_then(|n| n.interface.as_deref()).unwrap_or(""),
            Color::Blue,
        );
        let inner = r.inner();
        let rpm = sensors.and_then(|x| x.fans.as_ref()?.first()?.rpm);
        let charging = battery
            .and_then(|b| b.charging)
            .map_or("", |on| if on { " charging" } else { "" });
        let lines: [Vec<(String, Style)>; 4] = [
            vec![
                ("net ↓ ".into(), fg(Color::Cyan)),
                (speed(net.and_then(|n| n.rx_bps)), fg(VALUE)),
                ("  ↑ ".into(), fg(Color::Magenta)),
                (speed(net.and_then(|n| n.tx_bps)), fg(VALUE)),
            ],
            vec![
                ("power ".into(), fg(LABEL)),
                (watts(sensors.and_then(|x| x.system_w)), fg(VALUE)),
                (" · battery ".into(), fg(LABEL)),
                (pct(battery.and_then(|b| b.percent)), fg(VALUE)),
                (charging.into(), fg(Color::Green)),
            ],
            vec![
                ("disk r ".into(), fg(LABEL)),
                (speed(disk.and_then(|d| d.read_bps)), fg(VALUE)),
                (" w ".into(), fg(LABEL)),
                (speed(disk.and_then(|d| d.write_bps)), fg(VALUE)),
            ],
            vec![
                ("fan ".into(), fg(LABEL)),
                (
                    rpm.map_or_else(|| "n/a".into(), |v| format!("{v:.0} rpm")),
                    fg(VALUE),
                ),
                (" · ssd ".into(), fg(LABEL)),
                (celsius(sensors.and_then(|x| x.ssd_c)), fg(VALUE)),
            ],
        ];
        for (i, spans) in lines.iter().enumerate().take(inner.h) {
            let spans: Vec<(&str, Style)> = spans.iter().map(|(t, s)| (t.as_str(), *s)).collect();
            c.spans(inner, i, &spans);
        }
        let graph = inner.rows(lines.len());
        if graph.h > 0 {
            let half = Rect {
                w: graph.w / 2,
                ..graph
            };
            let n = half.w * 2;
            self.rx
                .draw(c, half, self.rx.peak(n).max(1024.), Some(Color::Cyan));
            self.tx.draw(
                c,
                Rect {
                    x: graph.x + half.w,
                    w: graph.w - half.w,
                    ..graph
                },
                self.tx.peak(n).max(1024.),
                Some(Color::Magenta),
            );
        }
    }

    fn llm_box(&self, c: &mut Canvas, r: Rect, s: &Snapshot) {
        let cap = LlmView::capacity(s);
        let at = |n: Option<u64>| n.map_or_else(|| "–".into(), gib);
        let extra = format!(
            "ctx {} {} · load before compress {} · swap {} · apps closed {} · Metal {} GiB",
            self.llm
                .context
                .map_or_else(|| "defaults".into(), |n| tokens(Some(n))),
            self.llm.kv.name(),
            at(cap.onsets.compression_at),
            at(cap.onsets.swap_at),
            gib(cap.machine),
            cap.gpu.map_or_else(|| "n/a".into(), gib)
        );
        c.frame(r, "llm", &extra, Color::Cyan);
        c.footer(
            r,
            "● running · * caveat · ±/0/k ctx/defaults/KV · l hide · ras llm",
        );
        let inner = r.inner();
        let mut row = 0;
        for (p, gpu) in running(s).into_iter().take(inner.h) {
            c.spans(
                inner,
                row,
                &[
                    ("● ", fg(Color::Cyan)),
                    (
                        &format!("{:<20.20}", p.engine.unwrap_or(&p.name)),
                        fg(VALUE),
                    ),
                    (&format!(" pid {:<7}", p.pid), fg(LABEL)),
                    ("footprint ", fg(LABEL)),
                    (&gib(p.footprint), fg(VALUE)),
                    (" GiB · GPU ", fg(LABEL)),
                    (&number(gpu), fg(VALUE)),
                    (" ms/s · CPU ", fg(LABEL)),
                    (&number(p.cpu_pct), fg(VALUE)),
                    ("%", fg(LABEL)),
                ],
            );
            row += 1;
        }
        let rows = self.llm.rows(s);
        let left = inner.h.saturating_sub(row);
        if rows.is_empty() {
            c.spans(
                inner,
                row,
                &[(
                    "no models in LM Studio, Ollama or Hugging Face stores",
                    fg(LABEL),
                )],
            );
            return;
        }
        let name_w = inner.w.saturating_sub(70).clamp(12, 60);
        // The header only pays off when at least two models fit below it.
        if left >= 3 {
            let header = format!(
                "{:<name_w$} {:<7} {:>5} {:>7} {:>13}  {:>6} {:<10} {:>6} {:>6}",
                "model", "quant", "ctx", "weights", "need GiB", "+grow", "fit", "ctx now", "best"
            );
            c.spans(inner, row, &[(&header, fg(LABEL))]);
            row += 1;
        }
        let space = inner.h.saturating_sub(row);
        let overflow = rows.len() > space;
        for (i, (m, a)) in rows.iter().enumerate().take(if overflow {
            space.saturating_sub(1)
        } else {
            space
        }) {
            let flag = if m.layers.is_err() || !m.notes.is_empty() {
                "*"
            } else {
                ""
            };
            c.spans(
                inner,
                row + i,
                &[
                    (&format!("{:<name_w$.name_w$} ", m.name), fg(VALUE)),
                    (
                        &format!("{:<7.7} ", m.quant.as_deref().unwrap_or("?")),
                        fg(LABEL),
                    ),
                    (&format!("{:>5} ", tokens(Some(a.need.context))), fg(LABEL)),
                    (&format!("{:>7} ", gib(m.weights)), fg(VALUE)),
                    (
                        &format!(
                            "{:>13}{flag:<1} ",
                            format!("{}–{}", gib(a.need.low), gib(a.need.high))
                        ),
                        fg(VALUE),
                    ),
                    (
                        &format!("{:>6} ", crate::output::growth(a.need.growth)),
                        fg(if a.need.growth > 0 {
                            Color::Yellow
                        } else {
                            LABEL
                        }),
                    ),
                    (
                        &format!("{:<10.10} ", a.outcome()),
                        Style {
                            fg: verdict_color(a.verdict),
                            bold: true,
                        },
                    ),
                    (
                        &format!(
                            "{:>6} {:>6}",
                            tokens(a.max_context_now),
                            tokens(a.max_context_best)
                        ),
                        fg(VALUE),
                    ),
                ],
            );
        }
        if overflow && space > 0 {
            let more = rows.len() + 1 - space;
            let mut spans = vec![(format!("+{more} more · {} models:", rows.len()), fg(LABEL))];
            for v in Verdict::ALL {
                let n = rows.iter().filter(|(_, a)| a.verdict == v).count();
                if n > 0 {
                    spans.push((
                        format!(" {n} {}", v.label()),
                        Style {
                            fg: verdict_color(v),
                            bold: true,
                        },
                    ));
                }
            }
            let spans: Vec<(&str, Style)> = spans.iter().map(|(t, s)| (t.as_str(), *s)).collect();
            c.spans(inner, inner.h - 1, &spans);
        }
    }

    fn proc_box(&mut self, c: &mut Canvas, r: Rect, s: &Snapshot) {
        let sort = match self.sort {
            Sort::Cpu => "cpu",
            Sort::Memory => "footprint",
            Sort::Rss => "rss",
            Sort::Gpu => "gpu",
        };
        let gpu = s.silicon.as_ref().and_then(|g| g.clients.as_ref());
        let gpu_of = |pid| gpu.and_then(|g| g.by_pid.get(&pid)).map(|c| c.gpu_ms_per_s);
        let filter = self.filter.to_lowercase();
        let empty = Vec::new();
        let all = s.process.as_ref().map_or(&empty, |p| &p.rows);
        let mut rows: Vec<_> = all
            .iter()
            .filter(|p| {
                filter.is_empty()
                    || p.name.to_lowercase().contains(&filter)
                    || p.pid.to_string() == filter
            })
            .collect();
        let key = |p: &ras::process::Process| match self.sort {
            Sort::Cpu => p.cpu_pct.unwrap_or(-1.),
            Sort::Memory => p.footprint as f64,
            Sort::Rss => p.rss as f64,
            Sort::Gpu => gpu_of(p.pid).unwrap_or(-1.),
        };
        rows.sort_unstable_by(|a, b| key(b).total_cmp(&key(a)).then(a.pid.cmp(&b.pid)));
        let filter_label = match (self.typing, self.filter.is_empty()) {
            (true, _) => format!(" · filter: {}▏", self.filter),
            (false, false) => format!(" · filter: {}", self.filter),
            _ => String::new(),
        };
        let extra = format!(
            "sort {sort}{filter_label} · {} of {} readable",
            rows.len(),
            all.len()
        );
        c.frame(r, "proc", &extra, Color::Red);
        c.footer(
            r,
            "c/m/r/g sort · / filter · ↑↓ scroll · space pause · q quit",
        );
        let inner = r.inner();
        let visible = inner.h.saturating_sub(1);
        self.offset = self.offset.min(rows.len().saturating_sub(visible));
        let name_w = inner.w.saturating_sub(49).clamp(10, 48);
        let header = format!(
            "{:>7}  {:<name_w$} {:>7} {:>10} {:>10} {:>9}",
            "pid", "name", "cpu %", "footprint", "rss", "gpu ms/s"
        );
        c.spans(inner, 0, &[(&header, fg(LABEL))]);
        let sorted_col = match self.sort {
            Sort::Cpu => 9 + name_w + 1,
            Sort::Memory => 9 + name_w + 8,
            Sort::Rss => 9 + name_w + 19,
            Sort::Gpu => 9 + name_w + 30,
        };
        c.text(
            inner.x + sorted_col.min(inner.w.saturating_sub(1)),
            inner.y,
            1,
            "▾",
            fg(Color::Red),
        );
        let mib = |n: u64| format!("{:.1}M", n as f64 / 1048576.);
        for (i, p) in rows.iter().skip(self.offset).take(visible).enumerate() {
            let llm = p.engine.is_some() || ras::llm::is_inference(&p.name);
            let cpu = p.cpu_pct.unwrap_or(0.);
            c.spans(
                inner,
                i + 1,
                &[
                    (&format!("{:>7}  ", p.pid), fg(LABEL)),
                    (
                        &format!("{:<name_w$.name_w$} ", p.name),
                        fg(if llm { Color::Cyan } else { VALUE }),
                    ),
                    (
                        &format!("{:>7} ", number(p.cpu_pct)),
                        fg(if cpu >= 50. { heat(cpu / 200.) } else { VALUE }),
                    ),
                    (
                        &format!("{:>10} {:>10} ", mib(p.footprint), mib(p.rss)),
                        fg(VALUE),
                    ),
                    (&format!("{:>9}", number(gpu_of(p.pid))), fg(VALUE)),
                ],
            );
        }
    }

    /// Returns false to quit.
    fn key(&mut self, code: KeyCode, modifiers: KeyModifiers) -> bool {
        if modifiers.contains(KeyModifiers::CONTROL) && code == KeyCode::Char('c') {
            return false;
        }
        if self.typing {
            match code {
                KeyCode::Enter => self.typing = false,
                KeyCode::Esc => {
                    self.typing = false;
                    self.filter.clear();
                }
                KeyCode::Backspace => {
                    self.filter.pop();
                }
                KeyCode::Char(ch) if !ch.is_control() && self.filter.chars().count() < 32 => {
                    self.filter.push(ch)
                }
                _ => {}
            }
            self.offset = 0;
            return true;
        }
        match code {
            KeyCode::Char('q') => return false,
            KeyCode::Esc if self.filter.is_empty() => return false,
            KeyCode::Esc => self.filter.clear(),
            KeyCode::Char(' ') => self.paused = !self.paused,
            KeyCode::Char('/') | KeyCode::Char('f') => self.typing = true,
            KeyCode::Char('l') => self.show_llm = !self.show_llm,
            KeyCode::Char('+') | KeyCode::Char('=') => {
                let n = self.llm.context.unwrap_or(FALLBACK_CONTEXT);
                self.llm.context = Some((n * 2).min(1 << 20))
            }
            KeyCode::Char('-') => {
                let n = self.llm.context.unwrap_or(FALLBACK_CONTEXT);
                self.llm.context = Some((n / 2).max(256))
            }
            KeyCode::Char('0') => self.llm.context = None,
            KeyCode::Char('k') => {
                self.llm.kv = match self.llm.kv {
                    KvType::F16 => KvType::Q8_0,
                    KvType::Q8_0 => KvType::Q4_0,
                    KvType::Q4_0 => KvType::F16,
                }
            }
            KeyCode::Up => self.offset = self.offset.saturating_sub(1),
            KeyCode::Down => self.offset += 1,
            KeyCode::PageUp => self.offset = self.offset.saturating_sub(10),
            KeyCode::PageDown => self.offset += 10,
            KeyCode::Home => self.offset = 0,
            KeyCode::Char(ch @ ('c' | 'm' | 'r' | 'g')) => {
                self.sort = match ch {
                    'c' => Sort::Cpu,
                    'm' => Sort::Memory,
                    'r' => Sort::Rss,
                    _ => Sort::Gpu,
                };
                self.offset = 0;
            }
            _ => {}
        }
        true
    }
}

pub fn run(
    mut monitor: Monitor,
    llm: LlmView,
    interval: Duration,
    limit: Option<u64>,
) -> io::Result<()> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Err(io::Error::other(
            "top requires a terminal; use --json --watch for pipes",
        ));
    }
    terminal::enable_raw_mode()?;
    let _guard = Terminal;
    let mut out = io::BufWriter::new(io::stdout().lock());
    execute!(out, EnterAlternateScreen, Hide)?;
    let mut dashboard = Dashboard {
        cpu: History::new(),
        gpu: History::new(),
        mem: History::new(),
        rx: History::new(),
        tx: History::new(),
        sort: Sort::Cpu,
        offset: 0,
        paused: false,
        filter: String::new(),
        typing: false,
        show_llm: true,
        llm,
    };
    let mut next = Instant::now();
    let mut count = 0;
    loop {
        next += interval;
        let s = monitor.sample().map_err(io::Error::other)?;
        dashboard.record(&s);
        count += 1;
        dashboard.draw(&s, &mut out)?;
        if Some(count) == limit {
            break;
        }
        loop {
            if !dashboard.paused && !event::poll(next.saturating_duration_since(Instant::now()))? {
                break;
            }
            match event::read()? {
                Event::Key(k) => {
                    let was_paused = dashboard.paused;
                    if !dashboard.key(k.code, k.modifiers) {
                        return Ok(());
                    }
                    if was_paused && !dashboard.paused {
                        break;
                    }
                }
                Event::Resize(..) => (),
                _ => continue,
            }
            dashboard.draw(&s, &mut out)?;
        }
        next = Instant::now();
    }
    Ok(())
}
