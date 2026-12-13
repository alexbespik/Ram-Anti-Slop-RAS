use crate::output::{gib, number, speed};
use crossterm::{
    cursor::{Hide, MoveTo, Show},
    event::{self, Event, KeyCode, KeyModifiers},
    execute, queue,
    style::{Color, Print, ResetColor, SetForegroundColor},
    terminal::{self, Clear, ClearType, EnterAlternateScreen, LeaveAlternateScreen},
};
use ras::monitor::{Monitor, Snapshot};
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

#[derive(Default)]
struct Dashboard {
    history: VecDeque<[Option<f64>; 3]>,
    sort: Sort,
    offset: usize,
    paused: bool,
}

#[derive(Default, Clone, Copy)]
enum Sort {
    #[default]
    Cpu,
    Memory,
    Rss,
}

impl Dashboard {
    fn record(&mut self, s: &Snapshot) {
        if self.history.len() == 90 {
            self.history.pop_front();
        }
        let m = &s.vm.memory;
        self.history.push_back([
            s.cpu.as_ref().unwrap().busy_pct,
            s.silicon.as_ref().unwrap().busy_pct,
            Some(m.occupied as f64 * 100. / m.physical as f64),
        ]);
    }

    fn graph(&self, index: usize, width: usize) -> String {
        const LEVELS: [char; 9] = ['_', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
        self.history
            .iter()
            .skip(self.history.len().saturating_sub(width))
            .map(|point| {
                point[index].map_or('·', |v| LEVELS[(v.clamp(0., 100.) * 0.08).ceil() as usize])
            })
            .collect()
    }

    fn draw(&mut self, s: &mut Snapshot, out: &mut impl Write) -> io::Result<()> {
        let (width, height) = terminal::size()?;
        let width = usize::from(width.saturating_sub(1));
        let mut y = 0;
        let mut line = |color, text: String| -> io::Result<()> {
            if y >= height {
                return Ok(());
            }
            let end = text
                .char_indices()
                .nth(width)
                .map_or(text.len(), |(i, _)| i);
            queue!(
                out,
                MoveTo(0, y),
                SetForegroundColor(color),
                Print(&text[..end]),
                Clear(ClearType::UntilNewLine)
            )?;
            y += 1;
            Ok(())
        };
        use Color::*;
        let f = &s.vm;
        let m = &f.memory;
        let cpu = s.cpu.as_ref().unwrap();
        let gpu = s.silicon.as_ref().unwrap();
        let sensors = s.sensors.as_ref().unwrap();
        let network = s.network.as_ref().unwrap();
        let disk = s.disk.as_ref().unwrap();
        let state = if self.paused { "PAUSED" } else { "LIVE" };
        let sort = match self.sort {
            Sort::Cpu => "CPU",
            Sort::Memory => "footprint",
            Sort::Rss => "RSS",
        };
        line(
            Cyan,
            format!("RAS  {state}  ·  sort: {sort}  ·  c/m/r sort  ↑↓ scroll  space pause  q quit"),
        )?;
        let span = width.saturating_sub(43).min(90);
        line(
            Green,
            format!(
                "CPU  {:>5}%  {:>5} °C   {:>width$}",
                number(cpu.busy_pct),
                number(sensors.cpu_c),
                self.graph(0, span),
                width = span + 17
            ),
        )?;
        line(
            Magenta,
            format!(
                "GPU  {:>5}%  {:>5} °C   {:>width$}",
                number(gpu.busy_pct),
                number(sensors.gpu_c),
                self.graph(1, span),
                width = span + 17
            ),
        )?;
        line(
            Cyan,
            format!(
                "RAM  {} / {} GiB occupied     {:>width$}",
                gib(m.occupied),
                gib(m.physical),
                self.graph(2, span),
                width = span + 5
            ),
        )?;
        line(
            Reset,
            format!(
                "GiB  anon {}  file {}  wire {}  comp {}  free {}",
                gib(m.anonymous),
                gib(m.file),
                gib(m.wired),
                gib(m.compressor),
                gib(m.strictly_free)
            ),
        )?;
        line(
            if matches!(f.pressure, Some("critical" | "warning")) {
                Red
            } else {
                Reset
            },
            format!(
                "VM   {} pressure   swap {} GiB   in/out {} / {} pages/s",
                f.pressure.unwrap_or("n/a"),
                f.swap.map_or_else(|| "n/a".into(), |x| gib(x.used)),
                number(f.rates.swapins),
                number(f.rates.swapouts)
            ),
        )?;
        let cores = cpu
            .cores
            .iter()
            .map(|p| p.map_or_else(|| "–".into(), |v| format!("{v:.0}")))
            .collect::<Vec<_>>()
            .join("  ");
        line(Green, format!("Core %  {cores}"))?;
        let rpm = sensors.fans.as_ref().and_then(|fans| fans.first()?.rpm);
        line(
            Yellow,
            format!(
                "SYS  {} W    battery {}%    fan 0 {} RPM    SSD {} °C",
                number(sensors.system_w),
                number(s.battery.as_ref().unwrap().percent),
                number(rpm),
                number(sensors.ssd_c)
            ),
        )?;
        line(
            Reset,
            format!(
                "NET  {} ↓ {}  ↑ {}",
                network.interface.as_deref().unwrap_or("n/a"),
                speed(network.rx_bps),
                speed(network.tx_bps)
            ),
        )?;
        line(
            Reset,
            format!(
                "I/O  read {}  write {}",
                speed(disk.read_bps),
                speed(disk.write_bps)
            ),
        )?;
        let rows = &mut s.process.as_mut().unwrap().rows;
        rows.sort_unstable_by(|a, b| {
            match self.sort {
                Sort::Cpu => b
                    .cpu_pct
                    .partial_cmp(&a.cpu_pct)
                    .unwrap_or(std::cmp::Ordering::Equal),
                Sort::Memory => b.footprint.cmp(&a.footprint),
                Sort::Rss => b.rss.cmp(&a.rss),
            }
            .then(a.pid.cmp(&b.pid))
        });
        let visible = height.saturating_sub(11) as usize;
        self.offset = self.offset.min(rows.len().saturating_sub(visible));
        line(
            Cyan,
            format!(
                "   PID    CPU %   Foot MiB    RSS MiB  GPU ms/s   Process  ·  {} readable",
                rows.len()
            ),
        )?;
        for p in rows.iter().skip(self.offset).take(visible) {
            line(
                Reset,
                format!(
                    "{:6}  {:7}  {:9.1}  {:9.1}  {:>8}   {}",
                    p.pid,
                    number(p.cpu_pct),
                    p.footprint as f64 / 1048576.,
                    p.rss as f64 / 1048576.,
                    number(
                        gpu.clients
                            .as_ref()
                            .and_then(|a| a.by_pid.get(&p.pid))
                            .map(|c| c.gpu_ms_per_s)
                    ),
                    p.name
                ),
            )?;
        }
        if y < height {
            queue!(out, MoveTo(0, y), Clear(ClearType::FromCursorDown))?;
        }
        queue!(out, ResetColor)?;
        out.flush()
    }
}

pub fn run(mut monitor: Monitor, interval: Duration, limit: Option<u64>) -> io::Result<()> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Err(io::Error::other(
            "top requires a terminal; use --json --watch for pipes",
        ));
    }
    terminal::enable_raw_mode()?;
    let _guard = Terminal;
    let mut out = io::BufWriter::new(io::stdout().lock());
    execute!(out, EnterAlternateScreen, Hide)?;
    let mut dashboard = Dashboard::default();
    let mut next = Instant::now();
    let mut count = 0;
    loop {
        next += interval;
        let mut s = monitor.sample().map_err(io::Error::other)?;
        dashboard.record(&s);
        count += 1;
        dashboard.draw(&mut s, &mut out)?;
        if Some(count) == limit {
            break;
        }
        loop {
            if !dashboard.paused && !event::poll(next.saturating_duration_since(Instant::now()))? {
                break;
            }
            match event::read()? {
                Event::Key(k) => match k.code {
                    KeyCode::Char('q') | KeyCode::Esc => return Ok(()),
                    KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => {
                        return Ok(());
                    }
                    KeyCode::Char(' ') => {
                        dashboard.paused = !dashboard.paused;
                        if !dashboard.paused {
                            break;
                        }
                    }
                    KeyCode::Up => dashboard.offset = dashboard.offset.saturating_sub(1),
                    KeyCode::Down => dashboard.offset += 1,
                    KeyCode::Char(c @ ('c' | 'm' | 'r')) => {
                        dashboard.sort = match c {
                            'c' => Sort::Cpu,
                            'm' => Sort::Memory,
                            _ => Sort::Rss,
                        };
                        dashboard.offset = 0;
                    }
                    _ => continue,
                },
                Event::Resize(..) => (),
                _ => continue,
            }
            dashboard.draw(&mut s, &mut out)?;
        }
        next = Instant::now();
    }
    Ok(())
}
