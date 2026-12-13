mod gui;
mod output;
mod tui;

use ras::{
    GIB,
    monitor::{Monitor, Topic},
};
use std::io::{self, Write};
use std::process::ExitCode;
use std::time::{Duration, Instant};

const HELP: &str = "RAS  ·  Read-only Apple Silicon monitor
Usage: ras [command] [options]

  (no command)        Fast system overview
  mem  cpu  gpu       Memory budget, processor and graphics detail
  sensors  power      Temperatures, fans, electrical and component power
  battery  disk  net  Charge, storage and network activity
  proc                Largest processes by physical footprint
  top                 Interactive dashboard; c/m/r sort, space pause, q quit
  menu  desktop       Native status indicators, optional desktop panel
  --indicators LIST   Menu items: ram,cpu,gpu,temp,power,battery,net
  --json              JSON lines; includes process names/PIDs unless scoped
  --explain           Memory formulas and source guide
  --reserve GiB       Planning margin (default 3, minimum 0)
  --watch seconds     Refresh interval (0.1 to 86400 seconds)
  --count N           Stop after N watch samples
  -h, --help          Show this help";

#[derive(Clone, Copy, PartialEq)]
enum View {
    Text,
    Top,
    Menu,
    Desktop,
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Summary,
    Explain,
    Json,
    Help,
}

struct Options {
    topic: Topic,
    view: View,
    indicators: Option<u32>,
    mode: Mode,
    reserve: u64,
    interval: Option<Duration>,
    count: Option<u64>,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Options, String> {
    let mut mode = Mode::Summary;
    let mut topic = None;
    let mut view = View::Text;
    let mut indicators = None;
    let mut reserve = 3 * GIB;
    let mut interval = None;
    let mut count = None;
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("{flag} requires a value"))
        };
        match flag.as_str() {
            "--reserve" | "--watch" => {
                let raw = value()?;
                let n = raw
                    .parse::<f64>()
                    .ok()
                    .filter(|n| n.is_finite() && *n >= 0.0)
                    .ok_or_else(|| format!("{flag} requires a finite nonnegative number"))?;
                if flag == "--reserve" {
                    let bytes = (n * GIB as f64).ceil();
                    if bytes >= u64::MAX as f64 {
                        return Err("reserve exceeds byte range".into());
                    }
                    reserve = bytes as u64;
                } else {
                    if !(0.1..=86400.0).contains(&n) {
                        return Err("watch interval must be 0.1 to 86400 seconds".into());
                    }
                    interval = Some(Duration::from_secs_f64(n));
                }
            }
            "--count" => {
                count = Some(
                    value()?
                        .parse()
                        .ok()
                        .filter(|n| *n > 0)
                        .ok_or("count must be a positive integer")?,
                );
            }
            "--indicators" => indicators = Some(gui::selection(&value()?)?),
            "--help" | "-h" => {
                mode = Mode::Help;
                break;
            }
            "--json" | "--explain" => {
                if mode != Mode::Summary {
                    return Err("choose one output mode".into());
                }
                mode = if flag == "--json" {
                    Mode::Json
                } else {
                    Mode::Explain
                };
            }
            command => {
                if topic.is_some() {
                    return Err("choose one resource command".into());
                }
                topic = Some(match command {
                    "mem" => Topic::Mem,
                    "cpu" => Topic::Cpu,
                    "gpu" => Topic::Gpu,
                    "sensors" => Topic::Sensors,
                    "power" => Topic::Power,
                    "battery" => Topic::Battery,
                    "disk" => Topic::Disk,
                    "net" => Topic::Net,
                    "proc" => Topic::Proc,
                    "menu" | "desktop" | "top" => {
                        view = match command {
                            "top" => View::Top,
                            "menu" => View::Menu,
                            _ => View::Desktop,
                        };
                        Topic::Full
                    }
                    _ => return Err(format!("unknown argument: {flag:?}; see ras --help")),
                });
            }
        }
    }
    if count.is_some() && interval.is_none() {
        return Err("--count requires --watch".into());
    }
    if indicators.is_some() && !matches!(view, View::Menu | View::Desktop) {
        return Err("--indicators requires menu or desktop".into());
    }
    if view != View::Text && matches!(mode, Mode::Json | Mode::Explain) {
        return Err("interactive views do not take output modes".into());
    }
    let topic = topic.unwrap_or(match mode {
        Mode::Json => Topic::Full,
        Mode::Explain => Topic::Mem,
        _ => Topic::Overview,
    });
    Ok(Options {
        topic,
        view,
        indicators,
        mode,
        reserve,
        interval,
        count,
    })
}

fn run(options: Options) -> io::Result<()> {
    if options.mode == Mode::Help {
        return writeln!(io::stdout().lock(), "{HELP}");
    }
    let mut sampler = Monitor::new(options.topic, options.reserve).map_err(io::Error::other)?;
    match options.view {
        View::Top => {
            return tui::run(
                sampler,
                options.interval.unwrap_or(Duration::from_secs(1)),
                options.count,
            );
        }
        View::Menu | View::Desktop => return gui::run(sampler, options),
        View::Text => {}
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    if options.interval.is_none()
        && !matches!(
            options.topic,
            Topic::Overview | Topic::Sensors | Topic::Battery
        )
    {
        sampler.sample().map_err(io::Error::other)?;
        std::thread::sleep(Duration::from_millis(250));
    }
    for index in 1.. {
        let start = Instant::now();
        let frame = sampler.sample().map_err(io::Error::other)?;
        if options.mode == Mode::Json {
            output::json(&mut out, &frame)?;
        } else {
            if options.interval.is_some() {
                writeln!(out, "── {} ms Unix ──", frame.timestamp_ms)?;
            }
            output::human(
                &mut out,
                &frame,
                options.topic,
                options.mode == Mode::Explain,
            )?;
        }
        out.flush()?;
        let Some(interval) = options.interval else {
            break;
        };
        if options.count == Some(index) {
            break;
        }
        std::thread::sleep(interval.saturating_sub(start.elapsed()));
    }
    Ok(())
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let bundled =
        args.len() == 0 && std::env::current_exe().is_ok_and(|p| p.ends_with("Contents/MacOS/ras"));
    let options = match parse(args.by_ref().chain(bundled.then(|| "menu".to_owned()))) {
        Ok(options) => options,
        Err(e) => {
            eprintln!("ras: {e}");
            return ExitCode::from(2);
        }
    };
    match run(options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ras: {e}");
            ExitCode::FAILURE
        }
    }
}
