//! AppKit runs synchronously on the main thread. Strings are copied by AppKit
//! during each call; neither side retains pointers into a frame.
use crate::{
    Options, View,
    output::{lines, number, speed},
};
use ras::monitor::{Monitor, Snapshot, Topic};
use std::{
    ffi::{CString, c_char, c_void},
    io,
};

const ITEMS: [(&str, Topic); 7] = [
    ("ram", Topic::Mem),
    ("cpu", Topic::Cpu),
    ("gpu", Topic::Gpu),
    ("temp", Topic::Sensors),
    ("power", Topic::Power),
    ("battery", Topic::Battery),
    ("net", Topic::Net),
];

pub fn selection(list: &str) -> Result<u32, String> {
    let mut mask = 0;
    for name in list.split(',') {
        let i = ITEMS
            .iter()
            .position(|&(id, _)| id == name)
            .ok_or_else(|| format!("unknown indicator: {name:?}"))?;
        mask |= 1 << i;
    }
    Ok(mask)
}

struct State {
    monitor: Monitor,
    latest: Option<Snapshot>,
    failure: Option<&'static str>,
}

unsafe extern "C" {
    fn ras_run(
        state: *mut c_void,
        tick: extern "C" fn(*mut c_void, *mut c_void, bool, i32, u32) -> bool,
        mask: u32,
        desktop: bool,
        interval: f64,
        count: u64,
    );
    fn ras_value(owner: *mut c_void, index: i32, title: *const c_char, value: f64);
    fn ras_detail(owner: *mut c_void, text: *const c_char);
}

fn detail(s: &Snapshot, topic: Topic) -> String {
    let mut body = lines(s, topic);
    if matches!(
        topic,
        Topic::Mem | Topic::Cpu | Topic::Power | Topic::Sensors | Topic::Battery
    ) {
        let mut rows: Vec<_> = s.process.as_ref().unwrap().rows.iter().collect();
        let footprint = topic == Topic::Mem;
        let energy = matches!(topic, Topic::Power | Topic::Battery);
        let score = |p: &ras::process::Process| {
            if footprint {
                Some(p.footprint as f64 / 1048576.)
            } else if energy {
                p.cpu_mw
            } else {
                p.cpu_pct
            }
        };
        rows.retain(|p| score(p).is_some());
        rows.sort_unstable_by(|a, b| {
            score(b)
                .partial_cmp(&score(a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let unit = if footprint {
            "footprint MiB"
        } else if energy {
            "attributed CPU mW"
        } else {
            "CPU % of one core"
        };
        body.push(format!("\nProcesses · {unit}"));
        if rows.is_empty() {
            body.push("n/a".into());
        }
        for p in rows.into_iter().take(6) {
            body.push(format!(
                "{:>8}   {:>6}  {}",
                number(score(p)),
                p.pid,
                p.name
            ));
        }
    } else if topic == Topic::Net {
        body.push("\nPer-process network rates unavailable".into());
    }
    body.join("\n")
}

extern "C" fn tick(
    state: *mut c_void,
    owner: *mut c_void,
    fresh: bool,
    selected: i32,
    visible: u32,
) -> bool {
    // SAFETY: ras_run borrows this state exclusively. Only synchronous,
    // non-reentrant calls on the AppKit main thread can enter this function.
    let state = unsafe { &mut *state.cast::<State>() };
    let active = ITEMS.get(selected as usize).map(|&(_, topic)| topic);
    let shown = |i| visible & (1u32 << i) != 0;
    let wants = |group| {
        use Topic::*;
        match group {
            Cpu => shown(1) || matches!(active, Some(Cpu | Power)),
            Gpu => shown(2) || matches!(active, Some(Cpu | Gpu | Power | Mem)),
            Sensors => {
                shown(3)
                    || shown(4)
                    || matches!(active, Some(Cpu | Gpu | Power | Sensors | Battery))
            }
            Proc => matches!(active, Some(Cpu | Mem | Sensors | Power | Battery)),
            Battery => shown(5) || active == Some(Battery),
            Net => shown(6) || active == Some(Net),
            _ => false,
        }
    };
    if fresh {
        let s = match state.monitor.sample_if(wants) {
            Ok(s) => s,
            Err(e) => {
                state.failure = Some(e);
                return false;
            }
        };
        let m = &s.vm.memory;
        let values = [
            Some((m.occupied - m.file) as f64 * 100. / m.physical as f64),
            s.cpu.as_ref().and_then(|x| x.busy_pct),
            s.silicon.as_ref().and_then(|x| x.busy_pct),
            s.sensors.as_ref().and_then(|x| x.cpu_c),
            s.sensors.as_ref().and_then(|x| x.system_w),
            s.battery.as_ref().and_then(|x| x.percent),
            s.network.as_ref().and_then(|x| Some(x.rx_bps? + x.tx_bps?)),
        ];
        let labels = ["RAM", "CPU", "GPU", "CPU", "SYS", "BAT", "NET"];
        for (i, value) in values.into_iter().enumerate() {
            if !shown(i) && selected != i as i32 {
                continue;
            }
            let text = match (i, value) {
                (_, None) => "–".into(),
                (3, Some(v)) => format!("{v:.0}°"),
                (4, Some(v)) => format!("{v:.1}W"),
                (6, _) => speed(value).replace("iB", "").replace(' ', ""),
                (_, Some(v)) => format!("{v:.0}%"),
            };
            let title = CString::new(format!("{} {text}", labels[i])).unwrap();
            // SAFETY: owner is the calling controller. NaN denotes a gap, not zero.
            unsafe {
                ras_value(owner, i as i32, title.as_ptr(), value.unwrap_or(f64::NAN));
            }
        }
        state.latest = Some(s);
    } else if let Some(s) = &mut state.latest {
        state.monitor.populate(s, wants);
    }
    if let (Some((_, topic)), Some(s)) = (ITEMS.get(selected as usize), state.latest.as_ref()) {
        let text = CString::new(detail(s, *topic)).expect("sanitized process and interface names");
        // SAFETY: the text view copies the string before returning.
        unsafe {
            ras_detail(owner, text.as_ptr());
        }
    }
    true
}

pub fn run(monitor: Monitor, options: Options) -> io::Result<()> {
    let mut state = State {
        monitor,
        latest: None,
        failure: None,
    };
    // SAFETY: blocking main-thread event loop, no references escape its lifetime.
    unsafe {
        ras_run(
            (&raw mut state).cast(),
            tick,
            options.indicators.unwrap_or(3),
            options.view == View::Desktop,
            options.interval.map_or(2., |t| t.as_secs_f64()),
            options.count.unwrap_or(0),
        );
    }
    state.failure.map_or(Ok(()), |e| Err(io::Error::other(e)))
}
