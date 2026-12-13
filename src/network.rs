use serde::Serialize;
use std::{ptr, time::Instant};

pub const GUIDE: &str = "Public Darwin sysctl net.link.generic IFMIB_IFALLDATA / IFDATA_GENERAL. interfaces: measured 64-bit received/transmitted bytes per named interface (including local, virtual and down links); up and loopback are interface flags. rx_bps and tx_bps are derived bytes/s, not bits/s: counter deltas over interval_s (monotonic seconds). New or changed links, resets and first samples lack rates. Summary: busiest up non-loopback interface by combined rate, lifetime traffic breaking ties; never sum tunnels, bridges and underlying links. Human detail omits unused links. A link replaced under the same name and change timestamp between reads may be indistinguishable.";

#[derive(Default)]
pub struct Collector {
    previous: Vec<libc::ifmibdata>,
    buffer: Vec<libc::ifmibdata>,
    at: Option<Instant>,
}

#[derive(Default, Serialize)]
pub struct Sample {
    pub interface: Option<String>,
    pub rx_bps: Option<f64>,
    pub tx_bps: Option<f64>,
    pub interval_s: Option<f64>,
    pub interfaces: Option<Vec<Interface>>,
}

#[derive(Serialize)]
pub struct Interface {
    pub name: String,
    pub up: bool,
    pub loopback: bool,
    pub rx_bytes: u64,
    pub tx_bytes: u64,
    pub rx_bps: Option<f64>,
    pub tx_bps: Option<f64>,
}

// XNU bsd/net/if_mib.c returns a contiguous array of ifmibdata. Unlike
// getifaddrs this supplies 64-bit counters and only one record per link.
fn read_links(out: &mut Vec<libc::ifmibdata>) -> Option<()> {
    let mut mib = [
        libc::CTL_NET,
        libc::PF_LINK,
        libc::NETLINK_GENERIC,
        libc::IFMIB_IFALLDATA,
        0,
        libc::IFDATA_GENERAL,
    ];
    let record = size_of::<libc::ifmibdata>();
    out.clear();
    let mut bytes = 0;
    // SAFETY: null data requests size only; neither call has a write payload.
    if unsafe {
        libc::sysctl(
            mib.as_mut_ptr(),
            6,
            ptr::null_mut(),
            &mut bytes,
            ptr::null_mut(),
            0,
        )
    } != 0
    {
        return None;
    }
    out.try_reserve(bytes.div_ceil(record)).ok()?;
    bytes = out.capacity() * record;
    // SAFETY: the aligned buffer has this capacity. Only expose complete,
    // initialized integer records on success, even if links changed mid-read.
    unsafe {
        if libc::sysctl(
            mib.as_mut_ptr(),
            6,
            out.as_mut_ptr().cast(),
            &mut bytes,
            ptr::null_mut(),
            0,
        ) != 0
            || !bytes.is_multiple_of(record)
            || bytes / record > out.capacity()
        {
            return None;
        }
        out.set_len(bytes / record);
    }
    Some(())
}

impl Collector {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn sample(&mut self) -> Sample {
        if read_links(&mut self.buffer).is_none() {
            self.at = None;
            return Sample::default();
        }
        let now = Instant::now();
        let interval_s = self
            .at
            .replace(now)
            .map(|at| now.duration_since(at).as_secs_f64())
            .filter(|s| *s > 0.0);
        let mut interfaces = Vec::with_capacity(self.buffer.len());
        for link in &self.buffer {
            let name = link.ifmd_name.map(|c| c as u8);
            let name = name.split(|c| *c == 0).next().unwrap_or_default();
            if name.is_empty() {
                continue;
            } // XNU emits blank records while detaching.
            let data = &link.ifmd_data;
            let rx_bytes = data.ifi_ibytes;
            let tx_bytes = data.ifi_obytes;
            let rates = interval_s.and_then(|s| {
                let prev = self
                    .previous
                    .iter()
                    .find(|p| p.ifmd_name == link.ifmd_name)?;
                let a = prev.ifmd_data.ifi_lastchange;
                let b = data.ifi_lastchange;
                if a.tv_sec != b.tv_sec || a.tv_usec != b.tv_usec {
                    return None;
                }
                Some((
                    rx_bytes.checked_sub(prev.ifmd_data.ifi_ibytes)? as f64 / s,
                    tx_bytes.checked_sub(prev.ifmd_data.ifi_obytes)? as f64 / s,
                ))
            });
            interfaces.push(Interface {
                name: String::from_utf8_lossy(name).into_owned(),
                up: link.ifmd_flags & libc::IFF_UP as u32 != 0,
                loopback: link.ifmd_flags & libc::IFF_LOOPBACK as u32 != 0,
                rx_bytes,
                tx_bytes,
                rx_bps: rates.map(|r| r.0),
                tx_bps: rates.map(|r| r.1),
            });
        }
        std::mem::swap(&mut self.previous, &mut self.buffer);
        let busiest = interfaces
            .iter()
            .filter(|i| i.up && !i.loopback)
            .max_by_key(|i| {
                let activity = i.rx_bps.zip(i.tx_bps).map(|(rx, tx)| (rx + tx).to_bits());
                (activity, i.rx_bytes.saturating_add(i.tx_bytes))
            });
        Sample {
            interface: busiest.map(|i| i.name.clone()),
            rx_bps: busiest.and_then(|i| i.rx_bps),
            tx_bps: busiest.and_then(|i| i.tx_bps),
            interval_s,
            interfaces: Some(interfaces),
        }
    }
}

fn speed(rate: Option<f64>) -> String {
    match rate {
        None => "n/a".into(),
        Some(b) if b < 1024.0 => format!("{b:.0} B/s"),
        Some(b) if b < 1048576.0 => format!("{:.1} KiB/s", b / 1024.0),
        Some(b) => format!("{:.2} MiB/s", b / 1048576.0),
    }
}

impl Sample {
    pub fn lines(&self) -> Vec<String> {
        let mut lines = vec![format!(
            "{}  RX {}  TX {}",
            self.interface.as_deref().unwrap_or("n/a"),
            speed(self.rx_bps),
            speed(self.tx_bps)
        )];
        if let Some(links) = &self.interfaces {
            for i in links {
                if Some(&i.name) != self.interface.as_ref() && (i.rx_bytes != 0 || i.tx_bytes != 0)
                {
                    lines.push(format!(
                        "{}  RX {}  TX {}",
                        i.name,
                        speed(i.rx_bps),
                        speed(i.tx_bps)
                    ));
                }
            }
            lines.push(format!(
                "{} links • busiest non-loopback first",
                links.len()
            ));
        }
        lines
    }
}
