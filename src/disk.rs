use core_foundation::{
    base::{CFType, TCFType},
    dictionary::CFDictionary,
    number::CFNumber,
    string::CFString,
};
use io_kit_sys::{
    IOIteratorIsValid, IOIteratorNext, IOObjectRelease, IORegistryEntryCreateCFProperty,
    IORegistryEntryGetRegistryEntryID, IOServiceGetMatchingServices, IOServiceMatching,
};
use serde::Serialize;
use std::{mem::MaybeUninit, ptr, time::Instant};

pub const GUIDE: &str = "Capacity: public statfs on /System/Volumes/Data. total_bytes, free_bytes and available_bytes are f_blocks, f_bfree and f_bavail (non-root) times f_bsize. used_bytes = total − free. APFS space is shared, subject to quotas/reservations; not Data-only file sizes, raw SSD size or Finder's purgeable estimate. Never add sibling volumes. I/O: public IOKit IOBlockStorageDriver Statistics, all matching drivers (driver_count), not just Data. May include external or virtual storage; driver traffic is neither application I/O nor NAND writes. Derived read_bps/write_bps (bytes/s) and read_iops/write_iops (operations/s) sum per-driver Bytes and Operations deltas over interval_s (monotonic seconds). First sample, membership changes, missing counters or resets leave affected rates unavailable.";

#[derive(Default, Serialize)]
pub struct Sample {
    pub total_bytes: Option<u64>,
    pub free_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    pub used_bytes: Option<u64>,
    pub driver_count: Option<usize>,
    pub interval_s: Option<f64>,
    pub read_bps: Option<f64>,
    pub write_bps: Option<f64>,
    pub read_iops: Option<f64>,
    pub write_iops: Option<f64>,
}

struct Driver {
    id: u64,
    counters: [Option<u64>; 4],
}

#[derive(Default)]
pub struct Collector {
    at: Option<Instant>,
    previous: Vec<Driver>,
    buffer: Vec<Driver>,
}

fn capacity(out: &mut Sample) {
    let mut fs = MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: statfs initializes its output struct on success.
    let fs = unsafe {
        if libc::statfs(c"/System/Volumes/Data".as_ptr(), fs.as_mut_ptr()) != 0 {
            return;
        }
        fs.assume_init()
    };
    let size = u64::from(fs.f_bsize);
    out.total_bytes = fs.f_blocks.checked_mul(size);
    out.free_bytes = fs.f_bfree.checked_mul(size);
    out.available_bytes = fs.f_bavail.checked_mul(size);
    out.used_bytes = out
        .total_bytes
        .and_then(|total| total.checked_sub(out.free_bytes?));
}

struct Object(u32);
impl Drop for Object {
    fn drop(&mut self) {
        // SAFETY: each nonzero iterator/entry obtained below is owned once.
        unsafe {
            IOObjectRelease(self.0);
        }
    }
}

fn drivers(out: &mut Vec<Driver>) -> Option<()> {
    out.clear();
    let mut iter = 0;
    // SAFETY: matching consumes its dictionary, including on failure. The
    // default main port is zero; the iterator and its entries are +1 objects.
    let iter = unsafe {
        let query = IOServiceMatching(c"IOBlockStorageDriver".as_ptr());
        if query.is_null() || IOServiceGetMatchingServices(0, query, &mut iter) != 0 || iter == 0 {
            return None;
        }
        Object(iter)
    };
    let stats_key = CFString::from_static_string("Statistics");
    let keys = [
        "Bytes (Read)",
        "Bytes (Write)",
        "Operations (Read)",
        "Operations (Write)",
    ]
    .map(CFString::from_static_string);
    loop {
        // SAFETY: iter remains live throughout iteration.
        let entry = unsafe { IOIteratorNext(iter.0) };
        if entry == 0 {
            break;
        }
        let entry = Object(entry);
        let mut id = 0;
        // SAFETY: entry and key outlive these calls. Create returns a retained
        // CF object; check its runtime type before looking up any counters.
        let stats = unsafe {
            if IORegistryEntryGetRegistryEntryID(entry.0, &mut id) != 0 {
                return None;
            }
            let raw = IORegistryEntryCreateCFProperty(
                entry.0,
                stats_key.as_concrete_TypeRef(),
                ptr::null(),
                0,
            );
            if raw.is_null() {
                return None;
            }
            CFType::wrap_under_create_rule(raw).downcast_into::<CFDictionary>()?
        };
        let counters = keys.each_ref().map(|key| {
            let raw = *stats.find(key.as_CFTypeRef())?;
            // SAFETY: IOKit property dictionaries retain CF values.
            let number = unsafe { CFType::wrap_under_get_rule(raw) }.downcast_into::<CFNumber>()?;
            u64::try_from(number.to_i64()?).ok()
        });
        out.push(Driver { id, counters });
    }
    // SAFETY: a registry change may invalidate the live iterator.
    if unsafe { IOIteratorIsValid(iter.0) } == 0 {
        return None;
    }
    out.sort_unstable_by_key(|d| d.id);
    Some(())
}

impl Collector {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn sample(&mut self) -> Sample {
        let mut out = Sample::default();
        capacity(&mut out);
        if drivers(&mut self.buffer).is_none() {
            self.at = None;
            return out;
        }
        out.driver_count = Some(self.buffer.len());
        let now = Instant::now();
        if let Some(at) = self.at.replace(now)
            && now > at
            && !self.buffer.is_empty()
            && self
                .buffer
                .iter()
                .map(|d| d.id)
                .eq(self.previous.iter().map(|d| d.id))
        {
            let seconds = now.duration_since(at).as_secs_f64();
            out.interval_s = Some(seconds);
            let rate = |index: usize| {
                let mut delta = 0u64;
                for (new, old) in self.buffer.iter().zip(&self.previous) {
                    delta = delta
                        .checked_add(new.counters[index]?.checked_sub(old.counters[index]?)?)?;
                }
                Some(delta as f64 / seconds)
            };
            [out.read_bps, out.write_bps, out.read_iops, out.write_iops] = [0, 1, 2, 3].map(rate);
        }
        std::mem::swap(&mut self.buffer, &mut self.previous);
        out
    }
}

impl Sample {
    pub fn lines(&self) -> Vec<String> {
        let gib = |bytes: Option<u64>| {
            bytes.map_or_else(
                || "n/a".into(),
                |v| format!("{:.1} GiB", v as f64 / 1073741824.0),
            )
        };
        let speed = |rate: Option<f64>| match rate {
            None => "n/a".into(),
            Some(v) if v < 1024.0 => format!("{v:.0} B/s"),
            Some(v) if v < 1048576.0 => format!("{:.1} KiB/s", v / 1024.0),
            Some(v) => format!("{:.2} MiB/s", v / 1048576.0),
        };
        let ops = |v: Option<f64>| v.map_or_else(|| "n/a".into(), |n| format!("{n:.1}"));
        vec![
            format!(
                "{} avail  R {}  W {}",
                gib(self.available_bytes),
                speed(self.read_bps),
                speed(self.write_bps)
            ),
            format!(
                "Data mount: {} used of {}",
                gib(self.used_bytes),
                gib(self.total_bytes)
            ),
            format!(
                "{} free • APFS shares space across volumes",
                gib(self.free_bytes)
            ),
            format!(
                "All block drivers: {} read / {} write IOPS",
                ops(self.read_iops),
                ops(self.write_iops)
            ),
        ]
    }
}
