pub(super) mod clients;
use super::Sample;
use core_foundation::{
    base::{CFType, TCFType},
    data::CFData,
    dictionary::CFDictionary,
    number::CFNumber,
    string::CFString,
};
use core_foundation_sys::{base::CFGetTypeID, dictionary::CFDictionaryGetValue};
use io_kit_sys::{
    IOObjectRelease, IORegistryEntryCreateCFProperty, IORegistryEntryFromPath,
    IOServiceGetMatchingService, IOServiceMatching,
};
use objc2::{
    msg_send,
    rc::{Retained, autoreleasepool},
    runtime::AnyObject,
};
use std::ptr;

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> *mut AnyObject;
}

pub(super) fn working_set() -> Option<u64> {
    autoreleasepool(|_| {
        // SAFETY: Metal returns a retained MTLDevice or nil; the required
        // read-only property has returned uint64_t since macOS 10.12.
        unsafe {
            let device = Retained::from_raw(MTLCreateSystemDefaultDevice())?;
            let bytes: u64 = msg_send![&*device, recommendedMaxWorkingSetSize];
            (bytes > 0).then_some(bytes)
        }
    })
}

struct Entry(u32);

impl Drop for Entry {
    fn drop(&mut self) {
        // SAFETY: Entry owns one IOKit send right.
        unsafe { IOObjectRelease(self.0) };
    }
}

impl Entry {
    fn property(&self, name: &CFString) -> Option<CFType> {
        // SAFETY: both references are live; Create returns a +1 CF object.
        unsafe {
            let raw =
                IORegistryEntryCreateCFProperty(self.0, name.as_concrete_TypeRef(), ptr::null(), 0);
            (!raw.is_null()).then(|| CFType::wrap_under_create_rule(raw))
        }
    }
}

pub(super) struct Accelerator {
    service: Entry,
    stats: CFString,
    keys: [CFString; 5],
}

impl Accelerator {
    pub(super) fn open() -> Option<Self> {
        // SAFETY: matching consumes the dictionary and returns one owned service.
        let port = unsafe {
            let matching = IOServiceMatching(c"IOAccelerator".as_ptr());
            if matching.is_null() {
                return None;
            }
            IOServiceGetMatchingService(0, matching)
        };
        (port != 0).then(|| Self {
            service: Entry(port),
            stats: CFString::new("PerformanceStatistics"),
            keys: [
                "Device Utilization %",
                "Renderer Utilization %",
                "Tiler Utilization %",
                "Alloc system memory",
                "In use system memory",
            ]
            .map(CFString::new),
        })
    }

    pub(super) fn read(&self, sample: &mut Sample) {
        let Some(stats) = self
            .service
            .property(&self.stats)
            .and_then(CFType::downcast_into::<CFDictionary>)
        else {
            return;
        };
        let number = |index: usize| {
            // SAFETY: registry properties are CF objects. Type check the
            // borrowed dictionary value before wrapping it under the Get rule.
            unsafe {
                let raw = CFDictionaryGetValue(
                    stats.as_concrete_TypeRef(),
                    self.keys[index].as_CFTypeRef(),
                );
                if raw.is_null() || CFGetTypeID(raw) != CFNumber::type_id() {
                    return None;
                }
                let value = CFNumber::wrap_under_get_rule(raw.cast()).to_i64()?;
                u64::try_from(value).ok()
            }
        };
        let percent = |index| number(index).filter(|v| *v <= 100).map(|v| v as f64);
        sample.busy_pct = percent(0);
        sample.renderer_pct = percent(1);
        sample.tiler_pct = percent(2);
        sample.driver_allocated_bytes = number(3);
        sample.driver_in_use_bytes = number(4);
    }
}

/// Platform DVFS records are little-endian pairs (frequency, voltage).
/// Keep the GPU's leading OFF entry: the state names index this table directly.
pub(super) fn tables() -> [Vec<f64>; 3] {
    // SAFETY: IOKit takes a const path despite the binding's mutable pointer.
    let port =
        unsafe { IORegistryEntryFromPath(0, c"IODeviceTree:/arm-io/pmgr".as_ptr().cast_mut()) };
    if port == 0 {
        return Default::default();
    }
    let pmgr = Entry(port);
    [
        "voltage-states1-sram",
        "voltage-states5-sram",
        "voltage-states9",
    ]
    .map(|key| {
        let data = pmgr
            .property(&CFString::new(key))
            .and_then(CFType::downcast_into::<CFData>);
        data.and_then(|d| frequencies(d.bytes(), key == "voltage-states9"))
            .unwrap_or_default()
    })
}

fn frequencies(bytes: &[u8], gpu: bool) -> Option<Vec<f64>> {
    let (records, tail) = bytes.as_chunks::<8>();
    if !tail.is_empty() || records.len() <= usize::from(gpu) {
        return None;
    }
    let raw = |record: &[u8; 8]| u32::from_le_bytes([record[0], record[1], record[2], record[3]]);
    // Apple reports CPU clocks in Hz on older chips and kHz on M5.
    let scale = match raw(records.last()?) {
        100_000_000.. => 1e6,
        100_000..=10_000_000 if !gpu => 1e3,
        _ => return None,
    };
    let mut result = Vec::with_capacity(records.len());
    for (index, record) in records.iter().enumerate() {
        let mhz = f64::from(raw(record)) / scale;
        if gpu && index == 0 {
            if mhz != 0. {
                return None;
            }
        } else if !(100.0..=10_000.0).contains(&mhz)
            || result.last().is_some_and(|prev| mhz <= *prev)
        {
            return None;
        }
        result.push(mhz);
    }
    Some(result)
}
