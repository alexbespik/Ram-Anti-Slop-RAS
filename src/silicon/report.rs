//! Private libIOReport. Use only channels the current user can enumerate;
//! never construct unadvertised IDs or treat a missing counter as idle.
use super::{Sample, registry};
use core_foundation::{
    base::{CFType, TCFType},
    string::CFString,
};
use core_foundation_sys::{
    array::{
        CFArrayAppendValue, CFArrayCreateMutable, CFArrayGetCount, CFArrayGetTypeID,
        CFArrayGetValueAtIndex, kCFTypeArrayCallBacks,
    },
    base::{CFGetTypeID, CFTypeRef},
    dictionary::{
        CFDictionaryCreateMutableCopy, CFDictionaryGetTypeID, CFDictionaryGetValue,
        CFDictionaryRef as Dict, CFDictionarySetValue, CFMutableDictionaryRef as Mutable,
    },
    string::{CFStringGetCString, CFStringRef as Str, kCFStringEncodingUTF8},
};
use std::{
    ffi::{CStr, c_void},
    mem,
    ptr::{null, null_mut},
    time::Instant,
};

struct Library(*mut c_void);

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: a successful dlopen owns one reference.
        unsafe { libc::dlclose(self.0) };
    }
}

macro_rules! bindings {
    ($($field:ident: $name:ident($($arg:ty),*) -> $ret:ty;)+) => {
        struct Api {
            $($field: unsafe extern "C" fn($($arg),*) -> $ret,)+
            _library: Library,
        }
        impl Api {
            fn load() -> Option<Self> {
                // SAFETY: fixed Apple system path and matching C signatures.
                // No pointers escape the lifetime of this dlopen reference.
                unsafe {
                    let handle = libc::dlopen(c"/usr/lib/libIOReport.dylib".as_ptr(), libc::RTLD_LOCAL | libc::RTLD_NOW);
                    if handle.is_null() {return None;}
                    let library = Library(handle);
                    $(let $field = libc::dlsym(handle, concat!(stringify!($name), "\0").as_ptr().cast());
                    if $field.is_null() {return None;})+
                    Some(Self {
                        $($field: mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> $ret>($field),)+
                        _library: library,
                    })
                }
            }
        }
    };
}

bindings! {
    discover: IOReportCopyAllChannels(u64,u64) -> Dict;
    subscribe: IOReportCreateSubscription(CFTypeRef, Mutable, *mut Mutable, u64, CFTypeRef) -> CFTypeRef;
    sample: IOReportCreateSamples(CFTypeRef, Mutable, CFTypeRef) -> Dict;
    delta: IOReportCreateSamplesDelta(Dict, Dict, CFTypeRef) -> Dict;
    group: IOReportChannelGetGroup(Dict) -> Str;
    subgroup: IOReportChannelGetSubGroup(Dict) -> Str;
    name: IOReportChannelGetChannelName(Dict) -> Str;
    unit: IOReportChannelGetUnitLabel(Dict) -> Str;
    format: IOReportChannelGetFormat(Dict) -> i32;
    energy: IOReportSimpleGetIntegerValue(Dict, i32) -> i64;
    count: IOReportStateGetCount(Dict) -> i32;
    state: IOReportStateGetNameForIndex(Dict, i32) -> Str;
    ticks: IOReportStateGetResidency(Dict, i32) -> i64;
}

// SAFETY: pass only a nullable +1 CF object returned by Copy or Create.
unsafe fn owned(raw: CFTypeRef) -> Option<CFType> {
    (!raw.is_null()).then(|| unsafe { CFType::wrap_under_create_rule(raw) })
}

// SAFETY: the borrowed string must remain valid through conversion. All
// labels of interest fit here; unknown or longer strings do not match.
unsafe fn label(raw: Str, buf: &mut [u8; 64]) -> &str {
    if raw.is_null()
        || unsafe {
            CFStringGetCString(
                raw,
                buf.as_mut_ptr().cast(),
                buf.len() as _,
                kCFStringEncodingUTF8,
            )
        } == 0
    {
        return "";
    }
    CStr::from_bytes_until_nul(buf)
        .ok()
        .and_then(|s| s.to_str().ok())
        .unwrap_or("")
}

fn channels<'a>(
    source: &'a CFType,
    key: &CFString,
) -> Option<impl Iterator<Item = Dict> + use<'a>> {
    // SAFETY: check container types and bound each lookup by the array size.
    // Returned channel dictionaries are borrowed from source.
    unsafe {
        if CFGetTypeID(source.as_CFTypeRef()) != CFDictionaryGetTypeID() {
            return None;
        }
        let array = CFDictionaryGetValue(source.as_CFTypeRef().cast(), key.as_CFTypeRef());
        if array.is_null() || CFGetTypeID(array) != CFArrayGetTypeID() {
            return None;
        }
        Some((0..CFArrayGetCount(array.cast())).filter_map(move |i| {
            let item = CFArrayGetValueAtIndex(array.cast(), i);
            (!item.is_null() && CFGetTypeID(item) == CFDictionaryGetTypeID()).then_some(item.cast())
        }))
    }
}

#[derive(Clone, Copy)]
enum Metric {
    Ecpu,
    Pcpu,
    GpuClock,
    CpuPower,
    GpuPower,
    AnePower,
}

impl Api {
    fn identify(&self, channel: Dict, legacy: bool) -> Option<Metric> {
        // SAFETY: channel is a live IOReport channel dictionary. Names and
        // group strings are borrowed; don't rely on subscription order.
        unsafe {
            let mut buf = [0; 64];
            match label((self.group)(channel), &mut [0; 64]) {
                "Energy Model" if (self.format)(channel) == 1 => {
                    match label((self.name)(channel), &mut buf) {
                        "CPU Energy" if legacy => Some(Metric::CpuPower),
                        "GPU Energy" => Some(Metric::GpuPower),
                        "ANE" if legacy => Some(Metric::AnePower),
                        _ => None,
                    }
                }
                "CPU Stats"
                    if (self.format)(channel) == 2
                        && label((self.subgroup)(channel), &mut buf)
                            == "CPU Complex Performance States" =>
                {
                    match label((self.name)(channel), &mut buf) {
                        "ECPU" => Some(Metric::Ecpu),
                        "PCPU" => Some(Metric::Pcpu),
                        _ => None,
                    }
                }
                "GPU Stats"
                    if (self.format)(channel) == 2
                        && label((self.subgroup)(channel), &mut buf)
                            == "GPU Performance States"
                        && label((self.name)(channel), &mut [0; 64]) == "GPUPH" =>
                {
                    Some(Metric::GpuClock)
                }
                _ => None,
            }
        }
    }

    fn request(&self, key: &CFString, legacy: bool) -> Option<CFType> {
        // SAFETY: filter once before subscribing. Mutable copy and array
        // retain their contents; the full catalogue dies before sampling.
        unsafe {
            let all = owned((self.discover)(0, 0).cast())?;
            let mut slots = [None; 6];
            let mut seen = [false; 6];
            for channel in channels(&all, key)? {
                if let Some(metric) = self.identify(channel, legacy) {
                    let index = metric as usize;
                    slots[index] = (!seen[index]).then_some(channel);
                    seen[index] = true;
                }
            }
            if slots.iter().all(Option::is_none) {
                return None;
            }
            let selected = CFArrayCreateMutable(null(), 0, &kCFTypeArrayCallBacks);
            let _array = owned(selected.cast())?;
            for channel in slots.into_iter().flatten() {
                CFArrayAppendValue(selected, channel.cast());
            }
            let request = CFDictionaryCreateMutableCopy(null(), 0, all.as_CFTypeRef().cast());
            let result = owned(request.cast())?;
            CFDictionarySetValue(request, key.as_CFTypeRef(), selected.cast());
            Some(result)
        }
    }

    fn watts(&self, channel: Dict, seconds: f64) -> Option<f64> {
        // SAFETY: the channel has scalar format; reject counter resets and
        // negative IOReport invalid-value sentinels before conversion.
        unsafe {
            let scale = match label((self.unit)(channel), &mut [0; 64]).trim() {
                "J" => 1.,
                "mJ" => 1e-3,
                "uJ" | "µJ" => 1e-6,
                "nJ" => 1e-9,
                _ => return None,
            };
            let amount = u64::try_from((self.energy)(channel, 0)).ok()?;
            Some(amount as f64 * scale / seconds)
        }
    }

    fn clocks(&self, channel: Dict, table: &[f64], gpu: bool) -> Option<Residency> {
        // SAFETY: state-format dictionary and indices bounded by its count.
        unsafe {
            let mut residency = Residency::default();
            let mut buf = [0; 64];
            for i in 0..(self.count)(channel) {
                let ticks = u64::try_from((self.ticks)(channel, i)).ok()?;
                if ticks == 0 {
                    continue;
                }
                let state = label((self.state)(channel, i), &mut buf);
                residency.add(state, ticks, table, gpu)?;
            }
            (residency.total > 0).then_some(residency)
        }
    }
}

#[derive(Default)]
struct Residency {
    total: u64,
    active: u64,
    weighted: f64,
}

impl Residency {
    fn add(&mut self, name: &str, ticks: u64, table: &[f64], gpu: bool) -> Option<()> {
        self.total = self.total.checked_add(ticks)?;
        if matches!(name, "IDLE" | "DOWN" | "OFF") {
            return Some(());
        }
        // M5 GPUPH includes unused P14/P15 after the last DVFS entry.
        // Never clamp an occupied but unmapped state to the highest clock.
        let index = if gpu {
            name.strip_prefix('P')?.parse::<usize>().ok()?
        } else {
            let (voltage, perf) = name.strip_prefix('V')?.split_once('P')?;
            let index = voltage.parse::<usize>().ok()?;
            if index.checked_add(perf.parse::<usize>().ok()?)? != table.len().checked_sub(1)? {
                return None;
            }
            index
        };
        let clock = *table.get(index)?;
        if clock == 0. {
            return None;
        }
        self.active += ticks;
        self.weighted += clock * ticks as f64;
        Some(())
    }

    fn mhz(&self) -> Option<f64> {
        (self.active > 0).then(|| self.weighted / self.active as f64)
    }
}

pub(super) struct Reports {
    previous: Option<(CFType, Instant)>,
    subscription: CFType,
    subscribed: CFType,
    key: CFString,
    tables: [Vec<f64>; 3],
    legacy: bool,
    // Keep the library loaded until all objects above have been released.
    api: Api,
}

impl Reports {
    pub(super) fn open() -> Option<Self> {
        let api = Api::load()?;
        let key = CFString::new("IOReportChannels");
        let legacy = !objc2::available!(macos = 27.0);
        let request = api.request(&key, legacy)?;
        let mut accepted = null_mut();
        // SAFETY: IOReport owns no caller buffers after the call. Both
        // returned objects use the Create rule, including the out parameter.
        let (subscription, subscribed) = unsafe {
            let raw = (api.subscribe)(
                null(),
                request.as_CFTypeRef().cast_mut().cast(),
                &mut accepted,
                0,
                null(),
            );
            (owned(raw), owned(accepted.cast()))
        };
        Some(Self {
            previous: None,
            subscription: subscription?,
            subscribed: subscribed?,
            key,
            tables: registry::tables(),
            legacy,
            api,
        })
    }

    pub(super) fn read(&mut self, sample: &mut Sample) {
        // SAFETY: sample only the channels accepted by this subscription.
        // Keep both snapshots alive while IOReport computes their delta.
        let current = unsafe {
            owned(
                (self.api.sample)(
                    self.subscription.as_CFTypeRef(),
                    self.subscribed.as_CFTypeRef().cast_mut().cast(),
                    null(),
                )
                .cast(),
            )
        };
        let now = Instant::now();
        let previous = mem::replace(&mut self.previous, current.map(|raw| (raw, now)));
        let (Some((before, then)), Some((after, _))) = (previous, self.previous.as_ref()) else {
            return;
        };
        let seconds = now.duration_since(then).as_secs_f64();
        if seconds == 0. {
            return;
        }
        let Some(delta) = (unsafe {
            owned(
                (self.api.delta)(
                    before.as_CFTypeRef().cast(),
                    after.as_CFTypeRef().cast(),
                    null(),
                )
                .cast(),
            )
        }) else {
            return;
        };
        let Some(items) = channels(&delta, &self.key) else {
            return;
        };
        sample.interval_s = Some(seconds);
        for item in items {
            let Some(metric) = self.api.identify(item, self.legacy) else {
                continue;
            };
            match metric {
                Metric::CpuPower => sample.cpu_w = self.api.watts(item, seconds),
                Metric::GpuPower => sample.gpu_w = self.api.watts(item, seconds),
                Metric::AnePower => sample.ane_w = self.api.watts(item, seconds),
                Metric::Ecpu | Metric::Pcpu | Metric::GpuClock => {
                    let Some(state) = self.api.clocks(
                        item,
                        &self.tables[metric as usize],
                        matches!(metric, Metric::GpuClock),
                    ) else {
                        continue;
                    };
                    match metric {
                        Metric::Ecpu => sample.ecpu_mhz = state.mhz(),
                        Metric::Pcpu => sample.pcpu_mhz = state.mhz(),
                        _ => {
                            sample.gpu_mhz = state.mhz();
                            sample.gpu_active_pct =
                                Some(100. * state.active as f64 / state.total as f64);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Residency;

    #[test]
    fn powered_off_time_does_not_dilute_clock() {
        let mut r = Residency::default();
        let table = [0., 400., 800.];
        r.add("OFF", 10, &table, true).unwrap();
        assert_eq!(r.mhz(), None);
        r.add("P1", 3, &table, true).unwrap();
        r.add("P2", 1, &table, true).unwrap();
        assert_eq!(r.mhz(), Some(500.));
        assert_eq!(r.add("P3", 1, &table, true), None);
    }

    #[test]
    fn mismatched_cpu_table_is_not_a_clock() {
        let mut r = Residency::default();
        let table = [1000., 2000.];
        r.add("V0P1", 1, &table, false).unwrap();
        assert_eq!(r.mhz(), Some(1000.));
        assert_eq!(r.add("V0P7", 1, &table, false), None);
    }
}
