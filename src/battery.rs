use core_foundation::{
    base::{CFType, TCFType},
    boolean::CFBoolean,
    dictionary::CFDictionary,
    number::CFNumber,
    string::CFString,
};
use core_foundation_sys::array::{CFArrayGetCount, CFArrayGetValueAtIndex};
use io_kit_sys::{
    IOObjectRelease, IORegistryEntryCreateCFProperties, IOServiceGetMatchingService,
    IOServiceMatching,
    ps::power_sources::{
        IOPSCopyPowerSourcesInfo, IOPSCopyPowerSourcesList, IOPSGetPowerSourceDescription,
    },
};
use serde::Serialize;
use std::ptr;

pub const GUIDE: &str = "Internal battery only. Public IOKit Power Sources: percent = 100 × Current Capacity / Max Capacity; measured charging, fully_charged and external_connected state, OS health condition if published. Supplemented with public IORegistry reads of private AppleSmartBattery properties (also charge/state fallback): measured cycles, voltage_v = Voltage mV / 1000, current_a = signed Amperage mA / 1000; power_w = V × A, positive into pack, negative discharging, not adapter or system power. Registry update_unix_s and full_update_unix_s are driver UpdateTime and FullPathUpdated, not guaranteed per-field refresh times. Health_percent is an estimate = 100 × nominal_capacity_mah / design_capacity_mah using matching NominalChargeCapacity and DesignCapacity from BatteryData or the top level. Not Apple's smoothed Maximum Capacity; can exceed 100%. Temperature_c: private SMC TB0T when provided by sensors, otherwise public Power Sources Temperature (°C). Fields may refresh asynchronously; missing or unsupported properties are unavailable.";

#[derive(Default, Serialize)]
pub struct Sample {
    pub percent: Option<f64>,
    pub charging: Option<bool>,
    pub fully_charged: Option<bool>,
    pub external_connected: Option<bool>,
    pub cycles: Option<u64>,
    pub health_condition: Option<String>,
    pub health_percent: Option<f64>,
    pub nominal_capacity_mah: Option<u64>,
    pub design_capacity_mah: Option<u64>,
    pub temperature_c: Option<f64>,
    pub voltage_v: Option<f64>,
    pub current_a: Option<f64>,
    pub power_w: Option<f64>,
    pub update_unix_s: Option<u64>,
    pub full_update_unix_s: Option<u64>,
}

#[derive(Default)]
pub struct Collector;

struct Properties(CFDictionary);

impl Properties {
    fn value(&self, name: &'static str) -> Option<CFType> {
        let key = CFString::from_static_string(name);
        let value = *self.0.find(key.as_CFTypeRef())?;
        // SAFETY: both IOKit property lists and Power Sources descriptions
        // contain retained CF objects. Check their runtime types before use.
        Some(unsafe { CFType::wrap_under_get_rule(value) })
    }

    fn integer(&self, name: &'static str) -> Option<i64> {
        self.value(name)?.downcast_into::<CFNumber>()?.to_i64()
    }

    fn unsigned(&self, name: &'static str) -> Option<u64> {
        self.integer(name)?.try_into().ok()
    }

    fn flag(&self, name: &'static str) -> Option<bool> {
        Some(self.value(name)?.downcast_into::<CFBoolean>()?.into())
    }

    fn text(&self, name: &'static str) -> Option<String> {
        Some(self.value(name)?.downcast_into::<CFString>()?.to_string())
    }

    fn charge(&self, current: &'static str, max: &'static str) -> Option<f64> {
        let (current, max) = (self.unsigned(current)?, self.unsigned(max)?);
        (max > 0 && current <= max).then(|| 100.0 * current as f64 / max as f64)
    }

    fn capacities(&self) -> Option<(u64, u64)> {
        let nominal = self.unsigned("NominalChargeCapacity")?;
        let design = self.unsigned("DesignCapacity")?;
        (nominal > 0 && design > 0).then_some((nominal, design))
    }
}

fn internal_source() -> Option<Properties> {
    // SAFETY: both Copy calls return owned objects. Source entries and Get
    // descriptions are borrowed from these objects; retain the selected one.
    unsafe {
        let info = IOPSCopyPowerSourcesInfo();
        if info.is_null() {
            return None;
        }
        let info = CFType::wrap_under_create_rule(info);
        let list = IOPSCopyPowerSourcesList(info.as_CFTypeRef());
        if list.is_null() {
            return None;
        }
        let _owner = CFType::wrap_under_create_rule(list.cast());
        for i in 0..CFArrayGetCount(list) {
            let entry = CFArrayGetValueAtIndex(list, i);
            let desc = IOPSGetPowerSourceDescription(info.as_CFTypeRef(), entry);
            if desc.is_null() {
                continue;
            }
            let props = Properties(CFDictionary::wrap_under_get_rule(desc));
            if props.text("Type").as_deref() == Some("InternalBattery")
                && props.flag("Is Present") != Some(false)
            {
                return Some(props);
            }
        }
    }
    None
}

fn battery_properties() -> Option<Properties> {
    // SAFETY: matching consumes the query. Release the service immediately;
    // the independent Create result owns its property snapshot.
    unsafe {
        let query = IOServiceMatching(c"AppleSmartBattery".as_ptr());
        if query.is_null() {
            return None;
        }
        let service = IOServiceGetMatchingService(0, query);
        if service == 0 {
            return None;
        }
        let mut raw = ptr::null_mut();
        let status = IORegistryEntryCreateCFProperties(service, &mut raw, ptr::null(), 0);
        IOObjectRelease(service);
        if status != 0 || raw.is_null() {
            return None;
        }
        let props = Properties(CFDictionary::wrap_under_create_rule(raw.cast()));
        (props.flag("BatteryInstalled") != Some(false)).then_some(props)
    }
}

impl Collector {
    pub fn new() -> Self {
        Self
    }

    pub fn sample(&mut self) -> Sample {
        let mut out = Sample::default();
        if let Some(ps) = internal_source() {
            out.percent = ps.charge("Current Capacity", "Max Capacity");
            out.charging = ps.flag("Is Charging");
            out.fully_charged = ps.flag("Is Charged");
            out.external_connected = match ps.text("Power Source State").as_deref() {
                Some("AC Power") => Some(true),
                Some("Battery Power") => Some(false),
                _ => None,
            };
            out.health_condition = ps
                .text("BatteryHealthCondition")
                .or_else(|| ps.text("BatteryHealth"))
                .map(|s| crate::process::safe_name(s.as_bytes()));
            out.temperature_c = ps.integer("Temperature").map(|v| v as f64);
        }
        if let Some(b) = battery_properties() {
            out.percent = out
                .percent
                .or_else(|| b.charge("CurrentCapacity", "MaxCapacity"));
            out.charging = out.charging.or_else(|| b.flag("IsCharging"));
            out.fully_charged = out.fully_charged.or_else(|| b.flag("FullyCharged"));
            out.external_connected = b.flag("ExternalConnected").or(out.external_connected);
            out.cycles = b.unsigned("CycleCount");
            out.update_unix_s = b.unsigned("UpdateTime");
            out.full_update_unix_s = b.unsigned("FullPathUpdated");
            out.voltage_v = b
                .unsigned("Voltage")
                .filter(|v| *v > 0)
                .map(|v| v as f64 / 1000.0);
            // Some drivers box negative signed mA in an unsigned 32-bit word.
            out.current_a = b
                .integer("Amperage")
                .and_then(|ma| {
                    i32::try_from(ma)
                        .ok()
                        .or_else(|| u32::try_from(ma).ok().map(|bits| bits as i32))
                })
                .map(|ma| ma as f64 / 1000.0);
            out.power_w = out.voltage_v.zip(out.current_a).map(|(v, a)| v * a);
            let nested = b
                .value("BatteryData")
                .and_then(|v| v.downcast_into::<CFDictionary>())
                .map(Properties);
            if let Some((nominal, design)) = nested
                .as_ref()
                .and_then(Properties::capacities)
                .or_else(|| b.capacities())
            {
                out.nominal_capacity_mah = Some(nominal);
                out.design_capacity_mah = Some(design);
                out.health_percent = Some(100.0 * nominal as f64 / design as f64);
            }
        }
        out
    }
}

impl Sample {
    pub fn lines(&self) -> Vec<String> {
        let state = match (self.charging, self.fully_charged, self.external_connected) {
            (Some(true), _, _) => "charging",
            (_, Some(true), _) => "full",
            (Some(false), _, Some(true)) => "plugged in, not charging",
            (_, _, Some(false)) => "on battery",
            (_, _, Some(true)) => "plugged in",
            (Some(false), _, _) => "not charging",
            _ => "n/a",
        };
        let value = |n: Option<f64>, precision: usize, unit: &str| {
            n.map_or_else(|| "n/a".into(), |v| format!("{v:.precision$}{unit}"))
        };
        let count = |n: Option<u64>| n.map_or_else(|| "n/a".into(), |v| v.to_string());
        vec![
            format!(
                "{}  {state}  {}",
                value(self.percent, 0, "%"),
                value(self.temperature_c, 1, " °C")
            ),
            format!(
                "Pack: {}  {}  {}",
                value(self.voltage_v, 3, " V"),
                value(self.current_a, 3, " A"),
                value(self.power_w, 2, " W")
            ),
            format!(
                "Health estimate: {}  Cycles: {}",
                value(self.health_percent, 1, "%"),
                count(self.cycles)
            ),
            format!(
                "Nominal / design: {} / {} mAh",
                count(self.nominal_capacity_mah),
                count(self.design_capacity_mah)
            ),
            format!(
                "OS health condition: {}",
                self.health_condition.as_deref().unwrap_or("n/a")
            ),
        ]
    }
}
