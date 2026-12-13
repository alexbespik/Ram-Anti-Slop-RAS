//! IOAccelerator's unregistered children aren't discoverable via service matching.
//! Attribute only intervals bracketed by two reads of the same queues.
use super::{Accelerator, Entry};
use core_foundation::{
    array::CFArray,
    base::{CFType, TCFType},
    dictionary::CFDictionary,
    number::CFNumber,
    string::CFString,
};
use io_kit_sys::{
    IOIteratorIsValid, IOIteratorNext, IORegistryEntryGetChildIterator,
    IORegistryEntryGetRegistryEntryID,
};
use serde::Serialize;
use std::{
    collections::{BTreeMap, HashMap},
    time::Instant,
};

#[derive(Serialize)]
pub struct Client {
    pub name: String,
    pub gpu_ms_per_s: f64,
}

#[derive(Serialize)]
pub struct Activity {
    pub interval_s: f64,
    pub by_pid: BTreeMap<i32, Client>,
}

struct Counters {
    pid: i32,
    queues: Vec<u64>,
}
impl Counters {
    fn delta(&self, old: &Self) -> Option<u64> {
        if self.pid != old.pid || self.queues.len() != old.queues.len() {
            return None;
        }
        self.queues
            .iter()
            .zip(&old.queues)
            .try_fold(0u64, |total, (a, b)| total.checked_add(a.checked_sub(*b)?))
    }
}

type Clients = HashMap<u64, Counters>;
#[derive(Default)]
pub(crate) struct History(Option<(Instant, Clients)>);

fn queues(value: CFType, key: &CFString) -> Option<Vec<u64>> {
    let array = value.downcast_into::<CFArray>()?;
    if array.is_empty() {
        return None;
    }
    array
        .iter()
        .map(|item| {
            // SAFETY: IORegistry arrays and dictionaries retain CF property list
            // values. Check every container and number's dynamic type.
            let dict =
                unsafe { CFType::wrap_under_get_rule(*item) }.downcast_into::<CFDictionary>()?;
            let raw = *dict.find(key.as_CFTypeRef())?;
            let n = unsafe { CFType::wrap_under_get_rule(raw) }.downcast_into::<CFNumber>()?;
            n.to_i64()?.try_into().ok()
        })
        .collect()
}

impl History {
    pub(crate) fn read(&mut self, gpu: &Accelerator) -> Option<Activity> {
        let previous = self.0.take();
        let now = Instant::now();
        let mut iter = 0;
        // SAFETY: live accelerator service, static NUL-terminated plane, owned iterator.
        if unsafe {
            IORegistryEntryGetChildIterator(gpu.service.0, c"IOService".as_ptr(), &mut iter)
        } != 0
            || iter == 0
        {
            return None;
        }
        let iter = Entry(iter);
        let dt = previous
            .as_ref()
            .map(|(then, _)| now.duration_since(*then).as_secs_f64())
            .filter(|s| *s > 0.);
        let [usage, time, creator] = ["AppUsage", "accumulatedGPUTime", "IOUserClientCreator"]
            .map(CFString::from_static_string);
        let mut next = Clients::new();
        let mut by_pid = BTreeMap::new();
        loop {
            // SAFETY: iter owns the traversal; each nonzero child is +1.
            let child = unsafe { IOIteratorNext(iter.0) };
            if child == 0 {
                break;
            }
            let child = Entry(child);
            let Some(queues) = child.property(&usage).and_then(|v| queues(v, &time)) else {
                continue;
            };
            let Some(owner) = child
                .property(&creator)
                .and_then(CFType::downcast_into::<CFString>)
            else {
                continue;
            };
            let text = owner.to_string();
            let Some((pid, name)) = text.strip_prefix("pid ").and_then(|s| s.split_once(", "))
            else {
                continue;
            };
            let Ok(pid) = pid.parse::<i32>() else {
                continue;
            };
            let mut id = 0;
            // SAFETY: one writable u64, registry entry alive until end of loop.
            if unsafe { IORegistryEntryGetRegistryEntryID(child.0, &mut id) } != 0 {
                continue;
            }
            let current = Counters { pid, queues };
            if let Some(seconds) = dt
                && let Some((_, old)) = &previous
                && let Some(delta) = old.get(&id).and_then(|c| current.delta(c))
            {
                let row = by_pid.entry(pid).or_insert_with(|| Client {
                    name: crate::process::safe_name(name.as_bytes()),
                    gpu_ms_per_s: 0.,
                });
                row.gpu_ms_per_s += delta as f64 / 1e6 / seconds;
            }
            next.insert(id, current);
        }
        // SAFETY: reject incomplete registry walks when clients change mid-read.
        if unsafe { IOIteratorIsValid(iter.0) } == 0 || next.is_empty() {
            return None;
        }
        self.0 = Some((now, next));
        Some(Activity {
            interval_s: dt?,
            by_pid,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn queue_reset_is_not_masked_by_another_busy_queue() {
        let old = Counters {
            pid: 1,
            queues: vec![10, 20],
        };
        let mut current = Counters {
            pid: 1,
            queues: vec![30, 15],
        };
        assert_eq!(current.delta(&old), None);
        current.queues[1] = 25;
        assert_eq!(current.delta(&old), Some(25));
        current.queues.pop();
        assert_eq!(current.delta(&old), None);
    }
}
