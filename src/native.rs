use crate::{Activity, Collector, Observation, Pages, Swap};
use mach2::{
    host_info::HOST_VM_INFO64_COUNT, mach_host::host_statistics64, mach_init::mach_host_self,
    mach_port::mach_port_deallocate, port::mach_port_t, traps::mach_task_self,
    vm_statistics::vm_statistics64 as Vm,
};
use std::{ffi::CStr, mem::offset_of, ptr};

pub struct Darwin {
    host: mach_port_t,
    physical: u64,
    page_size: u64,
}

// SAFETY: T must be the integer-only ABI type for this key. No write buffer is supplied.
unsafe fn sysctl<T>(key: &CStr) -> Option<T> {
    let mut value = std::mem::MaybeUninit::<T>::zeroed();
    let mut size = size_of::<T>();
    let result = unsafe {
        libc::sysctlbyname(
            key.as_ptr(),
            value.as_mut_ptr().cast(),
            &mut size,
            ptr::null_mut(),
            0,
        )
    };
    if result == 0 && size == size_of::<T>() {
        Some(unsafe { value.assume_init() })
    } else {
        None
    }
}

impl Darwin {
    pub fn new() -> Result<Self, &'static str> {
        // SAFETY: both named sysctls are CTLTYPE_QUAD, unlike numeric HW_PAGESIZE.
        let physical = unsafe { sysctl::<u64>(c"hw.memsize") }.ok_or("hw.memsize unavailable")?;
        let page_size =
            unsafe { sysctl::<u64>(c"hw.pagesize") }.ok_or("hw.pagesize unavailable")?;
        // SAFETY: libSystem is initialized; retain one host send right until drop.
        let host = unsafe { mach_host_self() };
        Ok(Self {
            host,
            physical,
            page_size,
        })
    }
}

impl Drop for Darwin {
    fn drop(&mut self) {
        // SAFETY: this object owns the right, not the cached task port.
        unsafe { mach_port_deallocate(mach_task_self(), self.host) };
    }
}

fn decode(vm: &Vm, words: u32) -> Result<Pages, &'static str> {
    let bytes = words as usize * size_of::<i32>();
    // swapped_count is the first field after the required revision 1 prefix.
    if bytes < offset_of!(Vm, swapped_count) {
        return Err("short HOST_VM_INFO64 response: missing backing or compression counters");
    }
    let has_inactive_file = bytes >= offset_of!(Vm, inactive_external_count) + size_of::<u64>();
    Ok(Pages {
        free: vm.free_count.into(),
        speculative: vm.speculative_count.into(),
        anonymous: vm.internal_page_count.into(),
        file: vm.external_page_count.into(),
        wired: vm.wire_count.into(),
        compressor: vm.compressor_page_count.into(),
        logical_compressed: vm.total_uncompressed_pages_in_compressor,
        active: vm.active_count.into(),
        inactive: vm.inactive_count.into(),
        purgeable: vm.purgeable_count.into(),
        inactive_file: has_inactive_file.then_some(vm.inactive_external_count),
    })
}

fn pressure(level: Option<i32>) -> Option<&'static str> {
    match level {
        Some(1) => Some("normal"),
        Some(2) => Some("warning"),
        Some(4) => Some("critical"),
        _ => None,
    }
}

impl Collector for Darwin {
    fn observe(&mut self) -> Result<Observation, &'static str> {
        let mut vm = Vm::default();
        let mut words = HOST_VM_INFO64_COUNT;
        // SAFETY: count is in integer_t words and matches the binding's full VM buffer.
        let result = unsafe {
            host_statistics64(
                self.host,
                libc::HOST_VM_INFO64,
                (&raw mut vm).cast(),
                &mut words,
            )
        };
        if result != 0 {
            return Err("host_statistics64(HOST_VM_INFO64) unavailable");
        }
        let pages = decode(&vm, words)?;
        // SAFETY: read exactly xsw_usage and the optional dispatch pressure int.
        let swap = unsafe { sysctl::<libc::xsw_usage>(c"vm.swapusage") }.map(|s| Swap {
            used: s.xsu_used,
            available: s.xsu_avail,
            total: s.xsu_total,
        });
        let level = unsafe { sysctl::<i32>(c"kern.memorystatus_vm_pressure_level") };
        Ok(Observation {
            physical: self.physical,
            page_size: self.page_size,
            pages,
            swap,
            pressure: pressure(level),
            activity: Activity {
                pageins: vm.pageins,
                pageouts: vm.pageouts,
                swapins: vm.swapins,
                swapouts: vm.swapouts,
                compressions: vm.compressions,
                decompressions: vm.decompressions,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_replies_never_report_unfilled_fields_as_zero() {
        let vm = Vm::default();
        let rev1 = (offset_of!(Vm, swapped_count) / 4) as u32;
        assert!(decode(&vm, rev1 - 1).is_err());
        assert_eq!(decode(&vm, rev1).unwrap().inactive_file, None);
        assert_eq!(
            decode(&vm, HOST_VM_INFO64_COUNT).unwrap().inactive_file,
            Some(0)
        );
    }

    #[test]
    fn unknown_pressure_is_not_normal() {
        assert_eq!(pressure(None), None);
        assert_eq!(pressure(Some(0)), None);
        assert_eq!(pressure(Some(3)), None);
        assert_eq!(pressure(Some(1)), Some("normal"));
        assert_eq!(pressure(Some(2)), Some("warning"));
        assert_eq!(pressure(Some(4)), Some("critical"));
    }
}
