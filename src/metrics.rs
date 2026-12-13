use crate::Frame;

#[derive(Debug, Clone, Copy, serde::Serialize)]
#[serde(untagged)]
pub enum Reading {
    Bytes(i128),
    Level(&'static str),
    Rate(f64),
}

#[derive(serde::Serialize)]
pub struct Metric {
    #[serde(skip)]
    pub key: &'static str,
    pub value: Option<Reading>,
    pub timestamp_ms: u64,
    pub unit: &'static str,
    pub scope: &'static str,
    pub source: &'static str,
    pub access: &'static str,
    pub quality: &'static str,
    pub method: &'static str,
    pub limitations: &'static str,
}

impl Frame {
    /// The human summary can use typed fields without constructing the catalog.
    pub fn metrics(&self) -> impl Iterator<Item = Metric> {
        use Reading::*;
        let m = &self.memory;
        let b = &self.budget;
        let r = &self.rates;
        let metric =
            |key, value: Option<Reading>, unit, source, quality, method, limitations| Metric {
                key,
                value,
                timestamp_ms: self.timestamp_ms,
                unit,
                source,
                quality: if value.is_some() {
                    quality
                } else {
                    "unavailable"
                },
                scope: "host",
                access: "public",
                method,
                limitations,
            };
        let bytes = |n: u64| Some(Bytes(n.into()));
        let vm = |key, n: Option<u64>, field, limitations| {
            metric(
                key,
                n.and_then(bytes),
                "bytes",
                field,
                "measured",
                "HOST_VM_INFO64 pages × page_size",
                limitations,
            )
        };
        let derived = |key, n: i128, method, limitations| {
            metric(
                key,
                Some(Bytes(n)),
                "bytes",
                "Darwin VM + hw.memsize",
                "derived",
                method,
                limitations,
            )
        };
        let estimate = |key, n: Option<u64>, method, limitations| Metric {
            scope: "host allocation scenario",
            ..metric(
                key,
                n.and_then(bytes),
                "bytes",
                "Darwin VM + RAS policy",
                "estimated",
                method,
                limitations,
            )
        };
        let swap = |key, n: Option<u64>, field| {
            metric(
                key,
                n.and_then(bytes),
                "bytes",
                "vm.swapusage",
                "measured",
                field,
                "Disk swap, not RAM. Capacity may change; unavailable if sysctl fails.",
            )
        };
        let rate = |key, value: Option<f64>, field| {
            metric(
                key,
                value.map(Rate),
                "pages/s",
                field,
                "derived",
                "Δ HOST_VM_INFO64 count / monotonic seconds",
                "Not disk bytes. Requires two samples, positive time and no counter reset; XNU may cache reads.",
            )
        };
        [
            metric("physical", bytes(m.physical), "bytes", "hw.memsize", "measured", "sysctl at startup", "Installed RAM, not available capacity."),
            metric("page_size", bytes(m.page_size), "bytes", "hw.pagesize", "measured", "sysctl at startup", "Host VM page size, not filesystem block size."),
            vm("mach_free", Some(m.mach_free), "free_count", "Includes speculative pages."),
            vm("speculative", Some(m.speculative), "speculative_count", "Also counted as file-backed and Mach free."),
            vm("anonymous", Some(m.anonymous), "internal_page_count", "Pageable, not process RSS or footprint."),
            vm("file_backed", Some(m.file), "external_page_count", "May be active, dirty or shared; includes speculative."),
            vm("wired", Some(m.wired), "wire_count", "Kernel-adjusted wired bucket, not exclusively apps."),
            vm("compressor", Some(m.compressor), "compressor_page_count", "Physical storage, not logical data size."),
            vm("logical_compressed", Some(m.logical_compressed), "total_uncompressed_pages_in_compressor", "Logical contents; not resident bytes."),
            vm("active", Some(m.active), "active_count", "Queue overlaps backing categories."),
            vm("inactive", Some(m.inactive), "inactive_count", "Includes anonymous pages; not all recoverable."),
            vm("inactive_file", m.inactive_file, "inactive_external_count", "Requires a newer VM reply. Not necessarily clean."),
            vm("purgeable", Some(m.purgeable), "purgeable_count", "Overlaps other categories; never extra credit."),
            derived("strictly_free", m.strictly_free.into(), "mach_free − speculative", "Point in time, not reserved."),
            derived("occupied", m.occupied.into(), "physical − strictly_free", "Includes caches and unclassified pages."),
            derived("non_file", (m.occupied - m.file).into(), "occupied − file_backed", "Not a minimum working set."),
            derived("pageable", m.pageable.into(), "anonymous + file_backed", "Do not add queue counts."),
            derived("residual", m.residual, "occupied − pageable − wired − compressor", "Signed; skew or overlap can make this negative."),
            Metric { access: "private", ..metric("pressure", self.pressure.map(Level), "level", "kern.memorystatus_vm_pressure_level", "measured", "Read dispatch pressure level", "Optional health hint, not capacity. Unknown codes unavailable.") },
            swap("swap_used", self.swap.map(|s| s.used), "xsu_used"),
            swap("swap_available", self.swap.map(|s| s.available), "xsu_avail"),
            swap("swap_total", self.swap.map(|s| s.total), "xsu_total"),
            Metric { scope: "policy", access: "local", ..metric("reserve", bytes(b.reserve), "bytes", "--reserve or default", "derived", "GiB × 2^30, rounded up", "Planning margin only; no OS reservation.") },
            metric("candidates", b.candidates.and_then(bytes), "bytes", "Darwin VM", "derived", "min(inactive_file, inactive, file_backed − speculative)", "Not necessarily clean or disposable."),
            Metric { access: "private", ..metric("observed_displacement", b.observed.and_then(bytes), "bytes", "Darwin VM + pressure", "derived", "Max over up to 60 prior samples of min(non-file growth, non-speculative file decline), floored at zero", "Consecutive normal readings without compression or swap-out increments. Correlation, not proof of eviction or latency.") },
            Metric { access: "private", ..estimate("reclaimable", Some(b.reclaimable), "speculative + min(candidates, observed_displacement); speculative only if either missing", "Replay scenario, not a clean-page count or evidence of future responsiveness.") },
            estimate("strict", Some(b.strict), "max(0, strictly_free − reserve)", "No eviction, not guaranteed."),
            Metric { access: "private", ..estimate("pageable_budget", Some(b.pageable), "max(0, strictly_free + reclaimable − reserve)", "CPU pageable scenario only; not a GPU or wired allocation limit.") },
            rate("pageins", r.pageins, "pageins"), rate("pageouts", r.pageouts, "pageouts"),
            rate("swapins", r.swapins, "swapins"), rate("swapouts", r.swapouts, "swapouts"),
            rate("compressions", r.compressions, "compressions"), rate("decompressions", r.decompressions, "decompressions"),
        ].into_iter()
    }
}
