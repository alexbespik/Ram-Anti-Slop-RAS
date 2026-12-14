use crate::Memory;

/// Practical availability: what a new allocation can obtain without swap.
///
/// XNU's jetsam configuration defines available pages as free + pageable
/// external (file-backed) pages (`VM_CHECK_MEMORYSTATUS`, osfmk/vm/vm_page.h).
/// RAS uses the same reclaimable set plus unwired volatile purgeable pages,
/// which the kernel discards instead of compressing. Anonymous memory is never
/// counted as available; compression is reported separately as an estimate.
#[derive(Debug, Clone, Copy)]
pub struct Budget {
    pub reserve: u64,
    /// Mach free, including speculative read-ahead (counted once).
    pub free: u64,
    /// File-backed pages excluding speculative: dropped if clean, written
    /// back to their own files if dirty. Never swapped.
    pub file_cache: u64,
    /// Unwired pages of volatile purgeable objects.
    pub purgeable: u64,
    /// free + file_cache + purgeable.
    pub available: u64,
    /// free + inactive file pages + purgeable: the pages reclaimed first.
    pub cold: Option<u64>,
    /// physical − available: anonymous (non-purgeable), wired, compressor and unclassified.
    pub in_use: u64,
    /// Logical / physical compressor bytes.
    pub ratio: Option<f64>,
    /// Inactive anonymous pages that could be compressed at `ratio`.
    pub compressible_source: Option<u64>,
    /// Estimated physical gain from compressing `compressible_source`.
    pub compressible: Option<u64>,
    /// max(0, available − reserve).
    pub headroom: u64,
    /// max(0, available + compressible − reserve).
    pub stretch: Option<u64>,
    /// active + inactive + Mach free: macOS XNU's memorystatus available-page
    /// input (`AVAILABLE_NON_COMPRESSED_MEMORY`), which drives pressure levels.
    pub pressure_input: u64,
}

impl Memory {
    pub fn budget(&self, reserve: u64) -> Budget {
        let file_cache = self.file - self.speculative;
        // Purgeable pages are internal objects, disjoint from free and file-backed.
        let purgeable = self.purgeable.min(self.anonymous);
        let available = self.mach_free + file_cache + purgeable;
        let cold = self
            .inactive_file
            .map(|n| self.mach_free + n.min(file_cache) + purgeable);
        let ratio = (self.compressor > 0 && self.logical_compressed >= self.compressor)
            .then(|| self.logical_compressed as f64 / self.compressor as f64);
        // Inactive queue minus its file pages; volatile pages may sit there too.
        let compressible_source = self.inactive_file.map(|n| {
            self.inactive
                .saturating_sub(n)
                .saturating_sub(purgeable)
                .min(self.anonymous - purgeable)
        });
        let compressible = compressible_source
            .zip(ratio)
            .map(|(n, r)| (n as f64 * (1. - 1. / r)) as u64);
        Budget {
            reserve,
            free: self.mach_free,
            file_cache,
            purgeable,
            available,
            cold,
            in_use: self.physical.saturating_sub(available),
            ratio,
            compressible_source,
            compressible,
            headroom: available.saturating_sub(reserve),
            stretch: compressible.map(|c| (available + c).saturating_sub(reserve)),
            pressure_input: self.active + self.inactive + self.mach_free,
        }
    }
}
