use crate::{GIB, Memory};
use serde::Serialize;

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

    /// The VM state a forecast starts from.
    pub fn pressure(&self, b: &Budget) -> Pressure {
        Pressure {
            free: b.free,
            purgeable: b.purgeable,
            file_cache: b.file_cache,
            pressure_input: b.pressure_input,
            compressor: self.compressor,
            idle: b.compressible_source.unwrap_or(0),
            ratio: b.ratio.unwrap_or(1.0),
        }
    }
}

/// XNU's macOS compressor thresholds (osfmk/vm/vm_compressor_xnu.h, vm_compressor.c
/// for more than 3 GiB of RAM, vm_pageout.c), in terms of
/// ANC = AVAILABLE_NON_COMPRESSED_MEMORY (active + inactive + free) and
/// C = compressor pages: pressure warning when ANC < C (minor-compaction divisor 20),
/// swap when ANC < 0.4 × (ANC + C) (major-compaction divisor 25). Both matched the
/// 2026-12-14 edge tests to the sample (VALIDATION.md).
const SWAP_SHARE: f64 = 0.4;
/// vm_page_filecache_min = ANC × 10 / 27 (macOS divisor): below it the pageout
/// daemon may compress anonymous pages instead of evicting cache.
const FILECACHE_MIN_SHARE: f64 = 10.0 / 27.0;
/// File cache the kernel still held when it started compressing and swapping in the
/// edge tests (2.0–2.3 GiB; in-use executables and the dyld shared cache).
const FILE_FLOOR: f64 = 2.0 * GIB as f64;
/// Free pages the kernel keeps (vm_page_free_target is 4000 pages; free never fell
/// below 0.06 GiB in the edge tests).
const FREE_FLOOR: u64 = 128 << 20;

/// VM state a forecast starts from, in bytes.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Pressure {
    pub free: u64,
    pub purgeable: u64,
    pub file_cache: u64,
    /// ANC: active + inactive + free.
    pub pressure_input: u64,
    /// Physical compressor pages.
    pub compressor: u64,
    /// Idle (inactive) anonymous memory the compressor can take.
    pub idle: u64,
    /// Current logical / physical compression ratio; 1 when unknown.
    pub ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    /// Served from free memory and file cache only.
    CacheOnly,
    /// Idle app memory is compressed; pressure stays normal.
    Compresses,
    /// Memory pressure warning, no swap yet.
    Warning,
    /// The kernel swaps.
    Swaps,
}

impl Level {
    pub fn label(self) -> &'static str {
        match self {
            Self::CacheOnly => "cache only",
            Self::Compresses => "compresses",
            Self::Warning => "pressure",
            Self::Swaps => "swaps",
        }
    }
}

/// What taking memory does, and how much demand starts each stage.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Forecast {
    pub level: Level,
    /// Demand after which the kernel may start compressing (file cache at
    /// vm_page_filecache_min). Measured onsets came later: an early bound.
    pub compression_at: Option<u64>,
    pub warning_at: Option<u64>,
    pub swap_at: Option<u64>,
    /// Demand beyond what eviction and compression can absorb: goes to swap.
    pub swap: u64,
}

impl Pressure {
    /// Forecast for `wired` bytes of GPU/wired memory (model weights, KV, Metal
    /// buffers: they leave ANC) followed by `host` bytes of anonymous memory
    /// (prompt caches, checkpoints: they stay in ANC until compressed).
    ///
    /// Order of reclaim, as observed: free and purgeable pages, file cache down to
    /// the kernel floor, idle anonymous memory compressed at the current ratio, then
    /// swap. Recently written model memory (KV states) compressed ~1.1:1 in the edge
    /// tests, so once idle memory is used up the kernel goes straight to warning and swap.
    pub fn forecast(&self, wired: u64, host: u64) -> Forecast {
        let f = |n: u64| n as f64;
        let r = self.ratio;
        let mut cheap = f(self.free.saturating_sub(FREE_FLOOR) + self.purgeable);
        let mut file = f(self.file_cache);
        let mut idle = f(self.idle);
        let mut w = Walk {
            anc: f(self.pressure_input),
            comp: f(self.compressor),
            ..Walk::default()
        };
        let (mut compression, mut swap) = (None, 0.0);
        for (amount, is_wired) in [(f(wired), true), (f(host), false)] {
            let mut left = amount;
            // Wired pages leave ANC; new anonymous pages replace free ones inside it.
            let out = if is_wired { 1.0 } else { 0.0 };
            let t = left.min(cheap);
            w.stretch(t, out, 0.0);
            cheap -= t;
            left -= t;
            // File cache above vm_page_filecache_min, which itself falls with ANC.
            let above = (file - FILECACHE_MIN_SHARE * w.anc).max(0.0);
            let t = left.min(if is_wired {
                above / (1.0 - FILECACHE_MIN_SHARE)
            } else {
                above
            });
            w.stretch(t, out, 0.0);
            file -= t;
            left -= t;
            if left > 0.0 && compression.is_none() {
                compression = Some(w.demand);
            }
            let t = left.min((file - FILE_FLOOR).max(0.0));
            w.stretch(t, out, 0.0);
            file -= t;
            left -= t;
            if r > 1.0 {
                // Compressing x idle bytes frees x(1 − 1/r) and adds x/r to C.
                let t = left.min(idle * (1.0 - 1.0 / r));
                let beta = 1.0 / (r - 1.0);
                w.stretch(t, if is_wired { r / (r - 1.0) } else { beta }, beta);
                idle -= t * r / (r - 1.0);
                left -= t;
            }
            if left > 0.0 {
                w.warning.get_or_insert(w.demand);
                w.swap.get_or_insert(w.demand);
                swap += left;
                w.demand += left;
            }
        }
        let level = if w.swap.is_some() {
            Level::Swaps
        } else if w.warning.is_some() {
            Level::Warning
        } else if compression.is_some() {
            Level::Compresses
        } else {
            Level::CacheOnly
        };
        let bytes = |x: Option<f64>| x.map(|v| v as u64);
        Forecast {
            level,
            compression_at: bytes(compression),
            warning_at: bytes(w.warning),
            swap_at: bytes(w.swap),
            swap: swap as u64,
        }
    }
}

/// Demand walked so far and the threshold crossings it found.
#[derive(Default)]
struct Walk {
    anc: f64,
    comp: f64,
    demand: f64,
    warning: Option<f64>,
    swap: Option<f64>,
}

impl Walk {
    /// `len` bytes of demand during which ANC falls by `alpha` and C grows by
    /// `beta` per byte; records the first demand at each threshold.
    fn stretch(&mut self, len: f64, alpha: f64, beta: f64) {
        let cross = |gap: f64, rate: f64| {
            if gap < 0.0 {
                Some(0.0)
            } else if rate > 0.0 && gap / rate <= len {
                Some(gap / rate)
            } else {
                None
            }
        };
        if self.warning.is_none() {
            self.warning = cross(self.anc - self.comp, alpha + beta).map(|t| self.demand + t);
        }
        if self.swap.is_none() {
            let gap = (1.0 - SWAP_SHARE) * self.anc - SWAP_SHARE * self.comp;
            let rate = (1.0 - SWAP_SHARE) * alpha + SWAP_SHARE * beta;
            self.swap = cross(gap, rate).map(|t| self.demand + t);
        }
        self.anc -= alpha * len;
        self.comp += beta * len;
        self.demand += len;
    }
}
