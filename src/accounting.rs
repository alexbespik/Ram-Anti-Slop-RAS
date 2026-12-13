#[derive(Clone, Copy, Debug, Default)]
pub struct Pages {
    pub free: u64,
    pub speculative: u64,
    pub anonymous: u64,
    pub file: u64,
    pub wired: u64,
    pub compressor: u64,
    pub logical_compressed: u64,
    pub active: u64,
    pub inactive: u64,
    pub purgeable: u64,
    pub inactive_file: Option<u64>,
}

/// Byte counters. Queue state and backing are two views, not additive pools.
#[derive(Debug)]
pub struct Memory {
    pub physical: u64,
    pub page_size: u64,
    pub mach_free: u64,
    pub speculative: u64,
    pub anonymous: u64,
    pub file: u64,
    pub wired: u64,
    pub compressor: u64,
    pub logical_compressed: u64,
    pub active: u64,
    pub inactive: u64,
    pub purgeable: u64,
    pub inactive_file: Option<u64>,
    pub strictly_free: u64,
    pub occupied: u64,
    pub pageable: u64,
    pub residual: i128,
}

impl Memory {
    pub fn account(physical: u64, page_size: u64, p: Pages) -> Result<Self, &'static str> {
        if physical == 0 || !page_size.is_power_of_two() || !physical.is_multiple_of(page_size) {
            return Err("invalid physical capacity or page size");
        }
        let capacity = physical / page_size;
        let bytes = |pages: u64| {
            if pages > capacity {
                Err("VM count exceeds physical capacity")
            } else {
                Ok(pages * page_size)
            }
        };
        let mach_free = bytes(p.free)?;
        let speculative = bytes(p.speculative)?;
        let file = bytes(p.file)?;
        let strictly_free = mach_free
            .checked_sub(speculative)
            .ok_or("speculative exceeds Mach free")?;
        let occupied = physical - strictly_free;
        if speculative > file || file > occupied {
            return Err("inconsistent speculative, file-backed or occupied counters");
        }
        let anonymous = bytes(p.anonymous)?;
        let pageable = anonymous
            .checked_add(file)
            .ok_or("pageable byte count overflow")?;
        let wired = bytes(p.wired)?;
        let compressor = bytes(p.compressor)?;
        // Samples may skew in either direction; do not rebalance measured buckets.
        let residual = i128::from(occupied)
            - i128::from(pageable)
            - i128::from(wired)
            - i128::from(compressor);
        Ok(Self {
            physical,
            page_size,
            mach_free,
            speculative,
            anonymous,
            file,
            wired,
            compressor,
            // Logical contents can exceed installed RAM.
            logical_compressed: p
                .logical_compressed
                .checked_mul(page_size)
                .ok_or("logical compressor size overflow")?,
            active: bytes(p.active)?,
            inactive: bytes(p.inactive)?,
            purgeable: bytes(p.purgeable)?,
            inactive_file: p.inactive_file.map(bytes).transpose()?,
            strictly_free,
            occupied,
            pageable,
            residual,
        })
    }
}
