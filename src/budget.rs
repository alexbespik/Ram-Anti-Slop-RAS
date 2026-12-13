use crate::Memory;
use std::collections::VecDeque;

#[derive(Debug)]
pub struct Budget {
    pub reserve: u64,
    pub strict: u64,
    pub candidates: Option<u64>,
    pub observed: Option<u64>,
    pub reclaimable: u64,
    pub pageable: u64,
}

impl Memory {
    pub fn budget(&self, reserve: u64) -> Budget {
        self.with_evidence(reserve, None)
    }

    pub(crate) fn with_evidence(&self, reserve: u64, observed: Option<u64>) -> Budget {
        let candidates = self
            .inactive_file
            .map(|n| n.min(self.inactive).min(self.file - self.speculative));
        let credit = candidates.zip(observed).map_or(0, |(cap, n)| cap.min(n));
        Budget {
            reserve,
            strict: self.strictly_free.saturating_sub(reserve),
            candidates,
            observed,
            reclaimable: self.speculative + credit,
            pageable: (self.mach_free + credit).saturating_sub(reserve),
        }
    }
}

// Compare the current endpoint only with earlier samples in the same quiet run.
// A file decline alone (e.g. an unmap) isn't evidence of absorbed demand.
#[derive(Default)]
pub(crate) struct Evidence(VecDeque<(u64, u64)>);

impl Evidence {
    pub fn record(&mut self, m: &Memory, normal: bool, quiet_interval: bool) -> Option<u64> {
        if !normal || !quiet_interval {
            self.0.clear();
        }
        if !normal {
            return None;
        }
        let files = m.file - m.speculative;
        let demand = m.occupied - m.file;
        let displacement = self
            .0
            .iter()
            .map(|&(old_files, old_demand)| {
                old_files
                    .saturating_sub(files)
                    .min(demand.saturating_sub(old_demand))
            })
            .max();
        if self.0.len() == 60 {
            self.0.pop_front();
        }
        self.0.push_back((files, demand));
        displacement
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Pages;

    #[test]
    fn credit_needs_both_demand_and_displacement_and_expires() {
        let sample = |file, free| {
            Memory::account(
                100 * 4096,
                4096,
                Pages {
                    file,
                    free,
                    speculative: 2,
                    inactive: 20,
                    inactive_file: Some(4),
                    ..Pages::default()
                },
            )
            .unwrap()
        };
        let mut history = Evidence::default();
        let first = sample(30, 10);
        assert_eq!(history.record(&first, true, false), None);
        assert_eq!(history.record(&sample(20, 20), true, true), Some(0));
        let now = sample(20, 14);
        let change = history.record(&now, true, true);
        assert_eq!(change, Some(6 * 4096));
        assert_eq!(now.with_evidence(0, change).pageable, 18 * 4096);
        for _ in 0..60 {
            history.record(&now, true, true);
        }
        assert_eq!(history.record(&now, true, true), Some(0));
        assert_eq!(history.record(&first, true, false), None);
        assert_eq!(history.record(&now, false, true), None);
        assert_eq!(history.record(&now, true, true), None);
    }
}
