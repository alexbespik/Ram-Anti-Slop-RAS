use crate::{Budget, Memory, Pages};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy)]
pub struct Swap {
    pub used: u64,
    pub available: u64,
    pub total: u64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Activity<T> {
    pub pageins: T,
    pub pageouts: T,
    pub swapins: T,
    pub swapouts: T,
    pub compressions: T,
    pub decompressions: T,
}

impl Activity<u64> {
    pub fn rates(&self, old: &Self, elapsed: Duration) -> Activity<Option<f64>> {
        let rate = |now: u64, before: u64| {
            let delta = now.checked_sub(before)?;
            (!elapsed.is_zero()).then(|| delta as f64 / elapsed.as_secs_f64())
        };
        Activity {
            pageins: rate(self.pageins, old.pageins),
            pageouts: rate(self.pageouts, old.pageouts),
            swapins: rate(self.swapins, old.swapins),
            swapouts: rate(self.swapouts, old.swapouts),
            compressions: rate(self.compressions, old.compressions),
            decompressions: rate(self.decompressions, old.decompressions),
        }
    }
}

pub struct Observation {
    pub physical: u64,
    pub page_size: u64,
    pub pages: Pages,
    pub swap: Option<Swap>,
    pub pressure: Option<&'static str>,
    pub activity: Activity<u64>,
}

pub trait Collector {
    fn observe(&mut self) -> Result<Observation, &'static str>;
}

pub struct Frame {
    pub timestamp_ms: u64,
    pub memory: Memory,
    pub budget: Budget,
    pub swap: Option<Swap>,
    pub pressure: Option<&'static str>,
    pub rates: Activity<Option<f64>>,
}

pub struct Sampler<C> {
    collector: C,
    previous: Option<(Instant, Activity<u64>)>,
    evidence: crate::budget::Evidence,
}

impl<C: Collector> Sampler<C> {
    pub fn new(collector: C) -> Self {
        Self {
            collector,
            previous: None,
            evidence: Default::default(),
        }
    }

    pub fn sample(&mut self, reserve: u64) -> Result<Frame, &'static str> {
        let now = Instant::now();
        let timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| "clock precedes the Unix epoch")?
            .as_millis() as u64;
        let raw = self.collector.observe()?;
        let memory = Memory::account(raw.physical, raw.page_size, raw.pages)?;
        let rates = match self.previous.replace((now, raw.activity)) {
            Some((time, old)) => raw.activity.rates(&old, now.duration_since(time)),
            None => Activity::default(),
        };
        let observed = self.evidence.record(
            &memory,
            raw.pressure == Some("normal"),
            rates.swapouts == Some(0.0) && rates.compressions == Some(0.0),
        );
        Ok(Frame {
            timestamp_ms,
            budget: memory.with_evidence(reserve, observed),
            memory,
            swap: raw.swap,
            pressure: raw.pressure,
            rates,
        })
    }
}
