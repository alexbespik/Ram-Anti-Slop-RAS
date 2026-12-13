use ras::{Activity, Collector, Memory, Observation, Pages, Sampler};
use std::time::Duration;

fn pages() -> Pages {
    Pages {
        free: 12,
        speculative: 4,
        anonymous: 36,
        file: 32,
        wired: 16,
        compressor: 6,
        logical_compressed: 112,
        active: 40,
        inactive: 24,
        purgeable: 10,
        inactive_file: Some(15),
    }
}

#[test]
fn backing_and_queue_views_are_not_additive() {
    for size in [4096, 16384] {
        let m = Memory::account(100 * size, size, pages()).unwrap();
        assert_eq!((m.strictly_free, m.occupied), (8 * size, 92 * size));
        assert_eq!(m.pageable, 68 * size);
        assert_eq!(m.residual, i128::from(2 * size));
        let b = m.budget(3 * size);
        assert_eq!(m.logical_compressed, 112 * size);
        assert_eq!(b.reclaimable, 4 * size);
        assert_eq!(b.strict, 5 * size);
        assert_eq!(b.pageable, 9 * size);
    }
}

#[test]
fn negative_residual_is_visible_not_reallocated() {
    let p = Pages {
        wired: 20,
        ..pages()
    };
    let m = Memory::account(100 * 4096, 4096, p).unwrap();
    assert_eq!(m.residual, -8192);
    assert_eq!(m.wired, 20 * 4096);
    assert_eq!(m.strictly_free, 8 * 4096);
}

#[test]
fn missing_intersection_and_measured_zero_are_distinct() {
    for (inactive_file, expected) in [(None, None), (Some(0), Some(0))] {
        let m = Memory::account(
            100 * 4096,
            4096,
            Pages {
                inactive_file,
                ..pages()
            },
        )
        .unwrap();
        let b = m.budget(0);
        assert_eq!(b.candidates, expected);
        assert_eq!(b.pageable, 12 * 4096);
    }
}

#[test]
fn speculative_cannot_be_credited_again_even_with_skewed_queues() {
    for (file, expected) in [(4, 0), (12, 8), (32, 24)] {
        let p = Pages {
            free: 4,
            file,
            inactive_file: Some(30),
            ..pages()
        };
        let m = Memory::account(100 * 4096, 4096, p).unwrap();
        let b = m.budget(0);
        assert_eq!(b.strict, 0);
        assert_eq!(b.candidates, Some(expected * 4096));
        assert_eq!(b.pageable, 4 * 4096);
    }
}

#[test]
fn reserve_is_subtracted_once_and_each_scenario_floors_at_zero() {
    let m = Memory::account(100 * 4096, 4096, pages()).unwrap();
    let b = m.budget(8 * 4096 + 1);
    assert_eq!((b.strict, b.pageable), (0, 4 * 4096 - 1));
    for reserve in [40 * 4096, u64::MAX] {
        let b = m.budget(reserve);
        assert_eq!((b.strict, b.pageable), (0, 0));
    }
}

#[test]
fn bad_inputs_do_not_wrap_or_silently_invent_capacity() {
    for p in [
        Pages { free: 3, ..pages() },
        Pages { file: 3, ..pages() },
        Pages {
            file: 93,
            ..pages()
        },
        Pages {
            compressor: u64::MAX,
            ..pages()
        },
    ] {
        assert!(Memory::account(100 * 4096, 4096, p).is_err());
    }
    for (capacity, size) in [(0, 4096), (409600, 0), (409601, 4096), (1000000, 1000)] {
        assert!(Memory::account(capacity, size, pages()).is_err());
    }
}

#[test]
fn elapsed_time_and_counter_reset_affect_only_valid_rates() {
    let old = Activity {
        pageins: 100,
        swapins: 3,
        ..Activity::default()
    };
    let new = Activity {
        pageins: 103,
        swapins: 1,
        ..Activity::default()
    };
    let rates = new.rates(&old, Duration::from_millis(500));
    assert_eq!(rates.pageins, Some(6.0));
    assert_eq!(rates.swapins, None);
    assert_eq!(rates.compressions, Some(0.0));
    assert_eq!(new.rates(&old, Duration::ZERO).pageins, None);
}

struct NoOptionalSources;
impl Collector for NoOptionalSources {
    fn observe(&mut self) -> Result<Observation, &'static str> {
        Ok(Observation {
            physical: 100 * 4096,
            page_size: 4096,
            pages: Pages {
                inactive_file: None,
                ..pages()
            },
            pressure: None,
            swap: None,
            activity: Activity::default(),
        })
    }
}

#[test]
fn absent_capabilities_have_null_values_and_keep_provenance() {
    let mut sampler = Sampler::new(NoOptionalSources);
    let frame = sampler.sample(0).unwrap();
    for key in [
        "swap_used",
        "pressure",
        "inactive_file",
        "candidates",
        "observed_displacement",
        "pageouts",
    ] {
        let metric = frame.metrics().find(|m| m.key == key).unwrap();
        assert_eq!(metric.quality, "unavailable");
        assert!(serde_json::to_value(&metric).unwrap()["value"].is_null());
        assert_eq!(
            metric.access,
            if matches!(key, "pressure" | "observed_displacement") {
                "private"
            } else {
                "public"
            }
        );
    }
}
