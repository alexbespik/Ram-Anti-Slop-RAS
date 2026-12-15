use ras::{Activity, Collector, GIB, Level, Memory, Observation, Pages, Pressure, Sampler};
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
        // free 12 (incl. speculative 4) + files 32 − 4 + purgeable 10.
        assert_eq!(b.available, 50 * size);
        assert_eq!(b.cold, Some(37 * size));
        assert_eq!(b.in_use, 50 * size);
        assert_eq!(b.headroom, 47 * size);
        // Inactive 24 holds 15 file and up to 10 purgeable pages: nothing idle to compress.
        assert_eq!(b.compressible, Some(0));
    }
}

/// VM state before the 2026-12-14 Dolphin 8B edge test (LM Studio, 16k context,
/// six conversations): 7.3 GiB of wired model memory, then prompt-cache growth in
/// host memory. Observed: no compression until 12.3 GiB of demand, warning and
/// swap at 12.5 GiB, while the file cache fell from 12.7 to 2.1 GiB.
#[test]
fn forecast_matches_the_measured_onsets() {
    let g = |x: f64| (x * GIB as f64) as u64;
    let mac = Pressure {
        free: g(0.82),
        purgeable: g(0.15),
        file_cache: g(12.73),
        pressure_input: g(17.73),
        compressor: g(2.91),
        idle: g(2.04),
        ratio: 2.0,
    };
    let f = mac.forecast(g(7.3), g(6.0));
    assert_eq!(f.level, Level::Swaps);
    let at = |x: Option<u64>| x.unwrap() as f64 / GIB as f64;
    // The kernel may compress from vm_page_filecache_min on: an early bound.
    assert!(at(f.compression_at) <= 12.3, "{f:?}");
    for onset in [f.warning_at, f.swap_at] {
        assert!((12.0..=13.0).contains(&at(onset)), "{f:?}");
    }
    // Model memory that is wired leaves ANC; the same amount as host memory does
    // not, so it reaches the thresholds no earlier.
    let wired = mac.forecast(g(12.0), 0);
    let host = mac.forecast(0, g(12.0));
    assert!(host.swap_at.unwrap_or(u64::MAX) >= wired.swap_at.unwrap_or(u64::MAX));
    // Nothing happens for demand that free memory covers.
    assert_eq!(mac.forecast(g(0.5), 0).level, Level::CacheOnly);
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
    for (inactive_file, cold, compressible) in [(None, None, None), (Some(0), Some(22), Some(7))] {
        let m = Memory::account(
            100 * 4096,
            4096,
            Pages {
                inactive_file,
                logical_compressed: 12,
                ..pages()
            },
        )
        .unwrap();
        let b = m.budget(0);
        assert_eq!(b.cold, cold.map(|n| n * 4096));
        // Idle anonymous = inactive 24 − purgeable 10, compressed 2:1.
        assert_eq!(b.compressible, compressible.map(|n| n * 4096));
        assert_eq!(b.stretch, compressible.map(|n| (50 + n) * 4096));
        assert_eq!(b.available, 50 * 4096);
    }
}

#[test]
fn empty_compressor_has_no_ratio_or_compression_credit() {
    let p = Pages {
        compressor: 0,
        logical_compressed: 0,
        ..pages()
    };
    let b = Memory::account(100 * 4096, 4096, p).unwrap().budget(0);
    assert_eq!((b.ratio, b.compressible, b.stretch), (None, None, None));
    assert_eq!(b.headroom, 50 * 4096);
}

#[test]
fn speculative_cannot_be_credited_again_even_with_skewed_queues() {
    for (file, expected) in [(4, 0), (12, 8), (32, 28)] {
        let p = Pages {
            free: 4,
            file,
            inactive_file: Some(30),
            ..pages()
        };
        let m = Memory::account(100 * 4096, 4096, p).unwrap();
        let b = m.budget(0);
        assert_eq!(m.strictly_free, 0);
        assert_eq!(b.file_cache, expected * 4096);
        assert_eq!(b.available, (4 + expected + 10) * 4096);
        assert_eq!(b.cold, Some((4 + expected.min(30) + 10) * 4096));
    }
}

#[test]
fn reserve_is_subtracted_once_and_each_scenario_floors_at_zero() {
    let m = Memory::account(100 * 4096, 4096, pages()).unwrap();
    let b = m.budget(8 * 4096 + 1);
    assert_eq!(b.headroom, 42 * 4096 - 1);
    assert_eq!(b.available, 50 * 4096);
    for reserve in [50 * 4096, u64::MAX] {
        let b = m.budget(reserve);
        assert_eq!((b.headroom, b.stretch), (0, Some(0)));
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
        "cold",
        "compressible",
        "stretch",
        "pageouts",
    ] {
        let metric = frame.metrics().find(|m| m.key == key).unwrap();
        assert_eq!(metric.quality, "unavailable");
        assert!(serde_json::to_value(&metric).unwrap()["value"].is_null());
        assert_eq!(
            metric.access,
            if key == "pressure" {
                "private"
            } else {
                "public"
            }
        );
    }
}
