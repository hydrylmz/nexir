use nexir::audio::effects::{
    AudioEffectChain, AudioEffectChainConfig, AudioEffectKind, ProcessSpec,
};
use serde::Serialize;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::env;
use std::time::Instant;

struct CountingAllocator;

thread_local! {
    static COUNT_ALLOCATIONS: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNT_ALLOCATIONS.with(|enabled| {
            if enabled.get() {
                ALLOCATIONS.with(|count| count.set(count.get() + 1));
            }
        });
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        System.dealloc(pointer, layout);
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

const GATE_BUDGET_US: f64 = 10_667.0;

#[derive(Debug, Serialize)]
struct CaseReport {
    name: String,
    block_frames: usize,
    warmup: usize,
    repetitions: usize,
    checksum: u64,
    p50_us: f64,
    p95_us: f64,
    p99_us: f64,
    spread_us: f64,
    allocation_delta: u64,
    supported: bool,
    unsupported_reason: Option<String>,
}

#[derive(Debug, Serialize)]
struct Report {
    schema: u32,
    package_version: &'static str,
    os: &'static str,
    arch: &'static str,
    cpu_count: usize,
    seed: u64,
    warmup: usize,
    repetitions: usize,
    block_frames: usize,
    gate_budget_us: f64,
    gate_passed: bool,
    cases: Vec<CaseReport>,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let json_path = option_value(&args, "--json");
    let warmup = option_value(&args, "--warmup")
        .and_then(|value| value.parse().ok())
        .unwrap_or(100);
    let repetitions = option_value(&args, "--repetitions")
        .and_then(|value| value.parse().ok())
        .unwrap_or(500);
    let block_frames = option_value(&args, "--block")
        .and_then(|value| value.parse().ok())
        .unwrap_or(1_024);
    let seed = option_value(&args, "--seed")
        .and_then(|value| value.parse().ok())
        .unwrap_or(0x4E45_5849_525F_4453);

    let report = build_report(warmup, repetitions, block_frames, seed);
    let json = serde_json::to_string_pretty(&report).expect("benchmark report is serializable");
    if let Some(path) = json_path {
        std::fs::write(path, &json).expect("write benchmark JSON");
    } else {
        println!("{json}");
    }
    if !report.gate_passed {
        std::process::exit(1);
    }
}

fn option_value(args: &[String], name: &str) -> Option<String> {
    args.windows(2)
        .find(|pair| pair[0] == name)
        .map(|pair| pair[1].clone())
}

fn build_report(warmup: usize, repetitions: usize, block_frames: usize, seed: u64) -> Report {
    assert!((1..=2_048).contains(&block_frames));
    let kinds = [
        ("compressor", AudioEffectKind::Compressor),
        ("true_peak_limiter", AudioEffectKind::TruePeakLimiter),
        ("noise_reduction", AudioEffectKind::NoiseReduction),
        ("reverb", AudioEffectKind::Reverb),
        ("delay", AudioEffectKind::Delay),
    ];
    let mut cases = kinds
        .iter()
        .map(|(name, kind)| measure_case(name, &[*kind], warmup, repetitions, block_frames, seed))
        .collect::<Vec<_>>();
    let all = kinds.iter().map(|(_, kind)| *kind).collect::<Vec<_>>();
    cases.push(measure_case(
        "representative_chain",
        &all,
        warmup,
        repetitions,
        block_frames,
        seed,
    ));
    cases.push(measure_case(
        "preview_equivalent_chain",
        &all,
        warmup,
        repetitions,
        block_frames,
        seed,
    ));
    let representative_ok = cases
        .iter()
        .find(|case| case.name == "representative_chain")
        .is_some_and(|case| case.p99_us < GATE_BUDGET_US && case.allocation_delta == 0);
    Report {
        schema: 1,
        package_version: env!("CARGO_PKG_VERSION"),
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        cpu_count: num_cpus::get(),
        seed,
        warmup,
        repetitions,
        block_frames,
        gate_budget_us: GATE_BUDGET_US,
        gate_passed: representative_ok
            && cases
                .iter()
                .all(|case| case.supported && case.allocation_delta == 0),
        cases,
    }
}

fn measure_case(
    name: &str,
    kinds: &[AudioEffectKind],
    warmup: usize,
    repetitions: usize,
    block_frames: usize,
    seed: u64,
) -> CaseReport {
    let mut config = AudioEffectChainConfig::default();
    for kind in kinds {
        config
            .add(*kind)
            .expect("benchmark effect ids cannot overflow");
    }
    let mut chain = AudioEffectChain::prepare(&config, ProcessSpec::internal())
        .expect("benchmark chain must prepare");
    let (source_left, source_right) = workload(block_frames, seed);
    let mut left = source_left.clone();
    let mut right = source_right.clone();
    for _ in 0..warmup {
        left.copy_from_slice(&source_left);
        right.copy_from_slice(&source_right);
        chain.process(&mut left, &mut right);
    }
    let mut timings = Vec::with_capacity(repetitions);
    let mut checksum = 0u64;
    ALLOCATIONS.with(|count| count.set(0));
    COUNT_ALLOCATIONS.with(|enabled| enabled.set(true));
    for _ in 0..repetitions {
        left.copy_from_slice(&source_left);
        right.copy_from_slice(&source_right);
        let start = Instant::now();
        chain.process(&mut left, &mut right);
        timings.push(start.elapsed().as_secs_f64() * 1_000_000.0);
        checksum = checksum.wrapping_add(buffer_checksum(&left, &right));
    }
    COUNT_ALLOCATIONS.with(|enabled| enabled.set(false));
    let allocation_delta = ALLOCATIONS.with(Cell::get);
    timings.sort_by(f64::total_cmp);
    let min = *timings.first().unwrap_or(&0.0);
    let max = *timings.last().unwrap_or(&0.0);
    CaseReport {
        name: name.to_owned(),
        block_frames,
        warmup,
        repetitions,
        checksum,
        p50_us: percentile(&timings, 0.50),
        p95_us: percentile(&timings, 0.95),
        p99_us: percentile(&timings, 0.99),
        spread_us: max - min,
        allocation_delta,
        supported: true,
        unsupported_reason: None,
    }
}

fn workload(frames: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut state = seed;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state as i64) as f32 / i64::MAX as f32).clamp(-1.0, 1.0)
    };
    (
        (0..frames).map(|_| next()).collect(),
        (0..frames).map(|_| next()).collect(),
    )
}

#[cfg(test)]
fn workload_checksum(frames: usize, seed: u64) -> u64 {
    let (left, right) = workload(frames, seed);
    buffer_checksum(&left, &right)
}

fn buffer_checksum(left: &[f32], right: &[f32]) -> u64 {
    left.iter().chain(right).fold(0u64, |hash, sample| {
        hash.rotate_left(5) ^ u64::from(sample.to_bits())
    })
}

fn percentile(sorted: &[f64], rank: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let position = rank.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_reports_interpolated_rank() {
        let values = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(percentile(&values, 0.50), 2.5);
        assert!((percentile(&values, 0.99) - 3.97).abs() < 1e-12);
    }

    #[test]
    fn deterministic_workload_has_stable_checksum() {
        assert_eq!(workload_checksum(1024, 7), workload_checksum(1024, 7));
        assert_ne!(workload_checksum(1024, 7), workload_checksum(1024, 8));
    }

    #[test]
    fn json_report_preserves_provenance_and_all_cases() {
        let report = build_report(1, 2, 1024, 7);
        assert_eq!(report.seed, 7);
        assert_eq!(report.repetitions, 2);
        assert_eq!(report.cases.len(), 7);
        assert!(report.cases.iter().all(|case| case.p50_us >= 0.0));
        let json = serde_json::to_string(&report).unwrap();
        assert!(json.contains("checksum"));
        assert!(json.contains("representative_chain"));
    }
}
