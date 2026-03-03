use criterion::{black_box, criterion_group, criterion_main, Criterion};
use quant_signal_engine::{
    cointegration::adf_test,
    hurst::hurst_exponent,
    ornstein_uhlenbeck::ou_mle,
    rolling::rolling_zscore,
};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};

fn generate_ou_series(n: usize) -> Vec<f64> {
    let mut rng = StdRng::seed_from_u64(42);
    let normal = Normal::new(0.0, 1.0).unwrap();
    let theta = 0.05;
    let mu = 0.0;
    let sigma = 0.3;
    let exp_neg_theta = (-theta as f64).exp();
    let noise_std = (sigma * sigma * (1.0 - (-2.0 * theta).exp()) / (2.0 * theta)).sqrt();

    let mut series = vec![0.0; n];
    for i in 1..n {
        series[i] = series[i - 1] * exp_neg_theta
            + mu * (1.0 - exp_neg_theta)
            + noise_std * normal.sample(&mut rng);
    }
    series
}

fn bench_adf_test(c: &mut Criterion) {
    let series = generate_ou_series(10_000);
    c.bench_function("adf_test_10k", |b| {
        b.iter(|| adf_test(black_box(&series), Some(4)))
    });
}

fn bench_ou_mle(c: &mut Criterion) {
    let series = generate_ou_series(10_000);
    c.bench_function("ou_mle_10k", |b| {
        b.iter(|| ou_mle(black_box(&series), 1.0))
    });
}

fn bench_rolling_zscore(c: &mut Criterion) {
    let series = generate_ou_series(100_000);
    c.bench_function("rolling_zscore_100k_w252", |b| {
        b.iter(|| rolling_zscore(black_box(&series), 252))
    });
}

fn bench_hurst(c: &mut Criterion) {
    let series = generate_ou_series(10_000);
    c.bench_function("hurst_10k", |b| {
        b.iter(|| hurst_exponent(black_box(&series), Some(20)))
    });
}

criterion_group!(benches, bench_adf_test, bench_ou_mle, bench_rolling_zscore, bench_hurst);
criterion_main!(benches);
