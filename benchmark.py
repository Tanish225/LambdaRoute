"""Inference latency benchmark: single-lightpath vs batched ML QoT estimation."""
import time

from dataset import FEATURES


def run_benchmark(model, df, n: int = 500) -> dict:
    sample = df.sample(min(n, len(df)), random_state=42)[FEATURES].values
    count = len(sample)

    # Warmup once so lazy thread-pool init doesn't skew single-item timing
    model.predict_array(sample[:1])

    t0 = time.perf_counter()
    for i in range(count):
        model.predict_array(sample[i : i + 1])
    ml_single_ms = (time.perf_counter() - t0) / count * 1000.0

    t0 = time.perf_counter()
    model.predict_array(sample)
    ml_batch_ms = (time.perf_counter() - t0) / count * 1000.0

    return {
        "n": count,
        "ml_single_ms": float(ml_single_ms),
        "ml_batch_per_lightpath_ms": float(ml_batch_ms),
    }
