"""One-off: latency and memory of the app's sentence encoder embedding ONE short query on CPU (Mac).

Uses exactly what the app does (LatentRuntime._embedder): SentenceTransformer(device="cpu"), the encoder's query
prefix, batch of one, normalised. Prints load time, cold and warm per-query latency (ms) and peak RSS (MB).

    python qa/measure_text_encoder_latency.py [--encoder Qwen/Qwen3-Embedding-0.6B] 2>&1 | tee qa/text_encoder_latency.log
"""
import argparse
import os
import platform
import resource
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from server.plugins.steering.recommendation.latent_steering import encoder_prefixes  # noqa: E402


def rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KiB on Linux
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--repeat", type=int, default=20)
    args = ap.parse_args()
    from sentence_transformers import SentenceTransformer

    prefix, _ = encoder_prefixes(args.encoder)
    t0 = time.perf_counter()
    model = SentenceTransformer(args.encoder, device="cpu")
    load = time.perf_counter() - t0
    print(f"machine: {platform.platform()} {platform.processor()}; encoder: {args.encoder}")
    print(f"load: {load:.2f} s; peak RSS after load: {rss_mb():.0f} MB")
    query = "more space adventure but less romance"
    times = []
    for i in range(args.repeat + 1):
        t = time.perf_counter()
        v = model.encode([prefix + query], batch_size=64, normalize_embeddings=True)
        times.append(1e3 * (time.perf_counter() - t))
    print(f"dim: {v.shape[1]}; cold (first query): {times[0]:.0f} ms")
    warm = times[1:]
    print(f"warm over {len(warm)} queries: median {statistics.median(warm):.0f} ms, min {min(warm):.0f}, max {max(warm):.0f}")
    print(f"peak RSS after queries: {rss_mb():.0f} MB")


if __name__ == "__main__":
    main()
