# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Plan HY4 iHC warmups and optionally rank single-kernel configs offline."""

import argparse
import json
import math
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

# Inclusive upper bound, warmup N, additional probe sizes.
BUCKETS = (
    (128, 8, (32, 64)),
    (1024, 512, (256,)),
    (8192, 8192, (2048, 4096)),
    (65536, 32768, (16384,)),
)
D = 6144


@dataclass(frozen=True)
class Bucket:
    min_n: int
    max_n: int
    warmup_n: int
    samples: tuple[int, ...]


@dataclass(frozen=True, order=True)
class Config:
    block_k: int
    num_warps: int
    num_stages: int


def plan(max_n: int) -> list[Bucket]:
    """Clip each active bucket to the largest expected kernel input."""
    if max_n < 1:
        raise ValueError("max_n must be positive")
    result = []
    low = 1
    for upper, representative, extra in BUCKETS:
        if low > max_n:
            break
        high = min(max_n, upper)
        warmup = min(high, representative)
        probes = {low, warmup, high} | {n for n in extra if n <= high}
        result.append(Bucket(low, high, warmup, tuple(sorted(probes))))
        low = upper + 1
    return result


def select_config(
    bucket: Bucket,
    timings: dict[int, dict[Config, float]],
    max_slowdown: float,
) -> tuple[Config | None, float | None]:
    """Minimize worst relative slowdown against each sampled N's own best."""
    if not math.isfinite(max_slowdown) or max_slowdown < 0:
        raise ValueError("max_slowdown must be finite and nonnegative")
    rows = [
        {c: t for c, t in timings.get(n, {}).items() if math.isfinite(t) and t > 0}
        for n in bucket.samples
    ]
    common = set(rows[0])
    for row in rows[1:]:
        common.intersection_update(row)
    if not common:
        return None, None
    fastest = [min(row.values()) for row in rows]

    def score(config: Config) -> tuple[float, float, Config]:
        ratios = [row[config] / best for row, best in zip(rows, fastest)]
        return max(ratios), math.fsum(ratios), config

    worst, _, winner = min(map(score, common))
    return (winner if worst <= 1 + max_slowdown else None), worst - 1


def measure(n: int) -> dict[Config, float]:
    """Collect median milliseconds for one exact N on synthetic HY4 inputs."""
    import torch
    import triton

    from vllm.models.hy_v4.nvidia.triton_ihc_post_pre import _fused_post_pre

    configs = [
        triton.Config({"BLOCK_K": k}, num_warps=w, num_stages=s)
        for k, w, s in product((256, 512, 1024, 2048, 4096), (4, 8, 16), (1, 2, 3))
    ]
    # N only appears in the grid. Isolate trials from other N and serving.
    tuner = triton.autotune(configs=configs, key=[], cache_results=False)(
        _fused_post_pre.fn
    )
    if tuner.cache_results:
        raise RuntimeError("Disable Triton autotune disk caching for this sweep")

    with torch.device("cuda"):
        x = torch.randn(n, D, dtype=torch.bfloat16)
        residual = torch.randn(n, 4, D, dtype=torch.bfloat16)
        previous = torch.randn(n, 4, dtype=torch.float32)
        weight = torch.randn(8, 4 * D, dtype=torch.float32) * 0.002
        scale = torch.full((2,), 0.01, dtype=torch.float32)
        base = torch.zeros(8, dtype=torch.float32)
        rms_weight = torch.ones(D, dtype=torch.float32)
    tuner[(n,)](
        x,
        residual,
        previous,
        weight,
        scale,
        base,
        torch.empty_like(x),
        torch.empty_like(residual),
        torch.empty_like(previous),
        rms_weight,
        D=D,
        BLOCK_D=triton.next_power_of_2(D),
        MAGNITUDE=2.0,
        HC_EPS=1e-6,
        NORM_EPS=1e-5,
        RMS_EPS=1e-5,
        enable_fp_fusion=True,
    )
    return {
        Config(c.kwargs["BLOCK_K"], c.num_warps, c.num_stages): times[0]
        for c, times in tuner.configs_timings.items()
        if math.isfinite(times[0]) and times[0] > 0
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-n", type=int, required=True)
    parser.add_argument("--max-slowdown", type=float, default=0.03)
    parser.add_argument(
        "--tune", type=Path, metavar="REPORT_JSON", help="Run CUDA trials and save JSON"
    )
    args = parser.parse_args()
    if args.max_n < 1 or not 0 <= args.max_slowdown < math.inf:
        parser.error("expected positive max-n and finite nonnegative max-slowdown")
    buckets = plan(args.max_n)
    if args.tune is None:
        print(json.dumps([asdict(bucket) for bucket in buckets], indent=2))
        return

    import torch
    import triton

    torch.manual_seed(20261026)
    results = []
    for bucket in buckets:
        timings = {n: measure(n) for n in bucket.samples}
        config, slowdown = select_config(bucket, timings, args.max_slowdown)
        results.append(
            {
                **asdict(bucket),
                "candidate": asdict(config) if config else None,
                "worst_slowdown": slowdown,
                "measurements": [
                    {"n": n, **asdict(c), "median_ms": t}
                    for n, row in timings.items()
                    for c, t in sorted(row.items())
                ],
            }
        )
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "hidden_size": D,
        "channels": 4,
        "activations": "bfloat16",
        "rms_weight": "float32",
        "max_slowdown": args.max_slowdown,
        "buckets": results,
    }
    args.tune.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
