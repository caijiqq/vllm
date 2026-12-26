# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import pytest

from lab.ihc_fusion.benchmarks.shape_buckets import Config, plan, select_config

A = Config(1024, 4, 1)
B = Config(2048, 8, 1)


@pytest.mark.parametrize(
    ("budget", "warmups"),
    [
        (1, [1]),
        (128, [8]),
        (129, [8, 129]),
        (300, [8, 300]),
        (1024, [8, 512]),
        (1025, [8, 512, 1025]),
        (8192, [8, 512, 8192]),
        (8193, [8, 512, 8192, 8193]),
        (65536, [8, 512, 8192, 32768]),
        (131072, [8, 512, 8192, 32768]),
    ],
)
def test_warmups_cover_only_reachable_buckets(budget, warmups):
    buckets = plan(budget)
    assert [b.warmup_n for b in buckets] == warmups
    low = 1
    for bucket in buckets:
        assert bucket.min_n == low
        assert bucket.samples[0] == low
        assert bucket.warmup_n in bucket.samples
        assert bucket.samples[-1] == bucket.max_n
        assert tuple(sorted(set(bucket.samples))) == bucket.samples
        low = bucket.max_n + 1
    assert low - 1 == min(budget, 65536)


def test_selection_uses_relative_cost_and_is_order_independent():
    bucket = plan(8)[0]
    # B wins the larger N. A has less worst-case regret across both probes.
    timings = {1: {A: 1, B: 1.2}, 8: {B: 100, A: 102}}
    for data in (timings, dict(reversed(timings.items()))):
        config, loss = select_config(bucket, data, 0.03)
        assert config == A
        assert loss == pytest.approx(0.02)
    assert select_config(bucket, timings, 0.01)[0] is None


def test_incomplete_candidate_cannot_win_or_hide_regression():
    bucket = plan(8)[0]
    timings = {1: {A: 1, B: 2}, 8: {A: math.inf, B: 2}}
    assert select_config(bucket, timings, 0.03) == (None, 1.0)
    del timings[1]
    assert select_config(bucket, timings, 0.03) == (None, None)


def test_tie_break_is_stable():
    timings = {1: {B: 2, A: 1}, 8: {B: 1, A: 2}}
    assert select_config(plan(8)[0], timings, 1.0) == (A, 1.0)


def test_invalid_budget_and_tolerance_are_rejected():
    with pytest.raises(ValueError, match="max_n"):
        plan(0)
    with pytest.raises(ValueError, match="max_slowdown"):
        select_config(plan(8)[0], {}, math.nan)
