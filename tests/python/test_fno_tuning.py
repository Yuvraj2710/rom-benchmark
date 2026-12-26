import json
from collections import Counter

import numpy as np

from rom_benchmark.burgers import grid
from rom_benchmark.datasets import SAVES
from rom_benchmark.evaluation import LAST
from rom_benchmark.fno_tuning import VALUES, configurations, tune
from rom_benchmark.training import GRID, Config
from rom_benchmark.tuning import BUDGET


def test_design_fills_the_budget_with_distinct_balanced_configurations():
    configs = configurations()
    assert len(configs) == len(set(configs)) == BUDGET
    assert configs == configurations()
    for name, values in VALUES.items():
        counts = Counter(getattr(c, name) for c in configs)
        assert set(counts) == set(values)
        assert max(counts.values()) - min(counts.values()) <= 1


def test_tuning_never_sees_later_times_and_records_every_training():
    t = np.arange(SAVES + 1)[:, np.newaxis]
    nu = np.array([0.03, 0.09])
    runs = np.array([np.exp(-n * t / 10) * np.sin(grid(GRID)) for n in nu])
    runs[:, LAST + 1 :] = np.nan
    configs = [Config(4, 4, 2, 1e-2, epochs) for epochs in (1, 8)]
    record = tune(runs, nu, runs, nu, configs, device="cpu")
    assert all(np.isfinite(trial["score"]) for trial in record["trials"])
    assert record["chosen"] == vars(configs[1])
    assert [r["config"] for r in record["training"]] == [vars(c) for c in configs]
    json.dumps(record, allow_nan=False)
