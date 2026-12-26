"""One tuning budget and one selection rule for every method (docs/tuning.md)."""

import time

import numpy as np

from rom_benchmark.metrics import relative_l2

BUDGET = 20


def score(predicted, reference):
    """Median over runs of the time-averaged relative L2 error.

    Infinite if more than half of the runs broke.
    """
    per_run = np.mean(relative_l2(predicted, reference), axis=1)
    return float(np.quantile(per_run, 0.5, method="higher"))


class Search:
    """Tries configurations on validation data and keeps a record of each one."""

    def __init__(self, method, evaluate):
        """evaluate(config) returns the score of a configuration."""
        self.method = method
        self._evaluate = evaluate
        self.trials = []

    def run(self, config):
        if len(self.trials) >= BUDGET:
            raise RuntimeError(f"{self.method} has used its budget of {BUDGET} configurations")
        if any(trial["config"] == config for trial in self.trials):
            raise ValueError(f"already tried {config}")
        start = time.perf_counter()
        value = float(self._evaluate(config))
        seconds = time.perf_counter() - start
        if np.isnan(value):
            raise ValueError("a score must not be NaN; use infinity for a failure")
        # JSON has no infinity. None marks a failed configuration.
        stored = value if np.isfinite(value) else None
        self.trials.append({"config": dict(config), "score": stored, "seconds": seconds})
        return value

    def best(self):
        """The lowest score. The earlier trial wins a tie."""
        finite = [trial for trial in self.trials if trial["score"] is not None]
        if not finite:
            raise RuntimeError(f"every configuration of {self.method} failed")
        return min(finite, key=lambda trial: trial["score"])["config"]

    def record(self):
        return {
            "method": self.method,
            "budget": BUDGET,
            "trials": self.trials,
            "chosen": self.best(),
            "seconds": sum(trial["seconds"] for trial in self.trials),
        }
