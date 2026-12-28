"""Search for a better FNO on validation data. Takes hours, even on a GPU.

A stopped search continues after the last finished trial.
"""

import argparse

from rom_benchmark.benchmark import SEED
from rom_benchmark.fno_search import Trials, load_data, reference, search
from rom_benchmark.results import REPO, read_results, write_results
from rom_benchmark.training import Config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, choices=(1, 2, 3), default=3)
    rounds = parser.parse_args().rounds
    tuning = read_results(REPO / "results/tuning_fno.json")["data"]["fno"]
    runs = read_results(REPO / "results/training_fno.json")["data"]["runs"]
    (score,) = [t["score"] for t in tuning["trials"] if t["config"] == tuning["chosen"]]
    data = load_data()
    seeds = reference(runs, data["all"][1])
    result = search(Config(**tuning["chosen"]), score, Trials(data), rounds)
    result |= {"published_score": score, "published_seeds": seeds}
    write_results(REPO / "results/search_fno.json", result, seed=SEED)
