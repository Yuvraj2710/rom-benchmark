from copy import deepcopy

import pytest

from rom_benchmark.retest import BELOW, INSIDE, L2, claims, first_table


@pytest.fixture
def table():
    return deepcopy(first_table())


def scale(row, metric, factor, keys=("median", "max")):
    for run in row["runs"]:
        run[metric] = {**run[metric], **{k: factor * run[metric][k] for k in keys}}


def failing(table):
    return [i for i, holds in enumerate(claims(table).values()) if not holds]


def test_every_claim_holds_on_the_runs_it_was_made_for(table):
    assert failing(table) == []


@pytest.mark.parametrize(
    "claim, key, method, metric, factor",
    [
        (0, INSIDE[1], "Coarse solver", L2, 1e3),
        (1, BELOW[1], "Finer solver", "front", 1e3),
        (3, BELOW[0], "FNO", L2, 1.2),
        (4, INSIDE[0], "FNO", "front", 10),
        (6, INSIDE[0], "Projection", L2, 0.5),
    ],
)
def test_a_claim_fails_when_its_numbers_change(table, claim, key, method, metric, factor):
    scale(table[key][method], metric, factor)
    assert failing(table) == [claim]


def test_a_single_bad_run_is_enough_against_the_finer_solver(table):
    scale(table[INSIDE[0]]["Finer solver"], "slope", 1e3, keys=("max",))
    assert failing(table) == [1]


def test_a_small_loss_below_the_range_breaks_the_factor_of_ten(table):
    for method in ("POD-Galerkin", "Projection"):
        scale(table[BELOW[1]][method], L2, 0.05)
    assert 5 in failing(table)


def test_losing_the_lead_breaks_the_claim_for_pod_galerkin(table):
    scale(table[BELOW[1]]["FNO"], L2, 0.1)
    assert 2 in failing(table)
