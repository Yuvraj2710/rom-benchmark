"""A learned term for the solver with 96 points, by the rules in docs/learned_correction.md.

Fields are held as Fourier coefficients of wavenumbers 0 to 63 here. The first
32 belong to the solver, the others are supplied by the correction.
"""

import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rom_benchmark.benchmark import SAVE_EVERY, SEED, STORED_POINTS
from rom_benchmark.burgers import run_program
from rom_benchmark.coarse import predict_coarse, resample
from rom_benchmark.datasets import SAVES
from rom_benchmark.evaluation import LAST
from rom_benchmark.fno_search import load_data
from rom_benchmark.operations import COMPLEX_PRODUCT, full_solver, matrix_product, transform
from rom_benchmark.results import provenance, read_results, write_results
from rom_benchmark.tuning import BUDGET, score

POINTS = 96
KEPT, TOTAL = 32, 64
GRID = 128  # of the products
CUBIC_GRID = 160  # a product of three needs more points
PLAIN = (96, 128, 144, 160, 192)
FORMS = ("product", "cubic", "pointwise")
UNROLLS = (1, 4, 16)
TIE = 1.2
FINALISTS = 3
RATE = 0.01
FLOOR = 1e-7  # of the loss, relative to the size of the field
ROUND_ONE = {"steps": 6000, "batch": 256}
IN_SOLVER = {"steps": 4000, "batch": 128}
SPLIT_NU = 0.04
# Brings the field divided by the viscosity to the size that the filters start with.
SIZE = 10.0


@dataclass(frozen=True)
class Config:
    form: str
    scaled: bool  # divide the field by the viscosity instead of telling the filters
    unroll: int  # solver steps per training example, 0 for the high wavenumbers alone


CHANNELS = {"product": 2, "cubic": 3, "pointwise": 2}
UNITS = 6  # of the pointwise network


def operations_per_step(config):
    """One correction. Unlike elsewhere, products on the grid and activations count."""
    channels = CHANNELS[config.form]
    grid = CUBIC_GRID if config.form == "cubic" else GRID
    added = TOTAL - KEPT
    count = channels * (transform(grid) + COMPLEX_PRODUCT * (KEPT - 1))
    count += transform(grid) + COMPLEX_PRODUCT * added
    if config.form == "pointwise":
        # Weights and bias, an activation of four operations, and the sum.
        count += matrix_product(UNITS, channels, grid) + 4 * UNITS * grid + 2 * UNITS * grid
    else:
        count += (1 if config.form == "product" else 3) * grid
    if config.unroll:
        # Both parts of the field to the grid, high * (2 low + high), and back.
        count += 3 * transform(GRID) + 3 * GRID
        count += COMPLEX_PRODUCT * 2 * (KEPT - 1)  # derivative and filter
        count += 6 * KEPT  # half of the change for the output, and all of it for the state
    return count


def work_limit():
    """What the solver with 192 points spends more than the one with 96 in one step."""
    fine, coarse = (full_solver(n, 1, SAVES, STORED_POINTS) for n in (192, POINTS))
    return (fine - coarse) / SAVES


def to_grid(modes, points):
    return torch.fft.irfft(modes, n=points, norm="forward")


def to_modes(u):
    return torch.fft.rfft(u, norm="forward")


def _pad(modes, first, points):
    """Places coefficients that start at one wavenumber into a whole spectrum."""
    return nn.functional.pad(modes, (first, points // 2 + 1 - first - modes.shape[-1]))


class Correction(nn.Module):
    """The filters of all forms, and what they do to a batch of fields."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.channels = CHANNELS[config.form]
        size = dict(dtype=torch.float64)
        # Steep fields differ from smooth ones at the high wavenumbers, so the
        # filters start larger there.
        k = torch.arange(1, KEPT, **size)[:, None] / (KEPT - 1)
        common = torch.randn(self.channels, 1, 2, **size)
        single = torch.randn(self.channels, KEPT - 1, 2, **size)
        self.factors = nn.Parameter((common + 0.3 * single) * k)
        self.high = nn.Parameter(0.1 * torch.randn(TOTAL - KEPT, 2, **size))
        # Without training, the effect on the solver is a plain Euler step.
        self.low = nn.Parameter(torch.tensor([[1.0, 0.0]], **size).repeat(KEPT - 1, 1))
        # The filters are smooth functions of the viscosity. This network is
        # evaluated once per run.
        self.of_nu = nn.Sequential(
            nn.Linear(1, 32, **size), nn.Tanh(),
            nn.Linear(32, 2 * (KEPT - 1) * (self.channels + 1), **size),
        )  # fmt: skip
        if config.form == "pointwise":
            self.inner = nn.Parameter(torch.randn(UNITS, self.channels, **size))
            self.bias = nn.Parameter(0.5 * torch.randn(UNITS, 1, **size))
            self.outer = nn.Parameter(torch.randn(UNITS, 1, **size) / UNITS**0.5)

    def filters(self, nu):
        """Filters of the factors [run, channel, k], of the product and of the effect."""
        varying = 0.1 * self.of_nu(torch.log(nu)[:, None] + 3)
        varying = varying.reshape(len(nu), self.channels + 1, KEPT - 1, 2)
        factors = self.factors.expand(len(nu), -1, -1, -1)
        size = nu[:, None] * SIZE
        if self.config.scaled:
            factors = factors / size[..., None, None]
        else:
            factors = factors + varying[:, :-1]
            size = torch.ones_like(size)
        low = self.low + varying[:, -1]
        high = torch.view_as_complex(self.high) * size
        return tuple(torch.view_as_complex(f.contiguous()) for f in (factors, low)) + (high,)

    def added(self, state, filters):
        """Wavenumbers 32 to 63 from the state, whose first entries are the kept ones."""
        factors, _, high = filters
        grid = CUBIC_GRID if self.config.form == "cubic" else GRID
        z = to_grid(_pad(factors * state[:, None, 1:KEPT], 1, grid), grid)
        if self.config.form == "pointwise":
            x = torch.einsum("hc,bcx->bhx", self.inner, z) + self.bias
            y = (self.outer * x / torch.sqrt(1 + x**2)).sum(dim=1)
            # The added part can be many orders of magnitude smaller than the field.
            # The end of the spectrum gives its size.
            y = y * state[:, KEPT - 8 : KEPT].abs().square().sum(dim=1, keepdim=True).sqrt()
            high = torch.view_as_complex(self.high)
        else:
            y = z[:, 0] * z[:, 1]
            if self.config.form == "cubic":
                y = y * (1 + z[:, 2])
        return high * to_modes(y)[:, KEPT:TOTAL]

    def forward(self, state, filters):
        """The added wavenumbers and the change of the kept ones in one step."""
        added = self.added(state, filters)
        low = to_grid(_pad(state[:, 1:KEPT], 1, GRID), GRID)
        high = to_grid(_pad(added, KEPT, GRID), GRID)
        k = torch.arange(1, KEPT, dtype=torch.float64)
        flux = -0.5j * k * to_modes(high * (2 * low + high))[:, 1:KEPT]
        change = SAVE_EVERY * filters[1] * flux
        return added, nn.functional.pad(change, (1, 0))


def _advance(state, nu):
    """One step of the solver with 96 points, as in cpp/src/burgers.cpp."""
    dt, k = SAVE_EVERY, torch.arange(POINTS // 2 + 1, dtype=torch.float64)
    half = torch.exp(-0.5 * nu[:, None] * k**2 * dt)
    full = half**2
    derivative = -0.5j * k * (k < KEPT)

    def term(s):
        return derivative * to_modes(to_grid(s, POINTS) ** 2)

    s = _pad(state, 0, POINTS)
    a, b = half * s, full * s
    k1 = term(s)
    k2 = term(a + 0.5 * dt * half * k1)
    k3 = term(a + 0.5 * dt * k2)
    k4 = term(b + dt * half * k3)
    return (b + dt / 6 * (full * k1 + 2 * half * (k2 + k3) + k4))[:, :KEPT]


def roll(correction, start, nu, steps):
    """Coefficients [run, time, k] after 1 .. steps steps from the kept ones at the start."""
    filters = correction.filters(nu)
    state = start + 0.5 * correction(start, filters)[1]
    outputs = []
    for _ in range(steps):
        state = _advance(state, nu)
        added, change = correction(state, filters)
        outputs.append(torch.cat([state + 0.5 * change, added], dim=1))
        state = state + change
    return torch.stack(outputs, dim=1)


def _norm(modes):
    """L2 norm of real fields without the mean, up to a constant."""
    return modes.abs().square().sum(dim=-1).sqrt()


def loss_of(error, exact):
    """Error relative to the wavenumbers that the coarse grid misses.

    Smooth fields have almost nothing there. The second term is about the error
    of the time step, which no correction in space should try to remove.
    """
    size = _norm(exact[..., KEPT:]) + FLOOR * _norm(exact)
    return (_norm(error) / size).mean()


def coefficients(u):
    return torch.as_tensor(np.fft.rfft(u, norm="forward")[..., :TOTAL])


def train(u, nu, config, seed):
    """Fit a correction to u[run, time, x]. The weights after the last step are the result."""
    fields, nu = coefficients(u), torch.as_tensor(np.array(nu, dtype=float))
    runs, times = fields.shape[:2]
    settings = IN_SOLVER if config.unroll else ROUND_ONE
    steps, batch = settings["steps"], settings["batch"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        correction = Correction(config)
    draw = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(correction.parameters(), lr=RATE)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    ahead = torch.arange(1, config.unroll + 1)
    losses = []
    start = time.perf_counter()
    for _ in range(steps):
        run = torch.randint(runs, (batch,), generator=draw)
        at = torch.randint(times - config.unroll, (batch,), generator=draw)
        state = fields[run, at]
        if config.unroll:
            exact = fields[run[:, None], at[:, None] + ahead]
            loss = loss_of(roll(correction, state[:, :KEPT], nu[run], config.unroll) - exact, exact)
        else:
            added = correction.added(state, correction.filters(nu[run]))
            loss = loss_of(added - state[:, KEPT:], state)
        optimizer.zero_grad()
        loss.backward()
        # A first bad step through many solver steps could ruin the filters.
        nn.utils.clip_grad_norm_(correction.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        losses.append(loss.detach())
    history = torch.stack(losses)
    if not torch.isfinite(history).all():
        raise RuntimeError(f"training of {config} broke down")
    return correction, {
        "config": asdict(config), "seed": seed, **settings, "rate": RATE,
        "seconds": time.perf_counter() - start,
        "loss": [float(x.mean()) for x in history.split(steps // 20)],
    }  # fmt: skip


def filter_rows(correction, nu):
    """The filters as the C++ program reads them, one row per viscosity."""
    if correction.config.form != "product" or not correction.config.unroll:
        raise ValueError("the C++ program runs only the product inside the solver")
    with torch.no_grad():
        nu = torch.as_tensor(np.atleast_1d(np.asarray(nu, dtype=float)))
        factors, low, high = correction.filters(nu)
        zero = torch.zeros(len(nu), 1, dtype=factors.dtype)
        parts = [zero, factors[:, 0], zero, factors[:, 1], high.expand(len(nu), -1),
                 zero, SAVE_EVERY * low]  # fmt: skip
        return torch.view_as_real(torch.cat(parts, dim=1)).reshape(len(nu), -1).numpy()


def formula_weights():
    """Weights of the inputs of the formula. They were set on training runs."""
    a, first = np.arange(KEPT), 12
    rise = (a - first + 1) / (KEPT - first)
    return np.where(a >= first, (rise * (KEPT - a) / (KEPT - first)) ** 2, 0.0)


def formula_rows(nu):
    """Filters of the control without training, in the same layout.

    For one pole, u_a u_b = 2 i nu u_(a+b). The mean over all pairs with the
    same sum is a product on the grid divided by the sum of the weights.
    """
    nu = np.atleast_1d(np.asarray(nu, dtype=float))
    weights = formula_weights()
    sums = np.zeros(TOTAL)
    products = np.convolve(weights, weights)
    sums[: len(products)] = products
    high = np.divide(1.0, sums[KEPT:], out=np.zeros(TOTAL - KEPT), where=sums[KEPT:] > 0)
    rows = np.empty((len(nu), 3 * KEPT + TOTAL - KEPT), dtype=complex)
    rows[:, : 2 * KEPT] = np.tile(weights, 2)
    rows[:, 2 * KEPT : KEPT + TOTAL] = high / (2j * nu[:, None])
    rows[:, KEPT + TOTAL :] = SAVE_EVERY * (np.arange(KEPT) > 0)
    return rows.view(float)


def solve_corrected(rows, initial, nu, saves=SAVES):
    """Fields u[run, time, x] of the C++ solver with these filters, on the grid of the input."""
    points = initial.shape[-1]
    coarse = resample(initial, POINTS)

    def part(runs):
        with tempfile.TemporaryDirectory() as name:
            files = [Path(name, f"{label}.npy") for label in ("initial", "nu", "filters", "output")]
            for path, array in zip(files, (coarse[runs], nu[runs], rows[runs])):
                np.save(path, np.ascontiguousarray(np.atleast_2d(array), dtype="<f8"))
            try:
                run_program("corrected_solve", *files, SAVE_EVERY, saves, points)
            except RuntimeError as error:
                if "not finite" not in str(error):
                    raise
                if len(runs) == 1:
                    return np.full((1, saves + 1, points), np.nan)
                # The program stops at the first broken run. The others still count.
                return np.concatenate([part(run) for run in np.split(runs, len(runs))])
            return np.load(files[-1]).reshape(len(runs), saves + 1, points)

    # Each part is its own process. The runs are independent.
    parts = np.array_split(np.arange(len(nu)), min(4, len(nu)))
    with ThreadPoolExecutor(4) as pool:
        return np.concatenate(list(pool.map(part, parts)))


def add_to_output(correction, fields, nu):
    """Fields u[run, time, x] with wavenumbers above 31 replaced by predicted ones."""
    modes = np.fft.rfft(fields, norm="forward")
    states = torch.as_tensor(modes[..., :KEPT])
    result = np.zeros_like(modes)
    result[..., :KEPT] = modes[..., :KEPT]
    with torch.no_grad():
        for i, viscosity in enumerate(nu):
            filters = correction.filters(torch.tensor([viscosity], dtype=torch.float64))
            result[i, :, KEPT:TOTAL] = correction.added(states[i], filters).numpy()
    return np.fft.irfft(result, n=fields.shape[-1], norm="forward")


def score_low(prediction, u, nu):
    """Scores over (0, T], for all runs and for those with a low viscosity."""
    low = nu < SPLIT_NU
    values = score(prediction[:, 1:], u[:, 1:]), score(prediction[low, 1:], u[low, 1:])
    # JSON has no infinity. None marks a failed configuration.
    return {k: v if np.isfinite(v) else None for k, v in zip(("score", "low"), values)}


def first_round():
    return [Config(form, scaled, 0) for form in FORMS for scaled in (True, False)]


def second_round():
    return [Config("product", scaled, unroll) for scaled in (True, False) for unroll in UNROLLS]


def finalists(scored):
    """The best configurations that tie with the lowest score. scored holds pairs."""
    limit = TIE * min(value for _, value in scored)
    ties = sorted((pair for pair in scored if pair[1] <= limit), key=lambda pair: pair[1])
    return [config for config, _ in ties[:FINALISTS]]


def _value(x):
    return np.inf if x is None else x


def stops(trials, plain):
    """The stopping rule after round 1."""
    return min(_value(t["exact_input"]["low"]) for t in trials) > plain["128"]["low"]


def run_trial(job):
    """One trial, from its file if it is finished. job is (path, config, data name)."""
    path, config, name = job
    if path.exists():
        record = read_results(path)["data"]
        if record["config"] != asdict(config) or record["data"] != name:
            raise ValueError(f"{path} belongs to another trial")
        return record
    # Several trials run at once, each on one core.
    torch.set_num_threads(1)
    (fitted, fitted_nu), (u, nu) = load_data()[name]
    correction, training = train(fitted, fitted_nu, config, SEED)
    record = {
        "config": asdict(config), "data": name, "training": training,
        "operations_per_step": float(operations_per_step(config)),
        "runs_fitted": len(fitted_nu), "runs_scored": len(nu), "git": provenance(SEED)["git"],
    }  # fmt: skip
    if config.unroll:
        record |= score_low(solve_corrected(filter_rows(correction, nu), u[:, 0], nu, LAST), u, nu)
    else:
        coarse = predict_coarse(u[:, 0], nu, {"points": POINTS, "steps_per_save": 1}, LAST)
        record |= score_low(add_to_output(correction, coarse, nu), u, nu)
        record["exact_input"] = score_low(add_to_output(correction, u, nu), u, nu)
    write_results(path, record, seed=SEED)
    return record


def references():
    """The plain solvers and the formula on the runs that the trials are scored on."""
    result = {}
    for name, (_, (u, nu)) in load_data().items():
        entries = {
            str(n): score_low(
                predict_coarse(u[:, 0], nu, {"points": n, "steps_per_save": 1}, LAST), u, nu
            )
            for n in PLAIN
        }
        entries["formula"] = score_low(solve_corrected(formula_rows(nu), u[:, 0], nu, LAST), u, nu)
        result[name] = entries
    return result


def search(folder, run_all):
    """All rounds. run_all maps run_trial over a list of independent jobs."""
    trials = []

    def run(configs, data="all"):
        first = len(trials) + 1
        if first - 1 + len(configs) > BUDGET:
            raise RuntimeError(f"the budget of {BUDGET} configurations is used up")
        jobs = [(folder / f"trial_{first + i:02}.json", c, data) for i, c in enumerate(configs)]
        done = list(run_all(run_trial, jobs))
        trials.extend(done)
        return done

    plain = references()
    one = run(first_round())
    result = {"references": plain, "trials": trials, "limit": float(work_limit()), "budget": BUDGET}
    if stops(one, plain["all"]):
        return {**result, "stopped": True, "chosen": None}
    configs = second_round()
    scored = list(zip(configs, (_value(t["score"]) for t in run(configs))))
    last = finalists(scored)
    low = [_value(t["score"]) for t in run(last, "low")]
    # If the scores at low viscosity are equal, the other score decides.
    chosen = min(zip(last, low), key=lambda pair: (pair[1], dict(scored)[pair[0]]))[0]
    return {**result, "stopped": False, "chosen": asdict(chosen)}
