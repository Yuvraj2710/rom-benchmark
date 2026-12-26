# Project rules

The reader is someone in computational fluid mechanics who will check whether the numbers can be trusted. Every rule below serves that reader.

## Honesty

- Never invent or estimate a number. Every number in the README and every figure comes from a script in this repository that reads files in `results/`. README tables are generated, not typed.
- Fix random seeds. Every results file records its seed, library versions, compiler and hardware.
- Report negative results. If a method fails, show it and explain it.
- Do not tune on test data. Every method gets a documented, comparable tuning budget, and all tuning uses the validation set.
- If a request is physically or statistically questionable, say so before implementing it.
- If a fact is uncertain (an equation, a library API, a published result), check the source. Cite papers by author, title and year, and only when certain they exist.

## Languages

- C++17 with CMake and Eigen: full-order solver, data generation, POD-Galerkin online phase and timing. Tests use Catch2 through ctest.
- Python 3.12 or newer: POD basis (NumPy SVD, checked against scikit-learn PCA), DMD (own implementation, checked against PyDMD), FNO in PyTorch with own spectral layers, metrics and plots. Tests use pytest.
- No other languages.
- The two sides exchange `.npy` files, described in [docs/data_format.md](docs/data_format.md).

## Stages

Work on one stage at a time and stop for review after each. The review summary states what was verified, what was not, and the open risks.

0. Setup: build, tests and CI.
1. Data: verified solver for the 1D viscous Burgers equation, and reproducible datasets.
2. POD-Galerkin and DMD.
3. FNO, with at least five training seeds and the spread reported.
4. Comparison, cost tables, failure analysis and limitations.
5. Optional 2D cylinder flow. Not started without explicit approval.

## Data

- Never commit large data files. A script regenerates them.
- No dataset is used before the solver that produced it has passed its verification tests.

## Style

- Small commits, one logical change each, and each one passes the tests.
- Plain prose in the README and docs. No em dashes, emojis or marketing language.
- Code comments explain why, not what. Functions are small and tested.
