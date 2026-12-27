# How many training runs are needed

All other results use 256 training runs. This study measures how the error of POD-Galerkin and the FNO changes with 32, 64 and 128. The rules were written before the first training.

## Rules

- **Settings.** Both methods keep the settings chosen with 256 runs ([tuning.md](tuning.md)). Nothing is tuned again and the study chooses nothing, so it uses none of the tuning budget.
- **Subsets.** The training runs are sorted by viscosity and divided into as many equal groups as runs are wanted. One run is drawn at random from each group. Every subset therefore covers the whole range of viscosity.
- **Draws.** Each size has three draws. A draw has its own subset and, for the FNO, its own training seed. The spread over draws contains both effects and does not separate them. With all 256 runs there is only one subset, so POD-Galerkin has one result and the spread of the FNO comes from the seed alone.
- **Equal training length.** With fewer runs the FNO trains for more epochs, so that every training takes 40,000 optimizer steps. With equal epochs, less data would also mean less training.
- **Reference.** The FNOs with 256 runs are the ones trained for version 1.0.0, with the same first three seeds. They are not trained again.
- **Score.** The relative L2 error averaged over (0, T], on the 32 validation runs. This is the tuning score. No test split is used.

## Result

![Error against the number of training runs](figures/training_size.png)

Large markers are means over the draws, small ones are single draws.

Relative L2 error, median and maximum over the validation runs. Each cell lists the draws in the same order, so that the first value of every method belongs to the same subset.

<!-- begin errors -->
| Training runs | Method | Median | Maximum |
|---|---|---|---|
| 32 | POD-Galerkin | 8.4e-05, 2.9e-05, 2.9e-05 | 1.3e-02, 9.9e-03, 6.7e-03 |
| 32 | Projection (best possible) | 7.8e-05, 2.8e-05, 2.8e-05 | 1.2e-02, 9.3e-03, 6.2e-03 |
| 32 | FNO | 3.7e-03, 3.1e-03, 2.6e-03 | 2.2e-02, 3.1e-02, 3.0e-02 |
| 64 | POD-Galerkin | 4.8e-05, 5.5e-05, 8.8e-05 | 6.4e-03, 5.8e-03, 7.6e-03 |
| 64 | Projection (best possible) | 4.7e-05, 5.3e-05, 8.5e-05 | 5.9e-03, 5.4e-03, 7.0e-03 |
| 64 | FNO | 8.3e-04, 8.1e-04, 1.1e-03 | 8.6e-03, 6.3e-03, 7.9e-03 |
| 128 | POD-Galerkin | 6.9e-05, 6.8e-05, 8.0e-05 | 5.7e-03, 7.3e-03, 9.6e-03 |
| 128 | Projection (best possible) | 6.5e-05, 6.4e-05, 7.8e-05 | 5.2e-03, 6.7e-03, 8.9e-03 |
| 128 | FNO | 4.1e-04, 5.1e-04, 4.7e-04 | 4.8e-03, 8.9e-03, 4.9e-03 |
| 256 | POD-Galerkin | 7.6e-05 | 7.8e-03 |
| 256 | Projection (best possible) | 7.4e-05 | 7.2e-03 |
| 256 | FNO | 2.6e-04, 3.0e-04, 2.7e-04 | 3.6e-03, 3.4e-03, 4.3e-03 |
<!-- end errors -->

- **The FNO needs the data.** Its error falls with every doubling. At each size, the worst draw has a lower median than the best draw of the next smaller size. From 32 to 256 runs the median falls by about a factor of ten.
- **The gain has not stopped at 256 runs.** The step from 128 to 256 is the smallest, but still clear. More runs would probably lower the error of the FNO further. This was not measured.
- **POD-Galerkin does not need the data for its typical error.** Its median does not fall with more runs. The mean over draws even rises slightly, but the draws with 32 runs differ from each other by more than the sizes do. Two of them even have a lower median than all 256 runs. The reason for that was not investigated.
- **With 32 runs POD-Galerkin is more accurate than the FNO with 256,** for the median of every draw. For the worst run this does not hold: there the FNO with 256 runs is better, also than POD-Galerkin with 256.
- **The error of POD-Galerkin is that of its basis at every size.** It stays close to the projection, as in the main results.

This fits the difference between the methods. POD-Galerkin takes the equation as given and needs data only to choose its modes, which for these fields are close to Fourier modes ([pod.md](pod.md)). The FNO must learn the equation from examples.

### The FNO with little data learns its examples

<!-- begin loss -->
| Training runs | Epochs | Loss after the last epoch |
|---|---|---|
| 32 | 800 | 8.2e-06, 7.3e-06, 6.6e-06 |
| 64 | 400 | 8.6e-06, 8.5e-06, 8.9e-06 |
| 128 | 200 | 9.8e-06, 9.6e-06, 9.7e-06 |
| 256 | 100 | 1.1e-05, 1.0e-05, 1.0e-05 |
<!-- end loss -->

The loss is the relative error of a single step on the training pairs. It is lowest where the error on new runs is highest. The networks with few runs are therefore not short of training. They fit their own runs better and new runs worse, which is overfitting.

## What this cannot show

- The settings were tuned with 256 runs. Smaller sets might do better with their own tuning, for example with a smaller or shorter trained FNO, so this study may show them as worse than they need to be.
- The 256-run FNO was itself chosen by its score on these validation runs, although with another seed. This may favour the largest size slightly.
- The validation viscosities lie inside the training range. The study says nothing about lower viscosities.
