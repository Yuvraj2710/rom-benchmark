# Fourier neural operator

[fno.py](../python/rom_benchmark/fno.py) implements the one-dimensional Fourier neural operator (Li, Kovachki, Azizzadenesheli, Liu, Bhattacharya, Stuart and Anandkumar, "Fourier Neural Operator for Parametric Partial Differential Equations", 2020). The spectral layers are written here and not taken from a library.

## The network

1. A pointwise linear map lifts the two input channels, the field u(x) and the viscosity, to `width` channels.
2. Each of the `layers` Fourier layers adds two linear maps. One multiplies the lowest `modes` Fourier coefficients, counting the mean, by a learned complex matrix per mode and drops all others. The other is a pointwise linear map. A GELU activation follows every layer except the last.
3. A pointwise network with one hidden layer of 2 `width` channels maps back to a single field.

The viscosity is a constant channel, scaled linearly so that the training range [0.02, 0.10] becomes [-1, 1]. The low viscosities of the extrapolation test lie outside this interval, between -1.25 and -1.

## No position input

The original network also receives the coordinate x. Here it is left out on purpose. The equation has no preferred position on a periodic domain, so shifting the initial field must shift the solution. Without the coordinate the network has this property exactly, and a test checks it. This gives the network knowledge about the problem that it would otherwise have to learn.

## What the tests show

- A spectral layer agrees with explicit sums over grid points and modes that use no FFT, on even and odd grids.
- A spectral layer represents an exact derivative when given the right weights.
- For fields that the grid resolves, a spectral layer gives the same values at every resolution.
- The whole network is consistent across resolutions but not identical. The activation creates high modes, which alias on a coarse grid. For a smooth field the difference disappears quickly when the grid is refined.
- Gradients agree with finite differences.

The parameter count reports real numbers, so a complex weight counts as two. The imaginary weights of the mean mode are included although they have no effect on a real field.

## Training

[training.py](../python/rom_benchmark/training.py) trains the network to advance a field by one saved time, 0.02. Every pair of neighbouring snapshots on [0, T] of the `train` split is one example.

- **Change instead of field.** The network predicts the change over the step, scaled by the root mean square change in the training data. The field changes by about one percent per step, so a network that predicted the field itself would spend its accuracy on reproducing its input.
- **Loss.** The mean relative L2 error of the next field, the same measure that the benchmark reports.
- **Optimizer.** Adam with batches of 64 pairs and a cosine schedule that lowers the learning rate to zero.
- **Grid.** Training and prediction use 512 points, every second point of the stored grid. The training fields have no content above mode 256 beyond 1e-9. Predictions are interpolated back to the stored grid by trigonometric interpolation, so every method is measured on the same points.
- **Selection.** The weights after the last epoch are the result. Validation data is not used inside a run, only to choose between configurations as described in [tuning.md](tuning.md).
- **Randomness.** One seed sets the initial weights and the order of the batches. Repeating a seed gives identical weights on the CPU. A GPU does not guarantee this.

Each run records its configuration, seed, device, number of parameters, optimizer steps, training time and loss per epoch.

## Prediction

The model starts from the initial field and is applied to its own output, 100 times to reach T and 200 times to reach 2T. It never sees a later snapshot of the run it predicts. Errors therefore accumulate, and a small one-step loss does not guarantee a small error after many steps. The model is not told that the mean of the field is conserved or that its energy must fall.

## Conserving the mean and penalising energy errors

The equation keeps the mean of the field constant, and its energy can only fall. The network of version 1.0.0 is told neither. Two settings change this. Both are off in all results of version 1.0.0.

- **`conserve_mean`** subtracts the mean of the predicted change. The mean of the field then stays constant up to rounding, whatever the weights are.
- **`energy_weight`** adds the relative energy error of the predicted field, times this weight, to the loss. This rewards a correct energy but does not enforce one. A small change of the energy can also be bought with a larger error of the field, so both errors have to be reported.

Whether they lower the error has not been measured yet.

## Training on rollouts

The network is trained on single calls and then applied to its own output many times. `calls_per_example` lets training do the same: the network is called that many times in a row, each time on its own last output, and the loss is the mean over all predicted times. The gradient passes through all calls. All results of version 1.0.0 use one call.

- **Same number of optimizer steps, not the same work.** The training time grows in proportion to the number of calls. The time per prediction does not change.
- **The gain may be small.** The errors of the published network add up over a run but are not amplified ([failures.md](failures.md)), and a rollout helps most against errors that grow.

Whether this changes the accuracy has not been measured yet.

## Several saved times per call

`saves_per_call` sets how many saved times one call predicts. All results of version 1.0.0 use one. With more, the last layer has one output channel per time, and the next call starts from the last predicted field.

- **Same training length.** The network takes as many optimizer steps as one with a single time, although slightly fewer fields can serve as a start.
- **Scale and loss.** Each predicted time has its own scale, because later fields differ more from the start. The loss is the mean over the predicted times.
- **Cost.** A call costs almost the same, so the work per run falls nearly in proportion to the number of calls. The interpolation to the output grid stays the same.

Whether this changes the accuracy has not been measured yet.

## Tuning

[fno_tuning.py](../python/rom_benchmark/fno_tuning.py) tries 20 configurations, the budget that every method has.

| Setting | Values |
|---|---|
| Width | 32, 48, 64 |
| Modes | 16, 32, 64 |
| Layers | 3, 4, 5 |
| Initial learning rate | 0.001, 0.002, 0.004 |
| Epochs | 25, 50, 100 |

All combinations would need 243 trainings. The 20 that are tried are a random design, drawn from a fixed seed before any training, in which each value of a setting appears six or seven times. No result influences what is tried next. Every configuration is trained once with the same seed and scored by its rollout over [0, T] of the validation runs, with the score that POD-Galerkin uses.

A design this sparse finds a good configuration, not the best one. The chosen configuration may also owe part of its score to its seed, which is why the final result uses new seeds.

```sh
uv run --locked --extra fno python scripts/tune_fno.py
```

### Result

<!-- begin fno chosen -->
Chosen: width 48, 32 modes, 5 layers, learning rate 0.001, 100 epochs. The search took 3.2 hours on the GPU of an Apple M3. The load average was 133 before and 79 after it, on 8 cores.
<!-- end fno chosen -->

The table is generated from [results/tuning_fno.json](../results/tuning_fno.json). The score is the median over validation runs of the relative L2 error averaged over [0, T].

<!-- begin fno tuning -->
| Width | Modes | Layers | Learning rate | Epochs | Parameters | Score | Training time (s) |
|---|---|---|---|---|---|---|---|
| 48 | 32 | 5 | 0.001 | 100 | 753985 | 3.03e-04 | 1516 |
| 64 | 64 | 3 | 0.001 | 50 | 1593985 | 3.05e-04 | 483 |
| 32 | 64 | 3 | 0.002 | 100 | 398657 | 3.44e-04 | 653 |
| 32 | 32 | 3 | 0.001 | 50 | 202049 | 3.58e-04 | 262 |
| 32 | 32 | 5 | 0.001 | 100 | 335233 | 3.79e-04 | 786 |
| 64 | 32 | 5 | 0.002 | 100 | 1340161 | 4.06e-04 | 1439 |
| 64 | 64 | 4 | 0.002 | 25 | 2122433 | 4.21e-04 | 287 |
| 48 | 64 | 5 | 0.002 | 50 | 1491265 | 4.23e-04 | 643 |
| 64 | 64 | 4 | 0.001 | 25 | 2122433 | 4.34e-04 | 318 |
| 48 | 32 | 3 | 0.002 | 25 | 454369 | 4.97e-04 | 251 |
| 64 | 32 | 4 | 0.004 | 50 | 1073857 | 5.39e-04 | 584 |
| 48 | 64 | 3 | 0.004 | 25 | 896737 | 5.82e-04 | 209 |
| 48 | 32 | 5 | 0.004 | 100 | 753985 | 6.48e-04 | 1163 |
| 48 | 16 | 4 | 0.001 | 50 | 309265 | 1.01e-03 | 698 |
| 32 | 16 | 3 | 0.001 | 100 | 103745 | 1.05e-03 | 517 |
| 64 | 16 | 4 | 0.004 | 50 | 549569 | 1.28e-03 | 669 |
| 48 | 16 | 5 | 0.002 | 25 | 385345 | 1.30e-03 | 284 |
| 32 | 16 | 3 | 0.004 | 50 | 103745 | 1.39e-03 | 249 |
| 32 | 16 | 4 | 0.002 | 25 | 137569 | 1.43e-03 | 196 |
| 32 | 16 | 4 | 0.004 | 25 | 137569 | 1.54e-03 | 150 |
<!-- end fno tuning -->

- **The first two scores are too close to rank.** They differ by less than one percent, and each configuration was trained with a single seed. The rule of [tuning.md](tuning.md) takes the lowest score, so the first one is used. The second needs about a third of the training time.
- **Sixteen modes are too few.** Every configuration with 16 modes scored worse than every configuration with more.
- **The largest number of epochs was chosen.** Longer training might lower the error further. The range was fixed in advance and is not extended after seeing the result.
- **A lower training loss does not mean a better rollout.** The configuration with the lowest loss after its last epoch did not get the best score, because the loss measures one step and the score measures the accumulated error.
- **The training times are not clean measurements.** Other programs were using the machine, as the load average shows. The scores are not affected by this.

The results on the test splits are in [fno_results.md](fno_results.md).
