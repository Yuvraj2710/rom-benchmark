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
