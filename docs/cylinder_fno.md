# FNO for the cylinder flow

The test was fixed before any network was scored on validation data. The search and the loss were changed once, after two trainings ([below](#the-search-that-was-stopped)). Errors and scores are those of [cylinder_metrics.md](cylinder_metrics.md).

## Network

A Fourier neural operator in two dimensions, the angle and the logarithm of the radius, applied again and again like the one for the [Burgers equation](fno.md). One call takes the vorticity at a saved time and the Reynolds number, and adds learned changes that give the next few saved times.

- **Grid.** 96 angles and 94 rings instead of the 128 and 281 of the stored fields. The loss from this is measured and reported with the results.
- **Radius.** It is not periodic, so ten rings of zeros are added beyond the outer edge.
- **Place.** Cosine and sine of the angle and the position of the ring are extra inputs. The stream comes from one side, so the flow is not the same in every direction.
- **Scales.** The fluctuations of the vorticity are about a hundred times stronger at the wall than near the outer edge. Each ring is divided by its own typical fluctuation, with a lower limit of one percent of the largest.
- **Loss.** The sum of two relative errors. The first is the norm of the velocity error divided by that of the fluctuations, the quantity that the benchmark reports. Unlike in the reported error, the damped part of the wake counts, because later calls start from it. The second is the root mean square error of the vorticity, with each ring divided by its scale.
- **Training.** All training runs on [0, T], Adam with a cosine schedule, batches of 16. The weights after the last epoch are used.

## Search

One seed and 17 configurations. With the two of the first search, that is 19 of the budget of 20. No choice is made by hand. The search starts from width 24, 16 modes in the angle, 16 in the radius, 4 layers, a learning rate of 0.002, 8 epochs, 5 saved times per call and two calls per training example. It then tries two other values of one setting after the other. After each setting, it goes on with the best configuration so far:

1. learning rate 0.001 and 0.004
2. calls per training example 3 and 4
3. saved times per call 2 and 10
4. width 16 and 40
5. modes in the angle 12 and 24
6. modes in the radius 10 and 32
7. layers 3 and 5
8. epochs 16 and 32

This order cannot find settings that help only together. A full grid of eight settings would need thousands of trainings.

## The search that was stopped

A first search had only the velocity in its loss and trained on single calls. Its first two networks predicted one call with an error of about 0.07, but their predictions blew up when repeated over [0, T], with scores of 3.5e9 and 2.1e5. The velocity depends on the vorticity through an integral, so small structures of the vorticity hardly change it, and the network was free to get them wrong.

The search was stopped, since ranking networks that all blow up says little about the settings. Four short trainings then compared remedies. They were fitted to 48 of the training runs and judged on the other 16. No validation data was used for this.

- The vorticity in the loss, single calls: blows up.
- Velocity alone, three calls: blows up.
- Both terms, two or three calls: stays bounded over [0, 2T].

Both changes were therefore made, and the search was started again. The two trainings count towards the budget and are recorded in [results/cylinder_fno_stopped.json](../results/cylinder_fno_stopped.json).

## Test

The chosen configuration is trained with the five seeds 2042 to 2046, which no other training uses. All five are tested once on both test splits and all are reported, whatever their validation scores are.

## Search result

<!-- begin search -->
|  | Learning rate | Calls per example | Saved times per call | Width | Modes, angle | Modes, radius | Layers | Epochs | Million parameters | Score | Minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.002 | 2 | 5 | 24 | 16 | 16 | 4 | 8 | 2.3 | 0.413 | 9 |
| 2 | 0.001 | 2 | 5 | 24 | 16 | 16 | 4 | 8 | 2.3 | 0.612 | 9 |
| 3 | 0.004 | 2 | 5 | 24 | 16 | 16 | 4 | 8 | 2.3 | 0.383 | 10 |
| 4 | 0.004 | 3 | 5 | 24 | 16 | 16 | 4 | 8 | 2.3 | 0.368 | 15 |
| 5 | 0.004 | 4 | 5 | 24 | 16 | 16 | 4 | 8 | 2.3 | 0.350 | 17 |
| 6 | 0.004 | 4 | 2 | 24 | 16 | 16 | 4 | 8 | 2.3 | 0.397 | 19 |
| 7 | 0.004 | 4 | 10 | 24 | 16 | 16 | 4 | 8 | 2.3 | 0.158 | 14 |
| 8 | 0.004 | 4 | 10 | 16 | 16 | 16 | 4 | 8 | 1.0 | 0.186 | 11 |
| 9 | 0.004 | 4 | 10 | 40 | 16 | 16 | 4 | 8 | 6.4 | 0.108 | 23 |
| 10 | 0.004 | 4 | 10 | 40 | 12 | 16 | 4 | 8 | 4.8 | 0.109 | 22 |
| 11 | 0.004 | 4 | 10 | 40 | 24 | 16 | 4 | 8 | 9.5 | 0.109 | 24 |
| 12 | 0.004 | 4 | 10 | 40 | 16 | 10 | 4 | 8 | 3.9 | 0.149 | 23 |
| 13 | 0.004 | 4 | 10 | 40 | 16 | 32 | 4 | 8 | 12.9 | 0.102 | 28 |
| 14 | 0.004 | 4 | 10 | 40 | 16 | 32 | 3 | 8 | 9.7 | 0.150 | 22 |
| 15 | 0.004 | 4 | 10 | 40 | 16 | 32 | 5 | 8 | 16.1 | 0.096 | 32 |
| 16 | 0.004 | 4 | 10 | 40 | 16 | 32 | 5 | 16 | 16.1 | 0.036 | 64 |
| 17 | 0.004 | 4 | 10 | 40 | 16 | 32 | 5 | 32 | 16.1 | 0.028 | 130 |
<!-- end search -->

<!-- begin chosen -->
Chosen: learning rate 0.004, calls per example 4, saved times per call 10, width 40, modes, angle 16, modes, radius 32, layers 5, epochs 32. Each final training took 2.2 hours on average, on the GPU of an Apple M3 that was also used by other programs. The validation scores of the five seeds are 0.026 to 0.029.
<!-- end chosen -->

- **Fewer, larger steps helped most.** With ten saved times per call, 25 calls cover the 100 time units of a run instead of 50 or more. Each call then has more to learn, but errors are passed on less often. It also makes the rollouts in training twice as long, so the two effects cannot be told apart.
- **Training length came next.** Going from 8 to 16 epochs lowered the score by a factor of 2.7.
- **The search ended at its limits.** The learning rate, the calls per example, the saved times per call, the width, the modes in the radius, the layers and the epochs are the largest values tried. A larger network trained for longer would probably be better. Each configuration was trained once, so small differences in the table mean little.

## Test result

Errors as in [cylinder_linear.md](cylinder_linear.md#test-result), median and maximum over the 32 runs of a split. For the FNO, the median is given as mean and standard deviation over the five seeds, and the maximum is the worst run of any seed. "Exact fields on its grid" are the true fields, moved to the 96 angles and 94 rings of the network and back. This is the error of the grid alone.

<!-- begin errors -->
| Reynolds number | Method | Velocity, [0, T] | Velocity, (T, 2T] | Strouhal number | Mean drag | Lift amplitude |
|---|---|---|---|---|---|---|
| Interpolation | FNO | 0.03 ± 0.0007 / 0.15 | 0.036 ± 0.001 / 0.22 | 0.0015 ± 0.0004 / 0.016 | 0.028 ± 0.009 / 0.12 | 0.046 ± 0.01 / 1 |
| Interpolation | Exact fields on its grid | 0.016 / 0.023 | 0.016 / 0.025 | 2.7e-08 / 7e-07 | 0.0012 / 0.005 | 0.0012 / 0.0029 |
| Interpolation | POD-Galerkin | 0.021 / 0.057 | 0.051 / 0.17 | 0.0011 / 0.0028 | 0.0025 / 0.013 | 0.019 / 0.078 |
| Extrapolation | FNO | 0.17 ± 0.01 / 0.51 | 0.56 ± 0.04 / 1.6 | 0.0072 ± 0.003 / 0.027 | 0.064 ± 0.04 / 0.31 | 0.11 ± 0.03 / 0.27 |
| Extrapolation | Exact fields on its grid | 0.029 / 0.035 | 0.034 / 0.042 | 4.2e-07 / 1.6e-06 | 0.0085 / 0.012 | 0.0042 / 0.0053 |
| Extrapolation | POD-Galerkin | 0.13 / 0.25 | 1.2 / 1.9 | 0.033 / 0.066 | 0.096 / 0.14 | 0.028 / 0.043 |
<!-- end errors -->

- **Inside the training range the FNO is about as good as POD-Galerkin.** Its typical velocity error is higher up to T and lower after it. Its worst runs are less accurate in both. Its predictions follow the shedding for twice the time that they were trained on, although no equation is built in. Its typical velocity error is about twice that of its grid, so a finer grid could help too.
- **Above the training range it is better than POD-Galerkin after T, but not good.** Its shedding frequency is closer to the true one. The errors grow steadily with the distance from the training range, and near Re = 180 they exceed that of the mean flow for both methods.
- **No prediction broke,** in 320 test runs. In the trials above, networks stayed bounded only with both the training on several calls and the vorticity in the loss.
- **It gets the forces wrong more often than the velocity.** Inside the training range, the typical errors of drag and lift are larger than those of POD-Galerkin, and the lift is up to about twice too large. Above it, the FNO has the better drag and the worse lift.

## Why the lift is wrong at low Reynolds numbers

The largest lift errors all occur at the lower end of the training range, in every network. This was examined on validation runs. The table shows the amplitude of the lift on (T, 2T] and of its two parts. For the networks it gives the mean and the range over the seeds.

<!-- begin lift -->
| Re | Lift | FNO | From pressure | FNO | From friction | FNO |
|---|---|---|---|---|---|---|
| 62.5 | 0.132 | 0.235 (0.227 to 0.246) | 0.112 | 0.218 (0.209 to 0.229) | 0.022 | 0.023 (0.023 to 0.023) |
| 77.5 | 0.221 | 0.251 (0.242 to 0.263) | 0.191 | 0.226 (0.216 to 0.238) | 0.034 | 0.033 (0.033 to 0.034) |
| 92.5 | 0.299 | 0.298 (0.295 to 0.302) | 0.262 | 0.264 (0.261 to 0.268) | 0.042 | 0.041 (0.041 to 0.042) |
| 107.5 | 0.353 | 0.335 (0.330 to 0.342) | 0.312 | 0.297 (0.292 to 0.303) | 0.046 | 0.046 (0.046 to 0.046) |
| 122.5 | 0.405 | 0.389 (0.383 to 0.397) | 0.360 | 0.347 (0.342 to 0.354) | 0.050 | 0.050 (0.050 to 0.050) |
| 137.5 | 0.462 | 0.449 (0.441 to 0.460) | 0.415 | 0.404 (0.395 to 0.413) | 0.053 | 0.053 (0.053 to 0.053) |
<!-- end lift -->

The part from friction is right, and the part from pressure is not. Friction depends on the vorticity at the wall. The pressure there depends on the derivative of the vorticity across the wall, which small errors in the first rings change a lot. Neither term of the loss measures this derivative. The same true fields on the grid of the network give the right lift, so the grid is not the reason. A term for the forces in the loss might help, but this was not tried.

The lesson is general: a small error in the velocity does not imply a small error in the forces.
