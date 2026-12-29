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
