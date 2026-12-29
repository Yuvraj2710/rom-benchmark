# FNO for the cylinder flow

The network, the search and the test were fixed before any network was scored on validation data. Earlier trials used a few training runs, to find mistakes and to measure the speed. Errors and scores are those of [cylinder_metrics.md](cylinder_metrics.md).

## Network

A Fourier neural operator in two dimensions, the angle and the logarithm of the radius, applied again and again like the one for the [Burgers equation](fno.md). One call takes the vorticity at a saved time and the Reynolds number, and adds learned changes that give the next few saved times.

- **Grid.** 96 angles and 94 rings instead of the 128 and 281 of the stored fields. The loss from this is measured and reported with the results.
- **Radius.** It is not periodic, so ten rings of zeros are added beyond the outer edge.
- **Place.** Cosine and sine of the angle and the position of the ring are extra inputs. The stream comes from one side, so the flow is not the same in every direction.
- **Scales.** The fluctuations of the vorticity are about a hundred times stronger at the wall than near the outer edge. Each ring is divided by its own typical fluctuation, with a lower limit of one percent of the largest.
- **Loss.** The norm of the velocity error divided by that of the fluctuations, the quantity that the benchmark reports. A loss on the vorticity would mostly see the wall. Unlike in the reported error, the damped part of the wake counts, because later calls start from it.
- **Training.** All training runs on [0, T], Adam with a cosine schedule, batches of 16. The weights after the last epoch are used.

## Search

One seed, 19 configurations, within the budget of 20. No choice is made by hand. The search starts from width 24, 16 modes in the angle, 16 in the radius, 4 layers, a learning rate of 0.002, 8 epochs, 5 saved times per call and one call per training example. It then tries two other values of one setting after the other. After each setting, it goes on with the best configuration so far:

1. learning rate 0.001 and 0.004
2. saved times per call 2 and 10
3. width 16 and 40
4. modes in the angle 12 and 24
5. modes in the radius 10 and 32
6. layers 3 and 5
7. calls per training example 2 and 3
8. epochs 16 and 32
9. half and twice the learning rate chosen by then

This order cannot find settings that help only together. A full grid of eight settings would need thousands of trainings.

## Test

The chosen configuration is trained with the five seeds 2042 to 2046, which no other training uses. All five are tested once on both test splits and all are reported, whatever their validation scores are.
