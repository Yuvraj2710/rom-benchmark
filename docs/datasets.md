# Datasets

## Initial conditions

Each initial field is a sum of the modes k = 1 to 10. The cosine and sine coefficients are independent normal numbers with standard deviation exp(-(k/3)^2 / 2), and the field is then scaled to a maximum absolute value of one.

- The scaling matters for the extrapolation test. Burgers depends on the ratio of amplitude times length to viscosity, not on viscosity alone. With random amplitudes, a weak field at low viscosity would be equivalent to a strong field at a higher one, and a test meant as extrapolation could fall inside the training range. With fixed amplitude and domain length, viscosity alone sets this ratio.
- The mean is zero. A nonzero mean only moves the solution at constant speed (Galilean invariance), so this restriction removes a kind of transport that is hard for linear-subspace methods. It is a limitation of the benchmark.
- Every field has its own random stream, named by a seed, a split number and an index. Adding fields does not change the existing ones.
- The random numbers come from `std::mt19937_64` seeded by `std::seed_seq`, whose output the C++ standard fixes. The conversion to normal numbers (Box-Muller) is written out, because the standard library's own version differs between platforms.
