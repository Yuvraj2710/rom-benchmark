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
