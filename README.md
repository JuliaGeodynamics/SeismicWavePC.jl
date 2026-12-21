[![CI](https://github.com/JuliaGeodynamics/SeismicWavePC.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/JuliaGeodynamics/SeismicWavePC.jl/actions/workflows/CI.yml)
[![Docs stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://juliageodynamics.github.io/SeismicWavePC.jl/stable/)
[![Docs dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://juliageodynamics.github.io/SeismicWavePC.jl/dev/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24603603.svg)](https://doi.org/10.5281/zenodo.24603603)


**Seismic wave propagation and full-waveform inversion (FWI) in 2D and 3D visco-elastic media, in pure Julia, on CPUs, GPUs and MPI clusters.**

![Waves through the magmatic system below Unzen](docs/src/assets/Unzen_2D_waves_10m.gif)

![Seismograms of the Unzen example](docs/src/assets/Unzen_2D_seismograms_10m.png)

*A Mw 3 earthquake (Brune source, frequencies up to ~20 Hz) below Unzen, through the temperature field of a
[MagmaThermoKinematics.jl](https://github.com/boriskaus/MagmaThermoKinematics.jl) model with MAGEMin velocities (white lines:
more than 10 % melt). Stations above the partially molten region (shaded) record weaker S waves and a longer coda. The
waves are computed on a 10 m grid (10 million cells, 23 400 time steps) in 2.2 minutes on a laptop GPU (Apple Metal); the
[example](examples/MagmaThermoKinematics/Unzen_2D.jl) runs the same setup on a 100 m grid.*

### The same model with the curvilinear SBP-SAT solver

![Waves below Unzen on a curvilinear grid](docs/src/assets/Unzen_2D_waves_10m_curvilinear.gif)

![Seismograms of the Unzen example on a curvilinear grid](docs/src/assets/Unzen_2D_seismograms_10m_curvilinear.png)

*The Unzen model above, computed with the curvilinear solver: a terrain-following mesh whose top row is the free surface of
the MTK model, and summation-by-parts (SBP) finite differences with simultaneous approximation terms (SAT) for the free
surface and the PML boundaries. The topography is resolved at the 10 m node spacing instead of as a staircase of cells
(4001 × 2124 nodes, 32 926 time steps, 3.7 minutes on Apple Metal). Fluids must be whole layers of its mesh (oceans): the partially
molten mush that the staggered run above treats as fluid has an S-wave velocity of 1 km/s here, which changes mainly the coda
above the magmatic system ([example](examples/MagmaThermoKinematics/Unzen_2D_10m_curvilinear.jl)).*

SeismicWavePC.jl simulates seismic waves through any model built with
[GeophysicalModelGenerator.jl](https://github.com/JuliaGeodynamics/GeophysicalModelGenerator.jl) and computes exact misfit
gradients for full-waveform inversion. It started as a Julia port of [OpenSWPC](https://openswpc.github.io) (Maeda et al.,
2017), whose seismograms it reproduces to round-off, and has grown well beyond it.

- **Visco-elastic waves** in 2D (P-SV, SH) and 3D, with topography, oceans, constant Q, VTI anisotropy (Thomsen
  parameters), and PML (or multiaxial PML) absorbing boundaries;
  sources and receivers at the grid cells (as OpenSWPC) or anywhere in between (sinc interpolation), grids that are
  finer near the surface (stretched in depth), and teleseismic P, SV and SH plane waves at any angle and backazimuth
  (injected exactly along a box in a layered background).
- **Topography on curvilinear grids:** a terrain-following mesh with the free surface exactly on the topography and grid
  lines along interfaces (e.g. the Moho), simulated with provably stable summation-by-parts (SBP) finite differences (the
  boundary-optimized upwind operators of Mattsson et al. from SummationByPartsOperators.jl, boundary and interface conditions
  as simultaneous approximation terms); 2D and 3D, with oceans, attenuation, VTI anisotropy, PML, gradients and Born modelling, on
  GPUs and MPI. Meshes from GMG (`curvilinear_grid`) or `curvilinear_mesh`.
- **Fluid pockets on curvilinear grids (`sbp = :staggered`):** staggered SBP 2/1 operators in energy form (as MechanicsSBP),
  stable on any mesh and for any material, so fluid bodies such as magma chambers or sills need not be whole layers of the
  mesh (the default operators need fluids as whole layers, e.g. oceans). Second order; 2D P-SV and SH and 3D, with
  attenuation, VTI and TTI anisotropy, point sources, teleseismic waves (all types, injected along a box), stations,
  wavefield snapshots, snapshot planes (netCDF) and checkpoints, on CPUs and GPUs, and MPI (bit for bit as one
  process with the same `dt`; GPUs with MPI not yet tested), Born modelling and misfit gradients (one process; also
  with teleseismic waves). Absorbing impedance boundaries, a sponge, or an experimental PML / M-PML (`absorber = :pml`,
  `:mpml`: on a flat model 0.1–0.5 % reflections (M-PML 3–6 %) against 10–20 % of the sponge, 0.5 % with a hill over a flat
  bottom; a curved bottom or topography within `na` nodes of the sides costs it its advantage; unstable cases stop with an
  error; no misfit gradients).
- **Acoustic waves (`wave = :acoustic`):** pressure and velocity only, on the staggered grid and both curvilinear solvers,
  2D and 3D: about 1.3–5× faster per step than the elastic solvers (up to about 8× on the staggered grid in 3D on the
  CPU), with 40–60 % of their device memory in 3D (see Performance),
  with explosions, forces, teleseismic and plane P waves, PML, MPI, GPUs, Born modelling, reciprocal Green's functions and
  misfit gradients (also with teleseismic waves).
- **Fast everywhere:** Julia threads (faster than OpenSWPC), GPUs from NVIDIA, AMD and Apple, and MPI for several GPUs or nodes.
- **Any GMG model:** geology tools, geographic data, thermal models
  ([MagmaThermoKinematics.jl](https://github.com/boriskaus/MagmaThermoKinematics.jl)), phase diagrams
  ([MAGEMin](https://github.com/ComputationalThermodynamics/MAGEMin_C.jl)), random media.
- **Full-waveform inversion (FWI):** exact adjoint-state gradients of least-squares, travel-time or custom misfits with
  respect to the model (`rho`, `vp`, `vs`, `Qp`, `Qs`) and the sources, for several shots, at the cost of about 5
  simulations, on CPUs, GPUs and MPI; reverse-time migration (RTM) with illumination compensation; Born modelling
  (the exact Jacobian J δm, the transpose of the gradient) for Gauss-Newton and least-squares migration.
- **Deterministic and Bayesian FWI** with Optim.jl (L-BFGS), Turing.jl and AdvancedHMC.jl (Hamiltonian Monte Carlo), and
  other Julia packages.
- **Live output:** plot or film the waves while the simulation runs; SAC and netCDF files for OpenSWPC users.
- **SAC files for receiver functions:** radial and transverse components, ray parameter, station and event coordinates
  from the model projection, read by ObsPy and other SAC codes; recorded SAC data as the observed seismograms of
  inversions (`read_seismograms`).

## 3D: magmatic system below an Unzen-like volcano

![Waves below an Unzen-like volcano](docs/src/assets/Unzen_3D.gif)

*A Mw 4 earthquake below an Unzen-like volcano. The magmatic system is a temperature field (a geotherm plus Gaussian
anomalies) turned into velocities and melt with MAGEMin; orange marks partially molten rock
([example](examples/MagmaThermoKinematics/Unzen_3D.jl)).*

## Installation

SeismicWavePC is a registered Julia package (Julia 1.10 or newer):
```julia
julia> ]
pkg> add SeismicWavePC
```
For the development version (newer than the latest release) use `pkg> add SeismicWavePC#main`.
Start Julia with `julia -t auto` to use all cores; for GPUs add `CUDA`, `AMDGPU` or `Metal`. See the
[installation page](https://juliageodynamics.github.io/SeismicWavePC.jl/dev/installation/) for GPUs, MPI and the examples.

## Example

```julia
using SeismicWavePC, GeophysicalModelGenerator

x, z = range(-10, 10, length=400), range(-8, 2, length=201)           # 2D model [km], z up
X, _, Z = xyz_grid(x, 0, z)
air = Z .> exp.(-(X ./ 2) .^ 2)                                       # air above a 1 km high hill
model = CartData(X, zero(X), Z, (; rho=ifelse.(air, 1.0, 2700.0), vp=ifelse.(air, 0.0, 5.5), vs=ifelse.(air, 0.0, 3.2)))

source   = DoubleCoupleSource(-3.0, 0.0, -4.0; Mw=3.5, strike=0, dip=45, rake=90, trise=0.4)
stations = [Station("S$i", xs, 0.0, 0.0; surface=true) for (i, xs) in enumerate(-8:2:8)]
result   = simulate(model; dt=0.004, nt=1500, sources=source, stations)     # backend=CUDABackend() for a GPU

J, gradient = misfit_gradient(model, observed; dt=0.004, nt=1500, sources=source)   # observed: recorded Seismograms
```

## Documentation

The [documentation](https://juliageodynamics.github.io/SeismicWavePC.jl/dev/) covers models, sources, GPUs and MPI, gradients,
inversion with Turing, AdvancedHMC and Optim, the [examples](https://juliageodynamics.github.io/SeismicWavePC.jl/dev/examples/)
(3D volcanoes, Unzen, Marmousi2, Bayesian inversion), the transition from OpenSWPC, validation and
[performance](https://juliageodynamics.github.io/SeismicWavePC.jl/dev/performance/): on the Marmousi2 benchmark a laptop GPU is 6×
faster than OpenSWPC on 12 MPI ranks, and a misfit gradient is 18× faster than with SeismicWaves.jl (comparisons with
JUDI.jl/Devito included).

## References and license

Maeda, T., Takemura, S., and Furumura, T. (2017). OpenSWPC: an open-source integrated parallel simulation code for modeling
seismic wave propagation in 3D heterogeneous viscoelastic media. *Earth, Planets and Space*, 69, 102.
doi:10.1186/s40623-017-0687-2

The curvilinear solver (topography and interfaces on a terrain-following grid) uses summation-by-parts operators from
SummationByPartsOperators.jl:

Ranocha, H. (2021). SummationByPartsOperators.jl: A Julia library of provably stable semidiscretization techniques with
mimetic properties. *Journal of Open Source Software*, 6(64), 3454. doi:10.21105/joss.03454

Mattsson, K., Niemelä, O., and Winters, A. R. (2027). Boundary-optimized closures for diagonal-norm upwind SBP operators.
*Journal of Computational Physics*, 568, 115399. doi:10.1016/j.jcp.2026.115399

Mattsson, K. (2017). Diagonal-norm upwind SBP operators. *Journal of Computational Physics*, 335, 283–310.

MIT license ([LICENSE](LICENSE)). The staggered-grid solver is ported from OpenSWPC, © Takuto Maeda, MIT license.
