# Validation

The test suite compares seismograms (velocity, displacement, stress and strain) with the Fortran OpenSWPC code (`swpc_psv`,
`swpc_sh`, `swpc_3d`; reference traces are in [`test/reference`](https://github.com/JuliaGeodynamics/SeismicWavePC.jl/blob/main/test/reference)):

| Solver | Model | Max. difference to OpenSWPC (Cerjan / PML) |
|---|---|---|
| 2D P-SV | two layers, free surface, Q = 50 | 5 × 10⁻⁴ / 3 × 10⁻⁴ |
| 2D SH | two layers, free surface, Q = 50 | 2 × 10⁻⁶ / 2 × 10⁻⁶ |
| 3D | two layers, free surface with a topographic step, Q = 50 | 7 × 10⁻⁶ / 6 × 10⁻⁶ |

On Marmousi2 (5 m grid, 3 s, an explosion and 161 receivers 22 m below the sea surface, PML) the three codes give the same
waveforms. OpenSWPC agrees to 10⁻³ (vertical) and 0.7 % (horizontal velocity) with the same amplitude.
[SeismicWaves.jl](https://github.com/GinvLab/SeismicWaves.jl) agrees to 6 % (vertical) and 2 % (horizontal) after one amplitude
factor per component (it uses the opposite sign of moment tensors and z down; its free surface is half a cell lower and its
receivers are snapped to grid points, which changes amplitudes close to a free surface):

![Code comparison on Marmousi2](assets/Marmousi2_codes.png)

## Exact solutions and JUDI.jl (Devito)

Errors are relative L2 differences of all traces after one amplitude factor per component (the codes normalize sources
differently); P-SV, 5 m grid, explosion with the same Ricker wavelet (5 Hz), PML (JUDI.jl: sponge), receivers recording pressure
p and velocities.

**Water half-space against the exact solution** (image source; free surface at z = 0):

| Source / receivers (depth) | Code | p | vx | vz |
|---|---|---:|---:|---:|
| 10 m / 10 m, offsets 0.1–1.5 km | JUDI.jl, 4th order | 3.0 % | 2.7 % | 0.2 % |
| | JUDI.jl, 8th order | 3.0 % | 2.7 % | 0.1 % |
| | SeismicWavePC.jl, `interpolation = :sinc` | 7.3 % | 5.0 % | 0.9 % |
| | SeismicWavePC.jl, `:cell` | 15 % | 5.3 % | 2.5 % |
| 600 m / 10 m (waves from below) | SeismicWavePC.jl, `:sinc` | 0.3 % | 0.9 % | 0.7 % |
| 10 m / 600 m (waves downwards) | SeismicWavePC.jl, `:sinc` | 0.3 % | 0.9 % | 0.9 % |

Pressure and horizontal velocity at a few cells below the free surface, for waves travelling along it, are the hardest case:
there JUDI.jl, with 4th-order differences up to its (flat, mirrored) free surface, is twice as accurate; SeismicWavePC.jl uses
2nd-order differences next to free surfaces, as OpenSWPC, which also handles topography.

**Convergence with the grid spacing** on a smooth model: a flat sea floor at 300 m depth (on a cell boundary for all grids)
over rock with a velocity gradient and a Gaussian anomaly, explosion and 30 receivers 10 m below the sea surface, 1.6 s.
Difference to the 1.25 m solution of either code:

| Run | vs SeismicWavePC.jl 1.25 m (p, vx, vz) | vs JUDI.jl 1.25 m (p, vx, vz) |
|---|---|---|
| SeismicWavePC.jl, 5 m | 2.1 %, 3.6 %, 0.6 % | 5.7 %, 4.2 %, 3.7 % |
| SeismicWavePC.jl, 2.5 m | 1.6 %, 2.3 %, 0.3 % | 5.4 %, 3.2 %, 3.9 % |
| JUDI.jl (8th order), 5 m | 20 %, 11 %, 16 % | 15 %, 8.3 %, 13 % |
| JUDI.jl (8th order), 2.5 m | 11 %, 6.0 %, 8.7 % | 5.8 %, 3.3 %, 4.7 % |
| JUDI.jl (8th order), 1.25 m | 5.3 %, 3.1 %, 4.0 % | — |

The SeismicWavePC.jl seismograms barely change between 5 m and 1.25 m, whereas the difference of JUDI.jl to them halves
with every refinement: JUDI.jl converges to the same solution, but more slowly on this model, as expected when the material
is defined at the grid nodes (the sea floor lies between two nodes) rather than in the cells.

## Point force under a free surface: comparison with SPECFEM2D

An independent benchmark by Nobuaki Fuji, who set it up and ran the codes below (thanks for sharing it), from
[flexOPT.jl](https://github.com/seismobassoon/flexOPT.jl/tree/main/application/forBoris): a
vertical point force (Ricker wavelet, 0.65 Hz) 20 km deep in a homogeneous half-space (vp = 6 km/s, vs = 3.46 km/s,
ρ = 2700 kg/m³) with a flat free surface, receivers 10 km deep at 0–20 km horizontal distance from the source, 500 m grid.
Vertical displacement, each trace normalized to its peak, against SPECFEM2D (spectral elements), the optimal operators OPT3
and OPT5 of flexOPT.jl, and two 3-point finite-difference schemes (FD3, convFD3):

![Point force under a free surface: SeismicWavePC.jl, SPECFEM2D and flexOPT.jl](assets/point_force_codes.png)

SeismicWavePC.jl (dotted) follows SPECFEM2D (black) in the direct P and S waves and in the waves reflected at the free
surface. The other codes smooth the force with a Gaussian (σ = 500 m), SeismicWavePC.jl uses a point force; its traces
are aligned in time by cross-correlation (the delay of its Ricker wavelet differs).

The same benchmark in its exact conventions
([`examples/point_force_benchmark.jl`](https://github.com/JuliaGeodynamics/SeismicWavePC.jl/blob/main/examples/point_force_benchmark.jl)):
the force of 1e10 N/m with the Gaussian smoothing over the nodes of the 500 m grid, the same Ricker wavelet and the free
surface at z = 0. The displacement in metres, without rescaling or time shifts, against OPT3 and OPT5 of flexOPT.jl
(`application/forBoris/run.jl`, 500 m grid):

![Point force under a free surface: SeismicWavePC.jl and flexOPT.jl in absolute amplitude](assets/point_force_flexopt.png)

Relative L2 differences to SeismicWavePC.jl on a 125 m grid (converged): SeismicWavePC.jl on the 500 m grid 0.8–2.4 %, OPT5
1.1–4.3 %, OPT3 3–30 % (largest at the receivers far from the source).

## Free surface on topography

The same benchmark with topography (the `dev/cutCells` cases of [flexOPT.jl](https://github.com/seismobassoon/flexOPT.jl),
also by Nobuaki Fuji): the free surface tilted by 10, 20 and 30° (source, force along the normal and receivers rotated with
it), and a Gaussian hill (3 km high, σ = 5 km) between the source and the receivers. Two lines of five receivers, 10 km
("deep") and 1 km ("shallow") below the surface; components along (u_t) and normal to the surface (u_n). On the 500 m grid
(16 points per S wavelength) the staggered grid represents the surface as a staircase of cells, with the default free
surface or `free_surface = :corners`; the curvilinear solver (`grid = :curvilinear`, see [Models](models.md)) puts its
nodes exactly on the surface (for the tilts on a mesh whose bottom is parallel to the surface, 80 km below it). The
references: for the tilted planes the exact answer, the flat case rotated (on a 62.5 m grid, where its surface lies on cell
faces); for the hill `free_surface = :corners` on a 62.5 m grid
([`examples/topography_benchmark.jl`](https://github.com/JuliaGeodynamics/SeismicWavePC.jl/blob/main/examples/topography_benchmark.jl),
under a minute on a laptop):

![Free surface on topography: relative errors and seismograms](assets/topography_benchmark.png)

Relative L2 error of (u_t, u_n) over 0–9 s on the 500 m grid, mean (max) over the five receivers of a line:

| Case | deep, default | deep, `:corners` | deep, curvilinear | shallow, default | shallow, `:corners` | shallow, curvilinear |
|---|---|---|---|---|---|---|
| flat | 1.2 % (1.6) | 1.2 % (1.6) | 1.0 % (1.1) | 2.9 % (4.0) | 2.9 % (4.0) | 0.8 % (0.9) |
| 10° | 4.2 % (5.3) | 3.0 % (4.1) | 1.5 % (2.2) | 31 % (38) | 21 % (25) | 1.2 % (1.5) |
| 20° | 4.5 % (5.7) | 3.0 % (3.7) | 2.0 % (2.5) | 20 % (32) | 13 % (18) | 1.1 % (1.6) |
| 30° | 4.0 % (5.7) | 2.7 % (3.6) | 1.3 % (1.7) | 24 % (34) | 16 % (21) | 0.9 % (1.4) |
| hill | 2.2 % (3.5) | 1.9 % (2.8) | 0.9 % (1.0) | 18 % (25) | 11 % (16) | 1.2 % (1.6) |

Away from the surface the staircase costs little (2–4.5 %). Within a fifth of an S wavelength of a sloping surface the
errors are 20–30 %, mostly delays of the waves along the surface (u_t in the figure); `:corners` reduces them by 1.5–2. The
curvilinear solver stays at about 1 % on both lines, as on a flat surface (the hill: at the accuracy of its reference,
whose variants differ by up to 1 %).

Run times per simulation (9 s, 12 threads of an Apple M-series laptop, after compilation), and the mean error on the
shallow line of the sloping cases (10°, 20°, 30°, hill):

| Solver | grid | run time | shallow error |
|---|---|---|---|
| staggered, default | 500 m | 0.06–0.10 s | 18–31 % |
| staggered, `:corners` | 500 m | 0.07–0.12 s | 11–21 % |
| curvilinear | 500 m | 0.12–0.20 s | 0.9–1.2 % |
| staggered, default | 250 m | 0.34–0.41 s | 5.9–8.2 % |
| staggered, `:corners` | 250 m | 0.25–0.50 s | 3.6–4.4 % |
| curvilinear | 250 m | 0.55–0.74 s | 0.6–1.0 % |
| staggered, default | 125 m | 1.2–2.3 s | 1.7–3.7 % |
| staggered, `:corners` | 125 m | 1.3–2.4 s | 1.0–1.8 % |

On the same grid a curvilinear run costs about twice a staggered one (as many time steps here, but more work per node:
7th-order collocated stencils instead of 4th-order staggered ones), but it reaches the accuracy that the staggered grid needs 4×
finer cells for (`:corners` at 125 m), about 10× faster. On a laptop GPU (Apple Metal, Float32, the same errors) these small 2D models run
about as fast as on the CPU (0.06–0.4 s at 500 m, 0.65–1.5 s at 125 m; a time step costs at least ~0.15 ms there, mostly
kernel launches), and the curvilinear solver at 500 m is about 3× faster than `:corners` at 125 m. GPUs pay off most for
large models, such as the 10 m Unzen model of the README (8.5 million nodes). Near a sloping surface on the staggered grid, use a finer grid
than the 16 points per S wavelength that suffice elsewhere, or the curvilinear solver.

## Garvin's problem: exact solution on tilted surfaces

The test of de la Puente et al. (2014): Garvin's problem (Garvin, 1956), a line explosion 25 m below the free surface of a
half-space (vp = 2 km/s, vs = 1 km/s, ρ = 1600 kg/m³, Ricker wavelet with its peak at 10 Hz, < 5 % above 23 Hz), five
receivers on the surface 100–500 m from the source, the surface tilted by 0–40°. The reference is exact:
[`garvin`](@ref) evaluates the Cagniard–de Hoop solution. The errors are the time-frequency envelope (EM) and phase (PM)
misfits of Kristeková et al. (2006) ([`tf_misfits`](@ref), 2–30 Hz) of the components along (v_t) and normal to (v_n) the
surface, for the curvilinear solver on a mesh whose bottom is parallel to the surface
([`examples/garvin_benchmark.jl`](https://github.com/JuliaGeodynamics/SeismicWavePC.jl/blob/main/examples/garvin_benchmark.jl),
under a minute on a laptop):

![Garvin's problem: seismograms and misfits](assets/garvin_benchmark.png)

EM and PM (%), mean over the five receivers and both components (6.67 m: 6 points per minimum S wavelength, as in the
paper):

| Grid | 0° | 10° | 20° | 30° | 40° |
|---|---|---|---|---|---|
| 6.67 m | EM 8.9, PM 1.2 | EM 0.7, PM 0.2 | EM 0.14, PM 0.09 | EM 0.5, PM 0.2 | EM 0.5, PM 0.2 |
| 5 m | EM 0.5, PM 0.1 | EM 0.09, PM 0.05 | EM 0.08, PM 0.04 | EM 0.08, PM 0.04 | EM 0.08, PM 0.04 |
| 3.33 m | EM 0.04, PM 0.03 | EM 0.03, PM 0.02 | EM 0.03, PM 0.02 | EM 0.03, PM 0.02 | EM 0.04, PM 0.03 |

On tilted surfaces the curvilinear solver stays below 1 % already at 6 points per wavelength (de la Puente et al. report
EM 1.3–4.5 % and PM 0.3–1 % for their mimetic scheme at that resolution), and the errors drop by an order of magnitude
with each refinement step. On the *flat* surface the 6.67 m grid is the exception: the source, less than four nodes below
the surface, excites a spurious surface mode at about 7 grid points per wavelength (here 21 Hz; 28 Hz on the 5 m grid),
which hardly propagates and rings at the source and the nearest receivers (upper left). It is a property of the
discrete free surface (other upwind SBP closures give it too) and is damped on sloping surfaces. Keep the source spectrum
below it (8 points per minimum S wavelength: < 1 %), or the source a few wavelengths deep (25 m → 100 m: 9 % → 2 %).

## Staggered SBP operators: validation

The staggered SBP 2/1 operators of the curvilinear solver (`sbp = :staggered`, see
[Curvilinear solver: method and related work](@ref)) against exact solutions and the collocated operators
([`examples/staggered_sbp_benchmark.jl`](https://github.com/JuliaGeodynamics/SeismicWavePC.jl/blob/main/examples/staggered_sbp_benchmark.jl),
about 10 minutes on a laptop).

**Garvin's problem.** The setup of the section above (line explosion 25 m below a flat or 30° tilted surface), receivers at
150, 300 and 500 m, the staggered solver with impedance absorbers. Its seismograms lie on the exact solution; the residual
(gray, 10×) shrinks with the grid:

![Garvin's problem with the staggered SBP operators](assets/staggered_sbp_garvin.png)

The time-frequency misfits (worst over the receivers and both components) from 10 m to 1.25 m:

![Convergence of the staggered and collocated SBP operators](assets/staggered_sbp_convergence.png)

| Grid | tilt | collocated EM / PM (%) | staggered EM / PM (%) |
|---|---|---|---|
| 10 m | 0° | 40 / 9.3 | 16 / 12 |
| 10 m | 30° | 4.1 / 1.2 | 13 / 3.3 |
| 5 m | 0° | 0.55 / 0.10 | 3.6 / 3.5 |
| 5 m | 30° | 0.05 / 0.04 | 1.8 / 0.75 |
| 2.5 m | 0° | 0.04 / 0.03 | 1.1 / 1.0 |
| 2.5 m | 30° | 0.04 / 0.01 | 0.6 / 0.14 |
| 1.25 m | 0° | 0.03 / 0.01 | 0.34 / 0.28 |
| 1.25 m | 30° | 0.02 / 0.01 | 0.19 / 0.05 |

The staggered operators converge at close to second order (3–5× per halving of the spacing) and are stable on the tilted
surface. At equal spacing the collocated upwind operators of order 7 are 10–30× more accurate (at 10 m, about 4 points per
minimum S wavelength, both are under-resolved).

**Topography, a curved interface and attenuation.** A thrust (Mw 3) under a 1.2 km high Gaussian hill, a sinusoidal
interface at about 4 km depth, Qp = 200 and Qs = 100; stations A and B on the surface, C at 8 km depth. The staggered
solver against the collocated one (62.5 m):

![Staggered and collocated SBP operators: hill, interface, Q](assets/staggered_sbp_hill.png)

The waveforms differ by 1–4 % at 100 m and by 0.4–2 % at 50 m.

**Anisotropy and 3D.** Left: the same 2D model with VTI (ε = 0.25, δ = 0.1, γ = 0.15) and a symmetry axis tilted by
30° + x/km. Right: a 3D model with a Gaussian hill, a curved interface, Q, VTI and an axis tilted by 30° + 2x/km towards the
azimuth 40° + 3y/km (a double couple at 5.5 km depth). The numbers are the differences to the collocated solver per station
over all components (traces from bottom to top: v_x, [v_y,] v_z):

![Staggered and collocated SBP operators: TTI in 2D and 3D](assets/staggered_sbp_anisotropy.png)

| Model | Spacing | Station A | Station B | Station C |
|---|---|---|---|---|
| 2D TTI | 100 m / 50 m | 2.4 / 1.1 % | 2.3 / 1.0 % | 3.4 / 1.7 % |
| 3D TTI | 250 m / 125 m | 8.5 / 4.4 % | 6.8 / 3.5 % | 5.4 / 2.7 % |

The differences halve with the spacing, as for isotropic media (3D isotropic and VTI: 6–8 % at 250 m, 3–4 % at 125 m).
A second-order scheme needs more points per wavelength than the collocated operators of order 7 for the same accuracy.

**Symmetry: a hill, an unmeshed body, two sources.** A mirror-symmetric model, 10 km thick: a Gaussian hill (1 km) on top,
meshed, and a slow circular body below it (``v_p`` = 3.5, ``v_s`` = 1.8 km/s, ρ = 2400 kg/m³, radius 1.5 km at 5 km depth, in
``v_p`` = 6, ``v_s`` = 3.46 km/s, ρ = 2700 kg/m³), set node by node and not meshed. Two identical explosions at x = ±4 km, 6 km deep
(`trise` = 0.6 s), and seven surface receivers at x = 0, ±3, ±6, ±9 km; both solvers at 100 m, with x = 0 on a node. The
exact response is symmetric: ``v_z(x) = v_z(-x)``, ``v_x(x) = -v_x(-x)`` and ``v_x(0) = 0``. The seismograms of both solvers lie on top
of each other; the bottom row shows the mirror residuals, magnified 50×:

![Staggered and collocated SBP operators: symmetry](assets/staggered_sbp_symmetry.png)

| Solver | ``v_x(x) + v_x(-x)`` | ``v_z(x) - v_z(-x)`` | ``v_x(0)`` |
|---|---|---|---|
| collocated | 4.4·10⁻³ | 2.7·10⁻³ | 2.4·10⁻³ |
| staggered | 7·10⁻¹⁵ | 6·10⁻¹⁵ | 7·10⁻¹⁵ |

(maximum absolute value over the receivers and the time, of the peak velocity.) The centred staggered operators keep the
symmetry to rounding. The upwind operators of the collocated solver lean to one side, and their mirror residuals are
high-frequency noise of 0.3–0.4 % of the peak.

**Teleseismic waves.** A `TeleseismicWave` on the staggered operators (2D P-SV, `absorber = :cerjan`), a layer over a
half-space (3 km, an interface row; P at 20° and 45°, SV at 20°, `trise` = 2 s), surface stations:

| Check | 200 m | 100 m |
|---|---|---|
| inside the box against the exact layered solution (isotropic) | 0.2–1.5 % | 0.05–0.4 % |
| outside the box (scattered field of a layered model: none) | 0.04–0.11 % | 0.01–0.03 % |
| rows of 100 m above the interface and 200 m below (P at 20°), inside / outside | 0.32 % / 0.02 % | |
| TTI layers (anisotropic layer solver), inside / outside | 1.3–1.5 % / 0.2–0.4 % | |
| a hill (0.8 km) and a TTI body in the box, against the collocated solver (250 m, 125 m) | 0.9–2 % | 0.4–0.8 % |
| the response of the TTI body alone, against the collocated solver | 1.2–5.9 % | 0.3–1.7 % |

(maximum error / peak; for the hill and the body the relative L2 difference per station and component.) Float32 agrees with
Float64 to 5·10⁻⁷, Metal with the CPU to 2·10⁻⁶; a fluid pocket in the box is stable; backazimuth 90° is the mirror image
of 270°; attenuation inside the box and point sources along with the wave work as without the wave. The source terms of
the injection equal their definition, χ_t D[(1 − χ) f] − (1 − χ_t) D[χ f] with the full-grid update D, to rounding (a unit
test). The absorbing boundaries take out the scattered field (the hill model over 25 s against a much larger domain, 200 m):
impedance alone 3–5 %, with a Cerjan sponge of 20, 40 and 60 nodes 1.7–2 %, 1 % and 0.6 %. At an interface row the shear
modulus is the harmonic mean of both sides weighted with the cell areas: with rows of different spacing the plain harmonic
mean gave 2.3 % inside and 0.09 % outside. A tilt of zero is exactly the isotropic (VTI) scheme; tilted cells on both sides
of an interface row take the arithmetic mean of C55 there (see [Curvilinear solver: method and related work](@ref)), so
the TTI body sits clear of the interface.

**Teleseismic waves in 3D.** The same layer over a half-space at 500 m (49 × 49 × 41 nodes, `trise` = 3 s), P, SV and SH from
the backazimuth 240° (oblique to the grid), surface stations; the collocated solver (order 7) on the same model as a
reference:

| Check | staggered, 500 m | collocated, 500 m |
|---|---|---|
| inside the box against the exact layered solution (v_x, v_y, v_z) | 0.4–1.6 % | 0.02–0.09 % |
| outside the box | 0.2–0.65 % | 0.01–0.02 % |
| TTI layers with an azimuth (anisotropic layer solver), inside / outside | 2.9 % / 0.8 % | |
| invariant in y (backazimuth 90° and 270°) against the 2D solver, v_x and v_z | 0.15–0.6 % | |
| a hill (0.8 km) in the box, against the collocated solver (250 m / 300 m, relative L2 per station) | 1.2–2.1 % | |
| a TTI body (with an azimuth) in the box, its response alone, against the collocated solver | 8–10 % | |

(The body is weak: its response is 1 % of the total.) The source terms equal their definition to rounding for the windows
of the scratch fields and for one window of the whole grid (a unit test, also with random numbers in the stage arrays of the
scratch; windows of 2 instead of 3 nodes around the regions, or a stage of an update on one node fewer around them, give
errors of 10⁻³ to 10⁶ of the peak there). The incoming field half a step early or late at one of the updates doubles or triples
the errors inside and outside the box. Float32 agrees with Float64 to 3·10⁻⁷, Metal with the CPU (Float32) to 3·10⁻⁷ (identical for isotropic layers).

## Rayleigh waves in firn

Firn (compacting snow over glacial ice) has a strong velocity gradient: vs grows from about 300 m/s at the surface to
2000 m/s at 100 m depth, and Rayleigh waves above 5 Hz come in several modes with very different, depth-sensitive particle
motions (Chaput et al., 2022, *J. Glaciol.* 68, 785–798). Their numerical results (Figs. 8 and 9) are Rayleigh modes of 1D
profiles; here SeismicWavePC.jl is compared with a 1D eigen-solver of the same kind (linear finite elements as RAYLEE,
[`test/rayleigh_modes.jl`](https://github.com/JuliaGeodynamics/SeismicWavePC.jl/blob/main/test/rayleigh_modes.jl)) for
three profiles: smooth (as their base model), with random fine layering (their Fig. 8b) and with that layering 2 m deeper
(their Fig. 9). A vertical force (Ricker, 20 Hz) just below the surface, 501 surface stations at 100–1100 m, 0.5 m grid;
the slant stack of the stations at each frequency gives the phase velocity, H/V and sense of the particle motion of each
excited mode
([`examples/firn_rayleigh_benchmark.jl`](https://github.com/JuliaGeodynamics/SeismicWavePC.jl/blob/main/examples/firn_rayleigh_benchmark.jl)):

![Rayleigh modes in firn: SeismicWavePC.jl and the eigen-solver](assets/firn_rayleigh_benchmark.png)

The modes R0–R3 follow the eigen-solver: the phase velocity to 0.15–0.5 % on average
(2.4 % at 6 Hz, where the 1 km line spans only four wavelengths), H/V to 1–6 % on average (more right at the cutoff
frequency of a mode, where it is hardly excited), and the sense of the motion is right at all but one of 329 picks. As in the
paper, the fundamental mode R0 is retrograde, R1 prograde with H/V ≈ 1, and R2 strongly horizontal (H/V 3–8); the 2 m
shift of the layering moves the features of R1 and R2.

The motion of these modes changes within centimetres of the surface. Surface stations record at the centre of the top
cell (0.25 m deep here), and the eigen-solver is evaluated there too: at the surface itself the H/V of the fundamental mode
at 45 Hz is 0.85 instead of 0.68. Field instruments in firn are usually buried by about this much.

The test suite checks the fundamental mode over a smooth gradient (vs from 800 to 2000 m/s, 10 m grid) against the
eigen-solver: phase velocity to 0.5 % and H/V to 3 % at 16–27 points per S wavelength at the surface. The error grows with
frequency roughly as f², as expected from the 2nd-order differences next to the free surface: 0.2 % at 20 points per S wavelength,
1 % at 10.

## Teleseismic plane waves

`TeleseismicWave` (a plane wave from below, injected along a box) against the analytical solution of a homogeneous
half-space (vp = 6 km/s, vs = 3.46 km/s, 100 m grid, Ricker wavelet of 1 Hz): the incoming P (20°) or SV (15°) wave and the
P and SV waves reflected at the free surface, whose amplitudes follow from the traction-free surface. Displacement at the
surface and at 3–28 km depth
([`examples/teleseismic_benchmark.jl`](https://github.com/JuliaGeodynamics/SeismicWavePC.jl/blob/main/examples/teleseismic_benchmark.jl)):

![Teleseismic benchmark](assets/teleseismic_benchmark.png)

The relative L2 differences are 0.1–0.2 % (0.5 % for SV at the surface). Also checked:
- a crust (30 km, vp = 6 km/s) over a mantle, P, SV and SH, against the exact layered solution: 0.1–0.25 %; the same on a grid
  stretched in depth (50 m at the surface, 200 m at depth): 0.1–0.6 %;
- 3D, a P wave from the backazimuth 240° and an SH wave from 200° (oblique to the grid) in a crust over a mantle: all three
  components to 0.06–0.2 %;
- the free-surface response of a half-space, P at 0–40°: the ratio of horizontal and vertical motion exact to 2·10⁻⁴, the
  same amplitude everywhere along the surface (10⁻⁴), waves leaking out of the box 4–8·10⁻⁴ (`PlaneWave`, the OpenSWPC initial
  wavefield, gives 4 % of spurious horizontal motion at vertical incidence and is cut at oblique incidence);
- misfit gradients with a teleseismic wave against Enzyme (round-off, also at the box boundary), finite differences, and MPI.

The tests also check:
- misfit gradients against automatic differentiation (Enzyme, agree to round-off) and finite differences of whole simulations,
  in 2D and 3D, with attenuation and waves in the PML; source gradients, misfit options and several shots against finite
  differences;
- Rayleigh waves over a velocity gradient against the eigen-solver (see [Rayleigh waves in firn](@ref));
- MPI runs with 4 processes against serial runs (identical; also the gradients);
- CPU against Metal (agree to 10⁻⁶) and against CUDA on an NVIDIA A100 ([`examples/check_cuda.jl`](https://github.com/JuliaGeodynamics/SeismicWavePC.jl/blob/main/examples/check_cuda.jl):
  forward simulations and gradients agree to 10⁻¹⁴ in double precision), and MPI on two A100 GPUs against a serial run
  ([`examples/check_cuda_mpi.jl`](https://github.com/JuliaGeodynamics/SeismicWavePC.jl/blob/main/examples/check_cuda_mpi.jl), also 10⁻¹⁴);
- the interfaces to Optim, LogDensityProblems, ChainRules and ForwardDiff;
- type stability with [JET.jl](https://github.com/aviatesk/JET.jl).

## Acoustic solver (`wave = :acoustic`)

The acoustic solvers give the seismograms of the elastic solvers with `vs = 0` on the same grid, to rounding (the tests
require relative differences below 10⁻⁸; measured for the misfit gradients: 3.5·10⁻¹⁵): 2D on all three grids (the
curvilinear models with topography and a curved interface, impedance boundaries and PML), 3D on both curvilinear solvers,
and the misfit gradients on the staggered grid.
Against the exact solution of a fluid half-space (an explosion 1 km below the free surface, the direct wave and its image,
vp = 2 km/s), the relative L2 error of the pressure at three stations is:

| Solver | Grid | Error |
|---|---|---:|
| staggered grid | 60 × 60 × 40 cells of 100 m | 2.1 % |
| staggered SBP (`sbp = :staggered`) | 61 × 61 nodes, dz = 100 m | 2.8 % |
| collocated SBP | 61 × 61 nodes, dz = 100 m (81 × 81, 75 m) | 4.5 % (1.1 %) |

The misfit gradients (with respect to `rho`, `vp` and the sources, also with a teleseismic wave) agree with central
differences to 10⁻⁹ – 10⁻⁸ (relative; a few 10⁻⁶ with a teleseismic wave, whose model must stay layered along the box
boundary: tiny steps), and Born modelling and the gradients pass the dot test to 10⁻¹⁰ on all three solvers.

## References

de la Puente, J., Ferrer, M., Hanzich, M., Castillo, J. E., and Cela, J. M. (2014). Mimetic seismic wave modeling
including topography on deformed staggered grids. *Geophysics*, 79(3), T125–T141. doi:10.1190/geo2013-0371.1

Garvin, W. W. (1956). Exact transient solution of the buried line source problem. *Proceedings of the Royal Society of
London A*, 234, 528–541. doi:10.1098/rspa.1956.0055

Kristeková, M., Kristek, J., Moczo, P., and Day, S. M. (2006). Misfit criteria for quantitative comparison of
seismograms. *Bulletin of the Seismological Society of America*, 96(5), 1836–1850. doi:10.1785/0120060012
