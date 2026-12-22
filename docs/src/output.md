# Output

## Seismograms

`simulate` returns [`Seismograms`](@ref): `result.t` (times), `result.v` (velocity [m/s]), `result.u` (displacement [m]),
`result.stress` [Pa] and `result.strain`, each as `[it, component, station]`, with z positive up; `result["name"]` gives the
velocities of one station. With `wave = :acoustic` the stress has a single component, the pressure (positive in compression,
`result.tensor_components == (:p,)`), and the strain is the volumetric strain.

**SAC files.** [`write_sac`](@ref)`(result, dir)` writes SAC files as OpenSWPC does (`swpc.3d.<station>.Vx.sac`, …, in
nm/s), with x east, y north and z up. For receiver functions and other codes that read SAC (ObsPy, SAC, rf), the keywords
add what they need:

| keyword | effect |
|---|---|
| `source` | `evdp` [km], `dist` [km], `gcarc`, `az`, `baz`, `o`, the moment tensor or force (`user0`, …) of a point source; `baz`, the angle of incidence (`user1` [°]) and the wave (`kuser0`) of a [`TeleseismicWave`](@ref) |
| `model` | the model of the simulation: the elevation `stel` of the stations at the surface; with a `TeleseismicWave` also its ray parameter `user0` [s/km] (from the half-space of the model, [`ray_parameter`](@ref)) |
| `gcarc` | with a `TeleseismicWave`: the epicentral distance [°] (`gcarc`, `dist`, `evdp = 0`); a label, the wave is a plane wave |
| `rotate = :zrt` | radial, transverse and vertical components (`Vr`, `Vt`, `Vz`) instead of x, y, z; 2D: R and Z (P-SV) or T (SH) |
| `channels = "BH"` | the component names `BHE`, `BHN`, `BHZ` (or `BHR`, `BHT`, `BHZ`) |
| `proj` | the `ProjectionPoint` of the model: `stla`, `stlo`, `evla`, `evlo` and true azimuths |
| `reftime` | a `DateTime`: the reference time (`nzyear`, …) of time 0 of the simulation |
| `headers` | any further headers, e.g. `(; knetwk = "XX")` |

Conventions: `R` points away from the source (along the propagation of a teleseismic wave), `T` is `R` turned 90°
clockwise seen from above (as ObsPy's `rotate("NE->RT")`; `cmpaz` of R is `baz + 180`, of T `baz + 270`), Z is up. A
positive `:sh` [`TeleseismicWave`](@ref) (polarized 90° counterclockwise from its direction) therefore has a negative T. The
model's y axis is UTM grid north: with `proj`, the azimuths are true azimuths (they differ by the meridian convergence, up to
about 2° at the edge of a UTM zone). `evdp` is in km (as SAC and OpenSWPC; ObsPy's documentation says m). With `proj` and
`gcarc`, every station gets its own event at `gcarc` along its backazimuth (on a sphere), so that great-circle codes find
the same backazimuth everywhere (ObsPy's ellipsoidal `gps2dist_azimuth` differs by up to about 0.2°). In 2D, `dist`, `az` and
`baz` of a point source are those in the x-z plane of the model (as the rotation). `stel - stdp` is the height of the
station [m]: a buried station has `stel = 0` and `stdp = -1000 z`; a station with `surface = true` has `stdp = 0` and `stel`
the height of the surface where the solver records it, which needs the `model` (and `na`, `periodic` if the simulation did
not use the defaults): on a grid of cells the centre of the solid cell below the free surface of the station's column (as
the solver: the side absorbing layers continue the column next to them), on a curvilinear grid the topography (exact for
both SBP operators). Without the model, or where the model has no surface (a column of air), `stel` is left undefined
(with a warning), as the solvers ignore the `z` of surface stations. SAC station names have 8 characters. SAC stores the sample interval in single precision: for `dt = 0.004` s ObsPy warns that it rounds it
(harmless). [`read_sac`](@ref) reads SAC files of either byte order with their whole header, and
[`read_seismograms`](@ref) reads a set of them (recorded data, files of `write_sac` or of OpenSWPC) as `Seismograms` in
the model components, from any orientation (E, N, Z; R, T, Z; …), resampled to the times of a simulation: the observed
data of [`misfit_gradient`](@ref). The traces of a station must come from one sensor (network, location and band code);
choose one with `select`, e.g. `select = h -> h.khole == "00"`. Stress, strain, displacement and acceleration files in the
same directory are left out. Without `reftime`, files with different reference times are read on their own time axes
(with a warning). Resampling keeps frequencies up to 0.8 of the lower of the two Nyquist frequencies. Single traces:
`write_sac(file, t, data; kstnm = "ST01", cmpaz = 0, …)` with any SAC header by name.

A receiver-function data set from a teleseismic P wave below a volcano (3D, with a geographic model):

```julia
using SeismicWavePC, GeophysicalModelGenerator, Dates
proj = ProjectionPoint(Lon=35.91, Lat=-2.76)
model = ...                                                   # CartData built with proj
stations = [Station("ST$i", lon, lat, 0.0, proj; surface=true) for (i, (lon, lat)) in enumerate(positions)]
w = TeleseismicWave(:p; angle=20.0, backazimuth=60.0, box=(-30.0, 30.0, -30.0, 30.0, -40.0), trise=1.0)
result = simulate(model; dt=0.01, nt=4000, sources=w, stations)
write_sac(result, "sac"; source=w, model, rotate=:zrt, channels="BH", proj, gcarc=60.0,
          reftime=DateTime(2025, 1, 1), headers=(; knetwk="XX"))
```

and in Python (ObsPy):

```python
from obspy import read
st = read("sac/*.sac")
tr = st.select(station="ST1", channel="BHR")[0]
tr.stats.sac.baz, tr.stats.sac.gcarc, tr.stats.sac.user0      # backazimuth, distance, ray parameter [s/km]
```

**Seismic Unix.** [`write_su`](@ref)`(result, dir; quantities)` writes SU files as SOFI does: one file per quantity and
component (`swpc.psv.vx.su`, …), one trace per station, with the station (and source) positions, offset, sample interval
and delay in the trace headers (the receiver elevation of surface stations from the `model`, as `stel` of SAC files). Quantities: `:v`, `:u`, `:stress`, `:strain`, `:p` (pressure, minus the mean normal
stress) and `:div`, `:curl`. [`read_su`](@ref) reads SU files (of either byte order), e.g. a recorded source wavelet:
`su = read_su("wavelet.su"); stf = SampledSTF(su.t, su.data[:, 1])`.

**Divergence and curl.** `simulate(...; derivatives = true)` also returns the divergence and the curl of the velocity at
every station (`result.div[it, station]`, `result.curl[it, component, station]` with components x, y, z [1/s]): P and S
energy, rotational motion. They are 4th-order differences of the velocity at auxiliary stations ±`dh`, ±2`dh` around each
station (`dh` the grid spacing by default); at stations on the surface the vertical derivatives are one-sided from below.
For an explosion in a homogeneous medium the curl is zero to round-off and the divergence the rate of the volumetric strain
(3 %); at a free surface they satisfy the free-surface conditions to 1–3 %.

## Wavefield and movies

- `result.wavefield`: the velocity field at the end, as a `CartData` (collected on one process; `wavefield = false` leaves it
  out).
- `snapshot_every = 100`: writes the velocity field to `snapshot_dir` as a ParaView movie (`wavefield.pvd`).
- `callback = (wavefield, t) -> …`: called every `snapshot_every` steps with the wavefield as a `CartData` (field `V`),
  instead of writing files, e.g. to plot the waves while the simulation runs (see [Getting started](@ref) and the movies in
  [Examples](examples.md)). With `sbp = :staggered` it is the same `CartData` at every call, refilled in place (no
  allocations): valid until the next call, so copy what you keep (`copy(w.fields.V[1])`).
- `snapshots = Snapshots(xy=-5.0, xz=0.0, fs=true, quantities=(:v, :u, :ps))`: planes (horizontal, vertical, free surface,
  ocean bottom) in OpenSWPC's netCDF format, including peak ground velocity maps (needs `using NCDatasets`).
  On several MPI processes, process 0 collects every plane and writes the files. With `pieces = true` every process writes
  the points of its own subdomain to files of its own (`swpc.3d.fs.v.0000.nc`, …), without communication, so that no process
  holds a whole plane: for runs on many processes or with large planes.
  On curvilinear grids the points lie on the node columns: `fs` is the topography, `xy` planes and sections are sampled at
  regular heights (zero, and the medium NaN, above the topography). With `sbp = :staggered` every component
  is interpolated linearly from its staggered points around a plane point, and `:ps` comes from the strain operator of the
  solver (the divergence in the cells, the rotation where the shear strains live). On curvilinear grids (both operators)
  the snapshot at `t = tbeg + n dt` is taken after the step, as the `callback` frames: it holds the velocity v(t + dt/2) and
  the displacement u(t + dt), while the stations record v(t) and u(t).
- `s = read_snapshots("snapshots/swpc.3d.fs.v.nc")` reads the snapshots of a plane, whether in one file or in pieces:
  `s.axes`, `s.t`, `s["Vx", k]` (snapshot `k`), `s["max-H"]` (a field without time).
