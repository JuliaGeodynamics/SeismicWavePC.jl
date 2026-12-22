# Helpers for building models: reference Earth models (1D), Q from the velocities, and the resolution of the grid for the
# frequency content of the sources (also checked by `simulate`).

include("reference_tables.jl")

const REFERENCE_MODELS = (; ak135=AK135F, iasp91=IASP91, prem=PREM)

"""
    model = reference_model(name, x, y, z; earth_flattening=false, vcut=0.0)
    model = reference_model(table, x, y, z; earth_flattening=false, vcut=0.0)

A 1D model (properties that depend on depth only) on the grid `x, y, z` [km, z up; `y = 0.0` for a 2D model], as a
`CartData` with `rho` [kg/m³], `vp`, `vs` [km/s], `Qp` and `Qs`. Above z = 0 the model is air.

`name` is a global reference model, given down to the core-mantle boundary:
- `:ak135`: ak135-f (Kennett et al., 1995; density and Q of Montagner & Kennett, 1996), without its sediment layer;
- `:iasp91`: iasp91 (Kennett & Engdahl, 1991). It has no Q, so the model is elastic (`Qp = Qs = Inf`);
- `:prem`: isotropic PREM (Dziewonski & Anderson, 1981), without its ocean layer.

Their crust is a global average of one or two layers. For a regional model, replace it with a local crust, e.g. with GMG.

`table` is a model of your own: a matrix with one row per depth, `depth` [km, positive down], `rho` [g/cm³], `vp`, `vs`
[km/s] and optionally `Qp`, `Qs` (default `Inf`, no attenuation). The properties are linear in depth between two rows and
constant below the last one; a depth given twice is a discontinuity. Homogeneous layers are therefore two rows each, at their
top and bottom. (Layer files of OpenSWPC: [`read_lhm`](@ref), [`read_lgm`](@ref).)

- `earth_flattening = true`: the flattened Earth (as OpenSWPC; see [`flatten_earth`](@ref)) for models that reach deep;
  convert source depths with [`flatten_depth`](@ref).
- `vcut` [km/s]: layers slower than `vcut` get the properties of the layer below (as OpenSWPC).

```julia
m = reference_model(:ak135, range(-100, 100, step=1.0), 0.0, range(-150, 0, step=1.0))
m = reference_model([0 2.4 4.0 2.0 200 100; 2 2.4 4.0 2.0 200 100; 2 2.8 6.2 3.6 600 300], x, y, z)   # 2 km of sediments
```
"""
function reference_model(name::Symbol, x, y, z; kwargs...)
    haskey(REFERENCE_MODELS, name) || error("unknown reference model :$name (available: $(join(keys(REFERENCE_MODELS), ", ")))")
    return reference_model(REFERENCE_MODELS[name], x, y, z; kwargs...)
end
function reference_model(table::AbstractMatrix, x, y, z; vcut=0.0, earth_flattening=false)
    size(table, 2) in (4, 6) || error("reference_model: the table needs the columns depth, rho, vp, vs (and optionally Qp, Qs)")
    rows = [Float64[table[i, :]..., (size(table, 2) == 4 ? (Inf, Inf) : ())...] for i in axes(table, 1)]
    issorted(first.(rows)) || error("reference_model: the depths must increase")
    rows[1][1] <= 0 || error("reference_model: the first row must be at depth 0 (the surface)")
    apply_vcut!(rows, vcut, 2)
    m = layered_model(rows, x, y, z, true; earth_flattening)
    air = m.fields.vp .== 0                                       # (no Q in the air: an elastic table stays elastic)
    return CartData(m.x.val, m.y.val, m.z.val, merge(m.fields, (; Qp=ifelse.(air, Inf, m.fields.Qp), Qs=ifelse.(air, Inf, m.fields.Qs))))
end

"""
    model = add_attenuation(model; Qs = vs -> 50vs, Qp = Qs -> 2Qs)

The model with fields `Qs` and `Qp` computed from its S velocity (replacing any `Qp`, `Qs` it has). `vs` is in km/s. The
defaults are the relation of Olsen et al. (2003), Qs = 50 vs and Qp = 2 Qs, which is often used for crustal models
(e.g. Qs = 25 in a magma chamber with vs = 0.5 km/s, 175 in rock with vs = 3.5 km/s). Give your own functions for other
relations, e.g. `Qs = vs -> clamp(50vs, 10, 300)`.

Water and air (`vs = 0`) get `Qp = Qs = Inf` (no attenuation). Q is constant between the frequencies `fq_min` and `fq_max`
of [`simulate`](@ref).
"""
function add_attenuation(model::CartData; Qs=vs -> 50vs, Qp=Qs -> 2Qs)
    has_cij(model.fields) && error("a general elastic tensor (c11 … c66) is elastic: no Qp, Qs")
    vs = model.fields.vs
    qs = map(v -> v > 0 ? Float64(Qs(v)) : Inf, vs)
    qp = map((v, q) -> v > 0 ? Float64(Qp(q)) : Inf, vs, qs)
    all(q -> q > 0, qs) && all(q -> q > 0, qp) || error("add_attenuation: Q must be positive")
    fields = merge(Base.structdiff(model.fields, NamedTuple{(:Qp, :Qs)}), (; Qp=qp, Qs=qs))
    return CartData(model.x.val, model.y.val, model.z.val, fields)
end

# ---------------------------------------------------------------------------------------------------------------------
# Frequency content of the sources and resolution of the grid

"The default number of grid points per shortest wavelength (checked by `simulate`)."
const PPW = 5

"Time window (relative to the origin time) outside which the source time function `stf` with rise time `tr` vanishes."
stf_window(stf::Symbol, tr) = stf in (:ricker, :gaussian, :gaussian_derivative) ? (0.0, 4tr) : stf === :texp ? (0.0, 8tr) : (0.0, tr)
stf_window(s::SampledSTF, tr) = (s.t[1], s.t[end])
stf_window(w::KlauderSTF, tr) = (0.0, 2w.ntwidth / ((w.fmax + w.fmin) / 2))
stf_window(b::BerlageSTF, tr) = (0.0, (b.n + 30) / b.α)
stf_window(stf, tr) = (0.0, 10tr)                           # (any other function: assumed to have decayed after 10 trise)

"""
    fmax = max_frequency(stf, trise; level=0.05)
    fmax = max_frequency(sources; stf=:kupper, level=0.05)

The highest frequency [Hz] in a source time function `stf` (a name or a function, see [`moment_rate`](@ref)) with rise
time `trise`: the highest frequency at which its amplitude spectrum still reaches `level` times its peak. With the default
5 % this is 2.1/trise for `:kupper` (the default), 2.4/trise for `:ricker` (2.4 times its peak frequency) and 1.7/trise for
`:gaussian`. `:delta` and `:step` contain all frequencies (`Inf`).

For a source or a vector of sources (as given to [`simulate`](@ref)): the highest over the sources, each with its own
`stf` if it has one, else `stf`. Plane waves (`PlaneWave`) are left out.
"""
function max_frequency(stf, trise::Real; level=0.05)
    (stf === :delta || stf === :step) && return Inf
    a, b = stf_window(stf, trise)
    n = 4096
    dt = (b - a) / n
    s = [moment_rate(stf, a + (i - 0.5) * dt, 0.0, trise) for i in 1:n]
    S = abs.(rfft(vcat(s, zeros(15n))))                   # (zero padding: a fine frequency sampling)
    m = maximum(S)
    m > 0 || return 0.0
    return (findlast(>=(level * m), S) - 1) / (16n * dt)
end
function max_frequency(sources; stf=:kupper, level=0.05)
    f = 0.0
    for s in (sources isa AbstractVector ? sources : (sources,))
        s isa PlaneWave && continue
        f = max(f, max_frequency(hasproperty(s, :stf) ? source_stf(s, stf) : stf, s.trise; level))
    end
    return f
end

"""
The S velocity (P in fluids) at every node of the model, 0 in air. A general tensor (`c11` … `c66` [GPa]): the speeds
√(c55/ρ), √(c33/ρ) that the solvers take for it (`cij_columns`; ρ in g/cm³ if below 100, as `density_scale` assumes).
"""
function slowest_velocity(model::CartData)
    f = model.fields
    speed(k) = (u = maximum(f.rho) < 100 ? 1.0 : 1e3; @. sqrt(u * $get(f, k, 0.0) / f.rho))
    vp, vs = has_cij(f) ? (speed(:c33), speed(:c55)) : (f.vp, f.vs)
    return map((p, s) -> s > 0 ? Float64(s) : Float64(max(p, 0)), vp, vs)
end

"""
    ppw, at = points_per_wavelength(model, fmax)

The fewest grid points per wavelength at the frequency `fmax` [Hz] (e.g. from [`max_frequency`](@ref)) over the nodes of
`model` (a `CartData`, also a deformed mesh or a grid stretched in depth): at each node the wavelength `v/fmax` of the
slowest wave there (S, P in water; air is skipped) divided by the largest distance to a neighbouring node. `at` is a
named tuple with the position `(x, y, z)`, velocity `v` and spacing `h` of the worst node. In anisotropic media the velocities
are those of the model fields (along the symmetry axis); for a general elastic tensor (`c11` … `c66`) √(c55/ρ) and
√(c33/ρ), the speeds of the solvers for it.

Below about 5 points per wavelength the numerical dispersion of both solvers grows quickly. Waves that travel many
wavelengths need more (8 to 10 points per wavelength).
"""
function points_per_wavelength(model::CartData, fmax)
    X, Y, Z = model.x.val, model.y.val, model.z.val
    v = slowest_velocity(model)
    dims = size(X)
    best, at = Inf, (; x=NaN, y=NaN, z=NaN, v=NaN, h=NaN)
    for I in CartesianIndices(X)
        v[I] > 0 || continue
        h = 0.0
        for d in 1:3
            dims[d] == 1 && continue
            J = I[d] < dims[d] ? I + CartesianIndex(ntuple(e -> e == d, 3)) : I - CartesianIndex(ntuple(e -> e == d, 3))
            h = max(h, hypot(X[J] - X[I], Y[J] - Y[I], Z[J] - Z[I]))
        end
        p = v[I] / (fmax * h)
        if p < best
            best, at = p, (; x=X[I], y=Y[I], z=Z[I], v=v[I], h)
        end
    end
    return best, at
end

"""
    h = grid_spacing(v, fmax; ppw=5)
    h = grid_spacing(model, fmax; ppw=5)

The largest grid spacing [km] with `ppw` points per wavelength at the frequency `fmax` [Hz] for the velocity `v` [km/s],
or for the slowest wave in `model` (S velocity, P in water). For example a magma chamber with vs = 0.5 km/s and a source
up to 2 Hz need h ≤ 0.05 km. On a grid stretched in depth or a deformed mesh, the spacing can grow with the velocity
(see [`points_per_wavelength`](@ref)).
"""
grid_spacing(v::Real, fmax; ppw=PPW) = v / (fmax * ppw)
grid_spacing(model::CartData, fmax; ppw=PPW) = grid_spacing(minimum(filter(>(0), slowest_velocity(model))), fmax; ppw)

"""
Warn if the grid of `model` has fewer than `ppw` points per wavelength at the highest frequency of the sources (the check
of `simulate`; once per model, source band and process).
"""
function warn_resolution(model::CartData, sources, stf; ppw=PPW)
    MPI.Initialized() && MPI.Comm_rank(MPI.COMM_WORLD) != 0 && return nothing
    fmax = max_frequency(sources; stf)
    (isfinite(fmax) && fmax > 0) || return nothing
    p, at = points_per_wavelength(model, fmax)
    p >= ppw && return nothing
    @warn @sprintf("""The grid resolves the sources only with %.1f points per wavelength (fewer than %d): the sources reach %.3g Hz, \
                   and at (%.3g, %.3g, %.3g) km the wavelength is %.3g km (v = %.3g km/s) with a grid spacing of %.3g km. Expect \
                   numerical dispersion. Use a spacing of at most %.3g km there, a longer `trise` (lower frequencies) or a \
                   higher minimum velocity. This grid resolves %.3g Hz. (Silence with check_resolution = false.)""",
                   p, ppw, fmax, at.x, at.y, at.z, at.v / fmax, at.v, at.h, grid_spacing(at.v, fmax; ppw), fmax * p / ppw) maxlog = 1 _id = hash((size(model), fmax, p))
    return nothing
end
