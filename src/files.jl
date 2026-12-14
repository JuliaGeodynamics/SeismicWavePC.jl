# File formats of OpenSWPC: SAC seismograms (written and read here) and netCDF velocity models (read by the NCDatasets extension).

"""
    model = read_netcdf(file)

Read a 2D or 3D velocity model in the netCDF format of OpenSWPC (`vmodel_type = "velm"`, as written by
`OpenSWPC.write_netcdf`) and return it as a `CartData` that can be passed to [`simulate`](@ref).

The file has the coordinates `x`, (`y`,) `z` [km, z is depth] and the fields `rho` [g/cm³], `Qp`, `Qs` and either `vp`, `vs`
[km/s] or `mu`, `lambda` [g/cm³ (km/s)²]. In the result, `z` points up, `rho` is in kg/m³ and `vp`, `vs` are present; other
fields are kept. Every grid point is a cell centre (OpenSWPC places cell `i` half a cell further, at `x[i] + dx/2`).

Requires `using NCDatasets`.
"""
function read_netcdf end

# NCDatasets is an optional dependency (package extension): a clear error without it
const NETCDF_HINT = "netCDF files need the optional package NCDatasets: add it and load it with `using NCDatasets`"
read_netcdf(file::Any...) = error(NETCDF_HINT)

# ------------------------------------------------------------------ SAC

const SAC_UNDEF = -12345
# The header of SAC files (version 6) in file order: 70 floats, 40 integers (and logicals), 23 strings (8 characters, kevnm
# 16); `nothing`: internal or unused words
const SAC_FLOATS = (:delta, :depmin, :depmax, :scale, :odelta, :b, :e, :o, :a, nothing,
                    :t0, :t1, :t2, :t3, :t4, :t5, :t6, :t7, :t8, :t9,
                    :f, :resp0, :resp1, :resp2, :resp3, :resp4, :resp5, :resp6, :resp7, :resp8, :resp9,
                    :stla, :stlo, :stel, :stdp, :evla, :evlo, :evel, :evdp, :mag,
                    :user0, :user1, :user2, :user3, :user4, :user5, :user6, :user7, :user8, :user9,
                    :dist, :az, :baz, :gcarc, nothing, nothing, :depmen, :cmpaz, :cmpinc, :xminimum,
                    :xmaximum, :yminimum, :ymaximum, nothing, nothing, nothing, nothing, nothing, nothing, nothing)
const SAC_INTS = (:nzyear, :nzjday, :nzhour, :nzmin, :nzsec, :nzmsec, :nvhdr, :norid, :nevid, :npts,
                  nothing, :nwfid, :nxsize, :nysize, nothing, :iftype, :idep, :iztype, nothing, :iinst,
                  :istreg, :ievreg, :ievtyp, :iqual, :isynth, :imagtyp, :imagsrc, nothing, nothing, nothing,
                  nothing, nothing, nothing, nothing, nothing, :leven, :lpspol, :lovrok, :lcalda, nothing)
const SAC_LOGICALS = (:leven, :lpspol, :lovrok, :lcalda)
const SAC_STRINGS = (:kstnm, :kevnm, :khole, :ko, :ka, :kt0, :kt1, :kt2, :kt3, :kt4, :kt5, :kt6, :kt7, :kt8, :kt9,
                     :kf, :kuser0, :kuser1, :kuser2, :kcmpnm, :knetwk, :kdatrd, :kinst)
const SAC_TIME = (:nzyear, :nzjday, :nzhour, :nzmin, :nzsec, :nzmsec)
"The names of the header of [`read_sac`](@ref): every named header word and `reftime`."
const SAC_NAMES = (Tuple(n for n in SAC_FLOATS if n !== nothing)..., Tuple(n for n in SAC_INTS if n !== nothing)..., SAC_STRINGS...,
                   :reftime)
sac_width(m) = m == 2 ? 16 : 8                     # (characters of the string header m)

"""
    write_sac(result::Seismograms, dir="."; title="swpc", source=nothing, quantities=(:v,), rotate=:none, channels=nothing,
              proj=nothing, reftime=nothing, gcarc=nothing, model=nothing, na=20, periodic=false, headers=(;))

Write the seismograms as SAC files, one per station and component, as OpenSWPC does:
`dir/<title>.<solver>.<station>.<component>.sac` with solver `psv`, `sh` or `3d`. `quantities` are any of
- `:v`: velocity `Vx`, `Vy`, `Vz` [nm/s]
- `:u`: displacement `Ux`, `Uy`, `Uz` [nm]
- `:stress`: `Sxx`, `Syy`, `Szz`, `Syz`, `Sxz`, `Sxy` [Pa]
- `:strain`: `Exx`, …, `Exy`
with the units of OpenSWPC. Unlike OpenSWPC, `x` points east (`cmpaz = 90`), `y` north and `z` up, also for the stress and
strain components. The station name is `kstnm` (cut to 8 characters, with a warning; an error if two names become equal), its
height `stel - stdp` [m]: for a station with `surface = true`, `stdp = 0` and `stel` the height of the surface where the
solver records it, from the `model` (undefined without it, with a warning: the solvers ignore the `z` of such stations); for
others `stel = 0` (the model's z = 0) and `stdp` = -1000 z. Returns the file names.

- `source`: a `MomentTensorSource` or `ForceSource` adds its depth (`evdp` [km]), `dist` [km], `gcarc` (`dist`/111.195 km),
  `az`, `baz` (in 2D in the x-z plane of the model), origin time `o` and the moment tensor (`user0`–`user5`: xx, yy, zz, yz, xz, xy [N m]) or force (`user0`–`user2`
  [N]). A [`TeleseismicWave`](@ref) adds `baz`, the angle of incidence `user1` [°] and the wave (`kuser0` = `P`, `SV`, `SH`);
  with the `model` of the simulation also the ray parameter `user0` [s/km] (see [`ray_parameter`](@ref)), with `gcarc` [°]
  the epicentral distance (`gcarc`, `dist`, `evdp = 0`: only a label, the wave is a plane wave).
- `model`: the model of the simulation (`CartData` or `DistributedModel`): the elevation `stel` of the surface stations (where
  the solver records them, `SeismicWavePC.surface_heights`; with `na`, `periodic` as given to `simulate` if not the defaults),
  and the ray parameter of a `TeleseismicWave` (unless `headers` has `user0`). Where the model has no surface at a station
  (a column of air), `stel` is undefined, with a warning.
- `rotate = :zrt`: velocities and displacements as radial (`R`, away from the source), transverse (`T`) and vertical (`Z`)
  components (`Vr`, `Vt`, `Vz`), with ObsPy's convention: `T` is `R` turned 90° clockwise (seen from above), `cmpaz` of R
  is `baz + 180`, of T `baz + 270`. In 2D: R and Z (P-SV) or T (SH). Needs a `source`.
- `channels`: e.g. `"BH"`: SEED-like component names `BHE`, `BHN`, `BHZ` (x, y, z) or `BHR`, `BHT`, `BHZ`, for one of
  `quantities = (:v,)` or `(:u,)`.
- `proj`: the `ProjectionPoint` of the model: station (`stla`, `stlo`) and event (`evla`, `evlo`) coordinates, and true
  azimuths (the model's `y` axis is UTM grid north, a few degrees off true north away from the central meridian). With a
  `TeleseismicWave` and `gcarc`, every station gets its own event at `gcarc` along its backazimuth.
- `reftime`: a `DateTime`: the reference time of the files (time 0 of the simulation); `b` is the first time.
- `headers`: further headers for all files, applied last, e.g. `(; knetwk="XX", a=12.3)`.
"""
function write_sac(r::Seismograms, dir="."; title="swpc", source=nothing, quantities=(:v,), rotate=:none, channels=nothing,
                   proj=nothing, reftime=nothing, gcarc=nothing, model=nothing, na=20, periodic=false, headers=(;))
    solver = r.components == (:x, :z) ? "psv" : r.components == (:y,) ? "sh" : "3d"
    all(in((:v, :u, :stress, :strain)), quantities) || error("quantities must be :v, :u, :stress or :strain, got $quantities")
    rotate in (:none, :zrt) || error("write_sac: rotate must be :none or :zrt, got :$rotate")
    rotate === :zrt && source === nothing && error("write_sac: rotate = :zrt needs the source (for the backazimuth)")
    channels === nothing || Tuple(quantities) in ((:v,), (:u,)) || error("write_sac: with channels, quantities must be (:v,) or (:u,)")
    gcarc === nothing || source isa TeleseismicWave || error("write_sac: gcarc is for a TeleseismicWave source")
    dt = length(r.t) > 1 ? r.t[2] - r.t[1] : 1.0
    abs(1e6dt - round(1e6dt)) > 1e-3 && @warn "write_sac: the sample interval $dt s is not a whole number of µs (SAC stores it in single precision)"
    # (the ray parameter: not when given in the headers)
    p = model === nothing || !(source isa TeleseismicWave) || haskey(headers, :user0) ? nothing : ray_parameter(source, model)
    is2d = length(r.components) < 3
    check_sac_station_names(r.stations)
    elevation = sac_elevations(r.stations, model; warn=!haskey(headers, :stel), na, periodic)
    mkpath(dir)
    files = String[]
    for (n, st) in enumerate(r.stations)
        geo = station_geography(st, proj)
        src, bazm = sac_source(source, st, is2d, proj, geo, gcarc, p)
        rotate === :zrt && bazm === nothing && error("write_sac: station $(st.name) is at the epicentre: no radial direction")
        stah = (; kstnm=st.name, kevnm=title, elevation[n]..., reftime, Base.structdiff(geo, (; γ=0))...)
        for q in quantities
            unit, idep = q === :v ? (1.0e9, 7) : q === :u ? (1.0e9, 6) : (1.0, 5)
            for (comp, y, cmpaz, cmpinc) in sac_traces(r, q, n, rotate, bazm, geo.γ)
                name = sac_channel(q, comp, channels)
                file = joinpath(dir, "$title.$solver.$(st.name).$name.sac")
                write_sac(file, r.t, y .* unit; merge(stah, src, (; kcmpnm=name, idep, cmpaz, cmpinc), headers)...)
                push!(files, file)
            end
        end
    end
    return files
end

"""
The traces of quantity `q` at station `n`: (component, data, cmpaz, cmpinc). `rotate = :zrt`: R, T, Z for the backazimuth
`bazm` in the model frame (R = -sin(baz) x - cos(baz) y, T = -cos(baz) x + sin(baz) y); `γ`: the true azimuth of the model's
y axis.
"""
function sac_traces(r, q, n, rotate, bazm, γ)
    if q in (:stress, :strain)
        A = q === :stress ? r.stress : r.strain
        return [(c, A[:, k, n], nothing, nothing) for (k, c) in enumerate(r.tensor_components)]
    end
    A = q === :v ? r.v : r.u
    if rotate === :none
        orientation = (x=(90.0 + γ, 90.0), y=(γ, 90.0), z=(0.0, 0.0))
        return [(c, A[:, k, n], mod(orientation[c][1], 360), orientation[c][2]) for (k, c) in enumerate(r.components)]
    end
    comp(c) = (k = findfirst(==(c), r.components); k === nothing ? zeros(length(r.t)) : A[:, k, n])
    s, c = sind(bazm), cosd(bazm)
    traces = Tuple{Symbol,Vector{Float64},Float64,Float64}[]
    :x in r.components && push!(traces, (:r, -s .* comp(:x) .- c .* comp(:y), mod(bazm + γ + 180, 360), 90.0))
    :y in r.components && push!(traces, (:t, -c .* comp(:x) .+ s .* comp(:y), mod(bazm + γ + 270, 360), 90.0))
    :z in r.components && push!(traces, (:z, comp(:z), 0.0, 0.0))
    return traces
end

"""
The station elevation headers of the `stations`: `stel` [m], the elevation of the surface, and `stdp` [m], the depth of the
station below it, with `stel - stdp` the height of the station. A surface station: `stel` the height of the surface of
the `model` where the solver records it, `stdp = 0`; without a model `stel` is undefined (with a warning), as the solvers
ignore its `z`. A buried one: `stel = 0` (the model's z = 0), `stdp = -1000 z`.
"""
function sac_elevations(stations, model; warn=true, na=20, periodic=false)
    top = model === nothing ? fill(nothing, length(stations)) : surface_heights(model, stations; na, periodic)
    unknown = [st.name for (st, h) in zip(stations, top) if st.surface && h === nothing]
    if warn && !isempty(unknown)
        list = join(first(unknown, 5), ", ") * (length(unknown) > 5 ? ", …" : "")
        @warn model === nothing ? "write_sac: without the `model`, the elevation `stel` of the station(s) at the surface ($list) is left undefined: give the model of the simulation" :
                                  "write_sac: the station(s) $list have no surface in the model (a column of air, or outside): their elevation `stel` is left undefined"
    end
    return [st.surface ? (; stel=h === nothing ? nothing : 1.0e3 * h, stdp=0.0) : (; stel=0.0, stdp=-1.0e3 * st.z)
            for (st, h) in zip(stations, top)]
end

"SAC station names (`kstnm`) have 8 characters: stop when longer names become equal, warn when they are cut."
function check_sac_station_names(stations)
    names = [first(st.name, 8) for st in stations]
    allunique(names) || error("write_sac: the station names $(join(unique(st.name for st in stations if count(==(first(st.name, 8)), names) > 1), ", ")) are equal in their first 8 characters (SAC station names, kstnm, have 8)")
    long = [st.name for st in stations if length(st.name) > 8]
    isempty(long) || @warn "write_sac: station names are cut to 8 characters in the SAC header kstnm (the file names keep them): $(join(long, ", "))"
    return nothing
end

const SAC_CHANNEL = (x="E", y="N", z="Z", r="R", t="T")
"The component name of quantity `q`, component `c`: OpenSWPC's (`Vx`, `Vr`, `Sxy`, …) or `channels` * E, N, Z, R, T."
sac_channel(q, c, ::Nothing) = (q === :v ? "V" : q === :u ? "U" : q === :stress ? "S" : "E") * string(c)
sac_channel(q, c, channels::AbstractString) = channels * SAC_CHANNEL[c]

"Station coordinates (`stla`, `stlo`) with a projection, and `γ`, the true azimuth of the model's y axis there (0 without)."
station_geography(st, ::Nothing) = (; γ=0.0)
function station_geography(st, proj::ProjectionPoint)
    lon, lat, _ = unproject(st.x, st.y, 0.0, proj)
    return (; stla=lat, stlo=lon, γ=convergence(st.x, st.y, proj))
end

"""
The SAC headers of the source of the seismograms at the station `st` and the backazimuth in the model frame for the
rotation (`nothing`: none). `geo`: of the station (`station_geography`), `p`: the ray parameter of a TeleseismicWave.
"""
sac_source(::Nothing, st, is2d, proj, geo, gcarc, p) = ((;), nothing)
function sac_source(s::Union{MomentTensorSource,ForceSource}, st, is2d, proj, geo, gcarc, p)
    dx, dy = st.x - s.x, is2d ? 0.0 : st.y - s.y                 # (2D: in the x-z plane of the model)
    dist = hypot(dx, dy)
    az = mod(atand(dx, dy) + geo.γ, 360)
    h = (; evdp=-s.z, dist, az, baz=mod(az + 180, 360), gcarc=dist / KM_PER_DEGREE, o=s.t0)     # evdp [km], az from north
    h = merge(h, s isa MomentTensorSource ? NamedTuple{(:user0, :user1, :user2, :user3, :user4, :user5)}(s.M0 .* s.M) :
                                            NamedTuple{(:user0, :user1, :user2)}(s.F))
    if proj !== nothing
        evlo, evla, _ = unproject(s.x, s.y, s.z, proj)
        h = merge(h, (; evla, evlo))
    end
    bazm = dist == 0 ? nothing : mod(atand(-dx, -dy), 360)
    return h, bazm
end
function sac_source(w::TeleseismicWave, st, is2d, proj, geo, gcarc, p)
    bazm = is2d ? (sind(w.backazimuth) > 0 ? 90.0 : 270.0) : mod(w.backazimuth, 360)
    baz = mod(bazm + geo.γ, 360)
    h = (; baz, user1=w.angle, kuser0=uppercase(string(w.wave)))
    p === nothing || (h = merge(h, (; user0=p)))
    if gcarc !== nothing
        h = merge(h, (; gcarc, dist=gcarc * KM_PER_DEGREE, evdp=0.0))
        if proj !== nothing                                     # (an event per station, at gcarc along its backazimuth)
            evla, evlo = sphere_reach(geo.stla, geo.stlo, baz, gcarc)
            h = merge(h, (; evla, evlo, az=sphere_azimuth(evla, evlo, geo.stla, geo.stlo)))
        end
    end
    return h, bazm
end
sac_source(s, args...) = error("write_sac: no SAC headers for a source of type $(typeof(s)); give one MomentTensorSource, ForceSource or TeleseismicWave")

"""
    p = ray_parameter(wave::TeleseismicWave, model)

The ray parameter (horizontal slowness) [s/km] of a teleseismic plane wave: `sin(angle) / v` with `v` the P (`:p`) or S
(`:sv`, `:sh`) velocity at the bottom of the model below the corner of its box (the half-space of the layered background,
as in the simulation). Isotropic half-spaces only. `model`: a `CartData` or `DistributedModel`.
"""
function ray_parameter(w::TeleseismicWave, model::Union{CartData,DistributedModel})
    ax = model_axes(model)
    x0, y0 = w.box[1], length(w.box) == 5 ? w.box[3] : 0.0
    c = column_fields(model, argmin(abs.(ax.x .- x0)), argmin(abs.(ax.y .- y0)))
    k = argmin(c.z)
    any(f -> haskey(c, f) && c[f][k] != 0, (:epsilon, :delta, :gamma)) &&
        error("ray_parameter: the half-space is anisotropic; give the ray parameter yourself, e.g. write_sac(...; headers = (; user0 = p)) [s/km]")
    return sind(w.angle) / c[w.wave === :p ? :vp : :vs][k]
end

# ------------------------------------------------------------------ geography (spherical Earth)

const KM_PER_DEGREE = 111.195                          # (6371 km)

"Azimuth [° from north] of the point (`lat2`, `lon2`) seen from (`lat1`, `lon1`) on a sphere."
sphere_azimuth(lat1, lon1, lat2, lon2) =
    mod(atand(sind(lon2 - lon1) * cosd(lat2), cosd(lat1) * sind(lat2) - sind(lat1) * cosd(lat2) * cosd(lon2 - lon1)), 360)

"The point (latitude, longitude in [-180, 180)) at the angular distance `Δ` [°] in the direction `az` from (`lat`, `lon`)."
function sphere_reach(lat, lon, az, Δ)
    la = asind(sind(lat) * cosd(Δ) + cosd(lat) * sind(Δ) * cosd(az))
    return la, mod(lon + atand(sind(az) * sind(Δ) * cosd(lat), cosd(Δ) - sind(lat) * sind(la)) + 180, 360) - 180
end

"Geographic coordinates (longitude, latitude, z) of the model point `x, y, z` [km] (the inverse of `project`)."
function unproject(x, y, z, proj::ProjectionPoint)
    A(v) = fill(Float64(v), 2, 1, 1)    # two copies: GeophysicalModelGenerator 0.10 fails on single-point data
    g = convert(GeoData, convert2UTMzone(CartData(A(x), A(y), A(z), (z=A(z),)), proj))
    return g.lon.val[1], g.lat.val[1], g.depth.val[1]
end

"The true azimuth [°] of the model's y axis (UTM grid north) at `x, y` [km]: the meridian convergence."
function convergence(x, y, proj::ProjectionPoint; h=0.5)
    lon1, lat1, _ = unproject(x, y - h, 0.0, proj)
    lon2, lat2, _ = unproject(x, y + h, 0.0, proj)
    return mod(sphere_azimuth(lat1, lon1, lat2, lon2) + 180, 360) - 180
end

"""
    write_sac(file, t, data; headers...)

Write one evenly sampled time series to the SAC file `file` (little endian, header version 6): the times `t` [s] give
`delta`, `b`, `e` and `npts`; `depmin`, `depmax`, `depmen` come from `data`. Any other SAC header is set by name, e.g.
`write_sac("st.BHZ.sac", t, v; kstnm="ST01", kcmpnm="BHZ", cmpaz=0, cmpinc=0, idep=7, stla=-2.76, stlo=35.91)`;
`nothing` leaves a header undefined, `reftime = DateTime(…)` sets the reference time (`nzyear`, …, `nzmsec`). Strings are
ASCII, cut to 8 characters (`kevnm` 16). Always written: `iftype = 1` (time series), `leven = 1`, `lpspol = 1`, `lovrok = 1`,
`lcalda = 0`, and `iztype = 9` (reference time at `b`) when `b = 0`. Returns `file`.
"""
function write_sac(file::AbstractString, t::AbstractVector{<:Real}, data::AbstractVector{<:Real}; headers...)
    n = length(data)
    n == length(t) && n >= 1 || error("write_sac: t and data must have the same length (at least 1)")
    dt = n > 1 ? (t[end] - t[1]) / (n - 1) : 1.0
    n <= 2 || all(d -> isapprox(d, dt; rtol=1e-4), diff(t)) || error("write_sac: the samples must be evenly spaced in time")
    y = Float32.(data)
    f, i, k = fill(Float32(SAC_UNDEF), 70), fill(Int32(SAC_UNDEF), 40), [rpad("-12345", sac_width(m)) for m in 1:23]
    defaults = (; delta=dt, depmin=minimum(y), depmax=maximum(y), depmen=sum(y) / n, b=t[1], e=t[end], nvhdr=6, npts=n,
                iftype=1, iztype=t[1] == 0 ? 9 : 5, leven=true, lpspol=true, lovrok=true, lcalda=false)
    for (name, v) in pairs(merge(defaults, (; headers...)))
        set_sac_header!(f, i, k, name, v)
    end
    open(file, "w") do io
        write(io, htol.(f), htol.(i))
        foreach(s -> write(io, s), k)
        write(io, htol.(y))
    end
    return file
end

function set_sac_header!(f, i, k, name, v)
    if name === :reftime
        v === nothing && return nothing
        v isa DateTime || error("write_sac: reftime must be a DateTime, got $v")
        times = (Dates.year(v), Dates.dayofyear(v), Dates.hour(v), Dates.minute(v), Dates.second(v), Dates.millisecond(v))
        foreach((n, x) -> set_sac_header!(f, i, k, n, x), SAC_TIME, times)
        return nothing
    end
    m = findfirst(==(name), SAC_FLOATS)
    m === nothing || return (f[m] = v === nothing ? SAC_UNDEF : v; nothing)
    m = findfirst(==(name), SAC_INTS)
    m === nothing || return (i[m] = v === nothing ? SAC_UNDEF : v; nothing)
    m = findfirst(==(name), SAC_STRINGS)
    m === nothing && error("write_sac: unknown SAC header $name")
    s = v === nothing ? "-12345" : string(v)
    isascii(s) || error("write_sac: the SAC header $name must be ASCII, got \"$s\"")
    k[m] = rpad(first(s, sac_width(m)), sac_width(m))
    return nothing
end

"""
    t, v, header = read_sac(file)

Read a SAC file (evenly sampled time series, either byte order; for example an OpenSWPC seismogram): times `t` [s], data
`v` (`Float32`) and a `NamedTuple` with every named header of SAC version 6 (`delta`, `b`, `stla`, `cmpaz`, `kstnm`,
`kcmpnm`, …: single-precision floats, integers, `Bool` for `leven`, `lpspol`, `lovrok`, `lcalda`, and strings) and
`reftime`, the reference time as a `DateTime`. Undefined headers (-12345) and empty strings are `nothing`; strings end
at the first NUL byte.
"""
function read_sac(file)
    bytes = read(file)
    length(bytes) >= 632 || error("read_sac: $file is too short for a SAC file")
    for conv in (ltoh, ntoh)                                 # (little, then big endian)
        i = Int.(conv.(reinterpret(Int32, bytes[281:440])))
        1 <= i[7] <= 7 || continue                           # nvhdr
        f = conv.(reinterpret(Float32, bytes[1:280]))
        npts = i[10]
        npts >= 0 && length(bytes) >= 632 + 4npts || error("read_sac: $file is shorter than its $npts samples")
        i[16] == 1 || error("read_sac: $file is not a time series (iftype = $(i[16]))")
        i[36] == 0 && error("read_sac: $file is not evenly sampled (leven = 0)")
        f[6] == SAC_UNDEF && error("read_sac: $file has no begin time (b)")
        v = conv.(reinterpret(Float32, bytes[633:632+4npts]))
        value(x) = x == SAC_UNDEF ? nothing : x
        floats = (value(f[m]) for (m, n) in enumerate(SAC_FLOATS) if n !== nothing)
        ints = (n in SAC_LOGICALS && i[m] != SAC_UNDEF ? i[m] != 0 : value(i[m]) for (m, n) in enumerate(SAC_INTS) if n !== nothing)
        offsets = cumsum((440, (sac_width(m) for m in 1:22)...))
        strings = map(1:23) do m                     # (the bytes of each field up to the first NUL, as ObsPy)
            field = bytes[offsets[m]+1:offsets[m]+sac_width(m)]
            s = strip(String(field[1:something(findfirst(iszero, field), length(field) + 1)-1]))
            isempty(s) || s == "-12345" ? nothing : String(s)
        end
        nz = value.(i[1:6])
        reftime = any(isnothing, nz) ? nothing : DateTime(nz[1]) + Dates.Day(nz[2] - 1) + Dates.Hour(nz[3]) + Dates.Minute(nz[4]) +
                                                 Dates.Second(nz[5]) + Dates.Millisecond(nz[6])
        header = NamedTuple{SAC_NAMES,NTuple{length(SAC_NAMES),Any}}((floats..., ints..., strings..., reftime))
        delta, b = parse(Float64, string(f[1])), parse(Float64, string(f[6]))    # (the shortest decimals of the floats)
        return b .+ delta .* (0:npts-1), v, header
    end
    error("read_sac: $file is not a SAC file (header version not found)")
end

"""
    observed = read_seismograms(files; stations=nothing, components=(:x, :y, :z), t=nothing, unit=1e-9, reftime=nothing,
                                proj=nothing, xazimuth=nothing, select=nothing)

Read recorded (or synthetic) SAC files as [`Seismograms`](@ref) of the velocity, e.g. the observed data of
[`misfit_gradient`](@ref). `files`: the file names, or a directory (all its `.sac` files). The traces are grouped by
station (`kstnm`) and projected onto the model components `components` (`(:x, :z)` or `(:y,)` for 2D simulations) by
least squares, from their orientation (`cmpaz`, `cmpinc`): any set of components that spans the model axes works (x, y,
z; E, N, Z; R, T, Z; 1, 2, Z). Without `cmpaz`, `cmpinc` the orientation comes from the last letter of SEED channel names
(`BHZ`, `HHN`, `BHE`, …). Velocity traces (`idep` 7) and traces of unknown type (`idep` 5 or undefined) are used;
displacement and acceleration traces and the stress and strain files of [`write_sac`](@ref) (`Sxx`, …, `Exy`) are left
out. The files of OpenSWPC can be read: its vertical components `Vz` (positive up, but written with `cmpinc = 90`) are
taken as vertical; its x axis points north (`cmpaz` 0, or the rotation `phi` of its model), so for its 2D files give
`xazimuth` (0 for `phi = 0`).

The traces of one station must come from one sensor: one network, location and band code (`knetwk`, `khole`, the first
two letters of SEED channel names), with no two traces of the same orientation; choose one with `select`.

- `stations`: the `Station`s (their names, cut to 8 characters, are the `kstnm` of the files; others are left out);
  without them the stations are placed from `stla`, `stlo` and the elevation `stel - stdp` (or `-stdp`) with `proj`.
- `t`: the times of the samples [s]; the traces are resampled to them (windowed sinc, zero outside the records): finer
  times interpolate the samples (frequencies up to 0.8 of the Nyquist frequency of the files are kept to 0.1 %); coarser
  times are low-pass filtered (up to 0.8 of their Nyquist frequency kept, above their Nyquist frequency suppressed by
  more than 60 dB). `nothing`: the times of the files, which must then all be the same.
- `reftime`: a `DateTime` for time 0; the times of every file are shifted by its own reference time. `nothing`: the times
  in the files (`b`, `delta`); a warning if their reference times differ.
- `unit`: of the data in SI units (`1e-9`: nm/s, as written by [`write_sac`](@ref)).
- `xazimuth`: the true azimuth [°] of the model's x axis (90: east); default 90, or with `proj` the azimuth of UTM grid east
  at every station.
- `select`: a function of the header (of [`read_sac`](@ref)) that keeps a file, e.g. `h -> h.khole == "00"` or
  `h -> startswith(h.kcmpnm, "HH")`.

The displacements of the result are `NaN` and it has no stress or strain. No instrument response or filter is applied.
"""
function read_seismograms(files; stations=nothing, components=(:x, :y, :z), t=nothing, unit=1e-9, reftime=nothing,
                          proj=nothing, xazimuth=nothing, select=nothing)
    components in ((:x, :y, :z), (:x, :z), (:y,)) || error("read_seismograms: components must be (:x, :y, :z), (:x, :z) or (:y,)")
    paths = files isa AbstractString ? (isdir(files) ? filter(f -> lowercase(splitext(f)[2]) == ".sac", readdir(files; join=true)) : [files]) :
            collect(files)
    traces, skipped, nother = [], String[], 0
    for file in paths
        tf, v, h = read_sac(file)
        select === nothing || select(h) || continue
        if !(h.idep in (nothing, 5, 7)) || sac_tensor_channel(h.kcmpnm)        # (displacement, acceleration, stress, strain)
            nother += 1
            continue
        end
        o = sac_orientation(h)
        o === nothing && (push!(skipped, file); continue)
        h.kstnm === nothing && error("read_seismograms: $file has no station name (kstnm)")
        if reftime !== nothing
            h.reftime === nothing && error("read_seismograms: $file has no reference time")
            tf = tf .+ Dates.value(h.reftime - reftime) / 1000
        end
        push!(traces, (; name=h.kstnm, sensor=sac_sensor(h), file, t=tf, v, d=sac_direction(o...), h))
    end
    isempty(skipped) || @warn "read_seismograms: $(length(skipped)) file(s) without orientation (cmpaz, cmpinc, or a SEED channel name ending in Z, N or E) left out: $(join(basename.(skipped), ", "))"
    other = nother == 0 ? "" : " ($nother displacement, acceleration, stress or strain files left out)"
    isempty(traces) && error("read_seismograms: no velocity traces in the files$other")
    refs = unique(tr.h.reftime for tr in traces)
    reftime === nothing && length(refs) > 1 &&
        @warn "read_seismograms: the files have $(length(refs)) different reference times ($(join(first(refs, 3), ", "))$(length(refs) > 3 ? ", …" : "")); the times b of the files are used as they are: give reftime to align them"
    sts = if stations !== nothing
        collect(Station, stations)
    else
        proj === nothing && error("read_seismograms: give the stations, or proj to place them from stla and stlo")
        map(unique(tr.name for tr in traces)) do name
            h = first(tr.h for tr in traces if tr.name == name)
            (h.stla === nothing || h.stlo === nothing) && error("read_seismograms: station $name has no stla, stlo")
            depth = something(h.stdp, 0.0) / 1e3
            Station(name, Float64(h.stlo), Float64(h.stla), something(h.stel, 0.0) / 1e3 - depth, proj; surface=depth == 0)
        end
    end
    kstnm(st) = first(st.name, 8)
    missing_st = [st.name for st in sts if !any(tr -> tr.name == kstnm(st), traces)]
    isempty(missing_st) ||
        error("read_seismograms: no velocity traces of the station(s) $(join(missing_st, ", ")); the files have the stations (kstnm) $(join(unique(tr.name for tr in traces), ", "))$other")
    traces = [tr for tr in traces if any(s -> kstnm(s) == tr.name, sts)]
    tq = if t === nothing
        t1 = first(traces).t
        all(tr -> length(tr.t) == length(t1) && isapprox(tr.t, t1; atol=1e-6 * max(step(t1), 1e-12)), traces) ||
            error("read_seismograms: the files have different times; give t to resample them")
        collect(Float64, t1)
    else
        collect(Float64, t)
    end
    v = zeros(length(tq), length(components), length(sts))
    axis = (x=1, y=2, z=3)
    for (n, st) in enumerate(sts)
        trs = [tr for tr in traces if tr.name == kstnm(st)]
        sensors = unique(tr.sensor for tr in trs)
        length(sensors) == 1 ||
            error("read_seismograms: station $(st.name) has traces of $(length(sensors)) sensors (network.station.location.band: $(join(join.(sensors, "."), ", "))); choose one with select, e.g. select = h -> h.khole == \"00\"")
        for a in eachindex(trs), b in a+1:lastindex(trs)
            abs(LinearAlgebra.dot(trs[a].d, trs[b].d)) > 1 - 1e-6 &&
                error("read_seismograms: two traces of station $(st.name) have the same orientation: $(basename(trs[a].file)), $(basename(trs[b].file)); choose one with select")
        end
        xaz = xazimuth !== nothing ? xazimuth : proj === nothing ? 90.0 : 90.0 + convergence(st.x, st.y, proj)
        R = sac_direction(xaz, 90.0), sac_direction(xaz - 90, 90.0), sac_direction(0.0, 0.0)  # the model axes (E, N, up)
        D = [LinearAlgebra.dot(tr.d, R[axis[c]]) for tr in trs, c in components]          # the model components of every trace
        LinearAlgebra.rank(D; rtol=1e-6) == length(components) ||
            error("read_seismograms: the traces of station $(st.name) do not span the components $components")
        S = reduce(hcat, (t === nothing ? Float64.(tr.v) : sinc_resample(tr.t, tr.v, tq) for tr in trs))
        v[:, :, n] .= unit .* (S * transpose(LinearAlgebra.pinv(D)))
    end
    nt, ns = length(tq), length(sts)
    return Seismograms(tq, v, fill(NaN, size(v)), zeros(nt, 0, ns), zeros(nt, 0, ns), sts, components, (), nothing)
end

"The unit vector (east, north, up) of the orientation `cmpaz`, `cmpinc` [°] (inclination from up)."
sac_direction(az, inc) = (sind(inc) * sind(az), sind(inc) * cosd(az), cosd(inc))

const SEED_CHANNEL = r"^[A-Z][A-Z0-9][A-Z0-9]$"
"A stress or strain trace of `write_sac` or OpenSWPC (`Sxx`, …, `Exy`)."
sac_tensor_channel(c) = c !== nothing && occursin(r"^[SE](xx|yy|zz|yz|xz|xy)$", c)
"The sensor of a trace: network, station, location and band code (the first two letters of a SEED channel name)."
sac_sensor(h) = (something(h.knetwk, ""), h.kstnm, something(h.khole, ""),
                 h.kcmpnm !== nothing && occursin(SEED_CHANNEL, h.kcmpnm) ? h.kcmpnm[1:2] : "")

"""
The orientation (cmpaz, cmpinc) [°] of a trace from its header, or from the last letter (Z, N, E) of a SEED channel name;
or `nothing`. OpenSWPC writes its vertical components `Vz`, `Uz` (positive up) with `cmpaz = 0`, `cmpinc = 90`.
"""
function sac_orientation(h)
    if h.cmpaz !== nothing && h.cmpinc !== nothing
        h.kcmpnm in ("Vz", "Uz") && h.cmpaz == 0 && h.cmpinc == 90 && return (0.0, 0.0)
        return (Float64(h.cmpaz), Float64(h.cmpinc))
    end
    (h.kcmpnm !== nothing && occursin(SEED_CHANNEL, h.kcmpnm)) || return nothing
    c = last(h.kcmpnm)
    return c == 'Z' ? (0.0, 0.0) : c == 'N' ? (0.0, 90.0) : c == 'E' ? (90.0, 90.0) : nothing
end

# Resampling of time series: a Kaiser-windowed sinc of RESAMPLE_R samples (of the coarser sampling) on each side
const RESAMPLE_R, RESAMPLE_B, RESAMPLE_CUT = 24, 8.0, 0.9
const RESAMPLE_I0B = besseli0(RESAMPLE_B)

"""
The samples `y` at the times `ts` (evenly spaced) resampled to the times `tq`: a Kaiser-windowed sinc that interpolates
the samples (`tq` finer than `ts`), or a low-pass filter with the cutoff at `RESAMPLE_CUT` of the Nyquist frequency of
`tq` (coarser). The weights are normalised to sum 1 (also at the ends of the record). Zero outside the record; times
within 1 % of a sample interval outside its ends are its end samples.
"""
function sinc_resample(ts, y, tq)
    n = length(ts)
    Δ = n > 1 ? (ts[end] - ts[1]) / (n - 1) : 1.0
    s = length(tq) > 1 ? (tq[end] - tq[1]) / (length(tq) - 1) / Δ : 1.0
    s = s < 1 + 1e-4 ? 1.0 : s                               # (equal intervals: also with the single-precision delta of SAC)
    fc = s == 1 ? 1.0 : RESAMPLE_CUT / s                     # cutoff / Nyquist frequency of ts
    L = RESAMPLE_R * s                                       # half width [samples of ts]
    return map(tq) do τ
        u = (τ - ts[1]) / Δ
        -0.01 <= u <= n - 1 + 0.01 || return 0.0
        u = clamp(u, 0, n - 1)
        num, den = 0.0, 0.0
        for k in max(0, ceil(Int, u - L)):min(n - 1, floor(Int, u + L))
            x = u - k
            w = sinc(fc * x) * besseli0(RESAMPLE_B * sqrt(max(0.0, 1 - (x / L)^2))) / RESAMPLE_I0B
            num += w * y[k+1]
            den += w
        end
        num / den
    end
end

# ------------------------------------------------------------------ Seismic Unix (SU)

"""
    write_su(result, dir="."; title="swpc", source=nothing, quantities=(:v,), model=nothing, na=20, periodic=false)

Write the seismograms of [`Seismograms`](@ref) `result` as Seismic Unix (SU) files (as SOFI): one file per quantity and
component with one trace per station, `dir/title.solver.<quantity><component>.su` (e.g. `swpc.psv.vx.su`). `quantities`:
`:v`, `:u` (m/s, m), `:stress` (Pa), `:strain`, `:p` (pressure: minus the mean normal stress, Pa), `:div` and `:curl` (of the
velocity, 1/s: needs `simulate(...; derivatives = true)`). Trace headers: station and (with `source`) source positions in m
(scaler -100: cm), receiver and source elevation, offset, sample interval (µs) and delay (ms). The receiver elevation `gelev`
of a station with `surface = true` is the height of the surface of the `model` where the solver records it (as `stel` of
[`write_sac`](@ref)); without the model (or a column of air) it is the station's `z`, with a warning (SU has no undefined
value). Samples: 32-bit floats,
little endian (as Seismic Unix on x86 and ARM). Returns the file names.
"""
function write_su(r::Seismograms, dir="."; title="swpc", source=nothing, quantities=(:v,), model=nothing, na=20, periodic=false)
    solver = r.components == (:x, :z) ? "psv" : r.components == (:y,) ? "sh" : "3d"
    all(in((:v, :u, :stress, :strain, :p, :div, :curl)), quantities) ||
        error("quantities must be :v, :u, :stress, :strain, :p, :div or :curl, got $quantities")
    dt = length(r.t) > 1 ? r.t[2] - r.t[1] : 1.0
    dtus = round(Int, 1e6dt)
    abs(dtus - 1e6dt) > 1e-3 * 1e6dt && @warn "write_su: the sample interval $dt s is rounded to $dtus µs (SU headers)"
    (dtus <= typemax(UInt16) && length(r.t) <= typemax(UInt16)) || error("write_su: SU allows at most 65535 samples and a sample interval of 65.535 ms")
    top = model === nothing ? fill(nothing, length(r.stations)) : surface_heights(model, r.stations; na, periodic)
    unknown = [st.name for (st, h) in zip(r.stations, top) if st.surface && h === nothing]
    isempty(unknown) || @warn "write_su: no surface height for the station(s) at the surface $(join(first(unknown, 5), ", "))$(length(unknown) > 5 ? ", …" : "") ($(model === nothing ? "no `model`" : "no surface in the model")): their gelev is their z"
    gelev = [something(h, st.z) for (st, h) in zip(r.stations, top)]
    mkpath(dir)
    files = String[]
    for q in quantities
        traces = if q in (:v, :u)
            data = q === :v ? r.v : r.u
            [(string(q) * string(c), data[:, k, :]) for (k, c) in enumerate(r.components)]
        elseif q in (:stress, :strain)
            data = q === :stress ? r.stress : r.strain
            [((q === :stress ? "s" : "e") * string(c), data[:, k, :]) for (k, c) in enumerate(r.tensor_components)]
        elseif q === :p
            normal = [k for (k, c) in enumerate(r.tensor_components) if c in (:xx, :yy, :zz)]
            isempty(normal) && error("write_su: no pressure for SH waves")
            [("p", -dropdims(sum(r.stress[:, normal, :]; dims=2); dims=2) ./ length(normal))]
        else
            r.div === nothing && error("write_su: :$q needs simulate(...; derivatives = true)")
            q === :div ? [("div", r.div)] : [("curl" * string(c), r.curl[:, k, :]) for (k, c) in enumerate((:x, :y, :z))]
        end
        for (name, data) in traces
            file = joinpath(dir, "$title.$solver.$name.su")
            open(file, "w") do io
                for (n, st) in enumerate(r.stations)
                    write(io, su_header(n, st, gelev[n], source, length(r.t), dtus, r.t[1]))
                    write(io, htol.(Float32.(data[:, n])))
                end
            end
            push!(files, file)
        end
    end
    return files
end

function su_header(n, st, gelev, source, ns, dtus, t0)
    h = zeros(UInt8, 240)
    i32!(o, v) = (h[o+1:o+4] .= reinterpret(UInt8, [htol(Int32(v))]))
    i16!(o, v) = (h[o+1:o+2] .= reinterpret(UInt8, [htol(Int16(v))]))
    u16!(o, v) = (h[o+1:o+2] .= reinterpret(UInt8, [htol(UInt16(v))]))
    cm(x) = round(Int32, 1e5x)                              # [km] -> [cm] (scaler -100)
    i32!(0, n); i32!(4, n); i32!(12, n)                     # tracl, tracr, tracf
    i16!(28, 1)                                             # trid: seismic data
    i32!(40, cm(gelev)); i16!(68, -100); i16!(70, -100)      # gelev; scalel, scalco
    i32!(80, cm(st.x)); i32!(84, cm(st.y))                  # gx, gy
    if source !== nothing
        i32!(36, round(Int32, 1e3hypot(st.x - source.x, st.y - source.y)))    # offset [m]
        i32!(44, cm(source.z)); i32!(48, cm(-source.z))     # selev, sdepth
        i32!(72, cm(source.x)); i32!(76, cm(source.y))      # sx, sy
    end
    i16!(108, round(Int, 1e3t0))                            # delrt [ms]
    u16!(114, ns); u16!(116, dtus)                          # ns, dt [µs]
    return h
end

"""
    su = read_su(file)

An SU file (little or big endian): `su.t` the times [s], `su.data` the traces (samples × traces), and per trace the
positions `su.sx, su.sy, su.gx, su.gy` [m] (with the coordinate scaler applied) and `su.offset`. E.g. a source wavelet:
`SampledSTF(su.t, su.data[:, 1])`.
"""
function read_su(file)
    bytes = read(file)
    length(bytes) >= 240 || error("read_su: $file is too short for an SU trace")
    for conv in (ltoh, ntoh)                                 # (little, then big endian)
        u16(b, o) = conv(reinterpret(UInt16, b[o+1:o+2])[1])
        ns = Int(u16(bytes, 114))
        len = 240 + 4ns
        ns > 0 && length(bytes) % len == 0 || continue
        ntr = length(bytes) ÷ len
        i32(b, o) = conv(reinterpret(Int32, b[o+1:o+4])[1])
        i16(b, o) = conv(reinterpret(Int16, b[o+1:o+2])[1])
        data = zeros(Float32, ns, ntr)
        sx, sy, gx, gy, offset = (zeros(ntr) for _ in 1:5)
        dt, delrt = Int(u16(bytes, 116)) * 1e-6, Int(i16(bytes, 108)) * 1e-3
        for k in 1:ntr
            b = view(bytes, (k-1)*len+1:k*len)
            sc = i16(b, 70)
            f = sc == 0 ? 1.0 : sc > 0 ? Float64(sc) : 1 / -sc
            sx[k], sy[k], gx[k], gy[k] = (i32(b, o) * f for o in (72, 76, 80, 84))
            offset[k] = i32(b, 36)
            data[:, k] .= conv.(reinterpret(Float32, b[241:end]))
        end
        return (; t=delrt .+ dt .* (0:ns-1), data, sx, sy, gx, gy, offset)
    end
    error("read_su: $file is not an SU file (trace lengths do not match the number of samples)")
end
