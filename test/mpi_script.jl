# Started by test_mpi.jl with 4 MPI processes. Exits with an error if a parallel run differs from the serial one.
# The argument selects a part (forward, gradient, born, vti, mpml, other, curvilinear, curvilinear3d, staggered, staggered3d, acoustic; default all): test_mpi.jl starts each part in fresh processes, so that
# the code compiled for one part does not stay in memory for the next (4 processes compiling everything need ~15 GB).
using MPI, NCDatasets                                           # (NCDatasets: the snapshot planes of several parts)
MPI.Init()
include("setup.jl")

rank = MPI.Comm_rank(MPI.COMM_WORLD)
const SELECTED = isempty(ARGS) ? "all" : ARGS[1]                  # (a const: no clash with local names in the loops)
runs(p) = SELECTED == "all" || SELECTED == p

# a DistributedModel: every rank builds the model of its own subdomain only, and gets the results of the whole model
function distributed(model, asked=Ref{Any}(nothing); anisotropy=false)
    ax = SeismicWavePC.model_axes(model)
    return DistributedModel(ax.x, ax.y, ax.z; anisotropy) do ix, iy
        asked[] = (ix, iy)
        map(A -> A[ix, iy, :], model.fields)
    end
end

if runs("forward")
for (mode, nproc, sources) in ((:p3d, (2, 2), test_source()), (:psv, 4, test_source()), (:sh, 4, test_source()),
                               (:psv, 4, PlaneWave(:s; depth=2.5, length=1.0, dip=20.0)))
    kw = (; dt=DT, nt=200, sources, stations=test_stations(mode), wave=mode === :p3d ? :psv : mode, verbose=false)
    model = test_model(mode)
    serial = simulate(model; kw...)                   # every rank runs the full serial model
    parallel = simulate(model; nproc, kw...)
    if rank == 0
        err = maximum(abs, serial.v .- parallel.v) / maximum(abs, serial.v)
        errV = maximum(i -> maximum(abs, serial.wavefield.fields.V[i] .- parallel.wavefield.fields.V[i]), 1:3)
        println("MPI $mode nproc=$nproc: seismogram difference $err, wavefield difference $errV")
        (err < 1e-6 && errV < 1e-12 * maximum(abs, serial.wavefield.fields.V[1]) + 1e-20) || error("MPI result differs for $mode")
    end
end
# free_surface = :corners (shear moduli at the inner corners of the topographic step)
let model = test_model(:p3d), kw = (; dt=DT, nt=200, sources=test_source(), stations=test_stations(:p3d), verbose=false, free_surface=:corners)
    serial, parallel = simulate(model; kw...), simulate(model; nproc=(2, 2), kw...)
    if rank == 0
        err = maximum(abs, serial.v .- parallel.v) / maximum(abs, serial.v)
        println("MPI p3d nproc=(2, 2), free_surface = :corners: seismogram difference $err")
        err < 1e-6 || error("MPI result differs with free_surface = :corners")
    end
end
MPI.Barrier(MPI.COMM_WORLD)

for (mode, nproc) in ((:p3d, (2, 2)), (:psv, 4), (:sh, 4))
    model, asked = test_model(mode), Ref{Any}(nothing)
    stations = [test_stations(mode); Station("S", 1.4, 0.2, 0.0; surface=true)]
    kw = (; dt=DT, nt=200, sources=[test_source(), ForceSource(0.3, -0.2, -0.6; fz=1e12, trise=0.3)], stations,
          wave=mode === :p3d ? :psv : mode, verbose=false)
    serial = simulate(model; kw...)
    parallel = simulate(distributed(model, asked); nproc, kw..., wavefield=true)
    part = prod(length, asked[]) / prod(size(model)[1:2])
    part < 0.5 || error("rank $rank built $(round(100part))% of the columns of the model")
    if rank == 0
        err = maximum(abs, serial.v .- parallel.v) / maximum(abs, serial.v)
        errV = maximum(i -> maximum(abs, serial.wavefield.fields.V[i] .- parallel.wavefield.fields.V[i]), 1:3)
        println("MPI DistributedModel $mode nproc=$nproc: seismogram difference $err, wavefield difference $errV, columns built per rank $(round(100part))%")
        (err < 1e-6 && errV < 1e-12 * maximum(abs, serial.wavefield.fields.V[1]) + 1e-20) || error("MPI result with a DistributedModel differs for $mode")
    end
end
MPI.Barrier(MPI.COMM_WORLD)

# snapshot planes: each rank fills its part, rank 0 writes; the files must equal those of a serial run
dirs = (mktempdir(), mktempdir(), mktempdir())
for (dir, nproc, model) in zip(dirs, (1, (2, 2), (2, 2)), (test_model(:p3d), test_model(:p3d), distributed(test_model(:p3d))))
    simulate(model; dt=DT, nt=101, sources=test_source(), nproc, snapshot_every=50, snapshot_dir=dir, verbose=false,
             snapshots=Snapshots(xy=-1.0, xz=0.1, fs=true, quantities=(:v, :u, :ps)))
end
if rank == 0
    for dir in dirs[2:3], f in readdir(dirs[1])
        a, b = NCDataset(joinpath(dirs[1], f)), NCDataset(joinpath(dir, f))
        for v in keys(a)
            a[v][:] == b[v][:] || error("MPI snapshot $f, $v differs from the serial one")
        end
        close(a); close(b)
    end
    println("MPI snapshots: $(length(readdir(dirs[1]))) files identical to the serial run (CartData and DistributedModel)")
end
MPI.Barrier(MPI.COMM_WORLD)

# snapshots in pieces: every rank writes the points of its subdomain; put together they are the files of the serial run
piecedir = MPI.bcast(rank == 0 ? mktempdir() : nothing, 0, MPI.COMM_WORLD)       # one directory for all ranks
simulate(distributed(test_model(:p3d)); dt=DT, nt=101, sources=test_source(), nproc=(2, 2), snapshot_every=50, snapshot_dir=piecedir, verbose=false,
         snapshots=Snapshots(xy=-1.0, xz=0.1, fs=true, quantities=(:v, :u, :ps), pieces=true))
MPI.Barrier(MPI.COMM_WORLD)
if rank == 0
    bits(A) = reinterpret(UInt32, vec(A))
    for f in readdir(dirs[1])
        a, b = read_snapshots(joinpath(dirs[1], f)), read_snapshots(joinpath(piecedir, f))
        (a.axes == b.axes && a.t == b.t && all(v -> bits(a[v]) == bits(b[v]), a.variables)) || error("MPI snapshot pieces of $f differ from the serial file")
    end
    println("MPI snapshot pieces: $(length(readdir(piecedir))) files of 4 ranks, put together identical to the $(length(readdir(dirs[1]))) serial files, bit for bit")
end
MPI.Barrier(MPI.COMM_WORLD)
end

if runs("gradient")
# misfit gradients: every rank gets the gradient of the serial run
for (mode, nproc, stretched) in ((:psv, 4, false), (:p3d, (2, 2), false), (:psv, 4, true))
    m = test_model(mode; stretched)
    kw = (; dt=DT, nt=100, sources=test_source(), T=Float64)
    obs = simulate(CartData(m.x.val, m.y.val, m.z.val, merge(m.fields, (; vs=m.fields.vs .* 1.03))); kw..., stations=test_stations(mode), verbose=false)
    J1, g1 = misfit_gradient(m, obs; kw...)
    J2, g2 = misfit_gradient(m, obs; kw..., nproc)
    err = maximum(f -> maximum(abs, g1.fields[f] .- g2.fields[f]) / maximum(abs, g1.fields[f]), (:rho, :vp, :vs, :Qp, :Qs))
    rank == 0 && println("MPI gradient $mode nproc=$nproc$(stretched ? " stretched" : ""): misfit $(J2 / J1 - 1), gradient difference $err")
    (abs(J2 / J1 - 1) < 1e-12 && err < 1e-10) || error("MPI gradient differs for $mode on rank $rank")
end
MPI.Barrier(MPI.COMM_WORLD)
end

if runs("born")
# Born modelling: the medium perturbation on every rank, the tangents through the halo exchange
for (mode, nproc) in ((:psv, 4), (:p3d, (2, 2)))
    m = test_model(mode)
    X, Y, Z = m.x.val, m.y.val, m.z.val
    b = @. exp(-((X - 0.3)^2 + Y^2 + (Z + 1.0)^2) / 0.4^2) * (m.fields.vp > 0)
    δm = CartData(X, Y, Z, (; rho=200 .* b, vs=0.2 .* b, Qs=5 .* b))
    kw = (; dt=DT, nt=150, sources=test_source(), stations=test_stations(mode), T=Float64)
    d1, δ1 = born(m, δm; kw...)
    d2, δ2 = born(m, δm; kw..., nproc)
    e = (maximum(abs, d1.v .- d2.v) / maximum(abs, d1.v), maximum(abs, δ1.v .- δ2.v) / maximum(abs, δ1.v))
    rank == 0 && println("MPI born $mode nproc=$nproc: background, scattered: $e")
    all(<(1e-12), e) || error("MPI Born modelling differs for $mode on rank $rank")
end
MPI.Barrier(MPI.COMM_WORLD)
end

if runs("vti")
# VTI anisotropy: forward (P-SV, 3D; CartData and DistributedModel) and gradient (P-SV) as in serial
for (mode, nproc) in ((:psv, 4), (:p3d, (2, 2)))
    m0 = test_model(mode)
    m = CartData(m0.x.val, m0.y.val, m0.z.val, merge(m0.fields, (; epsilon=fill(0.2, size(m0)), delta=fill(0.1, size(m0)), gamma=fill(0.15, size(m0)))))
    kw = (; dt=DT, nt=150, sources=test_source(), T=Float64)
    s1, s2 = simulate(m; kw..., stations=test_stations(mode), verbose=false), simulate(m; kw..., stations=test_stations(mode), nproc, verbose=false)
    s3 = simulate(distributed(m; anisotropy=true); kw..., stations=test_stations(mode), nproc, verbose=false)
    e = max(maximum(abs, s1.v .- s2.v), maximum(abs, s1.v .- s3.v)) / maximum(abs, s1.v)
    if mode === :psv
        obs = simulate(CartData(m.x.val, m.y.val, m.z.val, merge(m.fields, (; vs=m.fields.vs .* 1.03))); kw..., stations=test_stations(mode), verbose=false)
        g1, g2 = misfit_gradient(m, obs; kw...)[2], misfit_gradient(m, obs; kw..., nproc)[2]
        e = max(e, maximum(f -> maximum(abs, g1.fields[f] .- g2.fields[f]) / maximum(abs, g1.fields[f]), (:vp, :epsilon, :delta)))
    end
    rank == 0 && println("MPI VTI $mode nproc=$nproc: seismograms (and gradient) difference $e")
    e < 1e-10 || error("MPI result with VTI anisotropy differs for $mode on rank $rank")
end
MPI.Barrier(MPI.COMM_WORLD)
end

if runs("mpml")
# M-PML (absorber = :mpml): coefficients per cell from the profiles sliced per rank; forward (CartData, DistributedModel),
# gradient and Born as in serial
for (mode, nproc) in ((:psv, 4), (:sh, 4), (:p3d, (2, 2)))
    m = test_model(mode)
    kw = (; dt=DT, nt=200, sources=test_source(), stations=test_stations(mode), wave=mode === :p3d ? :psv : mode, verbose=false, absorber=:mpml, mpml_ratio=0.2)
    serial, parallel = simulate(m; kw...), simulate(m; nproc, kw...)
    dist = simulate(distributed(m); nproc, kw..., wavefield=true)
    if rank == 0
        err = max(maximum(abs, serial.v .- parallel.v), maximum(abs, serial.v .- dist.v)) / maximum(abs, serial.v)
        errV = maximum(i -> maximum(abs, serial.wavefield.fields.V[i] .- parallel.wavefield.fields.V[i]), 1:3)
        println("MPI M-PML $mode nproc=$nproc: seismogram difference $err (CartData, DistributedModel), wavefield difference $errV")
        (err < 1e-6 && errV < 1e-12 * maximum(abs, serial.wavefield.fields.V[1]) + 1e-20) || error("MPI result with the M-PML differs for $mode")
    end
end
let m = test_model(:psv), nproc = 4
    kw = (; dt=DT, nt=150, sources=test_source(), T=Float64, absorber=:mpml, mpml_ratio=0.2)
    obs = simulate(CartData(m.x.val, m.y.val, m.z.val, merge(m.fields, (; vs=m.fields.vs .* 1.03))); kw..., stations=test_stations(:psv), verbose=false)
    g1, g2 = misfit_gradient(m, obs; kw...)[2], misfit_gradient(m, obs; kw..., nproc)[2]
    X, Y, Z = m.x.val, m.y.val, m.z.val
    b = @. exp(-((X - 0.3)^2 + (Z + 1.0)^2) / 0.4^2) * (m.fields.vp > 0)
    δm = CartData(X, Y, Z, (; vs=0.2 .* b))
    (_, δ1), (_, δ2) = born(m, δm; kw..., stations=test_stations(:psv)), born(m, δm; kw..., stations=test_stations(:psv), nproc)
    e = (maximum(abs, g1.fields.vs .- g2.fields.vs) / maximum(abs, g1.fields.vs), maximum(abs, δ1.v .- δ2.v) / maximum(abs, δ1.v))
    rank == 0 && println("MPI M-PML gradient, born psv nproc=$nproc: $e")
    all(<(1e-10), e) || error("MPI gradient or Born modelling with the M-PML differs on rank $rank")
end
MPI.Barrier(MPI.COMM_WORLD)
end

if runs("other")
# periodic side boundaries: the halo exchange wraps around (ImplicitGlobalGrid with periodic directions)
for (mode, nproc) in ((:psv, 4), (:p3d, (2, 2)))
    m = test_model(mode; step=false)
    kw = (; dt=DT, nt=150, sources=test_source(), stations=test_stations(mode), T=Float64, verbose=false, periodic=true)
    s1, s2 = simulate(m; kw...), simulate(m; kw..., nproc)
    e = maximum(abs, s1.v .- s2.v) / maximum(abs, s1.v)
    rank == 0 && println("MPI periodic $mode nproc=$nproc: seismograms $e")
    e < 1e-12 || error("MPI result with periodic sides differs for $mode on rank $rank")
end
MPI.Barrier(MPI.COMM_WORLD)
# teleseismic waves injected along a box that spans several ranks: forward and gradient as in serial
let m0 = test_model(:psv), nproc = 4
    m = CartData(m0.x.val, m0.y.val, m0.z.val, Base.structdiff(m0.fields, NamedTuple{(:Qp, :Qs)}))
    w = TeleseismicWave(:p; angle=20.0, box=(-3.5, 3.5, -3.0), trise=0.3, t0=0.05)
    kw = (; dt=DT, nt=300, sources=w, T=Float64)            # long enough for the scattered waves to reach the stations
    s1, s2 = simulate(m; kw..., stations=test_stations(:psv), verbose=false), simulate(m; kw..., stations=test_stations(:psv), nproc, verbose=false)
    vs = copy(m.fields.vs); vs[90:110, 1, 50:60] .*= 1.05
    obs = simulate(CartData(m.x.val, m.y.val, m.z.val, merge(m.fields, (; vs))); kw..., stations=test_stations(:psv), verbose=false)
    g1, g2 = misfit_gradient(m, obs; kw...)[2], misfit_gradient(m, obs; kw..., nproc)[2]
    e = (maximum(abs, s1.v .- s2.v) / maximum(abs, s1.v), maximum(abs, g1.fields.vs .- g2.fields.vs) / maximum(abs, g1.fields.vs))
    rank == 0 && println("MPI teleseismic psv nproc=$nproc: seismograms, gradient: $e")
    all(<(1e-9), e) || error("MPI result with a TeleseismicWave differs on rank $rank")   # rounding: positions per rank
end
MPI.Barrier(MPI.COMM_WORLD)

# sources and stations between grid points (stencils across ranks)
for (mode, nproc) in ((:psv, 4), (:p3d, (2, 2)))
    m = test_model(mode)
    srcs = [MomentTensorSource(mode === :p3d ? 0.02 : -2.53, 0.03, -1.03, 1e15, (0.3, -0.5, 0.2, 0.4, 0.7, -0.3); trise=0.3, t0=0.05),
            ForceSource(mode === :p3d ? -0.04 : 0.03, -0.02, -1.21; fx=1e13, fy=5e12, fz=-2e13, t0=0.1, trise=0.3)]
    sts = [Station("A", -0.06, 0.04, -0.33), Station("B", mode === :p3d ? 1.47 : 2.47, -0.03, 0.0; surface=true)]
    kw = (; dt=DT, nt=100, T=Float64, interpolation=:sinc, sources=srcs)
    s1, s2 = simulate(m; kw..., stations=sts, verbose=false), simulate(m; kw..., stations=sts, nproc, verbose=false)
    obs = simulate(CartData(m.x.val, m.y.val, m.z.val, merge(m.fields, (; vs=m.fields.vs .* 1.03))); kw..., stations=sts, verbose=false)
    J1, g1, sg1 = misfit_gradient(m, obs; kw...)
    J2, g2, sg2 = misfit_gradient(m, obs; kw..., nproc)
    e = (maximum(abs, s1.v .- s2.v) / maximum(abs, s1.v), maximum(abs, g1.fields.vs .- g2.fields.vs) / maximum(abs, g1.fields.vs),
         abs(sg1[1].x / sg2[1].x - 1))
    rank == 0 && println("MPI sinc $mode nproc=$nproc: seismograms, gradient, source location: $e")
    all(<(1e-10), e) || error("MPI result with interpolation = :sinc differs for $mode on rank $rank")
end
MPI.Barrier(MPI.COMM_WORLD)
end

# curvilinear grids: subdomains in x (2D) and x, y (3D), halos of 4 nodes; a hill, a curved interface (two blocks),
# attenuation, a double couple, a force, stations at the surface and at depth (also across subdomain boundaries)
# curvilinear grids: 2D (part "curvilinear") and 3D ("curvilinear3d"; CI runs them as separate jobs)
if runs("curvilinear") || runs("curvilinear3d")
    # the stable time step of the serial run, the same on all ranks (fixed for both runs)
    stable_dt(m, srcs) = MPI.bcast((r = simulate(m; grid=:curvilinear, tmax=0.05, sources=srcs, T=Float64, verbose=false); r.t[2] - r.t[1]), MPI.COMM_WORLD; root=0)
    growing(v) = !all(isfinite, v) || maximum(abs, v[3end÷4:end, :, :]) > maximum(abs, v)
    pieces(m) = (ix, iy) -> merge(map(A -> A[ix, iy, :], m.fields), (; Z=m.z.val[ix, iy, :]))
    dmodel(m) = DistributedModel(pieces(m), m.x.val[:, 1, 1], m.y.val[1, :, 1], size(m)[3])
    srcdiff(a, b) = maximum(k -> maximum(abs, collect(a[k]) .- collect(b[k])) / maximum(abs, collect(a[k])), (:x, :z, :M, :t0, :stf))
    topo3(x, y) = 1.0 * exp(-(x^2 + y^2) / 18)
    moho3(x, y) = -5.0 + 0.6 * sin(2π * x / 16) * cos(2π * y / 20)
    # the halo exchange itself: arrays of two blocks (of different heights) with a value per global node; after the exchange
    # every halo node inside the model (also the corners, through two exchanges) has the value of its node, with MPI on the
    # buffers and on host copies of them (as on GPUs without GPU-aware MPI)
    function check_exchange(nproc, n)
        S, N = SeismicWavePC, length(n)
        h, par = S.CV_HALO, S.cv_mpi(nproc, N)
        g = ntuple(a -> (r = S.part_range(n[a], par.dims[a], par.coords[a]); first(r)-h:last(r)+h), N)      # global nodes of the local ones
        val(q, I) = q + sum(I[d] * 1000.0^d for d in 1:N+1)                # (one value per array and node)
        for hostcopy in (false, true)
            sets = Tuple(Tuple(zeros(length.(g)..., nz) for _ in 1:na) for (nz, na) in ((5, 3), (8, 2)))
            expect = map(sets, (1, 2)) do s, b
                map(s, Tuple(1:length(s))) do A, q
                    [all(a -> 1 <= g[a][I[a]] <= n[a], 1:N) ? val(10b + q, (ntuple(a -> g[a][I[a]], N)..., I[N+1])) : 0.0 for I in CartesianIndices(A)]
                end
            end
            own = (ntuple(a -> h+1:length(g[a])-h, N)..., :)
            foreach((s, e) -> foreach((A, E) -> (A[own...] .= E[own...]), s, e), sets, expect)
            S.cv_exchange!(S.cv_exchanger(par, CPU(), sets; hostcopy))
            all(all(s .== e) for (s, e) in zip(sets, expect)) || error("MPI curvilinear halo exchange $(N + 1)D (hostcopy = $hostcopy) differs on rank $rank")
        end
        rank == 0 && println("MPI curvilinear halo exchange $(N + 1)D nproc=$nproc: all halo nodes exact, on the buffers and on host copies")
    end
end
if runs("curvilinear")
    check_exchange(4, (97,))
    topo(x) = 1.5 * exp(-x^2 / 18)
    moho(x) = -5.0 + 0.8 * sin(2π * x / 16)
    mesh = curvilinear_mesh(range(-12, 12, length=97), [topo, moho]; dz=0.4, bottom=-15)
    X, Z = mesh.x.val, mesh.z.val
    low = Z .< moho.(X)
    o = ones(size(X))
    m = addfield(mesh, (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2), Qp=200 .* o, Qs=100 .* o))
    srcs = [DoubleCoupleSource(-2.0, 0.0, -7.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0), ForceSource(4.5, 0.0, -3.0; fz=1e14, trise=1.0)]
    sts = [Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -9:3:9]
    push!(sts, Station("d", 0.1, 0.0, -6.0))
    kw = (; dt=stable_dt(m, srcs), tmax=6.0, sources=srcs, stations=sts, T=Float64, verbose=false)
    s1, s2 = simulate(m; kw...), simulate(m; kw..., nproc=4)
    growing(s1.v) && error("MPI curvilinear 2D test: unstable")
    e = maximum(abs, s1.v .- s2.v) / maximum(abs, s1.v)
    eV = rank == 0 ? maximum(i -> maximum(abs, s1.wavefield.fields.V[i] .- s2.wavefield.fields.V[i]), 1:3) / maximum(abs, s1.wavefield.fields.V[3]) : 0.0
    rank == 0 && println("MPI curvilinear 2D nproc=4: seismograms $e, wavefield $eV")
    (e < 1e-10 && eV < 1e-10) || error("MPI curvilinear 2D result differs on rank $rank")
    # a general elastic tensor (c11 … c66: a TTI medium from thomsen_cij, elastic)
    mg = addfield(mesh, merge((; rho=m.fields.rho), thomsen_cij(m.fields.rho, m.fields.vp, m.fields.vs; epsilon=0.1, delta=0.05, gamma=0.08,
                                                                tilt=ifelse.(low, 20.0, -30.0))))
    kwg = (; dt=stable_dt(mg, srcs), tmax=4.0, sources=srcs, stations=sts, T=Float64, verbose=false)
    s1, s2 = simulate(mg; kwg...), simulate(mg; kwg..., nproc=4)
    e = maximum(abs, s1.v .- s2.v) / maximum(abs, s1.v)
    rank == 0 && println("MPI curvilinear 2D general elastic tensor nproc=4: seismograms $e")
    e < 1e-10 || error("MPI curvilinear 2D general elastic tensor differs on rank $rank")
    # the same model built per process (DistributedModel: the columns of each process), with a PML
    s1, s2 = simulate(m; kw..., absorber=:pml, na=10, nproc=4), simulate(dmodel(m); kw..., absorber=:pml, na=10, nproc=4)
    e = maximum(abs, s1.v .- s2.v) / maximum(abs, s1.v)
    rank == 0 && println("MPI curvilinear 2D DistributedModel nproc=4: seismograms $e")
    e == 0 || error("MPI curvilinear 2D DistributedModel differs on rank $rank")
    # SH (2D): seismograms and misfit gradient, with a PML
    kws = (; dt=stable_dt(m, srcs), tmax=4.0, sources=srcs, T=Float64, verbose=false, wave=:sh, absorber=:pml, na=10)
    s1, s2 = simulate(m; kws..., stations=sts), simulate(m; kws..., stations=sts, nproc=4)
    e = maximum(abs, s1.v .- s2.v) / maximum(abs, s1.v)
    obs = simulate(addfield(mesh, (; rho=m.fields.rho, vp=m.fields.vp, vs=m.fields.vs .* 0.98, Qp=m.fields.Qp, Qs=m.fields.Qs)); kws..., stations=sts)
    J1, g1, _ = misfit_gradient(m, obs; kws...)
    J2, g2, _ = misfit_gradient(m, obs; kws..., nproc=4)
    e = (e, abs(J1 / J2 - 1), maximum(f -> maximum(abs, g1.fields[f] .- g2.fields[f]) / maximum(abs, g1.fields[f]), (:rho, :vs, :Qs)))
    rank == 0 && println("MPI curvilinear SH nproc=4: seismograms, misfit, gradient $e")
    all(<(1e-10), e) || error("MPI curvilinear SH differs on rank $rank")
    # teleseismic wave (TF/SF box across the subdomains): seismograms and gradient
    meshl = curvilinear_mesh(range(-14, 14, length=71), [x -> 0.0, x -> -3.0]; dz=0.4, bottom=-16)
    Xl, Zl = meshl.x.val, meshl.z.val
    lowl = Zl .< -3.0
    bodyl = @. exp(-((Xl - 0.5)^2 + (Zl + 3.8)^2) / 0.5) * (abs(Xl - 0.5) < 1.5 && abs(Zl + 3.8) < 1.2)   # (zero near the box boundary)
    ml = addfield(meshl, (; rho=ifelse.(lowl, 2800.0, 2400.0), vp=ifelse.(lowl, 6.0, 4.0) .* (1 .- 0.05 .* bodyl), vs=ifelse.(lowl, 3.4, 2.3)))
    wt = TeleseismicWave(:p; angle=20.0, box=(-6.0, 6.0, -8.0), backazimuth=270.0, t0=0.3, trise=1.0)
    stsl = [Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -5:2:5]
    kwt = (; grid=:curvilinear, dt=stable_dt(ml, [wt]), tmax=4.0, sources=wt, T=Float64, absorber=:pml, na=8)
    s1, s2 = simulate(ml; kwt..., stations=stsl, verbose=false), simulate(ml; kwt..., stations=stsl, verbose=false, nproc=4)
    obs = simulate(addfield(meshl, merge(ml.fields, (; vs=ml.fields.vs .* (1 .- 0.03 .* bodyl)))); kwt..., stations=stsl, verbose=false)
    J1, g1, _ = misfit_gradient(ml, obs; kwt...)
    J2, g2, _ = misfit_gradient(ml, obs; kwt..., nproc=4)
    e = (maximum(abs, s1.v .- s2.v) / maximum(abs, s1.v), abs(J1 / J2 - 1), maximum(f -> maximum(abs, g1.fields[f] .- g2.fields[f]) / maximum(abs, g1.fields[f]), (:rho, :vp, :vs)))
    rank == 0 && println("MPI curvilinear teleseismic nproc=4: seismograms, misfit, gradient $e")
    all(<(1e-10), e) || error("MPI curvilinear teleseismic differs on rank $rank")
    # misfit gradient (2D, attenuation)
    mesh = curvilinear_mesh(range(-12, 12, length=97), [topo, moho]; dz=0.4, bottom=-15)
    X, Z = mesh.x.val, mesh.z.val
    low = Z .< moho.(X)
    base = (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2), Qp=200 .* one.(X), Qs=100 .* one.(X))
    srcs = [DoubleCoupleSource(-2.0, 0.0, -7.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0)]
    sts = [Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -9:3:9]
    kw = (; dt=stable_dt(addfield(mesh, base), srcs), tmax=3.0, sources=srcs, T=Float64, absorber=:pml, na=10)
    obs = simulate(addfield(mesh, merge(base, (; vs=base.vs .* (1 .+ 0.03 .* exp.(-(X .^ 2 .+ (Z .+ 2) .^ 2) ./ 4))))); kw..., stations=sts, verbose=false)
    J1, g1, sg1 = misfit_gradient(addfield(mesh, base), obs; kw..., illumination=true)
    J2, g2, sg2 = misfit_gradient(addfield(mesh, base), obs; kw..., nproc=4, illumination=true)
    e = (abs(J1 / J2 - 1), maximum(f -> maximum(abs, g1.fields[f] .- g2.fields[f]) / maximum(abs, g1.fields[f]), (:rho, :vp, :vs, :Qp, :Qs, :illumination)),
         srcdiff(sg1[1], sg2[1]))
    rank == 0 && println("MPI curvilinear gradient (attenuation, PML) nproc=4: misfit, gradient $e")
    all(<(1e-10), e) || error("MPI curvilinear gradient differs on rank $rank")
    kwm = (; kw..., absorber=:mpml)                                                             # (M-PML)
    (J1, g1, _), (J2, g2, _) = misfit_gradient(addfield(mesh, base), obs; kwm...), misfit_gradient(addfield(mesh, base), obs; kwm..., nproc=4)
    e = (abs(J1 / J2 - 1), maximum(f -> maximum(abs, g1.fields[f] .- g2.fields[f]) / maximum(abs, g1.fields[f]), (:rho, :vp, :vs, :Qp, :Qs)))
    rank == 0 && println("MPI curvilinear gradient (attenuation, M-PML) nproc=4: misfit, gradient $e")
    all(<(1e-10), e) || error("MPI curvilinear M-PML gradient differs on rank $rank")
    # an ocean (fluid block, fluid–solid interface): 2D gradient, 3D seismograms
    bathy(x) = -1.5 + 0.4 * tanh(x / 3)
    mesh = curvilinear_mesh(range(-8, 8, length=61), [x -> 0.0, bathy]; dz=0.25, bottom=-8)
    X, Z = mesh.x.val, mesh.z.val
    wet = Z .> bathy.(X) .- 1e-9
    base = (; rho=ifelse.(wet, 1000.0, 2700.0), vp=ifelse.(wet, 1.5, 5.5), vs=ifelse.(wet, 0.0, 3.2), Qp=100 .+ 0 .* X, Qs=50 .+ 0 .* X)
    srcs = [MomentTensorSource(-1.0, 0.0, -4.0, 1e15, (1.0, 0.0, 0.5, 0.0, 0.7, 0.0); trise=1.0)]
    sts = [Station("w$x", Float64(x), 0.0, -0.5) for x in -6:3:6]
    kw = (; dt=stable_dt(addfield(mesh, base), srcs), tmax=3.0, sources=srcs, T=Float64, absorber=:pml, na=8)
    obs = simulate(addfield(mesh, merge(base, (; vs=base.vs .* 0.97))); kw..., stations=sts, verbose=false)
    (J1, g1, _), (J2, g2, _) = misfit_gradient(addfield(mesh, base), obs; kw...), misfit_gradient(addfield(mesh, base), obs; kw..., nproc=4)
    e = (abs(J1 / J2 - 1), maximum(f -> maximum(abs, g1.fields[f] .- g2.fields[f]) / maximum(abs, g1.fields[f]), (:rho, :vp, :vs)))
    rank == 0 && println("MPI curvilinear ocean gradient nproc=4: misfit, gradient $e")
    all(<(1e-10), e) || error("MPI curvilinear ocean gradient differs on rank $rank")
end
MPI.Barrier(MPI.COMM_WORLD)
if runs("curvilinear3d")
    check_exchange((2, 2), (31, 29))
    # 3D
    mesh = curvilinear_mesh(range(-8, 8, length=31), range(-7, 7, length=29), [topo3, moho3]; dz=0.6, bottom=-10)
    X, Y, Z = mesh.x.val, mesh.y.val, mesh.z.val
    low = Z .< moho3.(X, Y)
    o = ones(size(X))
    m = addfield(mesh, (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2), Qp=200 .* o, Qs=100 .* o))
    srcs = [DoubleCoupleSource(-1.0, 0.5, -7.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0), ForceSource(2.5, -1.5, -3.0; fz=1e14, trise=1.0)]
    sts = [Station("s$x$y", Float64(x), Float64(y), 0.0; surface=true) for x in -6:3:6 for y in (-4, 0, 5)]
    push!(sts, Station("d", 0.1, -0.2, -6.0))
    kw = (; dt=stable_dt(m, srcs), tmax=2.5, sources=srcs, stations=sts, T=Float64, verbose=false)
    s1, s2 = simulate(m; kw...), simulate(m; kw..., nproc=(2, 2))
    growing(s1.v) && error("MPI curvilinear 3D test: unstable")
    e = maximum(abs, s1.v .- s2.v) / maximum(abs, s1.v)
    eV = rank == 0 ? maximum(i -> maximum(abs, s1.wavefield.fields.V[i] .- s2.wavefield.fields.V[i]), 1:3) / maximum(abs, s1.wavefield.fields.V[3]) : 0.0
    rank == 0 && println("MPI curvilinear 3D nproc=(2, 2): seismograms $e, wavefield $eV")
    (e < 1e-10 && eV < 1e-10) || error("MPI curvilinear 3D result differs on rank $rank")
    s1, s2 = simulate(m; kw..., absorber=:pml, na=6, nproc=(2, 2)), simulate(dmodel(m); kw..., absorber=:pml, na=6, nproc=(2, 2))
    e = maximum(abs, s1.v .- s2.v) / maximum(abs, s1.v)
    rank == 0 && println("MPI curvilinear 3D DistributedModel nproc=(2, 2): seismograms $e")
    e == 0 || error("MPI curvilinear 3D DistributedModel differs on rank $rank")
    s1, s2 = simulate(m; kw..., absorber=:mpml, na=6), simulate(m; kw..., absorber=:mpml, na=6, nproc=(2, 2))   # (M-PML)
    e = maximum(abs, s1.v .- s2.v) / maximum(abs, s1.v)
    rank == 0 && println("MPI curvilinear 3D M-PML nproc=(2, 2): seismograms $e")
    e < 1e-10 || error("MPI curvilinear 3D M-PML differs on rank $rank")
    # snapshot planes (netCDF): collected by rank 0 and in pieces, against the serial files
    snapdirs = MPI.bcast(rank == 0 ? (mktempdir(), mktempdir(), mktempdir()) : nothing, 0, MPI.COMM_WORLD)
    for (dir, nproc, pieces) in zip(snapdirs, (1, (2, 2), (2, 2)), (false, false, true))
        (nproc == 1 && rank > 0) || simulate(m; kw..., tmax=1.0, nproc, snapshot_every=25, snapshot_dir=dir,
                                             snapshots=Snapshots(; xy=-1.0, xz=0.4, yz=-0.3, fs=true, quantities=(:v, :u, :ps), pieces))
        MPI.Barrier(MPI.COMM_WORLD)
    end
    if rank == 0
        same(a, b) = size(a) == size(b) && all(((x, y),) -> x == y || (isnan(x) && isnan(y)), zip(a, b))
        for f in readdir(snapdirs[1]), dir in snapdirs[2:3]
            a, b = read_snapshots(joinpath(snapdirs[1], f)), read_snapshots(joinpath(dir, f))
            (a.axes == b.axes && a.t == b.t && all(v -> same(a[v], b[v]), a.variables)) || error("MPI curvilinear snapshot $f ($dir) differs")
        end
        println("MPI curvilinear snapshots: $(length(readdir(snapdirs[1]))) files, collected and in $(length(readdir(snapdirs[3]))) pieces, identical to the serial run")
    end
    MPI.Barrier(MPI.COMM_WORLD)
    # misfit gradient (3D, VTI)
    mesh = curvilinear_mesh(range(-8, 8, length=31), range(-7, 7, length=29), [topo3, moho3]; dz=0.6, bottom=-10)
    X, Y, Z = mesh.x.val, mesh.y.val, mesh.z.val
    low = Z .< moho3.(X, Y)
    base = (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2), epsilon=ifelse.(low, 0.05, 0.15),
            delta=ifelse.(low, 0.02, 0.06), gamma=ifelse.(low, 0.03, 0.1))
    srcs = [DoubleCoupleSource(-1.0, 0.5, -7.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0)]
    sts = [Station("s$x$y", Float64(x), Float64(y), 0.0; surface=true) for x in -6:3:6 for y in (-4, 0, 5)]
    kw = (; dt=stable_dt(addfield(mesh, base), srcs), tmax=2.0, sources=srcs, T=Float64, absorber=:pml, na=6)
    obs = simulate(addfield(mesh, merge(base, (; vs=base.vs .* (1 .+ 0.03 .* exp.(-(X .^ 2 .+ Y .^ 2 .+ (Z .+ 2) .^ 2) ./ 4))))); kw..., stations=sts, verbose=false)
    J1, g1, sg1 = misfit_gradient(addfield(mesh, base), obs; kw...)
    J2, g2, sg2 = misfit_gradient(addfield(mesh, base), obs; kw..., nproc=(2, 2))
    e = (abs(J1 / J2 - 1), maximum(f -> maximum(abs, g1.fields[f] .- g2.fields[f]) / maximum(abs, g1.fields[f]), (:rho, :vp, :vs, :epsilon, :delta, :gamma)),
         srcdiff(sg1[1], sg2[1]))
    rank == 0 && println("MPI curvilinear 3D gradient (VTI, PML) nproc=(2, 2): misfit, gradient $e")
    all(<(1e-10), e) || error("MPI curvilinear 3D gradient differs on rank $rank")
    # Born modelling (3D)
    δm = addfield(mesh, (; vs=0.1 .* exp.(-((X .- 1) .^ 2 .+ Y .^ 2 .+ (Z .+ 2) .^ 2) ./ 4), rho=zero(X)))
    (b1, d1), (b2, d2) = born(addfield(mesh, base), δm; kw..., stations=sts), born(addfield(mesh, base), δm; kw..., stations=sts, nproc=(2, 2))
    e = (maximum(abs, b1.v .- b2.v) / maximum(abs, b1.v), maximum(abs, d1.v .- d2.v) / maximum(abs, d1.v))
    rank == 0 && println("MPI curvilinear 3D born nproc=(2, 2): background, scattered $e")
    all(<(1e-10), e) || error("MPI curvilinear born differs on rank $rank")
    bathy3(x, y) = -1.5 + 0.4 * tanh((x + y) / 3)
    mesh = curvilinear_mesh(range(-6, 6, length=31), range(-6, 6, length=31), [(x, y) -> 0.0, bathy3]; dz=0.3, bottom=-6)
    wet = mesh.z.val .> bathy3.(mesh.x.val, mesh.y.val) .- 1e-9
    m = addfield(mesh, (; rho=ifelse.(wet, 1000.0, 2700.0), vp=ifelse.(wet, 1.5, 5.5), vs=ifelse.(wet, 0.0, 3.2)))
    src3 = MomentTensorSource(0.5, -0.5, -3.0, 1e15, (1.0, 0.7, 0.5, 0.3, 0.4, 0.2); trise=0.8)
    kw = (; dt=stable_dt(m, [src3]), tmax=2.0, sources=src3, stations=[Station("w", 2.0, 1.0, -0.4), Station("s", -2.0, 2.0, -3.0)], T=Float64, verbose=false, absorber=:pml, na=6)
    s1, s2 = simulate(m; kw...), simulate(m; kw..., nproc=(2, 2))
    e = maximum(abs, s1.v .- s2.v) / maximum(abs, s1.v)
    rank == 0 && println("MPI curvilinear 3D ocean nproc=(2, 2): seismograms $e")
    e < 1e-10 || error("MPI curvilinear 3D ocean differs on rank $rank")
end
MPI.Barrier(MPI.COMM_WORLD)

# The staggered SBP 2/1 solver (sbp = :staggered): subdomains in x (2D, part "staggered") and x, y (3D, "staggered3d"), windows
# of 4 nodes beyond the own ones, halos of 3 (`ss_part`). Every process runs the stages on its own nodes ± their level, so
# the results equal the serial ones bit for bit (no reductions in the time steps): tested with random numbers wherever a
# process must not read (the stage arrays, the memory variables and the fields beyond the halos).
if runs("staggered") || runs("staggered3d")
    using Random
    SW = SeismicWavePC
    # the halo exchange of fields of every kind (n or n - 1 points per axis) with a value per global index: after the
    # exchange the SS_HALO indices beyond the own ones (also the corners) hold theirs, on the buffers and on host copies
    function check_ss_exchange(nproc, n)
        N = length(n) + 1
        par = SW.cv_mpi(nproc, N - 1)
        p = SW.ss_part(par, (n..., 6))
        val(q, I) = q + sum(I[d] * 1000.0^d for d in 1:N)
        for hostcopy in (false, true)
            kinds = vec(collect(Iterators.product(ntuple(_ -> (false, true), N)...)))
            A = Tuple(zeros(ntuple(d -> length(p.win[d]) - t[d], N)) for t in kinds)
            E = map((B, q) -> [val(q, Tuple(I) .+ p.off) for I in CartesianIndices(B)], A, Tuple(1:length(A)))
            for (B, Q) in zip(A, E)
                own = ntuple(d -> first(p.ownr[d]):min(last(p.ownr[d]), size(B, d)), N)
                B[own...] .= Q[own...]
            end
            SW.cv_exchange!(SW.ss_exchanger(par, CPU(), A, p.ownr; hostcopy))
            for (B, Q) in zip(A, E)
                h = ntuple(d -> d < N ? (max(1, first(p.ownr[d]) - SW.SS_HALO):min(size(B, d), last(p.ownr[d]) + SW.SS_HALO)) : axes(B, d), N)
                B[h...] == Q[h...] || error("MPI staggered halo exchange $(N)D (hostcopy = $hostcopy) differs on rank $rank")
            end
        end
        rank == 0 && println("MPI staggered halo exchange $(N)D nproc=$nproc: all halo indices exact, on the buffers and on host copies")
    end
    # random numbers where a process must not read: the stage arrays everywhere, the memory variables beyond the own unknowns,
    # the velocities and stresses beyond the halos (`P`: `ssbp_setup`, before the time steps)
    function poison!(P, rng)
        P.ownr === nothing && return
        for k in keys(P.F)
            A = getfield(P.F, k)
            r = k in P.ckfields ? (occursin(r"^R", string(k)) ? 0 : SW.SS_HALO) : -1   # (indices kept beyond the own ones)
            r < 0 && (A .= randn(rng, size(A)); continue)
            d0 = ndims(A) - length(P.ownr)                                              # (memory variables: the mechanisms first)
            keep = ntuple(d -> d <= d0 || d - d0 == length(P.ownr) ? axes(A, d) :
                               max(1, first(P.ownr[d-d0]) - r):min(size(A, d), last(P.ownr[d-d0]) + r), ndims(A))
            B = copy(A[keep...])
            A .= randn(rng, size(A))
            A[keep...] .= B
        end
    end
    setup_kw(m, kw) = merge((; dims=2, wave=:psv, nproc=1, dt=nothing, nt=nothing, tmax=nothing, stations=Station[], stf=:kupper, tbeg=0.0,
                             absorber=:impedance, na=20, fq_min=0.05, fq_max=5.0, fq_ref=1.0, record_every=1, density_unit=:kg_m3,
                             snapshot_every=0, snapshot_dir="snapshots", callback=nothing, snapshots=nothing, checkpoint=nothing,
                             checkpoint_every=0, restart=false, backend=CPU(), T=Float64, verbose=false, wavefield=true, jump=0.05), kw)
    "the run with random numbers where the solver must not read (`poison!`)"
    function poisoned(m, kw)
        P = SW.ssbp_setup(m; setup_kw(m, kw)...)
        poison!(P, Random.Xoshiro(rank))
        SW.ssbp_steps!(P, P.it0:P.nt)
        return SW.ssbp_finish(P)
    end
    # the relative difference of the seismograms (on every rank) and of the wavefields (rank 0); all of them (v, u, the
    # stresses and strains of the stations, the wavefield)
    rel(a, b) = maximum(abs, a .- b) / maximum(abs, a)
    alldiffs(s1, s2) = (rel(s1.v, s2.v), rel(s1.u, s2.u), rel(s1.stress, s2.stress), rel(s1.strain, s2.strain), wdiff(s1, s2))
    "the message of the error of `f()` (\"\": none)"
    errmsg(f) = try
        f()
        ""
    catch err
        err isa ErrorException ? err.msg : rethrow()
    end
    wdiff(s1, s2) = rank == 0 ? maximum(i -> maximum(abs, s1.wavefield.fields.V[i] .- s2.wavefield.fields.V[i]), 1:3) /
                                maximum(i -> maximum(abs, s1.wavefield.fields.V[i]), 1:3) : 0.0
end
if runs("staggered")
    check_ss_exchange(4, (97,))
    # a hill, a curved interface, Q, TTI, a double couple within one node of a process boundary (nodes 24 | 25 at x = -6.25,
    # -6.0 km), a force, stations at the surface, at depth and next to the boundary
    topo(x) = 1.5 * exp(-x^2 / 18)
    moho(x) = -5.0 + 0.8 * sin(2π * x / 16)
    mesh = curvilinear_mesh(range(-12, 12, length=97), [topo, moho]; dz=0.4, bottom=-15, sbp=:staggered)
    X, Z = mesh.x.val, mesh.z.val
    low = Z .< moho.(X)
    o = ones(size(X))
    f = (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2), Qp=200 .* o, Qs=100 .* o,
         epsilon=0.1 .* o, delta=0.05 .* o, gamma=0.08 .* o, tilt=ifelse.(low, 20.0, -30.0))
    m = addfield(mesh, f)
    # (and one 0.5 μm left of the first node, which the model takes: no process left it out)
    sts = [[Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -9:3:9]; Station("d", 0.1, 0.0, -6.0);
           Station("b", -6.1, 0.0, -2.0); Station("c", -6.0, 0.0, 0.0; surface=true); Station("e", -12.0 - 5e-10, 0.0, -2.0)]
    srcs = Dict(:psv => [DoubleCoupleSource(-6.05, 0.0, -7.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0), ForceSource(4.5, 0.0, -3.0; fz=1e14, fx=5e13, trise=1.0)],
                :sh => [MomentTensorSource(-6.05, 0.0, -7.0, 1e15, (0.0, 0.0, 0.0, 1.0, 0.0, 0.6); trise=1.0), ForceSource(4.5, 0.0, -3.0; fy=1e14, trise=1.0)])
    # (also Q without anisotropy, tilt nonzero on one process only: the TTI kernels on all)
    mq = addfield(mesh, (; rho=f.rho, vp=f.vp, vs=f.vs, Qp=f.Qp, Qs=f.Qs, tilt=ifelse.(X .> 7.0, 25.0, 0.0)))
    # (the PML and the M-PML: the side layers on the processes 1 and 4 only, the bottom one cut to all, the profile in z from
    # the first column on process 1)
    absorbers = Dict("isotropic, sponge" => :cerjan, "TTI Q, PML" => :pml, "Q, tilt on one process, M-PML" => :mpml)
    for wave in (:psv, :sh), (name, mk) in (("TTI Q", m), ("isotropic, sponge", addfield(mesh, (; rho=f.rho, vp=f.vp, vs=f.vs))), ("Q, tilt on one process", mq),
                                            ("TTI Q, PML", m), ("Q, tilt on one process, M-PML", mq))
        local kw, s1, s2, e                     # (the names of the runs below, global)
        kw = (; wave, dt=0.01, nt=300, sources=srcs[wave], stations=sts, T=Float64, wavefield=true, absorber=get(absorbers, name, :impedance), na=10,
              mpml_ratio=0.2)
        s1 = simulate(mk; grid=:curvilinear, sbp=:staggered, verbose=false, kw...)
        s2 = poisoned(mk, (; kw..., nproc=4))
        e = alldiffs(s1, s2)
        rank == 0 && println("MPI staggered $wave $name nproc=4: v, u, stresses, strains, wavefield $e")
        all(==(0), e) || error("MPI staggered $wave $name differs on rank $rank")
    end
    # a general elastic tensor (c11 … c66: the TTI medium from thomsen_cij, elastic)
    mg = addfield(mesh, merge((; rho=f.rho), thomsen_cij(f.rho, f.vp, f.vs; epsilon=f.epsilon, delta=f.delta, gamma=f.gamma, tilt=f.tilt)))
    for wave in (:psv, :sh)
        local kw, s1, s2, e
        kw = (; wave, dt=0.01, nt=300, sources=srcs[wave], stations=sts, T=Float64, wavefield=true)
        s1 = simulate(mg; grid=:curvilinear, sbp=:staggered, verbose=false, kw...)
        s2 = poisoned(mg, (; kw..., nproc=4))
        e = alldiffs(s1, s2)
        rank == 0 && println("MPI staggered $wave general elastic tensor nproc=4: v, u, stresses, strains, wavefield $e")
        all(==(0), e) || error("MPI staggered $wave general elastic tensor differs on rank $rank")
    end
    # the time step from the model (MPI: the power iteration from another start vector than on one process): close to the serial one
    dts = [SW.ssbp_setup(m; setup_kw(m, (; tmax=1.0, sources=srcs[:psv], nproc))...).dt for nproc in (1, 4)]
    rank == 0 && println("MPI staggered: automatic dt on 1 and 4 processes $dts (relative difference $(abs(dts[1] - dts[2]) / dts[1]))")
    abs(dts[1] - dts[2]) < 1e-2 * dts[1] || error("MPI staggered: the automatic dt differs on rank $rank: $dts")
    # wavefield frames (`snapshot_every`) to a callback: gathered on rank 0, the same as on one process
    frames(nproc) = (fr = []; simulate(m; grid=:curvilinear, sbp=:staggered, verbose=false, dt=0.01, nt=120, sources=srcs[:psv], T=Float64,
                                       nproc, snapshot_every=40, callback=(d, t) -> push!(fr, (t, map(copy, d.fields.V)))); fr)
    f1, f4 = frames(1), frames(4)
    if rank == 0
        (length(f1) == length(f4) == 3 && all(((a, b),) -> a[1] == b[1] && a[2] == b[2], zip(f1, f4))) || error("MPI staggered: the frames differ")
        println("MPI staggered: $(length(f4)) frames to a callback, the same as on one process")
    end
    # too many processes (30 columns: 7 or 8 per process): the error on all of them
    m30 = curvilinear_mesh(range(-6, 6, length=30), [x -> 0.0, x -> -3.0]; dz=0.4, bottom=-6, sbp=:staggered)
    msg = errmsg(() -> simulate(addfield(m30, (; rho=2600 .* ones(size(m30)), vp=5.5 .* ones(size(m30)), vs=3.2 .* ones(size(m30))));
                                grid=:curvilinear, sbp=:staggered, verbose=false, dt=0.01, nt=10, sources=srcs[:psv][2:2], nproc=4))
    occursin("too many processes", msg) || error("MPI staggered: no error for too many processes on rank $rank ($msg)")
    # a source outside the model at depth (found by the processes near it only): the error on all of them
    msg = errmsg(() -> simulate(m; grid=:curvilinear, sbp=:staggered, verbose=false, dt=0.01, nt=10,
                                sources=ForceSource(4.5, 0.0, -30.0; fz=1e14, trise=1.0), nproc=4))
    occursin("is outside the model", msg) || error("MPI staggered: no error for a source outside the model on rank $rank ($msg)")
    rank == 0 && println("MPI staggered: too many processes, a source outside the model: the errors on all processes")
    # a teleseismic wave, P-SV and SH: the TF/SF box (x = ±6 km, down to -8 km) across the process boundaries (its strips around
    # the nodes 25 and 73), TTI layers (the strips) with a body inside the box, a station next to a process boundary; a box
    # (x from -9 to -3 km) that the processes 3 and 4 do not reach (no source terms there)
    ml = curvilinear_mesh(range(-12, 12, length=97), [x -> 0.0, x -> -3.0]; dz=0.4, bottom=-15, sbp=:staggered)
    Xl, Zl = ml.x.val, ml.z.val
    lowl = Zl .< -3.0 - 1e-9
    body = @. exp(-((Xl - 0.5)^2 + (Zl + 4.0)^2) / 0.5) * (abs(Xl - 0.5) < 1.5 && abs(Zl + 4.0) < 1.2)
    mt = addfield(ml, (; rho=ifelse.(lowl, 2800.0, 2400.0), vp=ifelse.(lowl, 6.0, 4.0) .* (1 .- 0.05 .* body), vs=ifelse.(lowl, 3.4, 2.3),
                       epsilon=ifelse.(lowl, 0.1, 0.2), delta=ifelse.(lowl, 0.03, 0.05), gamma=ifelse.(lowl, 0.08, 0.15), tilt=ifelse.(lowl, -20.0, 35.0)))
    stst = [[Station("s$x", x, 0.0, 0.0; surface=true) for x in -10.5:3.0:10.5]; Station("b", -0.1, 0.0, -2.0)]
    for (wave, box) in ((:p, (-6.0, 6.0, -8.0)), (:sh, (-6.0, 6.0, -8.0)), (:p, (-9.0, -3.0, -8.0)))
        local kw, s1, s2, e
        w = TeleseismicWave(wave; angle=20.0, box, backazimuth=270.0, t0=0.3, trise=1.0)
        kw = (; wave=wave === :sh ? :sh : :psv, dt=0.01, nt=300, sources=w, stations=stst, T=Float64, wavefield=true, absorber=:impedance)
        s1 = simulate(mt; grid=:curvilinear, sbp=:staggered, verbose=false, kw...)
        s2 = poisoned(mt, (; kw..., nproc=4))
        e = alldiffs(s1, s2)
        rank == 0 && println("MPI staggered teleseismic $wave, box $box, nproc=4: v, u, stresses, strains, wavefield $e")
        all(==(0), e) || error("MPI staggered teleseismic $wave, box $box differs on rank $rank")
    end
    # a model not layered along the box boundary at one node of one process (x = -5.5 km, node 27): the error on all of them
    bad = addfield(ml, merge(mt.fields, (; vp=mt.fields.vp .* (1 .+ 0.1 .* (abs.(Xl .+ 5.5) .< 0.1) .* (abs.(Zl .+ 5.0) .< 0.3)))))
    msg = try
        simulate(bad; grid=:curvilinear, sbp=:staggered, verbose=false, dt=0.01, nt=10, sources=TeleseismicWave(:p; angle=20.0, box=(-6.0, 6.0, -8.0), t0=0.3, trise=1.0), nproc=4)
        ""
    catch err
        err isa ErrorException ? err.msg : rethrow()
    end
    occursin("horizontally layered along the box boundary (it differs at the node (27,", msg) || error("MPI staggered teleseismic: no error on rank $rank ($msg)")
    rank == 0 && println("MPI staggered teleseismic: a model check that fails on one process raises its error on all")
    # the same model built per process (DistributedModel: the columns of each process), and a restart from the checkpoints of
    # the processes (one file each)
    pieces(m) = (ix, iy) -> merge(map(A -> A[ix, iy, :], m.fields), (; Z=m.z.val[ix, iy, :]))
    dmodel(m) = DistributedModel(pieces(m), m.x.val[:, 1, 1], m.y.val[1, :, 1], size(m)[3])
    kw = (; grid=:curvilinear, sbp=:staggered, dt=0.01, tmax=3.0, sources=srcs[:psv], stations=sts, T=Float64, verbose=false, nproc=4)
    s1, s2 = simulate(m; kw...), simulate(dmodel(m); kw...)
    e = rel(s1.v, s2.v)
    rank == 0 && println("MPI staggered DistributedModel nproc=4: seismograms $e")
    e == 0 || error("MPI staggered DistributedModel differs on rank $rank")
    ck = MPI.bcast(rank == 0 ? joinpath(mktempdir(), "ck") : nothing, 0, MPI.COMM_WORLD)
    simulate(m; kw..., checkpoint=ck, checkpoint_every=120)
    isfile("$(ck)_rank$rank.jls") || error("MPI staggered: no checkpoint file of rank $rank")
    s3 = simulate(m; kw..., checkpoint=ck, checkpoint_every=120, restart=true)
    e = (rel(s1.v, s3.v), rel(s1.u, s3.u))
    rank == 0 && println("MPI staggered restart (step 240) nproc=4: seismograms, displacements $e")
    all(==(0), e) || error("MPI staggered restart differs on rank $rank")
    # checkpoint files of different steps (rank 1: step 200 of another run), a missing one (rank 3): the errors on all
    ck2 = MPI.bcast(rank == 0 ? joinpath(mktempdir(), "ck") : nothing, 0, MPI.COMM_WORLD)
    simulate(m; kw..., checkpoint=ck2, checkpoint_every=100)
    rank == 1 && cp("$(ck2)_rank1.jls", "$(ck)_rank1.jls"; force=true)
    MPI.Barrier(MPI.COMM_WORLD)
    msg = errmsg(() -> simulate(m; kw..., checkpoint=ck, checkpoint_every=120, restart=true))
    occursin("hold different steps (200 to 240)", msg) || error("MPI staggered: no error for checkpoints of different steps on rank $rank ($msg)")
    rank == 3 && rm("$(ck)_rank3.jls")
    MPI.Barrier(MPI.COMM_WORLD)
    msg = errmsg(() -> simulate(m; kw..., checkpoint=ck, checkpoint_every=120, restart=true))
    occursin("needs the checkpoint file $(ck)_rank3.jls", msg) || error("MPI staggered: no error for a missing checkpoint on rank $rank ($msg)")
    rank == 0 && println("MPI staggered restart: checkpoints of different steps, a missing one: the errors on all processes")
    # snapshot planes (netCDF): collected by rank 0 and in pieces, against the serial files
    snapdirs = MPI.bcast(rank == 0 ? (mktempdir(), mktempdir(), mktempdir()) : nothing, 0, MPI.COMM_WORLD)
    for (dir, nproc, pieces) in zip(snapdirs, (1, 4, 4), (false, false, true)), wave in (:psv, :sh)
        (nproc == 1 && rank > 0) || simulate(m; kw..., wave, sources=srcs[wave], tmax=1.5, nproc, snapshot_every=25, snapshot_dir=dir,
                                             snapshots=Snapshots(; xz=true, decimate=(2, 1, 1), quantities=wave === :sh ? (:v, :u) : (:v, :u, :ps), pieces))
        MPI.Barrier(MPI.COMM_WORLD)
    end
    if rank == 0
        same(a, b) = size(a) == size(b) && all(((x, y),) -> x == y || (isnan(x) && isnan(y)), zip(a, b))
        for f in readdir(snapdirs[1]), dir in snapdirs[2:3]
            a, b = read_snapshots(joinpath(snapdirs[1], f)), read_snapshots(joinpath(dir, f))
            (a.axes == b.axes && a.t == b.t && all(v -> same(a[v], b[v]), a.variables)) || error("MPI staggered snapshot $f ($dir) differs")
        end
        println("MPI staggered snapshots: $(length(readdir(snapdirs[1]))) files, collected and in $(length(readdir(snapdirs[3]))) pieces, identical to the serial run")
    end
    MPI.Barrier(MPI.COMM_WORLD)
end
if runs("staggered3d")
    check_ss_exchange((2, 2), (31, 29))
    # 3D: a hill, a curved interface, Q, TTI (tilt and azimuth), a double couple within one node of the process boundaries
    # (x = 0: nodes 15 | 16; y = 0: nodes 14 | 15), a force, stations at the surface, at depth and next to the boundaries
    topo3(x, y) = 1.0 * exp(-(x^2 + y^2) / 18)
    moho3(x, y) = -5.0 + 0.6 * sin(2π * x / 16) * cos(2π * y / 20)
    mesh = curvilinear_mesh(range(-8, 8, length=31), range(-7, 7, length=29), [topo3, moho3]; dz=0.6, bottom=-10, sbp=:staggered)
    X, Y, Z = mesh.x.val, mesh.y.val, mesh.z.val
    low = Z .< moho3.(X, Y)
    o = ones(size(X))
    f = (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2), Qp=200 .* o, Qs=100 .* o,
         epsilon=0.1 .* o, delta=0.05 .* o, gamma=0.08 .* o, tilt=ifelse.(low, 20.0, -30.0), azimuth=ifelse.(low, 30.0, 120.0))
    m = addfield(mesh, f)
    srcs = [DoubleCoupleSource(-0.1, 0.1, -6.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0), ForceSource(2.5, -1.5, -3.0; fz=1e14, fy=5e13, trise=1.0)]
    sts = [[Station("s$x$y", Float64(x), Float64(y), 0.0; surface=true) for x in -6:3:6 for y in (-4, 0, 5)];
           Station("d", 0.1, -0.2, -6.0); Station("b", 0.05, -0.05, -2.0); Station("c", -0.2, 0.2, 0.0; surface=true);
           Station("e", 1.0, -7.0 - 5e-10, -2.0)]     # (0.5 μm in front of the first node)
    for (name, mk, absorber) in (("TTI Q", m, :impedance), ("isotropic, sponge", addfield(mesh, (; rho=f.rho, vp=f.vp, vs=f.vs)), :cerjan),
                                 ("TTI Q, M-PML", m, :mpml))
        local kw, s1, s2, e                     # (the names of the runs below, global)
        kw = (; dims=3, dt=0.02, nt=125, sources=srcs, stations=sts, T=Float64, wavefield=true, absorber, na=6)
        s1 = simulate(mk; grid=:curvilinear, sbp=:staggered, verbose=false, Base.structdiff(kw, (; dims=0))...)
        s2 = poisoned(mk, (; kw..., nproc=(2, 2)))
        e = alldiffs(s1, s2)
        rank == 0 && println("MPI staggered 3D $name nproc=(2, 2): v, u, stresses, strains, wavefield $e")
        all(==(0), e) || error("MPI staggered 3D $name differs on rank $rank")
    end
    # processes in a row along x (each with neighbours on both sides, y not split), attenuation without anisotropy; the
    # automatic dt of two decompositions
    # (33 columns in x: 8 or 9 per process)
    let mesh = curvilinear_mesh(range(-8, 8, length=33), range(-7, 7, length=29), [topo3, moho3]; dz=0.6, bottom=-10, sbp=:staggered),
        low = mesh.z.val .< moho3.(mesh.x.val, mesh.y.val), o = ones(size(mesh.x.val)),
        mk = addfield(mesh, (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2), Qp=200 .* o, Qs=100 .* o)),
        kw = (; dims=3, dt=0.02, nt=125, sources=srcs, stations=sts, T=Float64, wavefield=true)
        s1 = simulate(mk; grid=:curvilinear, sbp=:staggered, verbose=false, Base.structdiff(kw, (; dims=0))...)
        s2 = poisoned(mk, (; kw..., nproc=(4, 1)))
        e = alldiffs(s1, s2)
        rank == 0 && println("MPI staggered 3D Q nproc=(4, 1): v, u, stresses, strains, wavefield $e")
        all(==(0), e) || error("MPI staggered 3D Q nproc=(4, 1) differs on rank $rank")
        dts = [SW.ssbp_setup(mk; setup_kw(mk, (; dims=3, tmax=1.0, sources=srcs, nproc))...).dt for nproc in (1, (2, 2), (4, 1))]
        rank == 0 && println("MPI staggered 3D: automatic dt on 1, (2, 2), (4, 1) processes $dts")
        # (two decompositions: the same start vector, sums in another order)
        (abs(dts[2] - dts[3]) < 1e-12 * dts[1] && abs(dts[1] - dts[2]) < 1e-2 * dts[1]) || error("MPI staggered 3D: the automatic dt differs on rank $rank: $dts")
    end
    # a teleseismic wave: the TF/SF box (columns 11–23 × 25–39, down to -6 km; the processes split at 22 | 23 and 24 | 25)
    # across the process boundaries, TTI layers with a body inside the box (away from the checks of the layering)
    ml = curvilinear_mesh(range(-11, 11, length=45), range(-12, 12, length=49), [(x, y) -> 0.0, (x, y) -> -3.0]; dz=0.5, bottom=-12, sbp=:staggered)
    Xl, Yl, Zl = ml.x.val, ml.y.val, ml.z.val
    lowl = Zl .< -3.0 - 1e-9
    body = @. exp(-((Xl + 3)^2 + (Yl - 3.5)^2 + (Zl + 2.0)^2) / 0.5) * (abs(Xl + 3) < 0.4 && abs(Yl - 3.5) < 0.6 && abs(Zl + 2.0) < 0.6)
    mt = addfield(ml, (; rho=ifelse.(lowl, 2800.0, 2400.0), vp=ifelse.(lowl, 6.0, 4.0) .* (1 .- 0.05 .* body), vs=ifelse.(lowl, 3.4, 2.3),
                       epsilon=ifelse.(lowl, 0.1, 0.2), delta=ifelse.(lowl, 0.03, 0.05), gamma=ifelse.(lowl, 0.08, 0.15),
                       tilt=ifelse.(lowl, -20.0, 35.0), azimuth=ifelse.(lowl, 60.0, -30.0)))
    stst = [Station("s$x$y", x, y, 0.0; surface=true) for x in (-8.0, -3.0, 3.0) for y in (-7.0, 3.5, 9.0)]
    w = TeleseismicWave(:p; angle=20.0, box=(-6.0, 0.0, 0.0, 7.0, -6.0), backazimuth=240.0, t0=0.3, trise=1.0)
    kw = (; dims=3, dt=0.03, nt=120, sources=w, stations=stst, T=Float64, wavefield=true, absorber=:impedance)
    s1 = simulate(mt; grid=:curvilinear, sbp=:staggered, verbose=false, Base.structdiff(kw, (; dims=0))...)
    s2 = poisoned(mt, (; kw..., nproc=(2, 2)))
    e = alldiffs(s1, s2)
    rank == 0 && println("MPI staggered 3D teleseismic nproc=(2, 2): v, u, stresses, strains, wavefield $e")
    all(==(0), e) || error("MPI staggered 3D teleseismic differs on rank $rank")
    # the same model built per process (DistributedModel), and snapshot planes (all orientations, the free surface, :ps)
    pieces3(m) = (ix, iy) -> merge(map(A -> A[ix, iy, :], m.fields), (; Z=m.z.val[ix, iy, :]))
    kw = (; grid=:curvilinear, sbp=:staggered, dt=0.02, tmax=2.0, sources=srcs, stations=sts, T=Float64, verbose=false, nproc=(2, 2))
    s1 = simulate(m; kw...)
    s2 = simulate(DistributedModel(pieces3(m), m.x.val[:, 1, 1], m.y.val[1, :, 1], size(m)[3]); kw...)
    e = rel(s1.v, s2.v)
    rank == 0 && println("MPI staggered 3D DistributedModel nproc=(2, 2): seismograms $e")
    e == 0 || error("MPI staggered 3D DistributedModel differs on rank $rank")
    snapdirs = MPI.bcast(rank == 0 ? (mktempdir(), mktempdir(), mktempdir()) : nothing, 0, MPI.COMM_WORLD)
    for (dir, nproc, pieces) in zip(snapdirs, (1, (2, 2), (2, 2)), (false, false, true))
        (nproc == 1 && rank > 0) || simulate(m; kw..., tmax=1.0, nproc, snapshot_every=10, snapshot_dir=dir,
                                             snapshots=Snapshots(; xy=-1.0, xz=0.4, yz=-0.3, fs=true, quantities=(:v, :u, :ps), pieces))
        MPI.Barrier(MPI.COMM_WORLD)
    end
    if rank == 0
        same(a, b) = size(a) == size(b) && all(((x, y),) -> x == y || (isnan(x) && isnan(y)), zip(a, b))
        for f in readdir(snapdirs[1]), dir in snapdirs[2:3]
            a, b = read_snapshots(joinpath(snapdirs[1], f)), read_snapshots(joinpath(dir, f))
            (a.axes == b.axes && a.t == b.t && all(v -> same(a[v], b[v]), a.variables)) || error("MPI staggered 3D snapshot $f ($dir) differs")
        end
        println("MPI staggered 3D snapshots: $(length(readdir(snapdirs[1]))) files, collected and in $(length(readdir(snapdirs[3]))) pieces, identical to the serial run")
    end
    MPI.Barrier(MPI.COMM_WORLD)
end
MPI.Barrier(MPI.COMM_WORLD)

# the acoustic solver (wave = :acoustic), 2D on the three grids: the fluid of the test models, an explosion and a force
if runs("acoustic")
    fluid(m) = CartData(m.x.val, m.y.val, m.z.val, (; rho=m.fields.rho, vp=m.fields.vp, vs=zero(m.fields.vp)))
    srcs = [ExplosionSource(-0.3, 0.0, -1.0; M0=1e12, trise=0.3), ForceSource(0.4, 0.0, -1.2; fz=1e9, trise=0.3)]
    kw = (; wave=:acoustic, dt=DT, nt=200, sources=srcs, stations=[test_stations(:psv); Station("S", 1.6, 0.0, 0.0; surface=true)], T=Float64, verbose=false)
    m = fluid(test_model(:psv))
    s1, s2 = simulate(m; kw...), simulate(m; kw..., nproc=4)
    e = maximum(abs, s1.v .- s2.v) / maximum(abs, s1.v)
    rank == 0 && println("MPI acoustic Cartesian nproc=4: seismograms $e")
    e == 0 || error("MPI acoustic Cartesian differs on rank $rank")
    s3 = simulate(distributed(m); kw..., nproc=4)
    e = maximum(abs, s1.v .- s3.v) / maximum(abs, s1.v)
    rank == 0 && println("MPI acoustic Cartesian DistributedModel nproc=4: seismograms $e")
    e == 0 || error("MPI acoustic Cartesian DistributedModel differs on rank $rank")
    topo(x) = 1.5 * exp(-x^2 / 18)
    moho(x) = -5.0 + 0.8 * sin(2π * x / 16)
    srcc = [ExplosionSource(-2.0, 0.0, -7.0; M0=1e15, trise=1.0), ForceSource(4.5, 0.0, -3.0; fz=1e14, trise=1.0)]
    sts = [[Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -9:3:9]; Station("d", 0.1, 0.0, -6.0)]
    # (the stable time step of the serial run, the same on all ranks)
    adt(m, sbp) = MPI.bcast((r = simulate(m; grid=:curvilinear, sbp, wave=:acoustic, tmax=0.05, sources=srcc, T=Float64, verbose=false); r.t[2] - r.t[1]),
                            MPI.COMM_WORLD; root=0)
    for sbp in (:collocated, :staggered), absorber in (:impedance, :cerjan)
        local mesh, mc, kc, a, b, c, dm, e
        mesh = curvilinear_mesh(range(-12, 12, length=97), [topo, moho]; dz=0.4, bottom=-15, sbp)
        low = mesh.z.val .< moho.(mesh.x.val)
        mc = addfield(mesh, (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5)))
        kc = (; grid=:curvilinear, sbp, wave=:acoustic, dt=adt(mc, sbp), tmax=5.0, sources=srcc, stations=sts, absorber, na=10, T=Float64, verbose=false)
        a, b = simulate(mc; kc...), simulate(mc; kc..., nproc=4)
        dm = DistributedModel((ix, iy) -> merge(map(A -> A[ix, iy, :], mc.fields), (; Z=mc.z.val[ix, iy, :])), mc.x.val[:, 1, 1], [0.0], size(mc)[3])
        c = simulate(dm; kc..., nproc=4)
        e = (maximum(abs, a.v .- b.v) / maximum(abs, a.v), maximum(abs, b.v .- c.v) / maximum(abs, a.v))
        rank == 0 && println("MPI acoustic $sbp SBP 2D, $absorber, nproc=4: seismograms, DistributedModel $e")
        (e[1] < 1e-10 && e[2] == 0) || error("MPI acoustic $sbp SBP 2D ($absorber) differs on rank $rank")
    end
    MPI.Barrier(MPI.COMM_WORLD)
end
