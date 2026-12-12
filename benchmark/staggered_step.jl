# The cost of a time step and of a wavefield frame (callback) of the staggered SBP solver (`sbp = :staggered`): time and host
# allocations. Two runs of the same length with a frame every 20 and every 200 steps; a no-op callback logs (time, allocated
# bytes) at every frame, and the cost of an interval of `every` steps is `every · step + frame`.
#
#   julia --project benchmark/staggered_step.jl [metal] [nx]
#
# (a synthetic model: topography, a layer, `nx` columns at 20 m; `metal`: on Apple GPUs, with `using Metal`)
using SeismicWavePC, GeophysicalModelGenerator, Printf

"""
    step_costs(model; nt=2000, every=(20, 200), kw...)

Per time step: milliseconds and bytes allocated on the host; per frame of the wavefield for a callback: the same (the first
interval, with the compilation, is left out). `kw` go to `simulate` (sources, backend, sbp, ...).
"""
function step_costs(model; nt=2000, every=(20, 200), kw...)
    meas = map(every) do e
        t, b = UInt64[], Int64[]
        simulate(model; nt, snapshot_every=e, verbose=false, callback=(w, τ) -> (push!(t, time_ns()); push!(b, Base.gc_bytes())), kw...)
        n = length(t) - 2                                   # intervals after the first
        n > 0 || error("nt = $nt: too few steps for frames every $e steps")
        ((t[end] - t[2]) / n / 1e6, (b[end] - b[2]) / n)    # ms, bytes per interval
    end
    (t1, b1), (t2, b2) = meas
    e1, e2 = every
    ms, by = (t2 - t1) / (e2 - e1), (b2 - b1) / (e2 - e1)   # interval = every · step + frame
    return (; ms_step=ms, bytes_step=by, ms_frame=t1 - e1 * ms, bytes_frame=b1 - e1 * by)
end

report(name, c) = (@printf("%-34s %7.3f ms/step %9.1f B/step   frame: %8.2f ms %9.2f MB\n", name, c.ms_step, c.bytes_step, c.ms_frame,
                           c.bytes_frame / 1e6); flush(stdout))

"A synthetic 2D model of `nx` columns at 20 m: topography, an interface at 6 km depth; Q and TTI fields optional."
function synthetic(nx; q=false, tti=false)
    L = (nx - 1) * 0.02 / 2
    mesh = curvilinear_mesh(collect(range(-L, L, length=nx)), [x -> 1.0 * exp(-x^2 / 20), x -> -6.0]; dz=0.02, bottom=-20.0, sbp=:staggered)
    Z = mesh.z.val
    low = Z .< -6.0 - 1e-9
    o = ones(size(Z))
    f = (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2))
    q && (f = merge(f, (; Qp=200 .* o, Qs=100 .* o)))
    if tti
        b = @. ((mesh.x.val - 2) / 3)^2 + ((Z + 3) / 1.5)^2 <= 1
        f = merge(f, (; epsilon=0.1 .* b, delta=0.05 .* b, gamma=0.1 .* b, tilt=55.0 .* b))
    end
    return addfield(mesh, f)
end

function main(args)
    metal = "metal" in args
    nx = something(tryparse(Int, get(filter(a -> a != "metal", args), 1, "")), 1001)
    backend = metal ? Base.invokelatest(getfield(Main, :MetalBackend)) : SeismicWavePC.KernelAbstractions.CPU()
    nt = metal ? 2001 : 601
    every = metal ? (20, 200) : (40, 200)
    L = (nx - 1) * 0.02 / 2
    force = ForceSource(0.0, 0.0, -5.0; fz=1e15, trise=1.0, t0=0.5)
    wave = TeleseismicWave(:p; angle=30.0, box=(-0.7L, 0.7L, -15.0), backazimuth=270.0, t0=0.5, trise=1.0)
    st = [Station("s$i", x, 0.0, 0.0; surface=true) for (i, x) in enumerate(range(-0.5L, 0.5L, length=21))]
    kw = (; grid=:curvilinear, sbp=:staggered, dt=0.05 / 72, stations=st, backend, nt, every)
    for (name, m, src, ab) in (("elastic + force", synthetic(nx), force, :impedance),
                               ("elastic + teleseismic", synthetic(nx), wave, :impedance),
                               ("Q + teleseismic", synthetic(nx; q=true), wave, :impedance),
                               ("Q + TTI body + teleseismic", synthetic(nx; q=true, tti=true), wave, :impedance),
                               ("elastic + force, cerjan", synthetic(nx), force, :cerjan))
        report(name, step_costs(m; kw..., sources=src, absorber=ab))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    "metal" in ARGS && @eval using Metal
    main(ARGS)
end
