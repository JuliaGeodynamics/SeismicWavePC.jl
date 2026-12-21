# The acoustic solver (`wave = :acoustic`) against the elastic one on the same grid, for the three solvers (staggered
# Cartesian, collocated and staggered SBP on curvilinear grids), 2D and 3D, Float32: per time step the milliseconds, million
# node updates per second and host bytes (time loop only, see `measure`), and on Metal the device memory of the run in
# field-size arrays (the CPU allocates the same arrays with the same code).
#
#   julia --project -t 8 benchmark/acoustic.jl [metal]
#
# (synthetic models: two layers, a hill on the curvilinear grids, 50 m spacing; an explosion; `metal`: with `using Metal`)
using SeismicWavePC, GeophysicalModelGenerator, Printf

const H = 0.05                                                  # grid spacing [km]

"The model of a solver (`:cartesian`, `:collocated`, `:staggered`) on `dims` nodes (nx, nz) or (nx, ny, nz)."
function bench_model(solver, dims)
    nx, nz = first(dims), last(dims)
    L, D = (nx - 1) * H / 2, (nz - 1) * H
    medium(Z) = (low = Z .< -0.4D; (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2)))
    if solver === :cartesian
        X, Y, Z = xyz_grid(range(-L, L, length=nx), length(dims) == 3 ? range(-L, L, length=dims[2]) : 0.0, range(-D, 0.0, length=nz))
        return CartData(X, Y, Z, medium(Z))
    end
    m = length(dims) == 3 ?
        curvilinear_mesh(range(-L, L, length=nx), range(-L, L, length=dims[2]), [(x, y) -> 0.3exp(-(x^2 + y^2) / 4), (x, y) -> -0.4D];
                         dz=H, bottom=-D, sbp=solver) :
        curvilinear_mesh(range(-L, L, length=nx), [x -> 0.3exp(-x^2 / 4), x -> -0.4D]; dz=H, bottom=-D, sbp=solver)
    return addfield(m, medium(m.z.val))
end

"""
ms per step, host bytes per step and, on Metal, the device memory in field-size arrays (bytes / 4 per node) of a run of
`model` with the keywords `kw`: two runs with frames to a callback every `every[1]` and `every[2]` steps, which logs (time,
allocated bytes) at each frame; an interval costs `every · step + frame` (the first interval, with the compilation, is left out).
"""
function measure(model, kw, backend; every=(10, 60))
    metal = !(backend isa SeismicWavePC.KernelAbstractions.CPU)
    device() = Int(Base.invokelatest(() -> getfield(Main, :Metal).device().currentAllocatedSize))
    arrays = Ref(NaN)
    meas = map(every) do e
        t, b = UInt64[], Int64[]
        GC.gc(); GC.gc()
        d0 = metal ? device() : 0
        function cb(w, τ)
            if metal && isempty(t)
                GC.gc(); arrays[] = (device() - d0) / (4 * length(model.z.val))
            end
            push!(t, time_ns()); push!(b, Base.gc_bytes())
        end
        simulate(model; kw..., backend, nt=4 * every[2] + 1, snapshot_every=e, verbose=false, callback=cb)
        n = length(t) - 2
        ((t[end] - t[2]) / n / 1e6, (b[end] - b[2]) / n)
    end
    (t1, b1), (t2, b2) = meas
    ms = (t2 - t1) / (every[2] - every[1])
    return (; ms, mnodes=length(model.z.val) / ms / 1e3, bytes=(b2 - b1) / (every[2] - every[1]), arrays=arrays[])
end

function main(args)
    metal = "metal" in args
    backend = metal ? Base.invokelatest(getfield(Main, :MetalBackend)) : SeismicWavePC.KernelAbstractions.CPU()
    @printf("%-11s %-3s %-16s %-8s %10s %10s %12s %8s\n", "solver", "", "nodes", "wave", "ms/step", "Mnode/s", "host B/step", "arrays")
    for solver in (:cartesian, :collocated, :staggered), dims in ((801, 401), (161, 161, 81))
        model = bench_model(solver, dims)
        D = (last(dims) - 1) * H
        y(s) = length(dims) == 3 ? s : 0.0
        kw = (; sources=ExplosionSource(0.1, y(0.1), -D / 2; M0=1e15, trise=0.5), stations=[Station("s$i", x, y(0.3), -0.5) for (i, x) in enumerate(-2.0:2.0:2.0)],
              T=Float32, (solver === :cartesian ? (; dt=0.3H / 6.5) : (; grid=:curvilinear, sbp=solver))...)
        for wave in (:elastic, :acoustic)
            r = measure(model, wave === :acoustic ? (; kw..., wave=:acoustic) : kw, backend)
            @printf("%-11s %-3s %-16s %-8s %10.2f %10.1f %12.0f %8.1f\n", solver, "$(length(dims))D", join(size(model.z.val) |> s -> filter(>(1), s), "×"),
                    wave, r.ms, r.mnodes, r.bytes, r.arrays)
            flush(stdout)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    "metal" in ARGS && @eval using Metal
    main(ARGS)
end
