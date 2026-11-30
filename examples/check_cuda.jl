# Checks on an NVIDIA GPU: forward simulations and misfit gradients on CUDA must agree with the CPU (P-SV, SH, 3D), and
# forward simulations on curvilinear grids (2D, 3D; with NCDatasets in the environment also their snapshot planes).
#
#   julia -t auto --project=examples examples/check_cuda.jl
#
using SeismicWavePC, GeophysicalModelGenerator, CUDA, Printf
include(joinpath(@__DIR__, "..", "test", "setup.jl"))          # small test models (as in the test suite)

println("GPU: ", CUDA.name(CUDA.device()), ", CUDA ", CUDA.runtime_version(), ", ", Threads.nthreads(), " CPU threads")
reldiff(a, b) = maximum(abs, a .- b) / maximum(abs, a)
ok = true
for mode in (:psv, :sh, :p3d)
    m = test_model(mode)
    kw = (; dt=DT, nt=mode === :p3d ? 300 : 600, sources=test_source(), stations=test_stations(mode),
          wave=mode === :sh ? :sh : :psv, T=Float64, verbose=false)
    simulate(m; kw..., nt=10, backend=CUDABackend())                                # compile
    tc = @elapsed cpu = simulate(m; kw...)
    tg = @elapsed gpu = simulate(m; kw..., backend=CUDABackend())
    e = reldiff(cpu.v, gpu.v)
    @printf("forward  %-4s: CPU %.2f s, CUDA %.2f s, difference %.1e\n", mode, tc, tg, e)
    e < 1e-10 || (global ok = false)
    # misfit gradient against a model with 3 % higher vs
    obs = simulate(CartData(m.x.val, m.y.val, m.z.val, merge(m.fields, (; vs=m.fields.vs .* 1.03))); kw...)
    kg = (; dt=DT, nt=kw.nt, sources=test_source(), wave=kw.wave, T=Float64)
    misfit_gradient(m, obs; kg..., nt=kw.nt, backend=CUDABackend())                   # compile
    tc = @elapsed (Jc, gc) = misfit_gradient(m, obs; kg...)
    tg = @elapsed (Jg, gg) = misfit_gradient(m, obs; kg..., backend=CUDABackend())
    e = maximum(f -> reldiff(gc.fields[f], gg.fields[f]), mode === :sh ? (:rho, :vs, :Qs) : (:rho, :vp, :vs, :Qp, :Qs))
    @printf("gradient %-4s: CPU %.2f s, CUDA %.2f s, misfit %.1e, gradient difference %.1e\n", mode, tc, tg, abs(Jg / Jc - 1), e)
    e < 1e-8 || (global ok = false)
end
# Curvilinear grids (SBP solver): a hill and a curved interface (two blocks), attenuation, the multiaxial PML. The kernel of
# the snapshot planes runs on the GPU too: checked when NCDatasets (which writes them) is in the environment.
nc = Base.find_package("NCDatasets") !== nothing
nc && @eval using NCDatasets
for dim in (2, 3)
    m = curvilinear_test_model(dim)
    planes = dim == 2 ? Snapshots(xz=true, quantities=(:v,)) : Snapshots(fs=true, yz=0.0, quantities=(:v,))
    snap(dir) = nc ? (; snapshot_every=20, snapshot_dir=dir, snapshots=planes) : (;)
    kw = (; tmax=3.0, sources=curvilinear_test_source(dim), stations=curvilinear_test_stations(dim), absorber=:mpml, na=dim == 2 ? 10 : 6,
          T=Float64, verbose=false, wavefield=false)
    dc, dg = mktempdir(), mktempdir()
    tc = @elapsed cpu = simulate(m; kw..., snap(dc)...)
    kw = (; kw..., dt=cpu.t[2] - cpu.t[1])                                           # (the time step the CPU run found)
    simulate(m; kw..., nt=5, snap(mktempdir())..., backend=CUDABackend())            # compile
    tg = @elapsed gpu = simulate(m; kw..., snap(dg)..., backend=CUDABackend())
    e = reldiff(cpu.v, gpu.v)
    ep = !nc ? 0.0 : maximum(readdir(dc)) do f
        a, b = read_snapshots(joinpath(dc, f)), read_snapshots(joinpath(dg, f))
        maximum(c -> reldiff(a[c, length(a.t)], b[c, length(b.t)]), ("Vx", "Vz"))
    end
    @printf("curvilinear %dD: CPU %.2f s, CUDA %.2f s, difference %.1e, planes %s\n", dim, tc, tg, e, nc ? @sprintf("%.1e", ep) : "not checked (no NCDatasets)")
    (e < 1e-10 && ep < 1e-10) || (global ok = false)
end
println(ok ? "ALL CHECKS PASSED" : "SOME CHECKS FAILED")
