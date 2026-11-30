# Checks of MPI on NVIDIA GPUs (one GPU per process): runs on n processes (2 or 4) must equal the serial CPU run (the
# staggered grid: forward and gradients; curvilinear grids: forward).
#
#   mpiexecjl -n 2 julia --project=examples examples/check_cuda_mpi.jl
#
# With a CUDA-aware MPI library, also with IGG_CUDAAWARE_MPI=1 (staggered grid) and SWPC_GPUAWARE_MPI=1 (curvilinear grids):
# the halos then go from GPU to GPU.
#
using MPI
MPI.Init()
using SeismicWavePC, GeophysicalModelGenerator, CUDA, Printf
include(joinpath(@__DIR__, "..", "test", "setup.jl"))

rank, np = MPI.Comm_rank(MPI.COMM_WORLD), MPI.Comm_size(MPI.COMM_WORLD)
# One GPU per process, by its rank on the node: ImplicitGlobalGrid selects it for the staggered grid; the curvilinear solver
# leaves the device to the caller.
CUDA.device!(MPI.Comm_rank(MPI.Comm_split_type(MPI.COMM_WORLD, MPI.COMM_TYPE_SHARED, rank)) % length(CUDA.devices()))
reldiff(a, b) = maximum(abs, a .- b) / maximum(abs, a)
ok = true
for (mode, nproc) in ((:psv, np), (:p3d, np == 4 ? (2, 2) : (np, 1)))
    m = test_model(mode)
    kw = (; dt=DT, nt=200, sources=test_source(), stations=test_stations(mode), T=Float64, verbose=false)
    serial = simulate(m; kw...)                                                       # CPU, every process
    t = @elapsed par = simulate(m; kw..., nproc, backend=CUDABackend())
    e = reldiff(serial.v, par.v)
    rank == 0 && @printf("MPI forward  %-4s nproc=%s: %.2f s, difference %.1e\n", mode, nproc, t, e)
    e < 1e-10 || (global ok = false)
    obs = simulate(CartData(m.x.val, m.y.val, m.z.val, merge(m.fields, (; vs=m.fields.vs .* 1.03))); kw...)
    kg = (; dt=DT, nt=200, sources=test_source(), T=Float64)
    J1, g1 = misfit_gradient(m, obs; kg...)
    t = @elapsed (J2, g2) = misfit_gradient(m, obs; kg..., nproc, backend=CUDABackend())
    e = maximum(f -> reldiff(g1.fields[f], g2.fields[f]), (:rho, :vp, :vs, :Qp, :Qs))
    rank == 0 && @printf("MPI gradient %-4s nproc=%s: %.2f s, misfit %.1e, gradient difference %.1e\n", mode, nproc, t, abs(J2 / J1 - 1), e)
    e < 1e-8 || (global ok = false)
end
# curvilinear grids: subdomains in x (2D) and in x and y (3D); a hill and a curved interface, attenuation, the multiaxial PML
for (dim, nproc) in ((2, np), (3, np == 4 ? (2, 2) : (np, 1)))
    m = curvilinear_test_model(dim)
    kw = (; tmax=3.0, sources=curvilinear_test_source(dim), stations=curvilinear_test_stations(dim), absorber=:mpml, na=dim == 2 ? 10 : 6,
          T=Float64, verbose=false, wavefield=false)
    serial = simulate(m; kw...)                                                      # CPU, every process
    t = @elapsed par = simulate(m; kw..., dt=serial.t[2] - serial.t[1], nproc, backend=CUDABackend())
    e = reldiff(serial.v, par.v)
    rank == 0 && @printf("MPI curvilinear %dD nproc=%s: %.2f s, difference %.1e\n", dim, nproc, t, e)
    e < 1e-10 || (global ok = false)
end
ok = MPI.Allreduce(ok, &, MPI.COMM_WORLD)
rank == 0 && println(ok ? "ALL MPI CHECKS PASSED" : "SOME MPI CHECKS FAILED")
