# a fluid magma lens (ellipse) in a flat half-space: curvilinear (μ = 0 nodes) and staggered (vs = 0 cells) at h, h/2, against
# a fine staggered reference; then a long curvilinear run (stability)
using SeismicWavePC, GeophysicalModelGenerator, LinearAlgebra, Printf
lens(x, z) = ((x - 1.0) / 3.0)^2 + ((z + 3.0) / 0.8)^2 <= 1
mat(x, z) = lens(x, z) ? (2600.0, 2.5, 0.0) : (2600.0, 4.5, 2.6)
src = MomentTensorSource(-1.0, 0.0, -6.5, 1e15, (1.0, 0.3, 1.0, 0.0, 0.5, 0.0); trise=0.8, t0=0.8)
sts = [Station("s$x", Float64(x), 0.0, -0.025) for x in -6:1.5:6]          # (25 m deep: the staggered top-cell centre at h = 50 m)
tq = 0.05:0.01:7.9
at(r, u) = [(j = clamp(searchsortedlast(r.t, τ), 1, length(r.t) - 1); u[j] + (u[j+1] - u[j]) * (τ - r.t[j]) / (r.t[j+1] - r.t[j])) for τ in tq]
tr(r) = [at(r, r.v[:, c, n]) for c in 1:2, n in eachindex(sts)]
rel(a, b) = sqrt(sum(norm.(a .- b) .^ 2) / sum(norm.(b) .^ 2))
function stag(h)
    X, Y, Z = xyz_grid(-20+h/2:h:20, 0, -16+h/2:h:2h)
    M = mat.(X, Z); air = Z .> 0
    m = CartData(X, Y, Z, (; rho=ifelse.(air, 1.0, getindex.(M, 1)), vp=ifelse.(air, 0.0, getindex.(M, 2)), vs=ifelse.(air, 0.0, getindex.(M, 3))))
    simulate(m; dt=0.08h, nt=round(Int, 8.0 / (0.08h)), sources=src, stations=sts, interpolation=:sinc, T=Float64, verbose=false)
end
function curv(h; tmax=8.0, kw...)
    n = round(Int, 40 / h) + 1
    mesh = curvilinear_mesh(range(-20, 20, length=n), [x -> 0.0]; dz=h, bottom=-16)
    M = mat.(mesh.x.val, mesh.z.val)
    m = addfield(mesh, (; rho=getindex.(M, 1), vp=getindex.(M, 2), vs=getindex.(M, 3)))
    simulate(m; grid=:curvilinear, tmax, sources=src, stations=sts, T=Float64, verbose=false, kw...)
end
ref = tr(stag(0.0125))
nolens = let n = 401; mesh = curvilinear_mesh(range(-20, 20, length=n), [x -> 0.0]; dz=0.1, bottom=-16); o = ones(size(mesh.x.val))
    tr(simulate(addfield(mesh, (; rho=2600 .* o, vp=4.5 .* o, vs=2.6 .* o)); grid=:curvilinear, tmax=8.0, sources=src, stations=sts, T=Float64, verbose=false)) end
@printf("the lens changes the seismograms by %.0f %%\n", 100rel(nolens, ref))
for h in (0.1, 0.05, 0.025)
    @printf("h = %5.3f km: curvilinear (μ = 0 nodes) %.2e   staggered (vs = 0 cells) %.2e\n", h, rel(tr(curv(h)), ref), rel(tr(stag(h)), ref))
end
r = curv(0.1; tmax=120.0, absorber=:pml)
a(t1, t2) = maximum(abs, r.v[(r.t .> t1) .& (r.t .< t2), :, :])
@printf("long run (PML): max |v| 0-10 s %.2e, 50-80 s %.2e, 100-120 s %.2e\n", a(0, 10), a(50, 80), a(100, 120))
