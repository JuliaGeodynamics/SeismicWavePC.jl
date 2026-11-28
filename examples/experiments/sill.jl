# a fluid sill (-3 < z < -2 km) in solid rock: exact fluid block (slip interfaces) vs μ = 0 nodes inside one solid block
using SeismicWavePC, GeophysicalModelGenerator, LinearAlgebra, Printf
const SW = SeismicWavePC
rel(a, b) = norm(a - b) / norm(b)
function run(h, interior)
    L = 20.0
    n = round(Int, 2L / h) + 1
    mesh = curvilinear_mesh(range(-L, L, length=n), [x -> 0.0, x -> -2.0, x -> -3.0]; dz=h, bottom=-15)
    X, Z = mesh.x.val, mesh.z.val
    fl = -3.0 - 1e-9 .<= Z .<= -2.0 + 1e-9                # (the interface rows: fluid in the block of the fluid)
    interior && (fl .&= abs.(X) .< L - 2.5h)               # (two solid columns at each side: no interface, one block)
    deep = Z .< -3.0 + 1e-9
    m = addfield(mesh, (; rho=ifelse.(fl, 2600.0, ifelse.(deep, 2800.0, 2500.0)), vp=ifelse.(fl, 2.5, ifelse.(deep, 5.0, 4.0)),
                       vs=ifelse.(fl, 0.0, ifelse.(deep, 2.9, 2.3))))
    sts = [Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -8:2:8]
    r = simulate(m; grid=:curvilinear, dt=0.004 * h / 0.1, tmax=8.0, T=Float64, verbose=false, stations=sts,
                 sources=MomentTensorSource(1.0, 0.0, -6.0, 1e15, (1.0, 0.3, 1.0, 0.0, 0.5, 0.0); trise=0.8, t0=0.8))
    return r
end
for h in (0.1, 0.05)
    a, b = run(h, false), run(h, true)
    @printf("h = %.3f km: blocks: exact %d, interior-fluid 1 ; |interior - exact| / |exact| = %.2e (vx %.2e, vz %.2e)\n", h,
            1, rel(b.v, a.v), rel(b.v[:, 1, :], a.v[:, 1, :]), rel(b.v[:, 2, :], a.v[:, 2, :]))
    global ref = h == 0.1 ? a : ref
    h == 0.05 && @printf("   (exact block itself, h = 0.1 vs 0.05: %.2e)\n", rel(ref.v[1:2:end, :, :], a.v[1:size(ref.v, 1)*2-1, :, :][1:2:end, :, :]))
end
