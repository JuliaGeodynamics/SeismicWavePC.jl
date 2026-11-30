# Model helpers: reference Earth models, Q from the velocities, frequency content of the sources and resolution of the grid
using Test, SeismicWavePC, GeophysicalModelGenerator

@testset "frequency content of the sources" begin
    @test max_frequency(:kupper, 1.0) ≈ 2.125 rtol = 0.01                      # 5 % of the spectral peak
    @test max_frequency(:ricker, 1.0) ≈ 2.39 rtol = 0.01                       # 2.4 times the peak frequency
    @test max_frequency(:kupper, 0.25) ≈ 4max_frequency(:kupper, 1.0) rtol = 1e-3
    @test max_frequency(:ricker, 1.0; level=0.01) > max_frequency(:ricker, 1.0)
    @test max_frequency(:delta, 1.0) == Inf && max_frequency(:step, 1.0) == Inf
    # a sampled Küpper function, a function of the user, sources with their own source time function
    t = 0:0.005:1
    @test max_frequency(SampledSTF(t, 3π / 4 .* sin.(π .* t) .^ 3), 1.0) ≈ max_frequency(:kupper, 1.0) rtol = 0.01
    @test max_frequency((t, t0, tr) -> moment_rate(:gaussian, t, t0, tr), 1.0) ≈ max_frequency(:gaussian, 1.0) rtol = 0.01
    s1, s2 = ForceSource(0.0, 0.0, -1.0; fz=1.0, trise=1.0), ForceSource(0.0, 0.0, -1.0; fz=1.0, trise=0.5, stf=:ricker)
    @test max_frequency(s1) ≈ max_frequency(:kupper, 1.0) && max_frequency(s1; stf=:ricker) ≈ max_frequency(:ricker, 1.0)
    @test max_frequency([s1, s2]) ≈ max_frequency(:ricker, 0.5)
end

@testset "reference Earth models" begin
    z = range(-700, 4, step=1.0)
    m = reference_model(:ak135, range(-5, 5, step=1.0), 0.0, z)
    at(m, d, f) = m.fields[f][1, 1, findfirst(==(-d), m.z.val[1, 1, :])]
    @test size(m) == (11, 1, length(z)) && at(m, -1, :vp) == 0 && at(m, -1, :vs) == 0          # air above z = 0
    @test (at(m, 0, :rho), at(m, 0, :vp), at(m, 0, :vs), at(m, 0, :Qs)) == (2720.0, 5.8, 3.46, 599.99)
    @test at(m, 30, :vp) == 6.5 && at(m, 35, :vp) == 8.04                                     # Moho at 35 km
    @test at(m, 100, :vp) ≈ 8.045 + 22.5 / 42.5 * 0.0055                                      # linear between the nodes
    @test at(m, 409, :vp) < 9.04 && at(m, 410, :vp) ≈ 9.3601                                  # the 410 km discontinuity
    i = reference_model(:iasp91, 0.0, 0.0, -50.0:1:0)
    @test i.fields.vs[end] == 3.36 && all(==(Inf), i.fields.Qs) && all(==(Inf), i.fields.Qp)  # no Q: elastic
    p = reference_model(:prem, 0.0, 0.0, -50.0:1:0)
    @test p.fields.vp[end] == 5.8 && p.fields.vp[end-24] == 6.8                               # (Moho at 24.4 km)
    @test p.fields.vp[end-25] ≈ 8.11061 * (1 - 0.6 / 15.6) + 8.10119 * 0.6 / 15.6
    @test_throws "unknown reference model" reference_model(:foo, 0.0, 0.0, -1.0:0)
    # Earth flattening: velocities scaled by exp(z/R) at the flattened depths
    f = reference_model(:ak135, 0.0, 0.0, -300.0:1:0; earth_flattening=true)
    zs, cv = SeismicWavePC.spherical(300.0)
    @test f.fields.vp[1] ≈ cv * reference_model(:ak135, 0.0, 0.0, range(-zs - 1, -zs, length=2)).fields.vp[end] && zs < 300
    # a table of one's own: two rows per homogeneous layer, without Q
    t = reference_model([0 2.4 4.0 2.0; 2 2.4 4.0 2.0; 2 2.8 6.2 3.6], range(-5, 5, step=0.1), 0.0, range(-5, 0.2, step=0.1))
    @test extrema(t.fields.vs[:, :, t.z.val[1, 1, :] .<= 0]) == (2.0, 3.6) && all(==(Inf), t.fields.Qp)    # (also the air)
    @test !SeismicWavePC.has_attenuation(t) && SeismicWavePC.has_attenuation(m)
    @test t.fields.vs[1, 1, findfirst(z -> z ≈ -2.5, t.z.val[1, 1, :])] == 3.6 && t.fields.rho[1, 1, end-3] == 2400
    @test_throws "depths must increase" reference_model([1 2.4 4.0 2.0; 0 2.4 4.0 2.0], 0.0, 0.0, -1.0:0)
end

@testset "Q from the velocities" begin
    m = reference_model([0 2.4 4.0 2.0 80 40; 2 2.4 4.0 2.0 80 40; 2 2.8 6.2 3.6 80 40], range(-5, 5, step=0.1), 0.0, range(-5, 0.2, step=0.1))
    q = add_attenuation(m)                                                       # Qs = 50 vs, Qp = 2 Qs
    solid = m.fields.vs .> 0
    @test q.fields.Qs[solid] ≈ 50 .* m.fields.vs[solid] && q.fields.Qp[solid] ≈ 100 .* m.fields.vs[solid]
    @test all(==(Inf), q.fields.Qs[.!solid]) && all(==(Inf), q.fields.Qp[.!solid])            # air (and water): none
    @test extrema(q.fields.Qs[solid]) == (100.0, 180.0) && keys(q.fields) == (:rho, :vp, :vs, :Qp, :Qs)
    c = add_attenuation(m; Qs=vs -> clamp(50vs, 10, 150), Qp=Qs -> 1.5Qs)
    @test maximum(c.fields.Qs[solid]) == 150 && maximum(c.fields.Qp[solid]) == 225
    @test_throws "positive" add_attenuation(m; Qs=vs -> vs - 3)
end

@testset "resolution of the grid" begin
    m = reference_model([0 2.4 4.0 2.0; 2 2.4 4.0 2.0; 2 2.8 6.2 3.6], range(-5, 5, step=0.1), 0.0, range(-5, 0.2, step=0.1))
    p, at = points_per_wavelength(m, 2.0)
    @test p ≈ 2.0 / (2.0 * 0.1) && at.v == 2.0 && at.h ≈ 0.1                              # the slow layer sets it
    @test grid_spacing(0.5, 2.0) ≈ 0.05 && grid_spacing(m, 2.0; ppw=10) ≈ 0.1
    # water: the P velocity; a deformed mesh: the largest distance to a neighbour
    w = CartData(xyz_grid(range(0, 1, step=0.1), 0.0, range(-1, 0, step=0.05))...,
                 (; rho=fill(1000.0, 11, 1, 21), vp=fill(1.5, 11, 1, 21), vs=zeros(11, 1, 21)))
    @test points_per_wavelength(w, 1.0)[1] ≈ 15
    mesh = curvilinear_mesh(range(-2, 2, length=41), [x -> 0.3exp(-x^2)]; dz=0.05, bottom=-2)
    cm = addfield(mesh, (; rho=fill(2700.0, size(mesh)), vp=fill(5.0, size(mesh)), vs=fill(3.0, size(mesh))))
    p, at = points_per_wavelength(cm, 3.0)
    @test 0.1 <= at.h <= 0.11 && p ≈ 1 / at.h                                                 # (dx = 0.1, sheared over the hill)
    # simulate warns once per model and source band; not when resolved or with check_resolution = false
    src = ForceSource(0.0, 0.0, -2.5; fz=1e12, trise=0.2)                                   # up to 10.6 Hz: 1.9 points
    kw = (; dt=0.004, nt=5, verbose=false)
    @test_logs (:warn, r"1.9 points per wavelength.*at most 0.0376 km") simulate(m; kw..., sources=src)
    @test_logs simulate(m; kw..., sources=src, check_resolution=false)
    @test_logs simulate(m; kw..., sources=ForceSource(0.0, 0.0, -2.5; fz=1e12, trise=2.0))
end
