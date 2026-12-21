# VTI anisotropy (Thomsen parameters): the isotropic limit equals the isotropic kernels, homogeneous VTI gives the
# horizontal and vertical velocities, Born modelling is the derivative (also of epsilon, delta, gamma) and the transpose
# of the adjoint gradient (dot test, with attenuation, topography and PML).
using LinearAlgebra, Random

with(m, f) = CartData(m.x.val, m.y.val, m.z.val, merge(m.fields, f))
thomsen(m, ε, δ, γ) = with(m, (; epsilon=fill(ε, size(m)), delta=fill(δ, size(m)), gamma=fill(γ, size(m))))

@testset "VTI anisotropy" begin
    # isotropic limit: ε = δ = γ = 0 through the VTI kernels
    for (mode, wave) in ((:psv, :psv), (:sh, :sh), (:p3d, :psv))
        m = test_model(mode; step=true)
        kw = (; dt=DT, nt=200, sources=test_source(), stations=test_stations(mode), wave, T=Float64, verbose=false)
        @test simulate(thomsen(m, 0, 0, 0); kw...).v ≈ simulate(m; kw...).v rtol = 1e-12
    end

    # homogeneous VTI: the ratio of the arrival times along x and z is that of the vertical and horizontal velocities
    x, z = range(-6, 6, length=241), range(-12, 0, length=241)
    X, Y, Z = xyz_grid(x, 0, z)
    ε, γ = 0.2, 0.15
    m = CartData(X, Y, Z, (; rho=fill(2500.0, size(X)), vp=fill(3.0, size(X)), vs=fill(1.7, size(X)),
                           epsilon=fill(ε, size(X)), delta=fill(0.1, size(X)), gamma=fill(γ, size(X))))
    st = [Station("x", 4.0, 0.0, -6.0), Station("z", 0.0, 0.0, -2.0)]
    kw = (; dt=0.004, nt=700, stations=st, T=Float64, verbose=false)
    pick(r, c, n) = (v = r.v[:, c, n]; r.t[findfirst(abs.(v) .> 0.02maximum(abs, v))])
    p = simulate(m; kw..., sources=ForceSource(0.0, 0.0, -6.0; fx=1e12, fz=1e12, trise=0.15))
    @test pick(p, 1, 1) / pick(p, 2, 2) ≈ 1 / sqrt(1 + 2ε) rtol = 0.01
    s = simulate(m; kw..., wave=:sh, sources=ForceSource(0.0, 0.0, -6.0; fy=1e12, trise=0.15))
    @test pick(s, 1, 1) / pick(s, 1, 2) ≈ 1 / sqrt(1 + 2γ) rtol = 0.01
    @test_throws "isotropic" simulate(m; kw..., sources=PlaneWave(:p; depth=8.0, length=1.0))

    # Born modelling (all fields) against central differences, and the dot test with the adjoint gradient
    for (mode, wave, nt) in ((:psv, :psv, 300), (:sh, :sh, 300), (:p3d, :psv, 120))
        m = thomsen(test_model(mode; step=true), 0.15, 0.05, 0.1)
        X, Y, Z = m.x.val, m.y.val, m.z.val
        b(x0, z0, w) = @. exp(-((X - x0)^2 + Y^2 + (Z - z0)^2) / w^2) * (m.fields.vp > 0)
        δm = CartData(X, Y, Z, (; rho=100 .* b(0.3, -1.0, 0.4), vp=0.2 .* b(-0.5, -1.6, 0.5), vs=0.1 .* b(0.8, -0.8, 0.4),
                                epsilon=0.1 .* b(0.0, -1.2, 0.5), delta=0.05 .* b(0.4, -1.4, 0.5), gamma=0.1 .* b(-0.3, -1.0, 0.5),
                                Qp=5 .* b(0.0, -1.2, 0.5), Qs=4 .* b(0.0, -1.2, 0.5)))
        kw = (; dt=DT, nt, sources=test_source(), stations=test_stations(mode), wave, T=Float64, verbose=false)
        d0, δd = born(m, δm; kw...)
        shifted(h) = CartData(X, Y, Z, map(k -> m.fields[k] .+ h .* δm.fields[k], NamedTuple{keys(m.fields)}(keys(m.fields))))
        err(h) = norm(δd.v .- (simulate(shifted(h); kw...).v .- simulate(shifted(-h); kw...).v) ./ 2h) / norm(δd.v)
        @test err(1e-3) < 1e-6
        r = randn(MersenneTwister(1), size(d0.v))
        g = misfit_gradient(m, d0; Base.structdiff(kw, NamedTuple{(:stations, :verbose)})..., misfit=(syn, obs, t) -> (sum(r .* syn), r))[2]
        @test keys(g.fields) == (:rho, :vp, :vs, :epsilon, :delta, :gamma, :Qp, :Qs)
        @test dot(δd.v, r) ≈ sum(dot(g.fields[k], δm.fields[k]) for k in keys(δm.fields)) rtol = 1e-10
    end
    iso = test_model(:psv)
    @test_throws "give the model" born(iso, CartData(iso.x.val, iso.y.val, iso.z.val, (; epsilon=zero(iso.fields.vp))); dt=DT, nt=10,
                                       sources=test_source(), stations=test_stations(:psv))
end

# General elastic tensor (fields c11 … c66 [GPa], curvilinear grids): the helpers; a tensor built from a TTI medium gives the
# TTI run, an isotropic tensor the isotropic run (both solvers, P-SV, SH, 3D); a triclinic tensor keeps the energy form of
# the staggered scheme and has the plane waves of the Christoffel equation; the errors.
@testset "general elastic tensor" begin
    SW = SeismicWavePC
    full(c) = [c[Symbol(:c, minmax(a, b)...)] for a in 1:6, b in 1:6]
    # helpers: thomsen_cij is tti_voigt with z up, in GPa; isotropic values; rotate_cij; cij_rate against a dense product
    tc = thomsen_cij(2600.0, 5.0, 2.9; epsilon=0.2, delta=0.1, gamma=0.15, tilt=30.0, azimuth=40.0)
    @test keys(tc) == SW.CIJ && full(tc) == SW.flip_z(SW.tti_voigt(2600.0, 5000.0, 2900.0, 0.2, 0.1, 0.15, deg2rad(30.0), deg2rad(40.0))) ./ 1e9
    iso = full(thomsen_cij(2.6, 5.0, 2.9; density_unit=:g_cm3))
    λ, μ = 2.6 * 25 - 2 * 2.6 * 2.9^2, 2.6 * 2.9^2
    @test iso ≈ [λ .* (a <= 3 && b <= 3) + μ * ((a == b) * (1 + (a <= 3))) for a in 1:6, b in 1:6] rtol = 1e-14
    @test thomsen_cij([2600.0, 2700.0], 5.0, [2.9, 3.0]).c44 ≈ [2.6 * 2.9^2, 2.7 * 3.0^2] rtol = 1e-14
    A = randn(Xoshiro(1), 6, 6)
    A = A + A'
    @test rotate_cij(A, Matrix(1.0I, 3, 3)) ≈ A rtol = 1e-14
    π6, s6 = (2, 1, 3, 5, 4, 6), (1, 1, 1, 1, -1, -1)                  # (90° about z: crystal x → model y, y → -x)
    @test rotate_cij(A, [0.0 -1 0; 1 0 0; 0 0 1]) ≈ [s6[a] * s6[b] * A[π6[a], π6[b]] for a in 1:6, b in 1:6] rtol = 1e-14
    vti = full(thomsen_cij(2600.0, 5.0, 2.9; epsilon=0.2, delta=0.1, gamma=0.15))
    @test rotate_cij(vti, 30.0, 40.0) ≈ full(tc) rtol = 1e-13
    for v in ((6, 4), (1, 3, 5), 1:6)
        e = Tuple(randn(Xoshiro(2), length(v)))
        @test collect(SW.cij_rate(map(k -> [A[SW.cij_pair(k)...]], SW.cij_names(v)), 1, e)) ≈ A[collect(v), collect(v)] * collect(e) rtol = 1e-14
    end

    # Cij from a TTI medium = the TTI run, an isotropic tensor = the isotropic run (to rounding): topography, an interface,
    # Thomsen parameters that jump there and a smoothly varying tilt (zero at the absorbing sides and bottom: the impedance
    # terms of TTI take the speeds of the axis frame)
    hill, moho = x -> 1.0 * exp(-x^2 / 10), x -> -4.0 + 0.5 * sin(2π * x / 10)
    function smooth(mesh)                    # (2D: Y = 0; the azimuth is dropped)
        X, Y, Z = mesh.x.val, mesh.y.val, mesh.z.val
        low = Z .< moho.(X) .- 1e-9
        o = ones(size(Z))
        iso = (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2))
        th = (; epsilon=ifelse.(low, 0.1, 0.2), delta=0.05 .* o, gamma=ifelse.(low, 0.08, 0.15),
              tilt=@.(35 * max(0, 1 - (X^2 + Y^2 + (Z + 4)^2) / 25)), azimuth=@.(40 + 10 * X))
        return iso, th
    end
    cijof(iso, th) = merge((; rho=iso.rho), thomsen_cij(iso.rho, iso.vp, iso.vs; th...))
    rel(a, b) = maximum(abs, a .- b) / maximum(abs, b)
    "The relative differences Cij - TTI and isotropic Cij - isotropic (the time step of the TTI and the isotropic run)."
    function compare(mesh, lay, srcs, sts; kw...)
        iso, th0 = lay(mesh)
        th = size(mesh.z.val, 2) == 1 ? Base.structdiff(th0, NamedTuple{(:azimuth,)}) : th0
        run(f; o...) = simulate(addfield(mesh, f); grid=:curvilinear, T=Float64, verbose=false, sources=srcs, stations=sts, kw..., o...)
        rt, ri = run(merge(iso, th)), run(iso)
        return rel(run(cijof(iso, th); dt=rt.t[2] - rt.t[1]).v, rt.v), rel(run(cijof(iso, (;)); dt=ri.t[2] - ri.t[1]).v, ri.v)
    end
    m2 = curvilinear_mesh(range(-10, 10, length=81), [hill, moho]; dz=0.25, bottom=-12)
    st2 = [Station("a", 3.0, 0.0, 0.0; surface=true), Station("b", -2.0, 0.0, -6.0)]
    mt2 = MomentTensorSource(1.0, 0.0, -3.0, 1e15, (1.0, 0.8, 0.5, 0.3, 0.3, 0.2); trise=0.8)
    fy2 = ForceSource(1.0, 0.0, -3.0; fy=1e15, trise=0.8)
    for (wave, src, ab) in ((:psv, mt2, :impedance), (:sh, fy2, :impedance), (:psv, mt2, :pml))
        e = compare(m2, smooth, src, st2; wave, absorber=ab, tmax=4.0)
        println("collocated 2D $wave $ab: Cij - TTI ", e[1], ", isotropic Cij - isotropic ", e[2])
        @test all(<(1e-9), e)
    end

    # 3D (collocated)
    hill3, moho3 = (x, y) -> 0.8 * exp(-(x^2 + (y - 0.5)^2) / 8), (x, y) -> -4.0 + 0.5 * sin(2π * x / 10) * cos(2π * y / 12)
    function smooth3(mesh)
        X, Y, Z = mesh.x.val, mesh.y.val, mesh.z.val
        iso, th = smooth(mesh)
        low = Z .< moho3.(X, Y) .- 1e-9
        return merge(iso, (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2))),
               merge(th, (; epsilon=ifelse.(low, 0.1, 0.2), gamma=ifelse.(low, 0.08, 0.15)))
    end
    m3 = curvilinear_mesh(range(-6, 6, length=25), range(-5, 5, length=21), [hill3, moho3]; dz=0.5, bottom=-10)
    st3 = [Station("a", 2.0, 1.0, 0.0; surface=true), Station("b", -1.0, 0.0, -6.0)]
    mt3 = MomentTensorSource(0.5, 0.5, -3.0, 1e15, (1.0, 0.8, 0.5, 0.3, 0.3, 0.2); trise=0.8)
    e = compare(m3, smooth3, mt3, st3; tmax=3.0)
    println("collocated 3D: Cij - TTI ", e[1], ", isotropic Cij - isotropic ", e[2])
    @test all(<(1e-9), e)

    # staggered: the TTI medium piecewise homogeneous (in TTI the cells average the moduli and the angle, in the general path
    # the tensor) and no absorber (the impedance terms of TTI take the speeds of the axis frame)
    function layered(lay)
        return function (mesh)
            iso, th = lay(mesh)
            low = iso.rho .> 2700
            return iso, merge(th, (; tilt=ifelse.(low, -15.0, 25.0), azimuth=ifelse.(low, 60.0, 30.0)))
        end
    end
    ms2 = curvilinear_mesh(range(-10, 10, length=81), [hill, moho]; dz=0.25, bottom=-12, sbp=:staggered)
    for (wave, src) in ((:psv, mt2), (:sh, fy2))
        e = compare(ms2, layered(smooth), src, st2; wave, sbp=:staggered, absorber=:none, tmax=4.0)
        println("staggered 2D $wave: Cij - TTI ", e[1], ", isotropic Cij - isotropic ", e[2])
        @test all(<(1e-9), e)
    end

    # errors
    o2 = ones(size(m2.z.val))
    iso2, th2 = smooth(m2)
    cm = addfield(m2, cijof(iso2, Base.structdiff(th2, NamedTuple{(:azimuth,)})))
    ek = (; grid=:curvilinear, tmax=0.1, sources=mt2, verbose=false)
    with2(f) = CartData(cm.x.val, cm.y.val, cm.z.val, merge(cm.fields, f))
    @test_throws "cannot be combined with epsilon" simulate(with2((; gamma=0.1 .* o2)); ek...)
    @test_throws "replace vp and vs" simulate(with2((; vp=iso2.vp)); ek...)
    @test_throws "upper triangle" simulate(with2((; c31=o2)); ek...)
    @test_throws "no Qp, Qs" simulate(with2((; Qp=100 .* o2)); ek...)
    @test_throws "symmetry plane" simulate(with2((; c16=o2)); ek...)
    @test_throws "symmetry plane" simulate(with2((; c16=o2)); ek..., sbp=:staggered)
    @test_throws "not positive definite" simulate(with2((; c55=0 .* o2)); ek...)
    @test_throws "not positive definite" simulate(with2((; c46=10 .* cm.fields.c44)); ek..., wave=:sh, sources=fy2)
    @test_throws "are in GPa" simulate(with2(map(A -> 1e9 .* A, Base.structdiff(cm.fields, NamedTuple{(:rho, :Z)}))); ek...)
    @test_throws "no TeleseismicWave" simulate(cm; ek..., sources=TeleseismicWave(:p; angle=20.0, box=(-4.0, 4.0, -8.0), trise=1.0))
    @test_throws "needs grid = :curvilinear" simulate(cm; ek..., grid=:staggered, dt=0.01, nt=1)
    @test_throws "no misfit gradients" misfit_gradient(cm, simulate(cm; ek..., stations=st2); grid=:curvilinear, tmax=0.1, sources=mt2)
    @test_throws "no Born" born(cm, cm; grid=:curvilinear, tmax=0.1, sources=mt2, stations=st2)
    X1, Z1 = m2.x.val[:, 1, 1], m2.z.val
    dm(; kw...) = DistributedModel((ix, iy) -> merge(map(A -> A[ix, iy, :], cm.fields), (; Z=Z1[ix, iy, :])), X1, [0.0], size(cm)[3]; kw...)
    @test_throws "no Qp, Qs" simulate(dm(; anisotropy=true); ek..., grid=:auto)
    @test_throws "anisotropy = true" simulate(dm(; attenuation=false); ek..., grid=:auto)
    @test simulate(dm(; attenuation=false, anisotropy=true); ek..., grid=:auto, stations=st2, dt=0.01).v == simulate(cm; ek..., stations=st2, dt=0.01).v
    flat = CartData(xyz_grid(range(-10, 10, length=51), 0, range(-10, 0, length=26))..., (; rho=fill(2600.0, 51, 1, 26), c11=fill(70.0, 51, 1, 26)))
    @test_throws "needs grid = :curvilinear" simulate(flat; dt=0.001, nt=1, sources=mt2, verbose=false)
    fax = (x=range(-10, 10, length=51), y=[0.0], z=range(-10, 0, length=26))
    @test_throws "curvilinear DistributedModel" simulate(DistributedModel((ix, iy) -> map(A -> A[ix, iy, :], flat.fields), fax.x, fax.y, fax.z; anisotropy=true);
                                                          dt=0.001, nt=1, sources=mt2, verbose=false)
end
