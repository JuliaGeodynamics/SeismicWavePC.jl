# Purely acoustic solver (wave = :acoustic) on all three grids: equal to the elastic solver with vs = 0 (2D), against the
# exact solution of a half-space (3D), and the errors for what it does not support.
using SeismicWavePC, GeophysicalModelGenerator, Test, Random

"The fields `rho`, `vp` of `m`, with `vs = 0` and no Q: the same medium for the elastic solver (fluid)."
fluid(m) = CartData(m.x.val, m.y.val, m.z.val, (; rho=m.fields.rho, vp=m.fields.vp, vs=zero(m.fields.vp)))

"The curvilinear test model (a hill, a curved interface: two blocks) as a fluid, on a mesh for `sbp`."
function cv_fluid(sbp)
    topo, moho = x -> 1.2 * exp(-x^2 / 12), x -> -4.0 + 0.6 * sin(2π * x / 10)
    m = curvilinear_mesh(range(-10, 10, length=81), [topo, moho]; dz=0.25, bottom=-14, sbp)
    low = m.z.val .< moho.(m.x.val)
    return addfield(m, (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=zero(m.z.val)))
end
"Acoustic and elastic (vs = 0) runs on the curvilinear fluid test model, with the time step of the acoustic one."
function cv_pair(sbp; absorber=:impedance, tmax=5.0)
    m = cv_fluid(sbp)
    kw = (; grid=:curvilinear, sbp, sources=ExplosionSource(1.0, 0.0, -3.0; M0=1e15, trise=0.8), stations=curvilinear_test_stations(2),
          absorber, T=Float64, verbose=false)
    a = simulate(m; kw..., wave=:acoustic, tmax)
    e = simulate(m; kw..., dt=a.t[2] - a.t[1], nt=length(a.t))
    return a, e
end

# 3D: a homogeneous fluid half-space (free surface z = 0), an explosion below it; exact pressure from the direct wave and the
# image source, p = M0 [ṁ(t - r/c)/r - ṁ(t - r'/c)/r'] / (4π c²) (ṁ: the time derivative of the moment rate)
const HS_VP, HS_RHO = 2.0, 2000.0
const HS_SRC = ExplosionSource(0.05, 0.05, -1.0; M0=1e15, trise=1.0)
const HS_ST = [Station("a", 1.05, 0.55, -0.5), Station("b", -0.75, 0.85, -1.2), Station("c", 0.45, -1.05, -0.7)]
const HS_TMAX = 2.3
function halfspace_pressure(t, st; s=HS_SRC, c=1e3HS_VP)
    r, ri = 1e3hypot(st.x - s.x, st.y - s.y, st.z - s.z), 1e3hypot(st.x - s.x, st.y - s.y, st.z + s.z)
    ṁ(τ) = (h = 1e-5; (moment_rate(:kupper, τ + h, s.t0, s.trise) - moment_rate(:kupper, τ - h, s.t0, s.trise)) / 2h)
    return s.M0 * (ṁ(t - r / c) / r - ṁ(t - ri / c) / ri) / (4π * c^2)
end
"The half-space on a flat curvilinear mesh for `sbp` (`n` nodes in x and y, spacing `dz` in depth)."
function hs_mesh(sbp, n, dz)
    m = curvilinear_mesh(range(-3, 3, length=n), range(-3, 3, length=n), [(x, y) -> 0.0]; dz, bottom=-4, sbp)
    return addfield(m, (; rho=fill(HS_RHO, size(m.z.val)), vp=fill(HS_VP, size(m.z.val))))
end
"Largest relative L2 error of the pressure at the stations of `r` (the 3D half-space)."
function halfspace_error(r)
    return maximum(eachindex(HS_ST)) do n
        ex = halfspace_pressure.(r.t, Ref(HS_ST[n]))
        sqrt(sum(abs2, r.stress[:, 1, n] .- ex) / sum(abs2, ex))
    end
end

@testset verbose = true "acoustic" begin
    @testset "errors" begin
        m = test_model(:psv)
        kw = (; wave=:acoustic, dt=DT, nt=10, verbose=false)
        @test_throws "isotropic part" simulate(m; kw..., sources=test_source())
        @test_throws "no S waves" simulate(m; kw..., sources=PlaneWave(:s; depth=2.5, length=1.0))
        @test_throws "finite Qp" simulate(m; kw..., sources=ExplosionSource(0.0, 0.0, -1.0; M0=1e12))
        f = fluid(m)
        src = ExplosionSource(0.0, 0.0, -1.0; M0=1e12)
        @test_throws "interpolation" simulate(f; kw..., sources=src, interpolation=:sinc)
        @test_throws "no general elastic tensor" simulate(CartData(f.x.val, f.y.val, f.z.val, merge(f.fields, (; c11=f.fields.vp))); kw..., sources=src)
        @test_throws "δm may have the fields rho and vp" born(f, f; kw..., sources=src)
        @test_throws "derivatives" simulate(f; kw..., sources=src, derivatives=true)
        @test_throws "periodic" simulate(f; kw..., sources=src, periodic=(true, false))
        st = test_stations(:psv)
        @test simulate(f; kw..., sources=src, stations=st, periodic=(false, false)).v == simulate(f; kw..., sources=src, stations=st).v
    end

    # acoustic = elastic with vs = 0, to rounding: pressure = -σxx, volumetric strain = εxx + εzz
    function compare(a, e; rtol=1e-8)
        @test a.tensor_components == (:p,)
        @test isapprox(a.v, e.v; rtol)
        @test isapprox(a.u, e.u; rtol)
        @test isapprox(a.stress[:, 1, :], -e.stress[:, 1, :]; rtol)
        @test isapprox(a.strain[:, 1, :], e.strain[:, 1, :] .+ e.strain[:, 2, :]; rtol)
        # stable: finite, and late in the run smaller than the peak
        n = size(a.v, 1)
        late = maximum(abs, a.v[n-n÷5:end, :, :]) / maximum(abs, a.v)
        @test isfinite(late) && late < 0.3
        return late
    end

    @testset "staggered Cartesian 2D = elastic fluid" begin
        m = fluid(test_model(:psv; step=true, stretched=true))
        st = [test_stations(:psv); Station("S", 1.6, 0.0, 0.0; surface=true)]
        srcs = [ExplosionSource(-0.3, 0.0, -1.0; M0=1e12, trise=0.3), ForceSource(0.4, 0.0, -1.2; fz=1e9, trise=0.3)]
        kw = (; dt=DT, nt=NT, sources=srcs, stations=st, T=Float64, verbose=false)
        for absorber in (:pml, :mpml, :cerjan)
            a, e = simulate(m; kw..., wave=:acoustic, absorber), simulate(m; kw..., absorber)
            late = compare(a, e)
            println("Cartesian 2D, $absorber: max relative v error ", maximum(abs, a.v .- e.v) / maximum(abs, e.v), ", late/peak ", late)
        end
    end

    @testset "plane wave (staggered Cartesian) = elastic fluid" begin
        m = test_model(:psv)
        f = CartData(m.x.val, m.y.val, m.z.val, Base.structdiff(merge(m.fields, (; vs=zero(m.fields.vs))), NamedTuple{(:Qp, :Qs)}))
        kw = (; dt=DT, nt=NT, sources=PlaneWave(:p; depth=2.5, length=1.0, dip=20.0), stations=test_stations(:psv), T=Float64, verbose=false)
        a, e = simulate(f; kw..., wave=:acoustic), simulate(f; kw...)
        compare(a, e)
        println("plane wave: max relative v error ", maximum(abs, a.v .- e.v) / maximum(abs, e.v))
    end

    # teleseismic P wave (no elastic reference: the elastic injection needs a solid background): a fluid half-space, whose
    # free surface doubles the vertical velocity (pressure reflection -1), and a two-layer fluid; outside the box only leakage
    @testset "teleseismic wave (staggered Cartesian)" begin
        λ, p = 2000.0 * 4.0e6, sind(30) / 2000.0
        amp, _ = SeismicWavePC.layer_amplitudes(SeismicWavePC.Layers([0.0], [2000.0], [λ], [0.0]), p, :p, 2π, Val(:ac))
        @test amp[1][1] ≈ -1                                # (P↓ = -P↑ at a free surface)
        dx = 0.1
        x = range(dx / 2, step=dx, length=240); z = range(-12 + dx / 2, step=dx, length=122)
        X, Y, Z = xyz_grid(x, 0, z); air = Z .> 0
        st = [[Station("S$i", xs, 0.0, 0.0; surface=true) for (i, xs) in enumerate(7.0:2.0:17.0)]; Station("O", 3.0, 0.0, 0.0; surface=true);
              Station("D", 2.0, 0.0, -6.0)]
        w = TeleseismicWave(:p; angle=30.0, box=(4.0, 20.0, -8.0), trise=1.0, t0=0.3)
        kw = (; wave=:acoustic, dt=0.005, nt=900, sources=w, stations=st, verbose=false)
        hs = CartData(X, Y, Z, (; rho=ifelse.(air, 1.0, 2000.0), vp=ifelse.(air, 0.0, 4.0)))
        r = simulate(hs; kw...)
        peak = w.amplitude * maximum(t -> moment_rate(:kupper, t, 0.0, 1.0), range(0, 1, 1001))
        az = vec(maximum(abs, r.v[:, 2, 1:6]; dims=1))
        println("teleseismic (Cartesian), half-space: vz / (2 cos 30° v_inc) ", extrema(az ./ (2cosd(30) * peak)),
                ", vx / vz ", maximum(abs, r.v[:, 1, 1:6]) / maximum(az), ", outside ", maximum(abs, r.v[:, :, 7:8]) / maximum(az))
        @test all(q -> isapprox(q, 2cosd(30) * peak; rtol=1e-2), az)
        @test maximum(abs, r.v[:, 1, 1:6]) < 0.05 * maximum(az)
        @test maximum(abs, r.v[:, :, 7:8]) < 2e-3 * maximum(az)                      # outside the box: only leakage
        two = CartData(X, Y, Z, (; rho=ifelse.(air, 1.0, ifelse.(Z .> -3, 1500.0, 2000.0)), vp=ifelse.(air, 0.0, ifelse.(Z .> -3, 2.5, 4.0))))
        r2 = simulate(two; kw...)
        leak = maximum(abs, r2.v[:, :, 7:8]) / maximum(abs, r2.v[:, :, 1:6])
        println("teleseismic (Cartesian), two layers: outside the box ", leak)
        @test leak < 2e-3
        @test_throws "no S waves" simulate(hs; kw..., sources=TeleseismicWave(:sv; angle=30.0, box=(4.0, 20.0, -8.0), trise=1.0))
    end

    # teleseismic P wave on the curvilinear grids: a fluid layer over a fluid half-space; at a station in the box the incoming
    # field of the layered background (with the reflections at the free surface and the interface), outside only leakage
    @testset "teleseismic wave (curvilinear)" begin
        SW = SeismicWavePC
        Lf = SW.Layers([0.0, 3000.0], [2400.0, 2800.0], [2400 * 4000.0^2, 2800 * 6000.0^2], [0.0, 0.0])
        sts = [Station("in", 2.0, 0.0, 0.0; surface=true), Station("out", 14.0, 0.0, 0.0; surface=true)]
        w = TeleseismicWave(:p; angle=20.0, box=(-8.0, 8.0, -12.0), backazimuth=270.0, t0=1.0, trise=2.0)
        p = sind(20.0) / 6000.0
        ηs = [real(SW.vslow(v, p)) for v in (4000.0, 6000.0)]
        tshift = w.t0 - p * (-8000.0) - SW.vertical_delay(Lf, ηs, 12000.0)
        tab = SW.teleseismic_tables_cv(w, Val(:ac), SW.rotation(Val(:ac), (1.0, 0.0), (0.0, 1.0)), p, Lf, [0.0], (:Vx, :Vz), -5.0, 14.0, 1e-3,
                                       :kupper, Float64)
        exact(A, x, t) = (f = (t - tshift - p * 1e3x + 5.0) / 1e-3; j = floor(Int, f); a = f - j; (1 - a) * A[j+1, 1] + a * A[j+2, 1])
        # (the absorbers and tolerances of the elastic tests: vx, vz at "in" / the peak, outside / peak. At the free surface of a
        # fluid vx of a plane wave is zero: the pressure and its horizontal gradient vanish there)
        for (sbp, absorber, tol) in ((:collocated, :pml, (0.005, 0.005, 1e-3)), (:staggered, :cerjan, (0.013, 0.004, 6e-4)))
            mesh = curvilinear_mesh(range(-20, 20, length=201), [x -> 0.0, x -> -3.0]; dz=0.2, bottom=-25, sbp)
            low = mesh.z.val .< -3.0 - 1e-9
            m = addfield(mesh, (; rho=ifelse.(low, 2800.0, 2400.0), vp=ifelse.(low, 6.0, 4.0)))
            r = simulate(m; wave=:acoustic, grid=:curvilinear, sbp, tmax=9.0, sources=w, stations=sts, T=Float64, absorber, verbose=false)
            ex = hcat([exact(tab.Vx, 2.0, t) for t in r.t], [-exact(tab.Vz, 2.0, t) for t in r.t])       # (z up)
            err = (ntuple(c -> maximum(abs, r.v[:, c, 1] .- ex[:, c]) / maximum(abs, ex), 2)..., maximum(abs, r.v[:, :, 2]) / maximum(abs, r.v[:, :, 1]))
            println("teleseismic ($sbp SBP 2D): errors of vx, vz in the box, outside ", err)
            @test all(err .< tol)
        end
        # 3D: P from the backazimuth 240°, all components in the box against the incoming field, outside only leakage
        w3 = TeleseismicWave(:p; angle=20.0, box=(-5.0, 5.0, -5.0, 5.0, -9.0), backazimuth=240.0, t0=1.0, trise=3.0)
        e3 = (-sind(240.0), -cosd(240.0))
        pv = p .* e3
        tshift3 = w3.t0 - sum(pv .* (pv[1] >= 0 ? -5000.0 : 5000.0, pv[2] >= 0 ? -5000.0 : 5000.0)) - SW.vertical_delay(Lf, ηs, 9000.0)
        tab3 = SW.teleseismic_tables_cv(w3, Val(:ac), SW.rotation(Val(:ac), e3, (-e3[2], e3[1])), p, Lf, [0.0], (:Vx, :Vy, :Vz), -5.0, 25.0, 1e-3,
                                        :kupper, Float64)
        ex3(A, t) = (f = (t - tshift3 - pv[1] * 2000.0 - pv[2] * 1500.0 + 5.0) / 1e-3; j = floor(Int, f); a = f - j; (1 - a) * A[j+1, 1] + a * A[j+2, 1])
        # (the tolerances of the elastic tests: vx, vy, vz at "in" / the peak, outside / peak)
        for (sbp, tol) in ((:collocated, (2e-3, 2e-3, 2e-3, 1e-3)), (:staggered, (0.008, 0.006, 0.009, 3.5e-3)))
            mesh = curvilinear_mesh(range(-10, 10, length=41), range(-10, 10, length=41), [(x, y) -> 0.0, (x, y) -> -3.0]; dz=0.5, bottom=-16, sbp)
            low = mesh.z.val .< -3.0 - 1e-9
            m = addfield(mesh, (; rho=ifelse.(low, 2800.0, 2400.0), vp=ifelse.(low, 6.0, 4.0)))
            r = simulate(m; wave=:acoustic, grid=:curvilinear, sbp, tmax=10.0, sources=w3, T=Float64, verbose=false, check_resolution=false,
                         stations=[Station("in", 2.0, 1.5, 0.0; surface=true), Station("out", 7.5, -2.0, 0.0; surface=true)])
            ex = hcat([ex3(tab3.Vx, t) for t in r.t], [ex3(tab3.Vy, t) for t in r.t], [-ex3(tab3.Vz, t) for t in r.t])
            err = (ntuple(c -> maximum(abs, r.v[:, c, 1] .- ex[:, c]) / maximum(abs, ex), 3)..., maximum(abs, r.v[:, :, 2]) / maximum(abs, r.v[:, :, 1]))
            println("teleseismic ($sbp SBP 3D): errors of vx, vy, vz in the box, outside ", err)
            @test all(err .< tol)
        end
    end

    @testset "staggered SBP 2D = elastic fluid" begin
        for absorber in (:impedance, :cerjan, :pml, :mpml)
            a, e = cv_pair(:staggered; absorber)
            late = compare(a, e)
            println("staggered SBP 2D, $absorber: max relative v error ", maximum(abs, a.v .- e.v) / maximum(abs, e.v), ", late/peak ", late)
        end
    end

    @testset "collocated SBP 2D = elastic fluid" begin
        for absorber in (:impedance, :cerjan, :pml, :mpml)
            a, e = cv_pair(:collocated; absorber)
            late = compare(a, e)
            println("collocated SBP 2D, $absorber: max relative v error ", maximum(abs, a.v .- e.v) / maximum(abs, e.v), ", late/peak ", late)
        end
    end

    @testset "reciprocal Green's functions" begin
        m = fluid(test_model(:psv))
        p, rcv = (0.5, 0.0, -1.5), (-1.2, 0.0, -0.3)
        src = ExplosionSource(p...; M0=1e13, trise=0.3)
        kw = (; wave=:acoustic, dt=DT, nt=NT, verbose=false)
        forward = simulate(m; kw..., sources=src, stations=[Station("R", rcv...)])
        g = reciprocal_green(m, rcv, [Station("P", p...)]; kw..., component=:z, trise=0.3, displacement=true)
        @test g.components == (:p, :fx, :fz)
        v = seismogram(g, 1, src)                                     # reciprocity
        @test_throws "isotropic" seismogram(g, 1, DoubleCoupleSource(p...; Mw=3.0, strike=30, dip=60, rake=70, trise=0.3))
        err = maximum(abs, v .- forward.v[:, 2, 1]) / maximum(abs, forward.v[:, 2, 1])
        println("acoustic reciprocity: relative error ", err)
        @test err < 0.06                                    # (the tolerance of the elastic test)
        @test basename(write_sac(g, mktempdir(); station="R")[1]) == "swpc__00000001__R__z__mp__.sac"
    end

    @testset "staggered Cartesian 3D: half-space" begin
        dx = 0.1
        x = (-29.5:29.5) .* dx                              # cell centres; the top air row at z = 0: the free surface
        z = (-39:1) .* dx
        X, Y, Z = xyz_grid(x, x, z)
        air = Z .> -dx / 2
        m = CartData(X, Y, Z, (; rho=fill(HS_RHO, size(X)), vp=ifelse.(air, 0.0, HS_VP)))
        dt = 0.01
        r = simulate(m; wave=:acoustic, dt, nt=round(Int, HS_TMAX / dt), sources=HS_SRC, stations=HS_ST, na=10, verbose=false)
        @test r.components == (:x, :y, :z) && r.tensor_components == (:p,) && size(r.stress, 2) == 1
        err = halfspace_error(r)
        println("Cartesian 3D half-space: relative L2 error of the pressure ", err)
        @test err < 0.04                                    # (measured: 0.021)
    end

    @testset "staggered SBP 3D: half-space" begin
        r = simulate(hs_mesh(:staggered, 61, 0.1); wave=:acoustic, grid=:curvilinear, sbp=:staggered, tmax=HS_TMAX, sources=HS_SRC,
                     stations=HS_ST, verbose=false)
        @test r.components == (:x, :y, :z) && r.tensor_components == (:p,) && size(r.stress, 2) == 1
        err = halfspace_error(r)
        println("staggered SBP 3D half-space: relative L2 error of the pressure ", err)
        @test err < 0.05                                    # (measured: 0.028)
    end

    @testset "collocated SBP 3D: half-space" begin
        r = simulate(hs_mesh(:collocated, 61, 0.1); wave=:acoustic, grid=:curvilinear, tmax=HS_TMAX, sources=HS_SRC, stations=HS_ST, verbose=false)
        @test r.components == (:x, :y, :z) && r.tensor_components == (:p,) && size(r.stress, 2) == 1
        err = halfspace_error(r)
        println("collocated SBP 3D half-space: relative L2 error of the pressure ", err)
        @test err < 0.06                                    # (measured: 0.045; 0.011 with 81 nodes and dz = 0.075)
    end

    # Born modelling (δm: rho, vp) = the central difference of `simulate` (the tolerance of the elastic tests), per solver
    @testset "Born modelling" begin
        bump(m, c, s) = (X = m.x.val; Z = m.z.val; @. exp(-((X - c[1])^2 + (Z - c[2])^2) / s) * (m.fields.vp > 0))
        shifted(m, δ, h) = CartData(m.x.val, m.y.val, m.z.val, merge(m.fields, map((a, b) -> a .+ h .* b, (; rho=m.fields.rho, vp=m.fields.vp), δ)))
        mc = fluid(test_model(:psv; step=true))
        cases = ((:cartesian, mc, (; rho=200 .* bump(mc, (0.3, -1.0), 0.16), vp=0.3 .* bump(mc, (-0.5, -1.6), 0.25)),
                  (; sources=ExplosionSource(-0.3, 0.0, -1.0; M0=1e12, trise=0.3), stations=test_stations(:psv), dt=DT, nt=400)),
                 map((:collocated, :staggered)) do sbp
                     m = cv_fluid(sbp)
                     (sbp, m, (; rho=50 .* bump(m, (0.5, -2), 4), vp=0.1 .* bump(m, (-2, -4), 3)),
                      (; grid=:curvilinear, sbp, sources=ExplosionSource(1.0, 0.0, -3.0; M0=1e15, trise=0.8), stations=curvilinear_test_stations(2),
                       tmax=3.0))
                 end...)
        for (name, m, δ, kw0) in cases
            r0 = simulate(m; kw0..., wave=:acoustic, T=Float64, verbose=false)
            kw = (; Base.structdiff(kw0, NamedTuple{(:tmax,)})..., wave=:acoustic, T=Float64, dt=r0.t[2] - r0.t[1], nt=length(r0.t))
            b0, δd = born(m, CartData(m.x.val, m.y.val, m.z.val, δ); kw...)
            @test b0.v == r0.v && δd.tensor_components == (:p,)
            ε = 1e-3
            P, M = simulate(shifted(m, δ, ε); kw..., verbose=false), simulate(shifted(m, δ, -ε); kw..., verbose=false)
            ev = maximum(abs, δd.v .- (P.v .- M.v) ./ 2ε) / maximum(abs, δd.v)
            ep = maximum(abs, δd.stress .- (P.stress .- M.stress) ./ 2ε) / maximum(abs, δd.stress)
            println("Born ($name): relative error against the central difference, v ", ev, ", pressure ", ep)
            @test ev < 1e-6 && ep < 1e-6
        end
    end

    # misfit gradients (rho, vp): central differences of the misfit, the elastic gradient of the vs = 0 model, the dot test
    # against Born (⟨J δm, r⟩ = ⟨δm, Jᵀ r⟩), the source gradients
    perturbed(m, field, I, d) = CartData(m.x.val, m.y.val, m.z.val, merge(m.fields, NamedTuple{(field,)}(((A = copy(m.fields[field]); A[I] += d; A),))))
    slower(m) = CartData(m.x.val, m.y.val, m.z.val, merge(m.fields, (; vp=m.fields.vp .* 0.97)))
    function dot_test(m, δ, kw)
        d0, δd = born(m, CartData(m.x.val, m.y.val, m.z.val, δ); kw...)
        r = randn(Random.MersenneTwister(1), size(d0.v))
        g = misfit_gradient(m, d0; Base.structdiff(kw, NamedTuple{(:stations,)})..., misfit=(syn, obs, t) -> (sum(r .* syn), r))[2]
        return sum(δd.v .* r), sum(k -> sum(g.fields[k] .* δ[k]), keys(δ))
    end
    @testset "misfit gradient (staggered Cartesian)" begin
        m = fluid(test_model(:psv))
        src = ExplosionSource(-0.3, 0.0, -1.0; M0=1e12, trise=0.3)
        st = test_stations(:psv)
        kw = (; wave=:acoustic, dt=DT, nt=150, sources=src, T=Float64)
        obs = simulate(slower(m); kw..., stations=st, verbose=false)
        misfit(mm; s=src) = (r = simulate(mm; kw..., sources=s, stations=st, verbose=false); sum(abs2, r.v .- obs.v) / 2)
        J, g, sg = misfit_gradient(m, obs; kw...)
        @test J ≈ misfit(m) && keys(g.fields) == (:rho, :vp)
        I = CartesianIndex(110, 1, 75)
        for (field, h) in ((:vp, 1e-4), (:rho, 1e-1))
            fd = (misfit(perturbed(m, field, I, h)) - misfit(perturbed(m, field, I, -h))) / 2h
            println("Cartesian gradient, $field: adjoint ", g.fields[field][I], ", central difference ", fd)
            @test g.fields[field][I] ≈ fd rtol = 1e-4
        end
        ge = misfit_gradient(m, obs; Base.structdiff(kw, NamedTuple{(:wave,)})...)[2]          # (the elastic solver, vs = 0)
        println("Cartesian gradient = elastic fluid: ", maximum(k -> maximum(abs, g.fields[k] .- ge.fields[k]) / maximum(abs, ge.fields[k]), (:rho, :vp)))
        @test g.fields.rho ≈ ge.fields.rho rtol = 1e-10                                       # (measured: 3.5e-15)
        @test g.fields.vp ≈ ge.fields.vp rtol = 1e-10
        fdM0 = (misfit(m; s=ExplosionSource(src.x, src.y, src.z; M0=src.M0 * (1 + 1e-4), trise=src.trise)) -
                misfit(m; s=ExplosionSource(src.x, src.y, src.z; M0=src.M0 * (1 - 1e-4), trise=src.trise))) / (2e-4 * src.M0)
        fdx = (misfit(m; s=ExplosionSource(src.x + 0.05, src.y, src.z; M0=src.M0, trise=src.trise)) -
               misfit(m; s=ExplosionSource(src.x - 0.05, src.y, src.z; M0=src.M0, trise=src.trise))) / 0.1
        @test sg[1].M0 ≈ fdM0 rtol = 1e-5
        @test sg[1].x ≈ fdx rtol = 0.05                     # (the tolerance of the elastic test: from the neighbour cells)
        X, Z = m.x.val, m.z.val
        bump(c, w) = @. exp(-((X - c[1])^2 + (Z - c[2])^2) / w^2) * (m.fields.vp > 0)
        δ = (; rho=200 .* bump((0.3, -1.0), 0.4), vp=0.3 .* bump((-0.5, -1.6), 0.5))
        for absorber in (:pml, :mpml)                       # (400 steps: the waves in the absorbers)
            a, b = dot_test(m, δ, (; kw..., nt=400, stations=st, absorber))
            println("Cartesian dot test ($absorber): ", a, " ", b)
            @test a ≈ b rtol = 1e-10
        end
        m3 = fluid(test_model(:p3d))
        X3, Y3, Z3 = m3.x.val, m3.y.val, m3.z.val
        δ3 = (; rho=200 .* exp.(-((X3 .- 0.2) .^ 2 .+ Y3 .^ 2 .+ (Z3 .+ 1) .^ 2) ./ 0.2) .* (m3.fields.vp .> 0),
              vp=0.3 .* exp.(-(X3 .^ 2 .+ (Y3 .- 0.2) .^ 2 .+ (Z3 .+ 1.4) .^ 2) ./ 0.3) .* (m3.fields.vp .> 0))
        a, b = dot_test(m3, δ3, (; kw..., nt=100, sources=ExplosionSource(0.0, 0.0, -1.0; M0=1e15, trise=0.3), stations=test_stations(:p3d)))
        println("Cartesian 3D dot test: ", a, " ", b)
        @test a ≈ b rtol = 1e-10
    end

    moved(m, δ, h) = CartData(m.x.val, m.y.val, m.z.val, merge(m.fields, NamedTuple{keys(δ)}(map(k -> m.fields[k] .+ h .* δ[k], keys(δ)))))
    @testset "misfit gradient (curvilinear)" begin
        for (sbp, absorbers) in ((:collocated, (:impedance, :pml)), (:staggered, (:impedance, :cerjan)))   # (staggered: no PML adjoint)
            m = cv_fluid(sbp)
            X, Z = m.x.val, m.z.val
            bump(c, w) = @. exp(-((X - c[1])^2 + (Z - c[2])^2) / w)
            src = ExplosionSource(1.0, 0.0, -3.0; M0=1e15, trise=0.8)
            st = curvilinear_test_stations(2)
            r0 = simulate(m; wave=:acoustic, grid=:curvilinear, sbp, sources=src, tmax=0.05, T=Float64, verbose=false)
            for absorber in absorbers
                kw = (; wave=:acoustic, grid=:curvilinear, sbp, sources=src, dt=r0.t[2] - r0.t[1], tmax=3.0, T=Float64, absorber)
                obs = simulate(slower(m); kw..., stations=st, verbose=false)
                misfit(mm; s=src) = (r = simulate(mm; kw..., sources=s, stations=st, verbose=false); sum(abs2, r.v .- obs.v) / 2)
                J, g, sg = misfit_gradient(m, obs; kw...)
                @test J ≈ misfit(m) && keys(g.fields) == (:rho, :vp)
                for (f, δ, ε) in ((:vp, 0.1 .* bump((-2, -4), 3), 1e-3), (:rho, 50 .* bump((0.5, -2), 4), 1e-3))
                    fd = (misfit(moved(m, NamedTuple{(f,)}((δ,)), ε)) - misfit(moved(m, NamedTuple{(f,)}((δ,)), -ε))) / 2ε
                    println("$sbp gradient ($absorber), $f: adjoint ", sum(g.fields[f] .* δ), ", central difference ", fd)
                    @test sum(g.fields[f] .* δ) ≈ fd rtol = 1e-6
                end
                fdM0 = (misfit(m; s=ExplosionSource(src.x, src.y, src.z; M0=src.M0 * (1 + 1e-4), trise=src.trise)) -
                        misfit(m; s=ExplosionSource(src.x, src.y, src.z; M0=src.M0 * (1 - 1e-4), trise=src.trise))) / (2e-4 * src.M0)
                println("$sbp gradient ($absorber), M0: adjoint ", sg[1].M0, ", central difference ", fdM0)
                @test sg[1].M0 ≈ fdM0 rtol = 1e-5
                a, b = dot_test(m, (; rho=50 .* bump((0.5, -2), 4), vp=0.1 .* bump((-2, -4), 3)), (; kw..., stations=st))
                println("$sbp dot test ($absorber): ", a, " ", b)
                @test a ≈ b rtol = 1e-10
            end
            # 3D
            m3 = curvilinear_mesh(range(-3, 3, length=21), range(-3, 3, length=21), [(x, y) -> 0.3exp(-x^2 - y^2)]; dz=0.3, bottom=-4, sbp)
            X3, Y3, Z3 = m3.x.val, m3.y.val, m3.z.val
            m3 = addfield(m3, (; rho=fill(2600.0, size(Z3)), vp=fill(5.5, size(Z3))))
            δ3 = (; rho=50 .* exp.(-((X3 .- 0.5) .^ 2 .+ Y3 .^ 2 .+ (Z3 .+ 1) .^ 2)), vp=0.1 .* exp.(-(X3 .^ 2 .+ (Y3 .+ 0.5) .^ 2 .+ (Z3 .+ 2) .^ 2)))
            kw3 = (; wave=:acoustic, grid=:curvilinear, sbp, sources=ExplosionSource(0.2, 0.1, -1.5; M0=1e15, trise=0.5), tmax=1.0, T=Float64,
                   check_resolution=false, stations=[Station("a", 1.0, 0.5, -0.5), Station("s", -0.5, 0.3, 0.0; surface=true)])
            r3 = simulate(m3; kw3..., verbose=false)
            a, b = dot_test(m3, δ3, (; kw3..., dt=r3.t[2] - r3.t[1]))
            println("$sbp 3D dot test: ", a, " ", b)
            @test a ≈ b rtol = 1e-10
        end
    end

    # the TF/SF terms of the gradients (they depend on the material at the box boundary): bumps on its right side and its
    # bottom, against central differences (2D; away from the left strip, whose outer column gives the incoming field). The
    # model must stay layered along the box boundary (Cartesian: to ≈, curvilinear: to 1e-6): tiny steps ε, so the
    # differences are noisy (1.4e-5 off on the macOS CI)
    @testset "misfit gradient with a teleseismic wave" begin
        function tf_check(name, m, kw, st, box, ε)
            X, Z = m.x.val, m.z.val
            bump(c) = @. exp(-((X - c[1])^2 + (Z - c[2])^2) / 0.3) * (m.fields.vp > 0)
            obs = simulate(slower(m); kw..., stations=st, verbose=false)
            misfit(mm) = (r = simulate(mm; kw..., stations=st, verbose=false); sum(abs2, r.v .- obs.v) / 2)
            J, g, _ = misfit_gradient(m, obs; kw...)
            @test J ≈ misfit(m)
            for (f, δ) in ((:vp, 0.1 .* bump((box[2], 0.6box[3]))), (:rho, 50 .* bump((0.5, box[3]))))
                fd = (misfit(moved(m, NamedTuple{(f,)}((δ,)), ε)) - misfit(moved(m, NamedTuple{(f,)}((δ,)), -ε))) / 2ε
                println("$name gradient with a teleseismic wave, $f: adjoint ", sum(g.fields[f] .* δ), ", central difference ", fd)
                @test sum(g.fields[f] .* δ) ≈ fd rtol = 1e-4
            end
        end
        box = (-3.5, 3.5, -3.0)
        w = TeleseismicWave(:p; angle=20.0, box, trise=0.3, t0=0.05)
        tf_check("Cartesian", fluid(test_model(:psv)), (; wave=:acoustic, dt=DT, nt=600, sources=w, T=Float64), test_stations(:psv), box, 1e-7)
        box = (-5.0, 5.0, -7.0)
        w = TeleseismicWave(:p; angle=20.0, box, backazimuth=270.0, t0=0.3, trise=1.0)
        for sbp in (:collocated, :staggered)
            mesh = curvilinear_mesh(range(-10, 10, length=101), [x -> 0.0, x -> -3.0]; dz=0.2, bottom=-12, sbp)
            low = mesh.z.val .< -3.0 - 1e-9
            m = addfield(mesh, (; rho=ifelse.(low, 2800.0, 2400.0), vp=ifelse.(low, 6.0, 4.0)))
            kw = (; wave=:acoustic, grid=:curvilinear, sbp, sources=w, T=Float64, absorber=:impedance)
            r0 = simulate(m; kw..., tmax=0.05, verbose=false)
            kt = (; kw..., dt=r0.t[2] - r0.t[1], tmax=4.0, stations=[Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -4:2:4])
            tf_check("$sbp SBP", m, Base.structdiff(kt, NamedTuple{(:stations,)}), kt.stations, box, 1e-6)
            # Born with the wave (a bump on the bottom strip) against central differences
            δ = (; rho=@. 50 * exp(-((mesh.x.val - 0.5)^2 + (mesh.z.val - box[3])^2) / 0.3))
            δd = born(m, CartData(mesh.x.val, mesh.y.val, mesh.z.val, δ); kt...)[2]
            fd = (simulate(moved(m, δ, 1e-6); kt..., verbose=false).v .- simulate(moved(m, δ, -1e-6); kt..., verbose=false).v) ./ 2e-6
            eb = maximum(abs, fd .- δd.v) / maximum(abs, δd.v)
            println("$sbp SBP Born with a teleseismic wave: relative error against the central difference ", eb)
            @test eb < 1e-5                                 # (measured: 2.6e-6 collocated, 1.0e-6 staggered)
        end
    end

    # 3D, staggered Cartesian (the 3D teleseismic kernels): a fluid half-space, P from the backazimuth 240°; at the surface in
    # the box vz twice the vertical incoming velocity, outside only leakage; the gradient against central differences
    @testset "teleseismic wave (staggered Cartesian 3D): leakage, gradient" begin
        dx = 0.2
        x = range(dx / 2, step=dx, length=60); z = range(-8 + dx / 2, step=dx, length=41)
        X, Y, Z = xyz_grid(x, x, z); air = Z .> 0
        m = CartData(X, Y, Z, (; rho=ifelse.(air, 1.0, 2000.0), vp=ifelse.(air, 0.0, 4.0)))
        w = TeleseismicWave(:p; angle=20.0, box=(4.0, 8.0, 4.0, 8.0, -4.0), backazimuth=240.0, trise=1.0, t0=0.3)
        st = [Station("in", 6.5, 5.7, 0.0; surface=true), Station("out", 1.5, 1.5, 0.0; surface=true), Station("deep", 6.0, 6.0, -6.0)]
        kw = (; wave=:acoustic, dt=0.01, nt=400, sources=w, na=10, T=Float64)
        r = simulate(m; kw..., stations=st, verbose=false)
        peak = w.amplitude * maximum(t -> moment_rate(:kupper, t, 0.0, 1.0), range(0, 1, 1001))
        az = maximum(abs, r.v[:, 3, 1])
        println("teleseismic (Cartesian 3D): vz / (2 cos 20° v_inc) ", az / (2cosd(20) * peak), ", outside ", maximum(abs, r.v[:, :, 2:3]) / az)
        @test az ≈ 2cosd(20) * peak rtol = 3e-2                                       # (measured: 0.983; 5 cells per km)
        @test maximum(abs, r.v[:, :, 2:3]) < 3e-3 * az                                # (measured: 1.1e-3)
        obs = simulate(slower(m); kw..., stations=st, verbose=false)
        misfit(mm) = (rr = simulate(mm; kw..., stations=st, verbose=false); sum(abs2, rr.v .- obs.v) / 2)
        J, g, _ = misfit_gradient(m, obs; kw...)
        @test J ≈ misfit(m)
        I = CartesianIndex(32, 30, 30)                                                # (in the box)
        for (field, h) in ((:vp, 1e-4), (:rho, 1e-1))
            fd = (misfit(perturbed(m, field, I, h)) - misfit(perturbed(m, field, I, -h))) / 2h
            println("Cartesian 3D gradient with a teleseismic wave, $field: adjoint ", g.fields[field][I], ", central difference ", fd)
            @test g.fields[field][I] ≈ fd rtol = 1e-6                                 # (measured: 7e-10, 1e-8)
        end
    end

    # 3D, curvilinear: the metric terms in y and the interface terms (a hill, a curved interface), against the elastic fluid
    @testset "curvilinear 3D = elastic fluid" begin
        for (sbp, absorber) in ((:collocated, :impedance), (:collocated, :pml), (:staggered, :impedance), (:staggered, :pml))
            m = curvilinear_mesh(range(-3, 3, length=31), range(-3, 3, length=31), [(x, y) -> 0.4exp(-x^2 - y^2), (x, y) -> -1.5 + 0.2sin(x)];
                                 dz=0.2, bottom=-5, sbp)
            low = m.z.val .< -1.5 .+ 0.2 .* sin.(m.x.val)
            m = addfield(m, (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=zero(m.z.val)))
            st = [Station("a", 1.0, 0.5, -0.5), Station("b", -1.0, 0.3, -2.0), Station("s", 0.3, -0.4, 0.0; surface=true)]
            kw = (; grid=:curvilinear, sbp, sources=ExplosionSource(0.2, 0.1, -1.0; M0=1e15, trise=0.5), stations=st, T=Float64,
                  absorber, na=6, verbose=false, check_resolution=false)
            a = simulate(m; kw..., wave=:acoustic, tmax=1.5)
            e = simulate(m; kw..., dt=a.t[2] - a.t[1], nt=length(a.t))
            @test isapprox(a.v, e.v; rtol=1e-8)
            @test isapprox(a.stress[:, 1, :], -e.stress[:, 1, :]; rtol=1e-8)
            println("$sbp SBP 3D, $absorber: max relative v error ", maximum(abs, a.v .- e.v) / maximum(abs, e.v))
        end
    end
end
