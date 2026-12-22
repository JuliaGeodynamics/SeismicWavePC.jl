# Curvilinear (terrain-following) grids: SBP operators, the mesh and its blocks, agreement with the staggered solver on a
# flat model (moment tensor source, attenuation), Rayleigh waves with stations exactly on the surface, and a model with
# topography and a curved interface (stability, Float32); the staggered SBP 2/1 operators (sbp = :staggered, 2D and 3D).
using SeismicWavePC, GeophysicalModelGenerator, LinearAlgebra, NCDatasets, Test
const SW = SeismicWavePC
isdefined(@__MODULE__, :rayleigh_modes) || include("rayleigh_modes.jl")
# (the allocations of the helpers of a point of the staggered 3D setup, behind a function barrier)
mat1_allocated(D, U, t, w) = (SW.ss3_mat1(D, U, t, w, 2, 2, 2); @allocated SW.ss3_mat1(D, U, t, w, 2, 2, 2))
zder_allocated(Zm) = (SW.ss3_zder(Zm, (false, true, false), 1, 3, 2, 4); @allocated SW.ss3_zder(Zm, (false, true, false), 1, 3, 2, 4))

# CI runs the testsets in six parts of about 10 min each (locally, 2 threads), as parallel jobs (runtests.jl: "curvilinear:1",
# "curvilinear:2", "curvilinear:3" = the staggered SBP solvers, "curvilinear:4" = their Born modelling and misfit gradients
# with point sources, "curvilinear:5" = the PMLs (the multiaxial PML of the collocated solver, the PML and M-PML of the
# staggered one) and the gradients with a 2D P-SV teleseismic wave, "curvilinear:6" = those with SH and 3D teleseismic
# waves, the gradients at small amplitudes and the setup of 3D per point; default: all)
cvpart(k) = !isdefined(Main, :TEST_PARTS) || isempty(Main.TEST_PARTS[]) || string(k) in Main.TEST_PARTS[]

@testset verbose = true "curvilinear" begin
    cvpart(1) && @testset "SBP operators" begin
        n = 40
        x, h = SW.sbp_grid(0.0, 3.0, n)
        H = SW.sbp_weights(n, h)
        Dm = [SW.dminus(j -> Float64(j == c), r, n) / h for r in 1:n, c in 1:n]
        Dp = [SW.dplus(j -> Float64(j == c), r, n) / h for r in 1:n, c in 1:n]
        B = zeros(n, n); B[1, 1] = -1; B[n, n] = 1
        @test maximum(abs, Diagonal(H) * Dp + (Diagonal(H) * Dm)' - B) < 1e-12      # dual pairing: H D+ + (H D-)ᵀ = B
        @test sum(H) ≈ 3.0
        for p in 0:3                                                                   # exact for polynomials
            @test maximum(abs, Dm * x .^ p .- p .* x .^ max(p - 1, 0)) < 1e-9
            @test maximum(abs, Dp * x .^ p .- p .* x .^ max(p - 1, 0)) < 1e-9
        end
    end

    topo(x) = 1.5 * exp(-x^2 / (2 * 3.0^2))
    moho(x) = -6.0 + 1.0 * sin(2π * x / 20)
    cvpart(1) && @testset "mesh and blocks" begin
        mesh = curvilinear_mesh(range(-20, 20, length=81), [topo, moho]; dz=0.5, bottom=-30)
        @test SW.is_curvilinear(mesh)
        @test !SW.is_curvilinear(CartData(xyz_grid(-1:0.5:1, 0, -1:0.5:0)))
        X, Z = mesh.x.val[:, 1, :], mesh.z.val[:, 1, :]
        @test Z[:, end] ≈ topo.(X[:, 1])
        r = findfirst(k -> Z[:, k] ≈ moho.(X[:, 1]), axes(Z, 2))                      # a grid line follows the interface
        @test r !== nothing
        vp = ifelse.(Z .< moho.(X), 6.5, 5.5)
        for v in (vp, ifelse.(Z .<= moho.(X), 6.5, 5.5))                               # either side on the interface
            rows, _ = SW.find_blocks(Z, v, v ./ 1.73)
            @test rows == [r]
        end
        vc = copy(vp); vc[30:40, r+3:r+6] .= 3.0                                       # a chamber is no interface
        @test first(SW.find_blocks(Z, vc, vc ./ 1.73)) == [r]
        # dz per layer (top first): the same mesh for equal values; a fine band between two surfaces
        fl = [x -> 0.0, x -> -3.3, x -> -3.7]
        for sbp in (:collocated, :staggered)
            @test curvilinear_mesh(range(-5, 5, length=13), fl; dz=0.1, bottom=-7, sbp).z.val ==
                  curvilinear_mesh(range(-5, 5, length=13), fl; dz=(0.1, 0.1, 0.1), bottom=-7, sbp).z.val
        end
        z = curvilinear_mesh(range(-5, 5, length=11), fl; dz=[0.1, 0.025, 0.1], bottom=-7, sbp=:staggered).z.val[1, 1, :]
        band = (z[1:end-1] .>= -3.7 - 1e-9) .& (z[2:end] .<= -3.3 + 1e-9)
        @test count(band) >= 16 && maximum(diff(z)[band]) <= 0.025 && minimum(diff(z)[.!band]) > 0.09
        @test_throws "one spacing per layer" curvilinear_mesh(range(-5, 5, length=13), fl; dz=(0.1, 0.1), bottom=-7)
        @test size(curvilinear_mesh(range(-5, 5, length=11), range(-2, 2, length=5), [(x, y) -> 0.0, (x, y) -> -1.0]; dz=(0.1, 0.5), bottom=-3, sbp=:staggered).z.val, 3) == 15
    end

    cvpart(1) && @testset "flat model: against the staggered solver ($kind)" for kind in (:isotropic, :vti)
        # a double couple 5 km deep, Q = 50, receivers on the surface and at depth; staggered at half the spacing
        src = DoubleCoupleSource(-2.0, 0.0, -5.0; Mw=3.0, strike=0, dip=45, rake=90, trise=1.0)
        stations = [Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in (2, 5, 8)]
        push!(stations, Station("d", 4.0, 0.0, -3.0))
        mat = (; vp=4.0, vs=2.3, rho=2500.0, Q=50.0)
        th = kind === :vti ? (; epsilon=0.15, delta=0.05, gamma=0.1) : (;)        # (VTI: 84 % different waveforms)
        mesh = curvilinear_mesh(range(-20, 20, length=401), [x -> 0.0]; dz=0.1, bottom=-30)
        o = ones(size(mesh.x.val))
        cm = addfield(mesh, merge((; rho=mat.rho .* o, vp=mat.vp .* o, vs=mat.vs .* o, Qp=2mat.Q .* o, Qs=mat.Q .* o), map(v -> v .* o, th)))
        dx = 0.05
        # the staggered solver records "surface" stations at the centre of its top cell (dx/2 deep): the curvilinear one
        # there too (the horizontal motion of surface waves changes quickly with depth: ~15 % per 25 m here)
        cstations = [s.surface ? Station(s.name, s.x, 0.0, -dx / 2) : s for s in stations]
        rc = simulate(cm; grid=:curvilinear, tmax=8.0, sources=src, stations=cstations, T=Float64, verbose=false)
        X, Y, Z = xyz_grid(-20+dx/2:dx:20, 0, -30+dx/2:dx:2dx)
        air = Z .> 0
        sm = CartData(X, Y, Z, merge((; rho=ifelse.(air, 1.0, mat.rho), vp=ifelse.(air, 0.0, mat.vp), vs=ifelse.(air, 0.0, mat.vs),
                                        Qp=ifelse.(air, 10.0, 2mat.Q), Qs=ifelse.(air, 10.0, mat.Q)), map(v -> ifelse.(air, 0.0, v), th)))
        rs = simulate(sm; dt=0.004, nt=2000, sources=src, stations, interpolation=:sinc, T=Float64, verbose=false)
        @test rc.components == rs.components && size(rc.v, 2) == 2
        # on the curvilinear time axis
        at(r, u) = [(j = clamp(searchsortedlast(r.t, τ), 1, length(r.t) - 1); u[j] + (u[j+1] - u[j]) * (τ - r.t[j]) / (r.t[j+1] - r.t[j])) for τ in 0.05:0.01:7.9]
        for n in eachindex(stations), c in 1:2
            a, b = at(rc, rc.v[:, c, n]), at(rs, rs.v[:, c, n])
            @test norm(a - b) / norm(b) < 0.05
        end
        # stress at depth (Pa, z up as the staggered solver)
        for c in 1:3
            a, b = at(rc, rc.stress[:, c, 4]), at(rs, rs.stress[:, c, 4])
            @test norm(a - b) / norm(b) < 0.06
        end
    end

    cvpart(1) && @testset "Rayleigh waves: stations exactly on the surface" begin
        profile(d) = (e = exp(-max(d, 0) / 150); (vp=1.8 * (2000 - 1200e), vs=2000 - 1200e, rho=2600 - 600e))   # SI
        mesh = curvilinear_mesh(range(-0.1, 4.0, length=411), [x -> 0.0]; dz=0.01, bottom=-1.2)
        P = profile.(-1e3 .* mesh.z.val)
        m = addfield(mesh, (; rho=getfield.(P, :rho), vp=getfield.(P, :vp) ./ 1e3, vs=getfield.(P, :vs) ./ 1e3))
        offsets = 500:20:3500
        f0 = 4.0
        r = simulate(m; grid=:curvilinear, tmax=4.0, sources=ForceSource(0.0, 0.0, -0.015; fz=1e10, trise=1 / f0, t0=0.5 / f0),
                     stations=[Station("r$o", o / 1e3, 0.0, 0.0; surface=true) for o in offsets], stf=:ricker, T=Float64,
                     record_every=2, verbose=false)
        xo = collect(offsets .+ 0.0)
        w = sin.(π .* (xo .- xo[1]) ./ (xo[end] - xo[1])) .^ 2
        for f in 3.0:0.5:5.0
            ω = 2π * f
            u = [vec(transpose(cis.(-ω .* r.t)) * r.v[:, a, :]) for a in 1:2]
            stack(v, k) = sum(w .* v .* cis.(k .* xo))
            e = rayleigh_modes(profile, f)[1]                                          # at the surface itself
            ks = range(0.97, 1.03, length=301) .* (ω / e.c)
            q = argmax(k -> abs2(stack(u[1], k)) + abs2(stack(u[2], k)), ks)
            @test ω / q ≈ e.c rtol = 0.005
            sx, sz = stack(u[1], q), stack(u[2], q)
            @test abs(sx / sz) ≈ abs(e.U / e.W) rtol = 0.02
            @test sign(real(-im * sz / sx)) == sign(e.W / e.U)
        end
    end

    cvpart(1) && @testset "topography and a curved interface: stable, Float32" begin
        mesh = curvilinear_mesh(range(-20, 20, length=81), [topo, moho]; dz=0.5, bottom=-30)
        Z, X = mesh.z.val, mesh.x.val
        lower = Z .< moho.(X)
        m = addfield(mesh, (; rho=ifelse.(lower, 2900.0, 2600.0), vp=ifelse.(lower, 6.5, 5.5), vs=ifelse.(lower, 3.75, 3.2)))
        src = ForceSource(0.0, 0.0, -10.0; fz=1e15, trise=2.0)
        st = [Station("a", 5.0, 0.0, 0.0; surface=true), Station("b", -8.0, 0.0, -8.0)]
        r64 = simulate(m; tmax=30.0, sources=src, stations=st, T=Float64, verbose=false)
        r32 = simulate(m; dt=r64.t[2] - r64.t[1], tmax=30.0, sources=src, stations=st, T=Float32, verbose=false)
        @test all(isfinite, r64.v) && maximum(abs, r64.v) > 0
        @test maximum(abs, r64.v[end-50:end, :, :]) < 0.05maximum(abs, r64.v)           # absorbed, not growing
        @test norm(r32.v - r64.v) / norm(r64.v) < 5e-3                                 # rounding over 30 s
        @test r64.wavefield isa CartData && size(r64.wavefield.fields.V[1]) == size(Z)
        # snapshots through a callback: the velocity on the deformed mesh
        times = Float64[]
        simulate(m; tmax=2.0, sources=src, snapshot_every=20, callback=(w, t) -> (push!(times, t); @assert size(w.fields.V[3]) == size(Z)),
                 verbose=false)
        @test length(times) > 2 && times[1] == 0
    end

    cvpart(1) && @testset "3D: mesh, blocks, against the staggered solver, stability" begin
        topo3(x, y) = 1.0 * exp(-(x^2 + (y - 1)^2) / (2 * 3.0^2))
        moho3(x, y) = -5.0 + 0.8 * sin(2π * x / 16) * cos(2π * y / 20)
        mesh = curvilinear_mesh(range(-10, 10, length=41), range(-8, 8, length=33), [topo3, moho3]; dz=0.5, bottom=-15)
        X, Y, Z = mesh.x.val, mesh.y.val, mesh.z.val
        @test SW.is_curvilinear(mesh) && size(Z)[1:2] == (41, 33)
        @test Z[:, :, end] ≈ topo3.(X[:, :, 1], Y[:, :, 1])
        r = findfirst(k -> Z[:, :, k] ≈ moho3.(X[:, :, 1], Y[:, :, 1]), axes(Z, 3))
        low = Z .< moho3.(X, Y)
        vp = ifelse.(low, 6.5, 5.5)
        flat(A) = reshape(A, :, size(A, 3))
        @test first(SW.find_blocks(flat(Z), flat(vp), flat(vp ./ 1.73))) == [r]
        # stable without absorbing boundaries (energy conserved), absorbed with them; Float32
        m = addfield(mesh, (; rho=ifelse.(low, 2900.0, 2600.0), vp, vs=ifelse.(low, 3.75, 3.2)))
        src = DoubleCoupleSource(1.0, -2.0, -8.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.5)
        st = [Station("a", 3.0, 2.0, 0.0; surface=true), Station("b", -4.0, -3.0, -7.0)]
        r0 = simulate(m; tmax=30.0, sources=src, stations=st, absorber=:none, T=Float64, verbose=false)
        v0 = vec(maximum(abs, r0.v; dims=(2, 3)))
        @test maximum(v0[end÷2:end]) < 3maximum(v0[1:end÷2])
        r64 = simulate(m; tmax=20.0, sources=src, stations=st, T=Float64, verbose=false)
        r32 = simulate(m; dt=r64.t[2] - r64.t[1], tmax=20.0, sources=src, stations=st, T=Float32, verbose=false)
        @test norm(r32.v - r64.v) / norm(r64.v) < 1e-3
        v = vec(maximum(abs, r64.v; dims=(2, 3)))
        @test maximum(v[end-50:end]) < 0.2maximum(v)
        @test size(r64.wavefield.fields.V[3]) == size(Z)

        # a flat 3D model (Q = 50, double couple) against the staggered solver at half the spacing
        L, D = 6.0, 7.0
        mat = (; vp=4.0, vs=2.3, rho=2500.0, Q=50.0)
        src = DoubleCoupleSource(-0.5, 0.3, -3.5; Mw=3.0, strike=30, dip=60, rake=70, trise=1.5)
        dxs, dxc = 0.1, 0.2
        stations = [Station("s1", 1.5, -1.0, 0.0; surface=true), Station("d", 1.0, -0.5, -2.0)]
        cst = [s.surface ? Station(s.name, s.x, s.y, -dxs / 2) : s for s in stations]
        mesh = curvilinear_mesh(range(-L, L, length=61), range(-L, L, length=61), [(x, y) -> 0.0]; dz=dxc, bottom=-D)
        o = ones(size(mesh.x.val))
        cm = addfield(mesh, (; rho=mat.rho .* o, vp=mat.vp .* o, vs=mat.vs .* o, Qp=2mat.Q .* o, Qs=mat.Q .* o))
        rc = simulate(cm; grid=:curvilinear, tmax=3.5, sources=src, stations=cst, T=Float32, verbose=false)
        X, Y, Z = xyz_grid(-L+dxs/2:dxs:L, -L+dxs/2:dxs:L, -D+dxs/2:dxs:2dxs)
        air = Z .> 0
        sm = CartData(X, Y, Z, (; rho=ifelse.(air, 1.0, mat.rho), vp=ifelse.(air, 0.0, mat.vp), vs=ifelse.(air, 0.0, mat.vs),
                                  Qp=ifelse.(air, 10.0, 2mat.Q), Qs=ifelse.(air, 10.0, mat.Q)))
        rs = simulate(sm; dt=0.008, nt=440, sources=src, stations, interpolation=:sinc, T=Float32, verbose=false)
        at(r, u) = [(j = clamp(searchsortedlast(r.t, τ), 1, length(r.t) - 1); u[j] + (u[j+1] - u[j]) * (τ - r.t[j]) / (r.t[j+1] - r.t[j])) for τ in 0.05:0.01:3.4]
        rel(a, b) = norm(a - b) / norm(b)
        for n in 1:2, c in 1:3
            @test rel(at(rc, rc.v[:, c, n]), at(rs, rs.v[:, c, n])) < 0.07
        end
        for c in (1, 3)
            @test rel(at(rc, rc.stress[:, c, 2]), at(rs, rs.stress[:, c, 2])) < 0.06
        end
    end

    cvpart(1) && @testset "misfit gradient (2D, VTI, attenuation) against finite differences" begin
        topog(x) = 1.2 * exp(-x^2 / 12)
        mohog(x) = -4.0 + 0.6 * sin(2π * x / 10)
        mesh = curvilinear_mesh(range(-8, 8, length=49), [topog, mohog]; dz=0.33, bottom=-10)
        X, Z = mesh.x.val, mesh.z.val
        low = Z .< mohog.(X)
        base = (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2), Qp=ifelse.(low, 300.0, 60.0),
                Qs=ifelse.(low, 150.0, 30.0), epsilon=ifelse.(low, 0.05, 0.15), delta=ifelse.(low, 0.02, 0.06), gamma=ifelse.(low, 0.03, 0.1))
        srcs = [DoubleCoupleSource(-2.0, 0.0, -5.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0), ForceSource(2.0, 0.0, -2.5; fz=1e14, trise=1.0)]
        sts = [[Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -6:3:6]; Station("d", 0.3, 0.0, -6.0)]
        r0 = simulate(addfield(mesh, base); tmax=0.1, sources=srcs, T=Float64, verbose=false)
        kw = (; dt=r0.t[2] - r0.t[1], tmax=4.0, sources=srcs, T=Float64)
        pert = merge(base, (; vs=base.vs .* (1 .- 0.04 .* exp.(-((X .- 0.5) .^ 2 .+ (Z .+ 1) .^ 2) ./ 3)), Qs=base.Qs .* 1.3))
        obs = simulate(addfield(mesh, pert); kw..., stations=sts, verbose=false)
        J, g, sg = misfit_gradient(addfield(mesh, base), obs; kw..., checkpoint_steps=17)
        @test keys(g.fields) == (:rho, :vp, :vs, :epsilon, :delta, :gamma, :Qp, :Qs)
        Jof(m) = L2Misfit()(simulate(m; kw..., stations=sts, verbose=false).v, obs.v, obs.t)[1]
        @test Jof(addfield(mesh, base)) ≈ J rtol = 1e-12
        for (f, δ) in ((:vs, 0.02 .* base.vs .* exp.(-((X .- 2) .^ 2 .+ (Z .- 0.2) .^ 2) ./ 3)),     # at the surface
                       (:vp, 0.02 .* base.vp .* exp.(-((X .+ 2) .^ 2 .+ (Z .+ 4) .^ 2) ./ 3)),     # across the interface
                       (:rho, 0.02 .* base.rho .* exp.(-((X .- 0.5) .^ 2 .+ (Z .+ 2) .^ 2) ./ 4)),
                       (:vs, 0.02 .* base.vs .* exp.(-((X .+ 7.5) .^ 2 .+ (Z .+ 5) .^ 2) ./ 2)),   # at an absorbing side
                       (:Qs, 5 .* exp.(-((X .- 1) .^ 2 .+ (Z .+ 1) .^ 2) ./ 4)), (:Qp, 10 .* exp.(-((X .+ 1) .^ 2 .+ (Z .+ 2) .^ 2) ./ 4)),
                       (:epsilon, 0.05 .* exp.(-((X .+ 7.5) .^ 2 .+ (Z .+ 5) .^ 2) ./ 2)), (:delta, 0.05 .* exp.(-((X .+ 1) .^ 2 .+ (Z .+ 2) .^ 2) ./ 4)))
            ε = 1e-3
            fd = (Jof(addfield(mesh, merge(base, (; f => base[f] .+ ε .* δ)))) - Jof(addfield(mesh, merge(base, (; f => base[f] .- ε .* δ))))) / 2ε
            @test sum(g.fields[f] .* δ) ≈ fd rtol = 1e-6
        end
        # source gradients: location, moment tensor, force, timing
        ms, fs = srcs
        Js(ss) = L2Misfit()(simulate(addfield(mesh, base); kw..., sources=ss, stations=sts, verbose=false).v, obs.v, obs.t)[1]
        fdx(f) = (e = 1e-4; (Js(f(e)) - Js(f(-e))) / 2e)
        MT(; x=ms.x, z=ms.z, M=ms.M, t0=ms.t0) = MomentTensorSource(x, 0.0, z, ms.M0, M; t0, trise=ms.trise)
        @test sg[1].x ≈ fdx(e -> [MT(x=ms.x + e), fs]) rtol = 1e-5
        @test sg[1].z ≈ fdx(e -> [MT(z=ms.z + e), fs]) rtol = 1e-5
        @test sg[1].M[5] ≈ fdx(e -> [MT(M=ms.M .+ (0, 0, 0, 0, e, 0)), fs]) / ms.M0 rtol = 1e-6
        @test sg[1].t0 ≈ fdx(e -> [MT(t0=e), fs]) rtol = 1e-5
        @test sg[2].z ≈ fdx(e -> [ms, ForceSource(fs.x, 0.0, fs.z + e; fz=fs.F[3], trise=fs.trise)]) rtol = 1e-5
        @test sg[2].F[3] ≈ fdx(e -> [ms, ForceSource(fs.x, 0.0, fs.z; fz=fs.F[3] + 1e13e, trise=fs.trise)]) / 1e13 rtol = 1e-6
    end
    cvpart(2) && @testset "misfit gradient (3D) against finite differences" begin
        topog3(x, y) = 1.0 * exp(-(x^2 + y^2) / 10)
        mohog3(x, y) = -4.0 + 0.5 * sin(2π * x / 10) * cos(2π * y / 12)
        mesh = curvilinear_mesh(range(-6, 6, length=33), range(-5, 5, length=29), [topog3, mohog3]; dz=0.4, bottom=-8)
        X, Y, Z = mesh.x.val, mesh.y.val, mesh.z.val
        low = Z .< mohog3.(X, Y)
        base = (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2))
        srcs = [DoubleCoupleSource(-1.0, 0.5, -5.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0),
                ForceSource(1.5, -1.0, -2.0; fz=1e14, fx=5e13, trise=1.0)]
        sts = [[Station("s$x$y", Float64(x) + 0.1, Float64(y) - 0.1, 0.0; surface=true) for x in -4:2:4 for y in (-3, 0, 3)]; Station("d", 0.3, 0.2, -5.0)]
        r0 = simulate(addfield(mesh, base); tmax=0.05, sources=srcs, T=Float64, verbose=false)
        kw = (; dt=r0.t[2] - r0.t[1], tmax=3.0, sources=srcs, T=Float64)
        pert = merge(base, (; vs=base.vs .* (1 .- 0.04 .* exp.(-((X .- 0.5) .^ 2 .+ Y .^ 2 .+ (Z .+ 1) .^ 2) ./ 3))))
        obs = simulate(addfield(mesh, pert); kw..., stations=sts, verbose=false)
        J, g, _ = misfit_gradient(addfield(mesh, base), obs; kw..., checkpoint_steps=13)
        Jof(m) = L2Misfit()(simulate(m; kw..., stations=sts, verbose=false).v, obs.v, obs.t)[1]
        @test Jof(addfield(mesh, base)) ≈ J rtol = 1e-12
        for (f, δ) in ((:vs, 0.02 .* base.vs .* exp.(-((X .- 2) .^ 2 .+ (Y .+ 1) .^ 2 .+ (Z .- 0.2) .^ 2) ./ 3)),   # at the surface
                       (:vp, 0.02 .* base.vp .* exp.(-((X .+ 1) .^ 2 .+ (Y .- 1) .^ 2 .+ (Z .+ 4) .^ 2) ./ 3)),    # across the interface
                       (:rho, 0.02 .* base.rho .* exp.(-((X .- 0.5) .^ 2 .+ Y .^ 2 .+ (Z .+ 2) .^ 2) ./ 4)),
                       (:vs, 0.02 .* base.vs .* exp.(-((X .- 5.5) .^ 2 .+ (Y .+ 4.5) .^ 2 .+ (Z .+ 3) .^ 2) ./ 2)))  # at an absorbing corner
            ε = 1e-3
            fd = (Jof(addfield(mesh, merge(base, (; f => base[f] .+ ε .* δ)))) - Jof(addfield(mesh, merge(base, (; f => base[f] .- ε .* δ))))) / 2ε
            @test sum(g.fields[f] .* δ) ≈ fd rtol = 1e-6
        end
    end
    cvpart(1) && @testset "Born modelling: 2D with VTI and attenuation (finite differences), 3D (dot test with the gradient)" begin
        topob(x) = 1.2 * exp(-x^2 / 12)
        mohob(x) = -4.0 + 0.6 * sin(2π * x / 10)
        mesh = curvilinear_mesh(range(-8, 8, length=49), [topob, mohob]; dz=0.33, bottom=-10)
        X, Z = mesh.x.val, mesh.z.val
        low = Z .< mohob.(X); o = ones(size(X))
        base = (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2), Qp=150 .* o, Qs=80 .* o,
                epsilon=0.1 .* o, delta=0.05 .* o, gamma=0.0 .* o)
        srcs = [DoubleCoupleSource(-2.0, 0.0, -5.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0), ForceSource(2.0, 0.0, -2.5; fz=1e14, trise=1.0)]
        sts = [[Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -6:3:6]; Station("d", 0.3, 0.0, -6.0)]
        r0 = simulate(addfield(mesh, base); tmax=0.1, sources=srcs, T=Float64, verbose=false)
        kw = (; dt=r0.t[2] - r0.t[1], tmax=3.0, sources=srcs, stations=sts, T=Float64)
        bump(c, s) = @. exp(-((X - c[1])^2 + (Z - c[2])^2) / s)
        δ = (; rho=50 .* bump((0.5, -2), 4), vp=0.1 .* bump((-2, -4), 3), vs=0.08 .* bump((2, 0.2), 3) .+ 0.05 .* bump((-7.5, -5), 2),
             Qp=20 .* bump((0, -1), 4), Qs=10 .* bump((1, -3), 4), epsilon=0.05 .* bump((1, -1), 4), delta=0.05 .* bump((-1, -2), 4), gamma=zero(X))
        b0, δd = born(addfield(mesh, base), addfield(mesh, δ); kw...)
        @test b0.v == simulate(addfield(mesh, base); kw..., verbose=false).v
        ε = 1e-3
        sp(s) = simulate(addfield(mesh, map((a, b) -> a .+ s .* b, base, δ)); kw..., verbose=false)
        P, M = sp(ε), sp(-ε)
        @test maximum(abs, δd.v .- (P.v .- M.v) ./ 2ε) < 1e-6 * maximum(abs, δd.v)
        @test maximum(abs, δd.stress .- (P.stress .- M.stress) ./ 2ε) < 1e-6 * maximum(abs, δd.stress)
        # 3D
        topob3(x, y) = 1.0 * exp(-(x^2 + y^2) / 10)
        mohob3(x, y) = -4.0 + 0.5 * sin(2π * x / 10) * cos(2π * y / 12)
        mesh = curvilinear_mesh(range(-6, 6, length=33), range(-5, 5, length=29), [topob3, mohob3]; dz=0.4, bottom=-8)
        X, Y, Z = mesh.x.val, mesh.y.val, mesh.z.val
        low = Z .< mohob3.(X, Y)
        base = (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2))
        srcs = [DoubleCoupleSource(-1.0, 0.5, -5.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0)]
        sts = [Station("s$x$y", Float64(x) + 0.1, Float64(y) - 0.1, 0.0; surface=true) for x in -4:2:4 for y in (-3, 0, 3)]
        r0 = simulate(addfield(mesh, base); tmax=0.05, sources=srcs, T=Float64, verbose=false)
        kw = (; dt=r0.t[2] - r0.t[1], tmax=2.5, sources=srcs, T=Float64)
        bump3(c, s) = @. exp(-((X - c[1])^2 + (Y - c[2])^2 + (Z - c[3])^2) / s)
        δ = (; rho=50 .* bump3((0.5, 0, -2), 4), vp=0.1 .* bump3((-1, 1, -4), 3), vs=0.08 .* bump3((2, -1, 0.2), 3))
        obs = simulate(addfield(mesh, merge(base, (; vs=base.vs .* (1 .- 0.04 .* bump3((0.5, 0, -1), 3))))); kw..., stations=sts, verbose=false)
        b0, δd = born(addfield(mesh, base), addfield(mesh, δ); kw..., stations=sts)
        _, gr, _ = misfit_gradient(addfield(mesh, base), obs; kw...)
        _, adj = L2Misfit()(b0.v, obs.v, obs.t)
        @test sum(adj .* δd.v) ≈ sum(k -> sum(gr.fields[k] .* δ[k]), keys(δ)) rtol = 1e-10
    end
    cvpart(1) && @testset "illumination: Σ |v|² of the forward wavefield" begin
        topoi(x) = 1.2 * exp(-x^2 / 12)
        mohoi(x) = -4.0 + 0.6 * sin(2π * x / 10)
        mesh = curvilinear_mesh(range(-8, 8, length=49), [topoi, mohoi]; dz=0.33, bottom=-10)
        X, Z = mesh.x.val, mesh.z.val
        low = Z .< mohoi.(X)
        m = addfield(mesh, (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2)))
        kw = (; dt=0.01, tmax=2.0, sources=[DoubleCoupleSource(-2.0, 0.0, -5.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0)], T=Float64)
        sts = [Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -6:3:6]
        obs = simulate(addfield(mesh, merge(m.fields, (; vs=m.fields.vs .* 0.98))); kw..., stations=sts, verbose=false)
        g = misfit_gradient(m, obs; kw..., illumination=true, mute=(sources=1.0,))[2]
        L = zeros(size(X))
        simulate(m; kw..., stations=sts, verbose=false, snapshot_every=1, callback=(w, t) -> (L .+= w.fields.V[1] .^ 2 .+ w.fields.V[3] .^ 2))
        @test g.fields.illumination ≈ L rtol = 1e-12
    end
    cvpart(1) && @testset "snapshot planes (netCDF)" begin
        topos(x, y) = 1.0 * exp(-(x^2 + y^2) / 10)
        mesh = curvilinear_mesh(range(-6, 6, length=33), range(-5, 5, length=29), [topos]; dz=0.4, bottom=-8)
        o = ones(size(mesh.x.val))
        m = addfield(mesh, (; rho=2600 .* o, vp=5.5 .* o, vs=3.2 .* o))
        kw = (; tmax=1.5, sources=[DoubleCoupleSource(-1.0, 0.5, -5.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0)], T=Float64, verbose=false)
        dir = mktempdir()
        last = Ref{Any}()
        simulate(m; kw..., snapshot_every=20, snapshot_dir=dir, snapshots=Snapshots(fs=true, xy=0.3, quantities=(:v, :u)),
                 callback=(w, t) -> (last[] = (w, t)))
        s = read_snapshots(joinpath(dir, "swpc.3d.fs.v.nc"))
        w, t = last[]
        @test s.t[end] ≈ t rtol = 1e-6                                              # (Float32 in the file)
        @test s["Vz", length(s.t)] ≈ w.fields.V[3][:, :, end] rtol = 1e-6        # the free surface: the top nodes
        xy = read_snapshots(joinpath(dir, "swpc.3d.xy.v.nc"))
        air = isnan.(xy["rho"])                                                  # above the topography
        @test 0 < count(air) < length(air) && all(iszero, xy["Vz", length(xy.t)][air])
        @test all(>(0), s["max-A"])
        # 2D: the model resampled at regular heights
        topo2(x) = 1.0 * exp(-x^2 / 10)
        mesh = curvilinear_mesh(range(-6, 6, length=33), [topo2]; dz=0.4, bottom=-8)
        o = ones(size(mesh.x.val))
        dir = mktempdir()
        simulate(addfield(mesh, (; rho=2600 .* o, vp=5.5 .* o, vs=3.2 .* o)); kw..., sources=[ForceSource(0.0, 0.0, -3.0; fz=1e14)],
                 snapshot_every=20, snapshot_dir=dir, snapshots=Snapshots(xz=true, quantities=(:v,)))
        s = read_snapshots(joinpath(dir, "swpc.psv.xz.v.nc"))
        @test first.(s.axes) == ("x", "z") && maximum(abs, s["Vz", length(s.t)]) > 0
    end
    cvpart(2) && @testset "checkpoint and restart" begin
        topoc(x) = 1.2 * exp(-x^2 / 12)
        mesh = curvilinear_mesh(range(-8, 8, length=49), [topoc]; dz=0.33, bottom=-10)
        o = ones(size(mesh.x.val))
        m = addfield(mesh, (; rho=2600 .* o, vp=5.5 .* o, vs=3.2 .* o, Qp=100 .* o, Qs=50 .* o))
        kw = (; tmax=2.0, sources=[DoubleCoupleSource(-2.0, 0.0, -5.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0)],
              stations=[Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -6:3:6], verbose=false)
        ref = simulate(m; kw...)
        f = joinpath(mktempdir(), "ck")
        @test_throws ErrorException simulate(m; kw..., checkpoint=f, checkpoint_every=30, snapshot_every=70,
                                             callback=(w, t) -> t > 0.5 && error("interrupted"))
        r = simulate(m; kw..., checkpoint=f, checkpoint_every=30, restart=true)
        @test r.v == ref.v && r.u == ref.u && r.stress == ref.stress
    end
    cvpart(2) && @testset "Cerjan sponge: misfit gradient against finite differences" begin
        mesh = curvilinear_mesh(range(-8, 8, length=49), [x -> 1.2 * exp(-x^2 / 12)]; dz=0.33, bottom=-10)
        X, Z = mesh.x.val, mesh.z.val
        o = ones(size(X))
        base = (; rho=2600 .* o, vp=5.5 .* o, vs=3.2 .* o, Qp=100 .* o, Qs=50 .* o)
        srcs = [ForceSource(7.8, 0.0, -9.7; fz=1e14, fx=5e13, trise=1.0)]          # (its stencil reaches the damped nodes)
        sts = [Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -6:3:6]
        r0 = simulate(addfield(mesh, base); tmax=0.05, sources=srcs, T=Float64, verbose=false)
        kw = (; dt=r0.t[2] - r0.t[1], tmax=3.0, sources=srcs, T=Float64, absorber=:cerjan, na=6)
        obs = simulate(addfield(mesh, merge(base, (; vs=base.vs .* 0.97))); kw..., stations=sts, verbose=false)
        J, g, _ = misfit_gradient(addfield(mesh, base), obs; kw...)
        Jof(m) = L2Misfit()(simulate(m; kw..., stations=sts, verbose=false).v, obs.v, obs.t)[1]
        δ = 0.05 .* exp.(-((X .- 7.5) .^ 2 .+ (Z .+ 9) .^ 2) ./ 2)                   # in the sponge
        for f in (:vs, :vp)
            fd = (Jof(addfield(mesh, merge(base, (; f => base[f] .+ 1e-3 .* δ)))) - Jof(addfield(mesh, merge(base, (; f => base[f] .- 1e-3 .* δ))))) / 2e-3
            @test sum(g.fields[f] .* δ) ≈ fd rtol = 1e-6
        end
    end
    cvpart(2) && @testset "PML: fewer reflections; misfit gradient and Born against finite differences" begin
        # sides and bottom: a flat model against one 4 times as wide and deep with the same node spacing (h = 0.1 km)
        P6 = SW.SBP_P[6]
        Dz(nz) = 0.1 * (2P6 + nz - 11)
        Lx(nx) = 0.1 * (2P6 + nx - 11) / 2
        mkf(nx, nz) = (D = Dz(nz); mesh = curvilinear_mesh(range(-Lx(nx), Lx(nx), length=nx), [x -> 0.0]; dz=D / (nz - 1) * 1.0000001, bottom=-D);
                       o = ones(size(mesh.x.val)); addfield(mesh, (; rho=2600 .* o, vp=4.0 .* o, vs=2.3 .* o)))
        src = DoubleCoupleSource(3.0, 0.0, -3.0; Mw=3.0, strike=0, dip=45, rake=90, trise=0.5)
        sts = [[Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in (0, 3, 5)]; Station("d", 4.0, 0.0, -4.0)]
        r0 = simulate(mkf(161, 81); grid=:curvilinear, tmax=0.05, sources=src, T=Float64, verbose=false)
        kw = (; grid=:curvilinear, dt=0.95(r0.t[2] - r0.t[1]), tmax=10.0, sources=src, stations=sts, T=Float64, verbose=false)
        ref = simulate(mkf(641, 321); kw..., absorber=:impedance)
        err(r) = maximum(n -> norm(r.v[:, :, n] .- ref.v[:, :, n]) / norm(ref.v[:, :, n]), eachindex(sts))
        ei, ep = err(simulate(mkf(161, 81); kw..., absorber=:impedance)), err(simulate(mkf(161, 81); kw..., absorber=:pml))
        @test ep < 0.01 && ei > 10ep                                              # (0.7 % against 17 %)
        em = err(simulate(mkf(161, 81); kw..., absorber=:mpml))
        @test ep < em < 0.03                                                      # (M-PML, ratio 0.1: 1.7 %)
        # gradient and Born (2D, attenuation, an interface; perturbations in the layers)
        mesh = curvilinear_mesh(range(-8, 8, length=61), [x -> 1.2 * exp(-x^2 / 12), x -> -4.0 + 0.6 * sin(2π * x / 10)]; dz=0.25, bottom=-10)
        X, Z = mesh.x.val, mesh.z.val
        low = Z .< -4.0 .+ 0.6 .* sin.(2π .* X ./ 10)
        o = ones(size(X))
        base = (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2), Qp=100 .* o, Qs=50 .* o)
        srcs = [DoubleCoupleSource(-2.0, 0.0, -5.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0), ForceSource(6.0, 0.0, -9.0; fz=1e14, trise=1.0)]
        sts = [[Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -6:3:6]; Station("d", 7.0, 0.0, -9.0)]
        r0 = simulate(addfield(mesh, base); tmax=0.05, sources=srcs, T=Float64, verbose=false)
        kw = (; dt=r0.t[2] - r0.t[1], tmax=3.0, sources=srcs, T=Float64, absorber=:pml, na=10)
        obs = simulate(addfield(mesh, merge(base, (; vs=base.vs .* 0.97))); kw..., stations=sts, verbose=false)
        J, g, sg = misfit_gradient(addfield(mesh, base), obs; kw..., checkpoint_steps=11)
        Jof(m) = L2Misfit()(simulate(m; kw..., stations=sts, verbose=false).v, obs.v, obs.t)[1]
        bump(c, s) = @. exp(-((X - c[1])^2 + (Z - c[2])^2) / s)
        for (f, δ) in ((:vs, 0.05 .* bump((7.3, -3), 1)), (:vp, 0.05 .* bump((0.5, -9.4), 1)), (:rho, 50 .* bump((7.3, -9.4), 1)), (:Qs, 5 .* bump((-7.3, -3), 1)))
            fd = (Jof(addfield(mesh, merge(base, (; f => base[f] .+ 1e-3 .* δ)))) - Jof(addfield(mesh, merge(base, (; f => base[f] .- 1e-3 .* δ))))) / 2e-3
            @test sum(g.fields[f] .* δ) ≈ fd rtol = 1e-6
        end
        δv = 0.05 .* bump((7.3, -3), 1)
        _, δd = born(addfield(mesh, base), addfield(mesh, (; vs=δv)); kw..., stations=sts)
        P = simulate(addfield(mesh, merge(base, (; vs=base.vs .+ 1e-3 .* δv))); kw..., stations=sts, verbose=false)
        M = simulate(addfield(mesh, merge(base, (; vs=base.vs .- 1e-3 .* δv))); kw..., stations=sts, verbose=false)
        @test maximum(abs, δd.v .- (P.v .- M.v) ./ 2e-3) < 1e-6 * maximum(abs, δd.v)
    end
    cvpart(5) && @testset "multiaxial PML (absorber = :mpml)" begin
        # the reproducer of issue #6, coarse: under a soft surface layer the classical PML grows exponentially, the M-PML decays
        mesh = curvilinear_mesh(range(0, 10, length=101), [x -> 0.0, x -> -0.4]; dz=0.1, bottom=-3.0)
        soft = mesh.z.val .>= -0.4 - 1e-9
        m = addfield(mesh, (; rho=ifelse.(soft, 2000.0, 2700.0), vp=ifelse.(soft, 1.6, 5.8), vs=ifelse.(soft, 0.35, 3.35)))
        kw = (; grid=:curvilinear, tmax=100.0, sources=MomentTensorSource(5.0, 0.0, -1.0, 1e15, (1.0, 0.0, -1.0, 0.0, 1.0, 0.0); trise=1.5),
              stations=[Station("pml", 9.75, 0.0, 0.0; surface=true), Station("in", 7.0, 0.0, 0.0; surface=true)], record_every=10,
              verbose=false, wavefield=false, T=Float64)
        growth(r) = maximum(abs, r.v[r.t .>= 80, :, :]) / maximum(abs, r.v[r.t .< 20, :, :])     # last 20 s / first 20 s
        @test growth(simulate(m; kw..., absorber=:pml)) > 1e3
        @test growth(simulate(m; kw..., absorber=:mpml)) < 0.3          # (0.11: the soft layer reverberates, slowly decaying)
        @test_throws "mpml_ratio" simulate(m; kw..., tmax=0.1, absorber=:mpml, mpml_ratio=1.5)
        # gradient (2D, attenuation, SH too): perturbations in a corner of the layers and in the bottom layer
        mesh = curvilinear_mesh(range(-8, 8, length=61), [x -> 1.2 * exp(-x^2 / 12), x -> -4.0 + 0.6 * sin(2π * x / 10)]; dz=0.25, bottom=-10)
        X, Z = mesh.x.val, mesh.z.val
        low = Z .< -4.0 .+ 0.6 .* sin.(2π .* X ./ 10)
        o = ones(size(X))
        base = (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2), Qp=100 .* o, Qs=50 .* o)
        srcs = [DoubleCoupleSource(-2.0, 0.0, -5.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0), ForceSource(6.0, 0.0, -9.0; fy=1e14, fz=1e14, trise=1.0)]
        sts = [[Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -6:3:6]; Station("d", 7.0, 0.0, -9.0)]
        r0 = simulate(addfield(mesh, base); tmax=0.05, sources=srcs, T=Float64, verbose=false)
        bump(c, s) = @. exp(-((X - c[1])^2 + (Z - c[2])^2) / s)
        for wave in (:psv, :sh)
            kw = (; dt=r0.t[2] - r0.t[1], tmax=3.0, sources=srcs, T=Float64, absorber=:mpml, mpml_ratio=0.2, na=10, wave)
            obs = simulate(addfield(mesh, merge(base, (; vs=base.vs .* 0.97))); kw..., stations=sts, verbose=false)
            J, g, _ = misfit_gradient(addfield(mesh, base), obs; kw...)
            Jof(m) = L2Misfit()(simulate(m; kw..., stations=sts, verbose=false).v, obs.v, obs.t)[1]
            for (f, δ) in ((:vs, 0.05 .* bump((7.3, -9.4), 1)), (:rho, 50 .* bump((0.5, -9.4), 1)))
                fd = (Jof(addfield(mesh, merge(base, (; f => base[f] .+ 1e-3 .* δ)))) - Jof(addfield(mesh, merge(base, (; f => base[f] .- 1e-3 .* δ))))) / 2e-3
                @test sum(g.fields[f] .* δ) ≈ fd rtol = 1e-6
            end
        end
        # 3D: a model and a source symmetric under x <-> y give symmetric seismograms (the damping of every part); gradient
        mesh = curvilinear_mesh(range(-5, 5, length=29), range(-5, 5, length=29), [(x, y) -> 0.5 * exp(-(x^2 + y^2) / 8)]; dz=0.4, bottom=-7)
        o = ones(size(mesh.x.val))
        m3 = addfield(mesh, (; rho=2600 .* o, vp=5.5 .* o, vs=3.2 .* o))
        src = MomentTensorSource(-1.5, -1.5, -2.0, 1e15, (1.0, 1.0, 0.5, 0.3, 0.3, 0.2); trise=0.5)
        st = [Station("a", 4.5, 2.0, 0.0; surface=true), Station("b", 2.0, 4.5, 0.0; surface=true)]
        r3 = simulate(m3; grid=:curvilinear, tmax=4.0, sources=src, stations=st, T=Float64, absorber=:mpml, mpml_ratio=0.2, na=6, verbose=false)
        @test maximum(abs, r3.v[:, 1, 1] .- r3.v[:, 2, 2]) < 1e-10 * maximum(abs, r3.v) &&
              maximum(abs, r3.v[:, 3, 1] .- r3.v[:, 3, 2]) < 1e-10 * maximum(abs, r3.v)
        X3, Y3, Z3 = mesh.x.val, mesh.y.val, mesh.z.val
        kw = (; dt=r3.t[2] - r3.t[1], tmax=3.0, sources=src, T=Float64, absorber=:mpml, mpml_ratio=0.2, na=6)
        sts3 = [Station("s$x$y", Float64(x), Float64(y), 0.0; surface=true) for x in -3:3:3 for y in (-3, 3)]
        obs = simulate(addfield(mesh, (; rho=2600 .* o, vp=5.5 .* o, vs=3.1 .* o)); kw..., stations=sts3, verbose=false)
        J, g, _ = misfit_gradient(m3, obs; kw...)
        Jof3(m) = L2Misfit()(simulate(m; kw..., stations=sts3, verbose=false).v, obs.v, obs.t)[1]
        δ = 0.05 .* exp.(-((X3 .- 4.5) .^ 2 .+ (Y3 .- 4) .^ 2 .+ (Z3 .+ 6) .^ 2) ./ 2)                   # in a corner, at the bottom
        fd = (Jof3(addfield(mesh, (; rho=2600 .* o, vp=5.5 .* o, vs=3.2 .* o .+ 1e-3 .* δ))) -
              Jof3(addfield(mesh, (; rho=2600 .* o, vp=5.5 .* o, vs=3.2 .* o .- 1e-3 .* δ)))) / 2e-3
        @test sum(g.fields.vs .* δ) ≈ fd rtol = 1e-6
    end
    cvpart(2) && @testset "fluid–solid interfaces (oceans)" begin
        # 2D P-SV: an ocean over a flat seafloor (the staircase of the staggered grid exact), against the staggered grid at 25 m
        mat(z) = z > 0 ? (1.0, 0.0, 0.0) : z > -2.0 - 1e-9 ? (1000.0, 1.5, 0.0) : (2700.0, 5.0, 2.9)
        fl(F) = (; rho=getindex.(F, 1), vp=getindex.(F, 2), vs=getindex.(F, 3))
        src = MomentTensorSource(0.5, 0.0, -4.5, 1e15, (1.0, 0.5, -1.0, 0.0, 0.7, 0.0); trise=1.0)
        st = [Station("water", 2.0, 0.0, -0.5), Station("seafloor", -3.0, 0.0, -2.1), Station("solid", 4.0, 0.0, -4.0)]
        mesh = curvilinear_mesh(range(-9, 9, length=181), [x -> 0.0, x -> -2.0]; dz=0.1, bottom=-9)
        ocean = addfield(mesh, fl(mat.(mesh.z.val)))
        rc = simulate(ocean; grid=:curvilinear, tmax=5.05, sources=src, stations=st, T=Float64, verbose=false, absorber=:pml)
        dx = 0.025
        X, Y, Z = xyz_grid(range(-9 + dx / 2, 9, step=dx), 0, range(-9 + dx / 2, 0.5, step=dx))
        rs = simulate(CartData(X, Y, Z, fl(mat.(Z))); dt=0.04dx, nt=round(Int, 5 / 0.04dx), sources=src, stations=st, interpolation=:sinc,
                      T=Float64, verbose=false)
        at(t, u) = [τ >= t[end] ? u[end] : (j = searchsortedlast(t, τ); j == 0 ? 0.0 : u[j] + (u[j+1] - u[j]) * (τ - t[j]) / (t[2] - t[1])) for τ in 0:0.01:4.9]
        for k in 1:3, c in 1:2                                      # (measured: 0.04–0.2 %)
            a, b = at(rc.t, rc.u[:, c, k]), at(rs.t .+ 0.04dx, rs.u[:, c, k])
            @test sqrt(sum(abs2, a .- b) / sum(abs2, b)) < 0.01
        end
        @test all(isfinite, rc.strain)
        # SH: no motion in the fluid, the seafloor free
        r = simulate(ocean; grid=:curvilinear, tmax=3.0, sources=ForceSource(0.5, 0.0, -4.5; fy=1e14, trise=1.0), stations=st, verbose=false, wave=:sh)
        @test maximum(abs, r.v[:, 1, 1]) == 0 && maximum(abs, r.v[:, 1, 3]) > 0 && all(isfinite, r.strain)
        # fluid regions: whole blocks
        part = addfield(mesh, fl([z > 0 ? (1.0, 0.0, 0.0) : z > -2.0 - 1e-9 && x < 0 ? (1000.0, 1.5, 0.0) : (2700.0, 5.0, 2.9) for (x, z) in zip(mesh.x.val, mesh.z.val)]))
        @test_throws "part fluid" simulate(part; grid=:curvilinear, tmax=0.1, sources=src, verbose=false)
        # gradients: a sloping seafloor, attenuation (P-SV, SH; 3D with the PML)
        stable_dt(m, srcs) = (r = simulate(m; grid=:curvilinear, tmax=0.05, sources=srcs, T=Float64, verbose=false); r.t[2] - r.t[1])
        bathy(x) = -2.0 + 0.5tanh(x / 3)
        mesh = curvilinear_mesh(range(-8, 8, length=61), [x -> 0.0, bathy]; dz=0.25, bottom=-8)
        X, Z = mesh.x.val, mesh.z.val
        wet = Z .> bathy.(X) .- 1e-9
        base = (; rho=ifelse.(wet, 1000.0, 2700.0), vp=ifelse.(wet, 1.5, 5.5), vs=ifelse.(wet, 0.0, 3.2), Qp=100 .+ 0 .* X, Qs=50 .+ 0 .* X)
        srcs = [DoubleCoupleSource(-2.0, 0.0, -4.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0), ForceSource(3.0, 0.0, -6.0; fy=1e14, fz=1e14, trise=1.0)]
        sts = [[Station("w$x", Float64(x), 0.0, -0.5) for x in -6:3:6]; Station("sf", 1.0, 0.0, bathy(1.0) - 0.3)]
        bump(c) = @. exp(-((X - c[1])^2 + (Z - c[2])^2))
        for wave in (:psv, :sh)
            kw = (; dt=stable_dt(addfield(mesh, base), srcs), tmax=3.0, sources=srcs, T=Float64, wave)
            obs = simulate(addfield(mesh, merge(base, (; vs=base.vs .* 0.97, vp=base.vp .* ifelse.(wet, 1.02, 1.0)))); kw..., stations=sts, verbose=false)
            J, g, _ = misfit_gradient(addfield(mesh, base), obs; kw...)
            Jof(m) = L2Misfit()(simulate(m; kw..., stations=sts, verbose=false).v, obs.v, obs.t)[1]
            for (f, δ) in ((:vs, 0.05 .* bump((0.5, -2.6)) .* .!wet), (:vp, 0.05 .* bump((-1.0, -1.0)) .* wet), (:rho, 50 .* bump((0.5, -2.0))))
                wave === :sh && f === :vp && continue
                fd = (Jof(addfield(mesh, merge(base, (; f => base[f] .+ 1e-3 .* δ)))) - Jof(addfield(mesh, merge(base, (; f => base[f] .- 1e-3 .* δ))))) / 2e-3
                @test sum(g.fields[f] .* δ) ≈ fd rtol = 1e-6
            end
        end
        bathy3(x, y) = -1.6 + 0.4tanh((x + 0.5y) / 2)
        mesh = curvilinear_mesh(range(-5, 5, length=29), range(-5, 5, length=29), [(x, y) -> 0.0, bathy3]; dz=0.3, bottom=-6)
        X3, Y3, Z3 = mesh.x.val, mesh.y.val, mesh.z.val
        wet = Z3 .> bathy3.(X3, Y3) .- 1e-9
        base = (; rho=ifelse.(wet, 1000.0, 2700.0), vp=ifelse.(wet, 1.5, 5.5), vs=ifelse.(wet, 0.0, 3.2))
        src3 = MomentTensorSource(-1.0, 0.5, -3.0, 1e15, (1.0, 0.7, 0.5, 0.3, 0.4, 0.2); trise=0.8)
        sts3 = [[Station("w$x$y", Float64(x), Float64(y), -0.4) for x in -3:3:3 for y in (-3, 3)]; Station("sf", 1.0, -1.0, bathy3(1.0, -1.0) - 0.3)]
        kw = (; dt=stable_dt(addfield(mesh, base), [src3]), tmax=3.0, sources=src3, T=Float64, absorber=:pml, na=6)
        obs = simulate(addfield(mesh, merge(base, (; vs=base.vs .* 0.97))); kw..., stations=sts3, verbose=false)
        J, g, _ = misfit_gradient(addfield(mesh, base), obs; kw...)
        Jof3(m) = L2Misfit()(simulate(m; kw..., stations=sts3, verbose=false).v, obs.v, obs.t)[1]
        δ = 0.05 .* exp.(-((X3 .+ 1) .^ 2 .+ (Y3 .- 1) .^ 2 .+ (Z3 .+ 0.8) .^ 2)) .* wet                        # vp of the water
        fd = (Jof3(addfield(mesh, merge(base, (; vp=base.vp .+ 1e-3 .* δ)))) - Jof3(addfield(mesh, merge(base, (; vp=base.vp .- 1e-3 .* δ))))) / 2e-3
        @test sum(g.fields.vp .* δ) ≈ fd rtol = 1e-6
    end
    cvpart(2) && @testset "the mesh of GMG (curvilinear_grid with SBP spacing)" begin
        if isdefined(GeophysicalModelGenerator, :curvilinear_grid)              # (GMG ≥ 0.10.2)
            topog(x) = 1.2 * exp(-x^2 / 12)
            mohog(x) = -4.0 + 0.6 * sin(2π * x / 10)
            a = curvilinear_mesh(range(-8, 8, length=49), [topog, mohog]; dz=0.33, bottom=-10)
            b = curvilinear_grid(sbp_nodes(-8, 8, 49), 0, (topog, mohog, -10.0); dz=0.33, spacing=:sbp)
            @test size(a) == size(b) && a.x.val == b.x.val && maximum(abs, a.z.val .- b.z.val) < 1e-12
            a3 = curvilinear_mesh(range(-6, 6, length=33), range(-5, 5, length=29), [(x, y) -> exp(-(x^2 + y^2) / 10)]; dz=0.4, bottom=-8)
            b3 = curvilinear_grid(sbp_nodes(-6, 6, 33), sbp_nodes(-5, 5, 29), ((x, y) -> exp(-(x^2 + y^2) / 10), -8.0); dz=0.4, spacing=:sbp)
            @test size(a3) == size(b3) && maximum(abs, a3.z.val .- b3.z.val) < 1e-12
            o = ones(size(b.x.val))
            m = addfield(b, (; rho=2600 .* o, vp=5.5 .* o, vs=3.2 .* o))                # (with GMG's field Z)
            kw = (; tmax=1.0, sources=[ForceSource(0.0, 0.0, -3.0; fz=1e14)], stations=[Station("s", 1.0, 0.0, 0.0; surface=true)], verbose=false)
            @test simulate(m; kw...).v == simulate(addfield(a, (; rho=2600 .* o, vp=5.5 .* o, vs=3.2 .* o)); kw...).v
            @test maximum(abs, born(m, addfield(b, (; vs=0.1 .* o)); kw...)[2].v) > 0
        end
    end
    cvpart(2) && @testset "DistributedModel (columns built per process), also from GMG" begin
        topod(x) = 1.2 * exp(-x^2 / 12)
        mohod(x) = -4.0 + 0.6 * sin(2π * x / 10)
        mesh = curvilinear_mesh(range(-8, 8, length=49), [topod, mohod]; dz=0.33, bottom=-10)
        X, Z = mesh.x.val, mesh.z.val
        low = Z .< mohod.(X)
        m = addfield(mesh, (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2), Qp=100 .* one.(X), Qs=50 .* one.(X)))
        kw = (; tmax=2.0, sources=[DoubleCoupleSource(-2.0, 0.0, -5.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0)],
              stations=[Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -6:3:6], verbose=false, absorber=:pml, na=8)
        dm = DistributedModel((ix, iy) -> merge(map(A -> A[ix, iy, :], m.fields), (; Z=Z[ix, iy, :])), X[:, 1, 1], [0.0], size(m)[3])
        @test sprint(show, dm) == "DistributedModel of 49×1×$(size(m)[3]) nodes (curvilinear)"
        r1, r2 = simulate(m; kw...), simulate(dm; kw..., wavefield=true)
        @test r1.v == r2.v && r1.wavefield.fields.V[3] == r2.wavefield.fields.V[3]
        if isdefined(GeophysicalModelGenerator, :curvilinear_grid)          # pieces from GMG (a fixed number of cells per layer)
            xs = sbp_nodes(-8, 8, 49)
            nz1 = count(<=(mohod(0.0) + 1e-9), Z[25, 1, :]) - 1                  # cells below the Moho
            gmgdm = DistributedModel(xs, [0.0], size(m)[3]) do ix, iy
                g = curvilinear_grid(xs[ix], 0, (topod, mohod, -10.0), (size(m)[3] - 1 - nz1, nz1); spacing=:sbp)
                lw = g.z.val .< mohod.(g.x.val)
                addfield(g, (; rho=ifelse.(lw, 2900.0, 2600.0), vp=ifelse.(lw, 6.5, 5.5), vs=ifelse.(lw, 3.75, 3.2), Qp=100 .* one.(lw), Qs=50 .* one.(lw)))
            end
            @test simulate(gmgdm; kw...).v ≈ r1.v rtol = 1e-10
        end
        @test_throws "have size" simulate(DistributedModel((ix, iy) -> (; Z=Z[ix, iy, 1:end-1], rho=m.fields.rho[ix, iy, 1:end-1]), X[:, 1, 1], [0.0], size(m)[3]); kw...)
    end
    cvpart(2) && @testset "snapshots of divergence and rotation (:ps)" begin
        # 2D, a hill and an interface: against centred differences of the velocity on the plane (away from the interface)
        topop(x) = 1.0 * exp(-x^2 / 8)
        mohop(x) = -6.0 + 0.5 * sin(2π * x / 12)
        mesh = curvilinear_mesh(range(-15, 15, length=301), [topop, mohop]; dz=0.1, bottom=-15)
        X, Z = mesh.x.val, mesh.z.val
        low = Z .< mohop.(X)
        m = addfield(mesh, (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 4.0), vs=ifelse.(low, 3.75, 2.3)))
        dir = mktempdir()
        simulate(m; tmax=3.6, sources=DoubleCoupleSource(2.0, 0.0, -4.0; Mw=3.0, strike=0, dip=45, rake=90, trise=1.0), T=Float64,
                 verbose=false, absorber=:pml, snapshot_every=200, snapshot_dir=dir, snapshots=Snapshots(xz=true, quantities=(:v, :ps)))
        v, p = read_snapshots(joinpath(dir, "swpc.psv.xz.v.nc")), read_snapshots(joinpath(dir, "swpc.psv.xz.ps.nc"))
        @test p.variables ⊇ ["divergence", "rotation"]
        x, d = v.axes[1][2], v.axes[2][2]
        k = length(v.t)
        Vx, Vz, D, R = v["Vx", k], v["Vz", k], p["divergence", k], p["rotation", k]
        I = [(i, j) for i in 20:length(x)-20, j in 2:length(d)-1 if !iszero(Vx[i, j-1]) && -d[j] < topop(x[i]) - 0.5 && abs(-d[j] - mohop(x[i])) > 0.5]
        ∂x(A, i, j) = (A[i+1, j] - A[i-1, j]) / (1e3 * (x[i+1] - x[i-1]))
        ∂z(A, i, j) = -(A[i, j+1] - A[i, j-1]) / (1e3 * (d[j+1] - d[j-1]))             # (z up; the axis is depth)
        dfd, rfd = [∂x(Vx, i, j) + ∂z(Vz, i, j) for (i, j) in I], [∂z(Vx, i, j) - ∂x(Vz, i, j) for (i, j) in I]
        @test norm([D[i, j] for (i, j) in I] - dfd) < 0.03norm(dfd)                       # (2 %: the error of the differences)
        @test norm([R[i, j] for (i, j) in I] - rfd) < 0.03norm(rfd)
    end
    cvpart(1) && @testset "SH waves: against the staggered solver, gradient and Born against finite differences" begin
        # flat half-space with attenuation and VTI (γ): seismograms at the surface and stresses at depth
        src = DoubleCoupleSource(-2.0, 0.0, -5.0; Mw=3.0, strike=90, dip=60, rake=0, trise=1.0)
        stations = [[Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in (2, 5, 8)]; Station("d", 4.0, 0.0, -3.0)]
        mat, th = (; vp=4.0, vs=2.3, rho=2500.0, Q=50.0), (; epsilon=0.1, delta=0.05, gamma=0.15)
        mesh = curvilinear_mesh(range(-20, 20, length=401), [x -> 0.0]; dz=0.1, bottom=-30)
        o = ones(size(mesh.x.val))
        cm = addfield(mesh, merge((; rho=mat.rho .* o, vp=mat.vp .* o, vs=mat.vs .* o, Qp=2mat.Q .* o, Qs=mat.Q .* o), map(v -> v .* o, th)))
        dx = 0.05
        cst = [s.surface ? Station(s.name, s.x, 0.0, -dx / 2) : s for s in stations]
        dir = mktempdir()
        rc = simulate(cm; grid=:curvilinear, wave=:sh, tmax=8.0, sources=src, stations=cst, T=Float64, verbose=false, snapshot_every=400,
                      snapshot_dir=dir, snapshots=Snapshots(xz=true, quantities=(:v, :u)))
        X, Y, Z = xyz_grid(-20+dx/2:dx:20, 0, -30+dx/2:dx:2dx)
        air = Z .> 0
        sm = CartData(X, Y, Z, merge((; rho=ifelse.(air, 1.0, mat.rho), vp=ifelse.(air, 0.0, mat.vp), vs=ifelse.(air, 0.0, mat.vs),
                                        Qp=ifelse.(air, 10.0, 2mat.Q), Qs=ifelse.(air, 10.0, mat.Q)), map(v -> ifelse.(air, 0.0, v), th)))
        rs = simulate(sm; wave=:sh, dt=0.004, nt=2000, sources=src, stations, interpolation=:sinc, T=Float64, verbose=false)
        @test rc.components == rs.components == (:y,) && rc.tensor_components == rs.tensor_components
        at(r, u) = [(j = clamp(searchsortedlast(r.t, τ), 1, length(r.t) - 1); u[j] + (u[j+1] - u[j]) * (τ - r.t[j]) / (r.t[j+1] - r.t[j])) for τ in 0.05:0.01:7.9]
        for n in 1:4
            @test norm(at(rc, rc.v[:, 1, n]) - at(rs, rs.v[:, 1, n])) < 0.02norm(at(rs, rs.v[:, 1, n]))         # (0.6 %)
        end
        for c in 1:2
            @test norm(at(rc, rc.stress[:, c, 4]) - at(rs, rs.stress[:, c, 4])) < 0.02norm(at(rs, rs.stress[:, c, 4]))
        end
        @test "Vy" in read_snapshots(joinpath(dir, "swpc.sh.xz.v.nc")).variables
        # gradient (topography, interface, attenuation, VTI, PML) and Born
        topos(x) = 1.2 * exp(-x^2 / 12)
        mohos(x) = -4.0 + 0.6 * sin(2π * x / 10)
        mesh = curvilinear_mesh(range(-8, 8, length=61), [topos, mohos]; dz=0.25, bottom=-10)
        X, Z = mesh.x.val, mesh.z.val
        low = Z .< mohos.(X)
        base = (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2), Qp=ifelse.(low, 300.0, 60.0),
                Qs=ifelse.(low, 150.0, 30.0), epsilon=ifelse.(low, 0.05, 0.15), delta=ifelse.(low, 0.02, 0.06), gamma=ifelse.(low, 0.03, 0.1))
        srcs = [DoubleCoupleSource(-2.03, 0.0, -4.71; Mw=4.0, strike=90, dip=60, rake=20, trise=1.0), ForceSource(2.07, 0.0, -2.33; fy=1e14, trise=0.8)]
        sts = [[Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -6:3:6]; Station("d", 0.3, 0.0, -6.0)]
        r0 = simulate(addfield(mesh, base); wave=:sh, tmax=0.1, sources=srcs, T=Float64, verbose=false)
        kw = (; wave=:sh, dt=r0.t[2] - r0.t[1], tmax=3.0, sources=srcs, T=Float64, absorber=:pml, na=10)
        obs = simulate(addfield(mesh, merge(base, (; vs=base.vs .* 0.97, Qs=base.Qs .* 1.3))); kw..., stations=sts, verbose=false)
        J, g, sg = misfit_gradient(addfield(mesh, base), obs; kw..., checkpoint_steps=13)
        Jof(m) = L2Misfit()(simulate(m; kw..., stations=sts, verbose=false).v, obs.v, obs.t)[1]
        bump(c, s) = @. exp(-((X - c[1])^2 + (Z - c[2])^2) / s)
        for (f, δ) in ((:vs, 0.08 .* bump((2, 0.2), 3)), (:rho, 50 .* bump((0.5, -2), 4)), (:gamma, 0.05 .* bump((1, -1), 4)),
                       (:Qs, 5 .* bump((-1, -2), 4)), (:vs, 0.05 .* bump((-7.3, -5), 1)))
            fd = (Jof(addfield(mesh, merge(base, (; f => base[f] .+ 1e-3 .* δ)))) - Jof(addfield(mesh, merge(base, (; f => base[f] .- 1e-3 .* δ))))) / 2e-3
            @test sum(g.fields[f] .* δ) ≈ fd rtol = 1e-5
        end
        @test all(iszero, g.fields.vp)                                                   # (SH: no P waves)
        Js(ss) = L2Misfit()(simulate(addfield(mesh, base); kw..., sources=ss, stations=sts, verbose=false).v, obs.v, obs.t)[1]
        fdx(f) = (e = 1e-4; (Js(f(e)) - Js(f(-e))) / 2e)
        ms, fs = srcs
        @test sg[1].M[4] ≈ fdx(e -> [MomentTensorSource(ms.x, 0.0, ms.z, ms.M0, ms.M .+ (0, 0, 0, e, 0, 0); trise=ms.trise), fs]) / ms.M0 rtol = 1e-6
        @test sg[2].F[2] ≈ fdx(e -> [ms, ForceSource(fs.x, 0.0, fs.z; fy=fs.F[2] + 1e13e, trise=fs.trise)]) / 1e13 rtol = 1e-6
        δv = 0.08 .* bump((2, 0.2), 3)
        _, δd = born(addfield(mesh, base), addfield(mesh, (; vs=δv)); kw..., stations=sts)
        P = simulate(addfield(mesh, merge(base, (; vs=base.vs .+ 1e-3 .* δv))); kw..., stations=sts, verbose=false)
        M = simulate(addfield(mesh, merge(base, (; vs=base.vs .- 1e-3 .* δv))); kw..., stations=sts, verbose=false)
        @test maximum(abs, δd.v .- (P.v .- M.v) ./ 2e-3) < 1e-6 * maximum(abs, δd.v)
    end
    cvpart(2) && @testset "TTI: tilt 0 = VTI, tilt 90° = VTI with the axes swapped (2D P-SV, SH, 3D), staggered grid: error" begin
        # a homogeneous medium, source and receivers on nodes, equal spacing in all directions, before any boundary wave:
        # tilting the axis to x (y) equals VTI with x (y) and z swapped (the interior stencils are the same in all directions)
        th = (; rho=2500.0, vp=4.0, vs=2.3, epsilon=0.25, delta=0.1, gamma=0.2, Qp=80.0, Qs=40.0)
        rel(a, b) = maximum(abs, a - b) / maximum(abs, b)
        n, L = 61, 6.0
        mesh = curvilinear_mesh(range(-L, L, length=n), [x -> 0.0]; dz=2L / (n - 1), bottom=-2L)
        X, Z = mesh.x.val[:, 1, :], mesh.z.val[:, 1, :]
        x0, z0, h = X[31, 31], Z[31, 31], X[32, 31] - X[31, 31]
        @test Z[31, 32] - z0 ≈ h
        o = ones(size(mesh.x.val))
        med(; kw...) = addfield(mesh, map(v -> v .* o, merge(th, values(kw))))
        offs = [(a, b) for a in (-4, 0, 3) for b in (-3, 0, 4) if (a, b) != (0, 0)]
        st(swap) = [Station("r$j", x0 + (swap ? b : a) * h, 0.0, z0 + (swap ? a : b) * h) for (j, (a, b)) in enumerate(offs)]
        run(m, f, sts; wave=:psv) = simulate(m; grid=:curvilinear, wave, dt=0.01, tmax=1.2, T=Float64, verbose=false, stations=sts,
                                             sources=ForceSource(x0, 0.0, z0; f..., trise=0.3, t0=0.3))
        v = run(med(), (; fz=1e15), st(false))
        @test run(med(tilt=0.0), (; fz=1e15), st(false)).v == v.v
        h90 = run(med(tilt=90.0), (; fx=1e15), st(true))
        @test rel(h90.v[:, 1, :], v.v[:, 2, :]) < 1e-6 && rel(h90.v[:, 2, :], v.v[:, 1, :]) < 1e-6
        sv = run(med(), (; fy=1e15), st(false); wave=:sh)
        @test run(med(tilt=0.0), (; fy=1e15), st(false); wave=:sh).v == sv.v
        @test rel(run(med(tilt=90.0), (; fy=1e15), st(true); wave=:sh).v, sv.v) < 1e-6
        @test_throws ErrorException simulate(med(azimuth=10.0); grid=:curvilinear, tmax=0.1, verbose=false, sources=ForceSource(x0, 0.0, z0; fz=1.0))
        # 3D: axis along x (tilt 90°, azimuth 0) and along y (azimuth 90°)
        n3, L3 = 31, 3.0
        mesh3 = curvilinear_mesh(range(-L3, L3, length=n3), range(-L3, L3, length=n3), [(x, y) -> 0.0]; dz=2L3 / (n3 - 1), bottom=-2L3)
        X3, Z3 = mesh3.x.val, mesh3.z.val
        p0, h3 = (X3[16, 16, 16], mesh3.y.val[16, 16, 16], Z3[16, 16, 16]), X3[17, 16, 16] - X3[16, 16, 16]
        o3 = ones(size(X3))
        med3(; kw...) = addfield(mesh3, map(v -> v .* o3, merge(th, values(kw))))
        d3 = [(2, -1, 3), (-3, 2, 1), (1, 3, -2), (0, 0, 3), (3, 0, 0)]
        st3(p) = [Station("r$j", (p0 .+ h3 .* d[collect(p)])...) for (j, d) in enumerate(d3)]
        run3(m, f, sts) = simulate(m; grid=:curvilinear, dt=0.02, tmax=0.9, T=Float64, verbose=false, stations=sts,
                                   sources=ForceSource(p0...; f..., trise=0.3, t0=0.3))
        v3 = run3(med3(), (; fz=1e15), st3((1, 2, 3)))
        @test rel(run3(med3(tilt=0.0, azimuth=37.0), (; fz=1e15), st3((1, 2, 3))).v, v3.v) < 1e-12   # (a rotation within the isotropy plane)
        hy = run3(med3(tilt=90.0, azimuth=90.0), (; fy=1e15), st3((1, 3, 2)))       # y <-> z (small domain: tails of boundary waves)
        @test rel(hy.v[:, [1, 3, 2], :], v3.v) < 1e-4
        # the staggered solver: not supported
        flat = CartData(xyz_grid(-1:0.5:1, 0, -1:0.5:0))
        sm = addfield(flat, map(v -> v .* ones(size(flat.x.val)), merge(th, (; tilt=10.0))))
        @test_throws ErrorException simulate(sm; dt=0.01, nt=2, verbose=false, sources=ForceSource(0.0, 0.0, -0.5; fz=1.0))
    end

    cvpart(1) && @testset "TTI: misfit gradient (tilt, azimuth; attenuation) against finite differences, Born" begin
        # (TTI with a PML: the teleseismic gradient below; SH: the same rotation, checked by hand)
        topog(x) = 1.2 * exp(-x^2 / 12)
        mohog(x) = -4.0 + 0.6 * sin(2π * x / 10)
        mesh = curvilinear_mesh(range(-8, 8, length=49), [topog, mohog]; dz=0.33, bottom=-10)
        X, Z = mesh.x.val, mesh.z.val
        low = Z .< mohog.(X)
        base = (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2), Qp=ifelse.(low, 300.0, 60.0),
                Qs=ifelse.(low, 150.0, 30.0), epsilon=ifelse.(low, 0.05, 0.15), delta=ifelse.(low, 0.02, 0.06), gamma=ifelse.(low, 0.03, 0.1),
                tilt=25 .* sin.(X ./ 3) .+ 10)
        srcs = [DoubleCoupleSource(-2.0, 0.0, -5.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0), ForceSource(2.0, 0.0, -2.5; fz=1e14, fy=1e14, trise=1.0)]
        sts = [[Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -6:3:6]; Station("d", 0.3, 0.0, -6.0)]
        r0 = simulate(addfield(mesh, base); tmax=0.1, sources=srcs, T=Float64, verbose=false)
        bump(c, s) = @. exp(-((X - c[1])^2 + (Z - c[2])^2) / s)
        for wave in (:psv,)
            kw = (; dt=r0.t[2] - r0.t[1], tmax=2.5, sources=srcs, T=Float64, wave)
            obs = simulate(addfield(mesh, merge(base, (; vs=base.vs .* (1 .- 0.04 .* bump((0.5, -1), 3)), tilt=base.tilt .+ 8 .* bump((-1, -2), 4))));
                           kw..., stations=sts, verbose=false)
            J, g, _ = misfit_gradient(addfield(mesh, base), obs; kw..., checkpoint_steps=17)
            @test haskey(g.fields, :tilt) && !haskey(g.fields, :azimuth)
            Jof(m) = L2Misfit()(simulate(m; kw..., stations=sts, verbose=false).v, obs.v, obs.t)[1]
            for (f, δ) in ((:tilt, 5 .* bump((0.5, -1.5), 4)), (:tilt, 5 .* bump((2, 0.3), 3)))
                ε = 1e-3
                fd = (Jof(addfield(mesh, merge(base, (; f => base[f] .+ ε .* δ)))) - Jof(addfield(mesh, merge(base, (; f => base[f] .- ε .* δ))))) / 2ε
                @test sum(g.fields[f] .* δ) ≈ fd rtol = 1e-6
            end
            if wave === :psv           # Born and the gradient are transposes (also ε, Q: the moduli in the frame of the axis)
                δ = (; tilt=6 .* bump((0.5, -2), 4), vs=0.08 .* bump((2, 0.2), 3), epsilon=0.05 .* bump((1, -1), 4), Qs=5 .* bump((1, -1), 4))
                b0, δd = born(addfield(mesh, base), addfield(mesh, δ); kw..., stations=sts)
                _, adj = L2Misfit()(b0.v, obs.v, obs.t)
                @test sum(adj .* δd.v) ≈ sum(k -> sum(g.fields[k] .* δ[k]), keys(δ)) rtol = 1e-10
            end
        end
        # 3D: tilt and azimuth
        mesh3 = curvilinear_mesh(range(-5, 5, length=26), range(-5, 5, length=26), [(x, y) -> 1.0 * exp(-(x^2 + y^2) / 10)]; dz=0.4, bottom=-7)
        X3, Y3, Z3 = mesh3.x.val, mesh3.y.val, mesh3.z.val
        o3 = ones(size(X3))
        base3 = (; rho=2700 .* o3, vp=6.0 .* o3, vs=3.4 .* o3, Qp=200 .* o3, Qs=80 .* o3, epsilon=0.15 .* o3, delta=0.05 .* o3, gamma=0.1 .* o3,
                 tilt=30 .+ 10 .* sin.(X3 ./ 3), azimuth=40 .+ 20 .* cos.(Y3 ./ 3))
        srcs3 = [DoubleCoupleSource(-1.0, 0.5, -5.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0)]
        sts3 = [Station("s$x$y", Float64(x) + 0.1, Float64(y) - 0.1, 0.0; surface=true) for x in -3:2:3 for y in (-3, 0, 3)]
        r3 = simulate(addfield(mesh3, base3); tmax=0.05, sources=srcs3, T=Float64, verbose=false)
        kw3 = (; dt=r3.t[2] - r3.t[1], tmax=2.0, sources=srcs3, T=Float64)
        bump3(c, s) = @. exp(-((X3 - c[1])^2 + (Y3 - c[2])^2 + (Z3 - c[3])^2) / s)
        obs3 = simulate(addfield(mesh3, merge(base3, (; vs=base3.vs .* (1 .- 0.04 .* bump3((0.5, 0, -1), 3))))); kw3..., stations=sts3, verbose=false)
        _, g3, _ = misfit_gradient(addfield(mesh3, base3), obs3; kw3...)
        Jof3(m) = L2Misfit()(simulate(m; kw3..., stations=sts3, verbose=false).v, obs3.v, obs3.t)[1]
        for (f, δ) in ((:tilt, 6 .* bump3((0.5, 0, -2), 4)), (:azimuth, 10 .* bump3((-1, 1, -3), 4)))
            ε = 1e-3
            fd = (Jof3(addfield(mesh3, merge(base3, (; f => base3[f] .+ ε .* δ)))) - Jof3(addfield(mesh3, merge(base3, (; f => base3[f] .- ε .* δ))))) / 2ε
            @test sum(g3.fields[f] .* δ) ≈ fd rtol = 1e-6
        end
    end
    cvpart(1) && @testset "teleseismic waves in TTI layers: the anisotropic layer solver, TF/SF, gradient" begin
        # isotropic layers: the anisotropic solver (Stroh) gives the isotropic field (P, SV, SH; oblique direction)
        Lb = SW.Layers([0.0, 1500.0, 3000.0], [2300.0, 2400.0, 2800.0], [2300 * (3500.0^2 - 2 * 2000.0^2), 2400 * (4000.0^2 - 2 * 2300.0^2),
                       2800 * (6000.0^2 - 2 * 3400.0^2)], [2300 * 2000.0^2, 2400 * 2300.0^2, 2800 * 3400.0^2])
        La = SW.AnisoLayers(Lb.top, Lb.rho, [SW.tti_voigt(Lb.rho[j], sqrt((Lb.lam[j] + 2Lb.mu[j]) / Lb.rho[j]), sqrt(Lb.mu[j] / Lb.rho[j]), 0, 0, 0, 0, 0) for j in 1:3])
        e = (cosd(200), sind(200))
        for wave in (:p, :sv, :sh), ang in (0.0, 25.0)
            p = sind(ang) / (wave === :p ? 6000.0 : 3400.0)
            @test SW.aniso_incidence(La, wave, ang, e) ≈ p atol = 1e-15
            W = [SW.aniso_layer_waves(La.rho[j], La.C[j], (p * e[1], p * e[2]), e) for j in 1:3]
            fk = wave === :sh ? Val(:sh) : Val(:psv)
            rot = SW.rotation(fk, e, (-e[2], e[1]))
            for ω in (2π * 0.3, 2π * 1.7), z in (0.0, 800.0, 4500.0)
                amp, Wi = SW.layer_amplitudes(Lb, p, wave, ω, fk)
                f = SW.layer_field(Lb, amp, Wi, ω, z, fk)
                iso = [sum((f[c] * a for (c, a) in rot[n]); init=0.0im) for n in (:Vx, :Vy, :Vz, :Sxx, :Syy, :Szz, :Syz, :Sxz, :Sxy)]
                @test maximum(abs, iso .- SW.aniso_layer_field(La, SW.aniso_layer_amplitudes(La, W, wave, ω), W, ω, z)) < 1e-8 * maximum(abs, iso)
            end
        end
        # TTI layers (2D): inside the box the exact background, outside nothing
        th(low) = (; epsilon=ifelse.(low, 0.1, 0.2), delta=ifelse.(low, 0.03, 0.05), gamma=ifelse.(low, 0.08, 0.15), tilt=ifelse.(low, -20.0, 35.0))
        mesh = curvilinear_mesh(range(-20, 20, length=201), [x -> 0.0, x -> -3.0]; dz=0.2, bottom=-25)
        low = mesh.z.val .< -3.0
        m = addfield(mesh, merge((; rho=ifelse.(low, 2800.0, 2400.0), vp=ifelse.(low, 6.0, 4.0), vs=ifelse.(low, 3.4, 2.3)), th(low)))
        C(ρ, vp, vs, l) = SW.tti_voigt(ρ, vp, vs, l ? 0.1 : 0.2, l ? 0.03 : 0.05, l ? 0.08 : 0.15, deg2rad(l ? -20.0 : 35.0), 0.0)
        L = SW.AnisoLayers([0.0, 3000.0], [2400.0, 2800.0], [C(2400.0, 4000.0, 2300.0, false), C(2800.0, 6000.0, 3400.0, true)])
        for (wave, comps) in ((:sv, ((1, :Vx, 1), (2, :Vz, -1))),)        # (SH: the same tables and corrections)
            w = TeleseismicWave(wave; angle=20.0, box=(-8.0, 8.0, -12.0), backazimuth=270.0, t0=1.0, trise=2.0)
            r = simulate(m; grid=:curvilinear, wave=wave === :sh ? :sh : :psv, tmax=9.0, sources=w, T=Float64, verbose=false, absorber=:pml,
                         stations=[Station("in", 2.0, 0.0, 0.0; surface=true), Station("out", 14.0, 0.0, 0.0; surface=true)])
            p = SW.aniso_incidence(L, wave, 20.0, (1.0, 0.0))
            inc = 3 + (wave === :sv ? 2 : 3)
            ηs = [abs(real(SW.aniso_layer_waves(L.rho[j], L.C[j], (p, 0.0), (1.0, 0.0))[1][inc])) for j in 1:2]
            tshift = w.t0 - p * (-8000.0) - SW.vertical_delay(L, ηs, 12000.0)
            tab = SW.teleseismic_tables_cv(w, L, (p, 0.0), (1.0, 0.0), [0.0], Tuple(c[2] for c in comps), -5.0, 14.0, 1e-3, :kupper, Float64)[1]
            exact(nm, x, t) = (f = (t - tshift - p * 1e3x + 5.0) / 1e-3; j = floor(Int, f); a = f - j; A = getfield(tab, nm); (1 - a) * A[j+1, 1] + a * A[j+2, 1])
            for (c, nm, sg) in comps
                ex = [sg * exact(nm, 2.0, t) for t in r.t]
                @test maximum(abs, r.v[:, c, 1] .- ex) < 0.005 * maximum(abs, ex)
            end
            @test maximum(abs, r.v[:, :, 2]) < 1e-3 * maximum(abs, r.v[:, :, 1])
        end
        # TTI only inside the box, isotropic background: the isotropic layers (fast); zero Thomsen parameters and tilt = the
        # isotropic model, a body changes the field, TTI on the box boundary is refused
        iso = (; rho=ifelse.(low, 2800.0, 2400.0), vp=ifelse.(low, 6.0, 4.0), vs=ifelse.(low, 3.4, 2.3))
        X, Z = mesh.x.val, mesh.z.val
        tti(inb) = (; epsilon=0.1 .* inb, delta=0.03 .* inb, gamma=0.08 .* inb, tilt=40.0 .* inb)
        w = TeleseismicWave(:p; angle=20.0, box=(-8.0, 8.0, -12.0), backazimuth=270.0, t0=1.0, trise=2.0)
        kw = (; grid=:curvilinear, tmax=6.0, sources=w, T=Float64, verbose=false, absorber=:pml,
              stations=[Station("in", 2.0, 0.0, 0.0; surface=true)])
        r_iso = simulate(addfield(mesh, iso); kw...)
        r_zero = simulate(addfield(mesh, merge(iso, tti(zeros(size(X))))); kw...)
        @test maximum(abs, r_zero.v .- r_iso.v) < 1e-8 * maximum(abs, r_iso.v)
        r_body = simulate(addfield(mesh, merge(iso, tti(Float64.(@. (X - 1)^2 + (Z + 5)^2 < 4)))); kw...)
        @test maximum(abs, r_body.v .- r_iso.v) > 5e-3 * maximum(abs, r_iso.v)
        @test_throws ErrorException simulate(addfield(mesh, merge(iso, tti(Float64.(@. abs(X - 8) < 1 && Z > -6)))); kw...)
        # gradient (tilt, Thomsen; inside the box and on its boundary, there tiny)
        mesh = curvilinear_mesh(range(-14, 14, length=141), [x -> 0.0, x -> -3.0]; dz=0.2, bottom=-16)
        X, Z = mesh.x.val, mesh.z.val
        low = Z .< -3.0
        body = @. exp(-((X - 1)^2 + (Z + 4)^2) / 1)
        base = merge((; rho=ifelse.(low, 2800.0, 2400.0), vp=ifelse.(low, 6.0, 4.0) .* (1 .- 0.05 .* body), vs=ifelse.(low, 3.4, 2.3) .* (1 .- 0.05 .* body)),
                     th(low), (; tilt=ifelse.(low, -20.0, 35.0) .+ 10 .* body))
        bump(c, s) = @. exp(-((X - c[1])^2 + (Z - c[2])^2) / s)
        w = TeleseismicWave(:sv; angle=20.0, box=(-6.0, 6.0, -9.0), backazimuth=270.0, t0=0.3, trise=1.0)
        sts = [Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -5:2:5]
        r0 = simulate(addfield(mesh, base); grid=:curvilinear, tmax=0.05, sources=w, T=Float64, verbose=false)
        kw = (; grid=:curvilinear, dt=r0.t[2] - r0.t[1], tmax=4.0, sources=w, T=Float64, absorber=:pml, na=10)
        obs = simulate(addfield(mesh, merge(base, (; vs=base.vs .* (1 .- 0.03 .* body)))); kw..., stations=sts, verbose=false)
        J, g, _ = misfit_gradient(addfield(mesh, base), obs; kw...)
        Jof(mm) = L2Misfit()(simulate(mm; kw..., stations=sts, verbose=false).v, obs.v, obs.t)[1]
        for (f, δ, ε) in ((:tilt, 5 .* bump((0, -2), 2), 1e-3), (:tilt, 5 .* bump((6, -4), 0.3), 1e-6))     # (inside; on the box boundary)
            fd = (Jof(addfield(mesh, merge(base, (; f => base[f] .+ ε .* δ)))) - Jof(addfield(mesh, merge(base, (; f => base[f] .- ε .* δ))))) / 2ε
            @test sum(g.fields[f] .* δ) ≈ fd rtol = 1e-5
        end
    end
    cvpart(2) && @testset "teleseismic waves (TF/SF injection): exact background, gradient" begin
        # a layer over a half-space: inside the box the total field is the background (exact, layered), outside nothing
        Lb = SW.Layers([0.0, 3000.0], [2400.0, 2800.0], [2400 * (4000.0^2 - 2 * 2300.0^2), 2800 * (6000.0^2 - 2 * 3400.0^2)],
                       [2400 * 2300.0^2, 2800 * 3400.0^2])
        for (wave, comps) in ((:p, ((1, :Vx, 1), (2, :Vz, -1))), (:sh, ((1, :Vy, 1),)))
            w = TeleseismicWave(wave; angle=20.0, box=(-8.0, 8.0, -12.0), backazimuth=270.0, t0=1.0, trise=2.0)
            vel = wave === :p ? 6000.0 : 3400.0
            p = sind(20.0) / vel
            ηs = [real(SW.vslow(v, p)) for v in (wave === :p ? (4000.0, 6000.0) : (2300.0, 3400.0))]
            tshift = w.t0 - p * (-8000.0) - SW.vertical_delay(Lb, ηs, 12000.0)
            fk = wave === :sh ? Val(:sh) : Val(:psv)
            tab = SW.teleseismic_tables_cv(w, fk, SW.rotation(fk, (1.0, 0.0), (0.0, 1.0)), p, Lb, [0.0], Tuple(c[2] for c in comps),
                                           -5.0, 14.0, 1e-3, :kupper, Float64)
            exact(nm, x, t) = (f = (t - tshift - p * 1e3x + 5.0) / 1e-3; j = floor(Int, f); a = f - j; A = getfield(tab, nm); (1 - a) * A[j+1, 1] + a * A[j+2, 1])
            mesh = curvilinear_mesh(range(-20, 20, length=201), [x -> 0.0, x -> -3.0]; dz=0.2, bottom=-25)   # (0.04–0.15 %)
            low = mesh.z.val .< -3.0
            m = addfield(mesh, (; rho=ifelse.(low, 2800.0, 2400.0), vp=ifelse.(low, 6.0, 4.0), vs=ifelse.(low, 3.4, 2.3)))
            r = simulate(m; grid=:curvilinear, wave=wave === :sh ? :sh : :psv, tmax=9.0, sources=w, T=Float64, verbose=false, absorber=:pml,
                         stations=[Station("in", 2.0, 0.0, 0.0; surface=true), Station("out", 14.0, 0.0, 0.0; surface=true)])
            for (c, nm, sg) in comps
                e = [sg * exact(nm, 2.0, t) for t in r.t]
                @test maximum(abs, r.v[:, c, 1] .- e) < 0.005 * maximum(abs, e)                # (0.1 %)
            end
            @test maximum(abs, r.v[:, :, 2]) < 1e-3 * maximum(abs, r.v[:, :, 1])             # (the scattered field: none)
            # the surface a hair (1e-9 km) above the reference column, within the tolerance of the flat-surface check: the same
            # (the incoming field was zero at those surface nodes: 4.6e-3 of the peak outside)
            if wave === :p
                Zr = copy(m.z.val)
                Zr[:, :, end] .+= 1e-9 .* exp.(-m.x.val[:, :, end] .^ 2 ./ 16)
                rr = simulate(CartData(m.x.val, m.y.val, Zr, m.fields); grid=:curvilinear, tmax=9.0, sources=w, T=Float64, verbose=false,
                              absorber=:pml, stations=[Station("in", 2.0, 0.0, 0.0; surface=true), Station("out", 14.0, 0.0, 0.0; surface=true)])
                @test norm(rr.v - r.v) < 1e-6 * norm(r.v)
                # Float32 late in a run (1000 s: the time in table steps and a fraction, split on the host; measured 1.3e-6, the same
                # as at the start; with the time in Float32 9.4e-6 at 200 s)
                wl = TeleseismicWave(:p; angle=20.0, box=(-8.0, 8.0, -12.0), backazimuth=270.0, t0=1001.0, trise=2.0)
                lk = (; grid=:curvilinear, tbeg=1000.0, tmax=9.0, sources=wl, verbose=false, absorber=:pml, stations=[Station("in", 2.0, 0.0, 0.0; surface=true)])
                rl = simulate(m; lk..., T=Float64)
                @test norm(simulate(m; lk..., dt=rl.t[2] - rl.t[1], T=Float32).v - rl.v) / norm(rl.v) < 4e-6
            end
        end
        # 3D (`tf_momentum3!`, `tf_stress3!`): P from the backazimuth 240°, all components at a station in the box against the
        # exact field (measured: 0.024, 0.017, 0.034 %), outside nothing (1.1e-4)
        let w3 = TeleseismicWave(:p; angle=20.0, box=(-5.0, 5.0, -5.0, 5.0, -9.0), backazimuth=240.0, t0=1.0, trise=3.0)
            mesh3 = curvilinear_mesh(range(-10, 10, length=41), range(-10, 10, length=41), [(x, y) -> 0.0, (x, y) -> -3.0]; dz=0.5, bottom=-16)
            low3 = mesh3.z.val .< -3.0 - 1e-9
            m3 = addfield(mesh3, (; rho=ifelse.(low3, 2800.0, 2400.0), vp=ifelse.(low3, 6.0, 4.0), vs=ifelse.(low3, 3.4, 2.3)))
            r = simulate(m3; grid=:curvilinear, tmax=10.0, sources=w3, T=Float64, verbose=false, check_resolution=false,
                         stations=[Station("in", 2.0, 1.5, 0.0; surface=true), Station("out", 7.5, -2.0, 0.0; surface=true)])
            p, e3 = sind(20.0) / 6000.0, (-sind(240.0), -cosd(240.0))
            pv = p .* e3
            tshift = w3.t0 - sum(pv .* (pv[1] >= 0 ? -5000.0 : 5000.0, pv[2] >= 0 ? -5000.0 : 5000.0)) -
                     SW.vertical_delay(Lb, [real(SW.vslow(v, p)) for v in (4000.0, 6000.0)], 9000.0)
            tab = SW.teleseismic_tables_cv(w3, Val(:psv), SW.rotation(Val(:psv), e3, (-e3[2], e3[1])), p, Lb, [0.0], (:Vx, :Vy, :Vz), -5.0, 25.0,
                                           1e-3, :kupper, Float64)
            ex(A, t) = (f = (t - tshift - pv[1] * 2000.0 - pv[2] * 1500.0 + 5.0) / 1e-3; j = floor(Int, f); a = f - j; (1 - a) * A[j+1, 1] + a * A[j+2, 1])
            e = hcat([ex(tab.Vx, t) for t in r.t], [ex(tab.Vy, t) for t in r.t], [-ex(tab.Vz, t) for t in r.t])
            @test all(c -> maximum(abs, r.v[:, c, 1] .- e[:, c]) < 2e-3 * maximum(abs, e), 1:3)
            @test maximum(abs, r.v[:, :, 2]) < 1e-3 * maximum(abs, r.v[:, :, 1])
        end
        # gradient: a body in the box; perturbations inside, outside and on the box boundary (there tiny: it must stay layered)
        mesh = curvilinear_mesh(range(-14, 14, length=141), [x -> 0.0, x -> -3.0]; dz=0.2, bottom=-16)
        X, Z = mesh.x.val, mesh.z.val
        low = Z .< -3.0
        body = @. exp(-((X - 1)^2 + (Z + 4)^2) / 1)
        base = (; rho=ifelse.(low, 2800.0, 2400.0), vp=ifelse.(low, 6.0, 4.0) .* (1 .- 0.05 .* body), vs=ifelse.(low, 3.4, 2.3) .* (1 .- 0.05 .* body))
        w = TeleseismicWave(:p; angle=20.0, box=(-6.0, 6.0, -9.0), backazimuth=270.0, t0=0.3, trise=1.0)
        sts = [Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -5:2:5]
        r0 = simulate(addfield(mesh, base); grid=:curvilinear, tmax=0.05, sources=w, T=Float64, verbose=false)
        kw = (; grid=:curvilinear, dt=r0.t[2] - r0.t[1], tmax=5.0, sources=w, T=Float64, absorber=:pml, na=10)
        obs = simulate(addfield(mesh, merge(base, (; vs=base.vs .* (1 .- 0.03 .* body)))); kw..., stations=sts, verbose=false)
        J, g, sg = misfit_gradient(addfield(mesh, base), obs; kw...)
        @test sg == [nothing]
        # errors: topography along the box boundary; a PML thinner than the boundary closures; the wave in the box at the start
        hill = curvilinear_mesh(range(-14, 14, length=141), [x -> 0.3sin(x)]; dz=0.2, bottom=-16)
        oh = ones(size(hill.x.val))
        hm = addfield(hill, (; rho=2800 .* oh, vp=6.0 .* oh, vs=3.4 .* oh))
        @test_throws "flat along the box" simulate(hm; kw..., tmax=0.1, verbose=false)
        @test_throws "PML needs na" simulate(hm; kw..., na=4, verbose=false)
        @test_throws "already in the box at the start" simulate(addfield(mesh, base); kw..., tbeg=1.0, tmax=1.1, verbose=false)
        # a short run that ends before the wave arrives (the tables hold only its precursors): no error
        late = TeleseismicWave(:p; angle=20.0, box=(-6.0, 6.0, -9.0), backazimuth=270.0, t0=2.0, trise=1.0)
        @test simulate(addfield(mesh, base); kw..., tmax=nothing, nt=10, sources=late, verbose=false) isa Seismograms
        Jof(m) =L2Misfit()(simulate(m; kw..., stations=sts, verbose=false).v, obs.v, obs.t)[1]
        bump(c, s) = @. exp(-((X - c[1])^2 + (Z - c[2])^2) / s)
        for (f, δ, ε) in ((:vs, 0.05 .* bump((0, -2), 2), 1e-3), (:rho, 50 .* bump((2, -5), 2), 1e-3), (:vs, 0.05 .* bump((11, -5), 0.5), 1e-3),
                          (:vs, 0.05 .* bump((6, -4), 0.3), 1e-6), (:rho, 50 .* bump((0, -9), 0.3), 1e-6))
            fd = (Jof(addfield(mesh, merge(base, (; f => base[f] .+ ε .* δ)))) - Jof(addfield(mesh, merge(base, (; f => base[f] .- ε .* δ))))) / 2ε
            @test sum(g.fields[f] .* δ) ≈ fd rtol = 1e-5
        end
        # Born (the incoming field fixed: its tables are read at the values of the Born numbers) against central differences,
        # inside the box and on its strips
        sim(m) = simulate(m; kw..., stations=sts, verbose=false).v
        for (f, δ, ε) in ((:vs, 0.05 .* bump((0, -2), 2), 1e-3), (:vs, 0.05 .* bump((6, -4), 0.3), 1e-6), (:rho, 50 .* bump((0, -9), 0.3), 1e-6))
            _, δd = born(addfield(mesh, base), addfield(mesh, NamedTuple{(f,)}((δ,))); kw..., stations=sts)
            fd = (sim(addfield(mesh, merge(base, (; f => base[f] .+ ε .* δ)))) .- sim(addfield(mesh, merge(base, (; f => base[f] .- ε .* δ))))) ./ 2ε
            @test maximum(abs, fd .- δd.v) < (ε > 1e-4 ? 1e-6 : 1e-5) * maximum(abs, δd.v)
        end
    end
    cvpart(3) && @testset "staggered SBP 2/1 (sbp = :staggered)" begin
        hill(x) = 1.2 * exp(-x^2 / 12)
        mh(x) = -4.0 + 0.6 * sin(2π * x / 10)
        # the 1D operators: the transposes against explicit matrices
        for n in (3, 4, 5, 9)
            E(j, m) = (e = zeros(m); e[j] = 1; e)
            Dvc = [SW.ss_dvc(q -> E(c, n - 1)[q], i, n) for i in 1:n, c in 1:n-1]
            Pcv = [SW.ss_pcv(q -> E(c, n - 1)[q], i, n) for i in 1:n, c in 1:n-1]
            Dcv = [E(i, n)[c+1] - E(i, n)[c] for c in 1:n-1, i in 1:n]
            @test [SW.ss_dcvT(q -> E(c, n - 1)[q], i, n, Float64) for i in 1:n, c in 1:n-1] == Dcv'
            @test [SW.ss_dvcT(q -> E(i, n)[q], c, n, Float64) for c in 1:n-1, i in 1:n] == Dvc'
            @test [SW.ss_pcvT(q -> E(i, n)[q], c, n) for c in 1:n-1, i in 1:n] == Pcv'
        end
        lay(mesh) = (Z = mesh.z.val; X = mesh.x.val; low = Z .< mh.(X) .- 1e-9; o = ones(size(Z));
                     addfield(mesh, (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2), Qp=200 .* o, Qs=100 .* o)))
        # energy form: v -> M⁻¹ 𝔅ᵀ W C 𝔅 v is self-adjoint and negative definite in the M norm (topography, an interface)
        O = SW.ssbp_operators(lay(curvilinear_mesh(range(-10, 10, length=41), [hill, mh]; dz=0.5, bottom=-12, sbp=:staggered)); absorber=:none)
        function K(v)
            foreach(copyto!, O.vel, v)
            foreach(S -> fill!(S, 0), O.str)
            O.stress!(nothing, 1.0)
            foreach(V -> fill!(V, 0), O.vel)
            O.momentum!(1.0, false)
            return map(copy, O.vel)
        end
        ip(a, b) = sum(a[1] .* b[1] ./ O.iMx) + sum(a[2] .* b[2] ./ O.iMz)
        u, v = map(V -> randn(size(V)), O.vel), map(V -> randn(size(V)), O.vel)
        @test ip(u, K(v)) ≈ ip(K(u), v) rtol = 1e-12
        @test ip(v, K(v)) < 0
        # against the collocated solver: topography, a curved interface, Q, a double couple (measured: 1–4 % at 100 m)
        at(r, u) = [(j = clamp(searchsortedlast(r.t, τ), 1, length(r.t) - 1); u[j] + (u[j+1] - u[j]) * (τ - r.t[j]) / (r.t[j+1] - r.t[j])) for τ in 0.05:0.01:7.9]
        src = DoubleCoupleSource(-3.0, 0.0, -6.0; Mw=3.0, strike=0, dip=45, rake=90, trise=1.0)
        st = [Station("a", 5.0, 0.0, 0.0; surface=true), Station("b", 0.0, 0.0, 0.0; surface=true), Station("c", -8.0, 0.0, -8.0)]
        rc = simulate(lay(curvilinear_mesh(range(-15, 15, length=241), [hill, mh]; dz=0.125, bottom=-14)); grid=:curvilinear, tmax=8.0,
                      sources=src, stations=st, T=Float64, verbose=false)
        rs = simulate(lay(curvilinear_mesh(range(-15, 15, length=301), [hill, mh]; dz=0.1, bottom=-14, sbp=:staggered)); grid=:curvilinear,
                      sbp=:staggered, tmax=8.0, sources=src, stations=st, T=Float64, verbose=false)
        @test rs.components == rc.components && size(rs.v) == (length(rs.t), 2, 3)
        for n in 1:3, c in 1:2
            a, b = at(rs, rs.v[:, c, n]), at(rc, rc.v[:, c, n])
            @test norm(a - b) / norm(b) < 0.06
        end
        a, b = at(rs, rs.stress[:, 3, 3]), at(rc, rc.stress[:, 3, 3])
        @test norm(a - b) / norm(b) < 0.04
        # an ocean: the fluid–solid interface needs no special terms (μ = 0; measured: 0.2–1.7 % at 50 m)
        mat(z) = z > -2.0 - 1e-9 ? (1000.0, 1.5, 0.0) : (2700.0, 5.0, 2.9)
        fl(F) = (; rho=getindex.(F, 1), vp=getindex.(F, 2), vs=getindex.(F, 3))
        msrc = MomentTensorSource(0.5, 0.0, -4.5, 1e15, (1.0, 0.5, -1.0, 0.0, 0.7, 0.0); trise=1.0)
        ost = [Station("water", 2.0, 0.0, -0.5), Station("seafloor", -3.0, 0.0, -2.1), Station("solid", 4.0, 0.0, -4.0)]
        mc = curvilinear_mesh(range(-9, 9, length=181), [x -> 0.0, x -> -2.0]; dz=0.1, bottom=-9)
        ms = curvilinear_mesh(range(-9, 9, length=361), [x -> 0.0, x -> -2.0]; dz=0.05, bottom=-9, sbp=:staggered)
        rc = simulate(addfield(mc, fl(mat.(mc.z.val))); grid=:curvilinear, tmax=5.0, sources=msrc, stations=ost, T=Float64, verbose=false)
        rs = simulate(addfield(ms, fl(mat.(ms.z.val))); grid=:curvilinear, sbp=:staggered, tmax=5.0, sources=msrc, stations=ost, T=Float64, verbose=false)
        for k in 1:3, c in 1:2
            a, b = at(rs, rs.u[:, c, k])[1:480], at(rc, rc.u[:, c, k])[1:480]
            @test norm(a - b) / norm(b) < 0.03
        end
        # anisotropy: TTI keeps the energy form (tilted axis, topography, an interface); tilt 0 = VTI and tilt 90° = VTI with
        # x and z swapped (homogeneous, equal spacing, before boundary waves); against the collocated solver (measured: VTI
        # 0.6–4.9 %, TTI 0.7–4.3 % at 100 m, half that at 50 m)
        th = (; epsilon=0.25, delta=0.1, gamma=0.15)
        ani(mesh; tilt=nothing) = (o = ones(size(mesh.z.val)); m = addfield(lay(mesh), map(v -> v .* o, th));
                                   tilt === nothing ? m : addfield(m, (; tilt=tilt .+ 0 .* o)))
        tl(mesh) = addfield(ani(mesh), (; tilt=30 .+ mesh.x.val))
        # (also tilted and untilted cells side by side: the untilted vertices take C55 of the VTI form)
        tmix(mesh) = addfield(ani(mesh), (; tilt=ifelse.(mesh.x.val .> 0, 30 .+ mesh.x.val, 0.0)))
        for mk in (tl, tmix)
            O = SW.ssbp_operators(mk(curvilinear_mesh(range(-10, 10, length=41), [hill, mh]; dz=0.5, bottom=-12, sbp=:staggered)); absorber=:none)
            @test O.tti
            u, v = map(V -> randn(size(V)), O.vel), map(V -> randn(size(V)), O.vel)
            @test ip(u, K(v)) ≈ ip(K(u), v) rtol = 1e-12
            @test ip(v, K(v)) < 0
        end
        # tilt 0 (also with ε = δ = γ = 0) is the isotropic scheme: topography, an interface row with different spacing above
        # and below, Q
        imesh = curvilinear_mesh(range(-10, 10, length=41), [hill, mh]; dz=(0.25, 0.5), bottom=-12, sbp=:staggered)
        zf = zeros(size(imesh.z.val))
        ilow = imesh.z.val .< mh.(imesh.x.val) .- 1e-9
        ilay(f) = addfield(imesh, merge((; rho=ifelse.(ilow, 2900.0, 2600.0), vp=ifelse.(ilow, 6.5, 5.5), vs=ifelse.(ilow, 3.75, 3.2)), f))
        irun(f; dt=nothing) = simulate(ilay(f); grid=:curvilinear, sbp=:staggered, dt, tmax=3.0, T=Float64, verbose=false, stations=st,
                           sources=ForceSource(1.0, 0.0, -5.0; fz=1e15, trise=0.5), check_resolution=false)
        for q in ((;), (; Qp=fill(100.0, size(zf)), Qs=fill(50.0, size(zf))))
            r = irun(q)
            ri, dt = r.v, r.t[2] - r.t[1]
            r1, r2 = irun(merge(q, (; tilt=zf)); dt).v, irun(merge(q, (; epsilon=zf, delta=zf, gamma=zf, tilt=zf)); dt).v
            @test isempty(q) ? r1 == ri && r2 == ri : (isapprox(r1, ri; rtol=1e-12) && isapprox(r2, ri; rtol=1e-12))
        end
        hm = (; rho=2500.0, vp=4.0, vs=2.3, epsilon=0.25, delta=0.1, gamma=0.2, Qp=80.0, Qs=40.0)
        hmesh = curvilinear_mesh(range(-6, 6, length=61), [x -> 0.0]; dz=0.2, bottom=-12, sbp=:staggered)
        x0, z0 = hmesh.x.val[31, 1, 31], hmesh.z.val[31, 1, 31]
        hmed(; kw...) = addfield(hmesh, map(v -> v .* ones(size(hmesh.z.val)), merge(hm, values(kw))))
        offs = [(a, b) for a in (-4, 0, 3) for b in (-3, 0, 4) if (a, b) != (0, 0)]
        hst(swap) = [Station("r$j", x0 + 0.2(swap ? b : a), 0.0, z0 + 0.2(swap ? a : b)) for (j, (a, b)) in enumerate(offs)]
        hrun(m, f, sts) = simulate(m; grid=:curvilinear, sbp=:staggered, dt=0.01, tmax=1.2, T=Float64, verbose=false, stations=sts,
                                   sources=ForceSource(x0, 0.0, z0; f..., trise=0.3, t0=0.3))
        hv = hrun(hmed(), (; fz=1e15), hst(false))
        rmax(a, b) = maximum(abs, a - b) / maximum(abs, b)
        @test rmax(hrun(hmed(tilt=0.0), (; fz=1e15), hst(false)).v, hv.v) < 1e-12
        h90 = hrun(hmed(tilt=90.0), (; fx=1e15), hst(true))
        @test rmax(h90.v[:, 1, :], hv.v[:, 2, :]) < 1e-12 && rmax(h90.v[:, 2, :], hv.v[:, 1, :]) < 1e-12
        for mk in (ani, tl)
            rc = simulate(mk(curvilinear_mesh(range(-15, 15, length=241), [hill, mh]; dz=0.125, bottom=-14)); grid=:curvilinear, tmax=8.0,
                          sources=src, stations=st, T=Float64, verbose=false)
            rs = simulate(mk(curvilinear_mesh(range(-15, 15, length=301), [hill, mh]; dz=0.1, bottom=-14, sbp=:staggered)); grid=:curvilinear,
                          sbp=:staggered, tmax=8.0, sources=src, stations=st, T=Float64, verbose=false)
            for n in 1:3, c in 1:2
                a, b = at(rs, rs.v[:, c, n]), at(rc, rc.v[:, c, n])
                @test norm(a - b) / norm(b) < 0.06
            end
        end
        @test_throws "azimuth" simulate(hmed(azimuth=10.0); grid=:curvilinear, sbp=:staggered, tmax=0.1, verbose=false,
                                        sources=ForceSource(x0, 0.0, z0; fz=1.0))
        # flat surfaces without a jump in the material (a band around a sill), also with 4× finer rows between them (measured:
        # 0.07 %; 0.2 % against the uniform mesh with the same time step)
        grad(mesh) = (Z = mesh.z.val; addfield(mesh, (; rho=2600 .+ 0 .* Z, vp=5.0 .- 0.1 .* Z, vs=2.9 .- 0.06 .* Z)))
        fl = [x -> 0.0, x -> -3.3, x -> -3.7]
        bmesh(n, dz) = grad(curvilinear_mesh(range(-5, 5, length=101), fl[1:n]; dz, bottom=-7, sbp=:staggered))
        bsrc = MomentTensorSource(0.3, 0.0, -1.5, 1e15, (1.0, -0.5, 0.0, 0.0, 0.6, 0.0); trise=1.0)
        bst = [Station("surf", 2.0, 0.0, 0.0; surface=true), Station("above", -1.0, 0.0, -2.8), Station("below", 1.0, 0.0, -4.5)]
        brun(m; kw...) = simulate(m; grid=:curvilinear, sbp=:staggered, tmax=3.0, sources=bsrc, stations=bst, T=Float64, verbose=false, kw...)
        ra = brun(bmesh(1, 0.1))
        rb = brun(bmesh(3, 0.1); dt=ra.t[2] - ra.t[1])
        rc = brun(bmesh(3, (0.1, 0.025, 0.1)))
        rac = brun(bmesh(1, 0.1); dt=rc.t[2] - rc.t[1])
        @test norm(rb.v - ra.v) / norm(ra.v) < 0.005
        @test norm(rc.v - rac.v) / norm(rac.v) < 0.01
        # stable and absorbing (impedance, sponge), Float32, the wavefield and snapshots
        m = lay(curvilinear_mesh(range(-20, 20, length=161), [hill, mh]; dz=0.25, bottom=-30, sbp=:staggered))
        fsrc = ForceSource(0.0, 0.0, -10.0; fz=1e15, trise=2.0)
        fst = [Station("a", 5.0, 0.0, 0.0; surface=true), Station("b", -8.0, 0.0, -8.0)]
        for absorber in (:impedance, :cerjan)
            r64 = simulate(m; grid=:curvilinear, sbp=:staggered, tmax=30.0, sources=fsrc, stations=fst, T=Float64, verbose=false, absorber)
            r32 = simulate(m; grid=:curvilinear, sbp=:staggered, dt=r64.t[2] - r64.t[1], tmax=30.0, sources=fsrc, stations=fst, verbose=false, absorber)
            @test all(isfinite, r64.v) && maximum(abs, r64.v[end-50:end, :, :]) < 0.02maximum(abs, r64.v)
            @test norm(r32.v - r64.v) / norm(r64.v) < 1e-4
            @test r64.wavefield isa CartData && size(r64.wavefield.fields.V[3]) == size(m.z.val)
        end
        times = Float64[]
        simulate(m; grid=:curvilinear, sbp=:staggered, tmax=2.0, sources=fsrc, snapshot_every=20, verbose=false,
                 callback=(w, t) -> (push!(times, t); @assert size(w.fields.V[1]) == size(m.z.val)))
        @test length(times) > 2 && times[1] == 0
        # checkpoints: an interrupted run restarts from the last checkpoint bit for bit (TTI, Q)
        cmesh = curvilinear_mesh(range(-8, 8, length=49), [hill]; dz=0.33, bottom=-10, sbp=:staggered)
        cm = addfield(cmesh, map(v -> v .* ones(size(cmesh.z.val)), (; rho=2600.0, vp=5.5, vs=3.2, Qp=100.0, Qs=50.0, epsilon=0.2, delta=0.1,
                                                                    gamma=0.1, tilt=20.0)))
        for (wave, csrc) in ((:psv, DoubleCoupleSource(-2.0, 0.0, -5.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0)),
                             (:sh, MomentTensorSource(-2.0, 0.0, -5.0, 1e15, (0.0, 0.0, 0.0, 1.0, 0.0, 0.6); trise=1.0)))
            ckw = (; grid=:curvilinear, sbp=:staggered, wave, tmax=2.0, sources=csrc, verbose=false,
                   stations=[Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -6:3:6])
            ref = simulate(cm; ckw...)
            f = joinpath(mktempdir(), "ck")
            @test_throws "interrupted" simulate(cm; ckw..., checkpoint=f, checkpoint_every=7, snapshot_every=10,
                                                callback=(w, t) -> t > 0.5 && error("interrupted"))
            r = simulate(cm; ckw..., checkpoint=f, checkpoint_every=7, restart=true)
            @test r.v == ref.v && r.u == ref.u && r.stress == ref.stress
        end
        # SH (vy at the nodes, σxy and σyz between them): the energy form (VTI, TTI), tilt 0 = VTI, against the collocated
        # solver (topography, a curved interface, Q, TTI; measured: 0.6–1.4 % at 100 m), stable and absorbing
        shm(mesh; tilt=nothing) = (q = lay(mesh); o = ones(size(mesh.z.val));
                                   addfield(q, merge((; epsilon=0.1 .* o, delta=0.05 .* o, gamma=0.15 .* o), tilt === nothing ? (;) : (; tilt=tilt .* o))))
        for tilt in (nothing, 30.0)
            O = SW.ssbp_sh_operators(shm(curvilinear_mesh(range(-10, 10, length=41), [hill, mh]; dz=0.5, bottom=-12, sbp=:staggered); tilt); absorber=:none)
            function Ksh(v)
                foreach(copyto!, O.vel, v)
                foreach(S -> fill!(S, 0), O.str)
                O.stress!(nothing, 1.0)
                foreach(V -> fill!(V, 0), O.vel)
                O.momentum!(1.0, false)
                return map(copy, O.vel)
            end
            ipsh(a, b) = sum(a[1] .* b[1] ./ O.iMy)
            u, v = map(V -> randn(size(V)), O.vel), map(V -> randn(size(V)), O.vel)
            @test ipsh(u, Ksh(v)) ≈ ipsh(Ksh(u), v) rtol = 1e-12
            @test ipsh(v, Ksh(v)) < 0
        end
        shsrc = MomentTensorSource(-3.0, 0.0, -6.0, 1e15, (0.0, 0.0, 0.0, 1.0, 0.0, 0.6); trise=1.0)
        shkw = (; grid=:curvilinear, sbp=:staggered, wave=:sh, tmax=4.0, sources=shsrc, stations=st, T=Float64, verbose=false)
        shmesh = curvilinear_mesh(range(-15, 15, length=151), [hill, mh]; dz=0.2, bottom=-14, sbp=:staggered)
        r0 = simulate(shm(shmesh); shkw...)
        @test simulate(shm(shmesh; tilt=0.0); shkw..., dt=r0.t[2] - r0.t[1]).v ≈ r0.v rtol = 1e-12
        rc = simulate(shm(curvilinear_mesh(range(-15, 15, length=241), [hill, mh]; dz=0.125, bottom=-14); tilt=30.0); grid=:curvilinear,
                      wave=:sh, tmax=8.0, sources=shsrc, stations=st, T=Float64, verbose=false)
        rs = simulate(shm(curvilinear_mesh(range(-15, 15, length=301), [hill, mh]; dz=0.1, bottom=-14, sbp=:staggered); tilt=30.0); shkw..., tmax=8.0)
        @test rs.components == rc.components == (:y,) && size(rs.stress, 2) == size(rc.stress, 2) == 2
        for n in 1:3
            a, b = at(rs, rs.v[:, 1, n]), at(rc, rc.v[:, 1, n])
            @test norm(a - b) / norm(b) < 0.03
        end
        a, b = at(rs, rs.stress[:, 1, 3]), at(rc, rc.stress[:, 1, 3])
        @test norm(a - b) / norm(b) < 0.03
        for absorber in (:impedance, :cerjan)
            r64 = simulate(m; grid=:curvilinear, sbp=:staggered, wave=:sh, tmax=30.0, stations=fst, T=Float64, verbose=false, absorber,
                           sources=ForceSource(0.0, 0.0, -10.0; fy=1e15, trise=2.0))
            @test all(isfinite, r64.v) && maximum(abs, r64.v[end-50:end, :, :]) < 0.02maximum(abs, r64.v)
            @test r64.wavefield isa CartData && size(r64.wavefield.fields.V[2]) == size(m.z.val)
        end
        # a run without sources (every absorber; the PML takes fq_max as its highest frequency): zero seismograms
        for absorber in (:impedance, :cerjan, :pml, :mpml)
            r = simulate(m; grid=:curvilinear, sbp=:staggered, absorber, na=10, dt=0.01, nt=20, sources=MomentTensorSource[], stations=fst,
                         T=Float64, verbose=false)
            @test !isempty(r.v) && iszero(r.v)
        end
        # errors
        @test_throws "absorber" simulate(m; grid=:curvilinear, sbp=:staggered, absorber=:other, tmax=0.1, sources=fsrc, verbose=false)
        @test_throws "sbp = :collocated or :staggered" simulate(m; grid=:curvilinear, sbp=:other, tmax=0.1, sources=fsrc, verbose=false)
        @test_throws "MomentTensorSource, ForceSource and TeleseismicWave" simulate(m; grid=:curvilinear, sbp=:staggered, tmax=0.1, verbose=false,
                                                                                   sources=PlaneWave(:p; depth=10.0, length=20.0))
    end
    cvpart(3) && @testset "staggered SBP 2/1: teleseismic waves (TF/SF injection)" begin
        # the source terms against their definition: on zero fields, the TF/SF terms of a momentum (stress) update are
        # χ_t D[(1 - χ) f] - (1 - χ_t) D[χ f], D the update on the full grid, f the incoming stresses (velocities); isotropic
        # with a hill and an interface row, TTI layers, the box bottom on the interface row. The scratch fields are zero after.
        hl(x) = abs(x) < 2 ? 0.8 * cos(π * x / 4)^2 : 0.0
        sm = curvilinear_mesh(range(-10, 10, length=81), [hl, x -> -3.0]; dz=0.25, bottom=-15, sbp=:staggered)
        sl = sm.z.val .< -3.0 - 1e-9
        sb = (; rho=ifelse.(sl, 2800.0, 2400.0), vp=ifelse.(sl, 6.0, 4.0), vs=ifelse.(sl, 3.4, 2.3))
        sth = merge(sb, (; epsilon=ifelse.(sl, 0.1, 0.2), delta=ifelse.(sl, 0.03, 0.05), gamma=ifelse.(sl, 0.08, 0.15), tilt=ifelse.(sl, -20.0, 35.0)))
        og = (Vx=(0, 1), Vz=(1, 0), Sxx=(1, 1), Szz=(1, 1), Sxz=(0, 0))
        for (f, w) in ((sb, TeleseismicWave(:p; angle=30.0, box=(-4.0, 4.0, -8.0), t0=1.0, trise=1.0)),
                       (sth, TeleseismicWave(:sv; angle=20.0, box=(-4.0, 4.0, -8.0), backazimuth=90.0, t0=1.0, trise=1.0)),
                       (sb, TeleseismicWave(:p; angle=30.0, box=(-4.0, 4.0, -3.0), t0=1.0, trise=1.0)),
                       (sth, TeleseismicWave(:p; angle=30.0, box=(-4.0, 4.0, -3.0), t0=1.0, trise=1.0)))
            mo = addfield(sm, f)
            O, O2 = SW.ssbp_operators(mo), SW.ssbp_operators(mo)
            (; nx, nz, gx, Zm) = O
            dt = 0.01
            TS = SW.teleseismic_ssbp(w, O, mo; absorber=:impedance, na=0, dt, nt=400, tbeg=0.0, stf=:kupper, density_unit=:kg_m3, T=Float64)
            (; i1, i2, kB, zs, zt, τ0, tshift, p) = TS.info
            χ(nm) = (s = og[nm]; [i1 <= i <= i2 - s[1] && k >= kB for i in 1:nx-s[1], k in 1:nz-s[2]])
            function inc(nm, t)                                  # the incoming field on the grid of `nm`
                sx, sz = og[nm]
                x(i) = (gx[i] + gx[i+sx]) / 2
                z(i, k) = (Zm[i, k] + Zm[i+sx, k] + Zm[i, k+sz] + Zm[i+sx, k+sz]) / 4
                return [TS.flip[nm] * SW.tf_interp(TS.tab[nm], SW.tf_frac(zt, zs - z(i, k)), (t - tshift - p[1] * x(i) - τ0) / TS.dτ)
                        for i in 1:nx-sx, k in 1:nz-sz]
            end
            for t in (2.0, 3.0), (upd, tfs, src, dst) in ((O -> O.momentum!(dt, false), SW.tfs_momentum!, (:Sxx, :Szz, :Sxz), (:Vx, :Vz)),
                                                         (O -> O.stress!(nothing, dt), SW.tfs_stress!, (:Vx, :Vz), (:Sxx, :Szz, :Sxz)))
                D = map((false, true)) do ins                    # D[(1 - χ) f], D[χ f]
                    foreach(A -> fill!(A, 0), (O2.vel..., O2.str...))
                    foreach(nm -> getfield(O2.F, nm) .= (χ(nm) .== ins) .* inc(nm, t), src)
                    upd(O2)
                    return map(nm -> copy(getfield(O2.F, nm)), dst)
                end
                foreach(A -> fill!(A, 0), (O.vel..., O.str...))
                tfs(SW.KernelAbstractions.CPU(), TS, t, dt)
                for (q, nm) in enumerate(dst)
                    e = χ(nm) .* D[1][q] .- .!χ(nm) .* D[2][q]
                    @test maximum(abs, getfield(O.F, nm) - e) <= 1e-12 * maximum(abs, e)
                end
                @test all(nm -> iszero(getfield(O.F, nm)), src) && all(Fx -> all(nm -> iszero(getfield(Fx, nm)), (src..., dst...)), TS.sets.Fs)
            end
        end
        # a layer over a half-space (interface row): inside the box the exact background, outside nothing (at 200 m)
        mesh = curvilinear_mesh(range(-20, 20, length=201), [x -> 0.0, x -> -3.0]; dz=0.2, bottom=-25, sbp=:staggered)
        X, Z = mesh.x.val, mesh.z.val
        layered(mesh) = (l = mesh.z.val .< -3.0 - 1e-9; (; rho=ifelse.(l, 2800.0, 2400.0), vp=ifelse.(l, 6.0, 4.0), vs=ifelse.(l, 3.4, 2.3)))
        base = layered(mesh)
        low = Z .< -3.0 - 1e-9
        m = addfield(mesh, base)
        Lb = SW.Layers([0.0, 3000.0], [2400.0, 2800.0], [2400 * (4000.0^2 - 2 * 2300.0^2), 2800 * (6000.0^2 - 2 * 3400.0^2)],
                       [2400 * 2300.0^2, 2800 * 3400.0^2])
        sts = [Station("in", 2.0, 0.0, 0.0; surface=true), Station("out", 14.0, 0.0, 0.0; surface=true), Station("-in", -2.0, 0.0, 0.0; surface=true),
               Station("deep", 3.0, 0.0, -5.0), Station("-deep", -3.0, 0.0, -5.0)]
        kw = (; grid=:curvilinear, sbp=:staggered, absorber=:cerjan, tmax=9.0, verbose=false, stations=sts)
        exact(tab, nm, tshift, p, x, t) = (f = (t - tshift - p * 1e3x + 5.0) / 1e-3; j = floor(Int, f); a = f - j; A = getfield(tab, nm);
                                           (1 - a) * A[j+1, 1] + a * A[j+2, 1])
        # the maximum errors in vx, vz at "in" / peak, the maximum outside / peak (P from the half-space, isotropic)
        function errors(r, w)
            vel = w.wave === :p ? (4000.0, 6000.0) : (2300.0, 3400.0)
            p = sind(w.angle) / vel[2]
            tshift = w.t0 + p * 8000.0 - SW.vertical_delay(Lb, [real(SW.vslow(v, p)) for v in vel], 12000.0)
            tab = SW.teleseismic_tables_cv(w, Val(:psv), SW.rotation(Val(:psv), (1.0, 0.0), (0.0, 1.0)), p, Lb, [0.0], (:Vx, :Vz),
                                           -5.0, 14.0, 1e-3, :kupper, Float64)
            e = map(((1, :Vx, 1), (2, :Vz, -1))) do (c, nm, sg)
                ex = [sg * exact(tab, nm, tshift, p, 2.0, t) for t in r.t]
                maximum(abs, r.v[:, c, 1] .- ex) / maximum(abs, ex)
            end
            return e..., maximum(abs, r.v[:, :, 2]) / maximum(abs, r.v[:, :, 1])
        end
        # (measured: P 20° 1.0 %, 0.28 %, 4.3e-4; SV 20° 1.45 %, 0.96 %, 1.1e-3; P 45° 0.69 %, 0.28 %, 5.0e-4. The incoming field
        # half a step early or late at one of the updates: vz ≥ 0.8 % (SV 1.2 %), outside ≥ 1.75e-3 (SV 4.9e-3))
        wave(kind, ang; kw...) = TeleseismicWave(kind; angle=ang, box=(-8.0, 8.0, -12.0), backazimuth=270.0, t0=1.0, trise=2.0, kw...)
        r20 = r45 = rsv = nothing
        for (kind, ang, tol) in ((:p, 20.0, (0.013, 0.004, 6e-4)), (:sv, 20.0, (0.018, 0.012, 1.4e-3)), (:p, 45.0, (0.009, 0.004, 7e-4)))
            r = simulate(m; kw..., sources=wave(kind, ang), T=Float64)
            @test all(errors(r, wave(kind, ang)) .< tol)
            kind === :sv ? (rsv = r) : ang == 20 ? (r20 = r) : (r45 = r)
        end
        dt = r20.t[2] - r20.t[1]
        # the surface a hair (1e-9 km) above the reference column, within the tolerance of the flat-surface check: the same
        # (the incoming field was zero at those surface nodes: 1.8e-2 of the peak outside)
        Zr = copy(Z)
        Zr[:, :, end] .+= 1e-9 .* exp.(-X[:, :, end] .^ 2 ./ 16)
        @test norm(simulate(CartData(X, mesh.y.val, Zr, m.fields); kw..., sources=wave(:p, 20.0), dt, T=Float64).v - r20.v) < 1e-6 * norm(r20.v)
        # checkpoints: the injection keeps no state but the time, an interrupted run restarts bit for bit
        f = joinpath(mktempdir(), "ck")
        @test_throws "interrupted" simulate(m; kw..., sources=wave(:p, 20.0), T=Float64, checkpoint=f, checkpoint_every=50,
                                            snapshot_every=100, callback=(w, t) -> t > 3 && error("interrupted"))
        @test simulate(m; kw..., sources=wave(:p, 20.0), T=Float64, checkpoint=f, checkpoint_every=50, restart=true).v == r20.v
        # (the checkpoint holds the time step and the start: the tables depend on them; another one is an error)
        ck2 = (; kw..., sources=wave(:p, 20.0), T=Float64, checkpoint=f, checkpoint_every=50, restart=true, tmax=nothing, nt=length(r20.t))
        @test_throws "written with" simulate(m; ck2..., dt=0.99dt)
        @test_throws "written with" simulate(m; ck2..., dt, tbeg=0.1)
        # backazimuth 90°: the mirror image (vx changes sign)
        r90 = simulate(m; kw..., sources=wave(:sv, 20.0; backazimuth=90.0), T=Float64)
        for (a, b) in ((1, 3), (3, 1), (4, 5))
            @test norm(r90.v[:, 1, a] + rsv.v[:, 1, b]) < 1e-12 * norm(rsv.v[:, 1, b]) && norm(r90.v[:, 2, a] - rsv.v[:, 2, b]) < 1e-12 * norm(rsv.v[:, 2, b])
        end
        # rows of different spacing across the interface (C55 at the interface row: the harmonic mean weighted with the cell
        # areas; measured: 0.32 %, 0.11 %, 1.8e-4; the unweighted mean: 2.3 %, 0.34 %, 8.9e-4)
        mdz = curvilinear_mesh(range(-20, 20, length=201), [x -> 0.0, x -> -3.0]; dz=(0.1, 0.2), bottom=-25, sbp=:staggered)
        @test all(errors(simulate(addfield(mdz, layered(mdz)); kw..., sources=wave(:p, 20.0), T=Float64), wave(:p, 20.0)) .< (0.005, 0.002, 3e-4))
        # the impedance absorber alone (measured: as with the sponge); attenuation inside the box (Q = 10⁹ in a body: the
        # elastic result, measured 6e-10); a point source along with the wave (linear: the sum)
        ri = simulate(m; kw..., absorber=:impedance, sources=wave(:p, 20.0), T=Float64)
        @test all(errors(ri, wave(:p, 20.0)) .< (0.013, 0.004, 6e-4))
        # the PML and the M-PML around the box (10 + na nodes from the sides and the bottom)
        for ab in (:pml, :mpml)
            @test all(errors(simulate(m; kw..., absorber=ab, sources=wave(:p, 20.0), T=Float64), wave(:p, 20.0)) .< (0.013, 0.004, 6e-4))
        end
        @test_throws "must keep 65 nodes from the sides" simulate(m; kw..., absorber=:pml, na=55, tmax=0.1, sources=wave(:p, 20.0), T=Float64)
        # a scatterer in the box (vp and vs 20 % lower): outside the box its field, which the PML absorbs and the impedance
        # absorber partly reflects. (Measured against a model 3 times as wide and deep, trise 1 s, 12 s, the maximum error
        # at a station 12 km from the centre: PML 5e-4, M-PML 4.9e-3, sponge 2.7e-2, impedance 4.4e-2)
        blob = @. max(0, 1 - ((X - 1)^2 + (Z + 5)^2) / 2.0^2)^2
        msc = addfield(mesh, merge(base, (; vp=base.vp .* (1 .- 0.2 .* blob), vs=base.vs .* (1 .- 0.2 .* blob))))
        rsc = Dict(ab => simulate(msc; kw..., absorber=ab, sources=wave(:p, 20.0), T=Float64).v[:, :, 2] for ab in (:pml, :impedance))
        @test norm(rsc[:pml] - rsc[:impedance]) > 1e-3 * norm(rsc[:impedance])
        body = @. ((X - 1) / 3)^2 + ((Z + 6) / 2)^2 <= 1
        rq = simulate(addfield(mesh, merge(base, (; Qp=ifelse.(body, 1e9, Inf), Qs=ifelse.(body, 1e9, Inf)))); kw..., sources=wave(:p, 20.0), dt, T=Float64)
        @test norm(rq.v - r20.v) < 1e-8 * norm(r20.v)
        psrc = MomentTensorSource(1.0, 0.0, -5.0, 1e15, (1.0, -0.5, 0.0, 0.0, 0.6, 0.0); trise=1.0)
        rp, rwp = (simulate(m; kw..., sources=s, dt, T=Float64) for s in (psrc, [wave(:p, 20.0), psrc]))
        @test norm(rwp.v - rp.v - r20.v) < 1e-12 * norm(rwp.v)
        # the start: an earlier tbeg gives the same (measured: 1.3e-6, the rounding of the times); the wave already in the box
        # at tbeg: error, its onset (2e-3 of the peak): a warning
        n0 = 40
        re = simulate(m; kw..., tmax=nothing, sources=wave(:p, 20.0), dt, tbeg=-n0 * dt, nt=length(r20.t) + n0, T=Float64)
        @test norm(re.v[n0+1:end, :, :] - r20.v) < 1e-5 * norm(r20.v) && maximum(abs, re.t[n0+1:end] - r20.t) < 1e-9
        @test_throws "already in the box at the start" simulate(m; kw..., sources=wave(:p, 20.0), tbeg=2.0, tmax=2.1, T=Float64)
        @test_logs (:warn, r"not quite zero in the box at the start") match_mode=:any simulate(m; kw..., sources=wave(:p, 20.0), tbeg=1.1, tmax=1.15, T=Float64)
        # a short run that ends before the wave arrives (the tables hold only its precursors): no error
        late = TeleseismicWave(:p; angle=20.0, box=(-8.0, 8.0, -12.0), backazimuth=270.0, t0=4.0, trise=1.0)
        @test simulate(m; kw..., tmax=nothing, nt=10, dt, sources=late, T=Float64) isa Seismograms
        # a station within a cell of the box boundary: a warning
        @test_logs (:warn, r"within a cell of the box boundary") match_mode=:any simulate(m; kw..., tmax=0.1, sources=wave(:p, 20.0),
                                                                                           stations=[Station("edge", 8.1, 0.0, 0.0; surface=true)])
        # Float32 (measured: 5e-7)
        r32 = simulate(m; kw..., sources=wave(:p, 45.0), dt, T=Float32)
        @test norm(r32.v - r45.v) / norm(r45.v) < 1e-5
        # Float32 late in a run (1000 s: the time in table steps and a fraction, split on the host; measured 5.4e-7, the same as
        # at the start; with the time in Float32 8.5e-6 at 200 s)
        wl(T) = simulate(m; kw..., tbeg=1000.0, sources=TeleseismicWave(:p; angle=45.0, box=(-8.0, 8.0, -12.0), backazimuth=270.0, t0=1001.0, trise=2.0), dt, T)
        rl = wl(Float64)
        @test norm(wl(Float32).v - rl.v) / norm(rl.v) < 2e-6
        # TTI layers: the background of the anisotropic layer solver along the box (measured: 1.3–1.5 %, outside 0.2–0.4 %)
        th = (; epsilon=ifelse.(low, 0.1, 0.2), delta=ifelse.(low, 0.03, 0.05), gamma=ifelse.(low, 0.08, 0.15), tilt=ifelse.(low, -20.0, 35.0))
        C(ρ, vp, vs, l) = SW.tti_voigt(ρ, vp, vs, l ? 0.1 : 0.2, l ? 0.03 : 0.05, l ? 0.08 : 0.15, deg2rad(l ? -20.0 : 35.0), 0.0)
        La = SW.AnisoLayers([0.0, 3000.0], [2400.0, 2800.0], [C(2400.0, 4000.0, 2300.0, false), C(2800.0, 6000.0, 3400.0, true)])
        w = wave(:sv, 20.0)
        r = simulate(addfield(mesh, merge(base, th)); kw..., sources=w, T=Float64)
        p = SW.aniso_incidence(La, :sv, 20.0, (1.0, 0.0))
        ηs = [abs(real(SW.aniso_layer_waves(La.rho[j], La.C[j], (p, 0.0), (1.0, 0.0))[1][5])) for j in 1:2]
        tab = SW.teleseismic_tables_cv(w, La, (p, 0.0), (1.0, 0.0), [0.0], (:Vx, :Vz), -5.0, 14.0, 1e-3, :kupper, Float64)[1]
        tshift = w.t0 - p * (-8000.0) - SW.vertical_delay(La, ηs, 12000.0)
        for (c, nm, sg) in ((1, :Vx, 1), (2, :Vz, -1))
            e = [sg * exact(tab, nm, tshift, p, 2.0, t) for t in r.t]
            @test maximum(abs, r.v[:, c, 1] .- e) < 0.02 * maximum(abs, e)
        end
        @test maximum(abs, r.v[:, :, 2]) < 6e-3 * maximum(abs, r.v[:, :, 1])
        # a fluid pocket inside the box: stable, the waves trapped in the layer decay (measured: 0.6 % of the peak after 40 s)
        fluid(xc) = (q = @. ((X - xc) / 2)^2 + ((Z + 5) / 0.6)^2 <= 1; addfield(mesh, merge(base, (; vs=ifelse.(q, 0.0, base.vs), vp=ifelse.(q, 2.5, base.vp)))))
        w45 = wave(:p, 45.0)
        r = simulate(fluid(1.0); kw..., sources=w45, tmax=40.0, T=Float32)
        v = vec(maximum(abs, r.v; dims=(2, 3)))
        @test all(isfinite, v) && maximum(v[end-200:end]) < 0.02maximum(v)
        # topography and a TTI body inside the box (clear of the interface row) against the collocated solver (PML), also the
        # response of the body alone (measured: 0.9–2 %; the body response 1.2–5.9 %)
        hill(x) = 0.8exp(-x^2 / 4)
        function hm(mesh; body=false)
            x, z = mesh.x.val, mesh.z.val
            f = layered(mesh)
            b = @. exp(-((x + 1)^2 + (z + 6.5)^2) / 2)
            b[b .< 1e-2] .= 0
            return addfield(mesh, body ? merge(f, (; epsilon=0.2 .* b, delta=0.1 .* b, tilt=30.0 .* (b .> 0))) : f)
        end
        hst = [Station("s$x", Float64(x), 0.0, hill(x); surface=true) for x in (-6, -2, 0, 3, 6)]
        wh = TeleseismicWave(:p; angle=45.0, box=(-8.0, 8.0, -12.0), backazimuth=270.0, t0=1.0, trise=1.5)
        at(r, u) = [(j = clamp(searchsortedlast(r.t, τ), 1, length(r.t) - 1); u[j] + (u[j+1] - u[j]) * (τ - r.t[j]) / (r.t[j+1] - r.t[j])) for τ in 0.05:0.01:7.9]
        mc = curvilinear_mesh(range(-20, 20, length=161), [hill, x -> -3.0]; dz=0.25, bottom=-25)
        ms = curvilinear_mesh(range(-20, 20, length=201), [hill, x -> -3.0]; dz=0.2, bottom=-25, sbp=:staggered)
        hkw = (; grid=:curvilinear, tmax=8.0, sources=wh, T=Float64, verbose=false, stations=hst)
        rc0, rc1 = simulate(hm(mc); hkw..., absorber=:pml), simulate(hm(mc; body=true); hkw..., absorber=:pml)
        rs0 = simulate(hm(ms); hkw..., sbp=:staggered, absorber=:cerjan)
        rs1 = simulate(hm(ms; body=true); hkw..., sbp=:staggered, absorber=:cerjan, dt=rs0.t[2] - rs0.t[1])
        for n in eachindex(hst), c in 1:2
            for (rs, rc) in ((rs0, rc0), (rs1, rc1))
                a, b = at(rs, rs.v[:, c, n]), at(rc, rc.v[:, c, n])
                @test norm(a - b) / norm(b) < 0.03
            end
            ds, dc = at(rs1, rs1.v[:, c, n]) - at(rs0, rs0.v[:, c, n]), at(rc1, rc1.v[:, c, n]) - at(rc0, rc0.v[:, c, n])
            @test norm(ds - dc) / norm(dc) < 0.08
        end
        # errors: SH in P-SV, the box too close to the sides (sponge) or too narrow, Q, a fluid or topography along the box
        # boundary, two waves
        ekw = (; grid=:curvilinear, sbp=:staggered, absorber=:cerjan, dt=0.01, tmax=0.05, verbose=false)
        @test_throws "P-SV simulations need wave = :p or :sv" simulate(m; ekw..., sources=TeleseismicWave(:sh; angle=20.0, box=(-8.0, 8.0, -12.0), trise=2.0))
        @test_throws "nodes from the sides" simulate(m; ekw..., sources=TeleseismicWave(:p; angle=20.0, box=(-15.0, 8.0, -12.0), trise=2.0))
        @test_throws "wider" simulate(m; ekw..., sources=TeleseismicWave(:p; angle=20.0, box=(-1.0, 1.0, -12.0), trise=2.0))
        @test_throws "nodes from the bottom" simulate(m; ekw..., sources=TeleseismicWave(:p; angle=20.0, box=(-8.0, 8.0, -22.0), trise=2.0))
        @test_throws "elastic" simulate(addfield(mesh, merge(base, (; Qp=fill(100.0, size(Z)), Qs=fill(50.0, size(Z))))); ekw..., sources=w45)
        @test_throws "fluids (vs = 0) only inside the box" simulate(fluid(8.0); ekw..., sources=w45)
        @test_throws "flat along the box" simulate(hm(ms); ekw..., sources=TeleseismicWave(:p; angle=20.0, box=(-4.0, 4.0, -12.0), trise=2.0))
        @test_throws "one TeleseismicWave" simulate(m; ekw..., sources=[w45, w45])
    end
    cvpart(3) && @testset "staggered SBP 2/1: teleseismic SH waves (TF/SF injection)" begin
        # the source terms against their definition, as for P-SV (isotropic with a hill and an interface row, TTI layers, the
        # box bottom on the interface row). σxy lies on the rows: at the interface row the incoming strain of the upper side
        # (its one-sided table column / its C66) times the modulus of the scheme there; next to tilted cells (`xymean`) the
        # J-weighted mean of the stresses of both sides (the two one-sided columns blended)
        hl(x) = abs(x) < 2 ? 0.8 * cos(π * x / 4)^2 : 0.0
        sm = curvilinear_mesh(range(-10, 10, length=81), [hl, x -> -3.0]; dz=0.25, bottom=-15, sbp=:staggered)
        sl = sm.z.val .< -3.0 - 1e-9
        sb = (; rho=ifelse.(sl, 2800.0, 2400.0), vp=ifelse.(sl, 6.0, 4.0), vs=ifelse.(sl, 3.4, 2.3))
        sth = merge(sb, (; epsilon=ifelse.(sl, 0.1, 0.2), delta=ifelse.(sl, 0.03, 0.05), gamma=ifelse.(sl, 0.08, 0.15), tilt=ifelse.(sl, -20.0, 35.0)))
        og = (Vy=(0, 0), Sxy=(1, 0), Syz=(0, 1))
        for (f, zb) in ((sb, -8.0), (sth, -8.0), (sb, -3.0), (sth, -3.0))
            w = TeleseismicWave(:sh; angle=25.0, box=(-4.0, 4.0, zb), backazimuth=90.0, t0=1.0, trise=1.0)
            mo = addfield(sm, f)
            O, O2 = SW.ssbp_sh_operators(mo), SW.ssbp_sh_operators(mo)
            (; nx, nz, gx, Zm, rows) = O
            dt = 0.01
            TS = SW.teleseismic_ssbp(w, O, mo; absorber=:impedance, na=0, dt, nt=400, tbeg=0.0, stf=:kupper, density_unit=:kg_m3, T=Float64)
            (; i1, i2, kB, zs, zt, τ0, tshift, p, layers) = TS.info
            χ(nm) = (s = og[nm]; [i1 <= i <= i2 - s[1] && k >= kB for i in 1:nx-s[1], k in 1:nz-s[2]])
            c66 = O.tti ? O.Gp.Cxy : O.Gs.m66
            c66u = layers isa SW.AnisoLayers ? layers.C[1][6, 6] : layers.mu[1]
            function inc(nm, t)                                  # the incoming field on the grid of `nm`
                sx, sz = og[nm]
                x(i) = (gx[i] + gx[i+sx]) / 2
                z(i, k) = (Zm[i, k] + Zm[i+sx, k] + Zm[i, k+sz] + Zm[i+sx, k+sz]) / 4
                up(k) = nm === :Sxy && k == rows[1]
                # (the upper one-sided column, after zt, and the lower one next to it)
                d(i, k) = up(k) ? length(zt) + (O.xymean[i, k] ? O.Jc[i, k-1] / (O.Jc[i, k-1] + O.Jc[i, k]) : 0.0) : SW.tf_frac(zt, zs - z(i, k))
                a(i, k) = up(k) && !O.xymean[i, k] ? c66[i, k] / c66u : 1.0
                return [a(i, k) * TS.flip[nm] * SW.tf_interp(TS.tab[nm], d(i, k), (t - tshift - p[1] * x(i) - τ0) / TS.dτ)
                        for i in 1:nx-sx, k in 1:nz-sz]
            end
            for t in (2.0, 3.0), (upd, tfs, src, dst) in ((O -> O.momentum!(dt, false), SW.tfs_momentum!, (:Sxy, :Syz), (:Vy,)),
                                                         (O -> O.stress!(nothing, dt), SW.tfs_stress!, (:Vy,), (:Sxy, :Syz)))
                D = map((false, true)) do ins                    # D[(1 - χ) f], D[χ f]
                    foreach(A -> fill!(A, 0), (O2.vel..., O2.str...))
                    foreach(nm -> getfield(O2.F, nm) .= (χ(nm) .== ins) .* inc(nm, t), src)
                    upd(O2)
                    return map(nm -> copy(getfield(O2.F, nm)), dst)
                end
                foreach(A -> fill!(A, 0), (O.vel..., O.str...))
                tfs(SW.KernelAbstractions.CPU(), TS, t, dt)
                for (q, nm) in enumerate(dst)
                    e = χ(nm) .* D[1][q] .- .!χ(nm) .* D[2][q]
                    @test maximum(abs, getfield(O.F, nm) - e) <= 1e-12 * maximum(abs, e)
                end
                @test all(nm -> iszero(getfield(O.F, nm)), src) && all(Fx -> all(nm -> iszero(getfield(Fx, nm)), (src..., dst...)), TS.sets.Fs)
            end
        end
        # a layer over a half-space (interface row): inside the box the exact background, outside nothing (measured: 20° 1.4 %,
        # 7.4e-4; 45° 1.4 %, 5.2e-4. With σxy of either side at the interface row 2.6e-3 outside, of first order in the spacing)
        mesh = curvilinear_mesh(range(-20, 20, length=201), [x -> 0.0, x -> -3.0]; dz=0.2, bottom=-25, sbp=:staggered)
        layered(mesh) = (l = mesh.z.val .< -3.0 - 1e-9; (; rho=ifelse.(l, 2800.0, 2400.0), vp=ifelse.(l, 6.0, 4.0), vs=ifelse.(l, 3.4, 2.3)))
        m = addfield(mesh, layered(mesh))
        Lb = SW.Layers([0.0, 3000.0], [2400.0, 2800.0], [2400 * (4000.0^2 - 2 * 2300.0^2), 2800 * (6000.0^2 - 2 * 3400.0^2)],
                       [2400 * 2300.0^2, 2800 * 3400.0^2])
        sts = [Station("in", 2.0, 0.0, 0.0; surface=true), Station("out", 14.0, 0.0, 0.0; surface=true), Station("-out", -14.0, 0.0, 0.0; surface=true)]
        kw = (; grid=:curvilinear, sbp=:staggered, wave=:sh, absorber=:cerjan, tmax=9.0, verbose=false, stations=sts, T=Float64)
        wave(ang; kw...) = TeleseismicWave(:sh; angle=ang, box=(-8.0, 8.0, -12.0), backazimuth=270.0, t0=1.0, trise=2.0, kw...)
        rs = map((20.0, 45.0)) do ang
            w = wave(ang)
            r = simulate(m; kw..., sources=w)
            p = sind(ang) / 3400.0
            tshift = w.t0 + p * 8000.0 - SW.vertical_delay(Lb, [real(SW.vslow(v, p)) for v in (2300.0, 3400.0)], 12000.0)
            tab = SW.teleseismic_tables_cv(w, Val(:sh), SW.rotation(Val(:sh), (1.0, 0.0), (0.0, 1.0)), p, Lb, [0.0], (:Vy,), -5.0, 14.0, 1e-3,
                                           :kupper, Float64)
            ex = [(f = (t - tshift - p * 2000.0 + 5.0) / 1e-3; j = floor(Int, f); a = f - j; (1 - a) * tab.Vy[j+1, 1] + a * tab.Vy[j+2, 1]) for t in r.t]
            @test maximum(abs, r.v[:, 1, 1] .- ex) < 0.018 * maximum(abs, ex)
            @test maximum(abs, r.v[:, 1, 2:3]) < 1e-3 * maximum(abs, r.v[:, 1, 1])
            return r
        end
        r20 = rs[1]
        # tilted TTI layers on both sides of the interface row: there the scheme holds the J-weighted mean of the stresses of
        # both sides (measured: 8.6e-4, 2.0e-4 at 100 m; with the upper strain times the mean modulus 2.5e-3, 1.1e-3 at 100 m)
        lt = mesh.z.val .< -3.0 - 1e-9
        mt = addfield(mesh, merge(layered(mesh), (; epsilon=ifelse.(lt, 0.1, 0.2), delta=ifelse.(lt, 0.03, 0.05), gamma=ifelse.(lt, 0.08, 0.15),
                                                  tilt=ifelse.(lt, -20.0, 35.0))))
        rt = simulate(mt; kw..., sources=wave(20.0))
        @test maximum(abs, rt.v[:, 1, 2:3]) < 1e-3 * maximum(abs, rt.v[:, 1, 1])
        # backazimuth 90°: the mirror image (the SH polarisation turns with the direction of the wave: vy changes sign); Float32
        # (measured: 1.7e-7)
        r90 = simulate(m; kw..., sources=wave(20.0; backazimuth=90.0), stations=[Station("-in", -2.0, 0.0, 0.0; surface=true)])
        @test norm(r90.v[:, 1, 1] + r20.v[:, 1, 1]) < 1e-12 * norm(r20.v[:, 1, 1])
        dt = r20.t[2] - r20.t[1]
        @test norm(simulate(m; kw..., sources=wave(20.0), dt, T=Float32).v - r20.v) < 1e-6 * norm(r20.v)
        # the PML around the box
        rp = simulate(m; kw..., absorber=:pml, sources=wave(20.0), dt)
        @test norm(rp.v[:, 1, 1] - r20.v[:, 1, 1]) < 0.01 * norm(r20.v[:, 1, 1]) && maximum(abs, rp.v[:, 1, 2:3]) < 1e-3 * maximum(abs, rp.v[:, 1, 1])
        # a hill and a slow TTI body inside the box against the collocated solver (PML), also the response of the body alone
        # (measured: 1.7–4.2 %, the body response 2.3–11.5 %; both a third with half the spacing, against a collocated run with
        # half its spacing)
        hill(x) = 0.8exp(-x^2 / 4)
        function hm(mesh; body=false)
            x, z = mesh.x.val, mesh.z.val
            f = layered(mesh)
            b = @. exp(-((x + 1)^2 + (z + 6.5)^2) / 2)
            b[b .< 1e-2] .= 0
            return addfield(mesh, body ? merge(f, (; vs=f.vs .* (1 .- 0.2 .* b), gamma=0.15 .* b, tilt=30.0 .* (b .> 0))) : f)
        end
        hst = [Station("s$x", Float64(x), 0.0, hill(x); surface=true) for x in (-6, -2, 0, 3, 6)]
        wh = TeleseismicWave(:sh; angle=30.0, box=(-8.0, 8.0, -12.0), backazimuth=270.0, t0=1.0, trise=1.5)
        at(r, u) = [(j = clamp(searchsortedlast(r.t, τ), 1, length(r.t) - 1); u[j] + (u[j+1] - u[j]) * (τ - r.t[j]) / (r.t[j+1] - r.t[j])) for τ in 0.05:0.01:7.9]
        mc = curvilinear_mesh(range(-20, 20, length=161), [hill, x -> -3.0]; dz=0.25, bottom=-25)
        ms = curvilinear_mesh(range(-20, 20, length=201), [hill, x -> -3.0]; dz=0.2, bottom=-25, sbp=:staggered)
        hkw = (; grid=:curvilinear, wave=:sh, tmax=8.0, sources=wh, T=Float64, verbose=false, stations=hst)
        rc0, rc1 = simulate(hm(mc); hkw..., absorber=:pml), simulate(hm(mc; body=true); hkw..., absorber=:pml)
        rs0 = simulate(hm(ms); hkw..., sbp=:staggered, absorber=:cerjan)
        rs1 = simulate(hm(ms; body=true); hkw..., sbp=:staggered, absorber=:cerjan, dt=rs0.t[2] - rs0.t[1])
        for n in eachindex(hst)
            for (rs, rc) in ((rs0, rc0), (rs1, rc1))
                a, b = at(rs, rs.v[:, 1, n]), at(rc, rc.v[:, 1, n])
                @test norm(a - b) / norm(b) < 0.05
            end
            ds, dc = at(rs1, rs1.v[:, 1, n]) - at(rs0, rs0.v[:, 1, n]), at(rc1, rc1.v[:, 1, n]) - at(rc0, rc0.v[:, 1, n])
            @test norm(ds - dc) / norm(dc) < 0.13
        end
        # errors: a P-SV wave in SH
        @test_throws "SH simulations need wave = :sh" simulate(m; kw..., dt=0.01, tmax=0.05, sources=TeleseismicWave(:p; angle=20.0, box=(-8.0, 8.0, -12.0), trise=2.0))
    end
    cvpart(5) && @testset "staggered SBP 2/1: PML and M-PML (absorber = :pml, :mpml; experimental)" begin
        # reflections: a flat model against one 4 times as wide and deep with the same node spacing (h = 0.1 km), all absorbers
        # of the default width (na = 20). P-SV: a dipping double couple (the Rayleigh wave along the surface, body waves at
        # normal and grazing incidence: the station "g" near the bottom corner); SH: a force. (Measured, P-SV: impedance
        # 26.6 %, sponge 19.8 %, PML 0.11 %, M-PML 6.4 %; SH: 18.7 %, 9.7 %, 0.27 %, 3.3 %; the M-PML at grazing incidence)
        h = 0.1
        mkf(nx, nz) = (mesh = curvilinear_mesh(range(-h * (nx - 1) / 2, h * (nx - 1) / 2, length=nx), [x -> 0.0]; dz=h, bottom=-h * (nz - 1), sbp=:staggered);
                       o = ones(size(mesh.x.val)); addfield(mesh, (; rho=2600 .* o, vp=4.0 .* o, vs=2.3 .* o)))
        sts = [[Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in (0, 3, 5)]; Station("d", 4.0, 0.0, -4.0); Station("g", -5.5, 0.0, -5.5)]
        for (wave, src, lim) in ((:psv, DoubleCoupleSource(3.0, 0.0, -3.0; Mw=3.0, strike=0, dip=45, rake=90, trise=0.5), (; pml=0.0025, mpml=0.13)),
                                 (:sh, ForceSource(3.0, 0.0, -3.0; fy=1e15, trise=0.5), (; pml=0.006, mpml=0.07)))
            r0 = simulate(mkf(161, 81); grid=:curvilinear, sbp=:staggered, wave, tmax=0.05, sources=src, T=Float64, verbose=false)
            kw = (; grid=:curvilinear, sbp=:staggered, wave, dt=0.95(r0.t[2] - r0.t[1]), tmax=10.0, sources=src, stations=sts, T=Float64,
                  verbose=false)
            ref = simulate(mkf(641, 321); kw..., absorber=:impedance)
            err(r) = maximum(n -> norm(r.v[:, :, n] .- ref.v[:, :, n]) / norm(ref.v[:, :, n]), eachindex(sts))
            e = Dict(ab => err(simulate(mkf(161, 81); kw..., absorber=ab)) for ab in (:impedance, :cerjan, :pml, :mpml))
            @test e[:pml] < lim.pml && e[:mpml] < lim.mpml
            @test 10e[:pml] < e[:cerjan] && 2e[:mpml] < e[:cerjan] < e[:impedance]
        end
        # rows following a hill (0.8 km) down to a flat bottom at 6 km (as `curvilinear_mesh`): the bottom layer stretches z at
        # the height of each point, not at the depth of its row. (Measured, 121 × 61 against 481 × 241, 8 s: P-SV PML 0.52 %,
        # M-PML 5.7 %; SH 0.53 %, 2.5 %; with the profile of the rows of the first column 3.6 %, 7.3 %; 2.4 %, 4.5 %.) A curved
        # bottom: a warning
        function mkh(nx, nz; bottom=false)
            x = range(-h * (nx - 1) / 2, h * (nx - 1) / 2, length=nx)
            Z = [-h * (nz - k) + 0.8 * exp(-x[i]^2 / 2) * (bottom ? 1.0 : max(0.0, 1 - h * (nz - k) / 6)) for i in 1:nx, _ in 1:1, k in 1:nz]
            X = [x[i] for i in 1:nx, _ in 1:1, k in 1:nz]
            o = ones(size(X))
            return CartData(X, zero(X), Z, (; rho=2600 .* o, vp=4.0 .* o, vs=2.3 .* o))
        end
        zh(x, d) = 0.8 * exp(-x^2 / 2) * max(0.0, 1 - d / 6) - d
        sth = [[Station("s$x", Float64(x), 0.0, zh(x, 0.0)) for x in (-3.5, 0, 3.5)]; Station("d", 3.5, 0.0, zh(3.5, 3.5));
               Station("g", -3.8, 0.0, zh(-3.8, 3.8)); Station("c", 0.0, 0.0, zh(0.0, 3.9))]
        for (wave, src, lim) in ((:psv, MomentTensorSource(2.0, 0.0, zh(2.0, 2.0), 1e15, (1.0, 0.0, 0.6, 0.0, 0.7, 0.0); trise=0.5), (; pml=0.01, mpml=0.065)),
                                 (:sh, ForceSource(2.0, 0.0, zh(2.0, 2.0); fy=1e15, trise=0.5), (; pml=0.01, mpml=0.035)))
            r0 = simulate(mkh(121, 61); grid=:curvilinear, sbp=:staggered, wave, tmax=0.05, sources=src, T=Float64, verbose=false)
            kw = (; grid=:curvilinear, sbp=:staggered, wave, dt=0.9(r0.t[2] - r0.t[1]), tmax=8.0, sources=src, stations=sth, T=Float64,
                  verbose=false, check_resolution=false)
            ref = simulate(mkh(481, 241); kw..., absorber=:impedance)
            err(r) = maximum(n -> norm(r.v[:, :, n] .- ref.v[:, :, n]) / norm(ref.v[:, :, n]), eachindex(sth))
            @test err(@test_logs simulate(mkh(121, 61); kw..., absorber=:pml)) < lim.pml
            @test err(simulate(mkh(121, 61); kw..., absorber=:mpml)) < lim.mpml
        end
        @test_logs (:warn, r"bottom of the mesh is not flat") simulate(mkh(121, 61; bottom=true); grid=:curvilinear, sbp=:staggered,
                                                                       tmax=0.1, sources=ForceSource(0.0, 0.0, -2.0; fz=1e15, trise=0.5), T=Float64, verbose=false,
                                                                       check_resolution=false, absorber=:pml)
        # long-time stability: 100 s on a coarse mesh (h = 100 m, 10 × 3 km), growth = max |v| in the last 20 s / in the first
        # 20 s. TTI with attenuation and a hill inside the right layers, a fluid layer reaching the layers, strong TTI, and a
        # soft surface layer (vs 0.35 over 3.35 km/s; issue #6). (Measured: ≤ 4e-4 but the soft layer, 0.14–0.19 (P-SV M-PML)
        # and 0.07–0.11 (SH), and SH with the fluid layer, 0.04 (the slowly decaying reverberations, as with :impedance).) The
        # classical PML grows exponentially under the soft layer (P-SV: 1.9e10 in 100 s) and with strong TTI (4e5): the guard
        # stops it with an error once the energy after the sources exceeds 100 times its value then
        sm(ifs) = curvilinear_mesh(range(0, 10, length=101), ifs; dz=0.1, bottom=-3.0, sbp=:staggered)
        function smodel(case)
            mesh = sm(case === :tq ? [x -> 0.6 * exp(-(x - 9.3)^2 / 0.5)] : [x -> 0.0, x -> case === :fluid ? -0.5 : -0.4])
            X, Z = mesh.x.val, mesh.z.val
            o = ones(size(X))
            case === :tq && return addfield(mesh, (; rho=2600 .* o, vp=4.0 .* o, vs=2.3 .* o, Qp=50 .* o, Qs=25 .* o, epsilon=0.25 .* o,
                                                   delta=-0.05 .* o, gamma=0.15 .* o, tilt=30 .+ 2 .* X))
            case === :strong && return addfield(mesh, (; rho=2600 .* o, vp=4.0 .* o, vs=2.3 .* o, epsilon=0.4 .* o, delta=-0.2 .* o,
                                                       gamma=0.3 .* o, tilt=40 .* o))
            s = Z .>= (case === :fluid ? -0.5 : -0.4) - 1e-9
            return addfield(mesh, case === :fluid ? (; rho=ifelse.(s, 1020.0, 2700.0), vp=ifelse.(s, 1.5, 5.8), vs=ifelse.(s, 0.0, 3.35)) :
                                                    (; rho=ifelse.(s, 2000.0, 2700.0), vp=ifelse.(s, 1.6, 5.8), vs=ifelse.(s, 0.35, 3.35)))
        end
        skw(wave) = (; grid=:curvilinear, sbp=:staggered, wave, tmax=100.0, record_every=10, verbose=false, wavefield=false, T=Float64,
                     check_resolution=false, stations=[Station("pml", 9.75, 0.0, 0.0; surface=true), Station("in", 7.0, 0.0, 0.0; surface=true),
                                                       Station("deep", 5.0, 0.0, -2.9)],
                     sources=wave === :sh ? ForceSource(5.0, 0.0, -1.0; fy=1e15, trise=1.5) :
                             MomentTensorSource(5.0, 0.0, -1.0, 1e15, (1.0, 0.0, -1.0, 0.0, 1.0, 0.0); trise=1.5))
        growth(r) = maximum(abs, r.v[r.t .>= 80, :, :]) / maximum(abs, r.v[r.t .< 20, :, :])
        models = Dict(c => smodel(c) for c in (:tq, :fluid, :soft, :strong))
        for wave in (:psv, :sh), (case, lim) in ((:tq, 0.002), (:fluid, wave === :sh ? 0.1 : 0.002), (:strong, 0.002), (:soft, 0.3)),
            ab in (:pml, :mpml)
            wave === :psv && ab === :pml && case in (:soft, :strong) && continue
            @test growth(simulate(models[case]; skw(wave)..., absorber=ab)) < lim
        end
        for case in (:soft, :strong)
            @test_throws "became unstable" simulate(models[case]; skw(:psv)..., absorber=:pml)
        end
        @test_throws "use absorber = :cerjan" simulate(models[:soft]; skw(:psv)..., absorber=:pml)
        # the guard measures the kinetic energy (Σ M v²): waves running into rows of 6 m under rows of 600 m (cell areas 100
        # times smaller; Σ v² rises 8–9 times there after the source) do not stop a stable run. (Measured: the kinetic energy
        # after the source stays within 1.1 times its value then)
        zr = vcat(collect(range(-11.1, -1.5, length=17)), collect(range(-1.5, 0.0, length=251))[2:end])
        Xr = [x for x in range(0, 10, length=101), _ in 1:1, _ in zr]
        Zr = [z for _ in 1:101, _ in 1:1, z in zr]
        mr = CartData(Xr, zero(Xr), Zr, (; rho=2600 .* one.(Xr), vp=4.0 .* one.(Xr), vs=2.3 .* one.(Xr)))
        for ab in (:pml, :mpml)
            r = simulate(mr; grid=:curvilinear, sbp=:staggered, tmax=8.0, T=Float64, verbose=false, check_resolution=false, absorber=ab, na=4,
                         sources=MomentTensorSource(5.0, 0.0, -8.0, 1e15, (1.0, 0.0, -1.0, 0.0, 1.0, 0.0); trise=0.8),
                         stations=[Station("a", 5.0, 0.0, 0.0; surface=true)])
            @test all(isfinite, r.v) && maximum(abs, r.v) > 0
        end
        # a restart of the unstable run stops at the same step with the same message (the reference of the guard in the
        # checkpoint); a given dt above the stable one: every absorber stops with an error that names it
        msg(f) = try
            f(); ""
        catch e
            sprint(showerror, e)
        end
        sk = (; skw(:psv)..., absorber=:pml)
        m1 = msg(() -> simulate(models[:soft]; sk...))
        f = joinpath(mktempdir(), "ck")
        @test_throws "interrupted" simulate(models[:soft]; sk..., checkpoint=f, checkpoint_every=500, snapshot_every=100,
                                            callback=(w, t) -> t > 22 && error("interrupted"))
        @test occursin("became unstable", m1) && msg(() -> simulate(models[:soft]; sk..., checkpoint=f, checkpoint_every=500, restart=true)) == m1
        dt0 = (r = simulate(models[:tq]; skw(:psv)..., tmax=0.05, record_every=1); r.t[2] - r.t[1])
        for ab in (:impedance, :cerjan, :pml)
            @test_throws "an unstable time step? dt = " simulate(models[:tq]; skw(:psv)..., tmax=20.0, dt=2dt0, absorber=ab)
        end
        # progress lines (verbose): every fifth of the about 50 checks and the last step, with any absorber
        for ab in (:impedance, :pml)
            out = joinpath(mktempdir(), "out.txt")
            open(out, "w") do io
                redirect_stdout(() -> simulate(models[:tq]; skw(:psv)..., tmax=nothing, nt=1234, dt=dt0, verbose=true, absorber=ab), io)
            end
            @test count(l -> startswith(l, "  step"), readlines(out)) == 11
        end
        # Float32 (TTI, Q, the hill in the layers); snapshot planes (with and without them the same); an interrupted run
        # restarts bit for bit (the memory variables of the PML in the checkpoint)
        for (wave, ab) in ((:psv, :pml), (:sh, :mpml))
            k = (; skw(wave)..., tmax=20.0, record_every=1, absorber=ab)
            r64 = simulate(models[:tq]; k...)
            r32 = simulate(models[:tq]; k..., dt=r64.t[2] - r64.t[1], T=Float32)
            @test norm(r32.v - r64.v) / norm(r64.v) < 1e-4
            dir = mktempdir()
            rp = simulate(models[:tq]; k..., snapshot_every=100, snapshot_dir=dir, snapshots=Snapshots(xz=true, quantities=wave === :sh ? (:v,) : (:v, :ps)))
            s = read_snapshots(joinpath(dir, "swpc.$wave.xz.v.nc"))
            @test rp.v == r64.v && length(s.t) > 5 && all(isfinite, s[wave === :sh ? "Vy" : "Vz", length(s.t)])
            f = joinpath(mktempdir(), "ck")
            @test_throws "interrupted" simulate(models[:tq]; k..., checkpoint=f, checkpoint_every=70, callback=(w, t) -> t > 9 && error("interrupted"),
                                                snapshot_every=100)
            @test simulate(models[:tq]; k..., checkpoint=f, checkpoint_every=70, restart=true).v == r64.v
        end
        # errors
        k = (; skw(:psv)..., tmax=0.1)
        @test_throws "na >= 4" simulate(models[:tq]; k..., absorber=:pml, na=3)
        @test_throws "too small for a PML" simulate(models[:tq]; k..., absorber=:pml, na=40)
        @test_throws "mpml_ratio" simulate(models[:tq]; k..., absorber=:mpml, mpml_ratio=1.5)
        gk = (; grid=:curvilinear, sbp=:staggered, tmax=0.5, T=Float64, sources=k.sources)
        obs = simulate(models[:tq]; gk..., stations=k.stations, verbose=false)
        @test_throws "misfit gradients with absorber = :pml are not supported" misfit_gradient(models[:tq], obs; gk..., absorber=:pml)
        @test_throws "misfit gradients with absorber = :mpml are not supported" misfit_gradient(models[:tq], obs; gk..., absorber=:mpml)
    end
    cvpart(3) && @testset "staggered SBP 2/1 in 3D (sbp = :staggered): energy, TTI, against the collocated solver" begin
        topo3(x, y) = 0.8 * exp(-(x^2 + (y - 0.5)^2) / (2 * 2.0^2))
        moho3(x, y) = -4.0 + 0.5 * sin(2π * x / 10) * cos(2π * y / 12)
        function model3(mesh, kind)
            X, Y, Z = mesh.x.val, mesh.y.val, mesh.z.val
            low = Z .< moho3.(X, Y) .- 1e-9
            o = ones(size(Z))
            fl = (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2), Qp=200 .* o, Qs=100 .* o)
            kind === :iso || (fl = merge(fl, (; epsilon=ifelse.(low, 0.1, 0.2), delta=0.08 .* o, gamma=0.12 .* o)))
            kind === :tti && (fl = merge(fl, (; tilt=30 .+ 2 .* X, azimuth=40 .+ 3 .* Y)))
            kind === :mix && (fl = merge(fl, (; tilt=ifelse.(X .> 0, 30 .+ 2 .* X, 0.0), azimuth=40 .+ 3 .* Y)))
            return addfield(mesh, fl)
        end
        # energy form: v -> M⁻¹ 𝔅ᵀ W C 𝔅 v self-adjoint and negative definite (topography, an interface; isotropic, TTI, tilted
        # and untilted cells side by side)
        small = curvilinear_mesh(range(-6, 6, length=13), range(-5, 5, length=11), [topo3, moho3]; dz=1.0, bottom=-10, sbp=:staggered)
        for kind in (:iso, :tti, :mix)
            O = SW.ssbp3_operators(model3(small, kind); absorber=:none)
            @test O.tti == (kind !== :iso) && length(O.rows) == 1
            function K3(v)
                foreach(copyto!, O.vel, v)
                foreach(S -> fill!(S, 0), O.str)
                O.stress!(nothing, 1.0)
                foreach(V -> fill!(V, 0), O.vel)
                O.momentum!(1.0, false)
                return map(copy, O.vel)
            end
            M = (O.iMx, O.iMy, O.iMz)
            ip3(a, b) = sum(sum(a[c] .* b[c] ./ M[c]) for c in 1:3)
            u, v = map(V -> randn(size(V)), O.vel), map(V -> randn(size(V)), O.vel)
            @test ip3(u, K3(v)) ≈ ip3(K3(u), v) rtol = 1e-12
            @test ip3(v, K3(v)) < 0
        end
        # tilt 0 (also with ε = δ = γ = 0) is the isotropic scheme: topography, an interface row with different spacing above
        # and below, Q
        imesh = curvilinear_mesh(range(-6, 6, length=13), range(-5, 5, length=11), [topo3, (x, y) -> -4.0]; dz=(0.5, 1.0), bottom=-10, sbp=:staggered)
        zf = zeros(size(imesh.z.val))
        ilow = imesh.z.val .< -4.0 - 1e-9
        ilay(f) = addfield(imesh, merge((; rho=ifelse.(ilow, 2900.0, 2600.0), vp=ifelse.(ilow, 6.5, 5.5), vs=ifelse.(ilow, 3.75, 3.2)), f))
        irun(f; dt=nothing) = simulate(ilay(f); sbp=:staggered, dt, tmax=3.0, T=Float64, verbose=false, check_resolution=false,
                           stations=[Station("a", 2.0, 1.0, 0.0; surface=true), Station("b", -1.0, 0.0, -6.0)],
                           sources=ForceSource(0.5, 0.5, -5.0; fz=1e15, trise=1.0))
        for q in ((;), (; Qp=fill(100.0, size(zf)), Qs=fill(50.0, size(zf))))
            r = irun(q)
            ri, dt = r.v, r.t[2] - r.t[1]
            r1, r2 = irun(merge(q, (; tilt=zf)); dt).v, irun(merge(q, (; tilt=zf, azimuth=zf, epsilon=zf, delta=zf, gamma=zf)); dt).v
            @test isempty(q) ? r1 == ri && r2 == ri : (isapprox(r1, ri; rtol=1e-12) && isapprox(r2, ri; rtol=1e-12))
        end
        # TTI: tilt 0 with any azimuth = VTI, the axis along y = VTI with y and z swapped (homogeneous, equal spacing)
        th = (; rho=2500.0, vp=4.0, vs=2.3, epsilon=0.25, delta=0.1, gamma=0.2, Qp=80.0, Qs=40.0)
        mesh3 = curvilinear_mesh(range(-3, 3, length=31), range(-3, 3, length=31), [(x, y) -> 0.0]; dz=0.2, bottom=-6, sbp=:staggered)
        p0 = (mesh3.x.val[16, 16, 16], mesh3.y.val[16, 16, 16], mesh3.z.val[16, 16, 16])
        med3(; kw...) = addfield(mesh3, map(v -> v .* ones(size(mesh3.z.val)), merge(th, values(kw))))
        d3 = [(2, -1, 3), (-3, 2, 1), (1, 3, -2), (0, 0, 3), (3, 0, 0)]
        st3(p) = [Station("r$j", (p0 .+ 0.2 .* d[collect(p)])...) for (j, d) in enumerate(d3)]
        run3(m, f, sts) = simulate(m; grid=:curvilinear, sbp=:staggered, dt=0.02, tmax=0.9, T=Float64, verbose=false, stations=sts,
                                   sources=ForceSource(p0...; f..., trise=0.3, t0=0.3))
        rmax(a, b) = maximum(abs, a - b) / maximum(abs, b)
        v3 = run3(med3(), (; fz=1e15), st3((1, 2, 3)))
        @test rmax(run3(med3(tilt=0.0, azimuth=37.0), (; fz=1e15), st3((1, 2, 3))).v, v3.v) < 1e-12
        hy = run3(med3(tilt=90.0, azimuth=90.0), (; fy=1e15), st3((1, 3, 2)))
        @test rmax(hy.v[:, [1, 3, 2], :], v3.v) < 1e-12
        # stable without absorbing boundaries, absorbed with them (impedance, sponge); Float32; the wavefield and snapshots
        m = model3(curvilinear_mesh(range(-10, 10, length=21), range(-8, 8, length=17), [topo3, moho3]; dz=1.0, bottom=-15, sbp=:staggered), :iso)
        src = DoubleCoupleSource(1.0, -2.0, -8.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.5)
        st = [Station("a", 3.0, 2.0, 0.0; surface=true), Station("b", -4.0, -3.0, -7.0)]
        r0 = simulate(m; sbp=:staggered, tmax=30.0, sources=src, stations=st, absorber=:none, T=Float64, verbose=false)
        v0 = vec(maximum(abs, r0.v; dims=(2, 3)))
        @test maximum(v0[end÷2:end]) < 3maximum(v0[1:end÷2])
        for absorber in (:impedance, :cerjan)
            r64 = simulate(m; sbp=:staggered, tmax=30.0, sources=src, stations=st, T=Float64, verbose=false, absorber)
            r32 = simulate(m; sbp=:staggered, dt=r64.t[2] - r64.t[1], tmax=30.0, sources=src, stations=st, T=Float32, verbose=false, absorber)
            v = vec(maximum(abs, r64.v; dims=(2, 3)))
            @test maximum(v[end-50:end]) < 0.05maximum(v)
            @test norm(r32.v - r64.v) / norm(r64.v) < 1e-4
            @test size(r64.v, 2) == 3 && size(r64.stress, 2) == 6 && size(r64.wavefield.fields.V[3]) == size(m.z.val)
        end
        times = Float64[]
        simulate(m; sbp=:staggered, tmax=2.0, sources=src, snapshot_every=10, verbose=false,
                 callback=(w, t) -> (push!(times, t); @assert size(w.fields.V[2]) == size(m.z.val)))
        @test length(times) > 2 && times[1] == 0
        # against the collocated solver: topography, a curved interface, Q, TTI (measured: 5.4–8.5 % per station at 250 m,
        # half that at 125 m)
        L = 7.0
        src = DoubleCoupleSource(-1.0, 0.5, -5.5; Mw=3.0, strike=30, dip=60, rake=70, trise=2.0)
        sts = [Station("a", 2.5, 1.5, 0.0; surface=true), Station("b", 0.0, 0.5, 0.0; surface=true), Station("c", -3.0, -2.0, -6.5)]
        mk(sbp) = model3(curvilinear_mesh(range(-L, L, length=57), range(-L, L, length=57), [topo3, moho3]; dz=0.25, bottom=-11, sbp), :tti)
        rc = simulate(mk(:collocated); tmax=7.6, sources=src, stations=sts, T=Float32, verbose=false)
        rs = simulate(mk(:staggered); sbp=:staggered, tmax=7.6, sources=src, stations=sts, T=Float32, verbose=false)
        at3(r, u) = [(j = clamp(searchsortedlast(r.t, τ), 1, length(r.t) - 1); u[j] + (u[j+1] - u[j]) * (τ - r.t[j]) / (r.t[j+1] - r.t[j])) for τ in 0.05:0.01:7.5]
        for n in 1:3
            a, b = reduce(vcat, at3(rs, rs.v[:, c, n]) for c in 1:3), reduce(vcat, at3(rc, rc.v[:, c, n]) for c in 1:3)
            @test norm(a - b) / norm(b) < 0.1
        end
        # checkpoints: an interrupted run restarts from the last checkpoint bit for bit (TTI, Q)
        cmesh = curvilinear_mesh(range(-6, 6, length=13), range(-5, 5, length=11), [(x, y) -> 0.5exp(-x^2 / 8)]; dz=1.0, bottom=-8, sbp=:staggered)
        cm = addfield(cmesh, map(v -> v .* ones(size(cmesh.z.val)), (; rho=2600.0, vp=5.5, vs=3.2, Qp=100.0, Qs=50.0, epsilon=0.2, delta=0.1,
                                                                    gamma=0.1, tilt=20.0, azimuth=30.0)))
        ckw = (; sbp=:staggered, tmax=4.0, verbose=false, sources=DoubleCoupleSource(-1.0, 0.0, -4.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0),
               stations=[Station("s$x", Float64(x), 1.0, 0.0; surface=true) for x in -4:2:4])
        ref = simulate(cm; ckw...)
        f = joinpath(mktempdir(), "ck3")
        @test_throws "interrupted" simulate(cm; ckw..., checkpoint=f, checkpoint_every=4, snapshot_every=6,
                                            callback=(w, t) -> t > 1.0 && error("interrupted"))
        r = simulate(cm; ckw..., checkpoint=f, checkpoint_every=4, restart=true)
        @test r.v == ref.v && r.u == ref.u && r.stress == ref.stress
        # errors
        @test_throws "absorber" simulate(m; sbp=:staggered, absorber=:other, tmax=0.1, sources=src, verbose=false)
        @test_throws "MomentTensorSource, ForceSource and TeleseismicWave" simulate(m; sbp=:staggered, tmax=0.1, verbose=false,
                                                                                   sources=PlaneWave(:p; depth=10.0, length=20.0))
    end
    cvpart(3) && @testset "staggered SBP 2/1 in 3D: teleseismic waves (TF/SF injection)" begin
        # the windows of the scratch fields: the indices of the grid on the nodes 2:4 × 3:6 × 4:8; others are an error (also
        # those that land inside the storage)
        tw3 = SW.tfs_window(collect(1.0:60.0), zeros(10, 10, 10), ((2, 3, 4), (4, 6, 8)), (3, 4, 5))
        @test size(tw3) == (10, 10, 10) && tw3[2, 3, 4] == 1 && tw3[3, 3, 4] == 2 && tw3[2, 4, 4] == 4 && tw3[2, 3, 5] == 13
        @test tw3[CartesianIndex(4, 6, 8)] == 60
        tw3[4, 6, 8] = -1.0
        @test tw3.parent[60] == -1
        @test_throws BoundsError tw3[5, 3, 4]
        @test_throws BoundsError tw3[1, 6, 8]
        @test_throws BoundsError (tw3[2, 3, 9] = 0.0)
        # the source terms against their definition (as in 2D): on zero fields, χ_t D[(1 - χ) f] - (1 - χ_t) D[χ f], D the
        # update on the full grid; with the windows of the scratch fields (`:strips`) and one window of the whole grid
        # (`:full`). Isotropic with a hill and an interface row (P), TTI layers with an azimuth (SV), SH with the box bottom on
        # the interface row; oblique backazimuths; rows not flat under a flat surface (iso P, TTI SV) with random numbers in the
        # stage arrays of the scratch first (what the updates of a region do not recompute then shows: TFS_H = 2 instead of 3
        # gives errors of 3e5 of the peak in the TTI stress update, a stage on one node fewer than `tfs_level` 1e-3 to 1e6).
        # The scratch fields are zero after; a second call gives the same.
        hl(x, y) = (r = hypot(x, y); r < 2 ? 0.6 * cos(π * r / 4)^2 : 0.0)
        sm = curvilinear_mesh(range(-10, 10, length=41), range(-10, 10, length=41), [hl, (x, y) -> -3.0]; dz=0.5, bottom=-11, sbp=:staggered)
        sl = sm.z.val .< -3.0 - 1e-9
        sb = (; rho=ifelse.(sl, 2800.0, 2400.0), vp=ifelse.(sl, 6.0, 4.0), vs=ifelse.(sl, 3.4, 2.3))
        sth = merge(sb, (; epsilon=ifelse.(sl, 0.1, 0.2), delta=ifelse.(sl, 0.03, 0.05), gamma=ifelse.(sl, 0.08, 0.15),
                         tilt=ifelse.(sl, -20.0, 35.0), azimuth=ifelse.(sl, 60.0, -30.0)))
        kd = (Vx=(0, 1, 1), Vy=(1, 0, 1), Vz=(1, 1, 0), Sxx=(1, 1, 1), Syy=(1, 1, 1), Szz=(1, 1, 1), Syz=(1, 0, 0), Sxz=(0, 1, 0), Sxy=(0, 0, 1))
        tw(kind, ang, baz, zb) = TeleseismicWave(kind; angle=ang, box=(-5.0, 5.0, -5.0, 5.0, zb), backazimuth=baz, t0=1.0, trise=1.0)
        vs, ss = (:Vx, :Vy, :Vz), (:Sxx, :Syy, :Szz, :Syz, :Sxz, :Sxy)
        m0 = curvilinear_mesh(range(-10, 10, length=41), range(-9, 9, length=46), [(x, y) -> 0.0]; dz=0.5, bottom=-11, sbp=:staggered)
        Zn = [m0.z.val[i, j, k] + 0.1 * sinpi((k - 1) / (size(m0.z.val, 3) - 1)) * sin(2π * m0.x.val[i, j, k] / 3.7 + 0.3) *
              cos(2π * m0.y.val[i, j, k] / 4.3) for i in axes(m0.z.val, 1), j in axes(m0.z.val, 2), k in axes(m0.z.val, 3)]
        on = ones(size(Zn))
        iso = (; rho=2600.0 .* on, vp=5.5 .* on, vs=3.2 .* on)
        nfl = (CartData(m0.x.val, m0.y.val, Zn, iso), CartData(m0.x.val, m0.y.val, Zn, merge(iso, (; epsilon=0.2 .* on, delta=0.1 .* on,
                                                                                            gamma=0.1 .* on, tilt=30.0 .* on, azimuth=20.0 .* on))))
        twn(kind, ang, baz) = TeleseismicWave(kind; angle=ang, box=(-4.5, 5.0, -4.2, 4.6, -6.0), backazimuth=baz, t0=1.0, trise=1.0)
        rng = SW.Random.Xoshiro(3)
        tfs_stage_arrays(TS) = [TS.store[k] for k in keys(TS.store) if !(k in (vs..., ss...))]
        for (mo, w, scratches, poison) in ((addfield(sm, sb), tw(:p, 30.0, 240.0, -6.0), (:strips, :full), false),
                                           (addfield(sm, sth), tw(:sv, 20.0, 130.0, -6.0), (:strips,), false),
                                           (addfield(sm, sb), tw(:sh, 25.0, 20.0, -3.0), (:strips,), false),
                                           (nfl[1], twn(:p, 30.0, 240.0), (:strips,), true), (nfl[2], twn(:sv, 20.0, 130.0), (:strips,), true))
            O = SW.ssbp3_operators(mo)
            (; nx, ny, nz, gx, gy, Zm) = O
            dt, t = 0.01, 2.5
            TSs = map(scratch -> SW.teleseismic_ssbp3(w, O, mo; absorber=:impedance, na=0, dt, nt=400, tbeg=0.0, stf=:kupper, density_unit=:kg_m3,
                                                      T=Float64, scratch), scratches)
            TS = TSs[1]
            (; i1, i2, j1, j2, kB, zs, zt, τ0, tshift, p) = TS.info
            χ = map(s -> [i1 <= i <= i2 - s[1] && j1 <= j <= j2 - s[2] && k >= kB for i in 1:nx-s[1], j in 1:ny-s[2], k in 1:nz-s[3]], kd)
            inc = map(keys(kd), values(kd)) do nm, s                # the incoming field on the grid of `nm`
                x(i) = (gx[i] + gx[i+s[1]]) / 2
                y(j) = (gy[j] + gy[j+s[2]]) / 2
                z(i, j, k) = sum(Zm[a, b, c] for a in i:i+s[1], b in j:j+s[2], c in k:k+s[3]) / 2^sum(s)
                return [TS.flip[nm] * SW.tf_interp(TS.tab[nm], SW.tf_frac(zt, zs - z(i, j, k)), (t - tshift - p[1] * x(i) - p[2] * y(j) - τ0) / TS.dτ)
                        for i in 1:nx-s[1], j in 1:ny-s[2], k in 1:nz-s[3]]
            end
            inc = NamedTuple{keys(kd)}(inc)
            for (upd, tfs, src, dst) in ((O -> O.momentum!(dt, false), SW.tfs3_momentum!, ss, vs), (O -> O.stress!(nothing, dt), SW.tfs3_stress!, vs, ss))
                D = map((false, true)) do ins                    # D[(1 - χ) f], D[χ f]
                    foreach(A -> fill!(A, 0), (O.vel..., O.str...))
                    foreach(nm -> getfield(O.F, nm) .= (χ[nm] .== ins) .* inc[nm], src)
                    upd(O)
                    return map(nm -> copy(getfield(O.F, nm)), dst)
                end
                for TS in TSs
                    foreach(A -> fill!(A, 0), (O.vel..., O.str...))
                    poison && foreach(P -> P .= 1e3 .* randn(rng, length(P)), tfs_stage_arrays(TS))
                    tfs(SW.KernelAbstractions.CPU(), TS, t, dt)
                    for (q, nm) in enumerate(dst)
                        e = χ[nm] .* D[1][q] .- .!χ[nm] .* D[2][q]
                        @test maximum(abs, getfield(O.F, nm) - e) <= 1e-12 * maximum(abs, e)
                    end
                    @test all(nm -> iszero(getfield(O.F, nm)), src) && all(nm -> iszero(TS.store[nm]), (vs..., ss...))
                    r1 = map(nm -> copy(getfield(O.F, nm)), dst)
                    foreach(A -> fill!(A, 0), (O.vel..., O.str...))
                    tfs(SW.KernelAbstractions.CPU(), TS, t, dt)
                    @test map(nm -> getfield(O.F, nm), dst) == r1
                end
            end
        end
        # a layer over a half-space (interface row): inside the box the exact background, outside nothing (at 500 m), P, SV and
        # SH from the backazimuth 240° (all components)
        mesh = curvilinear_mesh(range(-10, 10, length=41), range(-10, 10, length=41), [(x, y) -> 0.0, (x, y) -> -3.0]; dz=0.5, bottom=-16, sbp=:staggered)
        layered(mesh) = (l = mesh.z.val .< -3.0 - 1e-9; (; rho=ifelse.(l, 2800.0, 2400.0), vp=ifelse.(l, 6.0, 4.0), vs=ifelse.(l, 3.4, 2.3)))
        base = layered(mesh)
        X, Y, Z = mesh.x.val, mesh.y.val, mesh.z.val
        low = Z .< -3.0 - 1e-9
        m = addfield(mesh, base)
        Lb = SW.Layers([0.0, 3000.0], [2400.0, 2800.0], [2400 * (4000.0^2 - 2 * 2300.0^2), 2800 * (6000.0^2 - 2 * 3400.0^2)],
                       [2400 * 2300.0^2, 2800 * 3400.0^2])
        sts = [Station("in", 2.0, 1.5, 0.0; surface=true), Station("out", 7.5, -2.0, 0.0; surface=true)]
        kw = (; grid=:curvilinear, sbp=:staggered, tmax=10.0, verbose=false, stations=sts, check_resolution=false)
        wave(kind, ang; kw...) = TeleseismicWave(kind; angle=ang, box=(-5.0, 5.0, -5.0, 5.0, -8.0), backazimuth=240.0, t0=1.0, trise=3.0, kw...)
        "the exact field at the station `n` (z up; the table of `L` at the surface, delays `tshift` as `tf_tables`)"
        function exact(r, tab, tshift, pv, n)
            ex(A, t) = (f = (t - tshift - pv[1] * 1e3r.stations[n].x - pv[2] * 1e3r.stations[n].y + 5.0) / 1e-3; j = floor(Int, f); a = f - j;
                        (1 - a) * A[j+1, 1] + a * A[j+2, 1])
            return hcat([ex(tab.Vx, t) for t in r.t], [ex(tab.Vy, t) for t in r.t], [-ex(tab.Vz, t) for t in r.t])
        end
        xup(w, pv) = (pv[1] >= 0 ? w.box[1] : w.box[2], pv[2] >= 0 ? w.box[3] : w.box[4]) .* 1e3
        # the maximum errors in vx, vy, vz at "in" / peak, the maximum outside / peak
        function errors(r, w)
            vel = w.wave === :p ? (4000.0, 6000.0) : (2300.0, 3400.0)
            p = sind(w.angle) / vel[2]
            e3 = (-sind(w.backazimuth), -cosd(w.backazimuth))
            pv = p .* e3
            tshift = w.t0 - sum(pv .* xup(w, pv)) - SW.vertical_delay(Lb, [real(SW.vslow(v, p)) for v in vel], -1e3w.box[5])
            fk = w.wave === :sh ? Val(:sh) : Val(:psv)
            tab = SW.teleseismic_tables_cv(w, fk, SW.rotation(fk, e3, (-e3[2], e3[1])), p, Lb, [0.0], (:Vx, :Vy, :Vz), -5.0, 25.0, 1e-3, :kupper, Float64)
            e = exact(r, tab, tshift, pv, 1)
            return ntuple(c -> maximum(abs, r.v[:, c, 1] .- e[:, c]) / maximum(abs, e), 3)..., maximum(abs, r.v[:, :, 2]) / maximum(abs, r.v[:, :, 1])
        end
        # (measured: P 0.58, 0.42, 0.66 %, outside 2.2e-3; SV 1.21, 0.76, 1.55 %, 6.5e-3; SH 0.67, 1.20, 0.44 %, 3.7e-3. The
        # incoming field half a step early or late at one of the updates: P vz ≥ 1.9 %, outside ≥ 7.5e-3; SV vx ≥ 2.4 %, vz ≥ 2.8 %,
        # outside ≥ 8.9e-3; SH vy ≥ 2.5 %, outside ≥ 8.1e-3)
        rp = nothing
        for (kind, tol) in ((:p, (0.008, 0.006, 0.009, 3.5e-3)), (:sv, (0.016, 0.010, 0.019, 7.5e-3)), (:sh, (0.009, 0.016, 0.006, 5e-3)))
            r = simulate(m; kw..., sources=wave(kind, 20.0), T=Float64)
            @test all(errors(r, wave(kind, 20.0)) .< tol)
            kind === :p && (rp = r)
        end
        dt = rp.t[2] - rp.t[1]
        # the surface a hair (1e-9 km) above the reference column, within the tolerance of the flat-surface check: the same
        # (the incoming field was zero at those surface nodes: 1.4e-2 of the peak outside)
        Zr = copy(Z)
        Zr[:, :, end] .+= 1e-9 .* exp.(-(X[:, :, end] .^ 2 .+ Y[:, :, end] .^ 2) ./ 8)
        @test norm(simulate(CartData(X, Y, Zr, m.fields); kw..., sources=wave(:p, 20.0), dt, T=Float64).v - rp.v) < 1e-6 * norm(rp.v)
        # Float32, the first 5 s (measured: 3e-7)
        r32 = simulate(m; kw..., tmax=nothing, nt=115, sources=wave(:p, 20.0), dt, T=Float32)
        @test norm(r32.v - rp.v[1:115, :, :]) / norm(rp.v[1:115, :, :]) < 1e-5
        # late in a run (1000 s: the time in table steps and a fraction, split on the host; measured 7e-8, the same as at the
        # start; with the time in Float32 1.7e-6 at 200 s)
        lw = TeleseismicWave(:p; angle=20.0, box=(-5.0, 5.0, -5.0, 5.0, -8.0), backazimuth=240.0, t0=1001.0, trise=3.0)
        rl = simulate(m; kw..., tmax=nothing, nt=115, tbeg=1000.0, sources=lw, dt, T=Float64)
        @test norm(simulate(m; kw..., tmax=nothing, nt=115, tbeg=1000.0, sources=lw, dt, T=Float32).v - rl.v) / norm(rl.v) < 5e-7
        # checkpoints: an interrupted run restarts bit for bit
        f = joinpath(mktempdir(), "ck")
        ckw = (; kw..., tmax=nothing, nt=115, sources=wave(:p, 20.0), dt, T=Float32, checkpoint=f, checkpoint_every=20)
        @test_throws "interrupted" simulate(m; ckw..., snapshot_every=30, callback=(w, t) -> t > 2.5 && error("interrupted"))
        @test simulate(m; ckw..., restart=true).v == r32.v
        # invariant in y: the 2D solver on the same x-z mesh (backazimuth 90°; measured: 1.6e-3, 1.5e-3 of the peak, the field
        # scattered from the sides of the box in y); vy zero
        m2 = (me = curvilinear_mesh(range(-10, 10, length=41), [x -> 0.0, x -> -3.0]; dz=0.5, bottom=-16, sbp=:staggered); addfield(me, layered(me)))
        st2 = [Station("in", 2.0, 0.0, 0.0; surface=true), Station("deep", -1.0, 0.0, -6.0)]
        w2(box) = TeleseismicWave(:sv; angle=20.0, box, backazimuth=90.0, t0=1.0, trise=3.0)
        r3 = simulate(m; kw..., stations=st2, sources=w2((-5.0, 5.0, -5.0, 5.0, -8.0)), dt, T=Float64)
        r2 = simulate(m2; kw..., stations=st2, sources=w2((-5.0, 5.0, -8.0)), dt, T=Float64)
        pk = maximum(abs, r2.v)
        @test maximum(abs, r3.v[:, 1, :] - r2.v[:, 1, :]) < 3e-3pk && maximum(abs, r3.v[:, 3, :] - r2.v[:, 2, :]) < 3e-3pk && iszero(r3.v[:, 2, :])
        # TTI layers with an azimuth: the background of the anisotropic layer solver along the box (measured: 2.9 %, outside 8e-3)
        th = (; epsilon=ifelse.(low, 0.1, 0.2), delta=ifelse.(low, 0.03, 0.05), gamma=ifelse.(low, 0.08, 0.15), tilt=ifelse.(low, -20.0, 35.0),
              azimuth=ifelse.(low, 60.0, -30.0))
        C(ρ, vp, vs, l) = SW.tti_voigt(ρ, vp, vs, l ? 0.1 : 0.2, l ? 0.03 : 0.05, l ? 0.08 : 0.15, deg2rad(l ? -20.0 : 35.0), deg2rad(l ? 60.0 : -30.0))
        La = SW.AnisoLayers([0.0, 3000.0], [2400.0, 2800.0], [C(2400.0, 4000.0, 2300.0, false), C(2800.0, 6000.0, 3400.0, true)])
        w = wave(:sv, 20.0)
        r = simulate(addfield(mesh, merge(base, th)); kw..., sources=w, dt, T=Float64)
        e3 = (-sind(240.0), -cosd(240.0))
        pa = SW.aniso_incidence(La, :sv, 20.0, e3)
        ηs = [abs(real(SW.aniso_layer_waves(La.rho[j], La.C[j], pa .* e3, e3)[1][5])) for j in 1:2]
        tab = SW.teleseismic_tables_cv(w, La, pa .* e3, e3, [0.0], (:Vx, :Vy, :Vz), -5.0, 25.0, 1e-3, :kupper, Float64)[1]
        ea = exact(r, tab, w.t0 - sum(pa .* e3 .* xup(w, pa .* e3)) - SW.vertical_delay(La, ηs, 8000.0), pa .* e3, 1)
        @test maximum(abs, r.v[:, :, 1] - ea) < 0.04 * maximum(abs, ea)
        @test maximum(abs, r.v[:, :, 2]) < 1.2e-2 * maximum(abs, r.v[:, :, 1])
        # a scatterer (vs) and a Q body inside the box (memory variables): the scattered field leaves the box (measured: at
        # "in" 1.4e-2 and 4.3e-3 of the peak from the layered run, at "out" 7.2e-3 and 2.9e-3, layered 2.2e-3)
        qb = @. (abs(X) < 2) & (abs(Y) < 2) & (-5.0 < Z < -3.5)
        pk = maximum(abs, rp.v[:, :, 1])
        rs = simulate(addfield(mesh, merge(base, (; vs=ifelse.(qb, 2.8, base.vs)))); kw..., sources=wave(:p, 20.0), dt, T=Float64)
        @test 5e-3 < maximum(abs, rs.v[:, :, 1] - rp.v[:, :, 1]) / pk < 3e-2 && maximum(abs, rs.v[:, :, 2]) > 2 * maximum(abs, rp.v[:, :, 2])
        rq = simulate(addfield(mesh, merge(base, (; Qp=ifelse.(qb, 20.0, Inf), Qs=ifelse.(qb, 10.0, Inf)))); kw..., sources=wave(:p, 20.0), dt, T=Float64)
        @test all(isfinite, rq.v) && 1e-3 < maximum(abs, rq.v[:, :, 1] - rp.v[:, :, 1]) / pk < 1e-2
        # the Cerjan sponge (na = 8: the box 18 nodes from the sides and the bottom; measured as with the impedance terms: 0.58,
        # 0.43, 0.66 %, outside 2.2e-3)
        mc = (me = curvilinear_mesh(range(-14, 14, length=57), range(-14, 14, length=57), [(x, y) -> 0.0, (x, y) -> -3.0]; dz=0.5, bottom=-20,
                                    sbp=:staggered); addfield(me, layered(me)))
        rc = simulate(mc; kw..., sources=wave(:p, 20.0), absorber=:cerjan, na=8, dt, T=Float64)
        @test all(errors(rc, wave(:p, 20.0)) .< (0.008, 0.006, 0.009, 3.5e-3))
        @test_throws "18 nodes from the sides" simulate(m; kw..., tmax=0.1, sources=wave(:p, 20.0), absorber=:cerjan, na=8)
        # the M-PML (na = 8, the same margin)
        rm = simulate(mc; kw..., sources=wave(:p, 20.0), absorber=:mpml, na=8, dt, T=Float64)
        @test all(errors(rm, wave(:p, 20.0)) .< (0.008, 0.006, 0.009, 3.5e-3))
        @test_throws "18 nodes from the sides" simulate(m; kw..., tmax=0.1, sources=wave(:p, 20.0), absorber=:pml, na=8)
        # a station within a cell of the box boundary: a warning
        @test_logs (:warn, r"within a cell of the box boundary") match_mode=:any simulate(m; kw..., tmax=0.1, sources=wave(:p, 20.0),
                                                                                           stations=[Station("edge", 5.2, 0.0, 0.0; surface=true)])
        # the start: the wave already in the box at tbeg: error, its onset: a warning. Errors: the box (2D, too close to the
        # sides in y, too narrow in y), Q, a fluid, topography or no layering along the box boundary, two waves
        O = SW.ssbp3_operators(m)
        setup(w, model=m; O=O, tbeg=0.0) = SW.teleseismic_ssbp3(w, O, model; absorber=:impedance, na=0, dt=0.04, nt=100, tbeg, stf=:kupper,
                                                                 density_unit=:kg_m3, T=Float64)
        @test_throws "already in the box at the start" setup(wave(:p, 20.0); tbeg=3.0)
        @test_logs (:warn, r"not quite zero in the box at the start") match_mode=:any setup(wave(:p, 20.0); tbeg=1.15)
        # a short run that ends before the wave arrives (the tables hold only its precursors): no error
        @test SW.teleseismic_ssbp3(TeleseismicWave(:p; angle=20.0, box=(-5.0, 5.0, -5.0, 5.0, -8.0), backazimuth=240.0, t0=3.0, trise=1.0), O, m;
                                   absorber=:impedance, na=0, dt=0.04, nt=10, tbeg=0.0, stf=:kupper, density_unit=:kg_m3, T=Float64) isa NamedTuple
        w45 = wave(:p, 45.0)
        bw(box) = TeleseismicWave(:p; angle=20.0, box, trise=2.0)
        @test_throws "box needs 5 values in 3D" setup(bw((-5.0, 5.0, -8.0)))
        @test_throws "nodes from the sides" setup(bw((-5.0, 5.0, -6.0, 5.0, -8.0)))
        @test_throws "wider" setup(bw((-5.0, 5.0, -2.0, 2.0, -8.0)))
        @test_throws "nodes from the bottom" setup(bw((-5.0, 5.0, -5.0, 5.0, -14.0)))
        @test_throws "deeper than 5 rows" setup(bw((-5.0, 5.0, -5.0, 5.0, -0.5)))
        @test_throws "elastic" setup(w45, addfield(mesh, merge(base, (; Qp=fill(100.0, size(Z)), Qs=fill(50.0, size(Z))))))
        fl = @. ((X - 5) / 1.5)^2 + (Y / 1.5)^2 + ((Z + 6) / 1)^2 <= 1
        @test_throws "fluids (vs = 0) only inside the box" setup(w45, addfield(mesh, merge(base, (; vs=ifelse.(fl, 0.0, base.vs)))))
        @test_throws "horizontally layered" setup(w45, addfield(mesh, merge(base, (; vp=ifelse.(fl, 5.0, base.vp)))))
        hm = (me = curvilinear_mesh(range(-10, 10, length=41), range(-10, 10, length=41), [hl, (x, y) -> -3.0]; dz=0.5, bottom=-16, sbp=:staggered);
              addfield(me, layered(me)))
        @test_throws "flat along the box" setup(TeleseismicWave(:p; angle=20.0, box=(-1.0, 5.0, -5.0, 5.0, -8.0), trise=2.0), hm; O=SW.ssbp3_operators(hm))
        ekw = (; grid=:curvilinear, sbp=:staggered, dt=0.02, tmax=0.05, verbose=false, check_resolution=false)
        @test_throws "one TeleseismicWave" simulate(m; ekw..., sources=[w45, w45])
    end
    cvpart(5) && @testset "staggered SBP 2/1 in 3D: PML and M-PML (experimental)" begin
        # x and y alike: a vertical force in the middle of a square model, stations mirrored at the diagonal (two in the
        # layers); fewer late reverberations than with the sponge of the same width
        mesh = curvilinear_mesh(range(0, 6, length=31), range(0, 6, length=31), [(x, y) -> 0.0]; dz=0.2, bottom=-4, sbp=:staggered)
        o = ones(size(mesh.x.val))
        m = addfield(mesh, (; rho=2600 .* o, vp=4.0 .* o, vs=2.3 .* o))
        sts = [Station("a", 4.6, 3.0, 0.0; surface=true), Station("b", 3.0, 4.6, 0.0; surface=true), Station("c", 5.6, 0.8, -2.0), Station("d", 0.8, 5.6, -2.0)]
        kw = (; grid=:curvilinear, sbp=:staggered, tmax=6.0, sources=ForceSource(3.0, 3.0, -1.0; fz=1e15, trise=0.8), stations=sts, T=Float64,
              verbose=false, na=6)
        late(r) = maximum(abs, r.v[r.t .> 4, :, 1:2]) / maximum(abs, r.v[:, :, 1:2])
        rc = simulate(m; kw..., absorber=:cerjan)
        for ab in (:pml, :mpml)
            r = simulate(m; kw..., absorber=ab)
            @test norm(r.v[:, 1, 1] - r.v[:, 2, 2]) < 1e-10 * norm(r.v[:, 1, 1]) && norm(r.v[:, 3, 1] - r.v[:, 3, 2]) < 1e-10 * norm(r.v[:, 3, 1])
            @test norm(r.v[:, 1, 3] - r.v[:, 2, 4]) < 1e-10 * norm(r.v[:, 1, 3]) && norm(r.v[:, 3, 3] - r.v[:, 3, 4]) < 1e-10 * norm(r.v[:, 3, 3])
            @test late(r) < late(rc)
        end
        # long-time stability (40 s; growth = max |v| in the last 10 s / in the first 10 s): TTI with an azimuth, attenuation,
        # a hill in a corner of the layers; Float32 against Float64
        tq = curvilinear_mesh(range(0, 10, length=31), range(0, 10, length=31), [(x, y) -> 0.6 * exp(-((x - 9.3)^2 + (y - 9.0)^2) / 0.5)];
                              dz=1 / 3, bottom=-3, sbp=:staggered)
        o = ones(size(tq.x.val))
        mq = addfield(tq, (; rho=2600 .* o, vp=4.0 .* o, vs=2.3 .* o, Qp=50 .* o, Qs=25 .* o, epsilon=0.25 .* o, delta=-0.05 .* o, gamma=0.15 .* o,
                           tilt=30 .+ 2 .* tq.x.val, azimuth=20 .+ 3 .* tq.y.val))
        qkw = (; grid=:curvilinear, sbp=:staggered, tmax=40.0, record_every=10, verbose=false, wavefield=false, T=Float64, check_resolution=false, na=6,
               sources=MomentTensorSource(5.0, 5.0, -1.0, 1e15, (1.0, -0.5, -0.5, 0.3, 0.6, 0.2); trise=1.5),
               stations=[Station("pml", 9.75, 5.0, 0.0; surface=true), Station("in", 7.0, 6.0, 0.0; surface=true), Station("deep", 5.0, 5.0, -2.9)])
        growth(r) = maximum(abs, r.v[r.t .>= 30, :, :]) / maximum(abs, r.v[r.t .< 10, :, :])
        for ab in (:pml, :mpml)
            @test growth(simulate(mq; qkw..., absorber=ab)) < 1e-2
        end
        r64 = simulate(mq; qkw..., tmax=8.0, record_every=1, absorber=:pml)
        r32 = simulate(mq; qkw..., tmax=8.0, record_every=1, absorber=:pml, dt=r64.t[2] - r64.t[1], T=Float32)
        @test norm(r32.v - r64.v) / norm(r64.v) < 1e-4
        # an interrupted run restarts bit for bit; the snapshot planes
        ckw = (; kw..., absorber=:mpml, stations=sts[1:2])
        ref = simulate(m; ckw...)
        f = joinpath(mktempdir(), "ck")
        @test_throws "interrupted" simulate(m; ckw..., checkpoint=f, checkpoint_every=40, snapshot_every=50, callback=(w, t) -> t > 3 && error("interrupted"))
        @test simulate(m; ckw..., checkpoint=f, checkpoint_every=40, restart=true).v == ref.v
        dir = mktempdir()
        rp = simulate(m; ckw..., snapshot_every=50, snapshot_dir=dir, snapshots=Snapshots(fs=true, xz=3.0, quantities=(:v, :ps)))
        s = read_snapshots(joinpath(dir, "swpc.3d.xz.v.nc"))
        @test rp.v == ref.v && length(s.t) > 2 && all(isfinite, s["Vz", length(s.t)])
        @test_throws "too small for a PML" simulate(m; kw..., tmax=0.1, absorber=:pml, na=15)
    end
    cvpart(3) && @testset "staggered SBP 2/1: snapshot planes (netCDF)" begin
        # 3D: the free surface against the wavefield at the top nodes, a horizontal plane through the hill (zero and NaN above
        # it), the displacement against that of stations on the same nodes (the plane after step n: u(tₙ₊₁)), the peaks
        topos(x, y) = 1.0 * exp(-(x^2 + y^2) / 10)
        mesh = curvilinear_mesh(range(-6, 6, length=31), range(-5, 5, length=26), [topos]; dz=0.4, bottom=-8, sbp=:staggered)
        o = ones(size(mesh.x.val))
        m = addfield(mesh, (; rho=2600 .* o, vp=5.5 .* o, vs=3.2 .* o))
        nst = [Station("n$q", x, y, 0.0; surface=true) for (q, (x, y)) in enumerate(((-2.0, 0.6), (0.4, -1.4), (3.2, 2.2)))]
        kw = (; grid=:curvilinear, sbp=:staggered, tmax=1.5, sources=[DoubleCoupleSource(-1.0, 0.5, -5.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0)],
              T=Float64, verbose=false, stations=nst)
        dir = mktempdir()
        last = Ref{Any}()
        r = simulate(m; kw..., snapshot_every=20, snapshot_dir=dir, snapshots=Snapshots(fs=true, xy=0.3, quantities=(:v, :u)),
                     callback=(w, t) -> (last[] = (map(copy, w.fields.V), t)))
        s, su = read_snapshots(joinpath(dir, "swpc.3d.fs.v.nc")), read_snapshots(joinpath(dir, "swpc.3d.fs.u.nc"))
        V, t = last[]
        k = length(s.t)
        @test s.t[end] ≈ t rtol = 1e-6
        @test all(c -> isapprox(s[("Vx", "Vy", "Vz")[c], k], V[c][:, :, end]; rtol=1e-6), 1:3)   # (Float32 in the file)
        x, y = s.axes[1][2], s.axes[2][2]
        dt = r.t[2] - r.t[1]
        k = findlast(t -> round(Int, t / dt) + 2 <= length(r.t), su.t)
        n = round(Int, su.t[k] / dt)
        for (q, st) in enumerate(nst), (c, nm) in enumerate(("Ux", "Uy", "Uz"))
            i, j = argmin(abs.(x .- st.x)), argmin(abs.(y .- st.y))
            @test su[nm, k][i, j] ≈ r.u[n+2, c, q] rtol = 1e-5 atol = 1e-6 * maximum(abs, r.u[:, :, q])
        end
        @test all(>(0), s["max-A"]) && maximum(s["max-V"]) >= maximum(abs, s["Vz", k])
        xy = read_snapshots(joinpath(dir, "swpc.3d.xy.v.nc"))
        air = isnan.(xy["rho"])
        @test 0 < count(air) < length(air) && all(iszero, xy["Vz", length(xy.t)][air]) && all(r -> isapprox(r, 2.6; rtol=1e-6), xy["rho"][.!air]) &&
              all(r -> isapprox(r, 2.6 * 3.2^2; rtol=1e-6), xy["mu"][.!air])                   # (g/cm³, GPa)
        # restart: the planes go on from the checkpoint (displacement, peaks), the earlier snapshots stay in the files
        f = joinpath(mktempdir(), "ck")
        d1, d2 = mktempdir(), mktempdir()
        pk = (; snapshot_every=20, snapshots=Snapshots(fs=true, quantities=(:v, :u)))
        simulate(m; kw..., pk..., snapshot_dir=d1)
        @test_throws "interrupted" simulate(m; kw..., pk..., snapshot_dir=d2, checkpoint=f, checkpoint_every=30,
                                            callback=(w, t) -> t > 0.8 && error("interrupted"))
        simulate(m; kw..., pk..., snapshot_dir=d2, checkpoint=f, checkpoint_every=30, restart=true)
        a, b = (read_snapshots(joinpath(d, "swpc.3d.fs.u.nc")) for d in (d1, d2))
        @test a["Uz", length(a.t)] == b["Uz", length(b.t)] && a.t == b.t && a["Uz", 2] == b["Uz", 2]
        @test read_snapshots(joinpath(d1, "swpc.3d.fs.v.nc"))["max-A"] == read_snapshots(joinpath(d2, "swpc.3d.fs.v.nc"))["max-A"]
        # 2D P-SV and SH: the section of the model
        topo2(x) = 1.0 * exp(-x^2 / 10)
        mesh = curvilinear_mesh(range(-6, 6, length=31), [topo2]; dz=0.4, bottom=-8, sbp=:staggered)
        o = ones(size(mesh.x.val))
        m2 = addfield(mesh, (; rho=2600 .* o, vp=5.5 .* o, vs=3.2 .* o))
        for (wave, src, nm) in ((:psv, ForceSource(0.0, 0.0, -3.0; fz=1e14), "Vz"), (:sh, ForceSource(0.0, 0.0, -3.0; fy=1e14), "Vy"))
            dir = mktempdir()
            simulate(m2; kw..., stations=Station[], wave, sources=src, snapshot_every=5, snapshot_dir=dir, snapshots=Snapshots(xz=true))
            s = read_snapshots(joinpath(dir, "swpc.$wave.xz.v.nc"))
            air = isnan.(s["rho"])
            @test first.(s.axes) == ("x", "z") && maximum(abs, s[nm, length(s.t)]) > 0 && any(air) && all(iszero, s[nm, length(s.t)][air])
        end
        @test_throws "SH snapshots have no :ps" simulate(m2; kw..., wave=:sh, sources=ForceSource(0.0, 0.0, -3.0; fy=1e14), snapshot_every=20,
                                                         snapshot_dir=mktempdir(), snapshots=Snapshots(xz=true, quantities=(:ps,)))
        @test_throws "only xz" simulate(m2; kw..., snapshot_every=20, snapshot_dir=mktempdir(), snapshots=Snapshots(fs=true))
        # the divergence and rotation (:ps), 2D with a hill and an interface: against centred differences of the velocities on
        # the plane (away from the interface; measured: 2.9 %, 2.0 %, the error of the differences)
        topop(x) = 1.0 * exp(-x^2 / 8)
        mohop(x) = -6.0 + 0.5 * sin(2π * x / 12)
        mesh = curvilinear_mesh(range(-15, 15, length=301), [topop, mohop]; dz=0.1, bottom=-15, sbp=:staggered)
        X, Z = mesh.x.val, mesh.z.val
        low = Z .< mohop.(X) .- 1e-9
        mp = addfield(mesh, (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 4.0), vs=ifelse.(low, 3.75, 2.3)))
        dir = mktempdir()
        simulate(mp; grid=:curvilinear, sbp=:staggered, tmax=3.6, sources=DoubleCoupleSource(2.0, 0.0, -4.0; Mw=3.0, strike=0, dip=45, rake=90, trise=1.0),
                 T=Float64, verbose=false, snapshot_every=200, snapshot_dir=dir, snapshots=Snapshots(xz=true, quantities=(:v, :ps)))
        v, p = read_snapshots(joinpath(dir, "swpc.psv.xz.v.nc")), read_snapshots(joinpath(dir, "swpc.psv.xz.ps.nc"))
        @test p.variables ⊇ ["divergence", "rotation"]
        x, d = v.axes[1][2], v.axes[2][2]
        k = length(v.t)
        Vx, Vz, D, R = v["Vx", k], v["Vz", k], p["divergence", k], p["rotation", k]
        I = [(i, j) for i in 20:length(x)-20, j in 2:length(d)-1 if !iszero(Vx[i, j-1]) && -d[j] < topop(x[i]) - 0.5 && abs(-d[j] - mohop(x[i])) > 0.5]
        ∂x(A, i, j) = (A[i+1, j] - A[i-1, j]) / (1e3 * (x[i+1] - x[i-1]))
        ∂z(A, i, j) = -(A[i, j+1] - A[i, j-1]) / (1e3 * (d[j+1] - d[j-1]))             # (z up; the axis is depth)
        dfd, rfd = [∂x(Vx, i, j) + ∂z(Vz, i, j) for (i, j) in I], [∂z(Vx, i, j) - ∂x(Vz, i, j) for (i, j) in I]
        @test norm([D[i, j] for (i, j) in I] - dfd) < 0.04norm(dfd)
        @test norm([R[i, j] for (i, j) in I] - rfd) < 0.04norm(rfd)
        # 3D: the rotation about y and about x on sections, about z on a horizontal plane (measured: 6.7 %, 4.7 %, 5.3 %; 200 m)
        mesh = curvilinear_mesh(range(-6, 6, length=61), range(-5, 5, length=51), [topos]; dz=0.2, bottom=-6, sbp=:staggered)
        o = ones(size(mesh.x.val))
        dir = mktempdir()
        simulate(addfield(mesh, (; rho=2600 .* o, vp=5.5 .* o, vs=3.2 .* o)); kw..., stations=Station[], tmax=2.0, snapshot_every=50,
                 snapshot_dir=dir, snapshots=Snapshots(xy=-2.0, xz=0.5, yz=0.4, quantities=(:v, :ps)))
        for (pl, a, b, rot) in (("xz", "Vx", "Vz", "rot_y"), ("xy", "Vx", "Vy", "rot_z"), ("yz", "Vy", "Vz", "rot_x"))
            v, p = read_snapshots(joinpath(dir, "swpc.3d.$pl.v.nc")), read_snapshots(joinpath(dir, "swpc.3d.$pl.ps.nc"))
            k = length(v.t)
            A, B, R = v[a, k], v[b, k], p[rot, k]
            g1, g2 = v.axes[1][2], v.axes[2][2]
            s2 = pl == "xy" ? 1 : -1                                                   # (the axis z is depth)
            d1(F, i, j) = (F[i+1, j] - F[i-1, j]) / (1e3 * (g1[i+1] - g1[i-1]))
            d2(F, i, j) = s2 * (F[i, j+1] - F[i, j-1]) / (1e3 * (g2[j+1] - g2[j-1]))
            top(i) = pl == "xz" ? topos(g1[i], 0.5) : topos(0.4, g1[i])
            J = [(i, j) for i in 3:length(g1)-2, j in 3:length(g2)-2 if pl == "xy" || -g2[j] < top(i) - 0.6]
            fd = pl == "xz" ? [d2(A, i, j) - d1(B, i, j) for (i, j) in J] : [d1(B, i, j) - d2(A, i, j) for (i, j) in J]
            @test norm([R[i, j] for (i, j) in J] - fd) < 0.08norm(fd)
        end
    end
    cvpart(4) && @testset "staggered SBP 2/1: Born modelling against finite differences (2D P-SV, SH, 3D)" begin
        # a hill, a curved interface (interface rows with different spacings above and below), Q, VTI, TTI; the background
        # equals `simulate` bit for bit, the Born seismograms the central differences (the time step given: it depends on
        # the model)
        hill(x) = 1.2 * exp(-x^2 / 12)
        mh(x) = -4.0 + 0.6 * sin(2π * x / 10)
        mesh = curvilinear_mesh(range(-8, 8, length=41), [hill, mh]; dz=(0.3, 0.45), bottom=-10, sbp=:staggered)
        X, Z = mesh.x.val, mesh.z.val
        low = Z .< mh.(X) .- 1e-9
        base = (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2), Qp=ifelse.(low, 300.0, 60.0),
                Qs=ifelse.(low, 150.0, 30.0), epsilon=ifelse.(low, 0.05, 0.15), delta=ifelse.(low, 0.02, 0.06), gamma=ifelse.(low, 0.03, 0.1))
        bump(c, s) = @. exp(-((X - c[1])^2 + (Z - c[2])^2) / s)
        δ = (; rho=50 .* bump((0.5, -2), 4), vp=0.1 .* bump((-2, -4), 3), vs=0.08 .* bump((2, 0.2), 3) .+ 0.05 .* bump((-7.5, -5), 2),
             Qp=20 .* bump((0, -1), 4), Qs=10 .* bump((1, -3), 4), epsilon=0.05 .* bump((1, -1), 4), delta=0.05 .* bump((-1, -2), 4),
             gamma=0.04 .* bump((0, -3), 4))
        sts = [[Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -6:3:6]; Station("d", 0.3, 0.0, -6.0)]
        psv = [DoubleCoupleSource(-2.0, 0.0, -5.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0), ForceSource(2.0, 0.0, -2.5; fz=1e14, fx=3e13, trise=1.0)]
        sh = [DoubleCoupleSource(-2.03, 0.0, -4.71; Mw=4.0, strike=90, dip=60, rake=20, trise=1.0), ForceSource(2.07, 0.0, -2.33; fy=1e14, trise=0.8)]
        function bornfd(mesh, base, δ, kw)
            m = addfield(mesh, base)
            kw = merge(kw, (; dt=simulate(m; kw..., tmax=0.1, verbose=false).t[2]))
            b0, δd = born(m, addfield(mesh, δ); kw...)
            r = simulate(m; kw..., verbose=false)
            sp(s) = simulate(addfield(mesh, merge(base, NamedTuple{keys(δ)}(map(k -> base[k] .+ s .* δ[k], keys(δ))))); kw..., verbose=false)
            P, M = sp(1e-3), sp(-1e-3)
            return b0.v == r.v && b0.stress == r.stress, maximum(abs, δd.v .- (P.v .- M.v) ./ 2e-3) / maximum(abs, δd.v),
                   maximum(abs, δd.stress .- (P.stress .- M.stress) ./ 2e-3) / maximum(abs, δd.stress), r
        end
        kw = (; grid=:curvilinear, sbp=:staggered, tmax=2.5, T=Float64, stations=sts)
        tb = merge(base, (; tilt=25 .* sin.(X ./ 3) .+ 10))
        δt = merge(δ, (; tilt=6 .* bump((0.5, -2), 4)))
        rs = Dict()
        for (name, b, d, k) in (("P-SV VTI Q", base, δ, (; sources=psv)), ("P-SV TTI Q", tb, δt, (; sources=psv)),
                                ("P-SV VTI Q, sponge", base, δ, (; sources=psv, absorber=:cerjan, na=6)),
                                ("SH VTI Q", base, δ, (; wave=:sh, sources=sh)), ("SH TTI Q", tb, δt, (; wave=:sh, sources=sh)),
                                ("P-SV TTI Q, PML", tb, δt, (; sources=psv, absorber=:pml, na=6)),
                                ("SH TTI Q, M-PML", tb, δt, (; wave=:sh, sources=sh, absorber=:mpml, na=6)))
            same, ev, es, rs[name] = bornfd(mesh, b, d, merge(kw, k))
            @test same
            @test ev < 1e-6
            @test es < 1e-6
        end
        @test rs["P-SV VTI Q"].v != rs["P-SV VTI Q, sponge"].v         # (the sponge acts)
        @test rs["P-SV TTI Q"].v != rs["P-SV TTI Q, PML"].v && rs["SH TTI Q"].v != rs["SH TTI Q, M-PML"].v
        # 3D: a hill, a tilted interface, VTI and TTI (tilt and azimuth)
        mesh3 = curvilinear_mesh(range(-5, 5, length=21), range(-4, 4, length=17), [(x, y) -> 1.0 * exp(-(x^2 + y^2) / 10), (x, y) -> -3.0 + 0.3x / 5];
                                 dz=(0.4, 0.6), bottom=-7, sbp=:staggered)
        X3, Y3, Z3 = mesh3.x.val, mesh3.y.val, mesh3.z.val
        low3 = Z3 .< (-3.0 .+ 0.3 .* X3 ./ 5) .- 1e-9; o3 = ones(size(X3))
        base3 = (; rho=ifelse.(low3, 2900.0, 2600.0), vp=ifelse.(low3, 6.5, 5.5), vs=ifelse.(low3, 3.75, 3.2), Qp=150 .* o3, Qs=80 .* o3,
                 epsilon=0.1 .* o3, delta=0.05 .* o3, gamma=0.08 .* o3, tilt=30 .+ 10 .* sin.(X3 ./ 3), azimuth=40 .+ 20 .* cos.(Y3 ./ 3))
        bump3(c, s) = @. exp(-((X3 - c[1])^2 + (Y3 - c[2])^2 + (Z3 - c[3])^2) / s)
        δ3 = (; rho=50 .* bump3((0.5, 0, -2), 4), vp=0.1 .* bump3((-1, 1, -3), 3), vs=0.08 .* bump3((2, -1, 0.2), 3), Qp=20 .* bump3((0, 1, -1), 4),
              Qs=10 .* bump3((0, 0, -2), 4), epsilon=0.05 .* bump3((1, 0, -2), 4), gamma=0.05 .* bump3((1, 1, -1), 4), delta=0.05 .* bump3((-1, 0, -2), 4),
              tilt=6 .* bump3((0.5, 0, -2), 4), azimuth=10 .* bump3((-1, 1, -3), 4))
        sts3 = [Station("s$x$y", Float64(x) + 0.1, Float64(y) - 0.1, 0.0; surface=true) for x in -3:3:3 for y in (-2, 2)]
        kw3 = (; grid=:curvilinear, sbp=:staggered, tmax=1.5, T=Float64, stations=sts3,
               sources=[DoubleCoupleSource(-1.0, 0.5, -4.0; Mw=4.0, strike=30, dip=60, rake=70, trise=0.8), ForceSource(1.0, -0.5, -2.0; fz=1e14, fy=4e13, trise=0.8)])
        for k in ((;), (; absorber=:mpml, na=4))
            same, ev, es, _ = bornfd(mesh3, base3, δ3, merge(kw3, k))
            @test same
            @test ev < 1e-6
            @test es < 1e-6
        end
        # Float32 (the Born numbers of Float32), the errors of what is not supported
        dt = simulate(addfield(mesh, base); kw..., sources=psv, tmax=0.1, verbose=false).t[2]
        _, δ32 = born(addfield(mesh, base), addfield(mesh, δ); kw..., sources=psv, dt, T=Float32)
        _, δ64 = born(addfield(mesh, base), addfield(mesh, δ); kw..., sources=psv, dt)
        @test maximum(abs, δ32.v .- δ64.v) < 1e-3 * maximum(abs, δ64.v)
        @test_throws "on one process only" born(addfield(mesh, base), addfield(mesh, δ); kw..., sources=psv, nproc=2)
    end
    cvpart(4) && @testset "staggered SBP 2/1: misfit gradient (2D P-SV) against Born and finite differences" begin
        # the model of the Born test (a hill, a curved interface with different spacings above and below, Q, VTI); the
        # gradient of every field against Born (the dot test ⟨J δm, r⟩ = ⟨δm, Jᵀ r⟩), two against finite differences
        hill(x) = 1.2 * exp(-x^2 / 12)
        mh(x) = -4.0 + 0.6 * sin(2π * x / 10)
        mesh = curvilinear_mesh(range(-8, 8, length=41), [hill, mh]; dz=(0.3, 0.45), bottom=-10, sbp=:staggered)
        X, Z = mesh.x.val, mesh.z.val
        low = Z .< mh.(X) .- 1e-9
        base = (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2), Qp=ifelse.(low, 300.0, 60.0),
                Qs=ifelse.(low, 150.0, 30.0), epsilon=ifelse.(low, 0.05, 0.15), delta=ifelse.(low, 0.02, 0.06), gamma=ifelse.(low, 0.03, 0.1))
        bump(c, s) = @. exp(-((X - c[1])^2 + (Z - c[2])^2) / s)
        δ = (; rho=50 .* bump((0.5, -2), 4), vp=0.1 .* bump((-2, -4), 3), vs=0.08 .* bump((2, 0.2), 3) .+ 0.05 .* bump((-7.5, -5), 2),
             Qp=20 .* bump((0, -1), 4), Qs=10 .* bump((1, -3), 4), epsilon=0.05 .* bump((1, -1), 4), delta=0.05 .* bump((-1, -2), 4))
        sts = [[Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -6:3:6]; Station("d", 0.3, 0.0, -6.0)]
        srcs = [DoubleCoupleSource(-2.03, 0.0, -5.0; Mw=4.0, strike=30, dip=60, rake=70, trise=1.0), ForceSource(2.07, 0.0, -2.5; fz=1e14, fx=3e13, trise=1.0)]
        m = addfield(mesh, base)
        kw = (; grid=:curvilinear, sbp=:staggered, tmax=2.5, T=Float64, sources=srcs)
        kw = merge(kw, (; dt=simulate(m; kw..., tmax=0.1, verbose=false).t[2]))
        obs = simulate(addfield(mesh, merge(base, (; vs=base.vs .* (1 .- 0.04 .* bump((0.5, -1), 3))))); kw..., stations=sts, verbose=false)
        J, g, sg = misfit_gradient(m, obs; kw..., checkpoint_steps=11)
        @test keys(g.fields) == (:rho, :vp, :vs, :epsilon, :delta, :gamma, :Qp, :Qs)
        Jof(m; k...) = L2Misfit()(simulate(m; kw..., k..., stations=sts, verbose=false).v, obs.v, obs.t)[1]
        @test Jof(m) ≈ J rtol = 1e-12
        J2, g2, _ = mktemp() do f, io                     # (the default checkpoints; verbose: their memory)
            r = redirect_stdout(() -> misfit_gradient(m, obs; kw..., illumination=true, verbose=true), io)
            close(io)
            @test occursin(r"checkpoints every \d+ steps, .* GB on the host", read(f, String))
            r
        end
        @test J2 == J
        @test all(k -> g2.fields[k] ≈ g.fields[k], keys(g.fields))
        @test minimum(g2.fields.illumination) >= 0 && maximum(g2.fields.illumination) > 0
        _, adj = L2Misfit()(simulate(m; kw..., stations=sts, verbose=false).v, obs.v, obs.t)
        for k in keys(δ)
            _, δd = born(m, addfield(mesh, NamedTuple{(k,)}((δ[k],))); kw..., stations=sts)
            @test sum(adj .* δd.v) ≈ sum(g.fields[k] .* δ[k]) rtol = 1e-10
        end
        for (f, d) in ((:vs, 0.02 .* base.vs .* bump((2, 0.2), 3)), (:vp, 0.02 .* base.vp .* bump((-2, -4), 3)))   # (at the surface, across the interface)
            fd = (Jof(addfield(mesh, merge(base, (; f => base[f] .+ 1e-3 .* d)))) - Jof(addfield(mesh, merge(base, (; f => base[f] .- 1e-3 .* d))))) / 2e-3
            @test sum(g.fields[f] .* d) ≈ fd rtol = 1e-6
        end
        # source gradients: location, moment tensor, force, timing
        ms, fs = srcs
        fdx(f) = (e = 1e-4; (Jof(m; sources=f(e)) - Jof(m; sources=f(-e))) / 2e)
        MT(; x=ms.x, z=ms.z, M=ms.M, t0=ms.t0) = MomentTensorSource(x, 0.0, z, ms.M0, M; t0, trise=ms.trise)
        FS(; x=fs.x, z=fs.z, fz=fs.F[3], trise=fs.trise) = ForceSource(x, 0.0, z; fz, fx=fs.F[1], trise)
        @test sg[1].x ≈ fdx(e -> [MT(x=ms.x + e), fs]) rtol = 1e-5
        @test sg[1].z ≈ fdx(e -> [MT(z=ms.z + e), fs]) rtol = 1e-5
        @test sg[1].M[5] ≈ fdx(e -> [MT(M=ms.M .+ (0, 0, 0, 0, e, 0)), fs]) / ms.M0 rtol = 1e-6
        @test sg[1].t0 ≈ fdx(e -> [MT(t0=e), fs]) rtol = 1e-5
        @test sg[2].x ≈ fdx(e -> [ms, FS(x=fs.x + e)]) rtol = 1e-5
        @test sg[2].z ≈ fdx(e -> [ms, FS(z=fs.z + e)]) rtol = 1e-5
        @test sg[2].F[3] ≈ fdx(e -> [ms, FS(fz=fs.F[3] + 1e13e)]) / 1e13 rtol = 1e-6
        @test sg[2].trise ≈ fdx(e -> [ms, FS(trise=fs.trise + e)]) rtol = 1e-5
        # TTI (tilt in a body: vertices of the VTI form and coupled ones) with the sponge: the dot test with all fields at once
        body = bump((0.5, -2.5), 3)
        mt = addfield(mesh, merge(base, (; tilt=30 .* body)))
        kt = merge(kw, (; absorber=:cerjan, na=6))
        δt = merge(δ, (; tilt=6 .* bump((0.5, -2), 4)))
        _, gt, _ = misfit_gradient(mt, obs; kt...)
        @test keys(gt.fields) == (:rho, :vp, :vs, :epsilon, :delta, :gamma, :tilt, :Qp, :Qs)
        b0, δd = born(mt, addfield(mesh, δt); kt..., stations=sts)
        _, adj = L2Misfit()(b0.v, obs.v, obs.t)
        @test sum(adj .* δd.v) ≈ sum(k -> sum(gt.fields[k] .* δt[k]), keys(δt)) rtol = 1e-10
        # a force on the free surface, flat and sloping: the location gradient one-sided where a shift leaves the model (up;
        # downslope), central elsewhere. A small elastic model (no Q) with VTI and a fluid pocket, no absorber, every second step
        # recorded: rho and epsilon against finite differences, `WaveformProblem`; an unstable time step raises the error that
        # `WaveformProblem` turns into Φ = Inf
        for slope in (0.0, 0.15)
            ms_ = curvilinear_mesh(range(-4, 4, length=21), [x -> slope * x]; dz=0.4, bottom=-4, sbp=:staggered)
            Xs, Zs = ms_.x.val, ms_.z.val
            os, fl = ones(size(Xs)), @. (Xs + 1.5)^2 + (Zs + 2.2)^2 < 0.6
            bs = (; rho=2600 .* os, vp=5.5 .* os, vs=ifelse.(fl, 0.0, 3.2), epsilon=ifelse.(fl, 0.0, 0.1), delta=ifelse.(fl, 0.0, 0.05))
            bmp(c, w) = @. exp(-((Xs - c[1])^2 + (Zs - c[2])^2) / w) * !fl           # (zero in the fluid)
            xs, zs = Xs[13, 1, end], Zs[13, 1, end]                                  # (on a node of the top)
            Fs(; x=xs, z=zs) = ForceSource(x, 0.0, z; fz=1e14, fx=4e13, trise=0.8)
            sts_ = [Station("a", -3.0, 0.0, 0.0; surface=true), Station("b", 2.6, 0.0, 0.0; surface=true), Station("c", 0.0, 0.0, -2.5)]
            ms = addfield(ms_, bs)
            ks = (; grid=:curvilinear, sbp=:staggered, tmax=2.0, T=Float64, absorber=:none, record_every=2)
            ks = merge(ks, (; dt=simulate(ms; ks..., record_every=1, sources=[Fs()], stations=sts_, tmax=0.1, verbose=false).t[2]))
            obs_s = simulate(addfield(ms_, merge(bs, (; vs=bs.vs .* (1 .- 0.05 .* bmp((1, -1.5), 1))))); ks..., sources=[Fs()], stations=sts_, verbose=false)
            Js(m_; src=Fs()) = L2Misfit()(simulate(m_; ks..., sources=[src], stations=sts_, verbose=false).v, obs_s.v, obs_s.t)[1]
            Jss, gs, sgs = misfit_gradient(ms, obs_s; ks..., sources=[Fs()])
            @test Jss ≈ Js(ms) rtol = 1e-12
            for (f, d) in ((:rho, 40 .* bmp((1, -1.2), 1)), (:epsilon, 0.03 .* bmp((1, -2), 1)))
                fd = (Js(addfield(ms_, merge(bs, (; f => bs[f] .+ 1e-3 .* d)))) - Js(addfield(ms_, merge(bs, (; f => bs[f] .- 1e-3 .* d))))) / 2e-3
                @test sum(gs.fields[f] .* d) ≈ fd rtol = 1e-6
            end
            e = 1e-4
            os1(f, s) = s * (-3f(0.0) + 4f(s * e) - f(2s * e)) / 2e                   # (one-sided, second order)
            @test sgs[1].z ≈ os1(q -> Js(ms; src=Fs(z=zs + q)), -1) rtol = 1e-5
            # (on the node the weights have a kink: flat, the mean of the derivatives on both sides; sloping, the one upslope)
            Jx(q) = Js(ms; src=Fs(x=xs + q))
            @test sgs[1].x ≈ (slope == 0 ? (os1(Jx, 1) + os1(Jx, -1)) / 2 : os1(Jx, 1)) rtol = 1e-5
            if slope == 0
                prob = WaveformProblem(ModelParameters(ms, :vs; basis=[bmp((1, -1.2), 1)]), obs_s; sources=[Fs()], ks...)
                Φ, gθ = objective_and_gradient(prob, [0.0])
                @test Φ ≈ objective(WaveformProblem(ModelParameters(ms, :vs; basis=[bmp((1, -1.2), 1)]), obs_s; sources=[Fs()], ks...), [0.0]) rtol = 1e-12
                @test gθ[1] ≈ (objective(prob, [1e-5]) - objective(prob, [-1e-5])) / 2e-5 rtol = 1e-6
                # (simulate: the error of the checks of the time steps; the observations: a stable run with as many samples)
                @test_throws "unstable time step" simulate(ms; ks..., dt=10ks.dt, tmax=nothing, nt=300, sources=[Fs()], stations=sts_, verbose=false)
                ou = simulate(ms; ks..., tmax=nothing, nt=300, sources=[Fs()], stations=sts_, verbose=false)
                @test_throws "unstable time step" misfit_gradient(ms, ou; ks..., dt=10ks.dt, tmax=nothing, nt=300, sources=[Fs()])
                @test objective(WaveformProblem(ModelParameters(ms, :vs; basis=[bmp((1, -1.2), 1)]), ou; sources=[Fs()], ks..., dt=10ks.dt,
                                                tmax=nothing, nt=300), [0.0]) == Inf
            end
        end
        # Float32; the errors of what is not supported (yet)
        _, g32, _ = misfit_gradient(m, obs; kw..., T=Float32)
        @test norm(g32.fields.vs .- g.fields.vs) < 1e-3 * norm(g.fields.vs)
        @test_throws "on one process only" misfit_gradient(m, obs; kw..., nproc=2)
    end
    cvpart(4) && @testset "staggered SBP 2/1: misfit gradients (SH, 3D) against Born and finite differences" begin
        # SH: the model of the P-SV test; every field against Born, vs and the sources against finite differences
        hill(x) = 1.2 * exp(-x^2 / 12)
        mh(x) = -4.0 + 0.6 * sin(2π * x / 10)
        mesh = curvilinear_mesh(range(-8, 8, length=41), [hill, mh]; dz=(0.3, 0.45), bottom=-10, sbp=:staggered)
        X, Z = mesh.x.val, mesh.z.val
        low = Z .< mh.(X) .- 1e-9
        base = (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2), Qp=ifelse.(low, 300.0, 60.0),
                Qs=ifelse.(low, 150.0, 30.0), epsilon=ifelse.(low, 0.05, 0.15), delta=ifelse.(low, 0.02, 0.06), gamma=ifelse.(low, 0.03, 0.1))
        bump(c, s) = @. exp(-((X - c[1])^2 + (Z - c[2])^2) / s)
        δ = (; rho=50 .* bump((0.5, -2), 4), vs=0.08 .* bump((2, 0.2), 3) .+ 0.05 .* bump((-7.5, -5), 2), Qs=10 .* bump((1, -3), 4),
             gamma=0.04 .* bump((0, -3), 4))
        sts = [[Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -6:3:6]; Station("d", 0.3, 0.0, -6.0)]
        srcs = [DoubleCoupleSource(-2.03, 0.0, -4.71; Mw=4.0, strike=90, dip=60, rake=20, trise=1.0), ForceSource(2.07, 0.0, -2.33; fy=1e14, trise=0.8)]
        m = addfield(mesh, base)
        kw = (; grid=:curvilinear, sbp=:staggered, wave=:sh, tmax=2.5, T=Float64, sources=srcs)
        kw = merge(kw, (; dt=simulate(m; kw..., tmax=0.1, verbose=false).t[2]))
        obs = simulate(addfield(mesh, merge(base, (; vs=base.vs .* (1 .- 0.04 .* bump((0.5, -1), 3))))); kw..., stations=sts, verbose=false)
        J, g, sg = misfit_gradient(m, obs; kw...)
        @test keys(g.fields) == (:rho, :vp, :vs, :epsilon, :delta, :gamma, :Qp, :Qs)
        @test all(k -> all(iszero, g.fields[k]), (:vp, :epsilon, :delta, :Qp))             # (SH: no P waves)
        Jof(m; k...) = L2Misfit()(simulate(m; kw..., k..., stations=sts, verbose=false).v, obs.v, obs.t)[1]
        @test Jof(m) ≈ J rtol = 1e-12
        _, adj = L2Misfit()(simulate(m; kw..., stations=sts, verbose=false).v, obs.v, obs.t)
        for k in keys(δ)
            _, δd = born(m, addfield(mesh, NamedTuple{(k,)}((δ[k],))); kw..., stations=sts)
            @test sum(adj .* δd.v) ≈ sum(g.fields[k] .* δ[k]) rtol = 1e-10
        end
        for (f, d) in ((:vs, 0.02 .* base.vs .* bump((2, 0.2), 3)), (:rho, 50 .* bump((0.5, -2), 4)), (:gamma, 0.04 .* bump((0, -3), 4)))
            @test sum(g.fields[f] .* d) ≈ (Jof(addfield(mesh, merge(base, (; f => base[f] .+ 1e-3 .* d)))) -
                                           Jof(addfield(mesh, merge(base, (; f => base[f] .- 1e-3 .* d))))) / 2e-3 rtol = 1e-6
        end
        ms, fs = srcs
        fdx(f) = (e = 1e-4; (Jof(m; sources=f(e)) - Jof(m; sources=f(-e))) / 2e)
        MT(; x=ms.x, z=ms.z, M=ms.M) = MomentTensorSource(x, 0.0, z, ms.M0, M; trise=ms.trise)
        FS(; x=fs.x, fy=fs.F[2], trise=fs.trise) = ForceSource(x, 0.0, fs.z; fy, trise)
        @test sg[1].x ≈ fdx(e -> [MT(x=ms.x + e), fs]) rtol = 1e-5
        @test sg[1].z ≈ fdx(e -> [MT(z=ms.z + e), fs]) rtol = 1e-5
        @test sg[1].M[4] ≈ fdx(e -> [MT(M=ms.M .+ (0, 0, 0, e, 0, 0)), fs]) / ms.M0 rtol = 1e-6
        @test sg[2].x ≈ fdx(e -> [ms, FS(x=fs.x + e)]) rtol = 1e-5
        @test sg[2].F[2] ≈ fdx(e -> [ms, FS(fy=fs.F[2] + 1e13e)]) / 1e13 rtol = 1e-6
        @test sg[2].trise ≈ fdx(e -> [ms, FS(trise=fs.trise + e)]) rtol = 1e-5
        # SH TTI (a tilted body) with the sponge: all fields at once
        mt = addfield(mesh, merge(base, (; tilt=30 .* bump((0.5, -2.5), 3))))
        kt = merge(kw, (; absorber=:cerjan, na=6))
        δt = merge(δ, (; tilt=6 .* bump((0.5, -2), 4)))
        _, gt, _ = misfit_gradient(mt, obs; kt...)
        b0, δd = born(mt, addfield(mesh, δt); kt..., stations=sts)
        _, adj = L2Misfit()(b0.v, obs.v, obs.t)
        @test sum(adj .* δd.v) ≈ sum(k -> sum(gt.fields[k] .* δt[k]), keys(δt)) rtol = 1e-10
        # 3D: a hill, a tilted interface, VTI and Q, then TTI (tilt and azimuth) with the sponge: all fields against Born,
        # the sources against finite differences
        mesh3 = curvilinear_mesh(range(-5, 5, length=21), range(-4, 4, length=17), [(x, y) -> 1.0 * exp(-(x^2 + y^2) / 10), (x, y) -> -3.0 + 0.3x / 5];
                                 dz=(0.4, 0.6), bottom=-7, sbp=:staggered)
        X3, Y3, Z3 = mesh3.x.val, mesh3.y.val, mesh3.z.val
        low3 = Z3 .< (-3.0 .+ 0.3 .* X3 ./ 5) .- 1e-9; o3 = ones(size(X3))
        base3 = (; rho=ifelse.(low3, 2900.0, 2600.0), vp=ifelse.(low3, 6.5, 5.5), vs=ifelse.(low3, 3.75, 3.2), Qp=150 .* o3, Qs=80 .* o3,
                 epsilon=0.1 .* o3, delta=0.05 .* o3, gamma=0.08 .* o3)
        bump3(c, s) = @. exp(-((X3 - c[1])^2 + (Y3 - c[2])^2 + (Z3 - c[3])^2) / s)
        δ3 = (; rho=50 .* bump3((0.5, 0, -2), 4), vp=0.1 .* bump3((-1, 1, -3), 3), vs=0.08 .* bump3((2, -1, 0.2), 3), Qp=20 .* bump3((0, 1, -1), 4),
              Qs=10 .* bump3((0, 0, -2), 4), epsilon=0.05 .* bump3((1, 0, -2), 4), gamma=0.05 .* bump3((1, 1, -1), 4), delta=0.05 .* bump3((-1, 0, -2), 4))
        sts3 = [Station("s$x$y", Float64(x) + 0.1, Float64(y) - 0.1, 0.0; surface=true) for x in -3:3:3 for y in (-2, 2)]
        srcs3 = [DoubleCoupleSource(-1.03, 0.47, -4.0; Mw=4.0, strike=30, dip=60, rake=70, trise=0.8), ForceSource(1.07, -0.53, -2.0; fz=1e14, fy=4e13, trise=0.8)]
        m3 = addfield(mesh3, base3)
        kw3 = (; grid=:curvilinear, sbp=:staggered, tmax=1.5, T=Float64, sources=srcs3)
        kw3 = merge(kw3, (; dt=simulate(m3; kw3..., tmax=0.1, verbose=false).t[2]))
        obs3 = simulate(addfield(mesh3, merge(base3, (; vs=base3.vs .* (1 .- 0.04 .* bump3((0.5, 0, -1), 3))))); kw3..., stations=sts3, verbose=false)
        Jof3(m; k...) = L2Misfit()(simulate(m; kw3..., k..., stations=sts3, verbose=false).v, obs3.v, obs3.t)[1]
        J3, g3, sg3 = misfit_gradient(m3, obs3; kw3...)
        @test keys(g3.fields) == (:rho, :vp, :vs, :epsilon, :delta, :gamma, :Qp, :Qs)
        @test Jof3(m3) ≈ J3 rtol = 1e-12
        for f in (:rho, :epsilon)
            d = δ3[f]
            @test sum(g3.fields[f] .* d) ≈ (Jof3(addfield(mesh3, merge(base3, (; f => base3[f] .+ 1e-3 .* d)))) -
                                            Jof3(addfield(mesh3, merge(base3, (; f => base3[f] .- 1e-3 .* d))))) / 2e-3 rtol = 1e-6
        end
        b0, δd = born(m3, addfield(mesh3, δ3); kw3..., stations=sts3)
        _, adj = L2Misfit()(b0.v, obs3.v, obs3.t)
        @test sum(adj .* δd.v) ≈ sum(k -> sum(g3.fields[k] .* δ3[k]), keys(δ3)) rtol = 1e-10
        ms, fs = srcs3
        fdx3(f) = (e = 1e-4; (Jof3(m3; sources=f(e)) - Jof3(m3; sources=f(-e))) / 2e)
        @test sg3[1].y ≈ fdx3(e -> [MomentTensorSource(ms.x, ms.y + e, ms.z, ms.M0, ms.M; trise=ms.trise), fs]) rtol = 1e-5
        @test sg3[1].M[2] ≈ fdx3(e -> [MomentTensorSource(ms.x, ms.y, ms.z, ms.M0, ms.M .+ (0, e, 0, 0, 0, 0); trise=ms.trise), fs]) / ms.M0 rtol = 1e-6
        @test sg3[2].y ≈ fdx3(e -> [ms, ForceSource(fs.x, fs.y + e, fs.z; fx=fs.F[1], fy=fs.F[2], fz=fs.F[3], trise=fs.trise)]) rtol = 1e-5
        mt3 = addfield(mesh3, merge(base3, (; tilt=30 .* bump3((0.5, 0, -2.5), 3), azimuth=40 .* o3)))
        kt3 = merge(kw3, (; absorber=:cerjan, na=4))
        δt3 = merge(δ3, (; tilt=6 .* bump3((0.5, 0, -2), 4), azimuth=10 .* bump3((-1, 1, -3), 4)))
        _, gt3, _ = misfit_gradient(mt3, obs3; kt3...)
        @test keys(gt3.fields) == (:rho, :vp, :vs, :epsilon, :delta, :gamma, :tilt, :azimuth, :Qp, :Qs)
        b0, δd = born(mt3, addfield(mesh3, δt3); kt3..., stations=sts3)
        _, adj = L2Misfit()(b0.v, obs3.v, obs3.t)
        @test sum(adj .* δd.v) ≈ sum(k -> sum(gt3.fields[k] .* δt3[k]), keys(δt3)) rtol = 1e-10
    end
    cvpart(5) && @testset "staggered SBP 2/1: Born and misfit gradients with a TeleseismicWave (2D P-SV)" begin
        # a P wave from below into a box around a body (Q, VTI, a tilt) in two flat layers, Cerjan sponge. The source terms
        # depend on the coefficients along the box boundary (the incoming field from the tables: fixed): Born against
        # central differences inside the box and on the strips (small steps: the model must stay layered there), the
        # gradient against Born (dot test per field) and J against central differences; a TTI layered background
        mesh = curvilinear_mesh(range(-10, 10, length=81), [x -> 0.0, x -> -3.0]; dz=0.25, bottom=-12, sbp=:staggered)
        X, Z = mesh.x.val, mesh.z.val
        low = Z .< -3.0 - 1e-9
        cb(c, R) = @. max(0, 1 - ((X - c[1])^2 + (Z - c[2])^2) / R^2)^2          # (compact: zero on the strips)
        bump(c, s) = @. exp(-((X - c[1])^2 + (Z - c[2])^2) / s)
        body = cb((0.5, -4), 1.8)
        lay = (; rho=ifelse.(low, 2800.0, 2400.0), vp=ifelse.(low, 6.0, 4.0), vs=ifelse.(low, 3.4, 2.3))
        base = merge(lay, (; vp=lay.vp .* (1 .- 0.05 .* body), vs=lay.vs .* (1 .- 0.05 .* body), Qp=@.(ifelse(body > 0.05, 80.0, Inf)),
                           Qs=@.(ifelse(body > 0.05, 40.0, Inf)), epsilon=0.15 .* body, delta=0.05 .* body, tilt=30 .* body))
        w = TeleseismicWave(:p; angle=20.0, box=(-4.0, 4.0, -8.0), backazimuth=270.0, t0=1.0, trise=1.0)
        sts = [[Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -3:1.5:3]; Station("d", 0.3, 0.0, -6.0); Station("o", 7.0, 0.0, 0.0; surface=true)]
        m = addfield(mesh, base)
        kw = (; grid=:curvilinear, sbp=:staggered, tmax=4.0, T=Float64, sources=w, absorber=:cerjan, na=6)
        kw = merge(kw, (; dt=simulate(m; kw..., tmax=0.1, verbose=false).t[2]))
        obs = simulate(addfield(mesh, merge(base, (; vs=base.vs .* (1 .- 0.04 .* cb((0.5, -3), 2))))); kw..., stations=sts, verbose=false)
        J, g, _ = misfit_gradient(m, obs; kw...)
        @test keys(g.fields) == (:rho, :vp, :vs, :epsilon, :delta, :gamma, :tilt, :Qp, :Qs)
        sim(mm) = simulate(mm; kw..., stations=sts, verbose=false)
        _, adj = L2Misfit()(sim(m).v, obs.v, obs.t)
        Jof(mm) = L2Misfit()(sim(mm).v, obs.v, obs.t)[1]
        # (inside the box: ε 1e-3; on its right strip, bottom strip, near the top of the right strip: ε 1e-6)
        cases = [(:vp, 0.1 .* cb((0.5, -3), 1.5), 1e-3), (:vs, 0.08 .* cb((1, -5), 1.5), 1e-3), (:rho, 50 .* cb((-1, -4), 1.5), 1e-3),
                 (:epsilon, 0.05 .* cb((0.5, -4), 1), 1e-3), (:delta, 0.05 .* cb((0.5, -4), 1), 1e-3), (:tilt, 6 .* cb((0.5, -4), 1), 1e-3),
                 (:Qs, 10 .* body, 1e-3), (:Qp, 20 .* body, 1e-3),
                 (:vs, 0.05 .* bump((4, -5), 0.3), 1e-6), (:rho, 50 .* bump((0, -8), 0.3), 1e-6), (:vp, 0.05 .* bump((4, -2), 0.3), 1e-6)]
        for (f, δ, ε) in cases
            _, δd = born(m, addfield(mesh, NamedTuple{(f,)}((δ,))); kw..., stations=sts)
            fd = (sim(addfield(mesh, merge(base, (; f => base[f] .+ ε .* δ)))).v .- sim(addfield(mesh, merge(base, (; f => base[f] .- ε .* δ)))).v) ./ 2ε
            @test maximum(abs, fd .- δd.v) < (ε > 1e-4 ? 1e-6 : 1e-5) * maximum(abs, δd.v)
            @test sum(adj .* δd.v) ≈ sum(g.fields[f] .* δ) rtol = 1e-10
        end
        for (f, δ) in ((:vp, 0.1 .* cb((0.5, -3), 1.5)), (:Qs, 10 .* body))
            fdJ = (Jof(addfield(mesh, merge(base, (; f => base[f] .+ 1e-3 .* δ)))) - Jof(addfield(mesh, merge(base, (; f => base[f] .- 1e-3 .* δ))))) / 2e-3
            @test sum(g.fields[f] .* δ) ≈ fdJ rtol = 1e-6
        end
        # a TTI layered background (tilt of the layers, ε, δ, γ): the dot test with all fields at once, Born on the strips
        tb = merge(base, (; epsilon=ifelse.(low, 0.1, 0.2) .+ 0.05 .* body, delta=ifelse.(low, 0.03, 0.05), gamma=ifelse.(low, 0.08, 0.15),
                          tilt=ifelse.(low, -20.0, 35.0) .+ 15 .* body))
        mt = addfield(mesh, tb)
        _, gt, _ = misfit_gradient(mt, obs; kw...)
        δt = (; vp=0.1 .* cb((0.5, -3), 1.5), rho=50 .* bump((0, -8), 0.3), epsilon=0.02 .* bump((4, -5), 0.3), tilt=5 .* bump((4, -5), 0.3), Qs=10 .* body)
        _, δdt = born(mt, addfield(mesh, δt); kw..., stations=sts)
        _, adjt = L2Misfit()(sim(mt).v, obs.v, obs.t)
        @test sum(adjt .* δdt.v) ≈ sum(k -> sum(gt.fields[k] .* δt[k]), keys(δt)) rtol = 1e-10
        δs = 5 .* bump((4, -5), 0.3)
        _, δd = born(mt, addfield(mesh, (; tilt=δs)); kw..., stations=sts)
        fd = (sim(addfield(mesh, merge(tb, (; tilt=tb.tilt .+ 1e-6 .* δs)))).v .- sim(addfield(mesh, merge(tb, (; tilt=tb.tilt .- 1e-6 .* δs)))).v) ./ 2e-6
        @test maximum(abs, fd .- δd.v) < 1e-5 * maximum(abs, δd.v)
        # Float32; what is not supported (yet): SH, MPI
        _, g32, _ = misfit_gradient(m, obs; kw..., T=Float32)
        @test norm(g32.fields.vs .- g.fields.vs) < 1e-3 * norm(g.fields.vs)
        @test_throws "on one process only" misfit_gradient(m, obs; kw..., nproc=2)
    end
    cvpart(6) && @testset "staggered SBP 2/1: Born and misfit gradients with a TeleseismicWave (SH)" begin
        # the model of the P-SV test with γ, an SH wave; on the strips also at the interface row, where the incoming σxy
        # scales with C̄66 of the scheme (its derivative in Born and the gradient)
        mesh = curvilinear_mesh(range(-10, 10, length=81), [x -> 0.0, x -> -3.0]; dz=0.25, bottom=-12, sbp=:staggered)
        X, Z = mesh.x.val, mesh.z.val
        low = Z .< -3.0 - 1e-9
        cb(c, R) = @. max(0, 1 - ((X - c[1])^2 + (Z - c[2])^2) / R^2)^2
        bump(c, s) = @. exp(-((X - c[1])^2 + (Z - c[2])^2) / s)
        body = cb((0.5, -4), 1.8)
        lay = (; rho=ifelse.(low, 2800.0, 2400.0), vp=ifelse.(low, 6.0, 4.0), vs=ifelse.(low, 3.4, 2.3))
        base = merge(lay, (; vs=lay.vs .* (1 .- 0.05 .* body), Qs=@.(ifelse(body > 0.05, 40.0, Inf)), epsilon=0.15 .* body,
                           delta=0.05 .* body, gamma=0.1 .* body, tilt=30 .* body))
        w = TeleseismicWave(:sh; angle=20.0, box=(-4.0, 4.0, -8.0), backazimuth=270.0, t0=1.0, trise=1.0)
        sts = [[Station("s$x", Float64(x), 0.0, 0.0; surface=true) for x in -3:1.5:3]; Station("d", 0.3, 0.0, -6.0); Station("o", 7.0, 0.0, 0.0; surface=true)]
        m = addfield(mesh, base)
        kw = (; grid=:curvilinear, sbp=:staggered, wave=:sh, tmax=4.0, T=Float64, sources=w, absorber=:cerjan, na=6)
        kw = merge(kw, (; dt=simulate(m; kw..., tmax=0.1, verbose=false).t[2]))
        obs = simulate(addfield(mesh, merge(base, (; vs=base.vs .* (1 .- 0.04 .* cb((0.5, -3), 2))))); kw..., stations=sts, verbose=false)
        J, g, _ = misfit_gradient(m, obs; kw...)
        sim(mm) = simulate(mm; kw..., stations=sts, verbose=false)
        _, adj = L2Misfit()(sim(m).v, obs.v, obs.t)
        Jof(mm) = L2Misfit()(sim(mm).v, obs.v, obs.t)[1]
        # (inside the box: ε 1e-3; on the strips 1e-6 and at the interface row 4e-6 (a small signal: the rounding errors of
        # the differences, which fall as 1/ε)
        cases = [(:vs, 0.08 .* cb((1, -5), 1.5), 1e-3, 1e-6), (:rho, 50 .* cb((-1, -4), 1.5), 1e-3, 1e-6), (:gamma, 0.05 .* cb((0.5, -4), 1), 1e-3, 1e-6),
                 (:tilt, 6 .* cb((0.5, -4), 1), 1e-3, 1e-6), (:Qs, 10 .* body, 1e-3, 1e-6),
                 (:vs, 0.05 .* bump((4, -5), 0.3), 1e-6, 1e-5), (:rho, 50 .* bump((0, -8), 0.3), 1e-6, 1e-5),
                 (:vs, 0.05 .* bump((4, -3), 0.3), 4e-6, 1e-4), (:gamma, 0.02 .* bump((4, -3), 0.3), 4e-6, 2e-4)]
        for (f, δ, ε, tol) in cases
            _, δd = born(m, addfield(mesh, NamedTuple{(f,)}((δ,))); kw..., stations=sts)
            fd = (sim(addfield(mesh, merge(base, (; f => base[f] .+ ε .* δ)))).v .- sim(addfield(mesh, merge(base, (; f => base[f] .- ε .* δ)))).v) ./ 2ε
            @test maximum(abs, fd .- δd.v) < tol * maximum(abs, δd.v)
            @test sum(adj .* δd.v) ≈ sum(g.fields[f] .* δ) rtol = 1e-10
        end
        δ = 0.08 .* cb((1, -5), 1.5)
        fdJ = (Jof(addfield(mesh, merge(base, (; vs=base.vs .+ 1e-3 .* δ)))) - Jof(addfield(mesh, merge(base, (; vs=base.vs .- 1e-3 .* δ))))) / 2e-3
        @test sum(g.fields.vs .* δ) ≈ fdJ rtol = 1e-6
        # a TTI layered background: the dot test with all fields at once, tilt on a strip against FD
        tb = merge(base, (; gamma=ifelse.(low, 0.08, 0.15) .+ 0.05 .* body, tilt=ifelse.(low, -20.0, 35.0) .+ 15 .* body))
        mt = addfield(mesh, tb)
        _, gt, _ = misfit_gradient(mt, obs; kw...)
        δt = (; vs=0.05 .* bump((4, -3), 0.3), rho=50 .* bump((0, -8), 0.3), gamma=0.02 .* bump((4, -5), 0.3), tilt=5 .* bump((4, -5), 0.3), Qs=10 .* body)
        _, δdt = born(mt, addfield(mesh, δt); kw..., stations=sts)
        _, adjt = L2Misfit()(sim(mt).v, obs.v, obs.t)
        @test sum(adjt .* δdt.v) ≈ sum(k -> sum(gt.fields[k] .* δt[k]), keys(δt)) rtol = 1e-10
        δs = 5 .* bump((4, -5), 0.3)
        _, δd = born(mt, addfield(mesh, (; tilt=δs)); kw..., stations=sts)
        fd = (sim(addfield(mesh, merge(tb, (; tilt=tb.tilt .+ 1e-6 .* δs)))).v .- sim(addfield(mesh, merge(tb, (; tilt=tb.tilt .- 1e-6 .* δs)))).v) ./ 2e-6
        @test maximum(abs, fd .- δd.v) < 1e-5 * maximum(abs, δd.v)
        _, g32, _ = misfit_gradient(m, obs; kw..., T=Float32)
        @test norm(g32.fields.vs .- g.fields.vs) < 1e-3 * norm(g.fields.vs)
    end
    cvpart(6) && @testset "staggered SBP 2/1: misfit gradients at small amplitudes (Float32: the scaled adjoint)" begin
        # The gradient is quadratic in the amplitude of the sources. The adjoint runs with the residuals and the forward field
        # scaled by powers of two (exact), so that Float32 keeps this to rounding also where the products of both would be
        # subnormal numbers (GPUs flush them to zero; the CPU loses digits): 3D TTI with Q and a TeleseismicWave of the
        # default amplitude (1e-6 m) × 2^-40 against amplitude 1e-6 and against Float64; 2D P-SV with a moment tensor of
        # 1e15 × 2^-60 N m against 1e15 N m (also the source gradients), also with the collocated solver
        mesh = curvilinear_mesh(range(-10.5, 10.5, length=43), range(-10.5, 10.5, length=43), [(x, y) -> 0.0, (x, y) -> -1.5]; dz=0.5, bottom=-12, sbp=:staggered)
        X, Y, Z = mesh.x.val, mesh.y.val, mesh.z.val
        low = Z .< -1.5 - 1e-9
        cb(c, R) = @. max(0, 1 - ((X - c[1])^2 + (Y - c[2])^2 + (Z - c[3])^2) / R^2)^2
        body = cb((0.3, -0.2, -2.0), 1.2)
        lay = (; rho=ifelse.(low, 2800.0, 2400.0), vp=ifelse.(low, 6.0, 4.0), vs=ifelse.(low, 3.4, 2.3))
        base = merge(lay, (; vp=lay.vp .* (1 .- 0.05 .* body), vs=lay.vs .* (1 .- 0.05 .* body), Qs=@.(ifelse(body > 0.05, 40.0, Inf)),
                           epsilon=0.15 .* body, delta=0.05 .* body, gamma=0.1 .* body, tilt=30 .* body, azimuth=20 .* body))
        sts = [Station("s$x$y", Float64(x) + 0.1, Float64(y) - 0.1, 0.0; surface=true) for x in -2:2:2 for y in (-2, 2)]
        m, mo = addfield(mesh, base), addfield(mesh, merge(base, (; vs=base.vs .* (1 .- 0.04 .* cb((0.5, 0.3, -1.5), 1.5)))))
        a = 2.0^-40
        function grad3(amp, T)
            w = TeleseismicWave(:p; angle=20.0, box=(-5.0, 5.0, -5.0, 5.0, -6.5), backazimuth=240.0, t0=1.0, trise=1.0, amplitude=amp)
            kw = (; grid=:curvilinear, sbp=:staggered, tmax=2.5, dt=0.03, sources=w, check_resolution=false)
            return misfit_gradient(m, simulate(mo; kw..., T=Float64, stations=sts, verbose=false); kw..., T)
        end
        J1, g1, _ = grad3(1e-6, Float32)
        Ja, ga, _ = grad3(1e-6 * a, Float32)
        J64, g64, _ = grad3(1e-6 * a, Float64)
        @test Ja / a^2 ≈ J1 rtol = 1e-6
        for f in keys(g1.fields)
            norm(g1.fields[f]) > 0 || continue
            @test norm(ga.fields[f] ./ a^2 .- g1.fields[f]) <= 1e-6 * norm(g1.fields[f])
            @test norm(ga.fields[f] .- g64.fields[f]) < 3e-3 * norm(g64.fields[f])
        end
        # 2D P-SV, TTI and Q, a weak moment tensor
        m2 = curvilinear_mesh(range(-8, 8, length=65), [x -> 0.2 * exp(-x^2 / 8), x -> -3.0]; dz=0.25, bottom=-10, sbp=:staggered)
        function fields2(mesh)
            X2, Z2 = mesh.x.val, mesh.z.val
            b2 = @. max(0, 1 - ((X2 - 0.3)^2 + (Z2 + 3.4)^2) / 1.5^2)^2
            lo2 = Z2 .< -3.0 - 1e-9
            return b2, (; rho=ifelse.(lo2, 2800.0, 2400.0), vp=ifelse.(lo2, 6.0, 4.0) .* (1 .- 0.05 .* b2), vs=ifelse.(lo2, 3.4, 2.3) .* (1 .- 0.05 .* b2),
                        Qs=@.(ifelse(b2 > 0.05, 40.0, Inf)), epsilon=0.15 .* b2, delta=0.05 .* b2, tilt=30 .* b2)
        end
        st2 = [Station("s$x", Float64(x) + 0.1, 0.0, 0.0; surface=true) for x in -4:2:4]
        function grad2(M0, T; sbp=:staggered, mesh=m2)
            b2, base2 = fields2(mesh)
            src = MomentTensorSource(-1.0, 0.0, -4.0, M0, (1.0, 0.0, -0.5, 0.0, 0.7, 0.0); t0=0.8, trise=0.6)
            kw = (; grid=:curvilinear, sbp, tmax=3.0, dt=sbp === :staggered ? 0.02 : 0.01, sources=src, check_resolution=false)
            obs = simulate(addfield(mesh, merge(base2, (; vs=base2.vs .* (1 .- 0.04 .* b2)))); kw..., T=Float64, stations=st2, verbose=false)
            return misfit_gradient(addfield(mesh, base2), obs; kw..., T)
        end
        a = 2.0^-60
        # (also the collocated solver, on a mesh of the same nodes, with the same scaling of its adjoint)
        m2c = curvilinear_mesh(range(-8, 8, length=65), [x -> 0.2 * exp(-x^2 / 8), x -> -3.0]; dz=0.25, bottom=-10)
        for k in ((;), (; sbp=:collocated, mesh=m2c))
            J1, g1, s1 = grad2(1e15, Float32; k...)
            Ja, ga, sa = grad2(1e15 * a, Float32; k...)
            @test Ja / a^2 ≈ J1 rtol = 1e-6
            for f in keys(g1.fields)
                @test norm(ga.fields[f] ./ a^2 .- g1.fields[f]) <= 1e-6 * norm(g1.fields[f])
            end
            @test collect(sa[1].M) ./ a ≈ collect(s1[1].M) rtol = 1e-6
            @test [sa[1].x, sa[1].z] ./ a^2 ≈ [s1[1].x, s1[1].z] rtol = 1e-6
        end
        # 2D SH (a TeleseismicWave: the C̄66 terms; a force with its source gradients), TTI and Q, the illumination; stations at
        # 1 km depth and a strong scatterer, so that the residual is well above 1e-3 of the traces (Float32 rounds the traces:
        # at a residual of 4e-4 of the traces Float32 and Float64 gradients differ by 8–15 %, at 0.14 by 2e-6)
        msh = curvilinear_mesh(range(-12, 12, length=97), [x -> 0.0, x -> -3.0]; dz=0.25, bottom=-15, sbp=:staggered)
        Xh, Zh = msh.x.val, msh.z.val
        bh = @. max(0, 1 - ((Xh - 0.3)^2 + (Zh + 3.4)^2) / 1.5^2)^2
        loh = Zh .< -3.0 - 1e-9
        baseh = (; rho=ifelse.(loh, 2800.0, 2400.0), vp=ifelse.(loh, 6.0, 4.0) .* (1 .- 0.05 .* bh), vs=ifelse.(loh, 3.4, 2.3) .* (1 .- 0.05 .* bh),
                 Qs=@.(ifelse(bh > 0.05, 40.0, Inf)), epsilon=0.15 .* bh, delta=0.05 .* bh, gamma=0.1 .* bh, tilt=30 .* bh)
        mh, moh = addfield(msh, baseh), addfield(msh, merge(baseh, (; vs=baseh.vs .* (1 .- 0.2 .* bh))))
        sth = [Station("s$x", Float64(x) + 0.1, 0.0, -1.0) for x in -4:2:4]
        ah = 2.0^-60
        for (src, force) in ((amp -> TeleseismicWave(:sh; angle=20.0, box=(-6.0, 6.0, -8.0), t0=1.0, trise=1.0, amplitude=1e-6 * amp), false),
                             (amp -> ForceSource(-1.0, 0.0, -6.0; fy=1e15 * amp, t0=0.3, trise=0.8), true))
            kh(amp) = (; grid=:curvilinear, sbp=:staggered, wave=:sh, tmax=6.0, sources=src(amp), dt=0.02, check_resolution=false)
            obsh(amp) = simulate(moh; kh(amp)..., T=Float64, stations=sth, verbose=false)
            o1 = obsh(1.0)
            @test norm(simulate(mh; kh(1.0)..., T=Float64, stations=sth, verbose=false).v - o1.v) > 0.01 * norm(o1.v)
            J1, g1, s1 = misfit_gradient(mh, o1; kh(1.0)..., T=Float32, illumination=true)
            Ja, ga, sa = misfit_gradient(mh, obsh(ah); kh(ah)..., T=Float32, illumination=true)
            J64, g64, _ = misfit_gradient(mh, o1; kh(1.0)..., T=Float64, illumination=true)
            @test Ja / ah^2 ≈ J1 rtol = 1e-5
            @test J1 ≈ J64 rtol = 1e-3
            for f in keys(g1.fields)
                norm(g1.fields[f]) > 0 || continue
                @test norm(ga.fields[f] ./ ah^2 .- g1.fields[f]) <= 1e-5 * norm(g1.fields[f])
                @test norm(g1.fields[f] .- g64.fields[f]) <= 1e-3 * norm(g64.fields[f])
            end
            if force
                @test collect(sa[1].F) ./ ah ≈ collect(s1[1].F) rtol = 1e-5
                @test [sa[1].x, sa[1].z] ./ ah^2 ≈ [s1[1].x, s1[1].z] rtol = 1e-5
            end
        end
    end
    cvpart(6) && @testset "staggered SBP 2/1: Born and misfit gradients with a TeleseismicWave (3D)" begin
        # a P wave into a box around a TTI body with Q in two flat layers; the gradient's forward run takes the scratch fields
        # on the whole grid (`scratch = :full`): its J is that of `simulate`. The dot test against Born with perturbations
        # inside the box and on the regions around it at once; Born against central differences for some
        mesh = curvilinear_mesh(range(-10, 10, length=41), range(-10, 10, length=41), [(x, y) -> 0.0, (x, y) -> -2.0]; dz=0.5, bottom=-12, sbp=:staggered)
        X, Y, Z = mesh.x.val, mesh.y.val, mesh.z.val
        low = Z .< -2.0 - 1e-9
        cb(c, R) = @. max(0, 1 - ((X - c[1])^2 + (Y - c[2])^2 + (Z - c[3])^2) / R^2)^2
        bump(c, s) = @. exp(-((X - c[1])^2 + (Y - c[2])^2 + (Z - c[3])^2) / s)
        body = cb((0.3, -0.2, -2.2), 1.2)
        lay = (; rho=ifelse.(low, 2800.0, 2400.0), vp=ifelse.(low, 6.0, 4.0), vs=ifelse.(low, 3.4, 2.3))
        base = merge(lay, (; vp=lay.vp .* (1 .- 0.05 .* body), vs=lay.vs .* (1 .- 0.05 .* body), Qs=@.(ifelse(body > 0.05, 40.0, Inf)),
                           epsilon=0.15 .* body, delta=0.05 .* body, gamma=0.1 .* body, tilt=30 .* body, azimuth=20 .* body))
        w = TeleseismicWave(:p; angle=20.0, box=(-5.0, 5.0, -5.0, 5.0, -6.5), backazimuth=240.0, t0=1.0, trise=1.0)
        sts = [Station("s$x$y", Float64(x) + 0.1, Float64(y) - 0.1, 0.0; surface=true) for x in -2:2:2 for y in (-2, 2)]
        m = addfield(mesh, base)
        kw = (; grid=:curvilinear, sbp=:staggered, tmax=2.5, T=Float64, sources=w)
        kw = merge(kw, (; dt=simulate(m; kw..., tmax=0.1, verbose=false).t[2]))
        sim(mm) = simulate(mm; kw..., stations=sts, verbose=false)
        obs = sim(addfield(mesh, merge(base, (; vs=base.vs .* (1 .- 0.04 .* cb((0.5, 0.3, -1.5), 1.5))))))
        J, g, _ = misfit_gradient(m, obs; kw...)
        b0 = sim(m)
        _, adj = L2Misfit()(b0.v, obs.v, obs.t)
        @test L2Misfit()(b0.v, obs.v, obs.t)[1] ≈ J rtol = 1e-12
        δ = (; vp=0.1 .* cb((0.5, 0, -1.8), 1), rho=50 .* bump((0, 5, -4), 0.4), vs=0.05 .* bump((5, 0, -3), 0.4), tilt=6 .* cb((0.3, -0.2, -2.2), 0.8),
             azimuth=10 .* cb((0.3, -0.2, -2.2), 0.8), Qs=10 .* body)
        _, δd = born(m, addfield(mesh, δ); kw..., stations=sts)
        @test sum(adj .* δd.v) ≈ sum(k -> sum(g.fields[k] .* δ[k]), keys(δ)) rtol = 1e-10
        for (f, ε, tol) in ((:tilt, 1e-3, 1e-6), (:vs, 4e-6, 2e-5))
            _, δf = born(m, addfield(mesh, NamedTuple{(f,)}((δ[f],))); kw..., stations=sts)
            fd = (sim(addfield(mesh, merge(base, (; f => base[f] .+ ε .* δ[f])))).v .- sim(addfield(mesh, merge(base, (; f => base[f] .- ε .* δ[f])))).v) ./ 2ε
            @test maximum(abs, fd .- δf.v) < tol * maximum(abs, δf.v)
        end
    end
    cvpart(6) && @testset "staggered SBP 2/1 in 3D: the setup per point, as the comprehensions it replaces" begin
        # the means, the metric, the volumes and C̄ of `ssbp3_operators` (threaded, per point) on a random mesh and material
        # against the comprehensions of their definition: the same sums in the same order, equal to the last bit (Float64 and
        # Born numbers); the helpers of a point do not allocate
        rg = SW.Random.Xoshiro(7)
        nx, ny, nz = 6, 5, 7
        Zm = cumsum(0.5 .+ rand(rg, nx, ny, nz), dims=3)
        gx, gy = cumsum(0.8 .+ rand(rg, nx)), cumsum(0.8 .+ rand(rg, ny))
        rng(c, i) = c ? (i:i+1) : (i:i)
        adj(c, p, n) = c ? (p:p) : (max(p - 1, 1):min(p, n - 1))
        kinds = Iterators.product((false, true), (false, true), (false, true))
        zat(u, i, j, k) = (s = 0.0; c = 0; for a in rng(u[1], i), b in rng(u[2], j), q in rng(u[3], k); s += Zm[a, b, q]; c += 1; end; s / c)
        function zder(t, d, I)
            e(o) = (J = collect(Tuple(I)); J[d] += o; J)
            u = collect(t); u[d] = false; u = Tuple(u)
            t[d] && return zat(u, e(1)...) - zat(u, e(0)...)
            p, n = Tuple(I)[d], size(Zm, d)
            return p == 1 ? zat(u, e(1)...) - zat(u, e(0)...) : p == n ? zat(u, e(0)...) - zat(u, e(-1)...) : (zat(u, e(1)...) - zat(u, e(-1)...)) / 2
        end
        xξc, yψc = diff(gx), diff(gy)
        dv(g) = [i == 1 ? g[2] - g[1] : i == length(g) ? g[end] - g[end-1] : (g[i+1] - g[i-1]) / 2 for i in eachindex(g)]
        Jc = [xξc[i] * yψc[j] * zder((true, true, true), 3, CartesianIndex(i, j, k)) for i in 1:nx-1, j in 1:ny-1, k in 1:nz-1]
        @test SW.ss3_cells(Zm, xξc, yψc) == Jc
        for t in kinds
            dims = (nx, ny, nz) .- t
            X, Y = t[1] ? xξc : dv(gx), t[2] ? yψc : dv(gy)
            @test SW.ss3_metric(Zm, X, Y, t) == (([-zder(t, d, I) / ((d == 1 ? X[I[1]] : Y[I[2]]) * zder(t, 3, I)) for I in CartesianIndices(dims)] for d in 1:2)...,
                                                 [1 / zder(t, 3, I) for I in CartesianIndices(dims)])
            @test SW.ss3_dual(Jc, t) == [sum(Jc[a, b, q] for a in adj(t[1], i, nx), b in adj(t[2], j, ny), q in adj(t[3], k, nz)) / 2^(3 - sum(t))
                                         for i in 1:dims[1], j in 1:dims[2], k in 1:dims[3]]
        end
        W = rand(rg, nx - 1, ny, nz - 1)
        for E in (Float64, SW.Tan{Float64})
            mk() = E === Float64 ? 1 .+ rand(rg, nx, ny, nz) : SW.Tan.(1 .+ rand(rg, nx, ny, nz), randn(rg, nx, ny, nz))
            D, U = mk(), mk()
            for t in kinds, w in (nothing, W)
                w === nothing || t == (true, false, false) || continue
                pts(i, j) = [(a, b) for a in rng(t[1], i), b in rng(t[2], j)]
                m(i, j, k) = (p = pts(i, j); d = sum(D[a, b, k] for (a, b) in p) / length(p); u = sum(U[a, b, k] for (a, b) in p) / length(p);
                              w === nothing ? (d + u) / 2 : SW.ss_hmean(d, u, k > 1 ? W[i, j, k-1] : 0.0, k < nz ? W[i, j, k] : 0.0))
                ref = [t[3] ? (p = pts(i, j); (sum(U[a, b, k] for (a, b) in p) + sum(D[a, b, k+1] for (a, b) in p)) / 2length(p)) : m(i, j, k)
                       for i in 1:nx-t[1], j in 1:ny-t[2], k in 1:nz-t[3]]
                @test SW.ss3_mat(D, U, t, w) == ref
                @test mat1_allocated(D, U, t, w) == 0
            end
            # TTI: the rotated shear moduli and their J-weighted means C̄ on the edges
            x = (0.5 .* mk()[2:end, 2:end, 2:end], 0.7 .* mk()[2:end, 2:end, 2:end], (SW.ss3_mat(mk(), mk(), (true, true, true)) for _ in 1:5)...)
            Kp, Ks, coupled = SW.ss3_tti_shear(x)
            @test all(Iterators.product(1:3, CartesianIndices(Kp[1]))) do (c, I)
                P, S = SW.ss_tti3(map(X -> X[I], x)..., ntuple(q -> q == 3 + c ? 1.0 : 0.0, 6))
                (Kp[c][I], Ks[c][I], coupled[c][I]) == (P[3+c], S[3+c], any(q -> q != 3 + c && !(iszero(SW.value(P[q])) && iszero(SW.value(S[q]))), 1:6))
            end
            J4 = Jc ./ 4
            for (c, t) in enumerate(((true, false, false), (false, true, false), (false, false, true)))
                Wt, m0 = SW.ss3_dual(Jc, t), SW.ss3_mat(D, U, t)
                cs(i, j, k) = ((a, b, q) for a in adj(t[1], i, nx), b in adj(t[2], j, ny), q in adj(t[3], k, nz))
                cpl = rand(rg, Bool, size(J4))                       # (some edges with all cells uncoupled)
                ref = [any(a -> cpl[a...], cs(i, j, k)) ? sum(J4[a...] * (Kp[c][a...] + Ks[c][a...]) for a in cs(i, j, k)) / Wt[i, j, k] : m0[i, j, k]
                       for i in 1:nx-t[1], j in 1:ny-t[2], k in 1:nz-t[3]]
                @test SW.ss3_cbar(t, cpl, J4, Wt, m0, (a, b, q) -> Kp[c][a, b, q] + Ks[c][a, b, q]) == ref
            end
        end
        @test zder_allocated(Zm) == 0
    end
end
