# Type stability: JET must not find runtime dispatch in SeismicWavePC, except at the boundaries with
# GeophysicalModelGenerator (whose CartData stores coordinates and fields untyped) and in Printf output.
using Test, JET, NCDatasets, InteractiveUtils
using LinearAlgebra: norm
using Random: Xoshiro

@testset "type stability (JET)" begin
    model = test_model(:psv)
    kw = (; dt=DT, nt=10, sources=test_source(), stations=test_stations(:psv), verbose=false)
    elastic = CartData(model.x.val, model.y.val, model.z.val, Base.structdiff(model.fields, NamedTuple{(:Qp, :Qs)}))
    for mode in (:psv, :sh), interp in (:cell, :sinc), (m, att) in ((model, true), (elastic, false))
        reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) simulate(m, Val(mode), Val(interp), Val(att); kw...))
        # allowed: reading the untyped CartData fields once (convert, axis), building the output CartData, @printf, and the
        # source time function of each source when its amplitudes are tabulated (fill_row!: sources may have any)
        boundary = ("convert(::Array{Float64, 3}", "axis(", "CartData(", "format(", "fill_row!(",
                    # Julia 1.10 gives up optimizing the (once per simulation) setup of the interpolation tables
                    (VERSION < v"1.11" ? ("failed to optimize due to recursion",) : ())...)
        hot = filter(r -> !any(b -> occursin(b, sprint(show, r)), boundary), reports)
        foreach(r -> println(sprint(show, r)), hot)
        @test isempty(hot)
    end
    # VTI (anisotropy: the medium has other fields, resolved at compile time)
    vti = CartData(model.x.val, model.y.val, model.z.val, merge(model.fields, (; epsilon=fill(0.1, size(model)), delta=fill(0.05, size(model)))))
    for mode in (:psv, :sh)
        reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) simulate(vti, Val(mode), Val(:cell), Val(true), Val(true); kw...))
        boundary = ("convert(::Array{Float64, 3}", "axis(", "CartData(", "format(", "fill_row!(", (VERSION < v"1.11" ? ("failed to optimize due to recursion",) : ())...)
        hot = filter(r -> !any(b -> occursin(b, sprint(show, r)), boundary), reports)
        foreach(r -> println(sprint(show, r)), hot)
        @test isempty(hot)
    end
    # free_surface = :corners (another average of the shear moduli, resolved at compile time)
    reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) simulate(model, Val(:psv), Val(:sinc), Val(true), Val(false), Val(:corners); kw...))
    boundary = ("convert(::Array{Float64, 3}", "axis(", "CartData(", "format(", "fill_row!(", (VERSION < v"1.11" ? ("failed to optimize due to recursion",) : ())...)
    hot = filter(r -> !any(b -> occursin(b, sprint(show, r)), boundary), reports)
    foreach(r -> println(sprint(show, r)), hot)
    @test isempty(hot)
    # a teleseismic wave (injected along a box)
    tw = TeleseismicWave(:p; angle=20.0, box=(-3.5, 3.5, -3.0), trise=0.3)
    reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) simulate(elastic, Val(:psv), Val(:cell), Val(false); kw..., sources=tw))
    boundary = ("convert(::Array{Float64, 3}", "axis(", "CartData(", "format(", "fill_row!(", (VERSION < v"1.11" ? ("failed to optimize due to recursion",) : ())...)
    hot = filter(r -> !any(b -> occursin(b, sprint(show, r)), boundary), reports)
    foreach(r -> println(sprint(show, r)), hot)
    @test isempty(hot)
end

# The acoustic solver (wave = :acoustic): the staggered Cartesian grid
@testset "type stability: acoustic" begin
    m = test_model(:psv)
    f = CartData(m.x.val, m.y.val, m.z.val, (; rho=m.fields.rho, vp=m.fields.vp, vs=zero(m.fields.vp)))
    kw = (; dt=DT, nt=10, sources=ExplosionSource(0.0, 0.0, -1.0; M0=1e12, trise=0.3), stations=test_stations(:psv), verbose=false)
    boundary = ("convert(::Array{Float64, 3}", "axis(", "CartData(", "format(", "fill_row!(", (VERSION < v"1.11" ? ("failed to optimize due to recursion",) : ())...)
    # (also with a teleseismic wave)
    for k in (kw, (; kw..., sources=TeleseismicWave(:p; angle=20.0, box=(-3.5, 3.5, -3.0), trise=0.3)))
        reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) simulate(f, Val(:ac), Val(:cell), Val(false); k...))
        hot = filter(r -> !any(b -> occursin(b, sprint(show, r)), boundary), reports)
        foreach(r -> println(sprint(show, r)), hot)
        @test isempty(hot)
    end
end

# The acoustic kernels of the collocated curvilinear solver (they run on GPUs): one call at a boundary node with a block
# below (all SAT branches) and one in the interior, 2D and 3D
# (behind a function barrier, as below)
kernel_allocated(f, args) = (f(args...); @allocated f(args...))
@testset "type stability: acoustic kernels of the collocated curvilinear solver" begin
    SW = SeismicWavePC
    for T in (Float32, Float64), N in (2, 3)
        dims = N == 2 ? (14, 14) : (14, 14, 14)
        A() = rand(T, dims...) .+ 1
        B = N == 2 ? (; V1=A(), V2=A(), P=A(), J=A(), Jx=A(), iρJ=A(), lam=A(), a1=A(), a2=A(), hξ=T(0.1), hη=T(0.1), ox=0, nxg=14, fluid=true) :
                     (; V1=A(), V2=A(), V3=A(), P=A(), J=A(), Jx=A(), Jy=A(), iρJ=A(), lam=A(), a1=A(), a2=A(), a3=A(), hξ=T(0.1), hψ=T(0.1),
                        hη=T(0.1), ox=0, oy=0, nxg=14, nyg=14, fluid=true)
        nbr = N == 2 ? SW.neighbour_ac : SW.neighbour3_ac
        mom, prs = N == 2 ? (SW.momentum_ac_cv!, SW.pressure_ac_cv!) : (SW.momentum3_ac_cv!, SW.pressure3_ac_cv!)
        edge, int = N == 2 ? (Val(false), Val(:int)) : (Val((false, false, false)), Val((true, true, true)))
        node(k) = N == 2 ? (1, k) : (1, 1, k)
        for (f, args) in ((mom, (B, nbr(B), nothing, T(0.01), true, edge, node(1)...)), (mom, (B, nothing, nbr(B), T(0.01), true, edge, node(14)...)),
                          (mom, (B, nothing, nothing, T(0.01), true, int, (N == 2 ? (7, 7) : (7, 7, 7))...)),
                          (prs, (B, nbr(B), nbr(B), nothing, T(0.01), edge, node(1)...)),
                          (prs, (B, nothing, nothing, nothing, T(0.01), int, (N == 2 ? (7, 7) : (7, 7, 7))...)))
            reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) f(args...))
            foreach(r -> println(sprint(show, r)), reports)
            @test isempty(reports)
            VERSION < v"1.11" || @test kernel_allocated(f, args) == 0   # 144-320 bytes on Julia 1.10 (CI), with no JET report
        end
    end
end

# The plane kernel of the curvilinear solver runs on GPUs, which cannot compile runtime dispatch (CUDA, Metal): SH, P-SV and
# 3D, without and with the divergence and rotation (:ps)
# (behind a function barrier: Julia 1.10's @allocated also counts the dynamic call with splatted arguments, 48 bytes)
plane_allocated(args) = (SeismicWavePC.plane_cv!(args..., 1); @allocated SeismicWavePC.plane_cv!(args..., 1))
@testset "type stability: plane kernel of the curvilinear solver" begin
    for T in (Float64, Float32), N in (1, 2, 3), ps in (false, true)
        ps && N == 1 && continue
        dims = N <= 2 ? (5, 12) : (5, 4, 12)
        fields(m) = ntuple(_ -> rand(T, dims...), m)
        blk = NamedTuple{(:V1, :V2, :V3)[1:N]}(fields(N))
        D = ps ? (fields(2N - 2), fields(2N - 2)) : nothing
        P = (; b=Int32[1, 2, 0], i=Int32[2, 3, 1], j=Int32[1, 2, 1], k0=Int32[1, 3, 1], w=rand(T, 6, 3))
        args = (zeros(T, 3, 2N + ps * (2N - 2)), zeros(T, 3, N), zeros(T, 3, 3), (blk, blk), D, P, T(0.01), true, Val(N))
        for n in 1:3                                   # (points in two blocks and one above the topography)
            reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) SeismicWavePC.plane_cv!(args..., n))
            foreach(r -> println(sprint(show, r)), reports)
            @test isempty(reports)
        end
        @test plane_allocated(args) == 0
    end
end

# The gradient of the teleseismic stress corrections of the curvilinear solver (a kernel; P-SV, isotropic and TTI): no
# captured variable boxed by a closure (Metal refuses the kernel), no runtime dispatch, no allocations. (A mock box: one
# band node, its stencils across the box side.) Julia 1.10 does not specialise the closures of the corrections on the number
# type they capture (runtime dispatch, on main too), so the checks need Julia ≥ 1.11.
tf_grad_allocated(args) = (SeismicWavePC.tf_grad_stress!(args..., 1); @allocated SeismicWavePC.tf_grad_stress!(args..., 1))
@testset "type stability: gradient of the teleseismic corrections of the curvilinear solver" begin
    for T in (Float32, Float64), tti in (false, true)
        z() = rand(T, 20, 20)
        blk = merge((; hξ=T(0.5), hη=T(0.5), ox=0, V1=z(), J=z() .+ 1, Jx=z()), tti ? (; tilt=z()) : (;))
        W = (; tab=(Vx=rand(T, 50, 20), Vz=rand(T, 50, 20)), flip=(Vx=one(T), Vz=-one(T)), pxi=Int32.(1:20), pxf=rand(T, 20),
             pyi=nothing, pyf=nothing, i1=Int32(8), i2=Int32(14), j1=Int32(1), j2=Int32(1), kB=Int32(10), bB=Int32(1),
             r0=(Int32(0),), Zn=(10 .* z(),), b=Int32[1], i=Int32[8], j=Int32[1], k=Int32[10])
        A = ((; S11=z(), S22=z(), S12=z()),)
        G = ((; wx=z(), wz=z(), s13=z(), mu=z(), m66=z(), tilt=z(), azim=z()),)
        args = (G, A, (blk,), (ntuple(_ -> z(), 5),), W, (Int32(20), T(0.3)), T(0.01), Val(:psv))
        reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) SeismicWavePC.tf_grad_stress!(args..., 1))
        VERSION < v"1.11" && continue
        foreach(r -> println(sprint(show, r)), reports)
        @test isempty(reports)
        @test tf_grad_allocated(args) == 0
    end
end

# The kernels of the staggered SBP 2/1 operators (sbp = :staggered) also run on GPUs: no runtime dispatch
@testset "type stability: staggered SBP kernels" begin
    mesh = curvilinear_mesh(range(-5, 5, length=21), [x -> 0.3exp(-x^2)]; dz=0.5, bottom=-5, sbp=:staggered)
    o = ones(size(mesh.z.val))
    m = addfield(mesh, (; rho=2600 .* o, vp=5.5 .* o, vs=3.2 .* o, Qp=100 .* o, Qs=50 .* o))
    for T in (Float32, Float64)
        O = SeismicWavePC.ssbp_operators(m; T)
        vc = SeismicWavePC.memory_coefficients(SeismicWavePC.relaxation_times(0.05, 5.0), 0.01, T)
        # (a Cerjan sponge in the kernels: factors per axis, `ksponge`)
        spm, sps = O.ksponge(t -> ntuple(d -> rand(T, size(O.F.Sxz, d) - t[d]), 2))
        for (f, args) in ((SeismicWavePC.ssbp_stress!, (O.F, O.G.Gs, vc, T(0.01), nothing)),
                          (SeismicWavePC.ssbp_stress!, (O.F, O.G.Gs, nothing, T(1), sps)), (SeismicWavePC.ssbp_q!, (O.F, O.G.Gq)),
                          (SeismicWavePC.ssbp_momentum!, (O.F, O.G.Gm, T(0.01), true, spm)))
            reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) f(args..., 3, 4))
            foreach(r -> println(sprint(show, r)), reports)
            @test isempty(reports)
        end
    end
    # a teleseismic wave (TF/SF): the incoming field at the strip points, the scratch updates added to the fields (P-SV, SH)
    SW = SeismicWavePC
    tm = curvilinear_mesh(range(-10, 10, length=41), [x -> 0.0]; dz=0.5, bottom=-15, sbp=:staggered)
    ot = ones(size(tm.z.val))
    mt = addfield(tm, (; rho=2600 .* ot, vp=5.5 .* ot, vs=3.2 .* ot))
    for T in (Float32, Float64)
        O = SW.ssbp_operators(mt; T)
        TS = SW.teleseismic_ssbp(TeleseismicWave(:p; angle=20.0, box=(-4.0, 4.0, -8.0), trise=1.0, t0=1.0), O, mt; absorber=:impedance,
                                 na=0, dt=0.05, nt=10, tbeg=0.0, stf=:kupper, density_unit=:kg_m3, T)
        τ = SW.tf_steps(0.5 / TS.dτ, T)
        Fs = TS.sets.Fs
        for (f, args) in ((SW.tfs_fill!, (TS.momentum.fill, τ, 3)), (SW.tfs_fill!, (TS.stress.fill, τ, 3)),
                          (SW.tfs_add!, (TS.momentum.add, TS.momentum.reset, 3)), (SW.tfs_add!, (TS.stress.add, TS.stress.reset, 3)),
                          (SW.tfs_on, (SW.ssbp_q!, Fs, (O.G.Gq,), Int32(1), 3, 4)),
                          (SW.tfs_on, (SW.ssbp_momentum!, Fs, (O.G.Gm, T(0.05), false, nothing), Int32(0), 3, 4)),
                          (SW.tfs_on, (SW.ssbp_stress!, Fs, (O.G.Gs, nothing, T(0.05), nothing), Int32(1), 3, 4)))
            reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) f(args...))
            foreach(r -> println(sprint(show, r)), reports)
            @test isempty(reports)
        end
        O = SW.ssbp_sh_operators(mt; T)
        TS = SW.teleseismic_ssbp(TeleseismicWave(:sh; angle=20.0, box=(-4.0, 4.0, -8.0), trise=1.0, t0=1.0), O, mt; absorber=:impedance,
                                 na=0, dt=0.05, nt=10, tbeg=0.0, stf=:kupper, density_unit=:kg_m3, T)
        Fs = TS.sets.Fs
        for (f, args) in ((SW.tfs_fill!, (TS.momentum.fill, τ, 3)), (SW.tfs_fill!, (TS.stress.fill, τ, 3)),
                          (SW.tfs_add!, (TS.momentum.add, TS.momentum.reset, 3)), (SW.tfs_add!, (TS.stress.add, TS.stress.reset, 3)),
                          (SW.tfs_on, (SW.sssh_q!, Fs, (O.Gq,), Int32(1), 3, 4)),
                          (SW.tfs_on, (SW.sssh_momentum!, Fs, (O.Gm, T(0.05), false), Int32(0), 3, 4)),
                          (SW.tfs_on, (SW.sssh_stress!, Fs, (O.Gs, nothing, T(0.05)), Int32(1), 3, 4)))
            reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) f(args...))
            foreach(r -> println(sprint(show, r)), reports)
            @test isempty(reports)
        end
    end
    # 3D (isotropic, TTI with an azimuth): the incoming field into the windows of the scratch fields, the updates on them,
    # the scratch updates added to the fields
    tm3 = curvilinear_mesh(range(-17, 17, length=35), range(-17, 17, length=35), [(x, y) -> 0.0]; dz=1.0, bottom=-20, sbp=:staggered)
    o3t = ones(size(tm3.z.val))
    i3t = addfield(tm3, (; rho=2600 .* o3t, vp=5.5 .* o3t, vs=3.2 .* o3t))
    a3t = addfield(i3t, (; epsilon=0.2 .* o3t, delta=0.1 .* o3t, gamma=0.1 .* o3t, tilt=30 .* o3t, azimuth=20 .* o3t))
    for T in (Float32, Float64), mt3 in (i3t, a3t)
        O = SW.ssbp3_operators(mt3; T)
        TS = SW.teleseismic_ssbp3(TeleseismicWave(:sv; angle=20.0, box=(-6.0, 6.0, -6.0, 6.0, -8.0), backazimuth=240.0, trise=2.0, t0=3.0), O, mt3;
                                  absorber=:impedance, na=0, dt=0.05, nt=10, tbeg=0.0, stf=:kupper, density_unit=:kg_m3, T)
        τ = SW.tf_steps(0.5 / TS.dτ, T)
        Fi, w = TS.Fi, TS.sets.v[1][2][3]
        calls = [(SW.tfs3_fill!, (TS.momentum.fill, τ, TS.fillreg[1][3])), (SW.tfs3_fill!, (TS.stress.fill, τ, TS.fillreg[end][3])),
                 (SW.tfs3_add!, (TS.momentum.add, TS.momentum.src, TS.addreg[1][3])), (SW.tfs3_add!, (TS.stress.add, TS.stress.src, TS.addreg[end][3])),
                 (SW.tfs_on, (SW.ssbp3_q!, Fi, (O.G.Gq,), w)), (SW.tfs_on, (SW.ssbp3_momentum!, Fi, (O.G.Gm, T(0.05), false), w)),
                 (SW.tfs_on, (SW.ssbp3_grad!, Fi, (), w))]
        append!(calls, O.G.tti ? [(SW.tfs_on, (SW.ssbp3_strain!, Fi, (O.G.metricG,), w)), (SW.tfs_on, (SW.ssbp3_tti_cells!, Fi, (O.G.Gt, nothing, T(0.05)), w)),
                                  (SW.tfs_on, (SW.ssbp3_tti_edges!, Fi, (O.G.Ge, nothing, T(0.05)), w))] :
                                 [(SW.tfs_on, (SW.ssbp3_stress!, Fi, (O.G.Gs, nothing, T(0.05)), w))])
        for (f, args) in calls
            reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) f(args..., 9, 10, 8))
            foreach(r -> println(sprint(show, r)), reports)
            @test isempty(reports)
        end
    end
    # TTI (2D), and 3D (isotropic, TTI)
    tti = addfield(m, (; epsilon=0.2 .* o, delta=0.1 .* o, gamma=0.1 .* o, tilt=30 .* o))
    mesh3 = curvilinear_mesh(range(-5, 5, length=11), range(-4, 4, length=9), [(x, y) -> 0.3exp(-x^2 - y^2)]; dz=1.0, bottom=-5, sbp=:staggered)
    o3 = ones(size(mesh3.z.val))
    m3 = addfield(mesh3, (; rho=2600 .* o3, vp=5.5 .* o3, vs=3.2 .* o3, Qp=100 .* o3, Qs=50 .* o3))
    t3 = addfield(m3, (; epsilon=0.2 .* o3, delta=0.1 .* o3, gamma=0.1 .* o3, tilt=30 .* o3, azimuth=20 .* o3))
    for T in (Float32, Float64), vcq in (true, false)
        vc = vcq ? SW.memory_coefficients(SW.relaxation_times(0.05, 5.0), 0.01, T) : nothing
        O = SW.ssbp_operators(tti; T)
        O3, P3 = SW.ssbp3_operators(m3; T), SW.ssbp3_operators(t3; T)
        for (f, args, ijk) in ((SW.ssbp_strain!, (O.F, O.G.metric), (3, 4)), (SW.ssbp_tti_cells!, (O.F, O.G.Gt, vc, T(0.01), nothing), (3, 4)),
                               (SW.ssbp_tti_vertices!, (O.F, O.G.Gv, vc, T(0.01), nothing), (3, 4)),
                               (SW.ssbp3_grad!, (O3.F,), (3, 4, 2)), (SW.ssbp3_stress!, (O3.F, O3.G.Gs, vc, T(0.01)), (3, 4, 2)),
                               (SW.ssbp3_q!, (O3.F, O3.G.Gq), (3, 4, 2)), (SW.ssbp3_momentum!, (O3.F, O3.G.Gm, T(0.01), true), (3, 4, 2)),
                               (SW.ssbp3_strain!, (P3.F, P3.G.metricG), (3, 4, 2)), (SW.ssbp3_tti_cells!, (P3.F, P3.G.Gt, vc, T(0.01)), (3, 4, 2)),
                               (SW.ssbp3_tti_edges!, (P3.F, P3.G.Ge, vc, T(0.01)), (3, 4, 2)))
            reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) f(args..., ijk...))
            foreach(r -> println(sprint(show, r)), reports)
            @test isempty(reports)
        end
    end
    # a general elastic tensor (c11 … c66): the cell kernels of P-SV, SH and 3D (the other stages are those of TTI)
    g2 = addfield(mesh, merge((; rho=2600 .* o), thomsen_cij(2600 .* o, 5.5 .* o, 3.2 .* o; epsilon=0.2, delta=0.1, gamma=0.1, tilt=30.0)))
    g3 = addfield(mesh3, merge((; rho=2600 .* o3), thomsen_cij(2600 .* o3, 5.5 .* o3, 3.2 .* o3; epsilon=0.2, delta=0.1, gamma=0.1, tilt=30.0, azimuth=20.0)))
    for T in (Float32, Float64)
        O, S, O3 = SW.ssbp_operators(g2; T), SW.ssbp_sh_operators(g2; T), SW.ssbp3_operators(g3; T)
        @test O.general && S.general && O3.general
        for (f, args) in ((SW.ssbp_tti_cells!, (O.F, O.G.Gt, nothing, T(0.01), nothing, 3, 4)), (SW.sssh_tti_cells!, (S.F, S.Gt, 3, 4)),
                          (SW.ssbp3_tti_cells!, (O3.F, O3.G.Gt, nothing, T(0.01), 3, 4, 2)))
            reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) f(args...))
            foreach(r -> println(sprint(show, r)), reports)
            @test isempty(reports)
        end
    end
    # SH (isotropic, TTI), and the generic source and station kernels of simulate_ssbp (P-SV, SH, 3D)
    for T in (Float32, Float64), vcq in (true, false)
        vc = vcq ? SW.memory_coefficients(SW.relaxation_times(0.05, 5.0), 0.01, T) : nothing
        S, St = SW.ssbp_sh_operators(m; T), SW.ssbp_sh_operators(tti; T)
        for (f, args) in ((SW.sssh_stress!, (S.F, S.Gs, vc, T(0.01))), (SW.sssh_q!, (S.F, S.Gq)),
                          (SW.sssh_momentum!, (S.F, S.Gm, T(0.01), true)), (SW.sssh_strain!, (St.F, St.metric)),
                          (SW.sssh_tti_cells!, (St.F, St.Gt)), (SW.sssh_tti_points!, (St.F, St.Gp, vc, T(0.01))))
            reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) f(args..., 3, 4))
            foreach(r -> println(sprint(show, r)), reports)
            @test isempty(reports)
        end
    end
    # the setup of 3D (host, threaded per point, `ssbp3_operators`): the functions and the helpers of a point
    H = SW.ssbp3_operators(t3).host
    tc, tx = (true, true, true), (true, false, false)
    x7 = map(q -> SW.ss3_mat(H.DN[q], H.UP[q], tc), (13, 14, 4, 5, 6, 7, 8))
    Kp, Ks, cpl = SW.ss3_tti_shear(x7)
    xξ, yψ = diff(H.gx), diff(H.gy)
    D, U = H.DN[7], H.UP[7]
    for (f, args) in ((SW.ss3_sides_moduli, (H.moduli, H.nodes, H.rows, H.below)), (SW.ss3_mat, (D, U, tx, H.WVy)), (SW.ss3_mat, (D, U, tc, nothing)),
                      (SW.ss3_mat1, (D, U, tx, H.WVy, 2, 2, 2)), (SW.ss3_metric, (H.Zm, xξ, yψ, tx)), (SW.ss3_zder, (H.Zm, tx, 1, 2, 2, 2)),
                      (SW.ss3_cells, (H.Zm, xξ, yψ)), (SW.ss3_dual, (H.Jc, tx)), (SW.ss3_tti_shear, (x7,)),
                      (SW.ss3_cbar, (tx, cpl[1], H.Jc ./ 4, H.Wx, SW.ss3_mat(D, U, tx), (a, b, q) -> Kp[1][a, b, q] + Ks[1][a, b, q])),
                      (SW.ss_sponge, (Float32, size(H.Wx), tx, (0, 0, 0), size(H.Zm), 3)))
        reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) f(args...))
        foreach(r -> println(sprint(show, r)), reports)
        @test isempty(reports)
    end
    # snapshot planes: a point of a plane (with the divergence and rotation, P-SV and 3D), and their update
    for T in (Float32, Float64), O in (SW.ssbp_operators(tti; T), SW.ssbp_sh_operators(m; T), SW.ssbp3_operators(t3; T))
        nv, ps = length(O.vel), O.divrot !== nothing
        D = ps ? map(t -> zeros(T, ntuple(d -> size(O.Zm, d) - t[d], O.N)...), O.divrot.k) : nothing
        ng = nv + (ps ? length(D) : 0)
        P = (; L=ones(Int32, ng, 2^O.N, 2), w=rand(T, ng, 2^O.N, 2))
        calls = Any[(SW.ssbp_plane!, (zeros(T, 2, 2nv + (ps ? length(D) : 0)), zeros(T, 2, nv), zeros(T, 2, 3), O.vel, D, P, T(0.01), store, 2))
                 for store in (false, true)]
        ps && push!(calls, O.N == 3 ? (SW.ssbp3_divrot!, (D, O.F, O.divrot.G, 3, 4, 2)) : (SW.ssbp_divrot!, (D, O.F, O.divrot.G, 3, 4)))
        for (f, args) in calls
            reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) f(args...))
            foreach(r -> println(sprint(show, r)), reports)
            @test isempty(reports)
        end
    end
    for T in (Float32, Float64), O in (SW.ssbp_operators(m; T), SW.ssbp_sh_operators(m; T), SW.ssbp3_operators(m3; T))
        nv, ns, nb = length(O.vel), length(O.str), 2^O.N
        ng = nv + ns + length(O.greck)
        Stab = (; L=ones(Int32, ng, nb, 1), w=zeros(T, ng, nb, 1), nv=Val(nv), ns=Val(ns))
        rec, acc, prev = zeros(T, 2, 2nv + 2ns, 1), zeros(T, nv, 1), zeros(T, nv, 1)
        Src = (; q=Int32[1], L=Int32[1], a=T[1], n=Int32[1], m=1, s=zeros(T, 1, 2))
        for (f, args) in ((SW.ssbp_vprev!, (prev, O.vel, Stab, 1)),
                          (SW.ssbp_record!, (rec, acc, prev, O.vel, O.str, O.grec, O.rec_strain, Stab, 1, T(0.01), 1)),
                          (SW.ssbp_inject!, (O.vel, Src, 1, T(0.01))), (SW.ssbp_inject!, (O.str, Src, 1, -one(T))))
            reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) f(args...))
            foreach(r -> println(sprint(show, r)), reports)
            @test isempty(reports)
        end
    end
end

# The staggered SBP solver (sbp = :staggered): the wavefield for callbacks without allocations, against the linear inter-
# and extrapolation of the staggered components to the nodes
# (behind a function barrier, as above)
wavefield_allocated(W) = (SeismicWavePC.ssbp_wavefield!(W); @allocated SeismicWavePC.ssbp_wavefield!(W))
@testset "staggered SBP: the wavefield" begin
    SW = SeismicWavePC
    CPU = SW.KernelAbstractions.CPU
    mesh = curvilinear_mesh(range(-5, 5, length=21), [x -> 0.3exp(-x^2)]; dz=0.5, bottom=-5, sbp=:staggered)
    mesh3 = curvilinear_mesh(range(-5, 5, length=11), range(-4, 4, length=9), [(x, y) -> 0.3exp(-x^2 - y^2)]; dz=1.0, bottom=-5, sbp=:staggered)
    med(m) = (o = ones(size(m.z.val)); addfield(m, (; rho=2600 .* o, vp=5.5 .* o, vs=3.2 .* o)))
    ex(A, j, m) = j == 1 ? 1.5A(1) - 0.5A(2) : j == m + 1 ? 1.5A(m) - 0.5A(m - 1) : (A(j - 1) + A(j)) / 2
    for T in (Float64, Float32), kind in (:psv, :sh, :p3d)
        O = kind === :psv ? SW.ssbp_operators(med(mesh); T) : kind === :sh ? SW.ssbp_sh_operators(med(mesh); T) : SW.ssbp3_operators(med(mesh3); T)
        foreach(V -> V .= randn(T, size(V)), O.vel)
        W = SW.ssbp_wavefield(O, CPU())
        V = map(A -> kind === :p3d ? A : dropdims(A; dims=2), SW.ssbp_wavefield!(W).fields.V)
        v = map(A -> Float64.(A), O.vel)
        if kind === :psv
            nx, nz = size(O.Zm)
            ref = ([ex(c -> v[1][i, c], k, nz - 1) for i in 1:nx, k in 1:nz], zeros(nx, nz), [ex(c -> v[2][c, k], i, nx - 1) for i in 1:nx, k in 1:nz])
        elseif kind === :sh
            ref = (zero(v[1]), v[1], zero(v[1]))
        else
            nx, ny, nz = size(O.Zm)
            ref = ([ex(c -> ex(b -> v[1][i, b, c], j, ny - 1), k, nz - 1) for i in 1:nx, j in 1:ny, k in 1:nz],
                   [ex(c -> ex(a -> v[2][a, j, c], i, nx - 1), k, nz - 1) for i in 1:nx, j in 1:ny, k in 1:nz],
                   [ex(b -> ex(a -> v[3][a, b, k], i, nx - 1), j, ny - 1) for i in 1:nx, j in 1:ny, k in 1:nz])
        end
        @test all(V .== ref)
        @test SW.ssbp_wavefield!(W) === W.data && wavefield_allocated(W) == 0
        @test SW.ssbp_wavefield_copy(W).fields.V == W.data.fields.V
    end
end

# The time steps of the staggered SBP solver (`ssbp_steps!`, behind the function barrier of `ssbp_setup`) allocate nothing
# with one thread (or models of < 4096 nodes: one task per loop, no threads to start): sources, stations, sponge, PML (with
# its guard), teleseismic wave (P-SV, SH, 3D), frames to a callback; and JET finds no runtime dispatch in them. (With threads
# every launch allocates its tasks: 6.5 kB per step with 4 threads, 9.8 kB with the PML (more launches); on Metal 4.9 and
# 17.6 kB.)
ssbp_steps_allocated(P, its) = @allocated SeismicWavePC.ssbp_steps!(P, its)
adjoint_step_allocated(A, F, E, H, H2, Y, dt) = @allocated (A.strains!(E, F); A.grad!(H, H2, E, dt); A.cst!(Y, H, H2))
divrot_allocated(P, PL) = @allocated PL.divrot!(P.backend, PL.D, PL.F, PL.G, PL.nd)
@testset "type stability: adjoint kernels of the staggered SBP solvers (gradients)" begin
    SW = SeismicWavePC
    mesh = curvilinear_mesh(range(-5, 5, length=21), [x -> 0.3exp(-x^2)]; dz=0.5, bottom=-5, sbp=:staggered)
    mesh3 = curvilinear_mesh(range(-2, 2, length=9), range(-2, 2, length=7), [(x, y) -> 0.2exp(-x^2 - y^2)]; dz=0.5, bottom=-3, sbp=:staggered)
    # (with and without attenuation, with and without tilt)
    model(m, q, t) = (o = ones(size(m.z.val)); merge((; rho=2600 .* o, vp=5.5 .* o, vs=3.2 .* o, epsilon=0.1 .* o, delta=0.05 .* o, gamma=0.0 .* o),
                      q ? (; Qp=100 .* o, Qs=50 .* o) : (;), t ? (; tilt=10 .* o) : (;), t && m === mesh3 ? (; azimuth=20 .* o) : (;)))
    # per solver: the operators, the stresses, the kernels of the strains, of the stiffness gradient and of the constitutive
    # part (tilted: cells, then the stress points; `X`: the cross terms of the cells)
    solvers = (; psv=(mesh, SW.ssbp_operators, F -> (F.Sxx, F.Szz, F.Sxz), SW.ssbp_strains!, Val(:psv), (3, 4)),
               sh=(mesh, SW.ssbp_sh_operators, F -> (F.Syz, F.Sxy), SW.sssh_strains!, Val(:sh), (3, 4)),
               d3=(mesh3, SW.ssbp3_operators, F -> (F.Sxx, F.Syy, F.Szz, F.Syz, F.Sxz, F.Sxy), SW.ssbp3_strains!, Val(3), (3, 4, 3)))
    for T in (Float32, Float64), kind in keys(solvers), (q, tilted) in ((false, false), (false, true), (true, false), (true, true))
        msh, ops, stresses, strains, v, I = solvers[kind]
        O = ops(addfield(msh, model(msh, q, tilted)); T, tilted)
        A = SW.ss_adjoint_ops(O, SW.KernelAbstractions.CPU(), v)
        str() = map(copy, stresses(O.F))
        E, H, Y = str(), str(), str()
        H2 = O.attenuation ? str() : nothing
        dt = T(0.01)
        metric = kind === :d3 ? O.G.metricG : O.G.metric
        kernels = if kind === :psv
            G = tilted ? merge(O.G.Gt, O.G.Gv) : O.G.Gs
            X = similar(O.F.Sxx)
            tilted ? ((SW.ssbp_grad_tti!, (A.g, H, H2, E, G, dt)), (SW.ssbp_const_tti_cells!, (Y, X, H, H2, G)), (SW.ssbp_const_tti_vertices!, (Y, X, H, H2, G))) :
                     ((SW.ssbp_grad!, (A.g, H, H2, E, G, dt)), (SW.ssbp_const!, (Y, H, H2, G)))
        elseif kind === :sh
            G = tilted ? merge(O.G.Gt, O.G.Gp) : O.G.Gs
            X = tilted ? (similar(O.F.Yxy), similar(O.F.Yxy)) : nothing
            tilted ? ((SW.sssh_grad_tti!, (A.g, H, H2, E, G, dt)), (SW.sssh_const_tti_cells!, (Y, X, H, H2, G)), (SW.sssh_const_tti_points!, (Y, X, H, H2, G))) :
                     ((SW.sssh_grad!, (A.g, H, H2, E, G, dt)), (SW.sssh_const!, (Y, H, H2, G)))
        else
            G = tilted ? merge(O.G.Gt, O.G.Ge) : O.G.Gs
            X = ntuple(_ -> similar(O.F.Sxx), 3)
            tilted ? ((SW.ssbp3_stiffgrad_tti!, (A.g, H, H2, E, G, dt)), (SW.ssbp3_const_tti_cells!, (Y, X, H, H2, G)), (SW.ssbp3_const_tti_edges!, (Y, X, H, H2, G))) :
                     ((SW.ssbp3_stiffgrad!, (A.g, H, H2, E, G, dt)), (SW.ssbp3_const!, (Y, H, H2, G)))
        end
        # (the launches of one adjoint step: no allocations; before JET and code_llvm, whose inference of the kernels can hide
        # what the launches alone infer, e.g. on Julia 1.10)
        adjoint_step_allocated(A, O.F, E, H, H2, Y, dt)
        @test adjoint_step_allocated(A, O.F, E, H, H2, Y, dt) == 0
        for (f, args) in ((strains, (E, O.F, metric)), kernels...)
            reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) f(args..., I...))
            foreach(r -> println(sprint(show, r)), reports)
            @test isempty(reports)
            # (Float32: no Float64 arithmetic, which GPUs such as Metal cannot compile; e.g. τ = `false` without attenuation)
            T === Float32 && @test !occursin("double", sprint(io -> code_llvm(io, f, typeof.((args..., I...)); debuginfo=:none)))
        end
    end
    # acoustic (wave = :acoustic): the pressure, 2D and 3D
    fl(m) = (o = ones(size(m.z.val)); addfield(m, (; rho=2600 .* o, vp=5.5 .* o, vs=0 .* o)))
    for T in (Float32, Float64), (O, v, I) in ((SW.ssbp_acoustic_operators(fl(mesh); T), Val(:ac), (3, 4)),
                                               (SW.ssbp3_operators(fl(mesh3); T, acoustic=true), Val(:ac3), (3, 4, 3)))
        A = SW.ss_adjoint_ops(O, SW.KernelAbstractions.CPU(), v)
        E, H, Y = map(copy, O.str), map(copy, O.str), map(copy, O.str)
        dt = T(0.01)
        adjoint_step_allocated(A, O.F, E, H, nothing, Y, dt)
        @test adjoint_step_allocated(A, O.F, E, H, nothing, Y, dt) == 0
        for (f, args) in ((SW.ssac_strains!, (E, O.F, O.G.Gp)), (SW.ssac_grad!, (A.g, H, E, O.G.Gp, dt)), (SW.ssac_const!, (Y, H, O.G.Gp)))
            reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) f(args..., I...))
            foreach(r -> println(sprint(show, r)), reports)
            @test isempty(reports)
            T === Float32 && @test !occursin("double", sprint(io -> code_llvm(io, f, typeof.((args..., I...)); debuginfo=:none)))
        end
    end
end

# The adjoint of the source terms of a teleseismic wave (gradients, 2D P-SV and SH): the kernels with their new arguments
# (no additions: the masks take them), and both host functions allocate nothing (SH: with the C̄66 of the interface row)
tfs_stress_adjoint_allocated(A, tf, η, H, E, st!, dt) = @allocated SeismicWavePC.ss_tfs_stress_adjoint!(A, tf, η, H, E, st!, SeismicWavePC.KernelAbstractions.CPU(), 0.5, dt)
tfs_momentum_adjoint_allocated(gM, λ, tf, iM, st!, dt) = @allocated SeismicWavePC.ss_tfs_momentum_adjoint!(gM, λ, tf, iM, st!, SeismicWavePC.KernelAbstractions.CPU(), 0.5, dt)
@testset "type stability: the adjoint of the teleseismic source terms (staggered SBP, 2D P-SV and SH)" begin
    SW = SeismicWavePC
    tm = curvilinear_mesh(range(-10, 10, length=41), [x -> 0.0, x -> -3.0]; dz=0.5, bottom=-15, sbp=:staggered)
    low = tm.z.val .< -3.0 - 1e-9
    mt = addfield(tm, (; rho=ifelse.(low, 2800.0, 2400.0), vp=ifelse.(low, 6.0, 4.0), vs=ifelse.(low, 3.4, 2.3)))
    for T in (Float32, Float64), tilted in (false, true), sh in (false, true)
        O = (sh ? SW.ssbp_sh_operators : SW.ssbp_operators)(mt; T, tilted)
        TS = SW.teleseismic_ssbp(TeleseismicWave(sh ? :sh : :p; angle=20.0, box=(-4.0, 4.0, -8.0), trise=1.0, t0=1.0), O, mt; absorber=:impedance,
                                 na=0, dt=0.05, nt=10, tbeg=0.0, stf=:kupper, density_unit=:kg_m3, T)
        @test (TS.c66at === nothing) == !sh && (!sh || !isempty(TS.c66at))
        A = SW.ss_adjoint_ops(O, SW.KernelAbstractions.CPU(), sh ? Val(:sh) : Val(:psv))
        F = O.F
        vn, sn = sh ? ((:Vy,), (:Syz, :Sxy)) : ((:Vx, :Vz), (:Sxx, :Szz, :Sxz))
        vel, str = map(k -> getfield(F, k), vn), map(k -> getfield(F, k), sn)
        tf = SW.ss_tfs_adjoint(TS, vel, str, vn, O, A, map(X -> O.loc(1 ./ X), O.iW), sn, T(4))
        for (f, args) in ((SW.tfs_add!, ((), TS.stress.reset, 3)), (SW.tfs_add!, ((), (map(Base.tail, TS.momentum.add)..., TS.momentum.reset...), 3)))
            reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) f(args...))
            foreach(r -> println(sprint(show, r)), reports)
            @test isempty(reports)
        end
        st! = sh ? ((E, V) -> A.strains!(E, merge(F, (; Vy=V[1])))) : ((E, V) -> A.strains!(E, merge(F, (; Vx=V[1], Vz=V[2]))))
        η, E, H = map(copy, str), map(copy, str), map(copy, str)
        gM, λ, iM = map(copy, vel), map(copy, vel), map(O.loc, O.iM)
        dt = T(0.05)
        # (Julia 1.10: the call itself costs a fixed 4.4 kB, its argument types too deep for inference at the call site;
        # nothing in it allocates, also not per node)
        tfs_stress_adjoint_allocated(A, tf, η, H, E, st!, dt)
        @test tfs_stress_adjoint_allocated(A, tf, η, H, E, st!, dt) <= (VERSION < v"1.11" ? 4400 : 0)
        tfs_momentum_adjoint_allocated(gM, λ, tf, iM, st!, dt)
        @test tfs_momentum_adjoint_allocated(gM, λ, tf, iM, st!, dt) <= (VERSION < v"1.11" ? 4400 : 0)
    end
end

# 3D (`scratch = :full`, as the gradients take it): the kernel of the gradient of 1/M, both host functions
@testset "type stability: the adjoint of the teleseismic source terms (staggered SBP, 3D)" begin
    SW = SeismicWavePC
    tm3 = curvilinear_mesh(range(-17, 17, length=35), range(-17, 17, length=35), [(x, y) -> 0.0]; dz=1.0, bottom=-20, sbp=:staggered)
    o3t = ones(size(tm3.z.val))
    i3t = addfield(tm3, (; rho=2600 .* o3t, vp=5.5 .* o3t, vs=3.2 .* o3t))
    a3t = addfield(i3t, (; epsilon=0.2 .* o3t, delta=0.1 .* o3t, gamma=0.1 .* o3t, tilt=30 .* o3t, azimuth=20 .* o3t))
    for T in (Float32, Float64), mt3 in (i3t, a3t)
        O = SW.ssbp3_operators(mt3; T, tilted=mt3 === a3t)
        TS = SW.teleseismic_ssbp3(TeleseismicWave(:sv; angle=20.0, box=(-6.0, 6.0, -6.0, 6.0, -8.0), backazimuth=240.0, trise=2.0, t0=3.0), O, mt3;
                                  absorber=:impedance, na=0, dt=0.05, nt=10, tbeg=0.0, stf=:kupper, density_unit=:kg_m3, T, scratch=:full)
        A = SW.ss_adjoint_ops(O, SW.KernelAbstractions.CPU(), Val(3))
        F = O.F
        vn, sn = (:Vx, :Vy, :Vz), (:Sxx, :Syy, :Szz, :Syz, :Sxz, :Sxy)
        vel, str = map(k -> getfield(F, k), vn), map(k -> getfield(F, k), sn)
        tf = SW.ss_tfs3_adjoint(TS, vn, sn, O, T(4))
        gM, λ, iM = map(copy, vel), map(copy, vel), map(O.loc, O.iM)
        reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) SW.ss_tfs3_gradm!(gM, λ, tf.v0, tf.v1, tf.cv, iM, tf.sF, 3, 4, 5))
        foreach(r -> println(sprint(show, r)), reports)
        @test isempty(reports)
        st! = (E, V) -> A.strains!(E, merge(F, (; Vx=V[1], Vy=V[2], Vz=V[3])))
        η, E, H = map(copy, str), map(copy, str), map(copy, str)
        dt = T(0.05)
        # (more than 4096 nodes: the loops run as tasks with several threads, which allocate; Julia 1.10: a fixed ~10 kB
        # per call, as in 2D, not per node)
        Threads.nthreads() == 1 || continue
        tfs_stress_adjoint_allocated(A, tf, η, H, E, st!, dt)
        @test tfs_stress_adjoint_allocated(A, tf, η, H, E, st!, dt) <= (VERSION < v"1.11" ? 16000 : 0)
        tfs_momentum_adjoint_allocated(gM, λ, tf, iM, st!, dt)
        @test tfs_momentum_adjoint_allocated(gM, λ, tf, iM, st!, dt) <= (VERSION < v"1.11" ? 16000 : 0)
    end
end

@testset "staggered SBP: the time steps" begin
    SW = SeismicWavePC
    # (the defaults of simulate_curvilinear)
    base = (; dims=2, wave=:psv, dt=nothing, nt=105, tmax=nothing, stations=Station[], stf=:kupper, tbeg=0.0, absorber=:impedance,
            na=20, fq_min=0.05, fq_max=5.0, fq_ref=1.0, record_every=1, density_unit=:kg_m3, snapshot_every=10,
            snapshot_dir="snapshots", callback=(d, t) -> nothing, snapshots=nothing, checkpoint=nothing, checkpoint_every=0, restart=false,
            backend=SW.KernelAbstractions.CPU(), T=Float32, verbose=false, wavefield=false, jump=0.05)
    hill = curvilinear_mesh(range(-10, 10, length=41), [x -> 0.8exp(-x^2 / 8), x -> -4.0]; dz=0.5, bottom=-14, sbp=:staggered)
    flat = curvilinear_mesh(range(-10, 10, length=41), [x -> 0.0, x -> -3.0]; dz=0.5, bottom=-14, sbp=:staggered)
    mesh3 = curvilinear_mesh(range(-6, 6, length=13), range(-6, 6, length=13), [(x, y) -> 0.0, (x, y) -> -3.0]; dz=1.0, bottom=-11, sbp=:staggered)
    # (the box of a 3D wave keeps 10 nodes from the sides: more than 4096 nodes, allocation-free with one thread)
    mesh3w = curvilinear_mesh(range(-9, 9, length=37), range(-9, 9, length=37), [(x, y) -> 0.0, (x, y) -> -3.0]; dz=0.5, bottom=-13, sbp=:staggered)
    # (body: Q and TTI only in a body inside the box of the teleseismic wave)
    function med(m; q=false, tti=false, body=false)
        Z, o = m.z.val, ones(size(m.z.val))
        body && (o = Float64.((abs.(m.x.val) .< 1.5) .& (-6 .< Z .< -3.5)))
        l = Z .< -3.0 - 1e-9
        f = (; rho=ifelse.(l, 2800.0, 2400.0), vp=ifelse.(l, 6.0, 4.0), vs=ifelse.(l, 3.4, 2.3))
        q && (f = merge(f, (; Qp=ifelse.(o .> 0, 100.0, Inf), Qs=ifelse.(o .> 0, 50.0, Inf))))
        tti && (f = merge(f, (; epsilon=0.2 .* o, delta=0.1 .* o, gamma=0.1 .* o, tilt=(30 .+ m.x.val) .* o)))
        return addfield(m, f)
    end
    pts = [ForceSource(2.0, 0.0, -5.0; fz=1e15, fx=5e14, trise=0.8), DoubleCoupleSource(-2.0, 0.0, -6.0; Mw=3.0, strike=0, dip=45, rake=90, trise=1.0)]
    sh = [ForceSource(2.0, 0.0, -5.0; fy=1e15, trise=0.8), MomentTensorSource(-2.0, 0.0, -6.0, 1e15, (0.0, 0.0, 0.0, 1.0, 0.0, 0.6); trise=1.0)]
    st = [Station("a", 3.0, 0.0, 0.0; surface=true), Station("b", -1.0, 0.0, -7.0)]
    ac = [ForceSource(2.0, 0.0, -5.0; fz=1e15, fx=5e14, trise=0.8), ExplosionSource(-2.0, 0.0, -6.0; M0=1e15, trise=1.0)]
    fluid(m) = CartData(m.x.val, m.y.val, m.z.val, (; rho=m.fields.rho, vp=m.fields.vp, vs=zero(m.fields.vp)))
    wave = TeleseismicWave(:p; angle=30.0, box=(-5.0, 5.0, -9.0), backazimuth=270.0, t0=1.5, trise=1.0)
    shwave = TeleseismicWave(:sh; angle=30.0, box=(-5.0, 5.0, -9.0), backazimuth=270.0, t0=1.5, trise=1.0)
    st3 = [Station("a", 2.0, 1.0, 0.0; surface=true), Station("b", -1.0, 2.0, -5.0)]
    wave3 = TeleseismicWave(:p; angle=30.0, box=(-3.5, 3.5, -3.5, 3.5, -7.0), backazimuth=240.0, t0=2.0, trise=1.5)
    cases = ["elastic" => (med(hill), (; sources=pts, stations=st)),
             "Q" => (med(hill; q=true), (; sources=pts, stations=st)),
             "TTI Q" => (med(hill; q=true, tti=true), (; sources=pts, stations=st)),
             "cerjan" => (med(hill), (; sources=pts, stations=st, absorber=:cerjan, na=8)),
             # (the PML: its layers as regions of the kernels, its guard every nt ÷ 50 steps)
             "PML TTI Q" => (med(hill; q=true, tti=true), (; sources=pts, stations=st, absorber=:pml, na=6)),
             "M-PML SH TTI Q" => (med(hill; q=true, tti=true), (; sources=sh, stations=st, wave=:sh, absorber=:mpml, na=6)),
             "M-PML 3D Q" => (med(mesh3; q=true), (; dims=3, sources=pts, stations=st3, absorber=:mpml, na=4)),
             "wave" => (med(flat), (; sources=wave, stations=st)),
             "wave TTI Q body" => (med(flat; q=true, tti=true, body=true), (; sources=wave, stations=st)),
             "SH TTI Q" => (med(hill; q=true, tti=true), (; sources=sh, stations=st, wave=:sh)),
             "SH wave TTI Q body" => (med(flat; q=true, tti=true, body=true), (; sources=shwave, stations=st, wave=:sh)),
             "3D" => (med(mesh3; q=true), (; dims=3, sources=pts, stations=st3)),
             "3D wave" => (med(mesh3w), (; dims=3, sources=wave3, stations=st3)),
             # (acoustic: the fluid of the same medium, an explosion and a force)
             "acoustic" => (fluid(med(hill)), (; sources=ac, stations=st, wave=:acoustic)),
             "acoustic cerjan" => (fluid(med(hill)), (; sources=ac, stations=st, wave=:acoustic, absorber=:cerjan, na=8)),
             "acoustic 3D" => (fluid(med(mesh3)), (; dims=3, sources=ac, stations=st3, wave=:acoustic)),
             "acoustic PML" => (fluid(med(hill)), (; sources=ac, stations=st, wave=:acoustic, absorber=:pml, na=6)),
             "acoustic M-PML 3D" => (fluid(med(mesh3)), (; dims=3, sources=ac, stations=st3, wave=:acoustic, absorber=:mpml, na=4)),
             "acoustic wave" => (fluid(med(flat)), (; sources=wave, stations=st, wave=:acoustic)),
             "acoustic 3D wave" => (fluid(med(mesh3w)), (; dims=3, sources=wave3, stations=st3, wave=:acoustic)),
             # (snapshot planes: written at n = 0 only, the files allocate; the divergence and rotation on their own below)
             "planes" => (med(hill; tti=true), (; sources=pts, stations=st, snapshot_every=1000, snapshot_dir=mktempdir(),
                                                snapshots=Snapshots(xz=true, quantities=(:v, :u, :ps)))),
             "SH planes" => (med(hill), (; sources=sh, stations=st, wave=:sh, snapshot_every=1000, snapshot_dir=mktempdir(),
                                         snapshots=Snapshots(xz=true, quantities=(:v, :u)))),
             "3D planes" => (med(mesh3; q=true), (; dims=3, sources=pts, stations=st3, snapshot_every=1000, snapshot_dir=mktempdir(),
                                                  snapshots=Snapshots(fs=true, xy=-2.0, quantities=(:v, :u, :ps))))]
    for (name, (m, k)) in cases
        P = SW.ssbp_setup(m; base..., k...)
        @test all(isnothing, (P.par, P.X, P.exv, P.exs, P.ownr))                     # (one process: the MPI parts compile away)
        SW.ssbp_steps!(P, 1:5)
        if prod(size(P.vel[1])) < 4096 || Threads.nthreads() == 1
            bytes = ssbp_steps_allocated(P, 6:105)
            bytes == 0 || println("$name: $bytes bytes in 100 steps")
            @test bytes == 0
            if P.planes !== nothing && P.planes.D !== nothing
                divrot_allocated(P, P.planes)
                @test divrot_allocated(P, P.planes) == 0
            end
        end
        reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) SW.ssbp_steps!(P, 1:5))
        # (allowed: @printf, and the source time functions (untyped in the sources) when a source window is filled)
        hot = filter(r -> !any(b -> occursin(b, sprint(show, r)), ("format(", "source_stf(", "amp_row(", "fill_row!(")), reports)
        foreach(r -> println(sprint(show, r)), hot)
        @test isempty(hot)
    end
    # Born modelling: the same steps with Born numbers (the node fields carry a perturbation δm)
    δof(m) = addfield(m, (; vp=0.1 .* exp.(-(m.x.val .^ 2 .+ (m.z.val .+ 4) .^ 2) ./ 4), tilt=5.0 .* ones(size(m.z.val))))
    nb = (; snapshot_every=0, callback=nothing, T=SW.Tan{Float32})
    for (name, (m, k)) in ("Born TTI Q" => (med(hill; q=true, tti=true), (; sources=pts, stations=st)),
                           "Born SH TTI Q" => (med(hill; q=true, tti=true), (; sources=sh, stations=st, wave=:sh)),
                           "Born PML TTI Q" => (med(hill; q=true, tti=true), (; sources=pts, stations=st, absorber=:pml, na=6)),
                           "Born 3D Q" => (med(mesh3; q=true), (; dims=3, sources=pts, stations=st3)))
        P = SW.ssbp_setup(m; base..., k..., nb..., δm=δof(m), tilted=true)
        SW.ssbp_steps!(P, 1:5)
        # (the call itself copies `P` to the heap: its type, with Born numbers, is too deep to be passed concretely)
        bytes = ssbp_steps_allocated(P, 6:105) - ssbp_steps_allocated(P, 6:5)
        bytes == 0 || println("$name: $bytes bytes in 100 steps")
        @test bytes == 0
        reports = JET.get_reports(@report_opt target_modules=(SeismicWavePC,) SW.ssbp_steps!(P, 1:5))
        hot = filter(r -> !any(b -> occursin(b, sprint(show, r)), ("format(", "source_stf(", "amp_row(", "fill_row!(")), reports)
        foreach(r -> println(sprint(show, r)), hot)
        @test isempty(hot)
    end
end

# The kernels of the PML regions (the x, y and z parts of every derivative, each stretched) without damping (d = 0, κ = 1:
# the stretch is the identity) give one stress and one momentum update of the plain kernels to rounding: 2D P-SV, SH, 3D,
# with TTI, attenuation, a fluid layer, topography and a curved interface into the layers. (The stresses are random of
# order 1e10, the velocities of order 1, so that both updates change their fields measurably.)
@testset "staggered SBP: the PML kernels without damping are the plain ones" begin
    SW = SeismicWavePC
    function split_errors(opsf, model, na)
        O = opsf(model; absorber=:pml, na, fq_min=0.05, fq_max=5.0, fq_ref=1.0, density_unit=:kg_m3, backend=SW.KernelAbstractions.CPU(),
                 T=Float64, jump=0.05, par=nothing, δm=nothing, tilted=false)
        dt = 1e-3
        pml = SW.ssbp_pml(O, na, 0.0, 2.0, dt)
        # (no damping: the profiles of x and y, shared by all regions, (d, α, 1/κ) = (0, 3, 1); z: every point above the layer)
        L = pml.R.m[1][2][3]
        for k in (:px, :pxc, :py, :pyc)
            haskey(L, k) && fill!(getfield(L, k), (0.0, 3.0, 1.0))
        end
        fill!(L.zh, 2 * L.zt)
        mom!, str! = O.ranges(pml.R)
        vc = O.attenuation ? SW.memory_coefficients(O.ts, dt, Float64) : nothing
        names = [k for k in keys(O.F) if getfield(O.F, k) isa AbstractArray]
        arrs = [getfield(O.F, k) for k in names]
        rng = Xoshiro(1)
        s0 = [randn(rng, size(A)) .* (startswith(string(k), "S") ? 1e10 : 1.0) for (k, A) in zip(names, arrs)]
        function run(f)
            foreach(copyto!, arrs, s0)
            f()
            return map(copy, arrs)
        end
        err, change = 0.0, Inf
        for (plain, split, field) in ((() -> O.stress!(vc, dt), () -> str!(vc, dt), "S"), (() -> O.momentum!(dt, true), () -> mom!(dt, true), "V"))
            a, b = run(plain), run(split)
            err = max(err, maximum(norm(x - y) / max(norm(x), 1e-300) for (x, y) in zip(a, b)))
            # (how much the update changes its fields: the test is sensitive to errors of the split parts)
            change = min(change, maximum(norm(x - z) / norm(z) for (k, x, z) in zip(names, a, s0) if startswith(string(k), field)))
        end
        return err, change
    end
    mesh = curvilinear_mesh(range(-3, 3, length=41), [x -> 0.4 * sin(1.7x), x -> -1.5 + 0.2 * cos(2x)]; dz=0.15, bottom=-4, sbp=:staggered)
    X, Z = mesh.x.val, mesh.z.val
    o = ones(size(X))
    low = Z .< -1.5 .+ 0.2 .* cos.(2 .* X) .- 1e-9
    f2 = (; rho=ifelse.(low, 2800.0, 2400.0), vp=ifelse.(low, 6.0, 4.0), vs=ifelse.(low, 3.4, 2.3), Qp=120 .* o, Qs=60 .* o, epsilon=0.1 .* o,
          delta=0.05 .* o, gamma=0.08 .* o, tilt=20 .+ 5 .* X)
    mesh3 = curvilinear_mesh(range(-2, 2, length=25), range(-2, 2, length=23), [(x, y) -> 0.3 * sin(1.9x + 0.4) * cos(1.3y), (x, y) -> -1.2 + 0.15 * cos(2x + y)];
                             dz=0.2, bottom=-3, sbp=:staggered)
    X3, Y3, Z3 = mesh3.x.val, mesh3.y.val, mesh3.z.val
    o3 = ones(size(X3))
    low3 = Z3 .< -1.2 .+ 0.15 .* cos.(2 .* X3 .+ Y3) .- 1e-9
    f3 = (; rho=ifelse.(low3, 2800.0, 2400.0), vp=ifelse.(low3, 6.0, 4.0), vs=ifelse.(low3, 3.4, 2.3), Qp=120 .* o3, Qs=60 .* o3, epsilon=0.1 .* o3,
          delta=0.05 .* o3, gamma=0.08 .* o3, tilt=25 .+ 5 .* X3, azimuth=40 .+ 10 .* Y3)
    for (opsf, m, na) in ((SW.ssbp_operators, addfield(mesh, f2), 6),                                                   # P-SV TTI Q
                          (SW.ssbp_operators, addfield(mesh, (; rho=f2.rho, vp=f2.vp, vs=ifelse.(low, 3.4, 0.0))), 6),  # a fluid layer
                          (SW.ssbp_sh_operators, addfield(mesh, f2), 6),                                                # SH TTI Q
                          (SW.ssbp3_operators, addfield(mesh3, f3), 5))                                                 # 3D TTI Q
        err, change = split_errors(opsf, m, na)
        @test err < 1e-12 && change > 1e-9
    end
end
