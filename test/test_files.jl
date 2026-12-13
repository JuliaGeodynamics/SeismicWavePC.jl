using NCDatasets
using Dates: DateTime
import Random

# netCDF file as written by OpenSWPC.write_netcdf (OpenSWPC.jl): z top first, rho in g/cm³; mu and lambda or vp and vs
function write_openswpc_netcdf(file, m::CartData; moduli=true)
    is2d = size(m)[2] == 1
    dims = is2d ? ("x", "z") : ("x", "y", "z")
    f = m.fields
    rho = f.rho ./ 1000
    fields = moduli ? (; rho, mu=rho .* f.vs .^ 2, lambda=rho .* (f.vp .^ 2 .- 2 .* f.vs .^ 2), f.Qp, f.Qs) : (; rho, f.vp, f.vs, f.Qp, f.Qs)
    NCDataset(file, "c") do ds
        defDim(ds, "x", size(m)[1]); is2d || defDim(ds, "y", size(m)[2]); defDim(ds, "z", size(m)[3])
        defVar(ds, "x", Float32.(m.x.val[:, 1, 1]), ("x",))
        is2d || defVar(ds, "y", Float32.(m.y.val[1, :, 1]), ("y",))
        defVar(ds, "z", Float32.(reverse(m.z.val[1, 1, :])), ("z",))
        for (name, A) in pairs(fields)
            defVar(ds, String(name), reverse(Float32.(is2d ? A[:, 1, :] : A), dims=ndims(is2d ? A[:, 1, :] : A)), dims)
        end
    end
end

@testset "netCDF model (OpenSWPC velm)" begin
    for (mode, moduli) in ((:psv, true), (:p3d, false))
        m = test_model(mode)
        file = joinpath(mktempdir(), "velocity_model.nc")
        write_openswpc_netcdf(file, m; moduli)
        r = read_netcdf(file)
        @test size(r) == size(m)
        @test r.x.val ≈ m.x.val && r.y.val ≈ m.y.val && r.z.val ≈ m.z.val
        for name in (:rho, :vp, :vs, :Qp, :Qs)
            @test r.fields[name] ≈ m.fields[name] rtol = 1e-5
        end
        kw = (; dt=DT, nt=100, sources=test_source(), stations=test_stations(mode), verbose=false)
        a, b = simulate(m; kw...), simulate(r; kw...)
        @test maximum(abs, a.v .- b.v) <= 1e-4 * maximum(abs, a.v)
    end
end

@testset "SAC output" begin
    r = simulate(test_model(:psv); dt=DT, nt=50, sources=test_source(), stations=test_stations(:psv), verbose=false)
    dir = mktempdir()
    files = write_sac(r, dir; title="test", source=test_source())
    @test length(files) == 6 && basename(files[1]) == "test.psv.A.Vx.sac"
    t, v, h = read_sac(joinpath(dir, "test.psv.B.Vz.sac"))
    @test t ≈ r.t
    @test v ≈ Float32.(r["B"][:, 2] .* 1e9)                    # nm/s
    @test h.kstnm == "B" && h.kcmpnm == "Vz" && h.kevnm == "test" && h.delta ≈ DT
    s = test_source()
    @test h.dist ≈ hypot(1.5 - s.x, -0.4 - s.y) && h.evdp ≈ -s.z
    files = write_sac(r, dir; title="all", quantities=(:v, :u, :stress, :strain))
    @test length(files) == 3 * (2 + 2 + 3 + 3)
    _, u, hu = read_sac(joinpath(dir, "all.psv.C.Uz.sac"))
    _, e, he = read_sac(joinpath(dir, "all.psv.C.Exz.sac"))
    @test u ≈ Float32.(r.u[:, 2, 3] .* 1e9) && e ≈ Float32.(r.strain[:, 3, 3]) && hu.kcmpnm == "Uz" && he.kcmpnm == "Exz"
    @test_throws ErrorException write_sac(r, dir; quantities=(:acceleration,))
end

@testset "SAC headers" begin
    @test length(SeismicWavePC.SAC_FLOATS) == 70 && length(SeismicWavePC.SAC_INTS) == 40 && length(SeismicWavePC.SAC_STRINGS) == 23
    dir = mktempdir()
    t, y = 0.0:0.01:0.49, sin.(0:49)
    file = write_sac(joinpath(dir, "a.sac"), t, y; kstnm="ST01", kevnm="event-name-16chr", kcmpnm="BHZ", baz=123.5, cmpaz=0,
                     cmpinc=0, user0=0.06, idep=7, stla=-2.76, stlo=35.91, knetwk="XX", reftime=DateTime(2024, 3, 5, 7, 8, 9, 250))
    b = read(file)
    @test length(b) == 632 + 4 * 50
    f32(o) = ltoh(reinterpret(Float32, b[o:o+3])[1])
    i32(word) = ltoh(reinterpret(Int32, b[280+4word-3:280+4word])[1])
    @test f32(1) ≈ 0.01 && f32(209) == 123.5f0 && f32(229) == 0 && f32(161) == 0.06f0          # delta, baz, cmpaz, user0
    @test i32(36) == 1 && i32(37) == 1 && i32(38) == 1 && i32(39) == 0                          # leven, lpspol, lovrok, lcalda
    @test i32(31) == -12345 && i32(34) == -12345                                                # (unused)
    @test i32(7) == 6 && i32(10) == 50 && i32(16) == 1 && i32(17) == 7 && i32(18) == 9          # nvhdr, npts, iftype, idep, iztype
    @test String(b[441:448]) == "ST01    " && String(b[449:464]) == "event-name-16chr" && String(b[601:608]) == "BHZ     "
    tr, v, h = read_sac(file)
    @test tr ≈ t && v == Float32.(y) && tr isa AbstractVector{Float64} && h.delta == 0.01f0 && h.npts == 50
    @test h.kstnm == "ST01" && h.kevnm == "event-name-16chr" && h.kcmpnm == "BHZ" && h.knetwk == "XX" && h.baz == 123.5f0
    @test h.stla ≈ -2.76 && h.stlo ≈ 35.91 && h.user0 ≈ 0.06 && h.cmpinc == 0 && h.idep == 7
    @test h.leven === true && h.lcalda === false && h.reftime == DateTime(2024, 3, 5, 7, 8, 9, 250) && h.nzjday == 65
    @test h.evla === nothing && h.khole === nothing && h.norid === nothing && h.user1 === nothing
    @test keys(h) == SeismicWavePC.SAC_NAMES && length(keys(h)) == 60 + 28 + 23 + 1
    @test read_sac(write_sac(joinpath(dir, "b.sac"), 1.0:0.5:3.0, ones(5)))[3].iztype == 5          # b ≠ 0
    # big endian: the same file with every header word and sample byte-swapped
    be = copy(b)
    for o in [1:4:437; 633:4:length(b)-3]
        be[o:o+3] .= reverse(b[o:o+3])
    end
    write(joinpath(dir, "be.sac"), be)
    tb, vb, hb = read_sac(joinpath(dir, "be.sac"))
    @test tb == tr && vb == v && all(k -> isequal(hb[k], h[k]), keys(h))
    write(joinpath(dir, "bad.sac"), zeros(UInt8, 700))
    @test_throws ErrorException read_sac(joinpath(dir, "bad.sac"))
    write(joinpath(dir, "short.sac"), b[1:end-4])
    @test_throws ErrorException read_sac(joinpath(dir, "short.sac"))
    @test_throws ErrorException write_sac(joinpath(dir, "c.sac"), t, y; nonsense=1)
    @test_throws ErrorException write_sac(joinpath(dir, "c.sac"), t, y; kstnm="Ünï")
    @test_throws ErrorException write_sac(joinpath(dir, "c.sac"), [0.0, 0.1, 0.3], ones(3))
end

# hand-built seismograms (the headers do not depend on the solver): components `comps`, stations `st`
function sac_test_seismograms(comps, st; nt=100)
    tc = comps == (:x, :z) ? (:xx, :zz, :xz) : comps == (:y,) ? (:yz, :xy) : (:xx, :yy, :zz, :yz, :xz, :xy)
    v = randn(Random.Xoshiro(1), nt, length(comps), length(st))
    return Seismograms(collect(0.0:0.01:(nt-1)*0.01), v, 2 .* v, zeros(nt, length(tc), length(st)), zeros(nt, length(tc), length(st)),
                       st, comps, tc, nothing)
end
sac_trace(dir, file) = read_sac(joinpath(dir, file))

@testset "SAC rotation (R, T, Z)" begin
    S = [Station("S", 0.0, 0.0, 0.0)]
    r = sac_test_seismograms((:x, :y, :z), S)
    x, y, z = (r.v[:, k, 1] .* 1e9 for k in 1:3)
    for (baz, src, R, T) in ((270, (-10.0, 0.0), x, -y), (180, (0.0, -10.0), y, x), (90, (10.0, 0.0), -x, y))
        dir = mktempdir()
        files = write_sac(r, dir; source=ForceSource(src..., -5.0; fz=1e10), rotate=:zrt, quantities=(:v, :stress))
        @test basename.(files[1:3]) == ["swpc.3d.S.Vr.sac", "swpc.3d.S.Vt.sac", "swpc.3d.S.Vz.sac"] && length(files) == 9
        _, vr, hr = sac_trace(dir, "swpc.3d.S.Vr.sac")
        _, vt, ht = sac_trace(dir, "swpc.3d.S.Vt.sac")
        _, vz, hz = sac_trace(dir, "swpc.3d.S.Vz.sac")
        @test isapprox(vr, R; rtol=1e-6) && isapprox(vt, T; rtol=1e-6) && isapprox(vz, z; rtol=1e-6)
        @test Float64.(vr) .^ 2 .+ Float64.(vt) .^ 2 ≈ x .^ 2 .+ y .^ 2 rtol = 1e-5
        @test hr.baz ≈ baz && hr.cmpaz ≈ mod(baz + 180, 360) && ht.cmpaz ≈ mod(baz + 270, 360) && hr.cmpinc == 90 && hz.cmpinc == 0
        @test hr.dist ≈ 10 && hr.evdp ≈ 5 && hr.user2 ≈ 1e10 && hr.gcarc ≈ 10 / 111.195 && hr.kcmpnm == "Vr"
        @test sac_trace(dir, "swpc.3d.S.Sxy.sac")[3].cmpaz === nothing
    end
    # 2D: P-SV gives R (= ±x) and Z, SH gives T (= ∓y)
    for (src, sgn) in ((-10.0, 1), (10.0, -1))
        dir = mktempdir()
        psv = sac_test_seismograms((:x, :z), S)
        @test basename.(write_sac(psv, dir; source=ForceSource(src, 3.0, -5.0), rotate=:zrt)) == ["swpc.psv.S.Vr.sac", "swpc.psv.S.Vz.sac"]
        _, vr, hr = sac_trace(dir, "swpc.psv.S.Vr.sac")
        @test isapprox(vr, sgn .* psv.v[:, 1, 1] .* 1e9; rtol=1e-6) && hr.cmpaz ≈ (sgn > 0 ? 90 : 270)
        sh = sac_test_seismograms((:y,), S)
        @test basename.(write_sac(sh, dir; source=ForceSource(src, 0.0, -5.0), rotate=:zrt)) == ["swpc.sh.S.Vt.sac"]
        _, vt, ht = sac_trace(dir, "swpc.sh.S.Vt.sac")
        @test isapprox(vt, -sgn .* sh.v[:, 1, 1] .* 1e9; rtol=1e-6) && ht.cmpaz ≈ (sgn > 0 ? 180 : 0)
    end
    # channel names, the reference time, further headers
    dir = mktempdir()
    files = write_sac(r, dir; source=ForceSource(-10.0, 0.0, -5.0), rotate=:zrt, channels="BH", quantities=(:u,),
                      reftime=DateTime(2020, 1, 2, 3, 4, 5), headers=(; knetwk="XX", a=12.3))
    @test basename.(files) == ["swpc.3d.S.BHR.sac", "swpc.3d.S.BHT.sac", "swpc.3d.S.BHZ.sac"]
    _, ur, h = sac_trace(dir, "swpc.3d.S.BHR.sac")
    @test isapprox(ur, 2 .* x; rtol=1e-6) && h.idep == 6 && h.knetwk == "XX" && h.a ≈ 12.3 && h.reftime == DateTime(2020, 1, 2, 3, 4, 5)
    @test basename.(write_sac(r, dir; channels="HH")) == ["swpc.3d.S.HHE.sac", "swpc.3d.S.HHN.sac", "swpc.3d.S.HHZ.sac"]
    @test sac_trace(dir, "swpc.3d.S.HHN.sac")[3].cmpaz == 0 && sac_trace(dir, "swpc.3d.S.HHE.sac")[3].cmpaz == 90
    @test_throws ErrorException write_sac(r, dir; rotate=:zrt)                                       # no source
    @test_throws ErrorException write_sac(r, dir; channels="BH", quantities=(:v, :u))
    @test_throws ErrorException write_sac(r, dir; source=ForceSource(0.0, 0.0, -5.0), rotate=:zrt)  # at the epicentre
    @test_throws ErrorException write_sac(r, dir; source=ForceSource(1.0, 0.0, -5.0), gcarc=30.0)
    @test_throws ErrorException write_sac(r, dir; source=PlaneWave(:p; depth=1, length=1))
end

@testset "SAC geography" begin
    proj = ProjectionPoint(Lon=36.0, Lat=40.0)                                    # UTM zone 37: central meridian 39°E
    st = [Station("A", 36.5, 40.2, 0.0, proj), Station("B", 35.6, 39.7, -0.5, proj)]
    r = sac_test_seismograms((:x, :y, :z), st)
    w = TeleseismicWave(:p; angle=20.0, box=(-50.0, 50.0, -50.0, 50.0, -30.0), backazimuth=60.0, trise=1.0)
    m = CartData(xyz_grid(-60:20:60, -60:20:60, -40:10:0)..., (; vp=fill(6.0, 7, 7, 5), vs=fill(3.5, 7, 7, 5)))
    m.fields.vp[:, :, 1] .= 8.0
    @test ray_parameter(w, m) ≈ sind(20) / 8
    dir = mktempdir()
    write_sac(r, dir; source=w, proj, gcarc=50.0, model=m, rotate=:zrt, channels="BH")
    for (s, lon, lat) in ((st[1], 36.5, 40.2), (st[2], 35.6, 39.7))
        γ = SeismicWavePC.convergence(s.x, s.y, proj)
        @test γ ≈ (lon - 39) * sind(lat) rtol = 0.05                              # the meridian convergence of UTM
        _, _, h = sac_trace(dir, "swpc.3d.$(s.name).BHR.sac")
        @test isapprox(h.stlo, lon; atol=1e-4) && isapprox(h.stla, lat; atol=1e-4) && h.stdp ≈ -1e3s.z
        @test isapprox(h.baz, mod(60 + γ, 360); atol=1e-4) && isapprox(h.cmpaz, mod(240 + γ, 360); atol=1e-4)
        @test SeismicWavePC.sphere_azimuth(h.stla, h.stlo, h.evla, h.evlo) ≈ h.baz atol = 1e-3
        arc = acosd(sind(h.stla) * sind(h.evla) + cosd(h.stla) * cosd(h.evla) * cosd(h.evlo - h.stlo))
        @test isapprox(arc, 50; atol=1e-3) && h.gcarc == 50 && h.dist ≈ 50 * 111.195 && h.evdp == 0
        @test h.az ≈ SeismicWavePC.sphere_azimuth(h.evla, h.evlo, h.stla, h.stlo) && h.user0 ≈ sind(20) / 8 && h.user1 == 20 && h.kuser0 == "P"
    end
    src = ForceSource(36.2, 40.1, -10.0, proj; fz=1.0)
    write_sac(r, dir; source=src, proj, title="pt")
    _, _, h = sac_trace(dir, "pt.3d.A.Vz.sac")
    @test isapprox(h.evlo, 36.2; atol=1e-4) && isapprox(h.evla, 40.1; atol=1e-4) && isapprox(h.evdp, 10; rtol=1e-3)
    @test h.baz ≈ SeismicWavePC.sphere_azimuth(40.2, 36.5, 40.1, 36.2) atol = 0.3
    aniso = CartData(m.x.val, m.y.val, m.z.val, merge(m.fields, (; epsilon=fill(0.1, 7, 7, 5))))
    @test_throws ErrorException ray_parameter(w, aniso)
end

@testset "SAC teleseismic" begin
    # P and SH waves in a 2D half-space: the headers, the free-surface ratio R/Z = tan(ī), ī = 2 asin(β p), and the sign of T
    α, β, dx = 6.0, 6.0 / sqrt(3), 0.1
    x = range(dx / 2, step=dx, length=160); z = range(-8 + dx / 2, step=dx, length=82)
    X, Y, Z = xyz_grid(x, 0, z); air = Z .> 0
    hs = CartData(X, Y, Z, (; rho=ifelse.(air, 1.0, 2700.0), vp=ifelse.(air, 0.0, α), vs=ifelse.(air, 0.0, β)))
    st = [Station("S", 8.0, 0.0, 0.0; surface=true)]
    w = TeleseismicWave(:p; angle=30.0, box=(4.0, 12.0, -5.0), trise=1.0, t0=0.3)
    r = simulate(hs; dt=0.005, nt=500, sources=w, stations=st, verbose=false)
    dir = mktempdir()
    write_sac(r, dir; source=w, model=hs, rotate=:zrt, gcarc=40.0, channels="BH")
    _, R, h = sac_trace(dir, "swpc.psv.S.BHR.sac")
    _, Zc, _ = sac_trace(dir, "swpc.psv.S.BHZ.sac")
    @test h.baz == 270 && h.cmpaz == 90 && h.user0 ≈ sind(30) / α && h.user1 == 30 && h.kuser0 == "P" && h.gcarc == 40
    @test maximum(abs, R) / maximum(abs, Zc) ≈ tan(2asin(β * sind(30) / α)) rtol = 1e-2
    @test R[argmax(abs.(R))] > 0                                     # radial: away from the source
    wsh = TeleseismicWave(:sh; angle=20.0, box=(4.0, 12.0, -5.0), trise=1.0, t0=0.3)
    rsh = simulate(hs; wave=:sh, dt=0.005, nt=500, sources=wsh, stations=st, verbose=false)
    write_sac(rsh, dir; source=wsh, model=hs, rotate=:zrt)
    _, T, h = sac_trace(dir, "swpc.sh.S.Vt.sac")
    @test T[argmax(abs.(T))] < 0 && h.user0 ≈ sind(20) / β && h.kuser0 == "SH"   # (SH: 90° counterclockwise, T: clockwise)
end

@testset "read_seismograms" begin
    near(a, b) = maximum(abs, a .- b) <= 1e-6 * maximum(abs, b)
    S = [Station("S1", 0.0, 0.0, 0.0), Station("S2", 3.0, -4.0, -0.2)]
    r = sac_test_seismograms((:x, :y, :z), S)
    src = ForceSource(-10.0, 5.0, -5.0)
    for kw in ((; rotate=:zrt, quantities=(:v, :u)), (; channels="BH"), (; rotate=:zrt, channels="HH"))   # (displacements: left out)
        dir = mktempdir()
        write_sac(r, dir; source=src, kw...)
        obs = read_seismograms(dir; stations=S)
        @test near(obs.v, r.v) && obs.components == (:x, :y, :z) && obs.t ≈ r.t && all(isnan, obs.u) && size(obs.stress, 2) == 0
    end
    # 2D
    for (comps, rot) in (((:x, :z), :zrt), ((:y,), :zrt), ((:x, :z), :none))
        dir = mktempdir()
        r2 = sac_test_seismograms(comps, S)
        write_sac(r2, dir; source=src, rotate=rot)
        @test near(read_seismograms(dir; stations=S, components=comps).v, r2.v)
    end
    # geographic: stations from stla, stlo; true azimuths
    proj = ProjectionPoint(Lon=36.0, Lat=40.0)
    G = [Station("A", 36.5, 40.2, 0.0, proj), Station("B", 35.6, 39.7, -0.5, proj)]
    rg = sac_test_seismograms((:x, :y, :z), G)
    dir = mktempdir()
    files = write_sac(rg, dir; source=TeleseismicWave(:p; angle=20.0, box=(-50.0, 50.0, -50.0, 50.0, -30.0), backazimuth=60.0, trise=1.0),
                      proj, rotate=:zrt, channels="BH")
    obs = read_seismograms(files; proj)
    @test near(obs.v, rg.v) && [s.name for s in obs.stations] == ["A", "B"]
    @test all(isapprox(a.x, b.x; atol=1e-3) && isapprox(a.y, b.y; atol=1e-3) && isapprox(a.z, b.z; atol=1e-3) for (a, b) in zip(obs.stations, G))
    @test obs.stations[1].surface && !obs.stations[2].surface
    # resampling to finer times (band-limited pulses), the reference time
    pulse(t) = exp(-((t - 0.5) / 0.08)^2)
    rp = Seismograms(collect(0.0:0.01:0.99), repeat(pulse.(0.0:0.01:0.99), 1, 3, 2), zeros(100, 3, 2), zeros(100, 6, 2),
                     zeros(100, 6, 2), S, (:x, :y, :z), (:xx, :yy, :zz, :yz, :xz, :xy), nothing)
    dir = mktempdir()
    write_sac(rp, dir; channels="BH", reftime=DateTime(2020, 1, 1, 0, 0, 1))
    tf = 0.1:0.005:0.9
    obs = read_seismograms(dir; stations=S, t=tf, unit=1e-9)
    @test maximum(abs, obs.v[:, 3, 2] .- pulse.(tf)) < 1e-3
    obs = read_seismograms(dir; stations=S, t=tf, reftime=DateTime(2020, 1, 1, 0, 0, 0, 900))      # (files start at 0.1 s)
    @test maximum(abs, obs.v[:, 1, 1] .- pulse.(tf .- 0.1)) < 1e-3
    @test_throws ErrorException read_seismograms(dir)                                      # no stations, no proj
    @test_throws ErrorException read_seismograms(filter(f -> endswith(f, "Z.sac"), readdir(dir; join=true)); stations=S)
    # as the observed data of misfit_gradient
    m = test_model(:psv)
    kw = (; dt=DT, nt=60, sources=test_source(), T=Float64)
    rs = simulate(m; kw..., stations=test_stations(:psv), verbose=false)
    dir = mktempdir()
    write_sac(rs, dir; source=test_source(), rotate=:zrt)
    obs = read_seismograms(dir; stations=rs.stations, components=(:x, :z))
    @test near(obs.v, rs.v)
    J, g = misfit_gradient(m, obs; kw...)
    @test J <= 1e-10 * sum(abs2, rs.v)
end

@testset "layered models (OpenSWPC lhm, lgm, grd)" begin
    dir = mktempdir()
    file = joinpath(dir, "layers.dat")
    write(file, "# depth rho vp vs qp qs\n 1.0  2.0 4.0 2.0 100 50\n\n 3.0  3.0 6.0 3.5 400 200\n")
    x, z = range(-2, 2, length=5), range(-5, 1, length=13)            # z = -5, -4.5, …, 1 (up)
    m = read_lhm(file, x, 0.0, z)
    at(m, f, depth) = m.fields[f][1, 1, findfirst(≈(-depth), z)]
    @test size(m) == (5, 1, 13)
    @test at(m, :vp, -1.0) == 0 && at(m, :rho, -1.0) == 1.0           # air above sea level
    @test at(m, :vp, 0.5) == 1.5 && at(m, :vs, 0.5) == 0 && at(m, :rho, 0.5) == 1000   # sea water above the first layer
    @test at(m, :vp, 1.0) == 4.0 && at(m, :Qs, 2.5) == 50 && at(m, :vs, 3.0) == 3.5 && at(m, :rho, 5.0) == 3000
    @test at(read_lhm(file, x, 0.0, z; vcut=2.5), :vs, 1.5) == 3.5               # the first layer is slower than vcut
    @test at(read_lhm(file, x, 0.0, z; munk=true), :vp, 0.5) ≈ 1.5 * (1 + 0.00737 * (2(500 - 1300) / 1300 - 1 + exp(-2(500 - 1300) / 1300)))
    deep = read_lhm(file, x, 0.0, range(-1000, 0, length=11); earth_flattening=true)
    zs = SeismicWavePC.R_EARTH * (1 - exp(-1000 / SeismicWavePC.R_EARTH))       # spherical depth of the flat depth 1000 km
    @test deep.fields.vp[1, 1, 1] ≈ 6.0 * exp(1000 / SeismicWavePC.R_EARTH) && flatten_depth(zs) ≈ 1000
    flat = flatten_earth(read_lhm(file, x, 0.0, range(-1000, 0, length=1001)))
    @test flat.fields.vp[1, 1, 1] ≈ 6.0 * exp(1000 / SeismicWavePC.R_EARTH) && flat.fields.rho[1, 1, 1] == 3000
    g = read_lgm(file, x, 0.0, z)
    @test at(g, :vp, 2.0) ≈ 5.0 && at(g, :rho, 2.5) ≈ 2750 && at(g, :vp, 5.0) == 6.0   # linear between the layer tops
    src = DoubleCoupleSource(0.0, 0, -4; Mw=1, strike=0, dip=45, rake=0)
    @test simulate(m; dt=0.02, nt=10, sources=src, na=2, verbose=false) isa Seismograms
    @test_throws ErrorException simulate(m; dt=0.02, nt=10, sources=src, verbose=false)     # smaller than the absorber

    # grd: two boundaries on a longitude-latitude grid [m depth]: flat at 1 km, dipping from 2 to 4 km eastwards
    proj = ProjectionPoint(Lon=140.0, Lat=36.0)
    lon, lat = 139.9:0.01:140.1, 35.9:0.01:36.1
    for (name, d) in (("b1.nc", [1000.0 for _ in lon, _ in lat]), ("b2.nc", [2000 + 2000 * (l - 139.9) / 0.2 for l in lon, _ in lat]))
        NCDataset(joinpath(dir, name), "c") do ds
            defVar(ds, "lon", collect(lon), ("lon",)); defVar(ds, "lat", collect(lat), ("lat",)); defVar(ds, "z", d, ("lon", "lat"))
        end
    end
    write(joinpath(dir, "grd.lst"), "b1.nc 2.0 4.0 2.0 100 50 0\nb2.nc 3.0 6.0 3.5 400 200 1\n")
    G = read_grd(joinpath(dir, "grd.lst"), range(-5, 5, length=11), range(-5, 5, length=11), z, proj)
    col(f, i) = G.fields[f][i, 6, :]
    @test col(:vp, 6)[findfirst(≈(-0.5), z)] == 1.5 && col(:vp, 6)[findfirst(≈(-1.5), z)] == 4.0   # water, layer 1
    @test col(:vp, 6)[findfirst(≈(-3.5), z)] == 6.0 && col(:vp, 6)[findfirst(≈(-2.5), z)] == 4.0   # boundary at 3 km in the centre
    @test count(==(6.0), col(:vp, 1)) > count(==(6.0), col(:vp, 11))                              # deeper towards the east
end

@testset "netCDF snapshots (OpenSWPC format)" begin
    dir = mktempdir()
    m = test_model(:p3d)
    x, y, z = m.x.val[30, 1, 1], m.y.val[1, 31, 1], m.z.val[1, 1, 40]           # a cell centre on the xz plane y = y
    st = [Station("P", x, y, z), Station("S", x, y, 0.0; surface=true)]
    every = 50
    r = simulate(m; dt=DT, nt=151, sources=test_source(), stations=st, snapshot_every=every, snapshot_dir=dir, verbose=false,
                 snapshots=Snapshots(xy=-1.0, xz=y, yz=0.0, fs=true, ob=true, quantities=(:v, :u, :ps)))
    @test length(readdir(dir)) == 15 && isfile(joinpath(dir, "swpc.3d.fs.v.nc"))
    NCDataset(joinpath(dir, "swpc.3d.xz.v.nc")) do ds
        @test size(ds["Vz"]) == (80, 60, 4) && ds["t"][:] ≈ (0:3) .* every * DT
        k = findfirst(≈(-z), ds["z"][:])                                       # z is the depth
        for n in 1:4
            @test ds["Vx"][30, k, n] ≈ r.v[(n-1)*every+1, 1, 1] rtol = 1e-5 atol = 1e-12
            @test ds["Vz"][30, k, n] ≈ r.v[(n-1)*every+1, 3, 1] rtol = 1e-5 atol = 1e-12
        end
    end
    NCDataset(joinpath(dir, "swpc.3d.xz.u.nc")) do ds
        k = findfirst(≈(-z), ds["z"][:])
        @test ds["Uz"][30, k, 4] ≈ r.u[3every+1, 3, 1] rtol = 1e-4
    end
    NCDataset(joinpath(dir, "swpc.3d.fs.v.nc")) do ds
        @test ds["Vz"][30, 31, 3] ≈ r.v[2every+1, 3, 2] rtol = 1e-5 atol = 1e-12          # free surface = surface station
        @test all(ds["max-A"][:, :] .>= ds["max-V"][:, :] .* (1 - 1e-6)) && maximum(ds["max-A"][:, :]) > 0
    end
    simulate(test_model(:psv); dt=DT, nt=11, sources=test_source(), snapshot_every=10, snapshot_dir=dir, verbose=false,
             snapshots=Snapshots(xz=true, quantities=(:v, :ps)))
    NCDataset(joinpath(dir, "swpc.psv.xz.ps.nc")) do ds
        @test haskey(ds, "divergence") && haskey(ds, "rotation") && size(ds["rotation"]) == (200, 100, 2)
    end
    @test_throws ErrorException simulate(test_model(:sh); dt=DT, nt=11, sources=test_source(), wave=:sh, verbose=false,
                                         snapshot_every=10, snapshot_dir=dir, snapshots=Snapshots(xz=true, quantities=(:ps,)))
    @test_throws ErrorException Snapshots(xy=0.0, quantities=(:energy,))
end

@testset "random medium file (OpenSWPC gen_rmed)" begin
    file = joinpath(mktempdir(), "rmed.nc")
    A = reshape(Float32.(1:24), 2, 3, 4)                                  # x, y, z (z = depth, index 1 at the top)
    NCDataset(file, "c") do ds
        defDim(ds, "x", 2); defDim(ds, "y", 3); defDim(ds, "z", 4)
        defVar(ds, "x", Float32[0, 1], ("x",)); defVar(ds, "y", Float32[0, 1, 2], ("y",)); defVar(ds, "z", Float32[0, 1, 2, 3], ("z",))
        defVar(ds, "random media", A, ("x", "y", "z"))
    end
    xi = read_random_medium(file)
    @test size(xi) == (2, 3, 4) && xi[:, :, end] == A[:, :, 1]                # top of the file = top of the model
end
