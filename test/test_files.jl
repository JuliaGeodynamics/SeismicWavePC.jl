using NCDatasets
using Dates: DateTime, Millisecond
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
    @test h.dist ≈ 1.5 - s.x && h.baz == 270 && h.az == 90 && h.evdp ≈ -s.z            # (2D: in the x-z plane)
    @test h.stel == 0 && h.stdp ≈ 300                                                   # (stel - stdp = 1000 z)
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
                     cmpinc=0, user0=0.06, idep=7, stla=-2.76, stlo=35.91, knetwk="XX", reftime=DateTime(2024, 3, 5, 7, 8, 9, 250),
                     stel=1500, stdp=100, evla=10.5, evlo=-20.25, evdp=33, dist=1234.5, az=12.5, gcarc=11.25, user1=20, kuser0="P")
    b = read(file)
    @test length(b) == 632 + 4 * 50
    f32(word) = ltoh(reinterpret(Float32, b[4word-3:4word])[1])
    i32(word) = ltoh(reinterpret(Int32, b[280+4word-3:280+4word])[1])
    # the words of the SAC format (1-based): delta 1, b 6, e 7, stla 32, stlo 33, stel 34, stdp 35, evla 36, evlo 37, evdp 39,
    # user0 41, user1 42, dist 51, az 52, baz 53, gcarc 54, cmpaz 58, cmpinc 59
    @test f32(1) ≈ 0.01 && f32(6) == 0 && f32(7) == 0.49f0 && f32(32) == -2.76f0 && f32(33) == 35.91f0 && f32(34) == 1500 && f32(35) == 100
    @test f32(36) == 10.5 && f32(37) == -20.25 && f32(39) == 33 && f32(41) == 0.06f0 && f32(42) == 20 && f32(51) == 1234.5
    @test f32(52) == 12.5 && f32(53) == 123.5 && f32(54) == 11.25 && f32(58) == 0 && f32(59) == 0 && f32(9) == -12345     # (a undefined)
    @test (i32(1), i32(2), i32(3), i32(4), i32(5), i32(6)) == (2024, 65, 7, 8, 9, 250)                    # nzyear … nzmsec
    @test i32(36) == 1 && i32(37) == 1 && i32(38) == 1 && i32(39) == 0                          # leven, lpspol, lovrok, lcalda
    @test i32(31) == -12345 && i32(34) == -12345                                                # (unused)
    @test i32(7) == 6 && i32(10) == 50 && i32(16) == 1 && i32(17) == 7 && i32(18) == 9          # nvhdr, npts, iftype, idep, iztype
    @test String(b[441:448]) == "ST01    " && String(b[449:464]) == "event-name-16chr" && String(b[601:608]) == "BHZ     "
    @test String(b[577:584]) == "P       " && String(b[609:616]) == "XX      " && String(b[465:472]) == "-12345  "   # kuser0, knetwk, khole
    tr, v, h = read_sac(file)
    @test tr ≈ t && v == Float32.(y) && tr isa AbstractVector{Float64} && h.delta == 0.01f0 && h.npts == 50
    @test h.kstnm == "ST01" && h.kevnm == "event-name-16chr" && h.kcmpnm == "BHZ" && h.knetwk == "XX" && h.baz == 123.5f0
    @test h.stla ≈ -2.76 && h.stlo ≈ 35.91 && h.user0 ≈ 0.06 && h.cmpinc == 0 && h.idep == 7
    @test h.leven === true && h.lcalda === false && h.reftime == DateTime(2024, 3, 5, 7, 8, 9, 250) && h.nzjday == 65
    @test h.evla == 10.5f0 && h.stel == 1500 && h.a === nothing && h.khole === nothing && h.norid === nothing && h.user2 === nothing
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
    # files of other writers: NUL-padded strings (cut at the first NUL), any bytes, header version 7 (with its footer)
    patch(word, x) = (c = copy(b); c[280+4word-3:280+4word] .= reinterpret(UInt8, [htol(Int32(x))]); c)
    c = copy(b); c[445:448] .= 0x00; c[465:472] .= 0x00; c[604:608] .= [0x00, 0x41, 0x00, 0x00, 0x00]
    c[473:480] .= [0x53, 0xc3, 0xa9, 0x20, 0x20, 0x20, 0x20, 0xc3]; c[481] = 0xa9    # (a 2-byte character across two fields)
    write(joinpath(dir, "nul.sac"), c)
    hn = read_sac(joinpath(dir, "nul.sac"))[3]
    @test hn.kstnm == "ST01" && hn.kcmpnm == "BHZ" && hn.khole === nothing && hn.ko isa String
    write(joinpath(dir, "v7.sac"), [patch(7, 7); reinterpret(UInt8, zeros(Float64, 22))])
    t7, v7, h7 = read_sac(joinpath(dir, "v7.sac"))
    @test h7.nvhdr == 7 && v7 == v && t7 == tr
    for (word, x, msg) in ((36, 0, "leven"), (16, 2, "iftype"))                      # (not an evenly sampled time series)
        write(joinpath(dir, "x.sac"), patch(word, x))
        @test_throws msg read_sac(joinpath(dir, "x.sac"))
    end
    c = copy(b); c[21:24] .= reinterpret(UInt8, [htol(-12345.0f0)])
    write(joinpath(dir, "x.sac"), c)
    @test_throws "begin time" read_sac(joinpath(dir, "x.sac"))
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
    for (baz, src, R, T) in ((270, (-10.0, 0.0), x, -y), (180, (0.0, -10.0), y, x), (90, (10.0, 0.0), -x, y),
                             (60, (8.660254037844386, 5.0), -0.8660254037844386 .* x .- 0.5 .* y, -0.5 .* x .+ 0.8660254037844386 .* y))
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
        @test hr.baz ≈ mod(hr.cmpaz + 180, 360) && hr.az ≈ mod(hr.baz + 180, 360) && hr.dist ≈ 10   # (2D: y of the source ignored)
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
    @test length(write_sac(r, dir; channels="HH", quantities=[:v])) == 3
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
        @test isapprox(h.stlo, lon; atol=1e-4) && isapprox(h.stla, lat; atol=1e-4) && h.stdp ≈ -1e3s.z && h.stel - h.stdp ≈ 1e3s.z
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
    # southern hemisphere, the event across the date line
    projS = ProjectionPoint(Lon=179.5, Lat=-20.0)                                 # UTM zone 60: central meridian 177°E
    F = [Station("F", 179.8, -20.3, 0.0, projS; surface=true)]
    γ = SeismicWavePC.convergence(F[1].x, F[1].y, projS)
    @test γ < 0 && isapprox(γ, atand(tand(179.8 - 177) * sind(-20.3)); rtol=0.01)
    wS = TeleseismicWave(:p; angle=20.0, box=(-50.0, 50.0, -50.0, 50.0, -30.0), backazimuth=80.0, trise=1.0)
    @test_logs (:warn, r"left undefined") write_sac(sac_test_seismograms((:x, :y, :z), F), dir; title="fiji", source=wS, proj=projS, gcarc=30.0, rotate=:zrt)
    _, _, h = sac_trace(dir, "fiji.3d.F.Vr.sac")
    @test isapprox(h.stlo, 179.8; atol=1e-4) && isapprox(h.stla, -20.3; atol=1e-4) && h.baz ≈ 80 + γ && -180 <= h.evlo < -150
    @test SeismicWavePC.sphere_azimuth(h.stla, h.stlo, h.evla, h.evlo) ≈ h.baz atol = 1e-3
    @test acosd(sind(h.stla) * sind(h.evla) + cosd(h.stla) * cosd(h.evla) * cosd(h.evlo - h.stlo)) ≈ 30 atol = 1e-3
    @test h.stel === nothing && h.stdp == 0                                       # (a surface station, no model: no elevation)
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
    @test h.stel ≈ -50 && h.stdp == 0                                # (the top solid cell: its centre at z = -0.05 km)
    @test h.baz == 270 && h.cmpaz == 90 && h.user0 ≈ sind(30) / α && h.user1 == 30 && h.kuser0 == "P" && h.gcarc == 40
    @test maximum(abs, R) / maximum(abs, Zc) ≈ tan(2asin(β * sind(30) / α)) rtol = 1e-2
    @test R[argmax(abs.(R))] > 0                                     # radial: away from the source
    wsh = TeleseismicWave(:sh; angle=20.0, box=(4.0, 12.0, -5.0), trise=1.0, t0=0.3)
    rsh = simulate(hs; wave=:sh, dt=0.005, nt=500, sources=wsh, stations=st, verbose=false)
    write_sac(rsh, dir; source=wsh, model=hs, rotate=:zrt)
    _, T, h = sac_trace(dir, "swpc.sh.S.Vt.sac")
    @test T[argmax(abs.(T))] < 0 && h.user0 ≈ sind(20) / β && h.kuser0 == "SH"   # (SH: 90° counterclockwise, T: clockwise)
end

@testset "SAC elevation of surface stations" begin
    S = SeismicWavePC
    elevation(r, name; kw...) = (dir = mktempdir(); write_sac(r, dir; kw...); h = sac_trace(dir, "swpc.$(length(r.components) == 3 ? "3d" : "psv").$name.Vz.sac")[3]; (h.stel, h.stdp))
    twin(s, h) = Station(s.name * "b", s.x, s.y, h)              # a buried station at the height of a surface station
    # grid of cells with air: the surface steps down from z = -0.05 (x > 1) to -0.25 km (x ≤ 1); the station sits at the
    # centre of the top solid cell of the solver's column (nodes at multiples of 0.05 km). x = 1.6 lies in the side
    # absorbing layer (na = 20 cells), which continues the column at x = 0.975 (low): with na = 5 it is high.
    m = test_model(:p3d)
    st = [Station("hi", 1.6, 0.3, 0.0; surface=true), Station("lo", -1.0, -0.4, 7.0; surface=true), Station("b", 0.5, 0.0, -0.8),
          Station("mid", 0.5, 0.1, 0.0; surface=true)]
    r = sac_test_seismograms((:x, :y, :z), st)
    @test all(isapprox.(elevation(r, "hi"; model=m), (-250, 0); atol=1e-3)) && all(isapprox.(elevation(r, "lo"; model=m), (-250, 0); atol=1e-3))
    @test all(isapprox.(elevation(r, "hi"; model=m, na=5), (-50, 0); atol=1e-3))
    @test all(elevation(r, "b"; model=m) .≈ (0, 800))                                         # (buried: as before)
    st1 = (@test_logs (:warn, r"surface \(hi, lo, mid\) is left undefined") elevation(r, "hi"))
    @test st1 == (nothing, 0)                                                                  # (no model: undefined, not 0)
    @test (@test_logs elevation(r, "hi"; headers=(; stel=123.0))) == (123, 0)                  # (given by hand: no warning)
    dm = DistributedModel(m.x.val[:, 1, 1], m.y.val[1, :, 1], m.z.val[1, 1, :]; attenuation=false) do ix, iy
        (; rho=m.fields.rho[ix, iy, :], vp=m.fields.vp[ix, iy, :], vs=m.fields.vs[ix, iy, :])
    end
    hs = S.surface_heights(dm, st)
    @test hs == S.surface_heights(m, st) && hs[1] ≈ -0.25 && hs[2] ≈ -0.25 && hs[3] === nothing && hs[4] ≈ -0.25
    # a flat model without air: the top cell (z = 0), as before
    flat = CartData(xyz_grid(-2:0.1:2, -2:0.1:2, -2:0.1:0)..., (; vp=fill(5.0, 41, 41, 21), vs=fill(3.0, 41, 41, 21)))
    @test elevation(r, "mid"; model=flat) == (0, 0)
    # 3D: the solver records the surface stations where buried stations at their heights record (the same cell); one at a
    # cell face at the step (x = 1.0: the solver's cell_index decides, here by rounding the one west of it; thinner absorbing
    # layers, to reach it)
    s3 = [Station("F", 1.0, 0.1, 0.0; surface=true), Station("L", -0.8, -0.3, 0.0; surface=true)]
    h3 = S.surface_heights(m, s3; na=10)
    @test any(≈(h3[1]), (-0.05, -0.25)) && h3[2] ≈ -0.25
    r3 = simulate(m; dt=DT, nt=300, na=10, sources=test_source(), stations=[s3; twin.(s3, h3)], verbose=false)
    @test r3.v[:, :, 1:2] == r3.v[:, :, 3:4] && all(n -> maximum(abs, r3.v[:, :, n]) > 0, 1:2)
    # 2D, with a cave (air at -0.5 to -0.4 km below x = -2): the solver takes the lowest air above material (its kfs)
    m2 = test_model(:psv; step=true)
    X2, Z2 = m2.x.val, m2.z.val
    void = (abs.(X2 .+ 2) .< 0.06) .& (-0.53 .< Z2 .< -0.37)
    m2 = CartData(X2, m2.y.val, Z2, merge(m2.fields, (; vp=ifelse.(void, 0.0, m2.fields.vp), vs=ifelse.(void, 0.0, m2.fields.vs))))
    s2 = [Station("S", 2.0, 0.0, 0.0; surface=true), Station("L", -1.0, 0.0, 0.0; surface=true), Station("F", 1.0, 0.0, 0.0; surface=true),
          Station("C", -2.0, 0.0, 0.0; surface=true)]
    h2 = S.surface_heights(m2, s2)
    @test h2 ≈ [-0.05, -0.25, -0.05, -0.55]
    rs = simulate(m2; dt=DT, nt=400, sources=test_source(), stations=[s2; twin.(s2, h2)], verbose=false)
    @test rs.v[:, :, 1:4] == rs.v[:, :, 5:8] && all(n -> maximum(abs, rs.v[:, :, n]) > 0, 1:4)
    # derivatives = true at the step and in the cave column: the same with a DistributedModel
    dm2 = DistributedModel(m2.x.val[:, 1, 1], [0.0], m2.z.val[1, 1, :]) do ix, iy
        map(A -> A[ix, iy, :], m2.fields)
    end
    kw = (; dt=DT, nt=250, sources=test_source(), stations=s2[3:4], verbose=false, derivatives=true)
    d1, d2 = simulate(m2; kw...), simulate(dm2; kw...)
    @test d1.div == d2.div && all(n -> maximum(abs, d1.div[:, n]) > 0, 1:2)
    # a column of air only: no surface, stel undefined (with a warning)
    vpa, vsa = copy(m2.fields.vp), copy(m2.fields.vs)
    vpa[50, 1, :] .= 0; vsa[50, 1, :] .= 0
    air = CartData(X2, m2.y.val, Z2, merge(m2.fields, (; vp=vpa, vs=vsa)))
    ra = sac_test_seismograms((:x, :z), [Station("A", X2[50, 1, 1], 0.0, 0.0; surface=true)])
    @test (@test_logs (:warn, r"no surface in the model") elevation(ra, "A"; model=air)) == (nothing, 0)
    # a point source with the model; the Seismic Unix receiver elevation (gelev, cm); a reciprocal Green's function
    r2 = sac_test_seismograms((:x, :z), s2)
    @test all(isapprox.(elevation(r2, "C"; model=m2, source=ForceSource(0.0, 0.0, -1.0)), (-550, 0); atol=1e-3))
    file = first(write_su(r2, mktempdir(); model=m2))
    gelev = [ltoh(reinterpret(Int32, read(file)[(n-1)*(240+400)+41:(n-1)*(240+400)+44])[1]) for n in 1:4]
    @test gelev == round.(Int32, 1e5 .* h2)
    @test_logs (:warn, r"gelev is their z") write_su(r2, mktempdir())
    g = reciprocal_green(m2, (0.0, 0.0, -1.0), [Station("p", -1.0, 0.0, 0.0; surface=true), Station("q", 1.5, 0.0, -1.0)]; dt=DT, nt=20,
                         verbose=false)
    hg = [read_sac(f)[3] for f in write_sac(g, mktempdir(); model=m2)[[1, end]]]
    @test hg[1].stel ≈ -250 && hg[1].stdp == 0 && hg[2].stel == 0 && hg[2].stdp ≈ 1000
    # curvilinear grids: the top row of nodes where the solver records: with its 6-point Lagrange weights on the collocated
    # SBP grid, linearly on the staggered one (exact); also the topography to 0.01 m
    topo2(x) = 1.2 * exp(-x^2 / 12)
    c2 = curvilinear_test_model(2)
    sc = [Station("a", 3.1, 0.0, 0.0; surface=true), Station("e", -6.37, 0.0, 5.0; surface=true), Station("d", -2.0, 0.0, -7.0)]
    rc = sac_test_seismograms((:x, :z), sc)
    for s in sc[1:2]
        stel, stdp = elevation(rc, s.name; model=c2)
        @test isapprox(stel, 1e3 * topo2(s.x); atol=0.01) && stdp == 0
    end
    @test all(elevation(rc, "d"; model=c2) .≈ (0, 7000))
    rel(a, b) = maximum(abs, a .- b) / maximum(abs, b)
    hc = S.surface_heights(c2, sc[1:2])
    src2 = curvilinear_test_source(2)
    rcol = simulate(c2; tmax=1.5, sources=src2, stations=[sc[1:2]; twin.(sc[1:2], hc)], verbose=false, T=Float64)
    @test all(n -> rel(rcol.v[:, :, n+2], rcol.v[:, :, n]) < 1e-6, 1:2)
    moho(x) = -4.0 + 0.6 * sin(2π * x / 10)
    ms = curvilinear_mesh(range(-10, 10, length=81), [topo2, moho]; dz=0.25, bottom=-14, sbp=:staggered)
    low = ms.z.val .< moho.(ms.x.val)
    ms = addfield(ms, (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2)))
    hst = S.surface_heights(ms, sc[1:2])
    rst = simulate(ms; grid=:curvilinear, sbp=:staggered, tmax=1.5, sources=src2, stations=[sc[1:2]; twin.(sc[1:2], hst)], verbose=false, T=Float64)
    @test rst.v[:, :, 1:2] == rst.v[:, :, 3:4] && all(n -> maximum(abs, rst.v[:, :, n]) > 0, 1:2)
    topo3(x, y) = exp(-(x^2 + (y - 1)^2) / 18)
    c3 = curvilinear_test_model(3)
    s3c = [Station("a", 3.0, 2.0, 0.0; surface=true), Station("f", -1.3, 4.4, 0.0; surface=true), Station("g", 0.25, 1.25, 0.0; surface=true)]
    @test S.surface_heights(c3, s3c) ≈ [topo3(s.x, s.y) for s in s3c] atol = 1e-5
    # a curvilinear DistributedModel: the same heights; with a TeleseismicWave also its ray parameter
    dmc = DistributedModel(c2.x.val[:, 1, 1], [0.0], size(c2.z.val, 3); attenuation=false) do ix, iy
        CartData(c2.x.val[ix, iy, :], c2.y.val[ix, iy, :], c2.z.val[ix, iy, :], map(A -> A[ix, iy, :], c2.fields))
    end
    @test S.surface_heights(dmc, sc) == S.surface_heights(c2, sc)
    w = TeleseismicWave(:p; angle=20.0, box=(-8.0, 8.0, -12.0), backazimuth=270.0, t0=1.0, trise=2.0)
    dir = mktempdir()
    write_sac(rc, dir; source=w, model=dmc)
    h = sac_trace(dir, "swpc.psv.a.Vz.sac")[3]
    @test h.stel ≈ 1e3 * hc[1] && h.user0 ≈ ray_parameter(w, c2) ≈ sind(20) / 6.5
    # an anisotropic half-space: the ray parameter given by hand, stel still from the model
    av = addfield(c2, (; epsilon=fill(0.1, size(c2.z.val))))
    @test_throws "anisotropic" write_sac(rc, mktempdir(); source=w, model=av)
    write_sac(rc, dir; source=w, model=av, headers=(; user0=0.05), title="an")
    h = sac_trace(dir, "an.psv.a.Vz.sac")[3]
    @test h.user0 ≈ 0.05 && h.stel ≈ 1e3 * hc[1]
    # read back: a surface station keeps its elevation, as z; without a model at z = 0
    proj = ProjectionPoint(Lon=36.0, Lat=40.0)
    for (kw, z) in (((; model=c2), topo2(3.1)), ((;), 0.0))
        dir = mktempdir()
        Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            write_sac(rc, dir; proj, kw...)
        end
        obs = read_seismograms(dir; proj, components=(:x, :z))
        a = obs.stations[findfirst(s -> s.name == "a", obs.stations)]
        @test a.surface && isapprox(a.z, z; atol=2e-3)
    end
end

@testset "read_seismograms" begin
    near(a, b) = maximum(abs, a .- b) <= 1e-6 * maximum(abs, b)
    S = [Station("S1", 0.0, 0.0, 0.0), Station("S2", 3.0, -4.0, -0.2)]
    r = sac_test_seismograms((:x, :y, :z), S)
    src = ForceSource(-10.0, 5.0, -5.0)
    for kw in ((; rotate=:zrt, quantities=(:v, :u)), (; channels="BH"), (; rotate=:zrt, channels="HH"),
               (; quantities=(:v, :u, :stress, :strain)))                  # (displacements, stresses and strains: left out)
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
    @test_throws "the files have the stations (kstnm) S1, S2" read_seismograms(dir; stations=[Station("X", 0.0, 0.0, 0.0)])
    # read back at the times of the simulation: both end samples, also for a sample interval that is not a whole number of
    # µs (single-precision delta) and with a shift of the reference time
    for (dt, nt, shift) in ((0.05 / 7, 200, 0), (0.01, 1000, 300), (0.005, 3000, 700))
        tt = collect(dt .* (0:nt-1))
        y = cos.(2π .* 0.02 .* (0:nt-1))                                          # (50 samples per period)
        rr = Seismograms(tt, repeat(y, 1, 3, 1), zeros(nt, 3, 1), zeros(nt, 6, 1), zeros(nt, 6, 1), S[1:1], (:x, :y, :z),
                         (:xx, :yy, :zz, :yz, :xz, :xy), nothing)
        ref = DateTime(2020, 1, 1, 0, 0, 5)
        dir = mktempdir()
        @test_logs min_level = Base.CoreLogging.Error write_sac(rr, dir; reftime=ref)  # (dt = 0.05/7: a warning, µs)
        obs = read_seismograms(dir; stations=S[1:1], t=tt .+ shift / 1000, reftime=ref - Millisecond(shift))
        @test maximum(abs, obs.v[:, 3, 1] .- y) < 1e-4 && isapprox(obs.v[end, 3, 1], y[end]; rtol=1e-4)
    end
    # the resampler: near the Nyquist frequency, alias suppression, a constant record at its ends
    ts = 0.0:0.01:9.99
    y8 = sin.(2π .* 40 .* ts)                                                     # (0.8 of the Nyquist frequency)
    @test maximum(abs, SeismicWavePC.sinc_resample(ts, y8, 2.0:0.0013:8.0) .- sin.(2π .* 40 .* (2.0:0.0013:8.0))) < 1e-3
    @test SeismicWavePC.sinc_resample(ts, y8, ts) ≈ y8 atol = 1e-10               # (the samples themselves)
    tq = 2.0:0.04:8.0                                                             # (4x coarser: Nyquist frequency 12.5 Hz)
    @test maximum(abs, SeismicWavePC.sinc_resample(ts, sin.(2π .* 14 .* ts), tq)) < 1e-3          # (1.12 Nyquist: suppressed)
    @test maximum(abs, SeismicWavePC.sinc_resample(ts, sin.(2π .* 8 .* ts), tq) .- sin.(2π .* 8 .* tq)) < 1e-3   # (0.64: kept)
    @test SeismicWavePC.sinc_resample(ts, ones(1000), [0.0, 0.0013, 0.017, 9.97, 9.99]) ≈ ones(5)
    @test SeismicWavePC.sinc_resample(ts, ones(1000), 0.0:0.04:9.99) ≈ ones(250)
    @test SeismicWavePC.sinc_resample(ts, ones(1000), [-0.02, 10.01]) == [0, 0]
    # several sensors with one station name; two traces of one orientation
    dir = mktempdir()
    t1 = 0.0:0.01:0.99
    for (loc, a) in (("00", 1.0), ("10", 3.0)), (c, az, inc) in (("E", 90, 90), ("N", 0, 90), ("Z", 0, 0))
        write_sac(joinpath(dir, "XX.S1.$loc.BH$c.sac"), t1, fill(a, 100); kstnm="S1", khole=loc, knetwk="XX", kcmpnm="BH$c", cmpaz=az,
                  cmpinc=inc, idep=7)
    end
    @test_throws "XX.S1.00.BH, XX.S1.10.BH" read_seismograms(dir; stations=S[1:1])
    @test read_seismograms(dir; stations=S[1:1], unit=1.0, select=h -> h.khole == "10").v[1, :, 1] ≈ [3, 3, 3]
    write_sac(joinpath(dir, "XX.S1.10.BH1.sac"), t1, ones(100); kstnm="S1", khole="10", knetwk="XX", kcmpnm="BH1", cmpaz=90, cmpinc=90)
    @test_throws "the same orientation" read_seismograms(dir; stations=S[1:1], select=h -> h.khole == "10")
    # long station names (kstnm: 8 characters)
    L = [Station("STATION_01", 0.0, 0.0, 0.0), Station("STATION_02", 1.0, 0.0, 0.0)]
    @test_throws "equal in their first 8" write_sac(sac_test_seismograms((:x, :y, :z), L), mktempdir())
    L = [Station("LONGNAME_A", 0.0, 0.0, 0.0), Station("B", 1.0, 0.0, 0.0)]
    rl = sac_test_seismograms((:x, :y, :z), L)
    dir = mktempdir()
    @test_logs (:warn, r"cut to 8") write_sac(rl, dir)
    @test near(read_seismograms(dir; stations=L).v, rl.v)
    # OpenSWPC's files (m_wav.f90): x north (cmpaz 0), y east (cmpaz 90), z up but written with cmpinc 90
    dir = mktempdir()
    for (c, az, a) in (("Vx", 0, 1.0), ("Vy", 90, 2.0), ("Vz", 0, 3.0))
        write_sac(joinpath(dir, "swpc.3d.A.$c.sac"), t1, fill(a, 100); kstnm="A", kcmpnm=c, cmpaz=az, cmpinc=90, idep=7)
    end
    for (c, k) in (("Sxx", 1), ("Szz", 2), ("Exy", 3))                             # (stress and strain: no orientation)
        write_sac(joinpath(dir, "swpc.3d.A.$c.sac"), t1, fill(10.0k, 100); kstnm="A", kcmpnm=c, idep=5)
    end
    @test read_seismograms(dir; stations=[Station("A", 0.0, 0.0, 0.0)], unit=1.0).v[1, :, 1] ≈ [2, 1, 3]     # (E, N, up)
    # xazimuth: a 2D section along the azimuth 60°; foreign orientations (BH1, BH2 and a downward Z)
    dir = mktempdir()
    for (c, az, inc, a) in (("BHE", 90, 90, sind(60)), ("BHN", 0, 90, cosd(60)), ("BHZ", 0, 0, 0.5))
        write_sac(joinpath(dir, "A.$c.sac"), t1, fill(a, 100); kstnm="A", kcmpnm=c, cmpaz=az, cmpinc=inc)
    end
    A = [Station("A", 0.0, 0.0, 0.0)]
    @test read_seismograms(dir; stations=A, unit=1.0, components=(:x, :z), xazimuth=60.0).v[1, :, 1] ≈ [1, 0.5]
    @test abs(read_seismograms(dir; stations=A, unit=1.0, components=(:y,), xazimuth=60.0).v[1, 1, 1]) < 1e-6
    dir = mktempdir()
    for (c, az, inc) in (("BH1", 30, 90), ("BH2", 120, 90), ("BHZ", 0, 180))
        write_sac(joinpath(dir, "A.$c.sac"), t1, fill(sum(SeismicWavePC.sac_direction(az, inc) .* (1, 2, 3)), 100); kstnm="A",
                  kcmpnm=c, cmpaz=az, cmpinc=inc)
    end
    @test read_seismograms(dir; stations=A, unit=1.0).v[1, :, 1] ≈ [1, 2, 3] rtol = 1e-6
    # SEED channel names without cmpaz, cmpinc; different reference times; the station elevation (stel - stdp)
    dir = mktempdir()
    for (st, ref) in (("A", DateTime(2020)), ("B", DateTime(2020, 1, 1, 0, 0, 7))), c in "ENZ"
        write_sac(joinpath(dir, "$st.BH$c.sac"), t1, fill(Float64(c - 'A'), 100); kstnm=st, kcmpnm="BH$c", reftime=ref,
                  stla=40.1, stlo=36.1, stel=1500, stdp=st == "A" ? 0 : 100)
    end
    obs = @test_logs (:warn, r"different reference times") read_seismograms(dir; proj, unit=1.0, xazimuth=90.0)
    @test obs.v[1, :, 1] ≈ [4, 13, 25] && obs.stations[1].surface && obs.stations[1].z ≈ 1.5
    @test !obs.stations[2].surface && obs.stations[2].z ≈ 1.4
    # as the observed data of misfit_gradient
    m = test_model(:psv)
    kw = (; dt=DT, nt=60, sources=test_source(), T=Float64)
    rs = simulate(m; kw..., stations=test_stations(:psv), verbose=false)
    dir = mktempdir()
    write_sac(rs, dir; source=test_source(), rotate=:zrt)
    obs = read_seismograms(dir; stations=rs.stations, components=(:x, :z))
    @test near(obs.v, rs.v)
    @test read_seismograms(dir; stations=rs.stations, components=(:x, :z), t=rs.t).v ≈ obs.v rtol = 1e-12   # (resampled: the same)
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
