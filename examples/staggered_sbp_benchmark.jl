# The staggered SBP 2/1 operators of the curvilinear solver (`sbp = :staggered`) against exact solutions and the collocated
# operators (`sbp = :collocated`, upwind of order 7):
#   1. Garvin's problem (line explosion under a flat or 30° tilted free surface) against the Cagniard–de Hoop solution:
#      seismograms (staggered_sbp_garvin.png) and the time-frequency misfits from 10 m to 1.25 m (staggered_sbp_convergence.png);
#   2. a thrust under a hill with a curved interface and Q, against the collocated solver (staggered_sbp_hill.png);
#   3. anisotropy and 3D: TTI under the hill (2D), and a 3D model with topography, a curved interface, Q and a tilted axis,
#      against the collocated solver (staggered_sbp_anisotropy.png);
#   4. symmetry: a hill, an unmeshed slow body and two explosions placed symmetrically; the mirror residuals of both
#      solvers (staggered_sbp_symmetry.png).
#
#   julia -t auto --project=examples examples/staggered_sbp_benchmark.jl          (about 10 minutes)
#
using SeismicWavePC, GeophysicalModelGenerator, CairoMakie, LinearAlgebra, Printf
out = @__DIR__

# ---------- Garvin's problem ----------
const vp, vs, ρ, h, f0 = 2.0, 1.0, 1600.0, 0.025, 10.0
const stf = (; stf=:ricker, t0=0.5 / f0, trise=1 / f0)
const offsets = [0.15, 0.3, 0.5]
function garvin_run(θ, dx, sbp)
    s, c = sind(θ), cosd(θ)
    flat = curvilinear_mesh(range(-0.6, 1.0, step=dx), [x -> 0.0]; dz=dx, bottom=-0.6, sbp)
    Z = flat.z.val .+ flat.x.val .* tand(θ)
    o = ones(size(Z))
    model = CartData(flat.x.val, zero(Z), Z, (; z=copy(Z), rho=ρ .* o, vp=vp .* o, vs=vs .* o))
    kw = sbp === :collocated ? (; absorber=:pml, na=round(Int, 0.1 / dx)) : (; absorber=:impedance)
    r = simulate(model; grid=:curvilinear, sbp, tmax=0.6, sources=ExplosionSource(h * s, 0.0, -h * c; M0=1e10, stf.t0, stf.trise),
                 stations=[Station("r$i", d * c, 0.0, d * s; surface=true) for (i, d) in enumerate(offsets)],
                 stf=stf.stf, T=Float64, verbose=false, check_resolution=false, kw...)
    vt, vn = r.v[:, 1, :] .* c .+ r.v[:, 2, :] .* s, .-r.v[:, 1, :] .* s .+ r.v[:, 2, :] .* c
    ex = garvin(offsets, h, r.t; vp, vs, rho=ρ, M0=1e10, stf...)
    m = [tf_misfits(v, e, r.t; band=(2.0, 30.0)) for (v, e) in ((vt, ex[1]), (vn, ex[2]))]
    (; t=r.t, vt, vn, et=ex[1], en=ex[2], EM=maximum(maximum(x[1]) for x in m), PM=maximum(maximum(x[2]) for x in m))
end

dxs = [0.01, 0.005, 0.0025, 0.00125]
R = Dict((θ, dx, sbp) => (println("garvin θ=$θ dx=$dx $sbp"); garvin_run(θ, dx, sbp))
         for θ in (0, 30), dx in dxs, sbp in (:collocated, :staggered))

# Figure 1: seismograms
set_theme!(fontsize=14)
fig = Figure(size=(1100, 800))
for (j, θ) in enumerate((0, 30)), (i, (comp, name)) in enumerate(((:t, "v_t (along the surface)"), (:n, "v_n (normal to the surface)")))
    ax = Axis(fig[i, j]; title="tilt $(θ)°, $name", xlabel=i == 2 ? "time [s]" : "", ylabel=j == 1 ? "offset [m]" : "",
              yticks=(1:3, string.(round.(Int, 1000offsets))))
    xlims!(ax, 0.0, 0.6)
    for k in 1:3
        g(r) = comp === :t ? r.vt[:, k] : r.vn[:, k]
        e(r) = comp === :t ? r.et[:, k] : r.en[:, k]
        a, b = R[(θ, 0.005, :staggered)], R[(θ, 0.0025, :staggered)]
        sc = 0.45 / maximum(abs, [b.et[:, k]; b.en[:, k]])
        lines!(ax, b.t, k .+ sc .* e(b); color=:black, linewidth=3, label="exact (Cagniard–de Hoop)")
        lines!(ax, a.t, k .+ sc .* g(a); color=:orange, linewidth=1.5, label="staggered SBP, dx = 5 m")
        lines!(ax, b.t, k .+ sc .* g(b); color=:red, linewidth=1.5, linestyle=:dash, label="staggered SBP, dx = 2.5 m")
        lines!(ax, b.t, k .+ 10sc .* (g(b) .- e(b)); color=(:gray40, 0.8), linewidth=1, label="10 × (staggered 2.5 m − exact)")
    end
end
Legend(fig[3, :], content(fig[1, 1]); orientation=:horizontal, unique=true, framevisible=false, labelsize=13)
Label(fig[0, :], "Garvin's problem: line explosion 25 m below a free surface (vp = 2, vs = 1 km/s, Ricker 10 Hz)"; fontsize=17, font=:bold)
save(joinpath(out, "staggered_sbp_garvin.png"), fig; px_per_unit=1.5)

# Figure 2: convergence
fig = Figure(size=(1000, 420))
for (j, (key, name)) in enumerate(((:EM, "envelope misfit (max)"), (:PM, "phase misfit (max)")))
    ax = Axis(fig[1, j]; xscale=log10, yscale=log10, xlabel="dx [m]", ylabel=name, xticks=(1000dxs, string.(1000dxs)),
              title=name * ", 2–30 Hz")
    for (sbp, col) in ((:staggered, :red), (:collocated, :blue)), (θ, mk) in ((0, :circle), (30, :utriangle))
        y = [getfield(R[(θ, dx, sbp)], key) for dx in dxs]
        scatterlines!(ax, 1000dxs, y; color=col, marker=mk, markersize=11, linestyle=θ == 0 ? :solid : :dash,
                      label="$sbp, tilt $(θ)°")
    end
    y0 = getfield(R[(0, 0.01, :staggered)], key)
    lines!(ax, 1000dxs, y0 .* (dxs ./ dxs[1]) .^ 1; color=:gray, linestyle=:dot, label="slope 1")
    lines!(ax, 1000dxs, y0 .* (dxs ./ dxs[1]) .^ 2; color=:black, linestyle=:dot, label="slope 2")
    j == 2 && axislegend(ax; position=:rb, labelsize=11, framevisible=false)
end
save(joinpath(out, "staggered_sbp_convergence.png"), fig; px_per_unit=1.5)
println("\n dx   θ  collocated EM/PM   staggered EM/PM")
for dx in dxs, θ in (0, 30)
    c, s = R[(θ, dx, :collocated)], R[(θ, dx, :staggered)]
    @printf("%5.2f %2d  %.2e %.2e   %.2e %.2e\n", 1000dx, θ, c.EM, c.PM, s.EM, s.PM)
end

# ---------- Hill and a curved interface, against the collocated solver ----------
hill(x) = 1.2 * exp(-x^2 / 12)
mh(x) = -4.0 + 0.6 * sin(2π * x / 10)
lay(mesh) = (Z = mesh.z.val; X = mesh.x.val; low = Z .< mh.(X) .- 1e-9; o = ones(size(Z));
             addfield(mesh, (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2), Qp=200 .* o, Qs=100 .* o)))
src = DoubleCoupleSource(-3.0, 0.0, -6.0; Mw=3.0, strike=0, dip=45, rake=90, trise=1.0)
st = [Station("A", 5.0, 0.0, 0.0; surface=true), Station("B", 0.0, 0.0, 0.0; surface=true), Station("C", -8.0, 0.0, -8.0)]
cm(n, dz; kw...) = lay(curvilinear_mesh(range(-15, 15, length=n), [hill, mh]; dz, bottom=-14, kw...))
println("hill: collocated"); rc = simulate(cm(481, 0.0625); grid=:curvilinear, tmax=8.0, sources=src, stations=st, T=Float64, verbose=false)
println("hill: staggered 100 m"); rs1 = simulate(cm(301, 0.1; sbp=:staggered); grid=:curvilinear, sbp=:staggered, tmax=8.0, sources=src, stations=st, T=Float64, verbose=false)
println("hill: staggered 50 m"); rs2 = simulate(cm(601, 0.05; sbp=:staggered); grid=:curvilinear, sbp=:staggered, tmax=8.0, sources=src, stations=st, T=Float64, verbose=false)
println("hill: snapshot"); snap = simulate(cm(601, 0.05; sbp=:staggered); grid=:curvilinear, sbp=:staggered, tmax=2.6, sources=src, T=Float64, verbose=false).wavefield

fig = Figure(size=(1200, 820))
ax = Axis(fig[1, 1:2]; aspect=DataAspect(), xlabel="x [km]", ylabel="z [km]",
          title="staggered SBP (dx = 50 m): v_z at t = 2.6 s; hill, curved interface, Q; thrust (★), stations (▼)")
X, Z, V = snap.x.val[:, 1, :], snap.z.val[:, 1, :], snap.fields.V[3][:, 1, :]
cl = 0.6maximum(abs, V)
surface!(ax, X, Z, zero(V); color=V, colormap=:balance, colorrange=(-cl, cl), shading=NoShading)
xs = range(-15, 15, length=400)
lines!(ax, xs, mh.(xs); color=:black, linewidth=1, linestyle=:dash)
lines!(ax, xs, hill.(xs); color=:black, linewidth=1.5)
scatter!(ax, [-3.0], [-6.0]; marker=:star5, markersize=20, color=:gold, strokecolor=:black, strokewidth=1)
scatter!(ax, [5.0, 0.0, -8.0], [hill(5.0), hill(0.0), -8.0]; marker=:dtriangle, markersize=16, color=:white, strokecolor=:black, strokewidth=1.5)
text!(ax, [5.0, 0.0, -8.0], [hill(5.0), hill(0.0), -8.0] .+ 0.5; text=["A", "B", "C"], align=(:center, :bottom), fontsize=14)
limits!(ax, -15, 15, -14, 2.5)
rel(a, b) = norm(a - b) / norm(b)
at(r, u, t) = [(j = clamp(searchsortedlast(r.t, τ), 1, length(r.t) - 1); u[j] + (u[j+1] - u[j]) * (τ - r.t[j]) / (r.t[j+1] - r.t[j])) for τ in t]
tt = 0.05:0.01:7.9
for (c, comp) in enumerate(("v_x", "v_z"))
    ax = Axis(fig[2, c]; xlabel="time [s]", yticks=(1:3, ["A", "B", "C"]), title="$comp")
    for n in 1:3
        b = at(rc, rc.v[:, c, n], tt); a1 = at(rs1, rs1.v[:, c, n], tt); a2 = at(rs2, rs2.v[:, c, n], tt)
        sc = 0.45 / maximum(abs, b)
        lines!(ax, tt, n .+ sc .* b; color=:black, linewidth=3, label="collocated SBP (upwind, order 7), 62.5 m")
        lines!(ax, tt, n .+ sc .* a1; color=:orange, linewidth=1.5, label="staggered SBP, 100 m")
        lines!(ax, tt, n .+ sc .* a2; color=:red, linewidth=1.5, linestyle=:dash, label="staggered SBP, 50 m")
        text!(ax, 7.85, n + 0.25; text=@sprintf("%.1f %% / %.1f %%", 100rel(a1, b), 100rel(a2, b)), align=(:right, :bottom), fontsize=11)
        @printf("station %s %s: %.2f %% (100 m), %.2f %% (50 m)\n", st[n].name, comp, 100rel(a1, b), 100rel(a2, b))
    end
end
Legend(fig[3, :], content(fig[2, 1]); orientation=:horizontal, unique=true, framevisible=false, labelsize=13)
Label(fig[4, :], "numbers: relative L2 difference to the collocated solution, staggered 100 m / 50 m"; fontsize=12)
rowsize!(fig.layout, 1, Relative(0.5))
save(joinpath(out, "staggered_sbp_hill.png"), fig; px_per_unit=1.5)

# ---------- Anisotropy and 3D, against the collocated solver ----------
# 2D: the hill model with VTI (ε = 0.25, δ = 0.1, γ = 0.15) and a symmetry axis tilted by 30° + x/km
ani(mesh) = (o = ones(size(mesh.z.val)); addfield(lay(mesh), (; epsilon=0.25 .* o, delta=0.1 .* o, gamma=0.15 .* o, tilt=30 .+ mesh.x.val)))
println("TTI 2D: collocated"); tc = simulate(ani(cm(481, 0.0625)); grid=:curvilinear, tmax=8.0, sources=src, stations=st, T=Float64, verbose=false)
println("TTI 2D: staggered"); ts1 = simulate(ani(cm(301, 0.1; sbp=:staggered)); grid=:curvilinear, sbp=:staggered, tmax=8.0, sources=src, stations=st, T=Float64, verbose=false)
ts2 = simulate(ani(cm(601, 0.05; sbp=:staggered)); grid=:curvilinear, sbp=:staggered, tmax=8.0, sources=src, stations=st, T=Float64, verbose=false)
# 3D: a Gaussian hill, a curved interface, Q, VTI and an axis tilted by 30° + 2x/km towards the azimuth 40° + 3y/km
topo3(x, y) = 0.8 * exp(-(x^2 + (y - 0.5)^2) / (2 * 2.0^2))
moho3(x, y) = -4.0 + 0.5 * sin(2π * x / 10) * cos(2π * y / 12)
function model3(mesh)
    X, Y, Z = mesh.x.val, mesh.y.val, mesh.z.val
    low = Z .< moho3.(X, Y) .- 1e-9
    o = ones(size(Z))
    addfield(mesh, (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=ifelse.(low, 3.75, 3.2), Qp=200 .* o, Qs=100 .* o,
                     epsilon=ifelse.(low, 0.1, 0.2), delta=0.08 .* o, gamma=0.12 .* o, tilt=30 .+ 2 .* X, azimuth=40 .+ 3 .* Y))
end
src3 = DoubleCoupleSource(-1.0, 0.5, -5.5; Mw=3.0, strike=30, dip=60, rake=70, trise=2.0)
st3 = [Station("A", 2.5, 1.5, 0.0; surface=true), Station("B", 0.0, 0.5, 0.0; surface=true), Station("C", -3.0, -2.0, -6.5)]
m3(h, sbp) = model3(curvilinear_mesh(range(-7, 7, length=round(Int, 14 / h) + 1), range(-7, 7, length=round(Int, 14 / h) + 1), [topo3, moho3];
                                     dz=h, bottom=-11, sbp))
println("TTI 3D: collocated"); rc3 = simulate(m3(0.25, :collocated); tmax=7.6, sources=src3, stations=st3, T=Float32, verbose=false)
println("TTI 3D: staggered 250 m"); rs31 = simulate(m3(0.25, :staggered); sbp=:staggered, tmax=7.6, sources=src3, stations=st3, T=Float32, verbose=false)
println("TTI 3D: staggered 125 m"); rs32 = simulate(m3(0.125, :staggered); sbp=:staggered, tmax=7.6, sources=src3, stations=st3, T=Float32, verbose=false)

fig = Figure(size=(1300, 760))
tt3 = 0.05:0.01:7.5
"seismograms of the stations (rows) and components (offset), the reference in black; the relative L2 difference per station"
function panel!(pos, title, ref, a, b, comps, t)
    ax = Axis(pos; title, xlabel="time [s]", yticks=(1:length(st3), ["A", "B", "C"]))
    for n in 1:3
        R = [at(ref, ref.v[:, c, n], t) for c in comps]
        A1 = [at(a, a.v[:, c, n], t) for c in comps]
        A2 = [at(b, b.v[:, c, n], t) for c in comps]
        sc = 0.4 / length(comps) / maximum(maximum(abs, r) for r in R)
        for (q, c) in enumerate(comps)
            o = n + 0.32 * (q - (length(comps) + 1) / 2)
            lines!(ax, t, o .+ sc .* R[q]; color=:black, linewidth=2.5, label="collocated SBP (upwind, order 7)")
            lines!(ax, t, o .+ sc .* A1[q]; color=:orange, linewidth=1.3, label="staggered SBP, coarse")
            lines!(ax, t, o .+ sc .* A2[q]; color=:red, linewidth=1.3, linestyle=:dash, label="staggered SBP, fine")
        end
        e(A) = norm(reduce(vcat, A) - reduce(vcat, R)) / norm(reduce(vcat, R))
        text!(ax, t[end], n + 0.42; text=@sprintf("%.1f %% / %.1f %%", 100e(A1), 100e(A2)), align=(:right, :bottom), fontsize=11)
        @printf("%s, station %s: %.2f %% / %.2f %%\n", title, st3[n].name, 100e(A1), 100e(A2))
    end
    return ax
end
ax = panel!(fig[1, 1], "2D TTI under the hill: v_x, v_z (staggered 100 m / 50 m, collocated 62.5 m)", tc, ts1, ts2, (1, 2), tt)
ax3 = panel!(fig[1, 2], "3D TTI, topography, interface, Q: v_x, v_y, v_z (staggered 250 m / 125 m, collocated 250 m)", rc3, rs31, rs32, (1, 2, 3), tt3)
Legend(fig[2, :], ax; orientation=:horizontal, unique=true, framevisible=false, labelsize=13)
Label(fig[3, :], "numbers: relative L2 difference to the collocated solution per station (all components), coarse / fine"; fontsize=12)
save(joinpath(out, "staggered_sbp_anisotropy.png"), fig; px_per_unit=1.5)

# ---------- Symmetry: a hill, an unmeshed body, two explosions placed symmetrically ----------
# 10 km thick, a Gaussian hill (1 km) meshed, a slow circular body below it set node by node (not meshed), two identical
# explosions at x = ±4 km and 7 surface receivers at x = 0, ±3, ±6, ±9 km. The model is mirror-symmetric about x = 0 (x = 0
# is a node): vz(x) = vz(-x), vx(x) = -vx(-x), vx(0) = 0.
shill(x) = 1.0 * exp(-x^2 / 12)
inbody(x, z) = x^2 + (z + 5.0)^2 < 1.5^2
function symmodel(sbp)
    m = curvilinear_mesh(range(-15, 15, step=0.1), [shill]; dz=0.1, bottom=-10, sbp)
    p = inbody.(m.x.val, m.z.val)
    addfield(m, (; rho=ifelse.(p, 2400.0, 2700.0), vp=ifelse.(p, 3.5, 6.0), vs=ifelse.(p, 1.8, 3.46)))
end
ssrc = [ExplosionSource(x, 0.0, -6.0; M0=1e15, trise=0.6) for x in (-4.0, 4.0)]
xr = -9.0:3.0:9.0
sst = [Station("r$i", x, 0.0, 0.0; surface=true) for (i, x) in enumerate(xr)]
SR = Dict(sbp => (println("symmetry: $sbp");
                  simulate(symmodel(sbp); grid=:curvilinear, sbp, tmax=8.0, sources=ssrc, stations=sst, T=Float64, verbose=false))
          for sbp in (:collocated, :staggered))
Amax = maximum(abs, SR[:collocated].v)
mirror(r, c, i) = i == 4 ? (c == 1 ? r.v[:, 1, 4] : zero(r.t)) : r.v[:, c, i] .+ (c == 1 ? 1 : -1) .* r.v[:, c, 8-i]
for sbp in (:collocated, :staggered)
    r = SR[sbp]
    @printf("symmetry, %s: max|vx(x) + vx(-x)| = %.1e, max|vz(x) - vz(-x)| = %.1e, max|vx(0)| = %.1e (of the peak)\n", sbp,
            maximum(maximum(abs, mirror(r, 1, i)) for i in 5:7) / Amax, maximum(maximum(abs, mirror(r, 2, i)) for i in 5:7) / Amax,
            maximum(abs, r.v[:, 1, 4]) / Amax)
end
fig = Figure(size=(1200, 1500))
m = symmodel(:collocated)
ax = Axis(fig[1, 1:2]; aspect=DataAspect(), xlabel="x [km]", ylabel="z [km]",
          title="hill (meshed), body (not meshed), two explosions (★), receivers (▼); color: v_s [km/s]")
s = surface!(ax, m.x.val[:, 1, :], m.z.val[:, 1, :], zero(m.z.val[:, 1, :]); color=m.fields.vs[:, 1, :], colormap=:viridis, shading=NoShading)
Colorbar(fig[1, 3], s)
scatter!(ax, [-4.0, 4.0], [-6.0, -6.0]; marker=:star5, markersize=20, color=:gold, strokecolor=:black, strokewidth=1)
scatter!(ax, collect(xr), shill.(xr) .+ 0.3; marker=:dtriangle, markersize=14, color=:white, strokecolor=:black, strokewidth=1.5)
labels = ("collocated SBP (upwind, order 7)", "staggered SBP")
for (c, comp) in enumerate(("v_x", "v_z"))
    axt = Axis(fig[2, c]; xlabel="time [s]", ylabel="receiver x [km]", title=comp, yticks=(collect(xr), string.(Int.(xr))))
    ar = Axis(fig[3, c]; xlabel="time [s]", ylabel="pair x [km]", yticks=(collect(0.0:3.0:9.0), ["0", "±3", "±6", "±9"]),
              title=c == 1 ? "v_x(x) + v_x(-x) (x = 0: v_x(0)), ×50" : "v_z(x) - v_z(-x), ×50")
    for (k, (sbp, col, ls, lw)) in enumerate(((:collocated, :black, :solid, 2.5), (:staggered, :red, :dash, 1.3)))
        r = SR[sbp]
        for (i, x) in enumerate(xr)
            lines!(axt, r.t, x .+ 1.4 .* r.v[:, c, i] ./ Amax; color=col, linestyle=ls, linewidth=lw, label=labels[k])
            i >= 4 && lines!(ar, r.t, x .+ 70 .* mirror(r, c, i) ./ Amax; color=col, linestyle=ls, linewidth=lw, label=labels[k])
        end
    end
end
Legend(fig[4, :], content(fig[2, 1]); orientation=:horizontal, unique=true, framevisible=false, labelsize=13)
rowsize!(fig.layout, 1, Relative(0.24))
rowsize!(fig.layout, 3, Relative(0.2))
save(joinpath(out, "staggered_sbp_symmetry.png"), fig; px_per_unit=1.5)
