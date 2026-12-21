# The acoustic solver (`wave = :acoustic`): a 2D model with topography and a layer on a curvilinear grid, an explosion, the
# pressure at stations on a line at 1 km depth; the same model with the elastic solver and vs = 0 for comparison (the
# same seismograms; the time of either run).
#
#   julia -t auto --project=examples examples/acoustic.jl
#
using SeismicWavePC, GeophysicalModelGenerator, CairoMakie

topo(x) = 1.0 * exp(-x^2 / 20)
mesh = curvilinear_mesh(range(-20, 20, length=401), [topo, x -> -4.0]; dz=0.1, bottom=-20)
low = mesh.z.val .< -4.0 - 1e-9
model = addfield(mesh, (; rho=ifelse.(low, 2900.0, 2600.0), vp=ifelse.(low, 6.5, 5.5), vs=zeros(size(low))))

source = ExplosionSource(-5.0, 0.0, -6.0; M0=1e15, trise=0.5)
stations = [Station("S$i", x, 0.0, -1.0) for (i, x) in enumerate(-15:1.0:15)]
kw = (; grid=:curvilinear, tmax=12.0, sources=source, stations, verbose=false)
simulate(model; kw..., wave=:acoustic, tmax=0.1); simulate(model; kw..., tmax=0.1)       # (compilation)
ta = @elapsed (ac = simulate(model; kw..., wave=:acoustic))
te = @elapsed (el = simulate(model; kw..., dt=ac.t[2] - ac.t[1]))
println("acoustic: $(round(ta, digits=2)) s, elastic (vs = 0): $(round(te, digits=2)) s; ",
        "largest difference of the velocities: ", maximum(abs, ac.v .- el.v) / maximum(abs, el.v))

# the pressure (positive in compression) as a record section
fig = Figure(size=(900, 600))
ax = Axis(fig[1, 1], xlabel="time [s]", ylabel="station x [km]", title="pressure at z = -1 km")
p = ac.stress[:, 1, :]
for (n, st) in enumerate(ac.stations)
    lines!(ax, ac.t, st.x .+ p[:, n] ./ maximum(abs, p) .* 2, color=:black, linewidth=0.7)
end
save("acoustic.png", fig)
println("saved acoustic.png")
