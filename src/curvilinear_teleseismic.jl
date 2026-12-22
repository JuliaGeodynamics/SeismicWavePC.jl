# Teleseismic plane waves on curvilinear grids (TeleseismicWave): total-field / scattered-field injection along a box, as on
# the staggered grid (injection.jl): the incoming field of the horizontally layered background (exact, frequency domain) is
# tabulated on a fine grid of depths and delay times; at every node whose stencils reach across the box boundary the
# updates are corrected with D(χ f) - χ D f (χ = 1 inside the box), f the incoming stresses (momentum: J σ along ξ,
# Jx σ + σ along η) or velocities (stress update, through the constitutive law: the box boundary must be elastic).
# The box: columns `i1:i2` (and `j1:j2`), mesh rows from `kB` up to the free surface.

"""
The setup of a TeleseismicWave on a curvilinear grid: tables (z up, SI) and the nodes to correct. `c`: the setup of the
simulation (N = 2 (P-SV, SH) or 3, the hostblocks of this process (window of columns), node coordinates, ...).
"""
function teleseismic_cv(w::TeleseismicWave, N, sh, c)
    (; hostblocks, gx, nx, ia, ib, ow, ox, dev, FT, dt, nt, tbeg, stf, blocks, na, pml) = c
    gy, ny, ja, jb, owy, oy = N == 3 ? (c.gy, c.ny, c.ja, c.jb, c.owy, c.oy) : (nothing, 1, 1, 1, 0, 0)
    aniso = c.aniso                                    # VTI/TTI layers: the incoming field from aniso_layers.jl
    acoustic = get(c, :acoustic, false)                # (wave = :acoustic: the tables of a fluid background, with P)
    sh && w.wave !== :sh && error("TeleseismicWave: SH simulations need wave = :sh")
    !sh && N == 2 && w.wave === :sh && error("TeleseismicWave: P-SV simulations need wave = :p or :sv")
    length(w.box) == (N == 3 ? 5 : 3) || error("TeleseismicWave: box needs $(N == 3 ? 5 : 3) values in $(N)D")
    nb = length(hostblocks)
    r0 = [H.kmap[CartesianIndex(ntuple(_ -> 1, N - 1)..., 2)] - 2 for H in hostblocks]     # mesh row of node k: r0 + k
    # the box in nodes: columns with x in [xmin, xmax] (y), the row nearest to zmin at the first column
    cols(g, a, b) = (findfirst(>=(1e3a - 1e-6), g), findlast(<=(1e3b + 1e-6), g))
    i1, i2 = cols(gx, w.box[1], w.box[2])
    j1, j2 = N == 3 ? cols(gy, w.box[3], w.box[4]) : (1, 1)
    margin = SBP_NB + 5 + (pml ? na : 0)
    (i1 > margin && i2 <= nx - margin) || error("TeleseismicWave: the box must keep $margin nodes from the sides (PML and closures)")
    N == 3 && !(j1 > margin && j2 <= ny - margin) && error("TeleseismicWave: the box must keep $margin nodes from the sides in y")
    # the background: the column of the model 5 nodes outside the box (read by every process from the model)
    ir, jr = i1 - 5, N == 3 ? j1 - 5 : 1
    bg = tf_background(w, c.column(ir, jr)..., c.rows, aniso)
    (; Zcol, zs, kB, L) = bg
    # the block of the bottom rows: kB ± 5 inside one block, away from the closures and the bottom PML
    bB = findfirst(b -> r0[b] + 1 <= kB <= r0[b] + hostblocks[b].nz, 1:nb)
    kl = kB - r0[bB]
    (kl - 5 > SBP_NB + (pml && bB == 1 ? na : 0) && kl + 5 <= hostblocks[bB].nz - SBP_NB) ||
        error("TeleseismicWave: the bottom of the box must be 5 nodes inside a block (away from interfaces, the bottom, the PML)")
    (; hz, zt, nreg, pv, tshift, τ0, dτ, tabs, flip, peak0) = tf_tables(w, bg, N, sh, gx, gy, dt, nt, tbeg, stf, FT; acoustic)
    # the nodes to correct (owned): a stencil (±4) reaches across the box boundary
    inside(ig, jg, kg) = i1 <= ig <= i2 && j1 <= jg <= j2 && kg >= kB
    band = (b=Int32[], i=Int32[], j=Int32[], k=Int32[])
    # (MPI: the checks of the model on the nodes of this process; an error on one process is raised on all, `ss_collective`)
    ss_collective(c.par) do
        for (b, H) in enumerate(hostblocks), k in 1:H.nz, jg in (N == 3 ? (ja:jb) : (1:1)), ig in ia:ib
            kg = r0[b] + k
            χ = inside(ig, jg, kg)
            near = any(q -> inside(ig + q, jg, kg) != χ, -4:4) || (N == 3 && any(q -> inside(ig, jg + q, kg) != χ, -4:4)) ||
                   (b == bB && any(q -> inside(ig, jg, kg + q) != χ, -4:4))
            near || continue
            Iw = N == 2 ? CartesianIndex(ig - ow, k) : CartesianIndex(ig - ow, jg - owy, k)
            (H.taup[Iw] == 0 && H.taus[Iw] == 0) || error("TeleseismicWave: the model must be elastic (no Qp, Qs) along the box boundary")
            # horizontally layered there: the material of the background at the depth of the node (away from layer boundaries)
            dn = zs - H.Z[Iw]
            kg == length(Zcol) && abs(dn) > 1e-3 * hz &&
                error("TeleseismicWave: the free surface must be flat along the box boundary (at the height of the column $(ir) outside it)")
            m = isempty(H.C) ? (H.ρ[Iw], H.vp[Iw], H.vs[Iw], H.ε[Iw], H.δ[Iw], H.γ[Iw], H.θ[Iw], N == 3 ? H.φ[Iw] : 0.0) :
                merge((; rho=H.ρ[Iw]), NamedTuple{N == 3 ? CIJ : sh ? CIJ_SH : CIJ_PSV}(map(A -> A[Iw], H.C)))    # (a general tensor)
            tf_layered(bg, m, dn, hz) ||
                error("TeleseismicWave: the model must be horizontally layered along the box boundary (it differs at the node $((ig, jg, kg)))")
            push!(band.b, b); push!(band.i, ig - ox); push!(band.j, jg - oy); push!(band.k, k)
        end
    end
    # the position of every local node in the tables (column, fractional): its depth; on an interface row the one-sided
    # column of its side (the block above an interface: the upper layer)
    function position(b, H)
        Zl = c.loc(H.Z)
        P = tf_frac.(Ref(view(zt, 1:nreg)), zs .- Zl)
        tops = view(L.top, 2:length(L.top))
        for I in CartesianIndices(P)
            k = I[N]
            ((k == 1 && b > 1) || (k == H.nz && b < nb)) || continue     # (only the nodes on interface rows)
            q = findlast(t -> abs(zs - Zl[I] - t) < 1e-3 * hz, tops)
            q === nothing || (P[I] = nreg + 2(q - 1) + (k == 1 ? 0 : 1))  # (0-based column: upper side, lower side)
        end
        return P
    end
    Zh = [position(b, H) for (b, H) in enumerate(hostblocks)]
    # at rest at the start: the incoming field zero at the band nodes inside the box
    px(ig, jg) = N == 3 ? pv[1] * gx[ig] + pv[2] * gy[jg] : pv[1] * gx[ig]
    ins = filter(n -> inside(band.i[n] + ox, band.j[n] + oy, r0[band.b[n]] + band.k[n]), eachindex(band.b))
    node(n) = N == 3 ? CartesianIndex(band.i[n], band.j[n], band.k[n]) : CartesianIndex(band.i[n], band.k[n])
    tf_check_start(tabs, sh ? (:Vy,) : N == 3 ? (:Vx, :Vy, :Vz) : (:Vx, :Vz), [Zh[band.b[n]][node(n)] for n in ins],
                   [tshift + τ0 + px(band.i[n] + ox, band.j[n] + oy) for n in ins], tbeg, dτ, peak0)
    Zn = Tuple(dev(FT.(P)) for P in Zh)
    # the delays p⋅x of the columns in table steps, split into integers and fractions (`tf_steps`)
    split(q) = (s = tf_steps.(q, FT); (dev(first.(s)), dev(last.(s))))
    pxi, pxf = split(pv[1] .* gx ./ dτ)
    pyi, pyf = N == 3 ? split(pv[2] .* gy ./ dτ) : (nothing, nothing)
    W = (; tab=map(dev, tabs), flip, zs=FT(zs), pxi, pxf, pyi, pyf,
         i1=Int32(i1), i2=Int32(i2), j1=Int32(j1), j2=Int32(j2), kB=Int32(kB), bB=Int32(bB), r0=Tuple(Int32.(r0)), Zn,
         b=dev(band.b), i=dev(band.i), j=dev(band.j), k=dev(band.k))
    # the band nodes of each block apart, with their count (3D: a launch per block; Metal's compiler fails on the
    # corrections of several blocks in one kernel)
    perblock = N == 3 ? Tuple(map(1:nb) do q
        s = findall(==(q), band.b)
        (merge(W, (; bB=Int32(q == bB), r0=(W.r0[q],), Zn=(Zn[q],), b=dev(ones(Int32, length(s))), i=dev(band.i[s]), j=dev(band.j[s]),
                    k=dev(band.k[s]))), length(s))
    end) : ()
    return W, length(band.b), (; layers=L, zs, kB, i1, i2, j1, j2, p=pv, tshift, clock=(; tshift, τ0, dτ), perblock)
end

"""
A time as a number `q` of table steps (Float64, on the host), split into an integer and a fraction in `FT`. The kernels
subtract the delays, split the same way, from both parts: the fraction keeps its precision late in long runs (Float32:
t/dτ ~ 10⁵, where `t - delay` in Float32 loses 1e-2 of a table step).
"""
tf_steps(q, ::Type{FT}) where {FT} = (f = floor(q); (Int32(f), FT(q - f)))
"The time `t` [s] of a TeleseismicWave in table steps from the start of the tables (`clock`: the delays of `teleseismic_cv`)."
tf_time(clock, t, ::Type{FT}) where {FT} = tf_steps((t - clock.tshift - clock.τ0) / clock.dτ, FT)
"The difference of two split times (`tf_steps`)."
@inline tf_sub(a, b) = (a[1] - b[1], a[2] - b[2])

"""
The 0-based fractional column of the depth `d` in the regular part `zr` of the depth grid of the tables (`tf_tables`). A
depth above the first column (a surface node a hair above the reference column, within the tolerance of the flat-surface
check) takes the first column.
"""
tf_frac(zr, d) = (n = length(zr); d = max(d, zr[1]); j = clamp(searchsortedlast(zr, d), 1, n - 1); (j - 1) + (d - zr[j]) / (zr[j+1] - zr[j]))

"""
The simulation starts at rest: the incoming velocities (`names` of the tables `tabs`) at the start `tbeg` at the points
inside the box (table columns `d`, time offsets `off` = `tshift + τ0 + p⋅x`) must be zero. Above 1 % of their peak (that of
the tables, at least the peak `peak0` of the incoming wave: the tables of a short simulation hold only its onset) the wave
is in the box (error), above 0.1 % a warning (e.g. the onset of the wave, or a wavelet that starts before `t0`; the tables,
band-limited to the grid, have precursors: 2·10⁻⁴ of the peak 1 s before the onset of a 1 s wavelet on a 500 m grid).
MPI (`par`, staggered grid): the points of this process, the largest value of all processes.
"""
function tf_check_start(tabs, names, d, off, tbeg, dτ, peak0; par=nothing)
    peak = max(maximum(n -> maximum(abs, getfield(tabs, n)), names), peak0)
    f0 = maximum(n -> maximum(q -> abs(tf_interp(getfield(tabs, n), d[q], (tbeg - off[q]) / dτ)), eachindex(d); init=0.0), names) / peak
    f0 = cv_max(par, f0)                               # (MPI: the points of all processes; the warning once)
    f0 > 1e-2 && error(@sprintf("TeleseismicWave: the incoming wave is already in the box at the start (tbeg = %g s: %.2g of its peak); give a later t0 or an earlier tbeg",
                                tbeg, f0))
    f0 > 1e-3 && (par === nothing || par.me == 0) && @warn @sprintf("TeleseismicWave: the incoming wave is not quite zero in the box at the start (tbeg = %g s: %.2g of its peak); a later t0 or an earlier tbeg avoids that",
                                tbeg, f0)
    return nothing
end

"""
The horizontally layered background of a TeleseismicWave on a curvilinear grid from the column `Zcol` (heights [m]) with the
material `mat` (ρ, vp, vs, ε, δ, γ, θ, φ per row, SI) outside the box: its free surface `zs`, the row `kB` nearest to the
bottom of the box, the layers `L` (`Layers`, or `AnisoLayers` if `al`), their material `mats` (`isobg`: isotropic layers for
anisotropy inside the box). `rows`: the interface rows (a change between two rows lies at an interface row, else halfway).
"""
function tf_background(w::TeleseismicWave, Zcol, mat, rows, aniso)
    zs = Zcol[end]                                     # the free surface of the background (flat along the box)
    kB = argmin(abs.(Zcol .- 1e3w.box[end]))
    # layers of the background: a change between two rows lies at the interface row if one is (blocks), else halfway
    depth = zs .- Zcol
    tops, ρs, λs, μs, mats = Float64[], Float64[], Float64[], Float64[], eltype(mat)[]
    for q in length(depth):-1:1                        # from the surface down
        ρ, λ, μ = tf_lame(mat[q])
        if isempty(ρs) || !(aniso ? tf_same(mat[q], mats[end]) : (ρ ≈ ρs[end] && λ ≈ λs[end] && μ ≈ μs[end]))
            top = isempty(ρs) ? 0.0 : q + 1 in rows ? depth[q+1] : q in rows ? depth[q] : (depth[q] + depth[q+1]) / 2
            push!(tops, top); push!(ρs, ρ); push!(λs, λ); push!(μs, μ); push!(mats, mat[q])
        end
    end
    # an isotropic background (anisotropy only inside the box) takes the isotropic layers: the same field, much faster (the
    # anisotropic global matrix is solved per frequency, `aniso_layers.jl`)
    isobg = aniso && all(tf_iso, mats)
    al = aniso && !isobg                               # anisotropic layers
    L = al ? AnisoLayers(tops, ρs, [tf_voigt(m) for m in mats]) : Layers(tops, ρs, λs, μs)
    return (; Zcol, zs, kB, L, al, isobg, mats)
end
"The same material (ρ, vp, vs, ε, δ, γ, θ, φ)? (A general tensor (`cij_material`): ρ and the constants of both, to 1e-6.)"
tf_same(a, b) = all(isapprox.(a[1:3], b[1:3]; rtol=1e-6)) && all(abs.(a[4:8] .- b[4:8]) .< 1e-6)
function tf_same(a::NamedTuple, b::NamedTuple)
    k = filter(q -> q !== :rho && haskey(b, q), keys(a))        # (a node of a 2D solver: the constants it takes)
    ca, cb = map(q -> a[q], k), map(q -> b[q], k)
    return isapprox(a.rho, b.rho; rtol=1e-6) && maximum(abs, ca .- cb) <= 1e-6 * maximum(abs, cb)
end
"ρ, λ, μ of a material (ρ, vp, vs, …); a general tensor has no isotropic moduli (NaN: its layers are always `AnisoLayers`)."
tf_lame(m) = (m[1], m[1] * (m[2]^2 - 2m[3]^2), m[1] * m[3]^2)
tf_lame(m::NamedTuple) = (m.rho, NaN, NaN)
"Isotropic (ε = δ = γ = 0)? (A general tensor: taken as anisotropic.)"
tf_iso(m) = all(iszero, m[4:8])
tf_iso(::NamedTuple) = false
"The stiffness (Voigt, z down, SI) of the material of a layer (`AnisoLayers`)."
tf_voigt(m) = tti_voigt(m...)
function tf_voigt(m::NamedTuple)
    C = [m[Symbol(:c, minmax(a, b)...)] for a in 1:6, b in 1:6]
    LinearAlgebra.isposdef(C) || error("TeleseismicWave: the elastic tensor of the background (the column outside the box) is not positive " *
                                       "definite: $(C ./ 1e9) GPa (2D: give also the constants out of the x-z plane)")
    return flip_z(C)
end
"Has a node at the depth `dn` [m] with the material `m` (ρ, vp, vs, ε, δ, γ, θ, φ) that of the background (`tf_background`)?
(Within 0.6 `hz` of a layer boundary: any.)"
function tf_layered(bg, m, dn, hz)
    (; L, al, isobg, mats) = bg
    jl = max(searchsortedlast(L.top, dn), 1)          # (a node above zs: the surface row below errors)
    all(t -> abs(dn - t) > 0.6 * hz, L.top[2:end]) || return true
    al && return tf_same(m, mats[jl])
    ρ, λ, μ = tf_lame(m)
    return (isapprox(ρ, L.rho[jl]; rtol=1e-6) && isapprox(λ, L.lam[jl]; rtol=1e-6) && isapprox(μ, L.mu[jl]; rtol=1e-6)) &&
           (!isobg || all(iszero, m[4:8]))
end

"""
The tables of the incoming field of the background `bg` (`tf_background`; z up, SI) of a TeleseismicWave in `N` dimensions:
the depth grid `zt` (`nreg` regular columns: the rows of the column, each interval split in 4; then the one-sided columns at
the layer boundaries), the slowness `pv`, the delays (`tshift`, the table start `τ0`, step `dτ`), the tables `tabs` and their
signs `flip`. `gx` (`gy`): the columns of the mesh [m]. `acoustic`: a fluid background, the tables Vx, (Vy,) Vz, P.
"""
function tf_tables(w::TeleseismicWave, bg, N, sh, gx, gy, dt, nt, tbeg, stf, ::Type{FT}; acoustic=false) where {FT}
    (; Zcol, zs, kB, L, al) = bg
    # the depth grid of the tables: the depths of the rows of this column (the nodes along the box lie on them where the rows
    # are flat), each interval split in 4 (rows that are not flat: interpolated), to one interval below the bottom. (A
    # uniform grid at the finest spacing, that of the SBP closure at the surface, needs GB-sized tables.)
    dmax = zs - Zcol[1]                                 # (to the bottom: the rows need not be flat)
    hz = minimum(diff(Zcol[max(kB - 8, 1):end]))
    dr = unique(sort(zs .- Zcol))
    zt = [dr[1]; [dr[q] + s / 4 * (dr[q+1] - dr[q]) for q in 1:length(dr)-1 for s in 1:4]]
    push!(zt, 2zt[end] - zt[end-1])
    # (one-sided columns at the layer boundaries: σxx jumps; a node on an interface row takes the side of its block)
    nreg = length(zt)
    zt = [zt; [z + q * 1e-6 for z in L.top[2:end] for q in (-1, 1)]]
    # direction, slowness, delay (as injection_setup)
    N == 2 && abs(sind(w.backazimuth)) < 0.99 && error("TeleseismicWave: in 2D the backazimuth must be 90° or 270°")
    e3 = N == 2 ? (sign(-sind(w.backazimuth)), 0.0) : (-sind(w.backazimuth), -cosd(w.backazimuth))
    if al                                              # (the vertical slownesses of the incoming wave type per layer)
        eh = N == 2 ? (e3[1], 0.0) : e3
        p = aniso_incidence(L, w.wave, w.angle, eh)
        inc = 3 + (w.wave === :p ? 1 : w.wave === :sv ? 2 : 3)
        ηs = [abs(real(aniso_layer_waves(L.rho[j], L.C[j], (p * eh[1], p * eh[2]), eh)[1][inc])) for j in eachindex(L.top)]
    else
        vel(j) = w.wave === :p ? sqrt((L.lam[j] + 2L.mu[j]) / L.rho[j]) : sqrt(L.mu[j] / L.rho[j])
        p = sind(w.angle) / vel(length(L.top))
        ηs = [real(vslow(vel(j), p)) for j in eachindex(L.top)]
    end
    pv = ntuple(a -> p * e3[a], Val(N - 1))
    # (t0: when the wave reaches the box as given, its deepest corner on the source side; not the nodes next to it)
    zB = zs - 1e3w.box[end]
    D = vertical_delay(L, ηs, zB)
    lo, hi = (1e3w.box[1], N == 3 ? 1e3w.box[3] : 0.0), (1e3w.box[2], N == 3 ? 1e3w.box[4] : 0.0)
    x_up = ntuple(a -> pv[a] >= 0 ? lo[a] : hi[a], Val(N - 1))
    tshift = w.t0 - sum(pv .* x_up) - D
    ext = N == 3 ? ((gx[1], gx[end]), (gy[1], gy[end])) : ((gx[1], gx[end]),)
    pmin = sum(ntuple(a -> min(pv[a] * ext[a][1], pv[a] * ext[a][2]), Val(N - 1)))
    pmax = sum(ntuple(a -> max(pv[a] * ext[a][1], pv[a] * ext[a][2]), Val(N - 1)))
    τ0 = min(tbeg - tshift - pmax - 2dt, -(vertical_delay(L, ηs, 0.0) - vertical_delay(L, ηs, dmax)) - 2w.trise)
    τ1 = tbeg + (nt + 1) * dt - tshift - pmin + 2dt
    fcap = grid_fcap(L, minimum(diff(gx)))             # (gx [m], L in SI)
    dτ = table_step(w, stf, τ0, τ1, dt; fcap)
    fk = acoustic ? Val(:ac) : w.wave === :sh ? Val(:sh) : Val(:psv)
    e = N == 2 ? (e3[1], 0.0) : e3
    θ = N == 2 ? (0.0, e3[1]) : (-e3[2], e3[1])
    rot = rotation(fk, e, θ)
    names = acoustic ? (N == 2 ? (:Vx, :Vz, :P) : (:Vx, :Vy, :Vz, :P)) : sh ? (:Vy, :Syz, :Sxy) : N == 2 ? (:Vx, :Vz, :Sxx, :Szz, :Sxz) : (:Vx, :Vy, :Vz, :Sxx, :Syy, :Szz, :Syz, :Sxz, :Sxy)
    tabs = al ? teleseismic_tables_cv(w, L, (p * e[1], p * e[2]), e, zt, names, τ0, τ1, dτ, stf, FT; fcap)[1] :
                teleseismic_tables_cv(w, fk, rot, p, L, zt, names, τ0, τ1, dτ, stf, FT; fcap)
    # z up: vz, σxz, σyz change sign (the tables: z down)
    flip = map(n -> n in (:Vz, :Sxz, :Syz) ? -one(FT) : one(FT), NamedTuple{names}(names))
    # the peak of the incoming wave (the tables may hold only its onset: short simulations)
    peak0 = abs(w.amplitude) * maximum(t -> abs(moment_rate(stf, t, 0.0, w.trise)), range(-w.trise, 4w.trise, length=2001))
    return (; hz, zt, nreg, pv, tshift, τ0, dτ, tabs, flip, peak0)
end

"Tables `tab[name][iτ, iz]` of the incoming field at the depths `zt` [m] and delay times `τ0 + (iτ - 1) dτ` (SI; z down)."
function teleseismic_tables_cv(w, fk::Val{m}, rot, p, L, zt, names, τ0, τ1, dτ, stf, ::Type{T}; fcap=Inf) where {m,T}
    wave = m === :sh ? :sh : w.wave
    N = table_length(L, w, τ0, τ1, dτ)
    S, ω, ωc, undamp = source_spectrum(w, stf, τ0, N, dτ)
    keep = table_band(S, ω, fcap)
    G = Dict(n => zeros(ComplexF64, length(keep), length(zt)) for n in names)
    Threads.@threads for iq in eachindex(keep)        # (frequencies independent: a global matrix each)
        q = keep[iq]
        amp, Wl = layer_amplitudes(L, p, wave, ωc[q], fk)
        for (kz, z) in enumerate(zt)
            f = layer_field(L, amp, Wl, ωc[q], z, fk)
            for n in names
                v = sum((f[cc] * a for (cc, a) in rot[n]); init=0.0im)
                G[n][iq, kz] = first(string(n)) == 'V' ? S[q] * v : -S[q] * v
            end
        end
    end
    nτ = ceil(Int, (τ1 - τ0) / dτ) + 2
    return NamedTuple{names}(map(n -> time_table(G[n], keep, N, nτ, 1.0, undamp, T), names))
end

"Is the node (global column ig, jg, mesh row kg) inside the box?  Is it within 4 rows of its bottom (the η corrections)?"
@inline tf_bottom(W, b, kg) = (b == W.bB) & (abs(kg - W.kB) <= 4)
@inline tf_inside(W, ig, jg, kg) = (W.i1 <= ig <= W.i2) & (W.j1 <= jg <= W.j2) & (kg >= W.kB)
"""
The incoming field `name` (z up) at the local node `I` of block `b` at the time `t` (table steps, `tf_time`), `x` the delay
p⋅x of its column (table steps, `tf_px`).
"""
Base.@propagate_inbounds function tf_field(W, ::Val{name}, b, I, x, t) where {name}
    return getfield(W.flip, name) * tf_interp(getfield(W.tab, name), W.Zn[b][I], tf_sub(t, x))
end
"""
The table `A` at the 0-based fractional column `d` and time step `f` (bilinear; zero outside): a number, or an integer and a
fraction (`tf_steps`).
"""
Base.@propagate_inbounds function tf_interp(A, d, f)
    jt = floor(Int, value(f))
    return tf_interp_at(A, d, jt, f - jt)
end
Base.@propagate_inbounds function tf_interp(A, d, f::Tuple)
    fl = floor(value(f[2]))                          # (Born: the index from the value; the weight keeps the tangent)
    return tf_interp_at(A, d, Int(f[1]) + unsafe_trunc(Int, fl), f[2] - fl)
end
Base.@propagate_inbounds function tf_interp_at(A, d, jt, a)
    T = eltype(A)
    jz = floor(Int, value(d))
    u = d - jz
    (jz < 0 || jz + 1 > size(A, 2)) && return zero(T)
    jz + 2 > size(A, 2) && (u = zero(u))             # (the last column)
    (jt < 0 || jt + 2 > size(A, 1)) && return zero(T)
    jz2 = iszero(u) ? jz + 1 : jz + 2                # (a one-sided column alone)
    return (1 - a) * ((1 - u) * A[jt+1, jz+1] + u * A[jt+1, jz2]) + a * ((1 - u) * A[jt+2, jz+1] + u * A[jt+2, jz2])
end
"The delay p⋅x of the column (ig, jg) in table steps (`tf_steps`)."
@inline tf_px(W, ig, jg) = W.pyi === nothing ? (W.pxi[ig], W.pxf[ig]) : (W.pxi[ig] + W.pyi[jg], W.pxf[ig] + W.pyf[jg])

# --- P-SV: corrections of the momentum update (incoming stresses at time t) and of the stress update (velocities)
"The corrections of the momentum update (P-SV) at band node `n`: (block, local node, the two divergences)."
Base.@propagate_inbounds function tf_div_psv(blocks, W, t, n)
    b, i, k = W.b[n], W.i[n], W.k[n]
    B = blocks[b]
    (; J, Jx, hξ, hη, ox) = B
    T = eltype(B.V1)
    r0 = W.r0[b]
    χ(ii, kk) = T(tf_inside(W, ii + ox, 1, r0 + kk))
    χn = χ(i, k)
    s(name, ii, kk) = (xp = tf_px(W, ii + ox, 1); tf_field(W, name, b, CartesianIndex(ii, kk), xp, t))
    x1 = dminus_int(j -> (χn - χ(j, k)) * J[j, k] * s(Val(:Sxx), j, k), i, T) / hξ
    x2 = dminus_int(j -> (χn - χ(j, k)) * J[j, k] * s(Val(:Sxz), j, k), i, T) / hξ
    bot = tf_bottom(W, b, r0 + k)
    z1 = bot ? dminus_int(j -> (χn - χ(i, j)) * (Jx[i, j] * s(Val(:Sxx), i, j) + s(Val(:Sxz), i, j)), k, T) / hη : zero(T)
    z2 = bot ? dminus_int(j -> (χn - χ(i, j)) * (Jx[i, j] * s(Val(:Sxz), i, j) + s(Val(:Szz), i, j)), k, T) / hη : zero(T)
    return b, CartesianIndex(i, k), (x1 + z1, x2 + z2)
end
Base.@propagate_inbounds function tf_momentum_psv!(blocks, W, t, dt, n)
    b, I, d = tf_div_psv(blocks, W, t, n)
    B = blocks[b]
    B.V1[I] += dt * B.iρJ[I] * d[1]
    B.V2[I] += dt * B.iρJ[I] * d[2]
end
"The corrections of the stress update (P-SV): (block, local node, the raw derivatives Dξ v1, Dη v1, Dξ v2, Dη v2)."
Base.@propagate_inbounds function tf_raw_psv(blocks, W, t, n)
    b, i, k = W.b[n], W.i[n], W.k[n]
    B = blocks[b]
    (; hξ, hη, ox) = B
    T = eltype(B.V1)
    r0 = W.r0[b]
    χ(ii, kk) = T(tf_inside(W, ii + ox, 1, r0 + kk))
    χn = χ(i, k)
    v(name, ii, kk) = (xp = tf_px(W, ii + ox, 1); tf_field(W, name, b, CartesianIndex(ii, kk), xp, t))
    a = dplus_int(j -> (χn - χ(j, k)) * v(Val(:Vx), j, k), i, T) / hξ
    bot = tf_bottom(W, b, r0 + k)
    bb = bot ? dplus_int(j -> (χn - χ(i, j)) * v(Val(:Vx), i, j), k, T) / hη : zero(T)
    c = dplus_int(j -> (χn - χ(j, k)) * v(Val(:Vz), j, k), i, T) / hξ
    e = bot ? dplus_int(j -> (χn - χ(i, j)) * v(Val(:Vz), i, j), k, T) / hη : zero(T)
    return b, CartesianIndex(i, k), (a, bb, c, e)
end
Base.@propagate_inbounds function tf_stress_psv!(blocks, W, vc, t, dt, n)
    b, I, r = tf_raw_psv(blocks, W, t, n)
    stress_update_cv!(blocks[b], vc, dt, I[1], I[2], r...)
end

# --- acoustic (wave = :acoustic): σxx = σzz = -P, σxz = 0; the pressure update reads Dξ v1, Dη v1, Dη v2 of `tf_raw_psv`
"The corrections of the momentum update (acoustic) at band node `n`: (block, local node, the two divergences of -P)."
Base.@propagate_inbounds function tf_div_ac(blocks, W, t, n)
    b, i, k = W.b[n], W.i[n], W.k[n]
    B = blocks[b]
    (; J, Jx, hξ, hη, ox) = B
    T = eltype(B.V1)
    r0 = W.r0[b]
    χ(ii, kk) = T(tf_inside(W, ii + ox, 1, r0 + kk))
    χn = χ(i, k)
    s(ii, kk) = (xp = tf_px(W, ii + ox, 1); tf_field(W, Val(:P), b, CartesianIndex(ii, kk), xp, t))
    x1 = dminus_int(j -> (χn - χ(j, k)) * J[j, k] * s(j, k), i, T) / hξ
    bot = tf_bottom(W, b, r0 + k)
    z1 = bot ? dminus_int(j -> (χn - χ(i, j)) * Jx[i, j] * s(i, j), k, T) / hη : zero(T)
    z2 = bot ? dminus_int(j -> (χn - χ(i, j)) * s(i, j), k, T) / hη : zero(T)
    return b, CartesianIndex(i, k), (-(x1 + z1), -z2)
end
Base.@propagate_inbounds function tf_momentum_ac!(blocks, W, t, dt, n)
    b, I, d = tf_div_ac(blocks, W, t, n)
    B = blocks[b]
    B.V1[I] += dt * B.iρJ[I] * d[1]
    B.V2[I] += dt * B.iρJ[I] * d[2]
end
Base.@propagate_inbounds function tf_stress_ac!(blocks, W, vc, t, dt, n)
    b, I, (a, bb, _, e) = tf_raw_psv(blocks, W, t, n)
    pressure_update_cv!(blocks[b], dt, I[1], I[2], a, bb, e)
end

# --- SH: vy (V1), σxy (S1), σyz (S2)
Base.@propagate_inbounds function tf_div_sh(blocks, W, t, n)
    b, i, k = W.b[n], W.i[n], W.k[n]
    B = blocks[b]
    (; J, Jx, hξ, hη, ox) = B
    T = eltype(B.V1)
    r0 = W.r0[b]
    χ(ii, kk) = T(tf_inside(W, ii + ox, 1, r0 + kk))
    χn = χ(i, k)
    s(name, ii, kk) = (xp = tf_px(W, ii + ox, 1); tf_field(W, name, b, CartesianIndex(ii, kk), xp, t))
    x1 = dminus_int(j -> (χn - χ(j, k)) * J[j, k] * s(Val(:Sxy), j, k), i, T) / hξ
    z1 = tf_bottom(W, b, r0 + k) ? dminus_int(j -> (χn - χ(i, j)) * (Jx[i, j] * s(Val(:Sxy), i, j) + s(Val(:Syz), i, j)), k, T) / hη : zero(T)
    return b, CartesianIndex(i, k), (x1 + z1,)
end
Base.@propagate_inbounds function tf_momentum_sh!(blocks, W, t, dt, n)
    b, I, d = tf_div_sh(blocks, W, t, n)
    blocks[b].V1[I] += dt * blocks[b].iρJ[I] * d[1]
end
Base.@propagate_inbounds function tf_raw_sh(blocks, W, t, n)
    b, i, k = W.b[n], W.i[n], W.k[n]
    B = blocks[b]
    (; hξ, hη, ox) = B
    T = eltype(B.V1)
    r0 = W.r0[b]
    χ(ii, kk) = T(tf_inside(W, ii + ox, 1, r0 + kk))
    χn = χ(i, k)
    v(ii, kk) = (xp = tf_px(W, ii + ox, 1); tf_field(W, Val(:Vy), b, CartesianIndex(ii, kk), xp, t))
    c = dplus_int(j -> (χn - χ(j, k)) * v(j, k), i, T) / hξ
    e = tf_bottom(W, b, r0 + k) ? dplus_int(j -> (χn - χ(i, j)) * v(i, j), k, T) / hη : zero(T)
    return b, CartesianIndex(i, k), (c, e)
end
Base.@propagate_inbounds function tf_stress_sh!(blocks, W, vc, t, dt, n)
    b, I, r = tf_raw_sh(blocks, W, t, n)
    stress_update_sh!(blocks[b], vc, dt, I[1], I[2], r...)
end

# --- 3D: σ11..σ12 = Sxx, Syy, Szz, -Syz, -Sxz, Sxy (z up: the flips are in the tables); tractions along η: Jx σc1 + Jy σc2 + σc3
Base.@propagate_inbounds function tf_div3(blocks, W, t, n)
    b, i, j, k = W.b[n], W.i[n], W.j[n], W.k[n]
    B = blocks[b]
    (; J, Jx, Jy, hξ, hψ, hη, ox, oy) = B
    T = eltype(B.V1)
    r0 = W.r0[b]
    χ(ii, jj, kk) = T(tf_inside(W, ii + ox, jj + oy, r0 + kk))
    χn = χ(i, j, k)
    s(name, ii, jj, kk) = (xp = tf_px(W, ii + ox, jj + oy); tf_field(W, name, b, CartesianIndex(ii, jj, kk), xp, t))
    σ(c, d, ii, jj, kk) = c == 1 ? (d == 1 ? s(Val(:Sxx), ii, jj, kk) : d == 2 ? s(Val(:Sxy), ii, jj, kk) : s(Val(:Sxz), ii, jj, kk)) :
                         c == 2 ? (d == 1 ? s(Val(:Sxy), ii, jj, kk) : d == 2 ? s(Val(:Syy), ii, jj, kk) : s(Val(:Syz), ii, jj, kk)) :
                                  (d == 1 ? s(Val(:Sxz), ii, jj, kk) : d == 2 ? s(Val(:Syz), ii, jj, kk) : s(Val(:Szz), ii, jj, kk))
    bot = tf_bottom(W, b, r0 + k)
    d = ntuple(Val(3)) do c
        x = dminus_int(q -> (χn - χ(q, j, k)) * J[q, j, k] * σ(c, 1, q, j, k), i, T) / hξ
        y = dminus_int(q -> (χn - χ(i, q, k)) * J[i, q, k] * σ(c, 2, i, q, k), j, T) / hψ
        z = bot ? dminus_int(q -> (χn - χ(i, j, q)) * (Jx[i, j, q] * σ(c, 1, i, j, q) + Jy[i, j, q] * σ(c, 2, i, j, q) + σ(c, 3, i, j, q)), k, T) / hη : zero(T)
        x + y + z
    end
    return b, CartesianIndex(i, j, k), d
end
Base.@propagate_inbounds function tf_momentum3!(blocks, W, t, dt, n)
    b, I, d = tf_div3(blocks, W, t, n)
    B = blocks[b]
    r = dt * B.iρJ[I]
    B.V1[I] += r * d[1]; B.V2[I] += r * d[2]; B.V3[I] += r * d[3]
end
"The strain corrections (3D): (block, node, (∂x v1, ∂y v2, ∂z v3, eyz, exz, exy) with engineering shear strains)."
Base.@propagate_inbounds function tf_strain3(blocks, W, t, n)
    b, i, j, k = W.b[n], W.i[n], W.j[n], W.k[n]
    B = blocks[b]
    (; J, Jx, Jy, hξ, hψ, hη, ox, oy) = B
    T = eltype(B.V1)
    r0 = W.r0[b]
    χ(ii, jj, kk) = T(tf_inside(W, ii + ox, jj + oy, r0 + kk))
    χn = χ(i, j, k)
    v(name, ii, jj, kk) = (xp = tf_px(W, ii + ox, jj + oy); tf_field(W, name, b, CartesianIndex(ii, jj, kk), xp, t))
    vc_(c, ii, jj, kk) = c == 1 ? v(Val(:Vx), ii, jj, kk) : c == 2 ? v(Val(:Vy), ii, jj, kk) : v(Val(:Vz), ii, jj, kk)
    bot = tf_bottom(W, b, r0 + k)
    x = ntuple(c -> dplus_int(q -> (χn - χ(q, j, k)) * vc_(c, q, j, k), i, T) / hξ, Val(3))
    y = ntuple(c -> dplus_int(q -> (χn - χ(i, q, k)) * vc_(c, i, q, k), j, T) / hψ, Val(3))
    z = ntuple(c -> bot ? dplus_int(q -> (χn - χ(i, j, q)) * vc_(c, i, j, q), k, T) / hη : zero(T), Val(3))
    I = CartesianIndex(i, j, k)
    iJ = 1 / J[I]
    qx, qy = Jx[I] * iJ, Jy[I] * iJ
    return b, I, (x[1] + qx * z[1], y[2] + qy * z[2], z[3] * iJ, z[2] * iJ + y[3] + qy * z[3], z[1] * iJ + x[3] + qx * z[3],
                  y[1] + qy * z[1] + x[2] + qx * z[2])
end
Base.@propagate_inbounds function tf_stress3!(blocks, W, vc, t, dt, n)
    b, I, e = tf_strain3(blocks, W, t, n)
    stress3_update_cv!(anisotropic(blocks[b]), blocks[b], vc, dt, I, e...)
end

# --- acoustic 3D: σ11 = σ22 = σ33 = -P, no shear; the pressure update from the divergence of `tf_strain3`
Base.@propagate_inbounds function tf_div3_ac(blocks, W, t, n)
    b, i, j, k = W.b[n], W.i[n], W.j[n], W.k[n]
    B = blocks[b]
    (; J, Jx, Jy, hξ, hψ, hη, ox, oy) = B
    T = eltype(B.V1)
    r0 = W.r0[b]
    χ(ii, jj, kk) = T(tf_inside(W, ii + ox, jj + oy, r0 + kk))
    χn = χ(i, j, k)
    s(ii, jj, kk) = (xp = tf_px(W, ii + ox, jj + oy); tf_field(W, Val(:P), b, CartesianIndex(ii, jj, kk), xp, t))
    bot = tf_bottom(W, b, r0 + k)
    x = dminus_int(q -> (χn - χ(q, j, k)) * J[q, j, k] * s(q, j, k), i, T) / hξ
    y = dminus_int(q -> (χn - χ(i, q, k)) * J[i, q, k] * s(i, q, k), j, T) / hψ
    z1 = bot ? dminus_int(q -> (χn - χ(i, j, q)) * Jx[i, j, q] * s(i, j, q), k, T) / hη : zero(T)
    z2 = bot ? dminus_int(q -> (χn - χ(i, j, q)) * Jy[i, j, q] * s(i, j, q), k, T) / hη : zero(T)
    z3 = bot ? dminus_int(q -> (χn - χ(i, j, q)) * s(i, j, q), k, T) / hη : zero(T)
    return b, CartesianIndex(i, j, k), (-(x + z1), -(y + z2), -z3)
end
Base.@propagate_inbounds function tf_momentum3_ac!(blocks, W, t, dt, n)
    b, I, d = tf_div3_ac(blocks, W, t, n)
    B = blocks[b]
    r = dt * B.iρJ[I]
    B.V1[I] += r * d[1]; B.V2[I] += r * d[2]; B.V3[I] += r * d[3]
end
Base.@propagate_inbounds function tf_stress3_ac!(blocks, W, vc, t, dt, n)
    b, I, e = tf_strain3(blocks, W, t, n)
    blocks[b].P[I] -= blocks[b].lam[I] * (e[1] + e[2] + e[3]) * dt
end

# --- gradient: the corrections are sources that depend on the material at the band nodes: 1/(ρJ) (momentum) and the
# moduli in the VTI form (stress; the box boundary is elastic): dt V̄·d and dt σ̄·∂C e (acoustic, kinds :ac and :ac3d: λ)
Base.@propagate_inbounds function tf_grad_momentum!(G, A, blocks, W, t, dt, ::Val{kind}, n) where {kind}
    b, I, d = kind === :psv ? tf_div_psv(blocks, W, t, n) : kind === :sh ? tf_div_sh(blocks, W, t, n) :
              kind === :ac ? tf_div_ac(blocks, W, t, n) : kind === :ac3d ? tf_div3_ac(blocks, W, t, n) : tf_div3(blocks, W, t, n)
    a = A[b]
    v = kind === :psv || kind === :ac ? (a.V1[I], a.V2[I]) : kind === :sh ? (a.V1[I],) : (a.V1[I], a.V2[I], a.V3[I])
    G[b].iρJ[I] += dt * sum(v .* d)
end
"TTI: the gradient of the stress corrections with the adjoint stress P and the strain e (engineering 6-vectors) in the frame of the axis."
Base.@propagate_inbounds function tf_grad_tti!(g, I, P6, e6, M, θ, φ, dt, tilt3)
    A = axis_frame(θ, φ)
    Pl, el = full_shear(rot3(A, half_shear(P6))), full_shear(rot3(A, half_shear(e6)))
    wx, wz, s13, mu, m66 = M
    pe, pP = wx * (el[1] + el[2]) + wz * el[3], wx * (Pl[1] + Pl[2]) + wz * Pl[3]
    g.wx[I] += dt * (pe * (Pl[1] + Pl[2]) + (el[1] + el[2]) * pP); g.wz[I] += dt * (pe * Pl[3] + el[3] * pP)
    g.s13[I] += dt * (Pl[1] * el[3] + Pl[3] * el[1] + Pl[2] * el[3] + Pl[3] * el[2])
    g.m66[I] += dt * (-2(Pl[1] * el[2] + Pl[2] * el[1]) + Pl[6] * el[6])
    g.mu[I] += dt * (Pl[4] * el[4] + Pl[5] * el[5])
    C(v) = map(+, vti_split(wx, wz, s13, mu, m66, v)...)
    CP = C(Pl)
    dθ, dφ = axis_frame_derivatives(θ, φ)
    gr(Ad) = dt * (dot6(full_shear(drot3(A, Ad, half_shear(e6))), CP) + dot6(el, C(full_shear(drot3(A, Ad, half_shear(P6))))))
    g.tilt[I] += gr(dθ)
    tilt3 && (g.azim[I] += gr(dφ))
end
Base.@propagate_inbounds function tf_grad_stress!(G, A, blocks, Mv, W, t, dt, ::Val{kind}, n) where {kind}
    if haskey(blocks[1], :tilt)                        # TTI (anisotropy.jl)
        z = zero(eltype(blocks[1].J))
        if kind === :psv
            b, I, (ra, rb, rc, re) = tf_raw_psv(blocks, W, t, n)
            B = blocks[b]
            q = B.Jx[I] / B.J[I]
            e6 = (ra + q * rb, z, re / B.J[I], z, rb / B.J[I] + rc + q * re, z)
            P6 = (A[b].S11[I], z, A[b].S22[I], z, A[b].S12[I], z)
        elseif kind === :sh
            b, I, (rc, re) = tf_raw_sh(blocks, W, t, n)
            B = blocks[b]
            e6 = (z, z, z, re / B.J[I], z, rc + B.Jx[I] / B.J[I] * re)
            P6 = (z, z, z, A[b].S2[I], z, A[b].S1[I])
        else
            b, I, e6 = tf_strain3(blocks, W, t, n)
            a = A[b]
            P6 = (a.S11[I], a.S22[I], a.S33[I], a.S23[I], a.S13[I], a.S12[I])
        end
        B = blocks[b]
        tf_grad_tti!(G[b], I, P6, e6, (Mv[b][1][I], Mv[b][2][I], Mv[b][3][I], Mv[b][4][I], Mv[b][5][I]), B.tilt[I], kind === :p3d ? B.azim[I] : z, dt, kind === :p3d)
        return nothing
    end
    if kind === :psv
        b, I, (ra, rb, rc, re) = tf_raw_psv(blocks, W, t, n)
        B = blocks[b]
        q = B.Jx[I] / B.J[I]
        e = (ra + q * rb, re / B.J[I], rb / B.J[I] + rc + q * re)            # exx, ezz, γxz
        P = (A[b].S11[I], A[b].S22[I], A[b].S12[I])
        wx, wz, s13, mu = Mv[b][1][I], Mv[b][2][I], Mv[b][3][I], Mv[b][4][I]
        pe, pP = wx * e[1] + wz * e[2], wx * P[1] + wz * P[2]
        g = G[b]
        g.wx[I] += dt * (pe * P[1] + e[1] * pP); g.wz[I] += dt * (pe * P[2] + e[2] * pP)
        g.s13[I] += dt * (P[1] * e[2] + P[2] * e[1]); g.mu[I] += dt * P[3] * e[3]
    elseif kind === :sh
        b, I, (rc, re) = tf_raw_sh(blocks, W, t, n)
        B = blocks[b]
        exy, eyz = rc + B.Jx[I] / B.J[I] * re, re / B.J[I]
        G[b].m66[I] += dt * A[b].S1[I] * exy
        G[b].mu[I] += dt * A[b].S2[I] * eyz
    elseif kind === :ac                                # (P -= dt λ ∇·v, `tf_stress_ac!`)
        b, I, (ra, rb, _, re) = tf_raw_psv(blocks, W, t, n)
        B = blocks[b]
        G[b].lam[I] -= dt * A[b].P[I] * ((ra + B.Jx[I] / B.J[I] * rb) + re / B.J[I])
    elseif kind === :ac3d
        b, I, e = tf_strain3(blocks, W, t, n)
        G[b].lam[I] -= dt * A[b].P[I] * (e[1] + e[2] + e[3])
    else
        b, I, e = tf_strain3(blocks, W, t, n)
        a = A[b]
        P = (a.S11[I], a.S22[I], a.S33[I], a.S23[I], a.S13[I], a.S12[I])
        wx, wz = Mv[b][1][I], Mv[b][2][I]
        pe, pP = wx * (e[1] + e[2]) + wz * e[3], wx * (P[1] + P[2]) + wz * P[3]
        g = G[b]
        g.wx[I] += dt * (pe * (P[1] + P[2]) + (e[1] + e[2]) * pP); g.wz[I] += dt * (pe * P[3] + e[3] * pP)
        g.s13[I] += dt * (P[1] * e[3] + P[3] * e[1] + P[2] * e[3] + P[3] * e[2])
        g.m66[I] += dt * (-2(P[1] * e[2] + P[2] * e[1]) + P[6] * e[6])
        g.mu[I] += dt * (P[4] * e[4] + P[5] * e[5])
    end
end
