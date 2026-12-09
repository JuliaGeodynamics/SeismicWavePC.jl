# 2D P-SV on a terrain-following grid with staggered SBP 2/1 operators (`simulate(...; sbp = :staggered)`), the alternative to
# the collocated upwind operators of curvilinear.jl. The discretisation is the staggered SBP (SSBP) of MechanicsSBP: second
# order in the interior, first-order one-sided closures at the boundaries, MAC layout on the logical grid of the mesh nodes
# (ξ, η: the node indices, unit spacing; the metric carries the lengths):
#   vx at (vertex, cell), vz at (cell, vertex), σxx and σzz in the cells, σxz at the vertices (the mesh nodes).
# 1D operators on n vertices and n - 1 cells: D_cv (vertices → cells), D_vc (cells → vertices, one-sided at the ends), P_cv
# (averages, copied at the ends). Vertical columns: ∂x = A ∂ξ + B ∂η, ∂z = C ∂η with A = 1/x_ξ, B = -z_ξ/(x_ξ z_η),
# C = 1/z_η (second-order differences of the node coordinates); the cross terms B ∂η through averages of ∂η v.
# Energy form: σ̇ = C ε with the strain operator ε = 𝔅 v, and M v̇ = -𝔅ᵀ W σ (W: the cell areas J in the cells, the dual areas
# at the vertices; M: ρ times the dual areas of the velocity points). The semi-discrete energy ½ vᵀ M v + ½ σᵀ W C⁻¹ σ is
# conserved on any mesh and for any material (jumps off the grid rows, fluids with μ = 0), the free surface is natural (no
# SAT term), and the absorbing sides and bottom remove -Z |v|² ds (impedance, implicit in time). One block: at an interface
# row (`find_blocks`) the cells on either side take the material of their side, μ at the interface nodes the harmonic mean
# weighted with the areas of the cells below and above.
#
# Anisotropy. The stiffness in the VTI form of anisotropy.jl (isotropic media: ε = δ = γ = 0, the same numbers as λ, μ):
# normal stresses in the cells from the normal strains there, σxz at the vertices with C55 (no interpolation). A tilted axis
# (TTI, field `tilt`) couples the normal and shear components, which live at different points. The cells then see the full
# strain (the shear strain averaged from their 4 vertices, Π γ), and the vertices the rest: with the rotated stiffness Ĉ of
# a cell, the stored energy is
#     ½ Σ_cells J (ε_n, Πγ)ᵀ Ĉ (ε_n, Πγ)  +  ½ (Σ_vertices W C̄55 γ² - Σ_cells J Ĉ55 (Πγ)²),
# C̄55 = Σ_adjacent cells (J/4) Ĉ55 / W the J-weighted mean of the cells around a vertex. Both terms are ≥ 0 (Ĉ positive
# definite; Jensen's inequality for the second), so the scheme stays energy stable. Its gradient: the normal stresses of the
# cells with Ĉ, and σxz at a vertex = C̄55 γ + (the cross terms Ĉ55(ε_n) + (Ĉ - Ĉ55)(Πγ) of the adjacent cells, J/4-weighted,
# / W). In a cell without coupling (Ĉ15 = Ĉ35 = 0, e.g. no tilt) the cross terms vanish and its Ĉ55 (Πγ)² cancels: a vertex
# with only such cells around may take any C̄55 ≥ 0, and takes C55 of the VTI form (the harmonic mean at an interface row),
# so that tilt = 0 is the VTI scheme exactly. (Tilted cells on both sides of an interface row keep the arithmetic mean there.)
# Attenuation: the same operator with the moduli times τ (Zener body: σ̇ = Y + (1 + d₂) F + memory(F), Y with the moduli, F
# with the moduli × τp or τs; the memory variables are linear in F).

# ------------------------------------------------------------------ 1D staggered stencils (n vertices, n - 1 cells; g(q): value at q)

@inline ss_dvc(g::G, i, n) where {G} = i == 1 ? g(2) - g(1) : i == n ? g(n - 1) - g(n - 2) : g(i) - g(i - 1)
@inline ss_pcv(g::G, i, n) where {G} = i == 1 ? g(1) : i == n ? g(n - 1) : (g(i - 1) + g(i)) / 2
# transposes
"Dcvᵀ: the vertex `i` of n from the cells."
@inline function ss_dcvT(s::G, i, n, ::Type{T}) where {G,T}
    r = i > 1 ? s(i - 1) : zero(T)
    i < n && (r -= s(i))
    return r
end
"Dvcᵀ: the cell `c` from the n vertices."
@inline function ss_dvcT(t::G, c, n, ::Type{T}) where {G,T}
    N = n - 1
    r = zero(T)
    2 <= c <= N && (r += t(c))
    c <= N - 1 && (r -= t(c + 1))
    c == 1 && (r -= t(1)); c == 2 && (r += t(1))
    c == N - 1 && (r -= t(n)); c == N && (r += t(n))
    return r
end
"Pcvᵀ: the cell `c` from the n vertices. (No type argument: a closure that captures a type, as the nested calls in
`ssbp_q!` would, dispatches at runtime on Julia 1.10.)"
@inline function ss_pcvT(t::G, c, n) where {G}
    N = n - 1
    tc = t(c)
    r = zero(tc)
    c == 1 && (r += tc); c == N && (r += t(n))
    c <= N - 1 && (r += t(c + 1) / 2); c >= 2 && (r += tc / 2)
    return r
end
"Avgᵀ of the vertex → cell average (g(c) + g(c + 1))/2: the vertex `i` of n from the cells."
@inline function ss_avgT(s::G, i, n, ::Type{T}) where {G,T}
    r = i > 1 ? s(i - 1) : zero(T)
    i < n && (r += s(i))
    return r / 2
end

# ------------------------------------------------------------------ stiffness (VTI form; TTI rotated)

"The stress rates of the VTI moduli (w₁, w₃, s13, C55) for the strain rate (exx, ezz, exz): the part that relaxes with Qp (P)
and the rest (S)."
@inline function ss_vti2(w1, w3, s, m, exx, ezz, exz)
    pe = w1 * exx + w3 * ezz
    return (w1 * pe, w3 * pe, zero(pe)), (s * ezz, s * exx, m * exz)
end
"The same with the symmetry axis tilted by θ (`sn, cs = sincos(θ)`): rotated into the frame of the axis and back."
@inline function ss_tti2(sn, cs, w1, w3, s, m, exx, ezz, exz)
    a, b, h = rot2(cs, sn, exx, ezz, exz / 2)                # (exz: engineering)
    P, S = ss_vti2(w1, w3, s, m, a, b, 2h)
    return rot2(cs, -sn, P...), rot2(cs, -sn, S...)
end
"The rate (unrelaxed part and memory variables) of one stress component from the parts P, S: tp1 P + ts1 S + R(tp P + ts S)."
@inline Base.@propagate_inbounds function ss_rate(R, I, p, s, tp, ts, vc, dt)
    return unrelaxed(tp, vc) * p + unrelaxed(ts, vc) * s + cmemvar!(R, I, tp * p + ts * s, vc, dt)
end
"σ̇ = Y + (1 + d₂) F + R(F) (Zener body) from Y (the moduli) and F (the moduli × τ); `vc === nothing`: Y."
@inline Base.@propagate_inbounds ss_zener(R, I, y, f, vc, dt) = y + (1 + d2(vc)) * f + cmemvar!(R, I, f, vc, dt)
@inline ss_zener(R, I, y, f, ::Nothing, dt) = y

"The shear modulus at a node between the moduli `a` below and `b` above (interface rows), weighted with the areas (volumes)
`wa`, `wb` of the cells there: the harmonic mean (zero if either side is a fluid)."
ss_hmean(a, b, wa, wb) = a == b ? a : (a <= 0 || b <= 0) ? zero(a) : (wa + wb) / (wa / a + wb / b)

# ------------------------------------------------------------------ kernels (one point (i, k) of the vertex range nx × nz)

"∂η vx at the vertices (`gx`), ∂η vz in the cells (`gz`)."
@inline Base.@propagate_inbounds function ssbp_grad!(F, i, k)
    (; Vx, Vz, gx, gz) = F
    nx, nz = size(gx)
    gx[i, k] = ss_dvc(q -> @inbounds(Vx[i, q]), k, nz)
    i < nx && k < nz && (gz[i, k] = Vz[i, k+1] - Vz[i, k])
    return nothing
end

"The strain rates exx, ezz of the cell (i, k)."
@inline Base.@propagate_inbounds function ss_normal_strain(F, G, i, k)
    (; Vx, gx, gz) = F
    I = CartesianIndex(i, k)
    exx = G.Ac[I] * (Vx[i+1, k] - Vx[i, k]) + G.Bc[I] * (gx[i, k] + gx[i+1, k] + gx[i, k+1] + gx[i+1, k+1]) / 4
    return exx, G.Cc[I] * gz[I]
end
"The engineering shear strain rate ∂z vx + ∂x vz at the vertex (i, k)."
@inline Base.@propagate_inbounds function ss_shear_strain(F, G, i, k)
    (; Vz, gx, gz) = F
    nx, nz = size(gx)
    I = CartesianIndex(i, k)
    return G.Cv[I] * gx[I] + G.Av[I] * ss_dvc(q -> @inbounds(Vz[q, k]), i, nx) +
           G.Bv[I] * ss_pcv(a -> ss_pcv(b -> @inbounds(gz[a, b]), k, nz), i, nx)
end

"The stress update σ += dt C 𝔅 v (no tilt): σxx, σzz in the cells, σxz at the vertices (generalized Zener body if `vc !== nothing`)."
@inline Base.@propagate_inbounds function ssbp_stress!(F, G, vc, dt, i, k)
    nx, nz = size(F.gx)
    if i < nx && k < nz
        I = CartesianIndex(i, k)
        exx, ezz = ss_normal_strain(F, G, i, k)
        P, S = ss_vti2(G.wx[I], G.wz[I], G.s13[I], zero(exx), exx, ezz, zero(exx))
        tp, ts = orzero(G.tp, I), orzero(G.ts, I)
        F.Sxx[I] += ss_rate(memory(F, Val(:R11)), I, P[1], S[1], tp, ts, vc, dt) * dt
        F.Szz[I] += ss_rate(memory(F, Val(:R22)), I, P[2], S[2], tp, ts, vc, dt) * dt
    end
    I = CartesianIndex(i, k)
    exz = ss_shear_strain(F, G, i, k)
    F.Sxz[I] += ss_rate(memory(F, Val(:R12)), I, false, G.muv[I] * exz, false, orzero(G.tsv, I), vc, dt) * dt
    return nothing
end

# TTI: the strain rates (cells, vertices), then the cells (normal stresses, cross terms), then the vertices (σxz)
"TTI: the strain rates exx, ezz (cells) and exz (vertices) into `Exx`, `Ezz`, `Exz`."
@inline Base.@propagate_inbounds function ssbp_strain!(F, G, i, k)
    nx, nz = size(F.gx)
    if i < nx && k < nz
        F.Exx[i, k], F.Ezz[i, k] = ss_normal_strain(F, G, i, k)
    end
    F.Exz[i, k] = ss_shear_strain(F, G, i, k)
    return nothing
end
"TTI, cells: the normal stresses with the rotated stiffness of the full strain (ε_n, Πγ), and the cross terms of σxz × J/4."
@inline Base.@propagate_inbounds function ssbp_tti_cells!(F, G, vc, dt, i, k)
    (; Exz) = F
    I = CartesianIndex(i, k)
    γ = (Exz[i, k] + Exz[i+1, k] + Exz[i, k+1] + Exz[i+1, k+1]) / 4
    sn, cs = sincos(G.tilt[I])
    P, S = ss_tti2(sn, cs, G.wx[I], G.wz[I], G.s13[I], G.mu[I], F.Exx[I], F.Ezz[I], γ)
    tp, ts = orzero(G.tp, I), orzero(G.ts, I)
    F.Sxx[I] += ss_rate(memory(F, Val(:R11)), I, P[1], S[1], tp, ts, vc, dt) * dt
    F.Szz[I] += ss_rate(memory(F, Val(:R22)), I, P[2], S[2], tp, ts, vc, dt) * dt
    kp, ks = G.Kp[I], G.Ks[I]
    F.Yxz[I] = G.J4[I] * (P[3] + S[3] - (kp + ks) * γ)
    ss_cross!(memory(F, Val(:Hxz)), I, G.J4[I] * (tp * (P[3] - kp * γ) + ts * (S[3] - ks * γ)))
    return nothing
end
@inline Base.@propagate_inbounds ss_cross!(H, I, h) = (H[I] = h; nothing)
@inline ss_cross!(::Nothing, I, h) = nothing
"TTI, vertices: σxz = C̄55 γ + the cross terms of the adjacent cells / W."
@inline Base.@propagate_inbounds function ssbp_tti_vertices!(F, G, vc, dt, i, k)
    nx, nz = size(F.Exz)
    I = CartesianIndex(i, k)
    γ = F.Exz[I]
    y, h = zero(γ), zero(γ)
    for b in max(k - 1, 1):min(k, nz - 1), a in max(i - 1, 1):min(i, nx - 1)
        y += F.Yxz[a, b]
        h += ss_load(memory(F, Val(:Hxz)), a, b, γ)
    end
    F.Sxz[I] += ss_zener(memory(F, Val(:R12)), I, G.C55[I] * γ + y * G.iWv[I], ss_tau(G, I, γ, h), vc, dt) * dt
    return nothing
end
@inline Base.@propagate_inbounds ss_load(H, a, b, γ) = H[a, b]
@inline ss_load(::Nothing, a, b, γ) = zero(γ)
@inline Base.@propagate_inbounds ss_tau(G, I, γ, h) = ss_tau(G.C55t, G.iWv, I, γ, h)
@inline Base.@propagate_inbounds ss_tau(C, iW, I, γ, h) = C[I] * γ + h * iW[I]
@inline ss_tau(::Nothing, iW, I, γ, h) = zero(γ)

"The loads of the W-weighted stresses on ∂η vx (`Qx`, vertices) and on ∂η vz (`Qz`, cells): the adjoint of the ∂η terms of 𝔅."
@inline Base.@propagate_inbounds function ssbp_q!(F, G, i, k)
    (; Sxx, Szz, Sxz, Qx, Qz) = F
    nx, nz = size(Qx)
    T = eltype(Qx)
    s = zero(T)
    for b in max(k - 1, 1):min(k, nz - 1), a in max(i - 1, 1):min(i, nx - 1)
        s += G.BWc[a, b] * Sxx[a, b]
    end
    Qx[i, k] = G.CWv[i, k] * Sxz[i, k] + s / 4
    if i < nx && k < nz
        Qz[i, k] = G.CWc[i, k] * Szz[i, k] + ss_pcvT(a -> ss_pcvT(b -> @inbounds(G.BWv[a, b] * Sxz[a, b]), k, nz), i, nx)
    end
    return nothing
end

"The momentum update M v̇ = -𝔅ᵀ W σ, with the impedance damping `a` implicit (trapezoidal); `damp = false`: none (power iteration)."
@inline Base.@propagate_inbounds function ssbp_momentum!(F, G, dt, damp, i, k)
    (; Vx, Vz, Sxx, Sxz, Qx, Qz) = F
    nx, nz = size(Qx)
    T = eltype(Vx)
    if k < nz
        r = -(ss_dcvT(a -> @inbounds(G.AWc[a, k] * Sxx[a, k]), i, nx, T) + ss_dvcT(b -> @inbounds(Qx[i, b]), k, nz, T))
        b = damp ? G.ax[i, k] * dt / 2 : zero(T)
        Vx[i, k] = ((1 - b) * Vx[i, k] + dt * G.iMx[i, k] * r) / (1 + b)
    end
    if i < nx
        r = -(ss_dvcT(a -> @inbounds(G.AWv[a, k] * Sxz[a, k]), i, nx, T) + ss_dcvT(b -> @inbounds(Qz[i, b]), k, nz, T))
        b = damp ? G.az[i, k] * dt / 2 : zero(T)
        Vz[i, k] = ((1 - b) * Vz[i, k] + dt * G.iMz[i, k] * r) / (1 + b)
    end
    return nothing
end

# Sources (one thread: they are few and may share points). Forces on the velocities: v += dt F s φ / M; moment tensors on the
# stresses (stress glut): σ -= M s φ / W, so that -𝔅ᵀ W σ gets the discrete -M : ∇δ. `S.g`: the grid of the entry (forces: 1 vx,
# 2 vz; moments: 1 cells (σxx, σzz), 2 vertices (σxz)).
Base.@propagate_inbounds function ssbp_force!(F, S, it, dt)
    for m in 1:length(S.g)
        n = S.n[m]
        s = dt * S.c[m] * S.s[n, it]
        if S.g[m] == 1
            F.Vx[S.i[m], S.k[m]] += S.F[n, 1] * s
        else
            F.Vz[S.i[m], S.k[m]] += S.F[n, 2] * s
        end
    end
    return nothing
end
Base.@propagate_inbounds function ssbp_moment!(F, S, it)
    for m in 1:length(S.g)
        n = S.n[m]
        s = S.c[m] * S.s[n, it]
        i, k = S.i[m], S.k[m]
        if S.g[m] == 1
            F.Sxx[i, k] -= S.M[n, 1] * s
            F.Szz[i, k] -= S.M[n, 2] * s
        else
            F.Sxz[i, k] -= S.M[n, 3] * s
        end
    end
    return nothing
end

# Stations: bilinear interpolation (linear extrapolation half a cell to the surface) on the grid `g` (1 vx, 2 vz, 3 cells,
# 4 vertices): first indices `St.i`, `St.k` and the weights `St.w[g, 1:4, n]` of (i, k), (i+1, k), (i, k+1), (i+1, k+1).
Base.@propagate_inbounds function ss_sample(A, St, g, n)
    i, k = St.i[g, n], St.k[g, n]
    return St.w[g, 1, n] * A[i, k] + St.w[g, 2, n] * A[i+1, k] + St.w[g, 3, n] * A[i, k+1] + St.w[g, 4, n] * A[i+1, k+1]
end
"v^{n-1/2} at the stations (before the momentum update of a recording step)."
Base.@propagate_inbounds function ssbp_vprev!(prev, F, St, n)
    prev[1, n] = ss_sample(F.Vx, St, 1, n)
    prev[2, n] = ss_sample(F.Vz, St, 2, n)
end
"As `record_cv!`: v(tₙ), u(tₙ), σⁿ and the strain at the recording steps; u += v^{n+1/2} dt."
Base.@propagate_inbounds function ssbp_record!(rec, acc, prev, F, G, St, itw, dt, n)
    v1, v2 = ss_sample(F.Vx, St, 1, n), ss_sample(F.Vz, St, 2, n)
    if itw > 0
        s11, s22, s12 = ss_sample(F.Sxx, St, 3, n), ss_sample(F.Szz, St, 3, n), ss_sample(F.Sxz, St, 4, n)
        l, m = ss_sample(G.lam, St, 3, n), ss_sample(G.mu, St, 3, n)
        d = 4m * (l + m)
        e = iszero(m) ? ((s11 + s22) / 4l, (s11 + s22) / 4l, m) : (((l + 2m) * s11 - l * s22) / d, ((l + 2m) * s22 - l * s11) / d, s12 / (2m))
        q = ((prev[1, n] + v1) / 2, (prev[2, n] + v2) / 2, acc[1, n], acc[2, n], s11, s22, s12, e...)
        for j in 1:10
            rec[itw, j, n] = q[j]
        end
    end
    acc[1, n] += v1 * dt
    acc[2, n] += v2 * dt
end

"""
The time step of the staggered SBP solvers: 90 % of the leapfrog limit 2/√λ, λ the largest eigenvalue of
v -> M⁻¹ 𝔅ᵀ W C 𝔅 v (power iteration from a random start; the fields are zero afterwards).
"""
function ssbp_time_step(vel, str, stress!, momentum!, backend, ::Type{FT}) where {FT}
    rng = Random.Xoshiro(20261126)
    foreach(V -> copyto!(V, FT.(randn(rng, size(V)))), vel)
    λ = 0.0
    for _ in 1:100
        foreach(S -> fill!(S, 0), str)
        stress!(nothing, one(FT))
        nrm0 = sqrt(sum(V -> sum(abs2, V), vel))
        foreach(V -> fill!(V, 0), vel)
        momentum!(one(FT), false)
        KernelAbstractions.synchronize(backend)
        nrm = sqrt(sum(V -> sum(abs2, V), vel))
        λ = nrm / nrm0
        foreach(V -> V ./= FT(nrm), vel)
    end
    foreach(A -> fill!(A, 0), (vel..., str...))
    return 0.9 * 2 / sqrt(λ)
end

# ------------------------------------------------------------------ the solver

"""
    simulate_ssbp(model; ...)

2D P-SV on a deformed `CartData` (or `DistributedModel`, one process) with the staggered SBP 2/1 operators: called by
[`simulate_curvilinear`](@ref) for `sbp = :staggered` (see the top of curvilinear_staggered.jl). The mesh: vertical columns,
x and z increasing with the indices (any spacing; a uniform one from `curvilinear_mesh(...; sbp = :staggered)`). Absorbers
`:impedance`, `:cerjan`, `:none`; attenuation; VTI and TTI anisotropy (fields `epsilon`, `delta`, `gamma`, `tilt`); force
and moment-tensor sources and a `TeleseismicWave` (`:p` or `:sv`; see curvilinear_staggered_teleseismic.jl); stations; the
wavefield and snapshots (`snapshot_every`, `callback`).
"""
function simulate_ssbp(model::Union{CartData,DistributedModel}; dt, nt, tmax, sources, stations, stf, tbeg, absorber, na,
                       fq_min, fq_max, fq_ref, record_every, density_unit, snapshot_every, snapshot_dir, callback, backend,
                       T::Type{FT}, verbose, wavefield, jump) where {FT}
    srcs = sources isa AbstractVector ? sources : [sources]
    all(s -> s isa Union{MomentTensorSource,ForceSource,TeleseismicWave}, srcs) ||
        error("sbp = :staggered: MomentTensorSource, ForceSource and TeleseismicWave")
    tws = filter(s -> s isa TeleseismicWave, srcs)
    length(tws) <= 1 || error("sbp = :staggered: one TeleseismicWave at a time")
    srcs = filter(s -> !(s isa TeleseismicWave), srcs)  # (point sources)
    wall = time()
    ops = ssbp_operators(model; absorber, fq_min, fq_max, fq_ref, density_unit, backend, T, jump)
    (; nx, nz, gx, Zm, Zw, rows, attenuation, tti, ts, F, Grec, vel, str, momentum!, stress!, iMx, iMz, Jc, Wv, dev, loc, z) = ops
    dt === nothing && (dt = ssbp_time_step(vel, str, stress!, momentum!, backend, FT))
    nt = something(nt, tmax === nothing ? nothing : round(Int, tmax / dt))
    nt === nothing && error("give the duration tmax (or nt, with dt)")
    dtT = FT(dt)
    # teleseismic wave: total-field / scattered-field source terms along the box boundary (curvilinear_staggered_teleseismic.jl)
    TS = isempty(tws) ? nothing : teleseismic_ssbp(tws[1], ops, model; absorber, na, dt, nt, tbeg, stf, density_unit, T)
    vc = attenuation ? memory_coefficients(ts, dt, FT) : nothing
    # Cerjan sponge: per step at the sides and the bottom (node distances, as curvilinear.jl; half a node for the cells)
    cj(ξ, η) = cerjan_factor(ξ, nx, na) * cerjan_factor(η, typemax(Int), na)
    sponge = nothing                                          # (vx, vz, σxx, σzz, σxz)
    if absorber === :cerjan
        gc = loc([cj(c + 0.5, b + 0.5) for c in 1:nx-1, b in 1:nz-1])
        sponge = (loc([cj(i, c + 0.5) for i in 1:nx, c in 1:nz-1]), loc([cj(c + 0.5, k) for c in 1:nx-1, k in 1:nz]), gc, gc,
                  loc([cj(i, k) for i in 1:nx, k in 1:nz]))
    end
    # points → fractional node indices (ξ, η): linear in the columns
    function xcol(x)
        gx[1] - 1e-6 <= x <= gx[end] + 1e-6 || error("the point at x = $(x / 1e3) km is outside the model")
        i0 = clamp(searchsortedlast(gx, x), 1, nx - 1)
        return i0, (x - gx[i0]) / (gx[i0+1] - gx[i0])
    end
    function locate(x, z)
        i0, t = xcol(x)
        col = [(1 - t) * Zm[i0, k] + t * Zm[i0+1, k] for k in 1:nz]
        col[1] - 1e-6 <= z <= col[end] + 1e-6 || error("the point ($(x / 1e3), $(z / 1e3)) km is outside the model")
        k0 = clamp(searchsortedlast(col, z), 1, nz - 1)
        return i0 + t, k0 + (z - col[k0]) / (col[k0+1] - col[k0])
    end
    # the grids (offset of index 1 in ξ and η, sizes): vx, vz, cells, vertices
    grids = ((0.0, nx, 0.5, nz - 1), (0.5, nx - 1, 0.0, nz), (0.5, nx - 1, 0.5, nz - 1), (0.0, nx, 0.0, nz))
    lin(p, off, m) = (j = clamp(floor(Int, p - off), 1, m - 1); t = p - off - j; (j, (1 - t, t)))
    function bilinear(g, ξ, η)
        oξ, mξ, oη, mη = grids[g]
        (i, a), (k, b) = lin(ξ, oξ, mξ), lin(η, oη, mη)
        return i, k, (a[1] * b[1], a[2] * b[1], a[1] * b[2], a[2] * b[2])
    end
    corners(i, k) = ((i, k), (i + 1, k), (i, k + 1), (i + 1, k + 1))
    forces = filter(s -> s isa ForceSource, srcs)
    moments = filter(s -> s isa MomentTensorSource, srcs)
    function source_table(list, gridsof, coef)
        tab = (g=Int32[], i=Int32[], k=Int32[], c=Float64[], n=Int32[])
        for (n, s) in enumerate(list)
            ξ, η = locate(1e3s.x, 1e3s.z)
            for (q, g) in enumerate(gridsof)
                i, k, w = bilinear(g, ξ, η)
                for (a, (ii, kk)) in enumerate(corners(i, k))
                    w[a] == 0 && continue
                    push!(tab.g, q); push!(tab.i, ii); push!(tab.k, kk); push!(tab.c, w[a] * coef(q, ii, kk)); push!(tab.n, n)
                end
            end
        end
        return tab
    end
    ft = source_table(forces, (1, 2), (q, i, k) -> q == 1 ? iMx[i, k] : iMz[i, k])
    mt = source_table(moments, (3, 4), (q, i, k) -> q == 1 ? 1 / Jc[i, k] : 1 / Wv[i, k])
    amp_f(n) = (s = forces[n]; amp_row(source_stf(s, stf), 1, 1, 1, tbeg, 1, dt, s.t0, s.trise))
    amp_m(n) = (s = moments[n]; amp_row(source_stf(s, stf), 1, dt, 1, tbeg, 0.5, dt, s.t0, s.trise))
    Wf, Wm = source_window(amp_f, length(forces), nt, dev, FT, backend), source_window(amp_m, length(moments), nt, dev, FT, backend)
    FS = (; g=dev(ft.g), i=dev(ft.i), k=dev(ft.k), c=dev(FT.(ft.c)), n=dev(ft.n), F=dev(FT[s.F[c] for s in forces, c in (1, 3)]), s=Wf.s)
    MS = (; g=dev(mt.g), i=dev(mt.i), k=dev(mt.k), c=dev(FT.(mt.c)), n=dev(mt.n), M=dev(FT[s.M0 * s.M[c] for s in moments, c in (1, 3, 5)]), s=Wm.s)
    # stations (surface stations exactly on the top row)
    nst = length(stations)
    sti, stk, stw = zeros(Int32, 4, nst), zeros(Int32, 4, nst), zeros(FT, 4, 4, nst)
    for (n, s) in enumerate(stations)
        ξ, η = s.surface ? (sum(xcol(1e3s.x)), Float64(nz)) : locate(1e3s.x, 1e3s.z)
        for g in 1:4
            i, k, w = bilinear(g, ξ, η)
            sti[g, n], stk[g, n] = i, k
            stw[g, :, n] .= w
        end
    end
    St = (; i=dev(sti), k=dev(stk), w=dev(stw))
    # stations whose interpolation reaches across the box boundary of a teleseismic wave (inside: the total field, outside:
    # the scattered one)
    if TS !== nothing
        (; i1, i2, kB) = TS.info
        χ(g, i, k) = i1 <= i <= (g in (2, 3) ? i2 - 1 : i2) && k >= kB
        for (n, s) in enumerate(stations)
            mixed(g) = length(unique(χ(g, c...) for (a, c) in enumerate(corners(sti[g, n], stk[g, n])) if stw[g, a, n] != 0)) > 1
            any(mixed, 1:4) && @warn "Station $(s.name) is within a cell of the box boundary of the TeleseismicWave: it records a mix of the total field (inside the box) and the scattered field (outside)"
        end
    end
    nrec = cld(nt, record_every)
    rec = z(nrec, 10, nst)
    acc, prev = z(2, nst), z(2, nst)
    # the velocity at the nodes (linear inter- and extrapolation of the staggered components)
    function velocity_field()
        vx, vz = Array(F.Vx), Array(F.Vz)
        ex(A, j, m) = j == 1 ? 1.5A(1) - 0.5A(2) : j == m + 1 ? 1.5A(m) - 0.5A(m - 1) : (A(j - 1) + A(j)) / 2
        v1 = [ex(c -> vx[i, c], k, nz - 1) for i in 1:nx, k in 1:nz]
        v2 = [ex(c -> vz[c, k], i, nx - 1) for i in 1:nx, k in 1:nz]
        r(A) = reshape(Float64.(A), nx, 1, nz)
        Xg = [gx[i] / 1e3 for i in 1:nx, _ in 1:1, _ in 1:nz]
        return CartData(Xg, zero(Xg), r(Zw), (; V=(r(v1), zero(r(v1)), r(v2))))
    end
    movie = (snapshot_every > 0 && callback === nothing) ? movie_paraview(name=joinpath(mkpath(snapshot_dir), "wavefield")) : nothing
    if verbose
        @printf("SeismicWavePC: PSV on a curvilinear grid, staggered SBP 2/1, %d × %d nodes (interfaces at rows %s), %d steps of %.4g s%s%s%s%s\n",
                nx, nz, isempty(rows) ? "–" : join(rows, ", "), nt, dt, attenuation ? ", attenuation" : "",
                tti ? ", TTI" : has_anisotropy(model) ? ", VTI" : "",
                absorber === :none ? "" : absorber === :cerjan ? ", absorbing sides and bottom (sponge of $na nodes)" : ", absorbing sides and bottom",
                TS === nothing ? "" : ", teleseismic wave in the box of columns $(TS.info.i1)–$(TS.info.i2), rows ≥ $(TS.info.kB)")
    end
    for it in 1:nt
        n = it - 1
        itw = n % record_every == 0 ? n ÷ record_every + 1 : 0
        itw > 0 && nst > 0 && foreach_item!(backend, ssbp_vprev!, (prev, F, St), nst)
        momentum!(dtT, true)
        TS === nothing || tfs_momentum!(backend, TS, FT(tbeg + n * dt), dtT)
        sponge === nothing || (vel[1] .*= sponge[1]; vel[2] .*= sponge[2])
        isempty(ft.g) || run_once!(backend, ssbp_force!, (F, FS, window_step!(Wf, it), dtT))
        nst > 0 && foreach_item!(backend, ssbp_record!, (rec, acc, prev, F, Grec, St, itw, dtT), nst)
        stress!(vc, dtT)
        TS === nothing || tfs_stress!(backend, TS, FT(tbeg + (n + 0.5) * dt), dtT)
        sponge === nothing || foreach((S, g) -> S .*= g, str, sponge[3:5])
        isempty(mt.g) || run_once!(backend, ssbp_moment!, (F, MS, window_step!(Wm, it)))
        if snapshot_every > 0 && n % snapshot_every == 0
            data = velocity_field()
            callback === nothing ? (movie = write_paraview(data, "wavefield_$(lpad(n, 6, '0'))"; directory=snapshot_dir, pvd=movie,
                                                            time=tbeg + n * dt, verbose=false)) : callback(data, tbeg + n * dt)
        end
        if verbose && (it % max(1, nt ÷ 10) == 0 || it == nt)
            vmax = Float64(maximum(V -> maximum(abs, V), vel))
            isfinite(vmax) || error("curvilinear grid: the simulation became unstable at step $it")
            @printf("  step %6d/%d  t = %8.4f s  max|v| = %.3e m/s\n", it, nt, tbeg + it * dt, vmax)
        end
    end
    KernelAbstractions.synchronize(backend)
    movie === nothing || movie_paraview(movie)
    verbose && @printf("  finished in %.2f s\n", time() - wall)
    traces = Float64.(Array(rec))
    return Seismograms(collect(tbeg .+ (0:nrec-1) .* (record_every * dt)), traces[:, 1:2, :], traces[:, 3:4, :],
                       traces[:, 5:7, :], traces[:, 8:10, :], collect(stations), (:x, :z), (:xx, :zz, :xz),
                       wavefield ? velocity_field() : nothing)
end

"""
    ops = ssbp_operators(model; absorber=:impedance, fq_min=0.05, fq_max=5.0, fq_ref=1.0, density_unit=:kg_m3, backend=CPU(), T=Float64, jump=0.05)

The staggered SBP 2/1 discretisation of a 2D curvilinear model (`simulate_ssbp`): the fields `F`, the coefficients of the
kernels, `momentum!(dt, damp)` (v += dt M⁻¹(-𝔅ᵀ W σ)), `stress!(vc, dt)` (σ += dt C 𝔅 v), the mesh and the norms.
"""
function ssbp_operators(model::Union{CartData,DistributedModel}; absorber=:impedance, fq_min=0.05, fq_max=5.0, fq_ref=1.0,
                        density_unit=:kg_m3, backend=CPU(), T::Type{FT}=Float64, jump=0.05) where {FT}
    absorber in (:impedance, :cerjan, :none) || error("sbp = :staggered: absorber = :impedance, :cerjan or :none")
    dev(A) = (B = KernelAbstractions.allocate(backend, eltype(A), size(A)); copyto!(B, A); B)
    loc(A) = dev(FT.(A))
    # the mesh: nodes = the vertices of the staggered grid
    if model isa CartData
        X3 = model.x.val
        nx, nz = size(X3, 1), size(X3, 3)
        all(k -> view(X3, :, 1, k) == view(X3, :, 1, 1), 1:nz) || error("curvilinear grid: the columns of the mesh must be vertical")
        gx = 1e3 .* X3[:, 1, 1]
    else
        nx, nz = length(model.x), model.nzc
        gx = 1e3 .* collect(Float64, model.x)
    end
    nx >= 3 && nz >= 3 || error("sbp = :staggered: at least 3 × 3 nodes")
    all(>(0), diff(gx)) || error("curvilinear grid: x must increase with the column index")
    Zw, f = model_columns(model, 1:nx, 1:1, 2)
    Zm = 1e3 .* Zw
    all(>(0), diff(Zm; dims=2)) || error("curvilinear grid: z must increase with the row index (and rows must not touch)")
    haskey(f, :rho) && haskey(f, :vp) && haskey(f, :vs) || error("the model needs fields rho, vp and vs")
    ρn = f.rho .* (density_unit === :g_cm3 ? 1e3 : 1.0)
    vpn, vsn = 1e3 .* f.vp, 1e3 .* f.vs
    minimum(vsn) >= 0 || error("curvilinear grids: vs >= 0 everywhere (vs = 0: fluid)")
    minimum(vpn) > 0 || error("curvilinear grids: vp > 0 everywhere: no air (vp = 0) inside the mesh, whose top is the free surface")
    qpn = haskey(f, :Qp) ? Float64.(f.Qp) : fill(Inf, nx, nz)
    qsn = haskey(f, :Qs) ? Float64.(f.Qs) : fill(Inf, nx, nz)
    attenuation = model isa CartData ? any(k -> haskey(model.fields, k) && any(isfinite, model.fields[k]), (:Qp, :Qs)) : model.attenuation
    # anisotropy: Thomsen ε, δ, γ (VTI) and the tilt θ of the symmetry axis in the x-z plane (TTI)
    haskey(f, :azimuth) && error("2D: the symmetry axis tilts in the x-z plane; give a signed `tilt` (positive towards +x), no `azimuth`")
    thomsen(k) = haskey(f, k) ? Float64.(f[k]) : zeros(nx, nz)
    tti = haskey(f, :tilt)
    εn, δn, γn = thomsen(:epsilon), thomsen(:delta), thomsen(:gamma)
    θn = tti ? deg2rad.(Float64.(f.tilt)) : zeros(nx, nz)
    ts = relaxation_times(fq_min, fq_max)
    zeta = constq_zeta(fq_min, fq_max, ts)
    # the material on either side of every node: at an interface row the side that is not the node's own from the next row
    rows, below = find_blocks(Zm, vpn, vsn; jump)
    function sides(A)
        Dn, Up = copy(A), copy(A)
        for (r, bl) in zip(rows, below), i in 1:nx
            bl[i] ? (Up[i, r] = A[i, r+1]) : (Dn[i, r] = A[i, r-1])
        end
        return Dn, Up
    end
    # (unrelaxed at fq_ref, as curvilinear.jl) 1 ρ, 2 vp, 3 vs, 4 wx, 5 wz, 6 s13, 7 C55, 8 C66, 9 τp, 10 τs, 11 the horizontal
    # qP speed, 12 θ
    function moduli(ρ, vp, vs, qp, qs, ε, δ, γ, θ)
        tp, tsv = NM * zeta / qp, vs == 0 ? 0.0 : NM * zeta / qs
        V = vti_moduli(ρ, vp, vs, ε, δ, γ, visco_chi(ts, tp, fq_ref), visco_chi(ts, tsv, fq_ref))
        return (ρ, vp, vs, V..., tp, tsv, vp * sqrt(1 + 2ε), θ)
    end
    nodes = (ρn, vpn, vsn, qpn, qsn, εn, δn, γn, θn)
    MD = moduli.(map(A -> sides(A)[1], nodes)...)
    MU = moduli.(map(A -> sides(A)[2], nodes)...)
    dn(q) = getindex.(MD, q)
    up(q) = getindex.(MU, q)
    # the cells, the vx and vz points, the vertices
    function cellv(q)
        D, U = dn(q), up(q)
        return [(U[i, c] + U[i+1, c] + D[i, c+1] + D[i+1, c+1]) / 4 for i in 1:nx-1, c in 1:nz-1]
    end
    function xptv(q)
        D, U = dn(q), up(q)
        return [(U[i, c] + D[i, c+1]) / 2 for i in 1:nx, c in 1:nz-1]
    end
    function zptv(q)
        D, U = dn(q), up(q)
        return [(D[c, k] + D[c+1, k] + U[c, k] + U[c+1, k]) / 4 for c in 1:nx-1, k in 1:nz]
    end
    # the metric: cells (exact differences), vertices (central, one-sided at the ends)
    xξc = [gx[i+1] - gx[i] for i in 1:nx-1, c in 1:nz-1]
    zξc = [(Zm[i+1, c] - Zm[i, c] + Zm[i+1, c+1] - Zm[i, c+1]) / 2 for i in 1:nx-1, c in 1:nz-1]
    zηc = [(Zm[i, c+1] - Zm[i, c] + Zm[i+1, c+1] - Zm[i+1, c]) / 2 for i in 1:nx-1, c in 1:nz-1]
    d1(v, j, n) = j == 1 ? v(2) - v(1) : j == n ? v(n) - v(n - 1) : (v(j + 1) - v(j - 1)) / 2
    xξv = [d1(q -> gx[q], i, nx) for i in 1:nx, k in 1:nz]
    zξv = [d1(q -> Zm[q, k], i, nx) for i in 1:nx, k in 1:nz]
    zηv = [d1(q -> Zm[i, q], k, nz) for i in 1:nx, k in 1:nz]
    Jc = xξc .* zηc
    minimum(Jc) > 0 && minimum(zηv) > 0 || error("curvilinear grid: the mesh folds")
    # the norms: cell areas, the dual areas of the vertices (¼ of the adjacent cells) and of the velocity points (½)
    adj(i, k) = ((a, b) for a in max(i - 1, 1):min(i, nx - 1), b in max(k - 1, 1):min(k, nz - 1))
    Wv = [sum(Jc[a, b] for (a, b) in adj(i, k)) / 4 for i in 1:nx, k in 1:nz]
    Wx = [sum(Jc[a, c] for a in max(i - 1, 1):min(i, nx - 1)) / 2 for i in 1:nx, c in 1:nz-1]
    Wz = [sum(Jc[c, b] for b in max(k - 1, 1):min(k, nz - 1)) / 2 for c in 1:nx-1, k in 1:nz]
    # C55 at the vertices: at an interface row the harmonic mean of both sides, weighted with the areas of the cells below and
    # above (Wx; σxz is continuous across the interface, the strain of the dual cell their area-weighted mean)
    wx(i, c) = 1 <= c <= nz - 1 ? Wx[i, c] : 0.0
    μd, μu = dn(7), up(7)
    muv = [ss_hmean(μd[i, k], μu[i, k], wx(i, k - 1), wx(i, k)) for i in 1:nx, k in 1:nz]
    Ac, Bc, Cc = 1 ./ xξc, -zξc ./ (xξc .* zηc), 1 ./ zηc
    Av, Bv, Cv = 1 ./ xξv, -zξv ./ (xξv .* zηv), 1 ./ zηv
    ρx, ρz = xptv(1), zptv(1)
    # impedance at the sides and the bottom (normal ≈ horizontal at the sides (exact: vertical columns), vertical at the
    # bottom): a = v ds / W (the normal speed (sides: horizontal qP) for the normal component, vs for the tangential one, half
    # a cell inside)
    ax, az = zeros(nx, nz - 1), zeros(nx - 1, nz)
    if absorber !== :none
        vpx, vhx, vsx, vpz, vsz = xptv(2), xptv(11), xptv(3), zptv(2), zptv(3)
        for c in 1:nz-1, i in (1, nx)
            ax[i, c] += vhx[i, c] * (Zm[i, c+1] - Zm[i, c]) / Wx[i, c]
        end
        for k in 1:nz, (i, ig) in ((1, 1), (nx - 1, nx))
            ds = ((k > 1 ? Zm[ig, k] - Zm[ig, k-1] : 0.0) + (k < nz ? Zm[ig, k+1] - Zm[ig, k] : 0.0)) / 2
            az[i, k] += vsz[i, k] * ds / Wz[i, k]
        end
        seg(i) = hypot(gx[i+1] - gx[i], Zm[i+1, 1] - Zm[i, 1])
        for i in 1:nx-1
            az[i, 1] += vpz[i, 1] * seg(i) / Wz[i, 1]
        end
        for i in 1:nx
            ax[i, 1] += vsx[i, 1] * ((i > 1 ? seg(i - 1) : 0.0) + (i < nx ? seg(i) : 0.0)) / 2 / Wx[i, 1]
        end
    end
    iMx, iMz = 1 ./ (ρx .* Wx), 1 ./ (ρz .* Wz)
    wxc, wzc, s13c, mu55c = cellv(4), cellv(5), cellv(6), cellv(7)
    tpc, tsc = cellv(9), cellv(10)
    # (stations: λ of vertical P waves and C55 in the cells)
    Grec = (; lam=loc(wzc .^ 2 .- 2mu55c), mu=loc(mu55c))
    # the device arrays: per kernel what it reads (Metal: 4 kB of arguments)
    metric = (; Ac=loc(Ac), Bc=loc(Bc), Cc=loc(Cc), Av=loc(Av), Bv=loc(Bv), Cv=loc(Cv))
    vti = (; wx=loc(wxc), wz=loc(wzc), s13=loc(s13c), tp=attenuation ? loc(tpc) : nothing, ts=attenuation ? loc(tsc) : nothing)
    tsv = (dn(10) .+ up(10)) ./ 2
    Gs = merge(metric, vti, (; muv=loc(muv), tsv=attenuation ? loc(tsv) : nothing))
    z(s...) = KernelAbstractions.zeros(backend, FT, s...)
    if tti
        # the rotated C55 of the cells (the parts relaxing with Qp and Qs), their J-weighted means at the vertices (C̄55). A
        # vertex whose cells all have no tilt coupling (Ĉ15 = Ĉ35 = 0, e.g. no tilt) takes C55 of the VTI form: there the
        # Ĉ55 (Πγ)² of the cells cancels, any C̄55 ≥ 0 keeps the energy form, and tilt = 0 is the VTI scheme exactly
        θc = cellv(12)
        K = [ss_tti2(sincos(θc[I])..., wxc[I], wzc[I], s13c[I], mu55c[I], 0.0, 0.0, 1.0) for I in CartesianIndices(θc)]
        Kp, Ks = [k[1][3] for k in K], [k[2][3] for k in K]
        coupled = [any(!iszero, (P[1], P[2], S[1], S[2])) for (P, S) in K]
        vti_form(i, k) = !any(coupled[a, b] for (a, b) in adj(i, k))
        J4 = Jc ./ 4
        C55 = [vti_form(i, k) ? muv[i, k] : sum(J4[a, b] * (Kp[a, b] + Ks[a, b]) for (a, b) in adj(i, k)) / Wv[i, k]
               for i in 1:nx, k in 1:nz]
        C55t = [vti_form(i, k) ? tsv[i, k] * muv[i, k] :
                sum(J4[a, b] * (tpc[a, b] * Kp[a, b] + tsc[a, b] * Ks[a, b]) for (a, b) in adj(i, k)) / Wv[i, k] for i in 1:nx, k in 1:nz]
        Gt = merge(vti, (; mu=loc(mu55c), tilt=loc(θc), Kp=loc(Kp), Ks=loc(Ks), J4=loc(J4)))
        Gv = (; C55=loc(C55), C55t=attenuation ? loc(C55t) : nothing, iWv=loc(1 ./ Wv))
        tfields = merge((; Exx=z(nx - 1, nz - 1), Ezz=z(nx - 1, nz - 1), Exz=z(nx, nz), Yxz=z(nx - 1, nz - 1)),
                        attenuation ? (; Hxz=z(nx - 1, nz - 1)) : (;))
    else
        Gt = Gv = nothing
        tfields = (;)
    end
    Gq = (; BWc=loc(Bc .* Jc), CWc=loc(Cc .* Jc), BWv=loc(Bv .* Wv), CWv=loc(Cv .* Wv))
    Gm = (; AWc=loc(Ac .* Jc), AWv=loc(Av .* Wv), iMx=loc(iMx), iMz=loc(iMz), ax=loc(ax), az=loc(az))
    mem = attenuation ? (; R11=z(NM, nx - 1, nz - 1), R22=z(NM, nx - 1, nz - 1), R12=z(NM, nx, nz)) : (;)
    F = merge((; Vx=z(nx, nz - 1), Vz=z(nx - 1, nz), Sxx=z(nx - 1, nz - 1), Szz=z(nx - 1, nz - 1), Sxz=z(nx, nz),
                 gx=z(nx, nz), gz=z(nx - 1, nz - 1), Qx=z(nx, nz), Qz=z(nx - 1, nz - 1)), mem, tfields)
    vel, str = (F.Vx, F.Vz), (F.Sxx, F.Szz, F.Sxz)
    nd = (nx, nz)
    G = (; tti, Gq, Gm, Gs, metric, Gt, Gv)
    momentum!(dtT, damp) = ssbp_momentum_on!(backend, F, G, dtT, damp, nd, nothing)
    stress!(vc, dtT) = ssbp_stress_on!(backend, F, G, vc, dtT, nd, nothing)
    return (; nx, nz, gx, Zm, Zw, rows, attenuation, tti, ts, F, G, Grec, vel, str, momentum!, stress!, iMx, iMz, Jc, Wv, dev, loc, z)
end

# The updates on a set of fields `F` (the solution, or the scratch fields of a teleseismic wave) with the coefficients `G` of
# `ssbp_operators`: on the whole grid (`R = nothing`) or on vertex ranges `R = ((lo, ndr), …)` (not overlapping).
"Launch `f(args..., i, k)` on the vertices (`cells`: the cells) of the grid of `nd` vertices, or of the ranges `R`."
ssbp_launch!(backend, f, args, nd, ::Nothing, cells) = foreach_cell!(backend, f, args, map(zero, nd), cells ? nd .- 1 : nd)
function ssbp_launch!(backend, f, args, nd, R::Tuple, cells)
    # (`foreach_region!` passes a payload per region as the last argument: here the same for all, `last(args)`)
    regions = map(((lo, ndr),) -> (lo, cells ? max.(min.(ndr, nd .- 1 .- lo), 0) : ndr, last(args)), R)
    foreach_region!(backend, f, Base.front(args), regions)
end
"v += dt M⁻¹(-𝔅ᵀ W σ) (`damp`: with the impedance terms)."
function ssbp_momentum_on!(backend, F, G, dtT, damp, nd, R)
    ssbp_launch!(backend, ssbp_q!, (F, G.Gq), nd, R, false)
    ssbp_launch!(backend, ssbp_momentum!, (F, G.Gm, dtT, damp), nd, R, false)
end
"σ += dt C 𝔅 v (memory variables if `vc !== nothing`)."
function ssbp_stress_on!(backend, F, G, vc, dtT, nd, R)
    ssbp_launch!(backend, ssbp_grad!, (F,), nd, R, false)
    if G.tti
        ssbp_launch!(backend, ssbp_strain!, (F, G.metric), nd, R, false)
        ssbp_launch!(backend, ssbp_tti_cells!, (F, G.Gt, vc, dtT), nd, R, true)
        ssbp_launch!(backend, ssbp_tti_vertices!, (F, G.Gv, vc, dtT), nd, R, false)
    else
        ssbp_launch!(backend, ssbp_stress!, (F, G.Gs, vc, dtT), nd, R, false)
    end
end
