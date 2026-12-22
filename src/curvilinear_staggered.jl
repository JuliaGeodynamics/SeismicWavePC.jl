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
"∂h/∂a, ∂h/∂b of `ss_hmean` (the transpose of its tangent: gradients)."
function ss_hmean_partials(a, b, wa, wb)
    (a <= 0 || b <= 0) && return (zero(a), zero(a))
    h = ss_hmean(a, b, wa, wb)
    return wa / a^2 * h^2 / (wa + wb), wb / b^2 * h^2 / (wa + wb)
end

"""
The node fields `(ρ, vp, vs, Qp, Qs, ε, δ, γ, θ[, φ])` (SI, angles in rad) with the perturbation `δm` of the model (Born) as
tangents (`cols(δm)`: its fields on the nodes of this process, in the units of the model; missing fields: no perturbation);
`δm === nothing`: the fields themselves.
"""
ss_tangents(nodes, ::Nothing, cols, density_unit, sz) = nodes
function ss_tangents(nodes, δm, cols, density_unit, sz)
    f = cols(δm)
    names = (:rho, :vp, :vs, :Qp, :Qs, :epsilon, :delta, :gamma, :tilt, :azimuth)
    scale = ss_units(density_unit)
    return ntuple(q -> Tan.(nodes[q], haskey(f, names[q]) ? scale[q] .* Float64.(f[names[q]]) : zeros(sz)), length(nodes))
end
"The units of the node fields of `ss_tangents` per unit of the model fields (gradients: the chain rule back to the model)."
ss_units(density_unit) = (density_unit === :g_cm3 ? 1e3 : 1.0, 1e3, 1e3, 1.0, 1.0, 1.0, 1.0, 1.0, π / 180, π / 180)

# ------------------------------------------------------------------ kernels (one point (i, k) of the vertex range nx × nz)

"∂η vx at the vertex (i, k) (`n` vertices in z) and ∂η vz in the cell (i, k), where the strain rates need them."
@inline Base.@propagate_inbounds ss_gx(Vx, i, k, n) = ss_dvc(q -> @inbounds(Vx[i, q]), k, n)
@inline Base.@propagate_inbounds ss_gz(Vz, i, k) = Vz[i, k+1] - Vz[i, k]

"The strain rates exx, ezz of the cell (i, k)."
@inline Base.@propagate_inbounds function ss_normal_strain(F, G, i, k)
    (; Vx, Vz) = F
    nz = size(Vz, 2)
    I = CartesianIndex(i, k)
    exx = G.Ac[i] * (Vx[i+1, k] - Vx[i, k]) +
          G.Bc[I] * (ss_gx(Vx, i, k, nz) + ss_gx(Vx, i + 1, k, nz) + ss_gx(Vx, i, k + 1, nz) + ss_gx(Vx, i + 1, k + 1, nz)) / 4
    return exx, G.Cc[I] * ss_gz(Vz, i, k)
end
"The engineering shear strain rate ∂z vx + ∂x vz at the vertex (i, k)."
@inline Base.@propagate_inbounds function ss_shear_strain(F, G, i, k)
    a, b, c = ss_shear_terms(F, G, i, k)
    return a + b + c
end
"Its terms at the vertex (i, k): ∂z vx, and ∂x vz in two (A ∂ξ vz, B ∂η vz; also the rotation ∂z vx - ∂x vz)."
@inline Base.@propagate_inbounds function ss_shear_terms(F, G, i, k)
    (; Vx, Vz) = F
    nx, nz = size(F.Sxz)
    I = CartesianIndex(i, k)
    return G.Cv[I] * ss_gx(Vx, i, k, nz), G.Av[i] * ss_dvc(q -> @inbounds(Vz[q, k]), i, nx),
           G.Bv[I] * ss_pcv(a -> ss_pcv(b -> @inbounds(ss_gz(Vz, a, b)), k, nz), i, nx)
end

"The stress update σ += dt C 𝔅 v (no tilt): σxx, σzz in the cells, σxz at the vertices (generalized Zener body if `vc !== nothing`)."
@inline Base.@propagate_inbounds ssbp_stress!(F, G, vc, dt, sp, i, k) = ssbp_stress_pml!(F, G, vc, dt, sp, nothing, i, k)
"The same with the strain rates stretched in a region `L` of the PML (curvilinear_staggered_pml.jl; `nothing`: not)."
@inline Base.@propagate_inbounds function ssbp_stress_pml!(F, G, vc, dt, sp, L, i, k)
    nx, nz = size(F.Sxz)
    if i < nx && k < nz
        I = CartesianIndex(i, k)
        exx, ezz = ss_normal_strain(F, G, L, i, k)
        P, S = ss_vti2(G.wx[I], G.wz[I], G.s13[I], zero(exx), exx, ezz, zero(exx))
        tp, ts = orzero(G.tp, I), orzero(G.ts, I)
        g = ss_sponge(sp, 1, i, k)
        F.Sxx[I] = (F.Sxx[I] + ss_rate(memory(F, Val(:R11)), I, P[1], S[1], tp, ts, vc, dt) * dt) * g
        F.Szz[I] = (F.Szz[I] + ss_rate(memory(F, Val(:R22)), I, P[2], S[2], tp, ts, vc, dt) * dt) * g
    end
    I = CartesianIndex(i, k)
    exz = ss_shear_strain(F, G, L, i, k)
    F.Sxz[I] = (F.Sxz[I] + ss_rate(memory(F, Val(:R12)), I, false, G.muv[I] * exz, false, orzero(G.tsv, I), vc, dt) * dt) * ss_sponge(sp, 2, i, k)
    return nothing
end

# TTI: the shear strain rates (vertices), then the cells (normal strain rates, normal stresses, cross terms), then the vertices (σxz)
"TTI: the shear strain rate exz of the vertices into `Exz` (the cells compute their normal strain rates themselves)."
@inline Base.@propagate_inbounds ssbp_strain!(F, G, i, k) = ssbp_strain_pml!(F, G, nothing, i, k)
@inline Base.@propagate_inbounds function ssbp_strain_pml!(F, G, L, i, k)
    F.Exz[i, k] = ss_shear_strain(F, G, L, i, k)
    return nothing
end
"TTI, cells: the normal stresses with the rotated stiffness of the full strain (ε_n, Πγ), and the cross terms of σxz × J/4."
@inline Base.@propagate_inbounds ssbp_tti_cells!(F, G, vc, dt, sp, i, k) = ssbp_tti_cells_pml!(F, G, vc, dt, sp, nothing, i, k)
@inline Base.@propagate_inbounds function ssbp_tti_cells_pml!(F, G, vc, dt, sp, L, i, k)
    (; Exz) = F
    I = CartesianIndex(i, k)
    γ = (Exz[i, k] + Exz[i+1, k] + Exz[i, k+1] + Exz[i+1, k+1]) / 4
    exx, ezz = ss_normal_strain(F, G, L, i, k)
    P, S = ss_cell_rates(isgeneral(G), G, I, (exx, ezz, γ))
    tp, ts = orzero(G.tp, I), orzero(G.ts, I)
    g = ss_sponge(sp, 1, i, k)
    F.Sxx[I] = (F.Sxx[I] + ss_rate(memory(F, Val(:R11)), I, P[1], S[1], tp, ts, vc, dt) * dt) * g
    F.Szz[I] = (F.Szz[I] + ss_rate(memory(F, Val(:R22)), I, P[2], S[2], tp, ts, vc, dt) * dt) * g
    kp, ks = G.Kp[I], orzero(G.Ks, I)
    F.Yxz[I] = G.J4[I] * (P[3] + S[3] - (kp + ks) * γ)
    ss_cross!(memory(F, Val(:Hxz)), I, G.J4[I] * (tp * (P[3] - kp * γ) + ts * (S[3] - ks * γ)))
    return nothing
end
"The parts P, S of the stress rate of a cell for its strain rate e: TTI (rotated VTI moduli), or a general tensor (all in P)."
@inline Base.@propagate_inbounds ss_cell_rates(::Val{false}, G, I, e) = ((sn, cs) = sincos(G.tilt[I]); ss_tti2(sn, cs, G.wx[I], G.wz[I], G.s13[I], G.mu[I], e...))
@inline Base.@propagate_inbounds ss_cell_rates(::Val{true}, G, I, e) = (cij_rate(G.cij, I, e), map(zero, e))
@inline Base.@propagate_inbounds ss_cross!(H, I, h) = (H[I] = h; nothing)
@inline ss_cross!(::Nothing, I, h) = nothing
"TTI, vertices: σxz = C̄55 γ + the cross terms of the adjacent cells / W."
@inline Base.@propagate_inbounds function ssbp_tti_vertices!(F, G, vc, dt, sp, i, k)
    nx, nz = size(F.Exz)
    I = CartesianIndex(i, k)
    γ = F.Exz[I]
    y, h = zero(γ), zero(γ)
    for b in max(k - 1, 1):min(k, nz - 1), a in max(i - 1, 1):min(i, nx - 1)
        y += F.Yxz[a, b]
        h += ss_load(memory(F, Val(:Hxz)), a, b, γ)
    end
    F.Sxz[I] = (F.Sxz[I] + ss_zener(memory(F, Val(:R12)), I, G.C55[I] * γ + y * G.iWv[I], ss_tau(G, I, γ, h), vc, dt) * dt) * ss_sponge(sp, 2, i, k)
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

"""
The Cerjan sponge factor of the point (i, k) of the `c`-th kind of an update (`sp[c]`: its factors per axis; `nothing`: no
sponge, a factor `true` that leaves the values as they are).
"""
@inline Base.@propagate_inbounds ss_sponge(sp, c, i, k) = sp[c][1][i] * sp[c][2][k]
@inline ss_sponge(::Nothing, c, i, k) = true

"The momentum update M v̇ = -𝔅ᵀ W σ, with the impedance damping `a` implicit (trapezoidal); `damp = false`: none (power iteration)."
@inline Base.@propagate_inbounds ssbp_momentum!(F, G, dt, damp, sp, i, k) = ssbp_momentum_pml!(F, G, dt, damp, sp, nothing, i, k)
"The same with the x and z parts of -𝔅ᵀ W σ stretched in a region `L` of the PML (`nothing`: not)."
@inline Base.@propagate_inbounds function ssbp_momentum_pml!(F, G, dt, damp, sp, L, i, k)
    (; Vx, Vz, Qx) = F
    nx, nz = size(Qx)
    T = eltype(Vx)
    if k < nz
        r = ss_rx(F, G, L, i, k, T)
        b = damp ? ss_edge(G.ax, i, k, nx) * dt / 2 : zero(T)
        Vx[i, k] = ((1 - b) * Vx[i, k] + dt * G.iMx[i, k] * r) / (1 + b) * ss_sponge(sp, 1, i, k)
    end
    if i < nx
        r = ss_rz(F, G, L, i, k, T)
        b = damp ? ss_edge(G.az, i, k, nx - 1) * dt / 2 : zero(T)
        Vz[i, k] = ((1 - b) * Vz[i, k] + dt * G.iMz[i, k] * r) / (1 + b) * ss_sponge(sp, 2, i, k)
    end
    return nothing
end

"-𝔅ᵀ W σ at the vx point (i, k) (`L`: a region of the PML, curvilinear_staggered_pml.jl)."
@inline Base.@propagate_inbounds function ss_rx(F, G, ::Nothing, i, k, ::Type{T}) where {T}
    (; Sxx, Qx) = F
    nx, nz = size(Qx)
    return -(ss_dcvT(a -> @inbounds(G.AWc[a, k] * Sxx[a, k]), i, nx, T) + ss_dvcT(b -> @inbounds(Qx[i, b]), k, nz, T))
end
"-𝔅ᵀ W σ at the vz point (i, k)."
@inline Base.@propagate_inbounds function ss_rz(F, G, ::Nothing, i, k, ::Type{T}) where {T}
    (; Sxz, Qz) = F
    nx, nz = size(F.Qx)
    return -(ss_dvcT(a -> @inbounds(G.AWv[a, k] * Sxz[a, k]), i, nx, T) + ss_dcvT(b -> @inbounds(Qz[i, b]), k, nz, T))
end

# Acoustic (wave = :acoustic): the P-SV layout with μ = 0, the pressure P (positive in compression) in the cells (σxx = σzz
# = -P), no σxz; Ṗ = -K (exx + ezz), M v̇ = 𝔅ₙᵀ W P (the normal-strain part of 𝔅). K: the cell modulus of the P-SV kernels.
"The pressure update P -= dt K (exx + ezz) in the cell (i, k) (`_pml!`: the strain rates stretched in a region `L` of the PML)."
@inline Base.@propagate_inbounds ssac_pressure!(F, G, dt, i, k) = ssac_pressure_pml!(F, G, dt, nothing, i, k)
@inline Base.@propagate_inbounds function ssac_pressure_pml!(F, G, dt, L, i, k)
    exx, ezz = ss_normal_strain(F, G, L, i, k)
    F.P[i, k] -= G.K[i, k] * (exx + ezz) * dt
    return nothing
end
"The load of the W-weighted pressure on ∂η vx (`Qx`, vertices): as `ssbp_q!` with σxx = -P (the sign in `ssac_momentum!`)."
@inline Base.@propagate_inbounds function ssac_q!(F, G, i, k)
    (; P, Qx) = F
    nx, nz = size(Qx)
    s = zero(eltype(Qx))
    for b in max(k - 1, 1):min(k, nz - 1), a in max(i - 1, 1):min(i, nx - 1)
        s += G.BWc[a, b] * P[a, b]
    end
    Qx[i, k] = s / 4
    return nothing
end
"The momentum update M v̇ = 𝔅ₙᵀ W P, with the impedance damping implicit (as `ssbp_momentum!`; `_pml!`: in a region `L`)."
@inline Base.@propagate_inbounds ssac_momentum!(F, G, dt, damp, i, k) = ssac_momentum_pml!(F, G, dt, damp, nothing, i, k)
@inline Base.@propagate_inbounds function ssac_momentum_pml!(F, G, dt, damp, L, i, k)
    (; Vx, Vz, Qx) = F
    nx, nz = size(Qx)
    T = eltype(Vx)
    if k < nz
        r = ssac_rx(F, G, L, i, k, T)
        d = damp ? ss_edge(G.ax, i, k, nx) * dt / 2 : zero(T)
        Vx[i, k] = ((1 - d) * Vx[i, k] + dt * G.iMx[i, k] * r) / (1 + d)
    end
    if i < nx
        r = ssac_rz(F, G, L, i, k, T)
        d = damp ? ss_edge(G.az, i, k, nx - 1) * dt / 2 : zero(T)
        Vz[i, k] = ((1 - d) * Vz[i, k] + dt * G.iMz[i, k] * r) / (1 + d)
    end
    return nothing
end
"𝔅ₙᵀ W P at the vx point (i, k) (`L`: stretched along x in a region of the PML, memory `vxx`)."
@inline Base.@propagate_inbounds function ssac_rx(F, G, ::Nothing, i, k, ::Type{T}) where {T}
    (; P, Qx) = F
    nx, nz = size(Qx)
    return ss_dcvT(a -> @inbounds(G.AWc[a, k] * P[a, k]), i, nx, T) + ss_dvcT(q -> @inbounds(Qx[i, q]), k, nz, T)
end
@inline Base.@propagate_inbounds function ssac_rx(F, G, L, i, k, ::Type{T}) where {T}
    P = F.P
    nx, nz = size(F.Qx)
    BW = L.q.BWc
    X = ss_dcvT(a -> @inbounds(G.AWc[a, k] * P[a, k]), i, nx, T) + ss_dvcT(b -> @inbounds(ss_qxx(BW, P, i, b, nx, nz)), k, nz, T)
    gx, gz = L.px[i], ss_zp(L, i, k, 0, 1)
    return ss_stretch(L.vxx, ss_mem(L, i, k), gx, gz[1], L, X)
end
"𝔅ₙᵀ W P at the vz point (i, k) (`L`: stretched along z, memory `vzz`)."
@inline Base.@propagate_inbounds function ssac_rz(F, G, ::Nothing, i, k, ::Type{T}) where {T}
    P = F.P
    return ss_dcvT(q -> @inbounds(G.CWc[i, q] * P[i, q]), k, size(F.Qx, 2), T)
end
@inline Base.@propagate_inbounds function ssac_rz(F, G, L, i, k, ::Type{T}) where {T}
    Z = ssac_rz(F, G, nothing, i, k, T)
    gx, gz = L.pxc[i], ss_zp(L, i, k, 1, 0)
    return ss_stretch(L.vzz, ss_mem(L, i, k), gz, gx[1], L, Z)
end
"The volumetric strain of the stations, -P/K."
@inline ss_strain_ac(σ, g) = (-σ[1] / g[1],)
"The source component of the moment tensor `M` on a stress field of the staggered SBP operators (`mcol`): a component, or
(acoustic) minus the mean of the diagonal components `c` (a tuple): the pressure."
ss_mcomp(M, c::Int) = M[c]
ss_mcomp(M, c::Tuple) = -sum(M[i] for i in c) / length(c)

"""
The impedance coefficients `A` (nonzero on the first and last columns and the bottom row only) as `(sides, bottom)`: the
columns 1 and n (2 × rows), the bottom row (`ss_edge`); `loc`: to the device.
"""
function ss_edges(A, loc)
    all(iszero, view(A, 2:size(A, 1)-1, 2:size(A, 2))) || error("ss_edges: nonzero impedance coefficients inside")
    return loc(A[[1, end], :]), loc(A[:, 1])
end
"The entry (i, k) of `ss_edges` (n columns; zero inside)."
@inline Base.@propagate_inbounds function ss_edge(E, i, k, n)
    s, b = E
    return i == 1 ? s[1, k] : i == n ? s[2, k] : k == 1 ? b[i] : zero(eltype(b))
end

# Sources and stations (all staggered SBP solvers; the driver `simulate_ssbp` builds the tables). Sources run in one thread
# (they are few and may share points): forces on the velocities, v += dt F s φ / M; moment tensors on the stresses (stress
# glut), σ -= M s φ / W, so that -𝔅ᵀ W σ gets the discrete -M : ∇δ. An entry: field `q`, linear index `L`, amplitude `a`
# (the interpolation weight times 1/M or 1/W times the source component), source `n`.
"Sources: `fields[q][L] += f a s(n, it)` (forces: f = dt; moment tensors: f = -1)."
Base.@propagate_inbounds function ssbp_inject!(fields, S, it, f)
    for m in 1:S.m
        fields[S.q[m]][S.L[m]] += f * S.a[m] * S.s[S.n[m], it]
    end
    return nothing
end

"""
The 2^N points of kind `t` (a grid of size `m`) around `p` (fractional node indices) as linear indices, and their
(multi)linear weights (linear extrapolation outside): sources, stations and snapshot planes.
"""
function ss_weights(m::NTuple{N,Int}, t, p) where {N}
    ax = ntuple(N) do d
        off = 0.5t[d]
        j = clamp(floor(Int, p[d] - off), 1, m[d] - 1)
        f = p[d] - off - j
        (j, (1 - f, f))
    end
    LI = LinearIndices(m)
    return [(LI[ntuple(d -> ax[d][1] + c[d], N)...], prod(ax[d][2][1+c[d]] for d in 1:N)) for c in Iterators.product(ntuple(_ -> 0:1, N)...)][:]
end
# Stations: (multi)linear interpolation (linear extrapolation half a cell to the surface) from the table `g` (the
# velocities, then the stresses, then the recording moduli): linear indices `St.L[g, :, n]` and weights `St.w[g, :, n]`.
Base.@propagate_inbounds function ss_samp(A, St, g, n)
    s = zero(eltype(A))
    for a in axes(St.w, 2)
        s += St.w[g, a, n] * A[St.L[g, a, n]]
    end
    return s
end
"v^{n-1/2} at the stations (before the momentum update of a recording step)."
Base.@propagate_inbounds function ssbp_vprev!(prev, vel, St, n)
    for c in 1:length(vel)
        prev[c, n] = ss_samp(vel[c], St, c, n)
    end
end
"As `record_cv!`: v(tₙ), u(tₙ), σⁿ and the strain (`strain(σ, moduli)`) at the recording steps; u += v^{n+1/2} dt."
Base.@propagate_inbounds function ssbp_record!(rec, acc, prev, vel, str, grec, strain::S, St, itw, dt, n) where {S}
    nv, ns = length(vel), length(str)
    if itw > 0
        σ = ntuple(c -> ss_samp(str[c], St, nv + c, n), St.ns)
        e = strain(σ, map((A, c) -> ss_samp(A, St, nv + ns + c, n), grec, ntuple(identity, Val(length(grec)))))
        for c in 1:nv
            rec[itw, c, n] = (prev[c, n] + ss_samp(vel[c], St, c, n)) / 2
            rec[itw, nv+c, n] = acc[c, n]
        end
        for c in 1:ns
            rec[itw, 2nv+c, n] = σ[c]
            rec[itw, 2nv+ns+c, n] = e[c]
        end
    end
    for c in 1:nv
        acc[c, n] += ss_samp(vel[c], St, c, n) * dt
    end
end
"The strains of the stations from the stresses: 2D P-SV (moduli λ, μ of the cells; fluids: the volumetric strain, split)."
@inline function ss_strain_psv(σ, g)
    s11, s22, s12 = σ
    l, m = g
    d = 4m * (l + m)
    return iszero(value(m)) ? ((s11 + s22) / 4l, (s11 + s22) / 4l, m) : (((l + 2m) * s11 - l * s22) / d, ((l + 2m) * s22 - l * s11) / d, s12 / (2m))
end
"3D: (xx, yy, zz, yz, xz, xy) from λ, μ of the cells."
@inline function ss_strain_3d(σ, g)
    l, m = g
    tr = (σ[1] + σ[2] + σ[3]) * l / (3l + 2m)
    ef = (σ[1] + σ[2] + σ[3]) / 9l
    return iszero(value(m)) ? (ef, ef, ef, m, m, m) : ((σ[1] - tr) / 2m, (σ[2] - tr) / 2m, (σ[3] - tr) / 2m, σ[4] / 2m, σ[5] / 2m, σ[6] / 2m)
end
"SH: εyz = σyz/(2 C44), εxy = σxy/(2 C66)."
@inline ss_strain_sh(σ, g) = (iszero(value(g[1])) ? g[1] : σ[1] / (2g[1]), iszero(value(g[2])) ? g[2] : σ[2] / (2g[2]))

# The wavefield at the nodes (callbacks, ParaView snapshots, `result.wavefield`): one `CartData` built at the setup and
# refilled at every frame (the host copies of the velocities, then the node values), without allocations.
"""
The value of the staggered component `A` (kind `t`: per axis whether its points lie between two nodes) at the node `I`, in
Float64: along each such axis the mean of the two points around the node, linear extrapolation at the ends (the last axis
outermost).
"""
@inline ss_node0(A, t, I) = @inbounds Float64(value(A[I...]))
@inline ss_node1(A, t, I) = ss_node_axis(ss_node0, A, t, I, 1)
@inline ss_node2(A, t, I) = ss_node_axis(ss_node1, A, t, I, 2)
@inline ss_node3(A, t, I) = ss_node_axis(ss_node2, A, t, I, 3)
# (one function per depth, not a recursion on Val(d): Julia 1.10 does not infer that one in 3D and allocates at every node)
@inline function ss_node_axis(g::G, A, t, I, d) where {G}
    t[d] || return g(A, t, I)
    m, j = size(A, d), I[d]                          # (m points, m + 1 nodes)
    a, b = j == 1 ? (1, 2) : j == m + 1 ? (m, m - 1) : (j - 1, j)
    ga, gb = g(A, t, Base.setindex(I, a, d)), g(A, t, Base.setindex(I, b, d))
    return j == 1 || j == m + 1 ? 1.5ga - 0.5gb : (ga + gb) / 2
end
"The node `I` of `out` from the staggered component `A` of kind `t` (`foreach_cell!`)."
@inline Base.@propagate_inbounds ss_node!(out, A, t, I::Vararg{Int,N}) where {N} = (out[I...] = (N == 2 ? ss_node2 : ss_node3)(A, t, I); nothing)

"""
    W = ssbp_wavefield(O, backend)

The wavefield of the operators `O` at the nodes: `W.data`, a `CartData` with the field `V` (three components, m/s), and
the buffers to refill it (`ssbp_wavefield!`): the velocity fields `vel`, their host copies (`host`; on the CPU the fields
themselves) and the components of `V` shaped as the grid (`nodes`; `O.fcol`: the component of each velocity field). MPI: of
the window of this process (`ssbp_wavefield_gather`).
"""
function ssbp_wavefield(O, backend)
    (; N, vel, velk, fcol, gax, Zw, off) = O
    sz = N == 3 ? size(Zw) : (size(Zw, 1), 1, size(Zw, 2))
    V = ntuple(_ -> zeros(sz), 3)
    X = [gax[1][I[1]+off[1]] / 1e3 for I in CartesianIndices(sz)]
    Y = N == 3 ? [gax[2][I[2]+off[2]] / 1e3 for I in CartesianIndices(sz)] : zeros(sz)
    data = CartData(X, Y, reshape(Float64.(Zw), sz), (; V))
    host = backend isa CPU ? nothing : map(A -> Array(A), vel)
    return (; data, vel, host, nodes=map(c -> reshape(V[c], size(Zw)), fcol), kinds=velk)
end
"""
    ssbp_wavefield!(W)

Refill `W.data` (`ssbp_wavefield`) with the current velocities and return it. The same `CartData` at every frame: valid
until the next one (copy what you keep).
"""
function ssbp_wavefield!(W)
    src = W.host === nothing ? W.vel : map(copyto!, W.host, W.vel)
    foreach((out, A, t) -> foreach_cell!(CPU(), ss_node!, (out, A, t), map(zero, size(out)), size(out)), W.nodes, src, W.kinds)
    return W.data
end
"A copy of the wavefield `W.data` (the result of a simulation); MPI (`X`): the whole one on rank 0 (`ssbp_wavefield_gather`)."
ssbp_wavefield_copy(W, ::Nothing=nothing) = (d = ssbp_wavefield!(W); CartData(d.x.val, d.y.val, d.z.val, (; V=map(copy, d.fields.V))))
ssbp_wavefield_copy(W, X) = ssbp_wavefield_gather(W, X)
"""
The wavefield of all processes (MPI; `X`: the part of this process, `ss_part`, and the global node coordinates `gax`): `W`
refilled on each (`ssbp_wavefield!`), the own nodes collected into a `CartData` of the whole mesh on rank 0 (`nothing` on the
others). Allocates.
"""
function ssbp_wavefield_gather(W, X)
    d = ssbp_wavefield!(W)
    N = length(X.gsz)
    own, off, sz = N == 3 ? (X.ownr, X.off, X.gsz) : ((X.ownr[1], 1:1, X.ownr[2]), (X.off[1], 0, X.off[2]), (X.gsz[1], 1, X.gsz[2]))
    parts = MPI.gather((map((r, o) -> r .+ o, own, off), map(V -> V[own...], d.fields.V), d.z.val[own...]), X.par.comm; root=0)
    X.par.me == 0 || return nothing
    V, Z = ntuple(_ -> zeros(sz), 3), zeros(sz)
    for (r, v, z) in parts
        foreach((A, a) -> (A[r...] .= a), V, v)
        Z[r...] .= z
    end
    x = [X.gax[1][I[1]] / 1e3 for I in CartesianIndices(sz)]
    y = N == 3 ? [X.gax[2][I[2]] / 1e3 for I in CartesianIndices(sz)] : zeros(sz)
    return CartData(x, y, Z, (; V))
end

"""
The time step of the staggered SBP solvers: 90 % of the leapfrog limit 2/√λ, λ the largest eigenvalue of
v -> M⁻¹ 𝔅ᵀ W C 𝔅 v (power iteration from a random start; the fields are zero afterwards). `X` (MPI, `nothing` on one
process): the own unknowns and the halo exchanges; the start from the global indices (`ss_noise`), the same for every
decomposition (the time step then differs in the last digits only: the sums run in another order), but not that of one
process: give `dt` for results bit for bit as one process.
"""
function ssbp_time_step(vel, str, stress!, momentum!, backend, ::Type{FT}, X=nothing) where {FT}
    if X === nothing
        rng = Random.Xoshiro(20261126)
        foreach(V -> copyto!(V, FT.(randn(rng, size(V)))), vel)
    else
        foreach((V, c) -> copyto!(V, [FT(ss_noise(c, Tuple(I) .+ X.off)) for I in CartesianIndices(V)]), vel, ntuple(identity, length(vel)))
    end
    λ = 0.0
    for _ in 1:100
        foreach(S -> fill!(S, 0), str)
        stress!(nothing, one(FT))
        ss_exchange!(X === nothing ? nothing : X.exs, backend)
        nrm0 = sqrt(ss_norm2(vel, X))
        foreach(V -> fill!(V, 0), vel)
        momentum!(one(FT), false)
        KernelAbstractions.synchronize(backend)
        ss_exchange!(X === nothing ? nothing : X.exv, backend)
        nrm = sqrt(ss_norm2(vel, X))
        λ = nrm / nrm0
        foreach(V -> V ./= FT(nrm), vel)
    end
    foreach(A -> fill!(A, 0), (vel..., str...))
    return 0.9 * 2 / sqrt(λ)
end
"Σ |A|² over the fields `A` (MPI: their own unknowns on all processes)."
ss_norm2(A, ::Nothing) = sum(V -> ss_sum2(V), A)
ss_norm2(A, X) = cv_sum(X.par, sum(V -> ss_sum2(ss_owned(V, X.ownr)), A))
# (Born, `Tan`: of the values, summed as in a simulation, so that the time step is the same; curvilinear_staggered_adjoint.jl)
ss_sum2(V) = sum(abs2, V)
"A number in [-½, ½) from the field `c` and the global index `I`: the same on every process."
ss_noise(c, I) = (hash((c, I)) >>> 11) * 2.0^-53 - 0.5

# ------------------------------------------------------------------ MPI: subdomains in x (and y in 3D); columns stay whole
# A process owns the nodes ia:ib (ja:jb) and every unknown whose index along x (y) is one of them (the points between two
# nodes: the node on their left). Its arrays hold a window of SS_PAD nodes more on the sides towards other processes and none
# at the sides of the mesh, whose local ends are then the global ones: the closures, the impedance terms and the kernels are
# those of one process. Each stage of an update runs on the own nodes ± its level (`tfs_level`: 1 for the stages that the next
# one reads next to a node, 2 for the 3D gradients), so the own unknowns are exact (the outermost computed ring may not be and
# is never read). After each update the halo exchange sets the SS_HALO indices beyond the own ones (the stages read v and σ
# up to 2 beyond); the pad keeps the computed rings away from the closures of the local ends (local indices 1, 2, N - 1, N).
"Nodes of the window of a process beyond its own ones towards another process (MPI)."
const SS_PAD = 4
"Indices of every field exchanged beyond the own ones (MPI)."
const SS_HALO = 3

"The ranges of the stages of a process (MPI) per level (`tfs_level` + 1): `(lo, ndr)` of the vertices `v` and of the cells `c`."
struct SSOwn{V,C}
    v::V
    c::C
end
ssbp_launch!(backend, f, args, nd, R::SSOwn, cells) = foreach_cell!(backend, f, args, (cells ? R.c : R.v)[tfs_level(f)+1]...)

"""
The part of a mesh of `gsz` nodes (the last axis vertical) of this process (`par`: `cv_mpi`, `nothing`: one process): the
window `win` of its arrays (global node ranges), the offsets `off` (local = global - off), its own nodes `ownr` (local ranges;
the vertical axis whole), the ranges of the stages `own` (`SSOwn`), and per split axis whether the window starts (ends) at
the side of the mesh (`ends`). One process: the whole mesh, `ownr = own = nothing`.
"""
function ss_part(par, gsz)
    N = length(gsz)
    rs = ntuple(d -> d < N && par !== nothing ? part_range(gsz[d], par.dims[d], par.coords[d]) : 1:gsz[d], N)
    par === nothing || all(d -> fld(gsz[d], par.dims[d]) >= 8, 1:N-1) ||          # (the shortest part: on every process)
        error("sbp = :staggered: too many processes for $(join(gsz, " × ")) nodes (at least 8 nodes per process in x and y)")
    win = ntuple(d -> d < N ? (max(1, first(rs[d]) - SS_PAD):min(gsz[d], last(rs[d]) + SS_PAD)) : 1:gsz[d], N)
    off = map(w -> first(w) - 1, win)
    nd = map(length, win)
    ownr = map((r, o) -> r .- o, rs, off)
    lev(l) = ntuple(d -> d < N ? (max(1, first(ownr[d]) - l):min(nd[d], last(ownr[d]) + l)) : 1:nd[d], N)
    reg(l, cells) = (lo = first.(lev(l)) .- 1; (lo, cells ? max.(min.(length.(lev(l)), nd .- 1 .- lo), 0) : length.(lev(l))))
    own = par === nothing ? nothing : SSOwn(ntuple(l -> reg(l - 1, false), TFS_H), ntuple(l -> reg(l - 1, true), TFS_H))
    ends = ntuple(d -> (first(win[d]) == 1, last(win[d]) == gsz[d]), N - 1)
    return (; par, win, off, gsz=Tuple(gsz), ownr=par === nothing ? nothing : ownr, own, ends)
end
"""
Run the checks `f()` on every process (MPI: an error on one is raised on all, with the message of the first process that
has one, so that none waits for the others).
"""
function ss_collective(f, par)
    par === nothing && return f()
    val, msg = try
        f(), nothing
    catch e
        e isa ErrorException || rethrow()
        nothing, e.msg
    end
    m = cv_max(par, msg === nothing ? typemin(Int) : -par.me)   # (minus the first rank with an error)
    m == typemin(Int) || error(MPI.bcast(msg, -m, par.comm))
    return val
end
"The checks of the mesh and the material on the window of this process (MPI: raised on all processes, `ss_collective`)."
function ss_window_checks(Zm, vsn, vpn, par)
    ss_collective(par) do
        all(>(0), diff(Zm; dims=ndims(Zm))) || error("curvilinear grid: z must increase with the row index (and rows must not touch)")
        minimum(vsn) >= 0 || error("curvilinear grids: vs >= 0 everywhere (vs = 0: fluid)")
        minimum(vpn) > 0 || error("curvilinear grids: vp > 0 everywhere: no air (vp = 0) inside the mesh, whose top is the free surface")
    end
end
"The local indices 1 and `n` along the split axis `d` of the part `p` (`ss_part`) that are sides of the mesh (the impedance)."
ss_ends(p, d, n) = Tuple(i for (i, e) in zip((1, n), p.ends[d]) if e)
"The own unknowns of `V` (`ownr`: the own nodes, `ss_part`; `nothing`: all)."
ss_owned(V, ::Nothing) = V
ss_owned(V, ownr) = view(V, map((r, n) -> first(r):min(last(r), n), ownr, size(V))...)
"Is the unknown with the global index `I` (a tuple) one of this process (`O`: the operators, `ss_part`)?"
ss_mine(O, I) = O.ownr === nothing || all(d -> I[d] - O.off[d] in O.ownr[d], 1:length(I)-1)
"""
The weights `ss_weights` of the point `p` (global fractional node indices) on the grid of kind `t` of the part `O` (global
nodes `O.gsz`, local `sz`, offsets `O.off`): (local linear index, weight, global index).
"""
function ss_weights_at(O, sz, t, p)
    N = length(sz)
    gk = ntuple(d -> O.gsz[d] - t[d], N)
    CI, LI = CartesianIndices(gk), LinearIndices(ntuple(d -> sz[d] - t[d], N))
    return [(LI[(Tuple(CI[L]) .- O.off)...], w, Tuple(CI[L])) for (L, w) in ss_weights(gk, t, p)]
end

"""
    ex = ss_exchanger(par, backend, arrays, ownr)

The halo exchange of the staggered SBP solvers (MPI; `nothing` on one process): `cv_exchange!` of the `arrays` (each a set
of its own: their sizes differ by kind), along each split axis the SS_HALO indices beyond the own nodes `ownr` (`ss_part`)
from the neighbours. Corners: x first, then y over the whole width (as `cv_exchanger`).
"""
function ss_exchanger(par, backend, arrays, ownr; hostcopy=nothing)
    par === nothing && return nothing
    hostcopy = something(hostcopy, !(par.gpu_aware || backend isa CPU))
    h, FT, N = SS_HALO, eltype(first(arrays)), ndims(first(arrays))
    dirs = ntuple(length(par.dims)) do a
        ndrs = map(A -> ntuple(d -> d == a ? h : size(A, d), N), arrays)
        offs = cumsum((0, map(prod, ndrs)...))
        at(o) = ntuple(d -> d == a ? o : 0, N)
        oa, ob = first(ownr[a]), last(ownr[a])
        # left and right: the slabs sent (the outermost own indices) and received (beyond them); tag 1: a message going left
        sides = map(par.nb[a], (oa - 1, ob - h), (oa - 1 - h, ob), (1, 0), (0, 1)) do nbr, so, ro, stag, rtag
            len = nbr == MPI.PROC_NULL ? 0 : offs[end]
            send, recv = KernelAbstractions.allocate(backend, FT, len), KernelAbstractions.allocate(backend, FT, len)
            hostcopy || applicable(MPI.Buffer, send) ||
                error("SWPC_GPUAWARE_MPI=1: MPI.jl cannot send from a $(typeof(send)) (no MPI.Buffer for it); unset the variable")
            msend, mrecv = hostcopy ? (Vector{FT}(undef, len), Vector{FT}(undef, len)) : (send, recv)
            (; nbr, stag, rtag, send, recv, msend, mrecv, sbuf=MPI.Buffer(msend), rbuf=MPI.Buffer(mrecv),
               blk=map((off, ndr) -> (; off, slo=at(so), rlo=at(ro), ndr), Base.front(offs), ndrs))
        end
        (; sides)
    end
    return (; par, backend, sets=map(A -> (A,), arrays), dirs, hostcopy, reqs=MPI.UnsafeMultiRequest(4))
end
"The halo exchange `ex` (`ss_exchanger`) after the kernels of `backend` (`nothing`: one process)."
ss_exchange!(::Nothing, backend) = nothing
ss_exchange!(ex, backend) = (KernelAbstractions.synchronize(backend); cv_exchange!(ex))

"""
Checkpoints of the staggered SBP solvers: the state (the fields `names` of `F`: velocities, stresses, memory
variables; and `extra`, e.g. the recording), the file `checkpoint.jls` and the first step (`restart`: from the file).
`meta`: the time step and the start time, stored with the state and compared at a restart (the tables of a teleseismic wave depend on them).
`guard`: the guard of the PML (`ss_pml_guard`; `nothing`: none), its reference restored with the state.
"""
function ssbp_checkpoint(F, names, extra, checkpoint, restart, nt, verbose, meta, guard)
    ckp = checkpoint === nothing ? nothing : "$checkpoint.jls"
    restart && (ckp === nothing || !isfile(ckp)) && error("restart = true needs the checkpoint file $ckp")
    state = (map(k -> getfield(F, k), names)..., extra...)
    it0 = restart ? load_state!(state, ckp, nt; meta, aux=guard === nothing ? nothing : a -> ss_guard_restore!(guard, a)) + 1 : 1
    restart && verbose && @printf("  restart from step %d\n", it0 - 1)
    return ckp, state, it0
end
"""
A restart (MPI): the checkpoint files of all processes hold the same step `it0 - 1` (a run killed while they were written
may leave files of different steps).
"""
ss_same_step(::Nothing, it0) = nothing
function ss_same_step(par, it0)
    lo, hi = -cv_max(par, -it0), cv_max(par, it0)
    lo == hi || error("restart: the checkpoint files of the processes hold different steps ($(lo - 1) to $(hi - 1)); restart from files of one step, or start again")
    return nothing
end
"Write the checkpoint after step `it` (every `every` steps, not after the last; `guard`: the reference of the guard of the PML too)."
function ssbp_save(ckp, state, it, nt, every, backend, meta, guard)
    (ckp === nothing || every <= 0 || it % every != 0 || it >= nt) && return nothing
    KernelAbstractions.synchronize(backend)
    save_state(ckp, it, nt, state; meta, aux=ss_guard_state(guard))
end

"""
The elastic medium (ρ, λ, μ) at the nodes in g/cm³ and GPa (the units of the plane files, as the Cartesian solver), the mean
of both sides (`dn(q)`, `up(q)`: ρ, vp, vs in SI for q = 1, 2, 3): snapshot planes.
"""
function ss_nodemed(dn, up)
    mu(S) = S(1) .* S(3) .^ 2 .* 1e-9
    lam(S) = S(1) .* S(2) .^ 2 .* 1e-9 .- 2 .* mu(S)
    return (; rho=(dn(1) .+ up(1)) ./ 2e3, lambda=(lam(dn) .+ lam(up)) ./ 2, mu=(mu(dn) .+ mu(up)) ./ 2)
end

# ------------------------------------------------------------------ the solver

"""
    simulate_ssbp(model; dims = 2, wave = :psv, ...)

2D (P-SV or SH) or 3D (`dims = 3`) on a deformed `CartData` (or `DistributedModel`) with the staggered SBP
2/1 operators: called by [`simulate_curvilinear`](@ref) and `simulate_curvilinear3d` for `sbp = :staggered` (see the top of
curvilinear_staggered.jl). The mesh: vertical columns, x (and y) and z increasing with the indices (any spacing; a uniform
one from `curvilinear_mesh(...; sbp = :staggered)`). Absorbers `:impedance`, `:cerjan`, `:pml` and `:mpml` (experimental,
see curvilinear_staggered_pml.jl), `:none`; attenuation; VTI and
TTI anisotropy (fields `epsilon`, `delta`, `gamma`, `tilt`, 3D `azimuth`); force and moment-tensor sources, and a
`TeleseismicWave` (2D P-SV `:p` or `:sv`, 2D SH `:sh`, 3D any; see curvilinear_staggered_teleseismic.jl); stations; the wavefield, snapshots
(`snapshot_every`, `callback`), snapshot planes (`snapshots`) and checkpoints (`checkpoint`, `checkpoint_every`, `restart`).
MPI (`nproc` processes along x, `(npx, npy)` in 3D; see `ss_part`).

The operators (`ssbp_operators`, `ssbp_sh_operators`, `ssbp3_operators`) describe their layout: the grids of the fields
(kind t: per axis whether a point lies between two nodes), the force and moment components on each field and the 1/mass,
1/W of their points, and what the stations record. This driver does the rest the same way for all of them.
"""
function simulate_ssbp(model; driver=nothing, kw...)
    driver === nothing || return drive_ssbp(driver, model; kw...)            # (Born modelling, misfit gradients)
    P = ssbp_setup(model; kw...)
    ssbp_steps!(P, P.it0:P.nt)
    return ssbp_finish(P)
end
"The setup of `simulate_ssbp` (same keywords): the operators, the sources and stations, the outputs; `P` for `ssbp_steps!`."
function ssbp_setup(model::Union{CartData,DistributedModel}; dims=2, wave=:psv, nproc=1, dt, nt, tmax, sources, stations, stf, tbeg,
                    absorber, na, fq_min, fq_max, fq_ref, record_every, density_unit, snapshot_every, snapshot_dir, callback,
                    snapshots, checkpoint, checkpoint_every, restart, backend, T::Type{FT}, verbose, wavefield, jump, δm=nothing,
                    tilted=false, adjoint=false, mpml_ratio=0.1) where {FT}
    srcs = sources isa AbstractVector ? sources : [sources]
    all(s -> s isa Union{MomentTensorSource,ForceSource,TeleseismicWave}, srcs) ||
        error("sbp = :staggered: MomentTensorSource, ForceSource and TeleseismicWave")
    tws = filter(s -> s isa TeleseismicWave, srcs)
    length(tws) <= 1 || error("sbp = :staggered: one TeleseismicWave at a time")
    # (the PML: the highest frequency of the sources, also of a teleseismic wave, as the collocated solver; none: fq_max)
    fcut = absorber in (:pml, :mpml) ? (isempty(srcs) ? Float64(fq_max) : maximum(s -> 1 / s.trise, srcs)) : 0.0
    srcs = filter(s -> !(s isa TeleseismicWave), srcs)  # (point sources)
    absorber === :mpml && !(0 <= mpml_ratio <= 1) && error("mpml_ratio must be between 0 and 1, got $mpml_ratio")
    wall = time()
    # MPI: subdomains in x (and y), `ss_part`
    par = cv_mpi(nproc, dims - 1)
    me = par === nothing ? 0 : par.me
    verbose = verbose && me == 0
    kw = (; absorber, na, fq_min, fq_max, fq_ref, density_unit, backend, T, jump, par, δm, tilted)
    O = dims == 3 ? ssbp3_operators(model; kw..., acoustic=wave === :acoustic) : wave === :sh ? ssbp_sh_operators(model; kw...) :
        wave === :acoustic ? ssbp_acoustic_operators(model; kw...) : ssbp_operators(model; kw...)
    (; N, gax, Zm, F, vel, str, momentum!, stress!, off, gsz, ownr) = O
    sz = size(Zm)                                    # (the local nodes; global: gsz)
    exv, exs = ss_exchanger(par, backend, vel, ownr), ss_exchanger(par, backend, str, ownr)
    X = par === nothing ? nothing : (; par, ownr, off, gsz, gax, exv, exs)
    Δt = dt === nothing ? ssbp_time_step(vel, str, stress!, momentum!, backend, FT, X) : Float64(dt)   # (not reassigned: typed in the closures)
    nt = something(nt, tmax === nothing ? nothing : round(Int, tmax / Δt))
    nt === nothing && error("give the duration tmax (or nt, with dt)")
    dtT = FT(Δt)
    # PML (curvilinear_staggered_pml.jl): the updates on its regions, with its memory variables (the time step above and the
    # source terms of a teleseismic wave take the operators without it)
    pml = absorber in (:pml, :mpml) ? ssbp_pml(O, na, absorber === :mpml ? mpml_ratio : 0.0, fcut, dtT) : nothing
    mom!, str! = pml === nothing ? (momentum!, stress!) : O.ranges(pml.R)
    # teleseismic wave: total-field / scattered-field source terms along the box boundary (curvilinear_staggered_teleseismic.jl)
    # (gradients, 3D: the scratch fields on the whole grid, `scratch = :full`, which the adjoint of the source terms takes)
    tfk = N == 3 ? (; scratch=adjoint ? :full : :strips) : (;)
    TS = isempty(tws) ? nothing : (N == 3 ? teleseismic_ssbp3 : teleseismic_ssbp)(tws[1], O, model; absorber, na, dt=Δt, nt, tbeg, stf, density_unit, T, tfk...)
    tfs_m!, tfs_s! = N == 3 ? (tfs3_momentum!, tfs3_stress!) : (tfs_momentum!, tfs_stress!)
    vc = O.attenuation ? memory_coefficients(O.ts, Δt, FT) : nothing
    kdims(t) = ntuple(d -> sz[d] - t[d], N)
    # Cerjan sponge (node distances to the sides and the bottom (global indices); half a node for the points between nodes)
    cf(x, d) = cerjan_factor(x, d == N ? typemax(Int) : gsz[d], na)
    sponge_of(t) = O.dev(ss_sponge(FT, kdims(t), t, off, gsz, na))
    # (operators with `ksponge` apply it in their kernels, as factors per axis (the same product); else per point after them)
    sponge1(t) = ntuple(d -> O.loc([cf(j + off[d] + 0.5t[d], d) for j in 1:kdims(t)[d]]), N)
    cerjan = absorber === :cerjan
    spm, sps = cerjan && O.ksponge !== nothing ? O.ksponge(sponge1) : (nothing, nothing)
    sponge = cerjan && O.ksponge === nothing ? (map(sponge_of, O.velk), map(sponge_of, O.strk)) : nothing
    # points → fractional node indices (ξ, [ψ,] η), global: linear in the columns (MPI: those of the window of this process)
    function axcol(g, x, name)
        g[1] - 1e-6 <= x <= g[end] + 1e-6 || error("the point at $name = $(x / 1e3) km is outside the model")
        i0 = clamp(searchsortedlast(g, x), 1, length(g) - 1)
        return i0, (x - g[i0]) / (g[i0+1] - g[i0])
    end
    horizontal(s) = N == 3 ? (axcol(gax[1], 1e3s.x, "x"), axcol(gax[2], 1e3s.y, "y")) : (axcol(gax[1], 1e3s.x, "x"),)
    function column(h)
        if N == 3
            ((i0, a), (j0, b)) = h
            i, j = i0 - off[1], j0 - off[2]
            return [(1 - a) * (1 - b) * Zm[i, j, k] + a * (1 - b) * Zm[i+1, j, k] + (1 - a) * b * Zm[i, j+1, k] + a * b * Zm[i+1, j+1, k] for k in 1:sz[N]]
        else
            ((i0, a),) = h
            i = i0 - off[1]
            return [(1 - a) * Zm[i, k] + a * Zm[i+1, k] for k in 1:sz[N]]
        end
    end
    function locate(s)
        h = horizontal(s)
        z = 1e3s.z
        col = column(h)
        col[1] - 1e-6 <= z <= col[end] + 1e-6 || error("the point ($(s.x), $(s.y), $(s.z)) km is outside the model")
        k0 = clamp(searchsortedlast(col, z), 1, sz[N] - 1)
        return (map(sum, h)..., k0 + (z - col[k0]) / (col[k0+1] - col[k0]))
    end
    # (MPI: the horizontal position of a point within the own nodes, or within one node of them: its entries may be own)
    # (a point up to 1 μm beyond the first or last node, which `axcol` accepts: at that node)
    # (the location gradients: is a point, a source shifted by a little, in the model, one process?)
    function inside(s)
        all(((g, x),) -> g[1] - 1e-6 <= x <= g[end] + 1e-6, zip(gax, N == 3 ? (1e3s.x, 1e3s.y) : (1e3s.x,))) || return false
        col = column(horizontal(s))
        return col[1] - 1e-6 <= 1e3s.z <= col[end] + 1e-6
    end
    within(h, m) = all(d -> first(ownr[d]) + off[d] - m <= clamp(sum(h[d]), 1, gsz[d]) < last(ownr[d]) + off[d] + 1 + m, 1:N-1)
    weights(t, p) = ss_weights_at(O, sz, t, p)
    forces = ForceSource[s for s in srcs if s isa ForceSource]                       # (typed: the source windows)
    moments = MomentTensorSource[s for s in srcs if s isa MomentTensorSource]
    "the source entries: field q, linear index, amplitude (weight × 1/mass or 1/W × the source component), source (MPI: the own ones)"
    # (on the host; `d`: the sources shifted by d [km], or the source n by d(n): the gradients with respect to their location)
    function source_table(list, kinds, amp; d=(0.0, 0.0, 0.0))
        tab = (q=Int32[], L=Int32[], a=eltype(O.iM[1])[], n=Int32[])          # (Born: a carries the tangent of 1/M)
        for (n, s) in enumerate(list)
            dn = d isa Tuple ? d : d(n)
            sd = (; x=s.x + dn[1], y=s.y + dn[2], z=s.z + dn[3])
            ownr === nothing || within(horizontal(sd), 1) || continue
            p = locate(sd)
            for q in eachindex(kinds), (L, w, I) in weights(kinds[q], p)
                a = w * amp(s, q, L)
                (a == 0 || !ss_mine(O, I)) && continue
                push!(tab.q, q); push!(tab.L, L); push!(tab.a, a); push!(tab.n, n)
            end
        end
        return tab
    end
    device_table(tab) = (; q=O.dev(tab.q), L=O.dev(tab.L), a=O.dev(FT.(tab.a)), n=O.dev(tab.n), m=length(tab.q))
    # (MPI: a point outside the model at depth is found by the processes near it only; their error on all)
    ft, mt = ss_collective(par) do
        (device_table(source_table(forces, O.velk, (s, q, L) -> s.F[O.fcol[q]] * O.iM[q][L])),
         device_table(source_table(moments, O.strk, (s, q, L) -> s.M0 * ss_mcomp(s.M, O.mcol[q]) * O.iW[q][L])))
    end
    amp_f(n) = (s = forces[n]; amp_row(source_stf(s, stf), 1, 1, 1, tbeg, 1, Δt, s.t0, s.trise))
    amp_m(n) = (s = moments[n]; amp_row(source_stf(s, stf), 1, Δt, 1, tbeg, 0.5, Δt, s.t0, s.trise))
    Wf, Wm = source_window(amp_f, length(forces), nt, O.dev, FT, backend), source_window(amp_m, length(moments), nt, O.dev, FT, backend)
    FS, MS = merge(ft, (; s=Wf.s)), merge(mt, (; s=Wm.s))
    # (the guard of the PML, `ss_pml_guard`: the end of the source terms)
    pmlg = pml === nothing ? nothing :
           (; absorber, E=Ref(0.0), frozen=Ref(false), tact=ss_sources_end(amp_f, length(forces), amp_m, length(moments), nt, tbeg, Δt, TS),
            iM=Tuple(getfield(O.G.Gm, k) for k in keys(O.G.Gm) if startswith(string(k), "iM")))   # (1/M of the velocities, in their order)
    # stations (surface stations exactly on the top row): the tables of the velocities, stresses and recording moduli. MPI: a
    # station is recorded by the owner of the node below its position (its points: within one node of the own ones)
    ownst = [n for (n, s) in enumerate(stations) if ownr === nothing || within(horizontal(s), 0)]
    nst = length(ownst)
    par === nothing || cv_sum(par, nst) == length(stations) || error("sbp = :staggered: not every station has one process (MPI)")
    kinds = (O.velk..., O.strk..., O.greck...)
    nb = 2^N
    stL, stw = zeros(Int32, length(kinds), nb, nst), zeros(FT, length(kinds), nb, nst)
    ss_collective(par) do
        for (n, s) in enumerate(stations[ownst])
            p = s.surface ? (map(sum, horizontal(s))..., Float64(sz[N])) : locate(s)
            for (g, t) in enumerate(kinds), (a, (L, w, _)) in enumerate(weights(t, p))
                stL[g, a, n], stw[g, a, n] = L, w
            end
        end
    end
    nv, ns = length(vel), length(str)
    St = (; L=O.dev(stL), w=O.dev(stw), nv=Val(nv), ns=Val(ns))
    # stations whose interpolation reaches across the box boundary of a teleseismic wave (inside: the total field, outside:
    # the scattered one)
    if TS !== nothing
        (; i1, i2, kB) = TS.info
        j1, j2 = N == 3 ? (TS.info.j1, TS.info.j2) : (0, 0)
        χ(t, L) = (I = Tuple(CartesianIndices(kdims(t))[L]) .+ off; i1 <= I[1] <= i2 - t[1] && (N == 2 || j1 <= I[2] <= j2 - t[2]) && I[N] >= kB)
        for (n, s) in enumerate(stations[ownst])
            mixed(g) = length(unique(χ(kinds[g], stL[g, a, n]) for a in 1:nb if stw[g, a, n] != 0)) > 1
            any(mixed, 1:nv+ns) && @warn "Station $(s.name) is within a cell of the box boundary of the TeleseismicWave: it records a mix of the total field (inside the box) and the scattered field (outside)"
        end
    end
    nrec = cld(nt, record_every)
    rec = O.z(nrec, 2nv + 2ns, nst)
    acc, prev = O.z(nv, nst), O.z(nv, nst)
    WF = ssbp_wavefield(O, backend)
    # netCDF planes (curvilinear_staggered_snapshots.jl); the ParaView frames without them (rank 0), or to the callback
    planes = snapshots === nothing ? nothing : setup_planes_ssbp(snapshots, O, snapshot_dir; restart)
    movie = (snapshot_every > 0 && callback === nothing && planes === nothing && me == 0) ? movie_paraview(name=joinpath(mkpath(snapshot_dir), "wavefield")) : nothing
    if verbose
        @printf("SeismicWavePC: %s on a curvilinear grid, staggered SBP 2/1, %s nodes (interfaces at rows %s)%s, %d steps of %.4g s%s%s%s%s\n",
                wave === :acoustic ? "acoustic $(N)D" : N == 3 ? "3D" : uppercase(string(wave)), join(gsz, " × "), isempty(O.rows) ? "–" : join(O.rows, ", "),
                par === nothing ? "" : " on $(join(par.dims, " × ")) processes", nt, Δt,
                O.attenuation ? ", attenuation" : "", O.general ? ", general elastic tensor" : O.tti ? ", TTI" : has_anisotropy(model) ? ", VTI" : "",
                absorber === :none ? "" :
                absorber === :cerjan ? ", absorbing sides and bottom (sponge of $na nodes)" :
                absorber in (:pml, :mpml) ? ", absorbing sides and bottom ($(absorber === :mpml ? "M-PML, ratio $mpml_ratio" : "PML") of $na nodes)" :
                ", absorbing sides and bottom",
                TS === nothing ? "" : ", teleseismic wave in the box of columns $(TS.info.i1)–$(TS.info.i2)" *
                                      (N == 3 ? " × $(TS.info.j1)–$(TS.info.j2)" : "") * ", rows ≥ $(TS.info.kB)")
    end
    ckmeta = (; dt=Δt, tbeg=Float64(tbeg))
    pstate = (planes === nothing ? () : Tuple(Iterators.flatten((p.U, p.PK) for p in planes.list)))..., (pml === nothing ? () : pml.state)...
    # (MPI: a checkpoint file per process)
    ckname = par === nothing || checkpoint === nothing ? checkpoint : "$(checkpoint)_rank$me"
    # (MPI: a missing or unreadable file of one process raises the error on all, and their steps must agree)
    ckp, state, it0 = ss_collective(() -> ssbp_checkpoint(F, O.ckfields, (rec, acc, prev, pstate...), ckname, restart, nt, verbose, ckmeta, pmlg), par)
    restart && ss_same_step(par, it0)
    # everything the time steps need (`ssbp_steps!`, behind this function barrier: concretely typed)
    # (MPI: a process without source terms of the teleseismic wave, `active`, skips them)
    return (; backend, momentum! = mom!, stress! = str!, pml=pmlg, every=max(1, nt ÷ 50), dtgiven=dt !== nothing, vel, str, TS=TS === nothing || !TS.active ? nothing : TS, tfs_m!,
            tfs_s!, sponge, spm, sps, vc, dt=Δt, dtT,
            tbeg=Float64(tbeg), nt=Int(nt), it0, FS, Wf, MS, Wm, nst, St, rec, acc, prev, grec=O.grec, rec_strain=O.rec_strain,
            record_every, snapshot_every, snapshot_dir, callback, movie, WF, planes, ckp, state, ckmeta, checkpoint_every, verbose, wall,
            par, X, exv, exs, ownr, F, ckfields=O.ckfields,
            # (gradients, `adjoint`: the operators, the source tables and amplitudes; else not kept, they hold the host arrays of the setup)
            ops=adjoint ? O : nothing,
            srcs=adjoint ? (; all=sources isa AbstractVector ? sources : [sources], forces, moments, source_table, device_table, amp_f, amp_m, stf, inside) : nothing,
            # (the result)
            nrec, nv, ns, stations, ownst, vnames=O.vnames, snames=O.snames, wavefield)
end

"""
The factors of the Cerjan sponge (`na` nodes, `cerjan_factor`) at the points of kind t (`sz` of them) of the window at the
offset `off` of a grid of `gsz` nodes (the top does not absorb), in the number type `FT`: per point, threaded.
"""
function ss_sponge(::Type{FT}, sz, t, off, gsz, na) where {FT}
    N = length(sz)
    A = zeros(FT, sz)
    Threads.@threads for I in CartesianIndices(A)
        @inbounds A[I] = FT(prod(cerjan_factor(I[d] + off[d] + 0.5t[d], d == N ? typemax(Int) : gsz[d], na) for d in 1:N))
    end
    return A
end

"""
    ssbp_steps!(P, its)

The time steps `its` of the staggered SBP solvers (`P`: `ssbp_setup`): the leapfrog of v and σ, the source terms of a
teleseismic wave, the sponge, the sources, the halo exchanges (MPI), the stations, snapshot planes, frames of the wavefield
and checkpoints.
"""
function ssbp_steps!(P, its)
    (; backend, momentum!, stress!, vel, str, TS, sponge, spm, sps, vc, dt, dtT, tbeg, FS, MS, nst, St, rec, acc, prev, record_every) = P
    for it in its
        n = it - 1
        itw = n % record_every == 0 ? n ÷ record_every + 1 : 0
        itw > 0 && nst > 0 && foreach_item!(backend, ssbp_vprev!, (prev, vel, St), nst)
        momentum!(dtT, true, spm)
        TS === nothing || P.tfs_m!(backend, TS, tbeg + n * dt, dtT)
        ssbp_sponge!(vel, sponge, Val(1))
        FS.m > 0 && run_once!(backend, ssbp_inject!, (vel, FS, window_step!(P.Wf, it), dtT))
        ss_exchange!(P.exv, backend)
        nst > 0 && foreach_item!(backend, ssbp_record!, (rec, acc, prev, vel, str, P.grec, P.rec_strain, St, itw, dtT), nst)
        stress!(vc, dtT, sps)
        TS === nothing || P.tfs_s!(backend, TS, tbeg + (n + 0.5) * dt, dtT)
        ssbp_sponge!(str, sponge, Val(2))
        MS.m > 0 && run_once!(backend, ssbp_inject!, (str, MS, window_step!(P.Wm, it), -one(dtT)))
        ss_exchange!(P.exs, backend)
        P.planes === nothing || ssbp_planes!(P.planes, P, n)
        P.snapshot_every > 0 && n % P.snapshot_every == 0 && (P.planes === nothing || P.callback !== nothing) && ssbp_frame(P, n)
        ssbp_save(P.ckp, P.state, it, P.nt, P.checkpoint_every, backend, P.ckmeta, P.pml)
        (it % P.every == 0 || it == P.nt) && ssbp_progress(P, it)
    end
    return nothing
end
"The Cerjan sponge on the fields `A` (`sponge[s]`: their factors; `nothing`: none)."
ssbp_sponge!(A, ::Nothing, ::Val) = nothing
ssbp_sponge!(A, sponge::Tuple, ::Val{s}) where {s} = (map((V, g) -> (V .*= g; nothing), A, sponge[s]); nothing)
"A frame of the wavefield after step `n`: to the callback, or to the ParaView movie (MPI: collected on rank 0)."
function ssbp_frame(P, n)
    data = P.X === nothing ? ssbp_wavefield!(P.WF) : ssbp_wavefield_gather(P.WF, P.X)
    data === nothing && return nothing
    t = P.tbeg + n * P.dt
    if P.callback === nothing
        write_paraview(data, "wavefield_$(lpad(n, 6, '0'))"; directory=P.snapshot_dir, pvd=P.movie, time=t, verbose=false)
    else
        P.callback(data, t)
    end
    return nothing
end
"""
The checks every `P.every` steps (about 50 per run, every absorber): the velocities are finite (an error otherwise), the guard
of the PML (`ss_pml_guard`); `verbose`: a progress line every fifth check and at the end.
"""
function ssbp_progress(P, it)
    vmax = cv_max(P.par, Float64(value(maximum(V -> maximum(abs, ss_owned(V, P.ownr)), P.vel))))    # (MPI: all processes take part)
    isfinite(vmax) || error("curvilinear grid: the simulation became unstable at step $it" * ss_dt_hint(P) *
                            (P.pml === nothing ? "" : " (the PML, absorber = :$(P.pml.absorber), is experimental: use absorber = :cerjan)"))
    P.pml === nothing || ss_pml_guard(P.pml, P, it)
    P.verbose && (it % (5 * P.every) == 0 || it == P.nt) &&
        @printf("  step %6d/%d  t = %8.4f s  max|v| = %.3e m/s\n", it, P.nt, P.tbeg + it * P.dt, vmax)
    return nothing
end
"""
The time step in the message of an instability, when it was given (`dt`): above the limit of the mesh every absorber blows
up. ("unstable time step": an objective of an inversion takes the model as invalid, `unstable` in inversion.jl.)
"""
ss_dt_hint(P) = P.dtgiven ? @sprintf(" (an unstable time step? dt = %.4g s was given: above the stable one of the mesh every absorber blows up; leave dt to the solver or lower it)", P.dt) : ""
"The seismograms (and the wavefield) at the end of the time steps."
function ssbp_finish(P)
    KernelAbstractions.synchronize(P.backend)
    P.movie === nothing || movie_paraview(P.movie)
    P.planes === nothing || write_peaks(P.planes.list, P.planes.quantities, P.planes.mode, 1.0, P.planes.parallel, P.planes.me)
    P.verbose && @printf("  finished in %.2f s\n", time() - P.wall)
    return ssbp_seismograms(P, P.wavefield ? ssbp_wavefield_copy(P.WF, P.X) : nothing)
end
"The seismograms of the stations (`part`: of `Tan` numbers, their `value` or `tangent`; Born) and the wavefield `wf`."
function ssbp_seismograms(P, wf, part=identity)
    (; nrec, nv, ns) = P
    traces = ss_all_traces(Float64.(part.(Array(P.rec))), P)
    return Seismograms(collect(P.tbeg .+ (0:nrec-1) .* (P.record_every * P.dt)), traces[:, 1:nv, :], traces[:, nv+1:2nv, :],
                       traces[:, 2nv+1:2nv+ns, :], traces[:, 2nv+ns+1:2nv+2ns, :], collect(P.stations), P.vnames, P.snames, wf)
end
"The seismograms of all stations from those of this process `tr` (MPI: on every process)."
ss_all_traces(tr, P) = P.par === nothing ? tr : (A = zeros(size(tr, 1), size(tr, 2), length(P.stations)); A[:, :, P.ownst] .= tr;
                                                MPI.Allreduce!(A, +, P.par.comm))

"""
The mesh and the material of a 2D staggered SBP model (P-SV and SH): node coordinates, interface rows, the material on
either side of every node (`dn(q)`, `up(q)`, q as in `moduli`) and its means on the grids, the metric, the cell areas `Jc`
and the dual areas `Wv` of the nodes. With MPI (`par`) those of the window of this process (`ss_part`; `gxg`: the global
node coordinates).
"""
function ssbp_setup2d(model; fq_min, fq_max, fq_ref, density_unit, jump, par=nothing, δm=nothing, tilted=false, names=CIJ_PSV)
    # the mesh: nodes = the vertices of the staggered grid (every variable assigned once: closures capture them unboxed)
    nxg, nz = model isa CartData ? (size(model.x.val, 1), size(model.x.val, 3)) : (length(model.x), model.nzc)
    if model isa CartData
        X3 = model.x.val
        all(k -> view(X3, :, 1, k) == view(X3, :, 1, 1), 1:nz) || error("curvilinear grid: the columns of the mesh must be vertical")
        gxg = 1e3 .* X3[:, 1, 1]
    else
        gxg = 1e3 .* collect(Float64, model.x)
    end
    nxg >= 3 && nz >= 3 || error("sbp = :staggered: at least 3 × 3 nodes")
    all(>(0), diff(gxg)) || error("curvilinear grid: x must increase with the column index")
    part = ss_part(par, (nxg, nz))
    gx = gxg[part.win[1]]
    nx = length(gx)                                           # (the local nodes)
    Zw, f0 = model_columns(model, part.win[1], 1:1, 2)
    f, cij = cij_columns(f0, Zw, names, density_unit, has_anisotropy(model))       # (a general tensor, anisotropy.jl)
    general = cij !== nothing
    Zm = 1e3 .* Zw
    haskey(f, :rho) && haskey(f, :vp) && haskey(f, :vs) || error("the model needs fields rho, vp and vs")
    ρn = f.rho .* (density_unit === :g_cm3 ? 1e3 : 1.0)
    vpn, vsn = 1e3 .* f.vp, 1e3 .* f.vs
    ss_window_checks(Zm, vsn, vpn, par)
    qpn = haskey(f, :Qp) ? Float64.(f.Qp) : fill(Inf, nx, nz)
    qsn = haskey(f, :Qs) ? Float64.(f.Qs) : fill(Inf, nx, nz)
    attenuation = model isa CartData ? any(k -> haskey(model.fields, k) && any(isfinite, model.fields[k]), (:Qp, :Qs)) : model.attenuation
    general && attenuation && error("a general elastic tensor (c11 … c66) is elastic: no Qp, Qs (a DistributedModel: attenuation = false)")
    general && tilted && error("a general elastic tensor (c11 … c66): no misfit gradients or Born modelling (yet)")
    # anisotropy: Thomsen ε, δ, γ (VTI) and the tilt θ of the symmetry axis in the x-z plane (TTI)
    haskey(f, :azimuth) && error("2D: the symmetry axis tilts in the x-z plane; give a signed `tilt` (positive towards +x), no `azimuth`")
    thomsen(k) = haskey(f, k) ? Float64.(f[k]) : zeros(nx, nz)
    # (zero tilt: the VTI kernels, the same scheme; with MPI the same kernels on all processes; `tilted`: the TTI kernels
    # whenever the model has a field `tilt`, for the derivatives with respect to it)
    tti = cv_max(par, Int(haskey(f, :tilt) && (tilted || any(!iszero, f.tilt)))) == 1
    εn, δn, γn = thomsen(:epsilon), thomsen(:delta), thomsen(:gamma)
    θn = haskey(f, :tilt) ? deg2rad.(Float64.(f.tilt)) : zeros(nx, nz)
    ts = relaxation_times(fq_min, fq_max)
    zeta = constq_zeta(fq_min, fq_max, ts)
    # the material on either side of every node: at an interface row the side that is not the node's own from the next row
    rows, below = find_blocks(Zm, vpn, vsn; jump, own=something(part.ownr, (1:nx,))[1], red=block_reducer(par))
    function sides(A)
        Dn, Up = copy(A), copy(A)
        for (r, bl) in zip(rows, below), i in 1:nx
            bl[i] ? (Up[i, r] = A[i, r+1]) : (Dn[i, r] = A[i, r-1])
        end
        return Dn, Up
    end
    # (unrelaxed at fq_ref, as curvilinear.jl) 1 ρ, 2 vp, 3 vs, 4 wx, 5 wz, 6 s13, 7 C55, 8 C66, 9 τp, 10 τs, 11 the horizontal
    # qP speed, 12 θ, then the constants of a general tensor (`names`)
    function moduli(ρ, vp, vs, qp, qs, ε, δ, γ, θ, c...)
        tp = NM * zeta / qp
        tsv = iszero(value(vs)) ? zero(tp) : NM * zeta / qs
        V = vti_moduli(ρ, vp, vs, ε, δ, γ, visco_chi(ts, tp, fq_ref), visco_chi(ts, tsv, fq_ref))
        return (ρ, vp, vs, V..., tp, tsv, vp * sqrt(1 + 2ε), θ, c...)
    end
    # (Born: the node fields carry the perturbation δm as tangents, `ss_tangents`; everything below is generic in their type)
    nodes = ss_tangents((ρn, vpn, vsn, qpn, qsn, εn, δn, γn, θn, something(cij, ())...), δm, f -> model_columns(f, part.win[1], 1:1, 2)[2], density_unit, (nx, nz))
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
    ss_collective(() -> minimum(Jc) > 0 && minimum(zηv) > 0 || error("curvilinear grid: the mesh folds"), par)
    # the norms: cell areas, the dual areas of the vertices (¼ of the adjacent cells) and of the velocity points (½)
    adj(i, k) = ((a, b) for a in max(i - 1, 1):min(i, nx - 1), b in max(k - 1, 1):min(k, nz - 1))
    Wv = [sum(Jc[a, b] for (a, b) in adj(i, k)) / 4 for i in 1:nx, k in 1:nz]
    nodemed() = ss_nodemed(dn, up)
    return (; nx, nz, gx, gxg, Zw, Zm, f, rows, below, nodes, moduli, attenuation, tti, general, ts, dn, up, cellv, xptv, zptv, xξc, zξc, zηc, d1, xξv, zξv, zηv,
            Jc, adj, Wv, nodemed, part)
end

"""
The impedance terms of a 2D P-SV grid (sides and bottom; normal ≈ horizontal at the sides (exact: vertical columns), vertical
at the bottom): a = v ds / W, the normal speed (sides: horizontal qP) for the normal component, vs for the tangential one,
half a cell inside. `add(a, v, I, f)` for every term `a[I] += f(v[I])`: a = :ax or :az, v the speed (:vhx, :vsx at the vx
points, :vpz, :vsz at the vz points), f linear (the gradient: the same terms backwards).
"""
function ss_impedance2d(add, part, gx, Zm, Wx, Wz)
    nx, nz = size(Zm)
    xs = ss_ends(part, 1, nx)                       # (the sides of the mesh among the local ends)
    for c in 1:nz-1, i in xs
        add(:ax, :vhx, (i, c), v -> v * (Zm[i, c+1] - Zm[i, c]) / Wx[i, c])
    end
    for k in 1:nz, ig in xs
        i = min(ig, nx - 1)
        ds = ((k > 1 ? Zm[ig, k] - Zm[ig, k-1] : 0.0) + (k < nz ? Zm[ig, k+1] - Zm[ig, k] : 0.0)) / 2
        add(:az, :vsz, (i, k), v -> v * ds / Wz[i, k])
    end
    seg(i) = hypot(gx[i+1] - gx[i], Zm[i+1, 1] - Zm[i, 1])
    for i in 1:nx-1
        add(:az, :vpz, (i, 1), v -> v * seg(i) / Wz[i, 1])
    end
    for i in 1:nx
        add(:ax, :vsx, (i, 1), v -> v * ((i > 1 ? seg(i - 1) : 0.0) + (i < nx ? seg(i) : 0.0)) / 2 / Wx[i, 1])
    end
    return nothing
end

"""
    ops = ssbp_operators(model; absorber=:impedance, fq_min=0.05, fq_max=5.0, fq_ref=1.0, density_unit=:kg_m3, backend=CPU(), T=Float64, jump=0.05, par=nothing)

The staggered SBP 2/1 discretisation of a 2D curvilinear model (`simulate_ssbp`): the fields `F`, the coefficients of the
kernels, `momentum!(dt, damp)` (v += dt M⁻¹(-𝔅ᵀ W σ)), `stress!(vc, dt)` (σ += dt C 𝔅 v), the mesh and the norms. With MPI
(`par`: `cv_mpi`) on the window of this process (`ss_part`; the updates on its own nodes).
"""
function ssbp_operators(model::Union{CartData,DistributedModel}; absorber=:impedance, na=20, fq_min=0.05, fq_max=5.0, fq_ref=1.0,
                        density_unit=:kg_m3, backend=CPU(), T::Type{FT}=Float64, jump=0.05, par=nothing, δm=nothing, tilted=false) where {FT}
    ss_absorber_check(absorber)
    dev(A) = (B = KernelAbstractions.allocate(backend, eltype(A), size(A)); copyto!(B, A); B)
    loc(A) = dev(FT.(A))
    S2 = ssbp_setup2d(model; fq_min, fq_max, fq_ref, density_unit, jump, par, δm, tilted)
    (; nx, nz, gx, gxg, Zw, Zm, rows, attenuation, tti, general, ts, dn, up, cellv, xptv, zptv, xξc, zξc, zηc, d1, xξv, zξv, zηv, Jc, adj, Wv, nodemed, part) = S2
    E = eltype(dn(1))                                         # (the node moduli: Float64, or Tan (Born))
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
    ax, az = zeros(E, nx, nz - 1), zeros(E, nx - 1, nz)
    if absorber !== :none
        Imp, Spd = (; ax, az), (; vhx=xptv(11), vsx=xptv(3), vpz=zptv(2), vsz=zptv(3))
        ss_impedance2d((a, v, I, f) -> (getfield(Imp, a)[I...] += f(getfield(Spd, v)[I...]); nothing), part, gx, Zm, Wx, Wz)
    end
    iMx, iMz = 1 ./ (ρx .* Wx), 1 ./ (ρz .* Wz)
    wxc, wzc, s13c, mu55c = cellv(4), cellv(5), cellv(6), cellv(7)
    tpc, tsc = cellv(9), cellv(10)
    # (stations: λ of vertical P waves and C55 in the cells)
    Grec = (; lam=loc(wzc .^ 2 .- 2mu55c), mu=loc(mu55c))
    # the device arrays: per kernel what it reads (Metal: 4 kB of arguments)
    # (vertical columns: A = 1/x_ξ depends on the column only)
    metric = (; Ac=loc(Ac[:, 1]), Bc=loc(Bc), Cc=loc(Cc), Av=loc(Av[:, 1]), Bv=loc(Bv), Cv=loc(Cv))
    vti = (; wx=loc(wxc), wz=loc(wzc), s13=loc(s13c), tp=attenuation ? loc(tpc) : nothing, ts=attenuation ? loc(tsc) : nothing)
    tsv = (dn(10) .+ up(10)) ./ 2
    Gs = merge(metric, vti, (; muv=loc(muv), tsv=attenuation ? loc(tsv) : nothing))
    z(s...) = KernelAbstractions.zeros(backend, FT, s...)
    if tti || general
        # the rotated C55 of the cells (the parts relaxing with Qp and Qs), their J-weighted means at the vertices (C̄55). A
        # vertex whose cells all have no tilt coupling (Ĉ15 = Ĉ35 = 0, e.g. no tilt) takes C55 of the VTI form: there the
        # Ĉ55 (Πγ)² of the cells cancels, any C̄55 ≥ 0 keeps the energy form, and tilt = 0 is the VTI scheme exactly
        # (a general tensor: Ĉ the means of the nodes, the coupling Ĉ15, Ĉ35; Kp = Ĉ55, Ks = 0)
        θc = cellv(12)
        Ĉ = general ? ntuple(q -> cellv(12 + q), 6) : nothing
        K = general ? nothing : [ss_tti2(sincos(θc[I])..., wxc[I], wzc[I], s13c[I], mu55c[I], 0.0, 0.0, 1.0) for I in CartesianIndices(θc)]
        Kp, Ks = general ? (Ĉ[6], zero(Ĉ[6])) : ([k[1][3] for k in K], [k[2][3] for k in K])
        coupled = general ? map((a, b) -> !iszero(a) || !iszero(b), Ĉ[4], Ĉ[5]) :
                  [any(x -> !iszero(value(x)), (P[1], P[2], S[1], S[2])) for (P, S) in K]     # (Born: at the background)
        vti_form(i, k) = !any(coupled[a, b] for (a, b) in adj(i, k))
        J4 = Jc ./ 4
        C55 = [vti_form(i, k) ? muv[i, k] : sum(J4[a, b] * (Kp[a, b] + Ks[a, b]) for (a, b) in adj(i, k)) / Wv[i, k]
               for i in 1:nx, k in 1:nz]
        C55t = [vti_form(i, k) ? tsv[i, k] * muv[i, k] :
                sum(J4[a, b] * (tpc[a, b] * Kp[a, b] + tsc[a, b] * Ks[a, b]) for (a, b) in adj(i, k)) / Wv[i, k] for i in 1:nx, k in 1:nz]
        Gt = general ? (; Ac=metric.Ac, Bc=metric.Bc, Cc=metric.Cc, cij=map(loc, Ĉ), Kp=loc(Kp), Ks=nothing, J4=loc(J4), tp=nothing, ts=nothing) :
             merge(vti, (; Ac=metric.Ac, Bc=metric.Bc, Cc=metric.Cc, mu=loc(mu55c), tilt=loc(θc), Kp=loc(Kp), Ks=loc(Ks), J4=loc(J4)))
        Gv = (; C55=loc(C55), C55t=attenuation ? loc(C55t) : nothing, iWv=loc(1 ./ Wv))
        tfields = merge((; Exz=z(nx, nz), Yxz=z(nx - 1, nz - 1)),
                        attenuation ? (; Hxz=z(nx - 1, nz - 1)) : (;))
    else
        Gt = Gv = nothing
        tfields = (;)
    end
    Gq = (; BWc=loc(Bc .* Jc), CWc=loc(Cc .* Jc), BWv=loc(Bv .* Wv), CWv=loc(Cv .* Wv))
    Gm = (; AWc=loc(Ac .* Jc), AWv=loc(Av .* Wv), iMx=loc(iMx), iMz=loc(iMz), ax=ss_edges(ax, loc), az=ss_edges(az, loc))
    mem = attenuation ? (; R11=z(NM, nx - 1, nz - 1), R22=z(NM, nx - 1, nz - 1), R12=z(NM, nx, nz)) : (;)
    F = merge((; Vx=z(nx, nz - 1), Vz=z(nx - 1, nz), Sxx=z(nx - 1, nz - 1), Szz=z(nx - 1, nz - 1), Sxz=z(nx, nz),
                 Qx=z(nx, nz), Qz=z(nx - 1, nz - 1)), mem, tfields)
    vel, str = (F.Vx, F.Vz), (F.Sxx, F.Szz, F.Sxz)
    ckfields = (:Vx, :Vz, :Sxx, :Szz, :Sxz, keys(mem)...)                 # (the fields of a checkpoint)
    nd = (nx, nz)
    G = (; tti, Gq, Gm, Gs, metric, Gt, Gv)
    # (`sp`: the Cerjan sponge, `ksponge`)
    own = part.own                                                        # (MPI: the stages on the own nodes ± their level)
    momentum!(dtT, damp, sp=nothing) = ssbp_momentum_on!(backend, F, G, dtT, damp, nd, own, sp)
    stress!(vc, dtT, sp=nothing) = ssbp_stress_on!(backend, F, G, vc, dtT, nd, own, sp)
    # (the updates on other launch ranges `R`: the PML, `ssbp_pml`, with its memory variables per part)
    ranges(R) = ((dtT, damp, sp=nothing) -> ssbp_momentum_on!(backend, F, G, dtT, damp, nd, R, sp),
                 (vc, dtT, sp=nothing) -> ssbp_stress_on!(backend, F, G, vc, dtT, nd, R, sp))
    tc, tv = (true, true), (false, false)
    # (snapshot planes, `:ps`: the divergence in the cells, the rotation at the vertices)
    divrot = (; k=(tc, tv), on! = ssbp_divrot_on!, G=G.metric)
    layout = (; N=2, gax=(gxg,), velk=((false, true), (true, false)), strk=(tc, tc, tv), fcol=(1, 3), iM=(iMx, iMz), mcol=(1, 3, 5),
              iW=(1 ./ Jc, 1 ./ Jc, 1 ./ Wv), grec=(Grec.lam, Grec.mu), greck=(tc, tc), rec_strain=ss_strain_psv, vnames=(:x, :z),
              snames=(:xx, :zz, :xz), ksponge=f -> ((f((false, true)), f((true, false))), (f(tc), f(tv))))
    # (`host`: what the gradients need of the setup, `ssbp_coefficients_adjoint`)
    return merge(layout, (; nx, nz, gx, Zm, Zw, rows, attenuation, tti, general, ts, F, G, Grec, vel, str, ckfields, momentum!, stress!, ranges,
                          pmlmem=(s=(:exx, :ezz, :gx, :gz), m=(:vxx, :vxz, :vzx, :vzz)), iMx, iMz, Jc, Wv,
                          host=(; S2, Wx, Wz, absorber),
                          nd, divrot, nodemed, dev, loc, z), ss_layout(part))
end

"""
    ops = ssbp_acoustic_operators(model; kwargs...)

The staggered SBP 2/1 discretisation of a 2D acoustic model (`wave = :acoustic`; the model has `vs = 0`): the P-SV layout
and coefficients of `ssbp_operators` without the shear stress (keywords as there).
"""
function ssbp_acoustic_operators(model::Union{CartData,DistributedModel}; absorber=:impedance, na=20, fq_min=0.05, fq_max=5.0, fq_ref=1.0,
                                 density_unit=:kg_m3, backend=CPU(), T::Type{FT}=Float64, jump=0.05, par=nothing, δm=nothing, tilted=false) where {FT}
    ss_absorber_check(absorber)
    dev(A) = (B = KernelAbstractions.allocate(backend, eltype(A), size(A)); copyto!(B, A); B)
    loc(A) = dev(FT.(A))
    S2 = ssbp_setup2d(model; fq_min, fq_max, fq_ref, density_unit, jump, par, δm)
    (; nx, nz, gx, gxg, Zw, Zm, rows, ts, dn, cellv, xptv, zptv, xξc, zξc, zηc, Jc, Wv, nodemed, part) = S2
    E = eltype(dn(1))                                         # (the node moduli: Float64, or Tan (Born))
    Wx = [sum(Jc[a, c] for a in max(i - 1, 1):min(i, nx - 1)) / 2 for i in 1:nx, c in 1:nz-1]
    Wz = [sum(Jc[c, b] for b in max(k - 1, 1):min(k, nz - 1)) / 2 for c in 1:nx-1, k in 1:nz]
    Ac, Bc, Cc = 1 ./ xξc, -zξc ./ (xξc .* zηc), 1 ./ zηc
    ax, az = zeros(E, nx, nz - 1), zeros(E, nx - 1, nz)
    if absorber !== :none                                     # (as P-SV; the terms of vs vanish)
        Imp, Spd = (; ax, az), (; vhx=xptv(11), vsx=xptv(3), vpz=zptv(2), vsz=zptv(3))
        ss_impedance2d((a, v, I, f) -> (getfield(Imp, a)[I...] += f(getfield(Spd, v)[I...]); nothing), part, gx, Zm, Wx, Wz)
    end
    iMx, iMz = 1 ./ (xptv(1) .* Wx), 1 ./ (zptv(1) .* Wz)
    K = cellv(5) .^ 2                                         # (λ = wz² of the cells, as the P-SV kernels)
    z(s...) = KernelAbstractions.zeros(backend, FT, s...)
    Gp = (; Ac=loc(Ac[:, 1]), Bc=loc(Bc), Cc=loc(Cc), K=loc(K))
    Gq = (; BWc=loc(Bc .* Jc))
    Gm = (; AWc=loc(Ac .* Jc), CWc=loc(Cc .* Jc), iMx=loc(iMx), iMz=loc(iMz), ax=ss_edges(ax, loc), az=ss_edges(az, loc))
    F = (; Vx=z(nx, nz - 1), Vz=z(nx - 1, nz), P=z(nx - 1, nz - 1), Qx=z(nx, nz))
    vel, str = (F.Vx, F.Vz), (F.P,)
    nd = (nx, nz)
    G = (; Gq, Gm, Gp)
    own = part.own                                            # (MPI: the stages on the own nodes ± their level)
    momentum!(dtT, damp, sp=nothing) = ssac_momentum_on!(backend, F, G, dtT, damp, nd, own)
    stress!(vc, dtT, sp=nothing) = ssac_stress_on!(backend, F, G, dtT, nd, own)
    ranges(R) = ((dtT, damp, sp=nothing) -> ssac_momentum_on!(backend, F, G, dtT, damp, nd, R),       # (the PML, `ssbp_pml`)
                 (vc, dtT, sp=nothing) -> ssac_stress_on!(backend, F, G, dtT, nd, R))
    tc = (true, true)
    return merge((; N=2, gax=(gxg,), velk=((false, true), (true, false)), strk=(tc,), fcol=(1, 3), iM=(iMx, iMz), mcol=((1, 3),),
                  iW=(1 ./ Jc,), grec=(loc(K),), greck=(tc,), rec_strain=ss_strain_ac, vnames=(:x, :z), snames=(:p,), ksponge=nothing,
                  nx, nz, gx, Zm, Zw, rows, attenuation=false, tti=false, ts, F, G, vel, str, ckfields=(:Vx, :Vz, :P), momentum!, stress!,
                  ranges, pmlmem=(s=(:exx, :ezz), m=(:vxx, :vzz)), iMx, iMz, Jc, Wv, nd, divrot=nothing, nodemed, dev, loc, z,
                  host=(; S2, Wx, Wz, absorber)), ss_layout(part))
end
"Acoustic: v += dt M⁻¹ 𝔅ₙᵀ W P (`damp`: with the impedance terms; on the whole grid, `R = nothing`, or the ranges `R`)."
function ssac_momentum_on!(backend, F, G, dtT, damp, nd, R=nothing)
    ssbp_launch!(backend, ssac_q!, (F, G.Gq), nd, R, false)
    ssbp_launch!(backend, ssac_momentum!, (F, G.Gm, dtT, damp), nd, R, false)
end
"Acoustic: P -= dt K 𝔅ₙ v."
ssac_stress_on!(backend, F, G, dtT, nd, R=nothing) = ssbp_launch!(backend, ssac_pressure!, (F, G.Gp, dtT), nd, R, true)
ssac_stress_on!(backend, F, G, ::Nothing, dtT, nd, R) = ssac_stress_on!(backend, F, G, dtT, nd, R)    # (TF/SF: as `ssbp_stress_on!`)

"The absorbers of the staggered SBP solvers."
ss_absorber_check(absorber) = absorber in (:impedance, :pml, :mpml, :cerjan, :none) ||
    error("sbp = :staggered: absorber = :impedance, :pml, :mpml (PML, experimental), :cerjan (with a sponge) or :none")

"The fields of the operators from the part `p` of this process (`ss_part`): MPI, offsets, global sizes, own nodes and ranges."
ss_layout(p) = (; p.par, p.off, p.gsz, p.ownr, p.own)

# The updates on a set of fields `F` (the solution, or the scratch fields of a teleseismic wave) with the coefficients `G` of
# `ssbp_operators`: on the whole grid (`R = nothing`) or on vertex ranges `R = ((lo, ndr), …)` (not overlapping).
"Launch `f(args..., i, [j,] k)` on the vertices (`cells`: the cells) of the grid of `nd` vertices, or of the ranges `R`."
ssbp_launch!(backend, f, args, nd, ::Nothing, cells) = foreach_cell!(backend, f, args, map(zero, nd), cells ? nd .- 1 : nd)
function ssbp_launch!(backend, f, args, nd, R::Tuple, cells)
    # (`foreach_region!` passes a payload per region as the last argument: here the same for all, `last(args)`)
    regions = map(((lo, ndr),) -> (lo, cells ? max.(min.(ndr, nd .- 1 .- lo), 0) : ndr, last(args)), R)
    foreach_region!(backend, f, Base.front(args), regions)
end
"v += dt M⁻¹(-𝔅ᵀ W σ) (`damp`: with the impedance terms)."
function ssbp_momentum_on!(backend, F, G, dtT, damp, nd, R, sp=nothing)
    ssbp_launch!(backend, ssbp_q!, (F, G.Gq), nd, R, false)
    ssbp_launch!(backend, ssbp_momentum!, (F, G.Gm, dtT, damp, sp), nd, R, false)
end
"σ += dt C 𝔅 v (memory variables if `vc !== nothing`)."
function ssbp_stress_on!(backend, F, G, vc, dtT, nd, R, sp=nothing)
    if G.Gt !== nothing                             # (TTI; resolved at compile time)
        ssbp_launch!(backend, ssbp_strain!, (F, G.metric), nd, R, false)
        ssbp_launch!(backend, ssbp_tti_cells!, (F, G.Gt, vc, dtT, sp), nd, R, true)
        ssbp_launch!(backend, ssbp_tti_vertices!, (F, G.Gv, vc, dtT, sp), nd, R, false)
    else
        ssbp_launch!(backend, ssbp_stress!, (F, G.Gs, vc, dtT, sp), nd, R, false)
    end
end
