# 2D SH on a terrain-following grid with staggered SBP 2/1 operators (`simulate(...; wave = :sh, sbp = :staggered)`); see
# curvilinear_staggered.jl for the operators, the energy form and the anisotropy. Layout on the node grid (ξ, η):
#   vy at the nodes (v, v), σxy at (c, v), σyz at (v, c)        (v: a node index, c: between two nodes).
# exy = ∂x vy = A Dξ vy + B (∂η vy averaged to (c, v)), eyz = ∂z vy = C ∂η vy; M v̇y = -𝔅ᵀ W σ. vy on the nodes makes the free
# surface natural (σyz is not stored on the top row). VTI: σxy with C66, σyz with C44. TTI (`tilt`): the strain vector
# (exy, eyz) rotates in the x-z plane, which couples σxy and σyz; as in P-SV the cells see both strains (each averaged from
# its 2 points around the cell) and apply the rotated stiffness, and every stress point adds C̄ γ (C̄: the J-weighted mean of
# the rotated diagonal modulus of its 2 cells): energy stable (Jensen), exactly the VTI scheme without tilt.

"exy at the point (i, k) of kind (c, v)."
@inline Base.@propagate_inbounds function sssh_exy(F, G, i, k)
    (; Vy) = F
    nz = size(Vy, 2)
    return G.Axy[i] * (Vy[i+1, k] - Vy[i, k]) + G.Bxy[i, k] * ss_pcv(b -> @inbounds(ss_gz(Vy, i, b) + ss_gz(Vy, i + 1, b)) / 2, k, nz)
end
@inline Base.@propagate_inbounds sssh_eyz(F, G, i, k) = G.Cyz[i, k] * ss_gz(F.Vy, i, k)

"The SH stress update (no tilt): σxy with C66, σyz with C44 (generalized Zener body if `vc !== nothing`)."
@inline Base.@propagate_inbounds sssh_stress!(F, G, vc, dt, i, k) = sssh_stress_pml!(F, G, vc, dt, nothing, i, k)
"The same with the strain rates stretched in a region `L` of the PML (curvilinear_staggered_pml.jl; `nothing`: not)."
@inline Base.@propagate_inbounds function sssh_stress_pml!(F, G, vc, dt, L, i, k)
    nx, nz = size(F.Vy)
    I = CartesianIndex(i, k)
    if i < nx
        F.Sxy[I] += ss_rate(memory(F, Val(:R12)), I, false, G.m66[I] * sssh_exy(F, G, L, i, k), false, orzero(G.tsxy, I), vc, dt) * dt
    end
    if k < nz
        F.Syz[I] += ss_rate(memory(F, Val(:R23)), I, false, G.m44[I] * sssh_eyz(F, G, L, i, k), false, orzero(G.tsyz, I), vc, dt) * dt
    end
    return nothing
end

"TTI: the strain rates exy, eyz into `Exy`, `Eyz`."
@inline Base.@propagate_inbounds sssh_strain!(F, G, i, k) = sssh_strain_pml!(F, G, nothing, i, k)
@inline Base.@propagate_inbounds function sssh_strain_pml!(F, G, L, i, k)
    nx, nz = size(F.Vy)
    i < nx && (F.Exy[i, k] = sssh_exy(F, G, L, i, k))
    k < nz && (F.Eyz[i, k] = sssh_eyz(F, G, L, i, k))
    return nothing
end
"TTI, cells: the rotated stiffness of the averaged strains; the cross terms (all but the diagonal) × J/2."
@inline Base.@propagate_inbounds function sssh_tti_cells!(F, G, i, k)
    I = CartesianIndex(i, k)
    gxy = (F.Exy[i, k] + F.Exy[i, k+1]) / 2
    gyz = (F.Eyz[i, k] + F.Eyz[i+1, k]) / 2
    q = G.J2[I]
    a, b = sssh_cross(isgeneral(G), G, I, gxy, gyz)
    yxy, yyz = q * a, q * b
    F.Yxy[I], F.Yyz[I] = yxy, yyz
    ts = orzero(G.ts, I)
    ss_cross!(memory(F, Val(:Hxy)), I, ts * yxy)                      # (SH relaxes with Qs only)
    ss_cross!(memory(F, Val(:Hyz)), I, ts * yyz)
    return nothing
end
"The cross terms (all but the diagonal) of the stiffness of a cell for the strains (gxy, gyz): TTI, or a general tensor (c46)."
@inline Base.@propagate_inbounds function sssh_cross(::Val{false}, G, I, gxy, gyz)
    s, c = sincos(G.tilt[I])
    m6, m4 = G.m66[I], G.m44[I]
    d1, d2 = m6 * (c * gxy - s * gyz), m4 * (s * gxy + c * gyz)          # (in the frame of the axis)
    return c * d1 + s * d2 - (c * c * m6 + s * s * m4) * gxy, c * d2 - s * d1 - (s * s * m6 + c * c * m4) * gyz
end
@inline Base.@propagate_inbounds sssh_cross(::Val{true}, G, I, gxy, gyz) = (G.cij[2][I] * gyz, G.cij[2][I] * gxy)
"TTI, stress points: σ = C̄ γ + the cross terms of the (up to 2) adjacent cells / W."
@inline Base.@propagate_inbounds function sssh_tti_points!(F, G, vc, dt, i, k)
    nx, nz = size(F.Vy)
    I = CartesianIndex(i, k)
    T = eltype(F.Vy)
    if i < nx                                    # σxy at (c, v): cells (i, k-1:k)
        γ, y, h = F.Exy[I], zero(T), zero(T)
        for b in max(k - 1, 1):min(k, nz - 1)
            y += F.Yxy[i, b]; h += ss3_load(memory(F, Val(:Hxy)), CartesianIndex(i, b))
        end
        F.Sxy[I] += ss_zener(memory(F, Val(:R12)), I, G.Cxy[I] * γ + y * G.iWxy[I], ss_tau(G.Cxyt, G.iWxy, I, γ, h), vc, dt) * dt
    end
    if k < nz                                    # σyz at (v, c): cells (i-1:i, k)
        γ, y, h = F.Eyz[I], zero(T), zero(T)
        for a in max(i - 1, 1):min(i, nx - 1)
            y += F.Yyz[a, k]; h += ss3_load(memory(F, Val(:Hyz)), CartesianIndex(a, k))
        end
        F.Syz[I] += ss_zener(memory(F, Val(:R23)), I, G.Cyz4[I] * γ + y * G.iWyz[I], ss_tau(G.Cyzt, G.iWyz, I, γ, h), vc, dt) * dt
    end
    return nothing
end

"The load of the W-weighted stresses on ∂η vy (`Qy`, points (v, c)): the adjoint of the ∂η terms."
@inline Base.@propagate_inbounds function sssh_q!(F, G, i, k)
    nx, nz = size(F.Vy)
    k < nz || return nothing
    T = eltype(F.Vy)
    s = zero(T)
    for a in max(i - 1, 1):min(i, nx - 1)
        s += ss_pcvT(b -> @inbounds(G.BWxy[a, b] * F.Sxy[a, b]), k, nz)
    end
    F.Qy[i, k] = G.CWyz[i, k] * F.Syz[i, k] + s / 2
    return nothing
end
"The momentum update M v̇y = -𝔅ᵀ W σ with the impedance damping implicit (trapezoidal); `damp = false`: none."
@inline Base.@propagate_inbounds sssh_momentum!(F, G, dt, damp, i, k) = sssh_momentum_pml!(F, G, dt, damp, nothing, i, k)
"The same with the x and z parts of -𝔅ᵀ W σ stretched in a region `L` of the PML (`nothing`: not)."
@inline Base.@propagate_inbounds function sssh_momentum_pml!(F, G, dt, damp, L, i, k)
    nx, nz = size(F.Vy)
    T = eltype(F.Vy)
    r = ss_ry(F, G, L, i, k, T)
    b = damp ? ss_edge(G.ay, i, k, nx) * dt / 2 : zero(T)
    F.Vy[i, k] = ((1 - b) * F.Vy[i, k] + dt * G.iMy[i, k] * r) / (1 + b)
    return nothing
end

"""
The impedance terms of a 2D SH grid: the sides with the SH speed of horizontal propagation (`:vh`, C66), the bottom with vs
(`:vs`); `add(:ay, v, I, f)` for every term `ay[I] += f(v[I])` (as `ss_impedance2d`).
"""
function ss_impedance_sh(add, part, gx, Zm, Wv)
    nx, nz = size(Zm)
    for k in 1:nz, i in ss_ends(part, 1, nx)              # (the sides of the mesh among the local ends)
        ds = ((k > 1 ? Zm[i, k] - Zm[i, k-1] : 0.0) + (k < nz ? Zm[i, k+1] - Zm[i, k] : 0.0)) / 2
        add(:ay, :vh, (i, k), v -> v * ds / Wv[i, k])
    end
    seg(i) = hypot(gx[i+1] - gx[i], Zm[i+1, 1] - Zm[i, 1])
    for i in 1:nx
        add(:ay, :vs, (i, 1), v -> v * ((i > 1 ? seg(i - 1) : 0.0) + (i < nx ? seg(i) : 0.0)) / 2 / Wv[i, 1])
    end
    return nothing
end

"""
    ops = ssbp_sh_operators(model; absorber=:impedance, na=20, fq_min=0.05, fq_max=5.0, fq_ref=1.0, density_unit=:kg_m3, backend=CPU(), T=Float64, jump=0.05, par=nothing)

The staggered SBP 2/1 discretisation of 2D SH on a curvilinear model (`simulate_ssbp`): fields, kernels and layout (MPI,
`par`: on the window of this process, as `ssbp_operators`).
"""
function ssbp_sh_operators(model::Union{CartData,DistributedModel}; absorber=:impedance, na=20, fq_min=0.05, fq_max=5.0, fq_ref=1.0,
                           density_unit=:kg_m3, backend=CPU(), T::Type{FT}=Float64, jump=0.05, par=nothing, δm=nothing, tilted=false) where {FT}
    ss_absorber_check(absorber)
    dev(A) = (B = KernelAbstractions.allocate(backend, eltype(A), size(A)); copyto!(B, A); B)
    loc(A) = dev(FT.(A))
    S2 = ssbp_setup2d(model; fq_min, fq_max, fq_ref, density_unit, jump, par, δm, tilted, names=CIJ_SH)
    (; nx, nz, gx, gxg, Zw, Zm, rows, attenuation, tti, general, ts, dn, up, cellv, d1, Jc, Wv, nodemed, part) = S2
    E = eltype(dn(1))                                         # (the node moduli: Float64, or Tan (Born))
    # the metric: (c, v) points (σxy), (v, c) points (σyz)
    xξ = diff(gx)
    zη(i, k) = d1(q -> Zm[i, q], k, nz)
    Axy = 1 ./ xξ
    Bxy = [-(Zm[i+1, k] - Zm[i, k]) / (xξ[i] * (zη(i, k) + zη(i + 1, k)) / 2) for i in 1:nx-1, k in 1:nz]
    Cyz = [1 / (Zm[i, c+1] - Zm[i, c]) for i in 1:nx, c in 1:nz-1]
    Wxy = [sum(Jc[i, b] for b in max(k - 1, 1):min(k, nz - 1)) / 2 for i in 1:nx-1, k in 1:nz]
    Wyz = [sum(Jc[a, c] for a in max(i - 1, 1):min(i, nx - 1)) / 2 for i in 1:nx, c in 1:nz-1]
    # the material: C66 at (c, v) (at an interface row the harmonic mean of both sides, weighted with the areas of the cells
    # below and above, as C55 in P-SV), C44 at (v, c), ρ at the nodes
    D, U = dn, up
    jc(i, c) = 1 <= c <= nz - 1 ? Jc[i, c] : 0.0
    function xyp(q; harm=false)
        Dq, Uq = D(q), U(q)
        return [(d = (Dq[i, k] + Dq[i+1, k]) / 2; u = (Uq[i, k] + Uq[i+1, k]) / 2;
                 harm ? ss_hmean(d, u, jc(i, k - 1), jc(i, k)) : (d + u) / 2) for i in 1:nx-1, k in 1:nz]
    end
    function yzp(q)
        Dq, Uq = D(q), U(q)
        return [(Uq[i, c] + Dq[i, c+1]) / 2 for i in 1:nx, c in 1:nz-1]
    end
    node(q) = (D(q) .+ U(q)) ./ 2
    m66, m44 = xyp(8; harm=true), yzp(7)
    iMy = 1 ./ (node(1) .* Wv)
    # impedance: the sides with the SH speed of horizontal propagation (C66), the bottom with vs
    ay = zeros(E, nx, nz)
    if absorber !== :none
        vs = node(3)
        Spd = (; vh=vs .* sqrt.(node(8) ./ max.(node(7), eps())), vs)
        ss_impedance_sh((a, v, I, f) -> (ay[I...] += f(getfield(Spd, v)[I...]); nothing), part, gx, Zm, Wv)
    end
    att(A) = attenuation ? loc(A) : nothing
    metric = (; Axy=loc(Axy), Bxy=loc(Bxy), Cyz=loc(Cyz))
    Gs = merge(metric, (; m66=loc(m66), m44=loc(m44), tsxy=att(xyp(10)), tsyz=att(yzp(10))))
    z(s...) = KernelAbstractions.zeros(backend, FT, s...)
    if tti || general
        θc, m6c, m4c, tsc = cellv(12), cellv(8), cellv(7), cellv(10)
        Ĉ = general ? ntuple(q -> cellv(12 + q), 3) : nothing           # (a general tensor: c66, c46, c44 of the cells)
        Kxy = general ? Ĉ[1] : @. cos(θc)^2 * m6c + sin(θc)^2 * m4c
        Kyz = general ? Ĉ[3] : @. sin(θc)^2 * m6c + cos(θc)^2 * m4c
        J2 = Jc ./ 2
        # a point whose cells all have no tilt coupling (sin θ cos θ (C44 - C66) = 0, e.g. no tilt) takes the modulus of the
        # VTI form: there the cross terms vanish, any C̄ ≥ 0 keeps the energy form, and tilt = 0 is the VTI scheme exactly
        coupled = general ? Ĉ[2] .!= 0 : @. value(sin(θc) * cos(θc) * (m4c - m6c)) != 0            # (Born: at the background)
        cxy(i, k) = max(k - 1, 1):min(k, nz - 1)
        cyz(i) = max(i - 1, 1):min(i, nx - 1)
        vxy(i, k) = !any(coupled[i, b] for b in cxy(i, k))
        vyz(i, c) = !any(coupled[a, c] for a in cyz(i))
        tsxy, tsyz = xyp(10), yzp(10)
        Cxy = [vxy(i, k) ? m66[i, k] : sum(J2[i, b] * Kxy[i, b] for b in cxy(i, k)) / Wxy[i, k] for i in 1:nx-1, k in 1:nz]
        Cxyt = [vxy(i, k) ? tsxy[i, k] * m66[i, k] : sum(J2[i, b] * tsc[i, b] * Kxy[i, b] for b in cxy(i, k)) / Wxy[i, k] for i in 1:nx-1, k in 1:nz]
        Cyz4 = [vyz(i, c) ? m44[i, c] : sum(J2[a, c] * Kyz[a, c] for a in cyz(i)) / Wyz[i, c] for i in 1:nx, c in 1:nz-1]
        Cyzt = [vyz(i, c) ? tsyz[i, c] * m44[i, c] : sum(J2[a, c] * tsc[a, c] * Kyz[a, c] for a in cyz(i)) / Wyz[i, c] for i in 1:nx, c in 1:nz-1]
        Gt = general ? (; cij=map(loc, Ĉ), J2=loc(J2), ts=nothing) : (; tilt=loc(θc), m66=loc(m6c), m44=loc(m4c), J2=loc(J2), ts=att(tsc))
        Gp = (; Cxy=loc(Cxy), Cxyt=att(Cxyt), Cyz4=loc(Cyz4), Cyzt=att(Cyzt), iWxy=loc(1 ./ Wxy), iWyz=loc(1 ./ Wyz))
        xymean = [!vxy(i, k) for i in 1:nx-1, k in 1:nz]
        tfields = merge((; Exy=z(nx - 1, nz), Eyz=z(nx, nz - 1), Yxy=z(nx - 1, nz - 1), Yyz=z(nx - 1, nz - 1)),
                        attenuation ? (; Hxy=z(nx - 1, nz - 1), Hyz=z(nx - 1, nz - 1)) : (;))
    else
        Gt = Gp = nothing
        tfields = (;)
        xymean = falses(nx - 1, nz)
    end
    Gq = (; BWxy=loc(Bxy .* Wxy), CWyz=loc(Cyz .* Wyz))
    Gm = (; AWxy=loc(Axy .* Wxy), iMy=loc(iMy), ay=ss_edges(ay, loc))
    mem = attenuation ? (; R12=z(NM, nx - 1, nz), R23=z(NM, nx, nz - 1)) : (;)
    F = merge((; Vy=z(nx, nz), Sxy=z(nx - 1, nz), Syz=z(nx, nz - 1), Qy=z(nx, nz - 1)), mem, tfields)
    vel, str = (F.Vy,), (F.Syz, F.Sxy)                        # (stations: σyz, σxy, as the other solvers)
    # (`xymean`: the σxy points with the J-weighted mean of the rotated moduli of their cells, not the VTI form: a TeleseismicWave
    # injects there the J-weighted mean of the stresses of both sides)
    ckfields = (:Vy, :Sxy, :Syz, keys(mem)...)                     # (the fields of a checkpoint)
    nd = (nx, nz)
    # (the coefficients as one value: the closures capture no variable assigned in two branches, which Julia would box)
    G = (; Gq, Gm, Gs, metric, Gt, Gp)
    # (sp: no sponge in the kernels, `ksponge`; MPI: the stages on the own nodes ± their level)
    own = part.own
    momentum!(dtT, damp, sp=nothing) = sssh_momentum_on!(backend, F, G, dtT, damp, nd, own)
    stress!(vc, dtT, sp=nothing) = sssh_stress_on!(backend, F, G, vc, dtT, nd, own)
    ranges(R) = ((dtT, damp, sp=nothing) -> sssh_momentum_on!(backend, F, G, dtT, damp, nd, R),
                 (vc, dtT, sp=nothing) -> sssh_stress_on!(backend, F, G, vc, dtT, nd, R))
    tyz, txy = (false, true), (true, false)
    return merge((; N=2, gax=(gxg,), velk=((false, false),), strk=(tyz, txy), fcol=(2,), iM=(iMy,), mcol=(4, 6), iW=(1 ./ Wyz, 1 ./ Wxy),
            grec=(loc(m44), loc(m66)), greck=(tyz, txy), rec_strain=ss_strain_sh, vnames=(:y,), snames=(:yz, :xy),
            ksponge=nothing, nx, nz, gx, Zm, Zw, rows, attenuation, tti, general, ts, F, G, Gs, Gq, Gm, metric, Gt, Gp, vel, str, ckfields,
            host=(; S2, Wxy, Wyz, absorber),
            momentum!, stress!, ranges, pmlmem=(s=(:exy, :eyz), m=(:vyx, :vyz)), iMy, Jc, Wv, nd, divrot=nothing, nodemed, dev, loc, z, xymean), ss_layout(part))
end

# (on the whole grid, `R = nothing`, or on the ranges `R` of `ssbp_launch!`: the source terms of a teleseismic wave)
"SH: v += dt M⁻¹(-𝔅ᵀ W σ) (`damp`: with the impedance terms; `G`: the coefficients of `ssbp_sh_operators`)."
function sssh_momentum_on!(backend, F, G, dtT, damp, nd, R=nothing)
    ssbp_launch!(backend, sssh_q!, (F, G.Gq), nd, R, false)
    ssbp_launch!(backend, sssh_momentum!, (F, G.Gm, dtT, damp), nd, R, false)
end
"SH: σ += dt C 𝔅 v (memory variables if `vc !== nothing`)."
function sssh_stress_on!(backend, F, G, vc, dtT, nd, R=nothing)
    if G.Gt !== nothing                               # (TTI; resolved at compile time)
        ssbp_launch!(backend, sssh_strain!, (F, G.metric), nd, R, false)
        ssbp_launch!(backend, sssh_tti_cells!, (F, G.Gt), nd, R, true)
        ssbp_launch!(backend, sssh_tti_points!, (F, G.Gp, vc, dtT), nd, R, false)
    else
        ssbp_launch!(backend, sssh_stress!, (F, G.Gs, vc, dtT), nd, R, false)
    end
end
