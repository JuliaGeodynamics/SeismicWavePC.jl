# Born modelling and misfit gradients of the staggered SBP 2/1 solvers (`sbp = :staggered`, curvilinear_staggered.jl).
#
# Born: the simulation runs with tangent numbers (`Tan`, born.jl). The node fields carry the perturbation δm as tangents
# (`ss_tangents`), and the operators, which are generic in the type of the node moduli, give every coefficient its exact
# derivative (the averages, harmonic means, 1/(ρ̄W), the rotated moduli of TTI, the impedance terms). The discrete switches
# (interface rows, the VTI form of the vertices of TTI) are taken at the background.

"Born: the value as `ss_hmean`, the tangent of the harmonic mean (also where both sides are equal: the derivative of the scheme)."
function ss_hmean(a::Tan, b::Tan, wa, wb)
    h = ss_hmean(value(a), value(b), wa, wb)
    (a.v <= 0 || b.v <= 0) && return Tan(h, zero(h))
    return Tan(h, (wa * a.d / a.v^2 + wb * b.d / b.v^2) * h^2 / (wa + wb))
end
"Σ |v|² of the values (the time step of a Born simulation: the same as that of the simulation; the guard of the PML, no copy)."
ss_sum2(V::AbstractArray{<:Tan}) = sum(x -> abs2(value(x)), V)

"""
The combinations that Born modelling and misfit gradients of the staggered SBP solvers do not support (yet): several MPI
processes.
"""
function ss_driver_checks(what; nproc, kw...)
    prod(nproc) == 1 || error("sbp = :staggered: $what on one process only (not yet with nproc = $nproc)")
    return nothing
end

"""
The tilt derivative at nodes with tilt exactly 0 (Born, gradients; staggered SBP): a vertex whose cells have no tilt takes
C55 of the VTI form (`ssbp_setup`), else the mean of the rotated C55 of its cells. These differ where the VTI form takes a
harmonic mean (interface rows): `simulate` jumps there at tilt = 0, and its one-sided limits differ from the derivative of
the VTI form that Born and the gradient give. Warn (once) when that applies.
"""
function ss_tilt_note(model, what)
    tilt = get(model.fields, :tilt, nothing)
    (tilt === nothing || !any(iszero, tilt)) && return nothing
    @warn "sbp = :staggered: $what at nodes with tilt = 0 is the derivative of the VTI form of the scheme, which `simulate` " *
          "leaves for the coupled form as soon as a tilt there is not 0 (C55 at interface rows changes: a jump of up to ~1% " *
          "in the seismograms). Start from a small tilt (e.g. 1e-6°) where you differentiate or invert for it." maxlog = 1
    return nothing
end

"""
Born modelling with the staggered SBP solvers: the simulation with `Tan` numbers (`born`), the node fields carrying the
perturbation (`ss_tangents`); the seismograms of the background and the Born seismograms (the tangents).
"""
function drive_ssbp(d::BornDriver, model; kw...)
    ss_driver_checks("Born modelling"; kw...)
    haskey(d.δm.fields, :tilt) && ss_tilt_note(model, "the Born tilt perturbation")
    P = ssbp_setup(model; kw..., δm=d.δm, tilted=true, snapshot_every=0)          # (no frames: the run differs from `simulate`)
    ssbp_steps!(P, P.it0:P.nt)
    KernelAbstractions.synchronize(P.backend)
    return ssbp_seismograms(P, nothing, value), ssbp_seismograms(P, nothing, tangent)
end

# ------------------------------------------------------------------ misfit gradients: the discrete adjoint of the time loop
# One step (n = it - 1; b = a dt/2, P = (1 - b)/(1 + b), Q = 1/(1 + b), g_v, g_s the sponge factors, r(σ) = -𝔅ᵀ W σ the
# momentum operator with unit masses, e = 𝔅 v the strains):
#   ṽ = P v + Q dt M⁻¹ r(σ),  v⁺ = g_v ṽ + forces,  d_n = S (v + v⁺)/2
#   Y, F = 𝒞_Y(e), 𝒞_F(e) (e = 𝔅 v⁺; the moduli, the moduli × τ),  R⁺_m = c1_m R_m - c2_m dt F
#   σ⁺ = g_s [σ + dt (Y + (1 + d2) F + Σ_m d1_m R⁺_m)] - moments
# 𝒞 = W⁻¹ K with K symmetric (the scheme is the gradient of a stored energy, also with TTI), so the transpose of the stress
# update is the constitutive part of the stress kernels applied to W⁻¹ × the adjoint stresses, and the transpose of the
# strains is the momentum operator: the adjoint needs no transposed stencil. Backwards, with λ, η, R̄ the adjoints of v, σ, R
# (zero at the end) and ρ_n = ∂J/∂d_n:
#   moments: their sensitivities from η;  η ← g_s η;  R̄_m ← c1_m R̄_m + dt d1_m η;  η₂ = (1 + d2) η - Σ_m c2_m R̄_m
#   gradient of the stiffness: dt ∂/∂m [⟨η, 𝒞_Y(m; e)⟩ + ⟨η₂, 𝒞_F(m; e)⟩]
#   λ ← λ - dt r(𝒞_Y(W⁻¹η) + 𝒞_F(W⁻¹η₂));  λ ← λ + ½ Sᵀρ_n;  forces: their sensitivities from λ
#   λ' = g_v λ;  gradient of M⁻¹: dt Q λ' r(σ);  of the impedance a: -(dt/2) Q λ' (v + ṽ)
#   η ← η - W 𝔅(dt Q M⁻¹ λ');  λ ← P λ' + ½ Sᵀρ_n
# The forward wavefield comes from host checkpoints every K steps, recomputed segment by segment (per step v, v⁺, r(σ) on
# the device). The gradients with respect to the stored coefficients are taken back to the model by
# `ssbp_coefficients_adjoint` (the transpose of the operators' averaging).

@inline e2at(::Nothing, c, I) = false
@inline Base.@propagate_inbounds e2at(E, c, I) = E[c][I]
@inline ss_acc!(::Nothing, I, v) = nothing
@inline Base.@propagate_inbounds ss_acc!(A, I, v) = (A[I] += v; nothing)
"∂f/∂m_j at `m` (a tuple), by a tangent in the argument j."
# (all arguments `Tan` of the type of m[1], the others with tangent 0: one argument type, inferred also for many arguments;
# τ without attenuation is `false` (`orzero`), which as `Tan` alone would be Tan{Float64}: Float64 in Float32 kernels)
@inline ss_partial(f::F, m, ::Val{j}) where {F,j} =
    (T = typeof(m[1]); tangent(f(ntuple(q -> Tan(convert(T, m[q]), ifelse(q == j, one(T), zero(T))), Val(length(m)))...)))
"`A[I] += s ∂f/∂m_j` (`A === nothing`: nothing to do, e.g. τ without attenuation)."
@inline ss_gacc!(::Nothing, I, s, f::F, m, v) where {F} = nothing
@inline Base.@propagate_inbounds ss_gacc!(A, I, s, f::F, m, v) where {F} = (A[I] += s * ss_partial(f, m, v); nothing)

"2D P-SV: the strains 𝔅 v of `F.Vx`, `F.Vz` into `E` (exx, ezz in the cells, the engineering shear strain at the vertices)."
@inline Base.@propagate_inbounds function ssbp_strains!(E, F, G, i, k)
    nx, nz = size(E[3])
    if i < nx && k < nz
        E[1][i, k], E[2][i, k] = ss_normal_strain(F, G, i, k)
    end
    E[3][i, k] = ss_shear_strain(F, G, i, k)
    return nothing
end
"2D P-SV, no tilt: Y = 𝒞_Y(E1) + 𝒞_F(E2) (`E2 === nothing`: no attenuation)."
@inline Base.@propagate_inbounds function ssbp_const!(Y, E1, E2, G, i, k)
    nx, nz = size(Y[3])
    I = CartesianIndex(i, k)
    if i < nx && k < nz
        tp, ts = orzero(G.tp, I), orzero(G.ts, I)
        z = zero(eltype(Y[1]))
        P1, S1 = ss_vti2(G.wx[I], G.wz[I], G.s13[I], z, E1[1][I], E1[2][I], z)
        P2, S2 = ss_vti2(G.wx[I], G.wz[I], G.s13[I], z, e2at(E2, 1, I), e2at(E2, 2, I), z)
        Y[1][I] = P1[1] + S1[1] + tp * P2[1] + ts * S2[1]
        Y[2][I] = P1[2] + S1[2] + tp * P2[2] + ts * S2[2]
    end
    Y[3][I] = G.muv[I] * (E1[3][I] + orzero(G.tsv, I) * e2at(E2, 3, I))
    return nothing
end
"2D P-SV, no tilt: g += dt ∂/∂m [⟨H, 𝒞_Y(m; E)⟩ + ⟨H2, 𝒞_F(m; E)⟩] for the cell moduli (wx, wz, s13, τp, τs) and C55, τs of the vertices."
@inline Base.@propagate_inbounds function ssbp_grad!(g, H, H2, E, G, dt, i, k)
    nx, nz = size(E[3])
    I = CartesianIndex(i, k)
    if i < nx && k < nz
        exx, ezz = E[1][I], E[2][I]
        hx, hz, qx, qz = H[1][I], H[2][I], e2at(H2, 1, I), e2at(H2, 2, I)
        z = zero(exx)
        φ(wx, wz, s, tp, ts) = ((P, S) = ss_vti2(wx, wz, s, z, exx, ezz, z);
                               hx * (P[1] + S[1]) + hz * (P[2] + S[2]) + qx * (tp * P[1] + ts * S[1]) + qz * (tp * P[2] + ts * S[2]))
        m = (G.wx[I], G.wz[I], G.s13[I], orzero(G.tp, I), orzero(G.ts, I))
        g.wx[I] += dt * ss_partial(φ, m, Val(1))
        g.wz[I] += dt * ss_partial(φ, m, Val(2))
        g.s13[I] += dt * ss_partial(φ, m, Val(3))
        ss_gacc!(g.tp, I, dt, φ, m, Val(4))
        ss_gacc!(g.ts, I, dt, φ, m, Val(5))
    end
    γ, q = E[3][I], e2at(H2, 3, I)
    g.muv[I] += dt * (H[3][I] + q * orzero(G.tsv, I)) * γ
    ss_acc!(g.tsv, I, dt * q * G.muv[I] * γ)
    return nothing
end
"The mean of the vertex values `A` around the cell (i, k), and of A / W (`iW`: 1/W) summed over its 4 vertices."
@inline Base.@propagate_inbounds ss_cellmean(A, i, k) = (A[i, k] + A[i+1, k] + A[i, k+1] + A[i+1, k+1]) / 4
@inline ss_cellmean(::Nothing, i, k) = false
@inline Base.@propagate_inbounds ss_cellsumw(A, iW, i, k) = A[i, k] * iW[i, k] + A[i+1, k] * iW[i+1, k] + A[i, k+1] * iW[i, k+1] + A[i+1, k+1] * iW[i+1, k+1]
@inline ss_cellsumw(::Nothing, iW, i, k) = false
"2D P-SV TTI, cells: the normal parts of 𝒞_Y(E1) + 𝒞_F(E2), and their cross terms × J/4 into `X` (as `ssbp_tti_cells!`)."
@inline Base.@propagate_inbounds function ssbp_const_tti_cells!(Y, X, E1, E2, G, i, k)
    I = CartesianIndex(i, k)
    tp, ts = orzero(G.tp, I), orzero(G.ts, I)
    sn, cs = sincos(G.tilt[I])
    z = zero(eltype(X))                          # (no attenuation: E2 zero, of the type of the fields; `false` would give Float64)
    g1, g2 = ss_cellmean(E1[3], i, k), E2 === nothing ? z : ss_cellmean(E2[3], i, k)
    e21, e22 = E2 === nothing ? (z, z) : (E2[1][I], E2[2][I])
    P1, S1 = ss_tti2(sn, cs, G.wx[I], G.wz[I], G.s13[I], G.mu[I], E1[1][I], E1[2][I], g1)
    P2, S2 = ss_tti2(sn, cs, G.wx[I], G.wz[I], G.s13[I], G.mu[I], e21, e22, g2)
    Y[1][I] = P1[1] + S1[1] + tp * P2[1] + ts * S2[1]
    Y[2][I] = P1[2] + S1[2] + tp * P2[2] + ts * S2[2]
    kp, ks = G.Kp[I], G.Ks[I]
    X[I] = G.J4[I] * (P1[3] + S1[3] - (kp + ks) * g1 + tp * (P2[3] - kp * g2) + ts * (S2[3] - ks * g2))
    return nothing
end
"2D P-SV TTI, vertices: the shear part C̄55 γ1 + C̄55τ γ2 + the cross terms of the adjacent cells / W."
@inline Base.@propagate_inbounds function ssbp_const_tti_vertices!(Y, X, E1, E2, G, i, k)
    nx, nz = size(Y[3])
    I = CartesianIndex(i, k)
    y = zero(eltype(X))
    for b in max(k - 1, 1):min(k, nz - 1), a in max(i - 1, 1):min(i, nx - 1)
        y += X[a, b]
    end
    Y[3][I] = G.C55[I] * E1[3][I] + orzero(G.C55t, I) * e2at(E2, 3, I) + y * G.iWv[I]
    return nothing
end
"2D P-SV TTI: the gradient with respect to the cell moduli (wx, wz, s13, C55, tilt, τp, τs, Kp, Ks) and C̄55, C̄55τ of the vertices."
@inline Base.@propagate_inbounds function ssbp_grad_tti!(g, H, H2, E, G, dt, i, k)
    nx, nz = size(E[3])
    I = CartesianIndex(i, k)
    if i < nx && k < nz
        exx, ezz, γ = E[1][I], E[2][I], ss_cellmean(E[3], i, k)
        hx, hz, qx, qz = H[1][I], H[2][I], e2at(H2, 1, I), e2at(H2, 2, I)
        h1, h2 = ss_cellsumw(H[3], G.iWv, i, k), ss_cellsumw(H2 === nothing ? nothing : H2[3], G.iWv, i, k)
        J4 = G.J4[I]
        function φ(wx, wz, s, mu, θ, tp, ts, kp, ks)
            sn, cs = sincos(θ)
            P, S = ss_tti2(sn, cs, wx, wz, s, mu, exx, ezz, γ)
            return hx * (P[1] + S[1]) + hz * (P[2] + S[2]) + qx * (tp * P[1] + ts * S[1]) + qz * (tp * P[2] + ts * S[2]) +
                   J4 * ((P[3] + S[3] - (kp + ks) * γ) * h1 + (tp * (P[3] - kp * γ) + ts * (S[3] - ks * γ)) * h2)
        end
        m = (G.wx[I], G.wz[I], G.s13[I], G.mu[I], G.tilt[I], orzero(G.tp, I), orzero(G.ts, I), G.Kp[I], G.Ks[I])
        g.wx[I] += dt * ss_partial(φ, m, Val(1))
        g.wz[I] += dt * ss_partial(φ, m, Val(2))
        g.s13[I] += dt * ss_partial(φ, m, Val(3))
        g.mu[I] += dt * ss_partial(φ, m, Val(4))
        g.tilt[I] += dt * ss_partial(φ, m, Val(5))
        ss_gacc!(g.tp, I, dt, φ, m, Val(6))
        ss_gacc!(g.ts, I, dt, φ, m, Val(7))
        g.Kp[I] += dt * ss_partial(φ, m, Val(8))
        g.Ks[I] += dt * ss_partial(φ, m, Val(9))
    end
    γv = E[3][I]                               # (not γ: captured by φ above)
    g.C55[I] += dt * H[3][I] * γv
    ss_acc!(g.C55t, I, dt * e2at(H2, 3, I) * γv)
    return nothing
end

"The adjoint residual at the stations: `A[c][L] += s w R[itw, c, n]` (the transpose of the interpolation `ss_samp`)."
Base.@propagate_inbounds function ssbp_residual!(A, St, R, itw, s)
    for n in axes(St.w, 3), c in 1:length(A), a in axes(St.w, 2)
        A[c][St.L[c, a, n]] += s * St.w[c, a, n] * R[itw, c, n]
    end
    return nothing
end
"""
Source sensitivities per entry m of the unit table `U` (amplitude u = weight × 1/M or 1/W): `S[m] += f s(n, it) A[q][L]`, and
∂J/∂(rate) of the source `gm[n, it] += f dt' u c(n, q) A[q][L]` (`c`: the source components of the entries, `dts`: dt for
forces, -dt for moment tensors).
"""
Base.@propagate_inbounds function ssbp_source_sens!(S, gm, A, U, C, it, f, dts)
    for m in 1:U.m
        q, L, n = U.q[m], U.L[m], U.n[m]
        x = A[q][L]
        S[m] += f * U.s[n, it] * x
        gm[n, it] += dts * U.a[m] * C[m] * x
    end
    return nothing
end

"The impedance coefficients of `ss_edges` (`E`) as a full array of size `sz` (host)."
ss_edge_full(E, sz) = (h = map(Array, E); [ss_edge(h, i, k, sz[1]) for i in 1:sz[1], k in 1:sz[2]])
@inline ss_tangent(x::Tan) = x.d
@inline ss_tangent(x::Real) = zero(x)

"""
The parts of the adjoint that depend on the solver (2D P-SV): the gradient arrays `g` of the stored coefficients, the strains
`strains!(E, F)`, the constitutive part `cst!(Y, E1, E2)`, the stiffness gradient `grad!(H, H2, E, dt)`, the momentum
operator, the full impedance arrays per velocity, the memory variables per stress component.
"""
function ss_adjoint_ops(O, backend, ::Val{:psv})
    (; G, nd, F) = O
    z(A) = (B = similar(A); fill!(B, 0); B)
    zc, zv = () -> z(F.Sxx), () -> z(F.Sxz)
    att = O.attenuation
    tti = G.Gt !== nothing
    Gg = tti ? merge(G.Gt, G.Gv) : G.Gs
    g = tti ? (; wx=zc(), wz=zc(), s13=zc(), mu=zc(), tilt=zc(), tp=att ? zc() : nothing, ts=att ? zc() : nothing, Kp=zc(), Ks=zc(),
               C55=zv(), C55t=att ? zv() : nothing) :
              (; wx=zc(), wz=zc(), s13=zc(), tp=att ? zc() : nothing, ts=att ? zc() : nothing, muv=zv(), tsv=att ? zv() : nothing)
    X = zc()
    cst! = if tti
        (Y, E1, E2) -> (ssbp_launch!(backend, ssbp_const_tti_cells!, (Y, X, E1, E2, Gg), nd, nothing, true);
                        ssbp_launch!(backend, ssbp_const_tti_vertices!, (Y, X, E1, E2, Gg), nd, nothing, false))
    else
        (Y, E1, E2) -> ssbp_launch!(backend, ssbp_const!, (Y, E1, E2, Gg), nd, nothing, false)
    end
    gk = tti ? ssbp_grad_tti! : ssbp_grad!
    grad!(H, H2, E, dt) = ssbp_launch!(backend, gk, (g, H, H2, E, Gg, dt), nd, nothing, false)
    strains!(E, Fv) = ssbp_launch!(backend, ssbp_strains!, (E, Fv, G.metric), nd, nothing, false)
    afull = (O.loc(ss_edge_full(G.Gm.ax, size(F.Vx))), O.loc(ss_edge_full(G.Gm.az, size(F.Vz))))
    return (; g, cst!, grad!, strains!, momentum_on! = ssbp_momentum_on!, afull, rn=(:R11, :R22, :R12), coefficients=ssbp_coefficients_adjoint)
end

"2D SH: the strains 𝔅 v of `F.Vy` into `E` in the order of the stresses (eyz at (v, c), exy at (c, v))."
@inline Base.@propagate_inbounds function sssh_strains!(E, F, G, i, k)
    nx, nz = size(F.Vy)
    k < nz && (E[1][i, k] = sssh_eyz(F, G, i, k))
    i < nx && (E[2][i, k] = sssh_exy(F, G, i, k))
    return nothing
end
"2D SH, no tilt: Y = 𝒞_Y(E1) + 𝒞_F(E2) (σyz with C44, σxy with C66; `E2 === nothing`: no attenuation)."
@inline Base.@propagate_inbounds function sssh_const!(Y, E1, E2, G, i, k)
    nx, nz = size(Y[1], 1), size(Y[2], 2)
    I = CartesianIndex(i, k)
    k < nz && (Y[1][I] = G.m44[I] * (E1[1][I] + orzero(G.tsyz, I) * e2at(E2, 1, I)))
    i < nx && (Y[2][I] = G.m66[I] * (E1[2][I] + orzero(G.tsxy, I) * e2at(E2, 2, I)))
    return nothing
end
"2D SH, no tilt: g += dt ∂/∂m [⟨H, 𝒞_Y(m; E)⟩ + ⟨H2, 𝒞_F(m; E)⟩] for C44, τs of the (v, c) points and C66, τs of the (c, v) points."
@inline Base.@propagate_inbounds function sssh_grad!(g, H, H2, E, G, dt, i, k)
    nx, nz = size(E[1], 1), size(E[2], 2)
    I = CartesianIndex(i, k)
    if k < nz
        ez, qz = E[1][I], e2at(H2, 1, I)
        g.m44[I] += dt * (H[1][I] + qz * orzero(G.tsyz, I)) * ez
        ss_acc!(g.tsyz, I, dt * qz * G.m44[I] * ez)
    end
    if i < nx
        ex, qx = E[2][I], e2at(H2, 2, I)
        g.m66[I] += dt * (H[2][I] + qx * orzero(G.tsxy, I)) * ex
        ss_acc!(g.tsxy, I, dt * qx * G.m66[I] * ex)
    end
    return nothing
end
"SH TTI: the cross terms (yxy, yyz) of a cell with the strains (gxy, gyz) (as `sssh_tti_cells!`; `q`: J/2)."
@inline function sssh_cross(sn, cs, m6, m4, q, gxy, gyz)
    d1, d2 = m6 * (cs * gxy - sn * gyz), m4 * (sn * gxy + cs * gyz)
    return q * (cs * d1 + sn * d2 - (cs * cs * m6 + sn * sn * m4) * gxy), q * (cs * d2 - sn * d1 - (sn * sn * m6 + cs * cs * m4) * gyz)
end
"The strains (exy, eyz) of the stress points `E` averaged to the cell (i, k) (`nothing`: zero)."
@inline Base.@propagate_inbounds sssh_cellstrains(E, i, k) = ((E[2][i, k] + E[2][i, k+1]) / 2, (E[1][i, k] + E[1][i+1, k]) / 2)
@inline sssh_cellstrains(::Nothing, i, k) = (false, false)
"Σ H / W of the 2 σxy and the 2 σyz points of the cell (i, k) (`nothing`: zero)."
@inline Base.@propagate_inbounds sssh_cellsumw(H, G, i, k) =
    (H[2][i, k] * G.iWxy[i, k] + H[2][i, k+1] * G.iWxy[i, k+1], H[1][i, k] * G.iWyz[i, k] + H[1][i+1, k] * G.iWyz[i+1, k])
@inline sssh_cellsumw(::Nothing, G, i, k) = (false, false)
"SH TTI, cells: the cross terms of 𝒞_Y(E1) + 𝒞_F(E2) into `X` (σyz, σxy: as `sssh_tti_cells!`)."
@inline Base.@propagate_inbounds function sssh_const_tti_cells!(Y, X, E1, E2, G, i, k)
    I = CartesianIndex(i, k)
    sn, cs = sincos(G.tilt[I])
    m6, m4, q, ts = G.m66[I], G.m44[I], G.J2[I], orzero(G.ts, I)
    a = sssh_cross(sn, cs, m6, m4, q, sssh_cellstrains(E1, i, k)...)
    b = sssh_cross(sn, cs, m6, m4, q, sssh_cellstrains(E2, i, k)...)
    X[1][I] = a[2] + ts * b[2]
    X[2][I] = a[1] + ts * b[1]
    return nothing
end
"SH TTI, stress points: C̄ γ1 + C̄τ γ2 + the cross terms of the (up to 2) adjacent cells / W (as `sssh_tti_points!`)."
@inline Base.@propagate_inbounds function sssh_const_tti_points!(Y, X, E1, E2, G, i, k)
    nx, nz = size(Y[1], 1), size(Y[2], 2)
    I = CartesianIndex(i, k)
    if k < nz
        y = zero(eltype(X[1]))
        for a in max(i - 1, 1):min(i, nx - 1)
            y += X[1][a, k]
        end
        Y[1][I] = G.Cyz4[I] * E1[1][I] + orzero(G.Cyzt, I) * e2at(E2, 1, I) + y * G.iWyz[I]
    end
    if i < nx
        y = zero(eltype(X[2]))
        for b in max(k - 1, 1):min(k, nz - 1)
            y += X[2][i, b]
        end
        Y[2][I] = G.Cxy[I] * E1[2][I] + orzero(G.Cxyt, I) * e2at(E2, 2, I) + y * G.iWxy[I]
    end
    return nothing
end
"SH TTI: the gradient with respect to the cell moduli (C66, C44, tilt, τs) and C̄, C̄τ of the stress points."
@inline Base.@propagate_inbounds function sssh_grad_tti!(g, H, H2, E, G, dt, i, k)
    nx, nz = size(E[1], 1), size(E[2], 2)
    I = CartesianIndex(i, k)
    if i < nx && k < nz
        gxy, gyz = sssh_cellstrains(E, i, k)
        hxy, hyz = sssh_cellsumw(H, G, i, k)
        qxy, qyz = sssh_cellsumw(H2, G, i, k)
        J2 = G.J2[I]
        function φ(m6, m4, θ, ts)
            y = sssh_cross(sin(θ), cos(θ), m6, m4, J2, gxy, gyz)
            return y[1] * (hxy + ts * qxy) + y[2] * (hyz + ts * qyz)
        end
        m = (G.m66[I], G.m44[I], G.tilt[I], orzero(G.ts, I))
        g.m66[I] += dt * ss_partial(φ, m, Val(1))
        g.m44[I] += dt * ss_partial(φ, m, Val(2))
        g.tilt[I] += dt * ss_partial(φ, m, Val(3))
        ss_gacc!(g.ts, I, dt, φ, m, Val(4))
    end
    if k < nz
        ez = E[1][I]
        g.Cyz4[I] += dt * H[1][I] * ez
        ss_acc!(g.Cyzt, I, dt * e2at(H2, 1, I) * ez)
    end
    if i < nx
        ex = E[2][I]
        g.Cxy[I] += dt * H[2][I] * ex
        ss_acc!(g.Cxyt, I, dt * e2at(H2, 2, I) * ex)
    end
    return nothing
end

"The parts of the adjoint that depend on the solver: 2D SH (as the P-SV method; the stresses in the order σyz, σxy)."
function ss_adjoint_ops(O, backend, ::Val{:sh})
    (; G, nd, F) = O
    z(A) = (B = similar(A); fill!(B, 0); B)
    zyz, zxy = () -> z(F.Syz), () -> z(F.Sxy)
    att = O.attenuation
    tti = G.Gt !== nothing
    o(f) = att ? f() : nothing
    # (every variable that a closure captures assigned once: Julia boxes those assigned in two branches)
    zc = () -> z(F.Yxy)
    Gg = tti ? merge(G.Gt, G.Gp) : G.Gs
    g = tti ? (; m66=zc(), m44=zc(), tilt=zc(), ts=o(zc), Cyz4=zyz(), Cyzt=o(zyz), Cxy=zxy(), Cxyt=o(zxy)) :
              (; m44=zyz(), m66=zxy(), tsyz=o(zyz), tsxy=o(zxy))
    X = tti ? (zc(), zc()) : nothing
    cst! = if tti
        (Y, E1, E2) -> (ssbp_launch!(backend, sssh_const_tti_cells!, (Y, X, E1, E2, Gg), nd, nothing, true);
                        ssbp_launch!(backend, sssh_const_tti_points!, (Y, X, E1, E2, Gg), nd, nothing, false))
    else
        (Y, E1, E2) -> ssbp_launch!(backend, sssh_const!, (Y, E1, E2, Gg), nd, nothing, false)
    end
    gk = tti ? sssh_grad_tti! : sssh_grad!
    grad!(H, H2, E, dt) = ssbp_launch!(backend, gk, (g, H, H2, E, Gg, dt), nd, nothing, false)
    strains!(E, Fv) = ssbp_launch!(backend, sssh_strains!, (E, Fv, G.metric), nd, nothing, false)
    afull = (O.loc(ss_edge_full(G.Gm.ay, size(F.Vy))),)
    return (; g, cst!, grad!, strains!, momentum_on! = sssh_momentum_on!, afull, rn=(:R23, :R12), coefficients=sssh_coefficients_adjoint)
end

"3D: the strains 𝔅 v into `E` (exx, eyy, ezz in the cells; eyz, exz, exy on the x-, y- and z-edges; after `ssbp3_grad!`)."
@inline Base.@propagate_inbounds function ssbp3_strains!(E, F, G, i, j, k)
    nx, ny, nz = size(E[6], 1), size(E[6], 2), size(E[5], 3)
    if i < nx && j < ny && k < nz
        E[1][i, j, k], E[2][i, j, k], E[3][i, j, k] = ss3_normal_strain(F, G, i, j, k)
    end
    i < nx && (E[4][i, j, k] = ss3_eyz(F, G, i, j, k))
    j < ny && (E[5][i, j, k] = ss3_exz(F, G, i, j, k))
    k < nz && (E[6][i, j, k] = ss3_exy(F, G, i, j, k))
    return nothing
end
"The normal strains of the cell I in `E` (`nothing`: zero)."
@inline Base.@propagate_inbounds ss3_cellnormal(E, I) = (E[1][I], E[2][I], E[3][I])
@inline ss3_cellnormal(::Nothing, I) = (false, false, false)
"The shear strains (yz, xz, xy) of the edges `E` averaged to the cell (i, j, k) (`nothing`: zero; as `ssbp3_tti_cells!`)."
@inline Base.@propagate_inbounds ss3_cellshear(E, i, j, k) =
    ((E[4][i, j, k] + E[4][i, j+1, k] + E[4][i, j, k+1] + E[4][i, j+1, k+1]) / 4,
     (E[5][i, j, k] + E[5][i+1, j, k] + E[5][i, j, k+1] + E[5][i+1, j, k+1]) / 4,
     (E[6][i, j, k] + E[6][i+1, j, k] + E[6][i, j+1, k] + E[6][i+1, j+1, k]) / 4)
@inline ss3_cellshear(::Nothing, i, j, k) = (false, false, false)
"Σ H / W over the 4 edges of each kind (yz, xz, xy) of the cell (i, j, k) (`nothing`: zero)."
@inline Base.@propagate_inbounds ss3_cellsumw(H, G, i, j, k) =
    (H[4][i, j, k] * G.iWx[i, j, k] + H[4][i, j+1, k] * G.iWx[i, j+1, k] + H[4][i, j, k+1] * G.iWx[i, j, k+1] + H[4][i, j+1, k+1] * G.iWx[i, j+1, k+1],
     H[5][i, j, k] * G.iWy[i, j, k] + H[5][i+1, j, k] * G.iWy[i+1, j, k] + H[5][i, j, k+1] * G.iWy[i, j, k+1] + H[5][i+1, j, k+1] * G.iWy[i+1, j, k+1],
     H[6][i, j, k] * G.iWz[i, j, k] + H[6][i+1, j, k] * G.iWz[i+1, j, k] + H[6][i, j+1, k] * G.iWz[i, j+1, k] + H[6][i+1, j+1, k] * G.iWz[i+1, j+1, k])
@inline ss3_cellsumw(::Nothing, G, i, j, k) = (false, false, false)
"3D, no tilt: Y = 𝒞_Y(E1) + 𝒞_F(E2) (`E2 === nothing`: no attenuation)."
@inline Base.@propagate_inbounds function ssbp3_const!(Y, E1, E2, G, i, j, k)
    nx, ny, nz = size(Y[6], 1), size(Y[6], 2), size(Y[5], 3)
    I = CartesianIndex(i, j, k)
    if i < nx && j < ny && k < nz
        tp, ts = orzero(G.tp, I), orzero(G.ts, I)
        z = zero(eltype(Y[1]))
        P1, S1 = ss_vti3(G.wx[I], G.wz[I], G.s13[I], z, G.mu66[I], (ss3_cellnormal(E1, I)..., z, z, z))
        P2, S2 = ss_vti3(G.wx[I], G.wz[I], G.s13[I], z, G.mu66[I], (ss3_cellnormal(E2, I)..., z, z, z))
        Y[1][I] = P1[1] + S1[1] + tp * P2[1] + ts * S2[1]
        Y[2][I] = P1[2] + S1[2] + tp * P2[2] + ts * S2[2]
        Y[3][I] = P1[3] + S1[3] + tp * P2[3] + ts * S2[3]
    end
    i < nx && (Y[4][I] = G.mux[I] * (E1[4][I] + orzero(G.tsx, I) * e2at(E2, 4, I)))
    j < ny && (Y[5][I] = G.muy[I] * (E1[5][I] + orzero(G.tsy, I) * e2at(E2, 5, I)))
    k < nz && (Y[6][I] = G.muz[I] * (E1[6][I] + orzero(G.tsz, I) * e2at(E2, 6, I)))
    return nothing
end
"3D, no tilt: g += dt ∂/∂m [⟨H, 𝒞_Y(m; E)⟩ + ⟨H2, 𝒞_F(m; E)⟩] for the cell moduli (wx, wz, s13, C66, τp, τs) and C, τs of the edges."
@inline Base.@propagate_inbounds function ssbp3_stiffgrad!(g, H, H2, E, G, dt, i, j, k)
    nx, ny, nz = size(E[6], 1), size(E[6], 2), size(E[5], 3)
    I = CartesianIndex(i, j, k)
    if i < nx && j < ny && k < nz
        e = ss3_cellnormal(E, I)
        h, q = ss3_cellnormal(H, I), ss3_cellnormal(H2, I)
        z = zero(e[1])
        function φ(wx, wz, s, m6, tp, ts)
            P, S = ss_vti3(wx, wz, s, z, m6, (e..., z, z, z))
            return h[1] * (P[1] + S[1]) + h[2] * (P[2] + S[2]) + h[3] * (P[3] + S[3]) +
                   q[1] * (tp * P[1] + ts * S[1]) + q[2] * (tp * P[2] + ts * S[2]) + q[3] * (tp * P[3] + ts * S[3])
        end
        m = (G.wx[I], G.wz[I], G.s13[I], G.mu66[I], orzero(G.tp, I), orzero(G.ts, I))
        g.wx[I] += dt * ss_partial(φ, m, Val(1))
        g.wz[I] += dt * ss_partial(φ, m, Val(2))
        g.s13[I] += dt * ss_partial(φ, m, Val(3))
        g.mu66[I] += dt * ss_partial(φ, m, Val(4))
        ss_gacc!(g.tp, I, dt, φ, m, Val(5))
        ss_gacc!(g.ts, I, dt, φ, m, Val(6))
    end
    i < nx && ss3_edgegrad!(g.mux, g.tsx, G.mux, G.tsx, H, H2, E, 4, I, dt)
    j < ny && ss3_edgegrad!(g.muy, g.tsy, G.muy, G.tsy, H, H2, E, 5, I, dt)
    k < nz && ss3_edgegrad!(g.muz, g.tsz, G.muz, G.tsz, H, H2, E, 6, I, dt)
    return nothing
end
"The gradient of the modulus `m` and τ (`t`) of an edge of the stress component c (the VTI form: m (γ1 + τ γ2))."
@inline Base.@propagate_inbounds function ss3_edgegrad!(gm, gt, m, t, H, H2, E, c, I, dt)
    e, q = E[c][I], e2at(H2, c, I)
    gm[I] += dt * (H[c][I] + q * orzero(t, I)) * e
    ss_acc!(gt, I, dt * q * m[I] * e)
    return nothing
end
"3D TTI, cells: the normal parts of 𝒞_Y(E1) + 𝒞_F(E2), and their shear cross terms × J/4 into `X` (as `ssbp3_tti_cells!`)."
@inline Base.@propagate_inbounds function ssbp3_const_tti_cells!(Y, X, E1, E2, G, i, j, k)
    I = CartesianIndex(i, j, k)
    tp, ts = orzero(G.tp, I), orzero(G.ts, I)
    z = zero(eltype(X[1]))                       # (no attenuation: E2 zero, of the type of the fields; `false` would give Float64)
    g1, g2 = ss3_cellshear(E1, i, j, k), E2 === nothing ? (z, z, z) : ss3_cellshear(E2, i, j, k)
    n2 = E2 === nothing ? (z, z, z) : ss3_cellnormal(E2, I)
    θ, φ, wx, wz, s, mu, m6 = G.tilt[I], G.azim[I], G.wx[I], G.wz[I], G.s13[I], G.mu[I], G.mu66[I]
    P1, S1 = ss_tti3(θ, φ, wx, wz, s, mu, m6, (ss3_cellnormal(E1, I)..., g1...))
    P2, S2 = ss_tti3(θ, φ, wx, wz, s, mu, m6, (n2..., g2...))
    Y[1][I] = P1[1] + S1[1] + tp * P2[1] + ts * S2[1]
    Y[2][I] = P1[2] + S1[2] + tp * P2[2] + ts * S2[2]
    Y[3][I] = P1[3] + S1[3] + tp * P2[3] + ts * S2[3]
    q = G.J4[I]
    for c in 1:3
        kp, ks = G.Kp[c][I], G.Ks[c][I]
        X[c][I] = q * (P1[3+c] + S1[3+c] - (kp + ks) * g1[c] + tp * (P2[3+c] - kp * g2[c]) + ts * (S2[3+c] - ks * g2[c]))
    end
    return nothing
end
"3D TTI, edges: C̄ γ1 + C̄τ γ2 + the cross terms of the (up to 4) adjacent cells / W (as `ssbp3_tti_edges!`)."
@inline Base.@propagate_inbounds function ssbp3_const_tti_edges!(Y, X, E1, E2, G, i, j, k)
    nx, ny, nz = size(Y[6], 1), size(Y[6], 2), size(Y[5], 3)
    I = CartesianIndex(i, j, k)
    T = eltype(X[1])
    if i < nx
        y = zero(T)
        for c in max(k - 1, 1):min(k, nz - 1), b in max(j - 1, 1):min(j, ny - 1)
            y += X[1][i, b, c]
        end
        Y[4][I] = G.C44[I] * E1[4][I] + orzero(G.C44t, I) * e2at(E2, 4, I) + y * G.iWx[I]
    end
    if j < ny
        y = zero(T)
        for c in max(k - 1, 1):min(k, nz - 1), a in max(i - 1, 1):min(i, nx - 1)
            y += X[2][a, j, c]
        end
        Y[5][I] = G.C55[I] * E1[5][I] + orzero(G.C55t, I) * e2at(E2, 5, I) + y * G.iWy[I]
    end
    if k < nz
        y = zero(T)
        for b in max(j - 1, 1):min(j, ny - 1), a in max(i - 1, 1):min(i, nx - 1)
            y += X[3][a, b, k]
        end
        Y[6][I] = G.C66[I] * E1[6][I] + orzero(G.C66t, I) * e2at(E2, 6, I) + y * G.iWz[I]
    end
    return nothing
end
"""
3D TTI: the gradient with respect to the cell moduli (wx, wz, s13, C55, C66, tilt, azimuth, τp, τs; the diagonal shear
moduli Kp, Ks of the cross terms, in which the terms are linear) and C̄, C̄τ of the edges.
"""
@inline Base.@propagate_inbounds function ssbp3_stiffgrad_tti!(g, H, H2, E, G, dt, i, j, k)
    nx, ny, nz = size(E[6], 1), size(E[6], 2), size(E[5], 3)
    I = CartesianIndex(i, j, k)
    if i < nx && j < ny && k < nz
        e, γ = ss3_cellnormal(E, I), ss3_cellshear(E, i, j, k)
        h, q = ss3_cellnormal(H, I), ss3_cellnormal(H2, I)
        h1, h2 = ss3_cellsumw(H, G, i, j, k), ss3_cellsumw(H2, G, i, j, k)
        J4 = G.J4[I]
        function φ(wx, wz, s, mu, m6, θ, az, tp, ts)
            P, S = ss_tti3(θ, az, wx, wz, s, mu, m6, (e..., γ...))
            r = h[1] * (P[1] + S[1]) + h[2] * (P[2] + S[2]) + h[3] * (P[3] + S[3]) +
                q[1] * (tp * P[1] + ts * S[1]) + q[2] * (tp * P[2] + ts * S[2]) + q[3] * (tp * P[3] + ts * S[3])
            for c in 1:3
                r += J4 * ((P[3+c] + S[3+c]) * h1[c] + (tp * P[3+c] + ts * S[3+c]) * h2[c])
            end
            return r
        end
        m = (G.wx[I], G.wz[I], G.s13[I], G.mu[I], G.mu66[I], G.tilt[I], G.azim[I], orzero(G.tp, I), orzero(G.ts, I))
        g.wx[I] += dt * ss_partial(φ, m, Val(1))
        g.wz[I] += dt * ss_partial(φ, m, Val(2))
        g.s13[I] += dt * ss_partial(φ, m, Val(3))
        g.mu[I] += dt * ss_partial(φ, m, Val(4))
        g.mu66[I] += dt * ss_partial(φ, m, Val(5))
        g.tilt[I] += dt * ss_partial(φ, m, Val(6))
        g.azim[I] += dt * ss_partial(φ, m, Val(7))
        ss_gacc!(g.tp, I, dt, φ, m, Val(8))
        ss_gacc!(g.ts, I, dt, φ, m, Val(9))
        # (the terms -(Kp + Ks) γ1 h1 - (τp Kp + τs Ks) γ2 h2 of the cross terms; τ: their part in Kp, Ks)
        τp, τs = orzero(G.tp, I), orzero(G.ts, I)
        for c in 1:3
            g.Kp[c][I] -= dt * J4 * γ[c] * (h1[c] + τp * h2[c])
            g.Ks[c][I] -= dt * J4 * γ[c] * (h1[c] + τs * h2[c])
        end
        ss_acc!(g.tp, I, -dt * J4 * sum(c -> G.Kp[c][I] * γ[c] * h2[c], 1:3))
        ss_acc!(g.ts, I, -dt * J4 * sum(c -> G.Ks[c][I] * γ[c] * h2[c], 1:3))
    end
    i < nx && ss3_edgegrad_tti!(g.C44, g.C44t, H, H2, E, 4, I, dt)
    j < ny && ss3_edgegrad_tti!(g.C55, g.C55t, H, H2, E, 5, I, dt)
    k < nz && ss3_edgegrad_tti!(g.C66, g.C66t, H, H2, E, 6, I, dt)
    return nothing
end
"The gradient of C̄ and C̄τ of an edge of the stress component c."
@inline Base.@propagate_inbounds function ss3_edgegrad_tti!(gC, gCt, H, H2, E, c, I, dt)
    e = E[c][I]
    gC[I] += dt * H[c][I] * e
    ss_acc!(gCt, I, dt * e2at(H2, c, I) * e)
    return nothing
end

"The parts of the adjoint that depend on the solver: 3D (as the 2D P-SV method)."
function ss_adjoint_ops(O, backend, ::Val{3})
    (; G, nd, F) = O
    z(A) = (B = similar(A); fill!(B, 0); B)
    zc, zx, zy, zz = () -> z(F.Sxx), () -> z(F.Syz), () -> z(F.Sxz), () -> z(F.Sxy)
    att = O.attenuation
    tti = G.Gt !== nothing
    o(f) = att ? f() : nothing
    # (every variable that a closure captures assigned once: Julia boxes those assigned in two branches)
    Gg = tti ? merge(G.Gt, G.Ge) : G.Gs
    g = tti ? (; wx=zc(), wz=zc(), s13=zc(), mu=zc(), mu66=zc(), tilt=zc(), azim=zc(), tp=o(zc), ts=o(zc), Kp=(zc(), zc(), zc()),
               Ks=(zc(), zc(), zc()), C44=zx(), C55=zy(), C66=zz(), C44t=o(zx), C55t=o(zy), C66t=o(zz)) :
              (; wx=zc(), wz=zc(), s13=zc(), mu66=zc(), tp=o(zc), ts=o(zc), mux=zx(), muy=zy(), muz=zz(), tsx=o(zx), tsy=o(zy), tsz=o(zz))
    X = tti ? (zc(), zc(), zc()) : nothing
    cst! = if tti
        (Y, E1, E2) -> (ssbp_launch!(backend, ssbp3_const_tti_cells!, (Y, X, E1, E2, Gg), nd, nothing, true);
                        ssbp_launch!(backend, ssbp3_const_tti_edges!, (Y, X, E1, E2, Gg), nd, nothing, false))
    else
        (Y, E1, E2) -> ssbp_launch!(backend, ssbp3_const!, (Y, E1, E2, Gg), nd, nothing, false)
    end
    gk = tti ? ssbp3_stiffgrad_tti! : ssbp3_stiffgrad!
    grad!(H, H2, E, dt) = ssbp_launch!(backend, gk, (g, H, H2, E, Gg, dt), nd, nothing, false)
    strains!(E, Fv) = (ssbp_launch!(backend, ssbp3_grad!, (Fv,), nd, nothing, false);
                       ssbp_launch!(backend, ssbp3_strains!, (E, Fv, G.metricG), nd, nothing, false))
    afull = (G.Gm.ax, G.Gm.ay, G.Gm.az)
    return (; g, cst!, grad!, strains!, momentum_on! = ssbp3_momentum_on!, afull, rn=(:R11, :R22, :R33, :R23, :R13, :R12), coefficients=ssbp3_coefficients_adjoint)
end

# Acoustic (wave = :acoustic): the stress P, σ += dt K 𝔅̃ v with 𝔅̃ v = -(exx + ezz) (3D: -(exx + eyy + ezz)) and r(P) =
# -𝔅̃ᵀ W P = 𝔅ₙᵀ W P (`ssac_momentum_on!`); the stored coefficient is K = wz² of the cells.
"Acoustic: the strain 𝔅̃ v of the cell (i, k) or (i, j, k) (3D: after `ssbp3_grad!`) into `E`."
@inline Base.@propagate_inbounds ssac_strains!(E, F, G, i, k) = (E[1][i, k] = -sum(ss_normal_strain(F, G, i, k)); nothing)
@inline Base.@propagate_inbounds ssac_strains!(E, F, G, i, j, k) = (E[1][i, j, k] = -sum(ss3_normal_strain(F, G, i, j, k)); nothing)
"Acoustic: Y = K E1 (no attenuation) in a cell."
@inline Base.@propagate_inbounds ssac_const!(Y, E1, G, I::Vararg{Int,N}) where {N} = (Y[1][I...] = G.K[I...] * E1[1][I...]; nothing)
"Acoustic: g += dt ∂/∂K ⟨H, K E⟩ in a cell."
@inline Base.@propagate_inbounds ssac_grad!(g, H, E, G, dt, I::Vararg{Int,N}) where {N} = (g.K[I...] += dt * H[1][I...] * E[1][I...]; nothing)

"The parts of the adjoint that depend on the solver: acoustic, 2D (`Val(:ac)`) and 3D (`Val(:ac3)`), the stress P."
function ss_adjoint_ops(O, backend, v::Union{Val{:ac},Val{:ac3}})
    (; G, nd, F) = O
    g = (; K=fill!(similar(F.P), 0))
    cst!(Y, E1, E2) = ssbp_launch!(backend, ssac_const!, (Y, E1, G.Gp), nd, nothing, true)
    grad!(H, H2, E, dt) = ssbp_launch!(backend, ssac_grad!, (g, H, E, G.Gp, dt), nd, nothing, true)
    strains! = v isa Val{:ac3} ?
        ((E, Fv) -> (ssbp_launch!(backend, ssbp3_grad!, (Fv,), nd, nothing, false);
                     ssbp_launch!(backend, ssac_strains!, (E, Fv, G.Gp), nd, nothing, true))) :
        ((E, Fv) -> ssbp_launch!(backend, ssac_strains!, (E, Fv, G.Gp), nd, nothing, true))
    afull = v isa Val{:ac3} ? (G.Gm.ax, G.Gm.ay, G.Gm.az) :
            (O.loc(ss_edge_full(G.Gm.ax, size(F.Vx))), O.loc(ss_edge_full(G.Gm.az, size(F.Vz))))
    return (; g, cst!, grad!, strains!, momentum_on! = v isa Val{:ac3} ? ssac3_momentum_on! : ssac_momentum_on!, afull, rn=(),
            coefficients=ssac_coefficients_adjoint)
end

"""
Misfit gradients with the staggered SBP solvers (`misfit_gradient`): the forward simulation with checkpoints, the adjoint
backwards (see above), the gradient with respect to the model fields and the sources.
"""
function drive_ssbp(d::CurvilinearGradient, model; kw...)
    ss_driver_checks("misfit gradients"; kw...)
    kw[:absorber] in (:pml, :mpml) &&
        error("sbp = :staggered: misfit gradients with absorber = :$(kw[:absorber]) are not supported (the adjoint of the PML memory variables); use absorber = :cerjan or :impedance")
    ss_tilt_note(model, "the tilt gradient")
    P = ssbp_setup(model; kw..., tilted=true, snapshot_every=0, adjoint=true)       # (no frames: the forward run is done twice)
    O = P.ops
    (; backend, nt, vel, str, F, record_every, dtT, vc, nst) = P
    FT = eltype(vel[1])
    nV, nS = length(vel), length(str)
    A = ss_adjoint_ops(O, backend, haskey(F, :P) ? (O.N == 3 ? Val(:ac3) : Val(:ac)) : O.N == 3 ? Val(3) : haskey(F, :Vy) ? Val(:sh) : Val(:psv))
    z(X) = (B = similar(X); fill!(B, 0); B)
    # 1. forward, with checkpoints (host) every K steps; the misfit and its residual. K balances the memory of the
    # checkpoints (host: nt/K states) and of the steps of a segment (device: per step v and r(σ), 2 velocity sets)
    state = map(k -> getfield(F, k), O.ckfields)
    nstate, nvel = sum(length, state), sum(length, vel)
    K = clamp(something(d.checkpoint_steps, ceil(Int, sqrt(nt * nstate / 2nvel))), 1, nt)
    if kw[:verbose]
        gb(n) = n * sizeof(FT) / 2^30
        @printf("  misfit gradient: checkpoints every %d steps, %.3g GB on the host, %.3g GB on the device for the segments\n",
                K, gb(cld(nt, K) * nstate), gb((2K + 1) * nvel))
    end
    ckpt = Dict{Int,Any}()
    for it in 1:nt
        (it - 1) % K == 0 && (ckpt[it] = map(Array, state))
        ssbp_steps!(P, it:it)
    end
    KernelAbstractions.synchronize(backend)
    traces = ssbp_seismograms(P, nothing).v
    J, adj = d.misfit(traces, d.observed.v, d.observed.t)
    isfinite(J) || error("misfit_gradient: the misfit is not finite (an unstable time step for this model?)")
    # Scales (powers of two, exact): the adjoint runs with the residuals × sR and takes the forward field × sF, both of a
    # largest value near 1, and the host divides the results by them. The gradient is a sum of products of both fields
    # with the coefficients, e.g. ~1e-29 per node in SI with a teleseismic wave of the default amplitude (1e-6 m): most
    # terms would be Float32 subnormals, which GPUs flush to zero
    vmax = max(maximum(abs, traces; init=0.0), maximum(V -> Float64(maximum(abs, V)), vel),
               maximum(c -> maximum(h -> Float64(maximum(abs, h[c])), values(ckpt)), 1:nV))
    sR, sF = ss_pow2(maximum(abs, adj; init=0.0)), ss_pow2(vmax)
    sFT = FT(sF)
    Rres = O.dev(FT.(adj .* sR))
    # 2. the adjoint fields and the operators: r(σ) = -𝔅ᵀ W σ (the momentum kernels with unit masses on scratch fields),
    # the strains 𝔅 v, W and 1/W of the stresses, 1/M, P and Q of the impedance, the sponge factors
    name(X) = only(k for k in keys(F) if getfield(F, k) === X)              # (the names of the fields, in their order)
    vn, sn = map(name, vel), map(name, str)
    qn = Tuple(k for k in keys(F) if startswith(string(k), "Q") || (O.N == 3 && k in (:Gx, :Gy, :Gz)))    # (3D: also ∂η v)
    Fs = merge(F, NamedTuple{(vn..., sn..., qn...)}(map(z, (vel..., str..., map(k -> getfield(F, k), qn)...))))
    rv = map(k -> getfield(Fs, k), vn)                                        # (the output of r)
    mk = Tuple(k for k in keys(O.G.Gm) if startswith(string(k), "iM"))
    Gu = merge(O.G, (; Gm=merge(O.G.Gm, NamedTuple{mk}(map(k -> fill!(similar(getfield(O.G.Gm, k)), 1), mk)))))
    function rop!(out, S)
        foreach(V -> fill!(V, 0), rv)
        A.momentum_on!(backend, merge(Fs, NamedTuple{sn}(S)), Gu, one(FT), false, O.nd, nothing)
        foreach(copyto!, out, rv)
    end
    strains!(E, V) = A.strains!(E, merge(Fs, NamedTuple{vn}(V)))
    Wd, iWd, iMd = map(X -> O.loc(1 ./ X), O.iW), map(O.loc, O.iW), map(O.loc, O.iM)
    Pf, Qf = map(a -> (b = a .* (dtT / 2); (1 .- b) ./ (1 .+ b)), A.afull), map(a -> 1 ./ (1 .+ a .* (dtT / 2)), A.afull)
    # (in the kernels: the factors per kind of point, `ksponge`; P-SV: the cells (σxx, σzz) and the vertices (σxz))
    sp2(s) = s[1] .* reshape(s[2], 1, :)
    gv, gs = P.spm !== nothing ? (map(sp2, P.spm), (sp2(P.sps[1]), sp2(P.sps[1]), sp2(P.sps[2]))) :
             P.sponge !== nothing ? P.sponge : (nothing, nothing)
    λ, η = map(z, vel), map(z, str)
    E, H1, Y = map(z, str), map(z, str), map(z, str)
    att = vc !== nothing
    H2 = att ? map(z, str) : nothing
    Rb = att ? map(k -> z(getfield(F, k)), A.rn) : nothing
    Qm = att ? map(z, str) : nothing
    rY, w = map(z, vel), map(z, vel)
    gM, ga = map(z, vel), map(z, vel)
    L = d.illumination ? map(z, vel) : nothing
    # (per step of a segment v before it and r(σ); v after the step is v before the next one, or `vlast`)
    store = [(; vold=map(z, vel), rs=map(z, vel)) for _ in 1:K]
    vlast = map(z, vel)
    # the sources: unit tables (amplitude 1/M or 1/W × weight; every point with a weight), their components
    (; forces, moments, source_table, device_table, amp_f, amp_m) = P.srcs
    unitF(dd) = source_table(forces, O.velk, (s, q, L) -> O.iM[q][L]; d=dd)
    unitM(dd) = source_table(moments, O.strk, (s, q, L) -> O.iW[q][L]; d=dd)
    # (with the entries of the sources shifted by ± SS_DLOC along each axis, of amplitude 0 here: a source on a node has
    # neighbours whose weights start to grow when it moves, the location gradients. A shift that leaves the model, e.g. up
    # from a source on the free surface, is not made: one-sided differences there)
    inside = P.srcs.inside
    shift(list, a, s) = n -> (d = ntuple(b -> b == a ? s * SS_DLOC : 0.0, 3); src = list[n];
                              inside((; x=src.x + d[1], y=src.y + d[2], z=src.z + d[3])) ? d : (0.0, 0.0, 0.0))
    axs = O.N == 3 ? (1, 2, 3) : (1, 3)
    tF = ss_union_table(unitF((0.0, 0.0, 0.0)), [unitF(shift(forces, a, s)) for a in axs for s in (1, -1)])
    tM = ss_union_table(unitM((0.0, 0.0, 0.0)), [unitM(shift(moments, a, s)) for a in axs for s in (1, -1)])
    cF = [forces[tF.n[m]].F[O.fcol[tF.q[m]]] for m in eachindex(tF.n)]
    cM = [moments[tM.n[m]].M0 * ss_mcomp(moments[tM.n[m]].M, O.mcol[tM.q[m]]) for m in eachindex(tM.n)]
    nF, nM = length(forces), length(moments)
    gmF, gmM = zeros(nF, nt), zeros(nM, nt)
    collect_gm(gm) = (outs, steps, _) -> (gm[:, steps] .+= view(outs[1], :, 1:length(steps)))
    Wfb = source_window(amp_f, nF, nt, O.dev, FT, backend; outputs=((nF,),), reduce=collect_gm(gmF))
    Wmb = source_window(amp_m, nM, nt, O.dev, FT, backend; outputs=((nM,),), reduce=collect_gm(gmM))
    UF, UM = merge(device_table(tF), (; s=Wfb.s)), merge(device_table(tM), (; s=Wmb.s))
    CF, CM = O.dev(FT.(cF)), O.dev(FT.(cM))
    SF, SM = KernelAbstractions.zeros(backend, FT, length(cF)), KernelAbstractions.zeros(backend, FT, length(cM))
    c1, c2, d1, d2 = att ? vc : (nothing, nothing, nothing, nothing)
    # the source terms of a teleseismic wave: their dependence on the coefficients along the box boundary
    tf = P.TS === nothing ? nothing : O.N == 3 ? ss_tfs3_adjoint(P.TS, vn, sn, O, sFT) : ss_tfs_adjoint(P.TS, vel, str, vn, O, A, Wd, sn, sFT)
    # 3. backwards, segment by segment
    Pq = merge(P, (; verbose=false))                    # (the recomputed steps: no progress lines)
    for s0 in sort!(collect(keys(ckpt)); rev=true)
        s1 = min(s0 + K - 1, nt)
        foreach(copyto!, state, ckpt[s0])
        for it in s0:s1
            q = store[it-s0+1]
            foreach((o, v) -> (o .= sFT .* v), q.vold, vel)
            rop!(q.rs, str)
            foreach(r -> (r .*= sFT), q.rs)
            ssbp_steps!(Pq, it:it)
        end
        foreach((o, v) -> (o .= sFT .* v), vlast, vel)
        for it in s1:-1:s0
            n = it - 1
            itw = n % record_every == 0 ? n ÷ record_every + 1 : 0
            q = store[it-s0+1]
            vnew = it == s1 ? vlast : store[it-s0+2].vold
            # moment tensors (after the sponge), the sponge, the memory variables
            UM.m > 0 && run_once!(backend, ssbp_source_sens!, (SM, Wmb.out[1], η, UM, CM, window_step!(Wmb, it), one(FT), -dtT))
            gs === nothing || foreach((X, g) -> (X .*= g), η, gs)
            if att
                for c in 1:nS
                    Qc, R = Qm[c], Rb[c]
                    fill!(Qc, 0)
                    for m in 1:NM
                        Rm = selectdim(R, 1, m)
                        @. Rm = c1[m] * Rm + dtT * d1[m] * η[c]
                        @. Qc += c2[m] * Rm
                    end
                    @. H2[c] = (1 + d2) * η[c] - Qc
                end
            end
            # the stress update: the gradient of the stiffness, λ -= dt r(𝒞(W⁻¹ η))
            strains!(E, vnew)
            L === nothing || foreach((l, v) -> (l .+= v .^ 2), L, vnew)
            A.grad!(η, H2, E, dtT)
            tf === nothing || ss_tfs_stress_adjoint!(A, tf, η, H1, E, strains!, backend, P.tbeg + (n + 0.5) * P.dt, dtT)
            foreach((h, e, iw) -> (h .= e .* iw), H1, η, iWd)
            att && foreach((h, iw) -> (h .*= iw), H2, iWd)
            A.cst!(Y, H1, H2)
            rop!(rY, Y)
            foreach((l, r) -> (l .-= dtT .* r), λ, rY)
            itw > 0 && nst > 0 && run_once!(backend, ssbp_residual!, (λ, P.St, Rres, itw, FT(0.5)))
            # forces, the sponge, the momentum update
            UF.m > 0 && run_once!(backend, ssbp_source_sens!, (SF, Wfb.out[1], λ, UF, CF, window_step!(Wfb, it), dtT, dtT))
            tf === nothing || ss_tfs_momentum_adjoint!(gM, λ, tf, iMd, strains!, backend, P.tbeg + n * P.dt, dtT)
            gv === nothing || foreach((X, g) -> (X .*= g), λ, gv)
            for c in 1:nV
                l, P_, Q_, iM = λ[c], Pf[c], Qf[c], iMd[c]
                vo, rs = q.vold[c], q.rs[c]
                @. gM[c] += dtT * Q_ * l * rs
                @. ga[c] -= dtT / 2 * Q_ * l * (vo + P_ * vo + Q_ * dtT * iM * rs)
                @. w[c] = dtT * Q_ * iM * l
                @. l = P_ * l
            end
            strains!(E, w)
            foreach((h, e, W) -> (h .-= W .* e), η, E, Wd)
            itw > 0 && nst > 0 && run_once!(backend, ssbp_residual!, (λ, P.St, Rres, itw, FT(0.5)))
        end
    end
    KernelAbstractions.synchronize(backend)
    flush!(Wfb); flush!(Wmb)
    # 4. the gradient with respect to the stored coefficients (host), the forces' 1/M, then the model
    host(X) = X === nothing ? nothing : X isa Tuple ? map(host, X) : Float64.(Array(X)) ./ (sR * sF)
    gh = merge(map(host, A.g), (; iM=map(host, gM), a=map(host, ga)))
    AF, AM = Float64.(Array(SF)) ./ sR, Float64.(Array(SM)) ./ sR
    gmF ./= sR; gmM ./= sR
    for m in eachindex(tF.n)
        q, Lm = tF.q[m], tF.L[m]
        gh.iM[q][Lm] += AF[m] * tF.a[m] / O.iM[q][Lm] * cF[m]
    end
    grad = ss_model_gradient(O, A.coefficients(O, gh), model, kw[:density_unit], L === nothing ? nothing : map(l -> Float64.(Array(l)) ./ sF^2, L))
    return J, grad, ss_source_gradients(P, O, AF, AM, gmF, gmM, tF, tM, cF, cM, unitF, unitM, shift)
end

# The source terms of a teleseismic wave (curvilinear_staggered_teleseismic.jl) are the solver's updates of the incoming field
# on strips around the box, added to the fields: s_v = dt M⁻¹ r(σ_inc) after the momentum update (r with unit masses: the
# geometry only), s_σ = dt 𝒞_Y(e_inc) after the stress update (the strips are elastic). They do not depend on the state, so
# the adjoint recursion is unchanged; they add the terms of their coefficients along the box boundary: ⟨λ, s_v⟩ / M⁻¹ to the
# gradient of 1/M and dt ∂/∂m ⟨η, 𝒞_Y(m; e_inc)⟩ to that of the stiffness (both passes, as the forward run: the incoming field
# outside the box for the unknowns inside, the field inside for those outside, subtracted). The tables of the incoming field
# (from the layered background of the column at the outer edge of the left strip) are constants, as in Born modelling.
# SH: at the σxy points of interface rows the incoming stress is that of the upper layer times C̄66 / C66 (the coefficient of
# the scheme there, `teleseismic_ssbp`): s_v depends on C̄66 too, -dt ⟨W 𝔅 M⁻¹ λ, σ_inc / C̄66⟩ to its gradient.

"""
The adjoint of the TF/SF source terms (2D; `TS`: `teleseismic_ssbp`): per velocity and stress array (`vel`, `str`) the masks
of its points that take the terms of the pass with the incoming field outside the box (1: inside) and of the other pass (-1:
outside), the velocities of the scratch fields of both passes (`vn`, `sn`: the names of the fields). SH, `c`: the points
whose incoming σxy scales with C̄66 (a mask), C̄66 and its gradient in `A.g`, W of σxy (`Wd`), scratch fields.
"""
function ss_tfs_adjoint(TS, vel, str, vn, O, A, Wd, sn, sF)
    loc = O.loc
    masks(fields, adds) = map(fields) do X
        M0, M1 = zeros(size(X)), zeros(size(X))
        for g in adds, B in g[1]
            B === X || continue
            i, k, χ = Array(g[4].i), Array(g[4].k), Array(g[4].χ)
            for n in eachindex(i)
                χ[n] == 1 ? (M0[i[n], k[n]] = 1) : (M1[i[n], k[n]] = -1)
            end
        end
        return (loc(M0), loc(M1))
    end
    F0, F1 = TS.sets.Fs
    c = if TS.c66at === nothing
        nothing
    else
        tti = O.G.Gt !== nothing
        c66 = tti ? O.G.Gp.Cxy : O.G.Gs.m66
        mask = zeros(size(c66))
        foreach(I -> mask[I] = 1, TS.c66at)
        ixy = findfirst(==(:Sxy), sn)
        (; mask=loc(mask), c66, g=tti ? A.g.Cxy : A.g.m66, W=Wd[ixy], ixy, s=(F0.Sxy, F1.Sxy), w=map(similar, vel), E=map(similar, str))
    end
    return (; TS, mv=masks(vel, TS.momentum.add), ms=masks(str, TS.stress.add), v0=map(k -> getfield(F0, k), vn),
            v1=map(k -> getfield(F1, k), vn), c, sF)
end
"""
The gradient of the stiffness from the TF/SF terms of the stress update at the time `t`: dt ∂/∂m ⟨η, 𝒞_Y(m; e)⟩ per pass, e
the strains of its incoming velocities, η masked to its points (`H`, `E`: scratch).
"""
function ss_tfs_stress_adjoint!(A, tf, η, H, E, strains!::S, backend, t, dtT) where {S}
    (; TS) = tf
    foreach_item!(backend, tfs_fill!, (TS.stress.fill, tf_steps(t / TS.dτ, typeof(dtT))), TS.stress.nfill)
    ss_tfs_stress_pass!(A, η, H, E, strains!, tf.v0, map(first, tf.ms), dtT, tf.sF)
    ss_tfs_stress_pass!(A, η, H, E, strains!, tf.v1, map(last, tf.ms), dtT, tf.sF)
    foreach_item!(backend, tfs_add!, ((), TS.stress.reset), TS.stress.nfill)
    return nothing
end
function ss_tfs_stress_adjoint!(A, tf::NamedTuple{(:TS, :d3, :cv, :cs, :v0, :v1, :sF)}, η, H, E, strains!::S, backend, t, dtT) where {S}
    (; TS) = tf
    tfs_launch!(backend, tfs3_fill!, (TS.stress.fill, tf_steps(t / TS.dτ, typeof(dtT))), TS.fillreg)
    ss_tfs3_stress_pass!(A, η, H, E, strains!, tf.v0, tf.cs, Int8(1), dtT, tf.sF)
    ss_tfs3_stress_pass!(A, η, H, E, strains!, tf.v1, tf.cs, Int8(2), dtT, tf.sF)
    tfs_launch!(backend, tfs3_add!, ((), TS.stress.src), TS.addreg)
    return nothing
end
"One pass of the 3D `ss_tfs_stress_adjoint!`: η where the code `C` is `c` (1: added, 2: subtracted); the strains × `sF`."
function ss_tfs3_stress_pass!(A, η, H, E, strains!::S, V, C, c, dtT, sF) where {S}
    strains!(E, V)
    foreach(e -> (e .*= sF), E)
    foreach((h, e, m) -> (@. h = ifelse(m == c, ifelse(c == 1, e, -e), zero(e)); nothing), H, η, C)
    A.grad!(H, nothing, E, dtT)
    return nothing
end
"""
The adjoint of the TF/SF source terms in 3D (`TS`: `teleseismic_ssbp3` with `scratch = :full`, one window of the whole grid
per pass): per velocity and stress array (`vn`, `sn`: names) a code of its points, 1 where the terms of the pass with the
incoming field outside the box are added (inside it), 2 where those of the other pass are subtracted (outside), 0 elsewhere
(from the regions and the box of each kind of unknown, as `tfs3_add!`); the velocities and stresses of both passes.
"""
function ss_tfs3_adjoint(TS, vn, sn, O, sF)
    Rs = TS.addreg[1][3][3]
    kind = (; Vx=:vx, Vy=:vy, Vz=:vz, Sxx=:c, Syy=:c, Szz=:c, Syz=:x, Sxz=:y, Sxy=:z)
    function codes(k)
        box, A = TS.P[kind[k]].box, getfield(TS.F, k)
        C = zeros(Int8, size(A))
        for I in CartesianIndices(C)
            i, j, l = Tuple(I)
            any(r -> all(r[1] .<= (i, j, l) .<= r[2]), Rs) || continue
            χ = (box[1] <= i <= box[2]) & (box[3] <= j <= box[4]) & (l >= box[5])
            C[I] = χ ? 1 : 2
        end
        return O.dev(C)
    end
    L = TS.info.nodes_windows ÷ 2                      # (`scratch = :full`: one window per pass, the second L further)
    pass(W, s) = tfw_at(W, (W.lo, W.ext, W.off + Int32(s * L)))
    v(s) = map(k -> pass(getfield(TS.Fi, k), s), vn)
    return (; TS, d3=true, cv=map(codes, vn), cs=map(codes, sn), v0=v(0), v1=v(1), sF)
end
"One pass of `ss_tfs_stress_adjoint!`: the strains of its velocities `V` (× `sF`), η masked (`M`), the stiffness gradient."
function ss_tfs_stress_pass!(A, η, H, E, strains!::S, V, M, dtT, sF) where {S}
    strains!(E, V)
    foreach(e -> (e .*= sF), E)
    foreach((h, e, m) -> (h .= e .* m; nothing), H, η, M)
    A.grad!(H, nothing, E, dtT)
    return nothing
end
"""
The gradient of 1/M from the TF/SF terms of the momentum update at the time `t`: λ s_v / M⁻¹ (the terms of both passes from
the scratch fields, masked to their points); SH: that of C̄66 where the incoming σxy scales with it (`ss_tfs_adjoint`); then
the scratch fields reset.
"""
function ss_tfs_momentum_adjoint!(gM, λ, tf, iM, strains!::S, backend, t, dtT) where {S}
    (; TS) = tf
    foreach_item!(backend, tfs_fill!, (TS.momentum.fill, tf_steps(t / TS.dτ, typeof(dtT))), TS.momentum.nfill)
    TS.mom_on!(backend, TS.Fi, TS.G, dtT, false, TS.nd, TS.sets)
    sF = tf.sF
    foreach((g, l, a, b, m, im) -> (@. g += l * (m[1] * (sF * a) + m[2] * (sF * b)) / im; nothing), gM, λ, tf.v0, tf.v1, tf.mv, iM)
    if tf.c !== nothing
        ss_tfs_c66_adjoint!(tf.c, λ, map(first, tf.mv), iM, tf.c.s[1], strains!, dtT, sF)
        ss_tfs_c66_adjoint!(tf.c, λ, map(last, tf.mv), iM, tf.c.s[2], strains!, dtT, sF)
    end
    foreach_item!(backend, tfs_add!, ((), (map(Base.tail, TS.momentum.add)..., TS.momentum.reset...)), TS.momentum.nadd)
    return nothing
end
function ss_tfs_momentum_adjoint!(gM, λ, tf::NamedTuple{(:TS, :d3, :cv, :cs, :v0, :v1, :sF)}, iM, strains!::S, backend, t, dtT) where {S}
    (; TS) = tf
    tfs_launch!(backend, tfs3_fill!, (TS.momentum.fill, tf_steps(t / TS.dτ, typeof(dtT))), TS.fillreg)
    ssbp3_momentum_on!(backend, TS.Fi, TS.G, dtT, false, TS.nd, TS.sets)
    ssbp_launch!(backend, ss_tfs3_gradm!, (gM, λ, tf.v0, tf.v1, tf.cv, iM, tf.sF), TS.nd, nothing, false)
    tfs_launch!(backend, tfs3_add!, ((), (TS.momentum.src..., map(g -> g[2][1], TS.momentum.add)...)), TS.addreg)
    return nothing
end
"3D: λ s_v / M⁻¹ into the gradient of 1/M at the node `(i, j, k)` (the velocities of both passes where their code says, × `sF`)."
Base.@propagate_inbounds function ss_tfs3_gradm!(gM, λ, v0, v1, C, iM, sF, i, j, k)
    map(gM, λ, v0, v1, C, iM) do g, l, a, b, c, im
        (i <= size(g, 1) && j <= size(g, 2) && k <= size(g, 3)) || return nothing
        @inbounds m = c[i, j, k]
        @inbounds m == 0 || (g[i, j, k] += l[i, j, k] * (sF * ifelse(m == 1, a[i, j, k], -b[i, j, k])) / im[i, j, k])
        return nothing
    end
    return nothing
end
"""
SH, one pass: -dt ⟨W 𝔅 M⁻¹ λ, σ_inc / C̄66⟩ (λ masked to the points of the pass, `M`; `S`: its incoming σxy) into the gradient
of C̄66 at the points of `c.mask`.
"""
function ss_tfs_c66_adjoint!(c, λ, M, iM, S, strains!::F, dtT, sF) where {F}
    (; mask, c66, g, W, ixy, w, E) = c
    foreach((w, l, m, im) -> (@. w = l * m * im; nothing), w, λ, M, iM)
    strains!(E, w)
    Exy = E[ixy]
    @. g -= dtT * W * Exy * (sF * S) * mask / c66
    return nothing
end

"""
The gradient with respect to the model fields from that with respect to the node fields `gn` (ρ, vp, vs, Qp, Qs, ε, δ, γ, θ
and in 3D φ, in SI and rad): the units of the model (per kg/m³ or g/cm³, per km/s, per degree), the fields the model has (as
`misfit_gradient` of the collocated solver), and the illumination `L` (Σ v² per velocity array, at the nodes).
"""
function ss_model_gradient(O, gn, model, density_unit, L)
    u = ss_units(density_unit)
    shape(X) = reshape(X, size(model.z.val))
    f = (; rho=gn[1] .* u[1], vp=gn[2] .* u[2], vs=gn[3] .* u[3], epsilon=gn[6], delta=gn[7], gamma=gn[8], tilt=gn[9] .* u[9],
         azimuth=O.N == 3 ? gn[10] .* u[10] : nothing, Qp=gn[4], Qs=gn[5])
    aniso = has_anisotropy(model)
    tilt = haskey(model.fields, :tilt) ? (O.N == 3 ? (:tilt, :azimuth) : (:tilt,)) : ()       # (3D: also the azimuth, as the collocated solver)
    names = haskey(O.F, :P) ? (:rho, :vp) : (:rho, :vp, :vs, (aniso ? (:epsilon, :delta, :gamma) : ())..., tilt..., :Qp, :Qs)   # (acoustic: ρ, vp)
    fields = NamedTuple{names}(map(k -> shape(getfield(f, k)), names))
    if L !== nothing
        nodes = zeros(size(O.Zm))
        for (l, t) in zip(L, O.velk)
            lh = Array(l)
            for I in CartesianIndices(nodes)
                nodes[I] += max((O.N == 3 ? ss_node3 : ss_node2)(lh, t, Tuple(I)), 0.0)    # (Σv² ≥ 0: not the extrapolation at the ends)
            end
        end
        fields = merge(fields, (; illumination=shape(nodes)))
    end
    return CartData(model.x.val, model.y.val, model.z.val, fields)
end

"""
The transposes of the means of the node moduli of either side (`D`, `U`: gradients with respect to them, updated) taken
by the coefficients of the 2D operators: in the cells (i, c) of the 4 corners, `cellv`; at the points (v, c) of the nodes
above and below, `xptv`; at the points (c, v) of the 2 nodes and both sides, `zptv`.
"""
function ss_cellT!(D, U, G)
    for c in axes(G, 2), i in axes(G, 1)
        v = G[i, c] / 4
        U[i, c] += v; U[i+1, c] += v; D[i, c+1] += v; D[i+1, c+1] += v
    end
end
function ss_vcT!(D, U, G)
    for c in axes(G, 2), i in axes(G, 1)
        U[i, c] += G[i, c] / 2; D[i, c+1] += G[i, c] / 2
    end
end
function ss_cvT!(D, U, G)
    for k in axes(G, 2), c in axes(G, 1)
        v = G[c, k] / 4
        D[c, k] += v; D[c+1, k] += v; U[c, k] += v; U[c+1, k] += v
    end
end

"""
The transpose of the coefficients of `ssbp_operators` (2D P-SV) with respect to the node fields: from the gradient `g` with
respect to the stored coefficients (host arrays: the cell moduli, C55 and τs of the vertices or, with TTI, the rotated moduli
and C̄55; 1/M and the impedance per velocity array) to that with respect to (ρ, vp, vs, Qp, Qs, ε, δ, γ, θ) at the nodes.
The averages scatter their weights, the harmonic means and `moduli` their partial derivatives (by tangents), as the Born
simulation differentiates them forwards.
"""
function ssbp_coefficients_adjoint(O, g)
    (; S2, Wx, Wz, absorber) = O.host
    (; nx, nz, dn, up, cellv, xptv, zptv, Jc, Wv, adj, part, gx, Zm, rows, below, nodes, moduli, tti) = S2
    gD, gU = [zeros(nx, nz) for _ in 1:12], [zeros(nx, nz) for _ in 1:12]
    cellT!(q, G) = ss_cellT!(gD[q], gU[q], G)
    xT!(q, G) = ss_vcT!(gD[q], gU[q], G)
    zT!(q, G) = ss_cvT!(gD[q], gU[q], G)
    # 1/M = 1/(ρ̄ W), the impedance terms
    ρx, ρz = xptv(1), zptv(1)
    xT!(1, -g.iM[1] ./ (ρx .^ 2 .* Wx))
    zT!(1, -g.iM[2] ./ (ρz .^ 2 .* Wz))
    if absorber !== :none
        gS = (; vhx=zeros(nx, nz - 1), vsx=zeros(nx, nz - 1), vpz=zeros(nx - 1, nz), vsz=zeros(nx - 1, nz))
        gA = (; ax=g.a[1], az=g.a[2])
        ss_impedance2d((a, v, I, f) -> (getfield(gS, v)[I...] += f(1.0) * getfield(gA, a)[I...]; nothing), part, gx, Zm, Wx, Wz)
        xT!(11, gS.vhx); xT!(3, gS.vsx); zT!(2, gS.vpz); zT!(3, gS.vsz)
    end
    # the cell moduli (4 wx, 5 wz, 6 s13, 7 C55, 9 τp, 10 τs, 12 θ), C55 and τs of the vertices
    gc = Dict(q => zeros(nx - 1, nz - 1) for q in (4, 5, 6, 7, 9, 10, 12))
    gc[4] .+= g.wx; gc[5] .+= g.wz; gc[6] .+= g.s13
    g.tp === nothing || (gc[9] .+= g.tp; gc[10] .+= g.ts)
    wxa(i, c) = 1 <= c <= nz - 1 ? Wx[i, c] : 0.0
    μd, μu = dn(7), up(7)
    muv = [ss_hmean(μd[i, k], μu[i, k], wxa(i, k - 1), wxa(i, k)) for i in 1:nx, k in 1:nz]
    tsv = (dn(10) .+ up(10)) ./ 2
    gmuv, gtsv = zeros(nx, nz), zeros(nx, nz)
    if tti
        gc[7] .+= g.mu; gc[12] .+= g.tilt
        θc, wxc, wzc, s13c, mu55c, tpc, tsc = cellv(12), cellv(4), cellv(5), cellv(6), cellv(7), cellv(9), cellv(10)
        K(I, x...) = (r = ss_tti2(sincos(x[1])..., x[2], x[3], x[4], x[5], 0.0, 0.0, 1.0); (r[1][3], r[2][3]))
        Kps = [K(I, θc[I], wxc[I], wzc[I], s13c[I], mu55c[I]) for I in CartesianIndices(θc)]
        coupled = [any(x -> !iszero(x), (P[1], P[2], S[1], S[2])) for (P, S) in
                   (ss_tti2(sincos(θc[I])..., wxc[I], wzc[I], s13c[I], mu55c[I], 0.0, 0.0, 1.0) for I in CartesianIndices(θc))]
        gKp, gKs = copy(g.Kp), copy(g.Ks)
        C55t = g.C55t === nothing ? zeros(nx, nz) : g.C55t
        for k in 1:nz, i in 1:nx
            if !any(coupled[a, b] for (a, b) in adj(i, k))          # (the VTI form)
                gmuv[i, k] += g.C55[i, k] + C55t[i, k] * tsv[i, k]
                gtsv[i, k] += C55t[i, k] * muv[i, k]
            else
                for (a, b) in adj(i, k)
                    w = Jc[a, b] / 4 / Wv[i, k]
                    gKp[a, b] += w * (g.C55[i, k] + tpc[a, b] * C55t[i, k])
                    gKs[a, b] += w * (g.C55[i, k] + tsc[a, b] * C55t[i, k])
                    gc[9][a, b] += w * Kps[a, b][1] * C55t[i, k]
                    gc[10][a, b] += w * Kps[a, b][2] * C55t[i, k]
                end
            end
        end
        for I in CartesianIndices(θc)
            x = (θc[I], wxc[I], wzc[I], s13c[I], mu55c[I])
            for (j, q) in enumerate((12, 4, 5, 6, 7))
                t = K(I, ntuple(r -> r == j ? Tan(x[r], 1.0) : x[r], 5)...)
                gc[q][I] += gKp[I] * ss_tangent(t[1]) + gKs[I] * ss_tangent(t[2])
            end
        end
    else
        gmuv .+= g.muv
        g.tsv === nothing || (gtsv .+= g.tsv)
    end
    for k in 1:nz, i in 1:nx
        pa, pb = ss_hmean_partials(μd[i, k], μu[i, k], wxa(i, k - 1), wxa(i, k))
        gD[7][i, k] += gmuv[i, k] * pa; gU[7][i, k] += gmuv[i, k] * pb
        gD[10][i, k] += gtsv[i, k] / 2; gU[10][i, k] += gtsv[i, k] / 2
    end
    foreach(q -> cellT!(q, gc[q]), keys(gc))
    return ss_nodes_adjoint(gD, gU, nodes, moduli, rows, below)
end

"""
The transpose of the coefficients of the acoustic operators (2D and 3D): from the gradient `g` with respect to K = wz² of the
cells, 1/M and the impedance to that with respect to the node fields, as the P-SV and 3D methods with zero shear terms.
"""
function ssac_coefficients_adjoint(O, g)
    Z = zero(g.K)
    if O.N == 3
        e(t) = zeros(O.host.dims(t))
        return ssbp3_coefficients_adjoint(O, (; wx=Z, wz=2 .* O.host.mat(5, (true, true, true)) .* g.K, s13=Z, mu66=Z, tp=nothing,
                                              ts=nothing, mux=e((true, false, false)), muy=e((false, true, false)), muz=e((false, false, true)),
                                              tsx=nothing, iM=g.iM, a=g.a))
    end
    return ssbp_coefficients_adjoint(O, (; wx=Z, wz=2 .* O.host.S2.cellv(5) .* g.K, s13=Z, tp=nothing, ts=nothing, muv=zeros(O.nx, O.nz),
                                         tsv=nothing, iM=g.iM, a=g.a))
end

"""
The transpose of the coefficients of `ssbp_sh_operators` (2D SH), as `ssbp_coefficients_adjoint`: from the gradient `g`
with respect to C44, C66 and τs of the stress points or, with TTI, the cell moduli and C̄, C̄τ of the stress points; 1/M and
the impedance, to that with respect to the node fields.
"""
function sssh_coefficients_adjoint(O, g)
    (; S2, Wxy, Wyz, absorber) = O.host
    (; nx, nz, dn, up, cellv, Jc, Wv, part, gx, Zm, rows, below, nodes, moduli, tti) = S2
    gD, gU = [zeros(nx, nz) for _ in 1:12], [zeros(nx, nz) for _ in 1:12]
    nodeT!(q, G) = (gD[q] .+= G ./ 2; gU[q] .+= G ./ 2)
    node(q) = (dn(q) .+ up(q)) ./ 2
    # 1/M = 1/(ρ W), the impedance terms (the sides with vh = vs √(C66/C44), the bottom with vs)
    nodeT!(1, -g.iM[1] ./ (node(1) .^ 2 .* Wv))
    if absorber !== :none
        gS = (; vh=zeros(nx, nz), vs=zeros(nx, nz))
        ss_impedance_sh((a, v, I, f) -> (getfield(gS, v)[I...] += f(1.0) * g.a[1][I...]; nothing), part, gx, Zm, Wv)
        vhf(a, b, c) = a * sqrt(b / max(c, eps()))
        n3, n8, n7 = node(3), node(8), node(7)
        for (j, q) in enumerate((3, 8, 7))
            m = (n3, n8, n7)
            nodeT!(q, gS.vh .* [ss_tangent(vhf(ntuple(r -> r == j ? Tan(m[r][I], 1.0) : m[r][I], 3)...)) for I in CartesianIndices(n3)])
        end
        nodeT!(3, gS.vs)
    end
    # C66 (harmonic at the interface rows) and τs of the (c, v) points, C44 and τs of the (v, c) points
    jc(i, c) = 1 <= c <= nz - 1 ? Jc[i, c] : 0.0
    D8, U8, D10, U10 = dn(8), up(8), dn(10), up(10)
    hx(i, k) = ((D8[i, k] + D8[i+1, k]) / 2, (U8[i, k] + U8[i+1, k]) / 2, jc(i, k - 1), jc(i, k))
    m66 = [ss_hmean(hx(i, k)...) for i in 1:nx-1, k in 1:nz]
    m44 = [(up(7)[i, c] + dn(7)[i, c+1]) / 2 for i in 1:nx, c in 1:nz-1]
    tsxy = [(D10[i, k] + D10[i+1, k] + U10[i, k] + U10[i+1, k]) / 4 for i in 1:nx-1, k in 1:nz]
    tsyz = [(up(10)[i, c] + dn(10)[i, c+1]) / 2 for i in 1:nx, c in 1:nz-1]
    g66, g44, gtxy, gtyz = zeros(nx - 1, nz), zeros(nx, nz - 1), zeros(nx - 1, nz), zeros(nx, nz - 1)
    if tti
        θc, m6c, m4c, tsc = cellv(12), cellv(8), cellv(7), cellv(10)
        J2 = Jc ./ 2
        coupled = @. sin(θc) * cos(θc) * (m4c - m6c) != 0
        Kxy = @. cos(θc)^2 * m6c + sin(θc)^2 * m4c
        Kyz = @. sin(θc)^2 * m6c + cos(θc)^2 * m4c
        gKxy, gKyz, gtc = zeros(nx - 1, nz - 1), zeros(nx - 1, nz - 1), copy(g.ts === nothing ? zeros(nx - 1, nz - 1) : g.ts)
        Cxyt = g.Cxyt === nothing ? zeros(nx - 1, nz) : g.Cxyt
        Cyzt = g.Cyzt === nothing ? zeros(nx, nz - 1) : g.Cyzt
        for k in 1:nz, i in 1:nx-1                                    # σxy: cells (i, k-1:k)
            cs = max(k - 1, 1):min(k, nz - 1)
            if !any(coupled[i, b] for b in cs)                        # (the VTI form)
                g66[i, k] += g.Cxy[i, k] + Cxyt[i, k] * tsxy[i, k]
                gtxy[i, k] += Cxyt[i, k] * m66[i, k]
            else
                for b in cs
                    w = J2[i, b] / Wxy[i, k]
                    gKxy[i, b] += w * (g.Cxy[i, k] + tsc[i, b] * Cxyt[i, k])
                    gtc[i, b] += w * Kxy[i, b] * Cxyt[i, k]
                end
            end
        end
        for c in 1:nz-1, i in 1:nx                                    # σyz: cells (i-1:i, c)
            cs = max(i - 1, 1):min(i, nx - 1)
            if !any(coupled[a, c] for a in cs)
                g44[i, c] += g.Cyz4[i, c] + Cyzt[i, c] * tsyz[i, c]
                gtyz[i, c] += Cyzt[i, c] * m44[i, c]
            else
                for a in cs
                    w = J2[a, c] / Wyz[i, c]
                    gKyz[a, c] += w * (g.Cyz4[i, c] + tsc[a, c] * Cyzt[i, c])
                    gtc[a, c] += w * Kyz[a, c] * Cyzt[i, c]
                end
            end
        end
        sn2, cs2, sc2 = sin.(θc) .^ 2, cos.(θc) .^ 2, 2 .* sin.(θc) .* cos.(θc)
        ss_cellT!(gD[8], gU[8], g.m66 .+ cs2 .* gKxy .+ sn2 .* gKyz)
        ss_cellT!(gD[7], gU[7], g.m44 .+ sn2 .* gKxy .+ cs2 .* gKyz)
        ss_cellT!(gD[12], gU[12], g.tilt .+ sc2 .* (m4c .- m6c) .* (gKxy .- gKyz))
        ss_cellT!(gD[10], gU[10], gtc)
    else
        g66 .+= g.m66; g44 .+= g.m44
        g.tsxy === nothing || (gtxy .+= g.tsxy; gtyz .+= g.tsyz)
    end
    for k in 1:nz, i in 1:nx-1
        pa, pb = ss_hmean_partials(hx(i, k)...)
        gD[8][i, k] += g66[i, k] * pa / 2; gD[8][i+1, k] += g66[i, k] * pa / 2
        gU[8][i, k] += g66[i, k] * pb / 2; gU[8][i+1, k] += g66[i, k] * pb / 2
    end
    ss_vcT!(gD[7], gU[7], g44)
    ss_cvT!(gD[10], gU[10], gtxy)
    ss_vcT!(gD[10], gU[10], gtyz)
    return ss_nodes_adjoint(gD, gU, nodes, moduli, rows, below)
end

"""
The transpose of the coefficients of `ssbp3_operators` (3D), as `ssbp_coefficients_adjoint`: from the gradient `g` with
respect to the cell moduli and the moduli of the edges (with TTI the rotated ones, C̄ and C̄τ), 1/M and the impedance per
velocity array, to that with respect to the node fields (ρ, vp, vs, Qp, Qs, ε, δ, γ, θ, φ).
"""
function ssbp3_coefficients_adjoint(O, g)
    (; absorber, DN, UP, mat, dual, Jc, WVx, WVy, WVz, sz, rows, below, nodes, moduli, part, gx, gy, Zm, rng, dims) = O.host
    nx, ny, nz = sz
    gD, gU = [zeros(sz) for _ in 1:14], [zeros(sz) for _ in 1:14]
    # the transpose of `mat(q, t; w)`: the means of the adjacent nodes of either side (harmonic: their partial derivatives)
    function matT!(q, t, A; w=nothing)
        D, U = DN[q], UP[q]
        for I in CartesianIndices(A)
            G = A[I]
            iszero(G) && continue
            i, j, k = Tuple(I)
            n = length(rng(t[1], i)) * length(rng(t[2], j))
            if t[3]
                for a in rng(t[1], i), b in rng(t[2], j)
                    gU[q][a, b, k] += G / 2n; gD[q][a, b, k+1] += G / 2n
                end
            else
                pa, pb = if w === nothing
                    (0.5, 0.5)
                else
                    d = sum(D[a, b, k] for a in rng(t[1], i), b in rng(t[2], j)) / n
                    u = sum(U[a, b, k] for a in rng(t[1], i), b in rng(t[2], j)) / n
                    ss_hmean_partials(d, u, w(i, j, k)...)
                end
                for a in rng(t[1], i), b in rng(t[2], j)
                    gD[q][a, b, k] += G * pa / n; gU[q][a, b, k] += G * pb / n
                end
            end
        end
    end
    tc, tx, ty, tz = (true, true, true), (true, false, false), (false, true, false), (false, false, true)
    tvx, tvy, tvz = (false, true, true), (true, false, true), (true, true, false)
    # 1/M = 1/(ρ̄ W), the impedance terms
    for (c, t, W) in ((1, tvx, WVx), (2, tvy, WVy), (3, tvz, WVz))
        matT!(1, t, -g.iM[c] ./ (mat(1, t) .^ 2 .* W))
    end
    if absorber !== :none
        gS = (; vh_x=zeros(dims(tvx)), vsh_y=zeros(dims(tvy)), vs_z=zeros(dims(tvz)), vsh_x=zeros(dims(tvx)), vh_y=zeros(dims(tvy)),
              vs_x=zeros(dims(tvx)), vs_y=zeros(dims(tvy)), vp_z=zeros(dims(tvz)))
        gA = (; ax=g.a[1], ay=g.a[2], az=g.a[3])
        ss_impedance3d((a, v, I, f) -> (getfield(gS, v)[I...] += f(1.0) * getfield(gA, a)[I...]; nothing), part, gx, gy, Zm, WVx, WVy, WVz)
        for (q, t, v) in ((11, tvx, :vh_x), (12, tvy, :vsh_y), (3, tvz, :vs_z), (12, tvx, :vsh_x), (11, tvy, :vh_y), (3, tvx, :vs_x),
                          (3, tvy, :vs_y), (2, tvz, :vp_z))
            matT!(q, t, getfield(gS, v))
        end
    end
    # the cell moduli (4 wx, 5 wz, 6 s13, 7 C55, 8 C66, 9 τp, 10 τs, 13 θ, 14 φ), the moduli and τs of the edges
    gc = Dict(q => zeros(dims(tc)) for q in (4, 5, 6, 7, 8, 9, 10, 13, 14))
    gc[4] .+= g.wx; gc[5] .+= g.wz; gc[6] .+= g.s13; gc[8] .+= g.mu66
    g.tp === nothing || (gc[9] .+= g.tp; gc[10] .+= g.ts)
    below_above(W) = (i, j, k) -> (k > 1 ? W[i, j, k-1] : 0.0, k < nz ? W[i, j, k] : 0.0)
    ek = ((tx, 7, below_above(WVy)), (ty, 7, below_above(WVx)), (tz, 8, nothing))       # (the edges: kind, modulus, weights)
    gm, gτ = [zeros(dims(t)) for (t, _, _) in ek], [zeros(dims(t)) for (t, _, _) in ek]
    if O.tti
        gc[7] .+= g.mu; gc[13] .+= g.tilt; gc[14] .+= g.azim
        x = map(q -> mat(q, tc), (13, 14, 4, 5, 6, 7, 8))                            # (θ, φ, wx, wz, s13, C55, C66)
        tpc, tsc = mat(9, tc), mat(10, tc)
        unit(c) = ntuple(q -> q == 3 + c ? 1.0 : 0.0, 6)
        Kp, Ks = ntuple(_ -> zeros(dims(tc)), 3), ntuple(_ -> zeros(dims(tc)), 3)
        coupled = ntuple(_ -> falses(dims(tc)), 3)
        for I in CartesianIndices(Kp[1]), c in 1:3
            P, S = ss_tti3(map(X -> X[I], x)..., unit(c))
            Kp[c][I], Ks[c][I] = P[3+c], S[3+c]
            coupled[c][I] = any(q -> q != 3 + c && !(iszero(P[q]) && iszero(S[q])), 1:6)
        end
        gKp, gKs = map(copy, g.Kp), map(copy, g.Ks)
        J4 = Jc ./ 4
        gCs = ((g.C44, g.C44t), (g.C55, g.C55t), (g.C66, g.C66t))
        for (c, (t, q, w)) in enumerate(ek)
            m0, τ0 = mat(q, t; w), mat(10, t)
            gC, gCt = gCs[c][1], something(gCs[c][2], zeros(dims(t)))
            W = dual(t)
            for I in CartesianIndices(gC)
                i, j, k = Tuple(I)
                r(cc, p, n) = cc ? (p:p) : (max(p - 1, 1):min(p, n - 1))
                cs = [(a, b, l) for a in r(t[1], i, nx), b in r(t[2], j, ny), l in r(t[3], k, nz)]
                if any(a -> coupled[c][a...], cs)
                    for a in cs
                        f = J4[a...] / W[I]
                        gKp[c][a...] += f * (gC[I] + tpc[a...] * gCt[I])
                        gKs[c][a...] += f * (gC[I] + tsc[a...] * gCt[I])
                        gc[9][a...] += f * Kp[c][a...] * gCt[I]
                        gc[10][a...] += f * Ks[c][a...] * gCt[I]
                    end
                else                                                                 # (the VTI form: m0, τ0 m0)
                    gm[c][I] += gC[I] + gCt[I] * τ0[I]
                    gτ[c][I] += gCt[I] * m0[I]
                end
            end
        end
        for I in CartesianIndices(Kp[1]), c in 1:3
            xI = map(X -> X[I], x)
            for (jj, q) in enumerate((13, 14, 4, 5, 6, 7, 8))
                P, S = ss_tti3(ntuple(r -> r == jj ? Tan(xI[r], 1.0) : Tan(xI[r], 0.0), 7)..., unit(c))
                gc[q][I] += gKp[c][I] * ss_tangent(P[3+c]) + gKs[c][I] * ss_tangent(S[3+c])
            end
        end
    else
        gm[1] .+= g.mux; gm[2] .+= g.muy; gm[3] .+= g.muz
        g.tsx === nothing || (gτ[1] .+= g.tsx; gτ[2] .+= g.tsy; gτ[3] .+= g.tsz)
    end
    for (c, (t, q, w)) in enumerate(ek)
        matT!(q, t, gm[c]; w)
        matT!(10, t, gτ[c])
    end
    foreach(q -> matT!(q, tc, gc[q]), keys(gc))
    return ss_nodes_adjoint(gD, gU, nodes, moduli, rows, below)
end

"""
From the gradients `gD`, `gU` with respect to the moduli of either side of the nodes (`moduli` of the fields `nodes` taken
from the node or, at an interface row, from the next row: `rows`, `below`) to the gradient with respect to the node fields.
"""
function ss_nodes_adjoint(gD, gU, nodes, moduli, rows, below)
    nn = length(nodes)
    out = [zeros(size(nodes[1])) for _ in 1:nn]
    flat(A) = reshape(A, :, size(A, ndims(A)))
    for (G, up) in ((gD, false), (gU, true))
        for I in CartesianIndices(nodes[1])
            gm = map(X -> X[I], G)
            all(iszero, gm) && continue
            # the node of each side: at an interface row the next row (below: the side above is the row above)
            c, k = LinearIndices(Base.front(size(nodes[1])))[Base.front(Tuple(I))...], I[ndims(nodes[1])]
            r = findfirst(==(k), rows)
            src = r === nothing ? I : (below[r][c] == up ? CartesianIndex(Base.front(Tuple(I))..., k + (up ? 1 : -1)) : I)
            x = map(X -> X[src], nodes)
            for j in 1:nn
                t = moduli(ntuple(q -> q == j ? Tan(x[q], 1.0) : x[q], nn)...)
                out[j][src] += sum(q -> gm[q] * ss_tangent(t[q]), eachindex(gm))
            end
        end
    end
    return out
end

"The shift of the sources [km] for the central differences of the location gradients."
const SS_DLOC = 1e-6
"The power of two that takes `x` (≥ 0) into [1, 2) (1 for 0, Inf, NaN): an exact scale."
ss_pow2(x) = x > 0 && isfinite(x) ? exp2(-exponent(x)) : 1.0
"The source table `t` with the entries of the tables `others` that it lacks, of amplitude 0 (`source_table`)."
function ss_union_table(t, others)
    have = Set(zip(t.q, t.L, t.n))
    u = (q=copy(t.q), L=copy(t.L), a=copy(t.a), n=copy(t.n))
    for o in others, m in eachindex(o.q)
        k = (o.q[m], o.L[m], o.n[m])
        k in have && continue
        push!(have, k)
        push!(u.q, o.q[m]); push!(u.L, o.L[m]); push!(u.a, zero(eltype(u.a))); push!(u.n, o.n[m])
    end
    return u
end

"""
The source gradients of `misfit_gradient` (staggered SBP): per unit-table entry the sensitivities `AF`, `AM` (∫ s(t) λ dt and
∫ s η), per step `gmF`, `gmM` (∂J/∂ force or moment rate); the location from differences of the unit tables (`unitF(d)`,
`unitM(d)`: the source n shifted by d(n) [km]; `shift(list, a, ±1)`: by ± SS_DLOC along the axis a, or not where that leaves
the model: central differences, one-sided at the boundaries of the model); timing from the source time function (as
`curvilinear_source_gradients`).
"""
function ss_source_gradients(P, O, AF, AM, gmF, gmM, tF, tM, cF, cM, unitF, unitM, shift::S) where {S}
    (; forces, moments, stf) = P.srcs
    N = O.N
    key(t, m) = (t.q[m], t.L[m], t.n[m])
    # ∂J/∂(unit amplitude of entry m) × the source component: forces dt-integrated λ, moments -η
    wf = AF .* cF
    wm = -AM .* cM
    axes_ = N == 3 ? (1, 2, 3) : (1, 3)
    dloc = map(axes_) do a
        function dw(t, list, unit, w)
            G = zeros(length(list))
            sp, sm = shift(list, a, 1), shift(list, a, -1)
            tp, tm = unit(sp), unit(sm)
            span = [sp(n)[a] - sm(n)[a] for n in eachindex(list)]                  # (0: the source can move neither way)
            cp = Dict(key(tp, m) => tp.a[m] for m in eachindex(tp.a)); cm = Dict(key(tm, m) => tm.a[m] for m in eachindex(tm.a))
            for m in eachindex(t.a)
                n = t.n[m]
                span[n] == 0 || (G[n] += w[m] * (get(cp, key(t, m), 0.0) - get(cm, key(t, m), 0.0)) / span[n])
            end
            return G
        end
        (dw(tF, forces, unitF, wf), dw(tM, moments, unitM, wm))
    end
    xyz(l, q) = N == 3 ? (dloc[1][q][l], dloc[2][q][l], dloc[3][q][l]) : (dloc[1][q][l], 0.0, dloc[2][q][l])
    tf = [P.tbeg + (n - 1) * P.dt for n in 1:P.nt]
    tm = [P.tbeg + (n - 0.5) * P.dt for n in 1:P.nt]
    fs = map(enumerate(forces)) do (l, src)
        dF = zeros(3)
        for m in eachindex(tF.n)
            tF.n[m] == l && (dF[O.fcol[tF.q[m]]] += AF[m] * tF.a[m])
        end
        x, y, z = xyz(l, 1)
        t0, trise = stf_timing(gmF[l, :], tf, src, stf)
        (; F=Tuple(dF), x, y, z, t0, trise, stf=gmF[l, :], t=tf)
    end
    mts = map(enumerate(moments)) do (l, src)
        dP = zeros(6)
        for m in eachindex(tM.n)
            c = O.mcol[tM.q[m]]                       # (acoustic: the diagonal, the pressure -Σ M_c / n, `ss_mcomp`)
            for j in c
                tM.n[m] == l && (dP[j] -= AM[m] * tM.a[m] * (c isa Int ? 1 : -1 / length(c)))
            end
        end
        x, y, z = xyz(l, 2)
        t0, trise = stf_timing(gmM[l, :], tm, src, stf)
        (; M=Tuple(dP), M0=sum(src.M[j] * dP[j] for j in 1:6), x, y, z, t0, trise, stf=gmM[l, :], t=tm)
    end
    return map(P.srcs.all) do src
        src isa Union{MomentTensorSource,ForceSource} || return nothing
        src isa MomentTensorSource ? mts[findfirst(x -> x === src, moments)] : fs[findfirst(x -> x === src, forces)]
    end
end
