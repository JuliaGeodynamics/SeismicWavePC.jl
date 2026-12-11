# 3D on a terrain-following grid with staggered SBP 2/1 operators (`simulate(...; sbp = :staggered)` on a 3D mesh): the 3D
# version of curvilinear_staggered.jl (see there: operators, energy form, anisotropy). MAC layout on the node grid (ξ, ψ, η):
#   vx at (v, c, c), vy at (c, v, c), vz at (c, c, v); σxx, σyy, σzz in the cells (c, c, c); σyz on the x-edges (c, v, v),
#   σxz on the y-edges (v, c, v), σxy on the z-edges (v, v, c)      (v: a node index, c: between two nodes).
# Vertical columns with x(ξ), y(ψ): ∂x = Ax ∂ξ + Bx ∂η, ∂y = Ay ∂ψ + By ∂η, ∂z = C ∂η (Ax = 1/x_ξ, Ay = 1/y_ψ,
# Bx = -z_ξ/(x_ξ z_η), By = -z_ψ/(y_ψ z_η), C = 1/z_η); the cross terms through averages of ∂η v, as in 2D:
#   Gx = ∂η vx on the y-edges, Gy = ∂η vy on the x-edges, Gz = ∂η vz in the cells.
# W: the cell volumes J = x_ξ y_ψ z_η, the dual volumes elsewhere (the adjacent cells / 2 per node direction). TTI: the
# cells see the full strain (the shear strains averaged from their 4 edges of each kind), the edges add C̄ γ with C̄ the
# J-weighted mean of the rotated diagonal shear modulus of their 4 cells, or the modulus of the VTI form where none of them
# couples that shear component to the others (energy stable, see curvilinear_staggered.jl).

# ------------------------------------------------------------------ stiffness (VTI form; TTI rotated)

"The stress rates (xx, yy, zz, yz, xz, xy) of the VTI moduli (w₁, w₃, s13, C44 = C55, C66) for the strain rate e (engineering
shear): the part that relaxes with Qp (P) and the rest (S)."
@inline function ss_vti3(w1, w3, s, m, m6, e)
    exx, eyy, ezz, eyz, exz, exy = e
    pe = w1 * (exx + eyy) + w3 * ezz
    n66 = -2m6
    z = zero(pe)
    return (w1 * pe, w1 * pe, w3 * pe, z, z, z), (n66 * eyy + s * ezz, n66 * exx + s * ezz, s * (exx + eyy), m * eyz, m * exz, m6 * exy)
end
"The same with the symmetry axis tilted (θ) towards the azimuth φ: rotated into the frame of the axis and back."
@inline function ss_tti3(θ, φ, w1, w3, s, m, m6, e)
    A = axis_frame(θ, φ)
    exx, eyy, ezz, eyz, exz, exy = e
    a = rot3(A, (exx, eyy, ezz, eyz / 2, exz / 2, exy / 2))
    P, S = ss_vti3(w1, w3, s, m, m6, (a[1], a[2], a[3], 2a[4], 2a[5], 2a[6]))
    At = transpose3(A)
    return rot3(At, P), rot3(At, S)
end

# ------------------------------------------------------------------ kernels (one point (i, j, k) of the node range nx × ny × nz)

"∂η vx on the y-edges (`Gx`), ∂η vy on the x-edges (`Gy`), ∂η vz in the cells (`Gz`)."
@inline Base.@propagate_inbounds function ssbp3_grad!(F, i, j, k)
    (; Vx, Vy, Vz, Gx, Gy, Gz) = F
    nx, ny, nz = size(F.Sxy, 1), size(F.Sxy, 2), size(F.Sxz, 3)
    j < ny && (Gx[i, j, k] = ss_dvc(q -> @inbounds(Vx[i, j, q]), k, nz))
    i < nx && (Gy[i, j, k] = ss_dvc(q -> @inbounds(Vy[i, j, q]), k, nz))
    i < nx && j < ny && k < nz && (Gz[i, j, k] = Vz[i, j, k+1] - Vz[i, j, k])
    return nothing
end

"The normal strain rates (exx, eyy, ezz) of the cell (i, j, k)."
@inline Base.@propagate_inbounds function ss3_normal_strain(F, G, i, j, k)
    (; Vx, Vy, Gx, Gy, Gz) = F
    I = CartesianIndex(i, j, k)
    exx = G.Axc[i] * (Vx[i+1, j, k] - Vx[i, j, k]) + G.Bxc[I] * (Gx[i, j, k] + Gx[i+1, j, k] + Gx[i, j, k+1] + Gx[i+1, j, k+1]) / 4
    eyy = G.Ayc[j] * (Vy[i, j+1, k] - Vy[i, j, k]) + G.Byc[I] * (Gy[i, j, k] + Gy[i, j+1, k] + Gy[i, j, k+1] + Gy[i, j+1, k+1]) / 4
    return exx, eyy, G.Cc[I] * Gz[I]
end
# The engineering shear strain rates on the edges, from their terms (also the rotation: the difference of the two derivatives)
@inline Base.@propagate_inbounds ss3_eyz(F, G, i, j, k) = ((a, b, c) = ss3_eyz_terms(F, G, i, j, k); a + b + c)
@inline Base.@propagate_inbounds ss3_exz(F, G, i, j, k) = ((a, b, c) = ss3_exz_terms(F, G, i, j, k); a + b + c)
@inline Base.@propagate_inbounds ss3_exy(F, G, i, j, k) = ((a, b, c, d) = ss3_exy_terms(F, G, i, j, k); a + b + c + d)
"The terms of eyz on the x-edge (i, j, k): ∂z vy, and ∂y vz in two (Ay ∂ψ vz, By ∂η vz)."
@inline Base.@propagate_inbounds function ss3_eyz_terms(F, G, i, j, k)
    (; Vz, Gy, Gz) = F
    ny, nz = size(Gy, 2), size(Gy, 3)
    I = CartesianIndex(i, j, k)
    return G.Cx[I] * Gy[I], G.Ayv[j] * ss_dvc(q -> @inbounds(Vz[i, q, k]), j, ny),
           G.Byx[I] * ss_pcv(a -> ss_pcv(b -> @inbounds(Gz[i, a, b]), k, nz), j, ny)
end
"The terms of exz on the y-edge (i, j, k): ∂z vx, and ∂x vz in two (Ax ∂ξ vz, Bx ∂η vz)."
@inline Base.@propagate_inbounds function ss3_exz_terms(F, G, i, j, k)
    (; Vz, Gx, Gz) = F
    nx, nz = size(Gx, 1), size(Gx, 3)
    I = CartesianIndex(i, j, k)
    return G.Cy[I] * Gx[I], G.Axv[i] * ss_dvc(q -> @inbounds(Vz[q, j, k]), i, nx),
           G.Bxy[I] * ss_pcv(a -> ss_pcv(b -> @inbounds(Gz[a, j, b]), k, nz), i, nx)
end
"The terms of exy on the z-edge (i, j, k): ∂y vx in two (Ay ∂ψ vx, By ∂η vx), then ∂x vy in two."
@inline Base.@propagate_inbounds function ss3_exy_terms(F, G, i, j, k)
    (; Vx, Vy, Gx, Gy) = F
    nx, ny = size(Gx, 1), size(Gy, 2)
    I = CartesianIndex(i, j, k)
    return G.Ayv[j] * ss_dvc(q -> @inbounds(Vx[i, q, k]), j, ny), G.Byz[I] * ss_pcv(a -> @inbounds(Gx[i, a, k] + Gx[i, a, k+1]) / 2, j, ny),
           G.Axv[i] * ss_dvc(q -> @inbounds(Vy[q, j, k]), i, nx), G.Bxz[I] * ss_pcv(a -> @inbounds(Gy[a, j, k] + Gy[a, j, k+1]) / 2, i, nx)
end

"The normal stresses of a cell from the parts P, S of its stress rate."
@inline Base.@propagate_inbounds function ss3_normal!(F, G, I, P, S, vc, dt)
    tp, ts = orzero(G.tp, I), orzero(G.ts, I)
    F.Sxx[I] += ss_rate(memory(F, Val(:R11)), I, P[1], S[1], tp, ts, vc, dt) * dt
    F.Syy[I] += ss_rate(memory(F, Val(:R22)), I, P[2], S[2], tp, ts, vc, dt) * dt
    F.Szz[I] += ss_rate(memory(F, Val(:R33)), I, P[3], S[3], tp, ts, vc, dt) * dt
end

"The stress update σ += dt C 𝔅 v (no tilt): normal stresses in the cells, the shear stresses on the edges (C55, C55, C66)."
@inline Base.@propagate_inbounds ssbp3_stress!(F, G, vc, dt, i, j, k) = ssbp3_stress_pml!(F, G, vc, dt, nothing, i, j, k)
"The same with the strain rates stretched in a region `L` of the PML (curvilinear_staggered_pml.jl; `nothing`: not)."
@inline Base.@propagate_inbounds function ssbp3_stress_pml!(F, G, vc, dt, L, i, j, k)
    nx, ny, nz = size(F.Sxy, 1), size(F.Sxy, 2), size(F.Sxz, 3)
    I = CartesianIndex(i, j, k)
    if i < nx && j < ny && k < nz
        exx, eyy, ezz = ss3_normal_strain(F, G, L, i, j, k)
        z = zero(exx)
        P, S = ss_vti3(G.wx[I], G.wz[I], G.s13[I], z, G.mu66[I], (exx, eyy, ezz, z, z, z))
        ss3_normal!(F, G, I, P, S, vc, dt)
    end
    if i < nx
        F.Syz[I] += ss_rate(memory(F, Val(:R23)), I, false, G.mux[I] * ss3_eyz(F, G, L, i, j, k), false, orzero(G.tsx, I), vc, dt) * dt
    end
    if j < ny
        F.Sxz[I] += ss_rate(memory(F, Val(:R13)), I, false, G.muy[I] * ss3_exz(F, G, L, i, j, k), false, orzero(G.tsy, I), vc, dt) * dt
    end
    if k < nz
        F.Sxy[I] += ss_rate(memory(F, Val(:R12)), I, false, G.muz[I] * ss3_exy(F, G, L, i, j, k), false, orzero(G.tsz, I), vc, dt) * dt
    end
    return nothing
end

# TTI: the strain rates, then the cells (normal stresses, cross terms), then the edges
"TTI: the strain rates into `Exx`, `Eyy`, `Ezz` (cells), `Eyz`, `Exz`, `Exy` (edges)."
@inline Base.@propagate_inbounds ssbp3_strain!(F, G, i, j, k) = ssbp3_strain_pml!(F, G, nothing, i, j, k)
@inline Base.@propagate_inbounds function ssbp3_strain_pml!(F, G, L, i, j, k)
    nx, ny, nz = size(F.Sxy, 1), size(F.Sxy, 2), size(F.Sxz, 3)
    if i < nx && j < ny && k < nz
        F.Exx[i, j, k], F.Eyy[i, j, k], F.Ezz[i, j, k] = ss3_normal_strain(F, G, L, i, j, k)
    end
    i < nx && (F.Eyz[i, j, k] = ss3_eyz(F, G, L, i, j, k))
    j < ny && (F.Exz[i, j, k] = ss3_exz(F, G, L, i, j, k))
    k < nz && (F.Exy[i, j, k] = ss3_exy(F, G, L, i, j, k))
    return nothing
end
"TTI, cells: the normal stresses with the rotated stiffness of the full strain, and the cross terms of the shear stresses × J/4."
@inline Base.@propagate_inbounds function ssbp3_tti_cells!(F, G, vc, dt, i, j, k)
    (; Eyz, Exz, Exy) = F
    I = CartesianIndex(i, j, k)
    gyz = (Eyz[i, j, k] + Eyz[i, j+1, k] + Eyz[i, j, k+1] + Eyz[i, j+1, k+1]) / 4
    gxz = (Exz[i, j, k] + Exz[i+1, j, k] + Exz[i, j, k+1] + Exz[i+1, j, k+1]) / 4
    gxy = (Exy[i, j, k] + Exy[i+1, j, k] + Exy[i, j+1, k] + Exy[i+1, j+1, k]) / 4
    P, S = ss_tti3(G.tilt[I], G.azim[I], G.wx[I], G.wz[I], G.s13[I], G.mu[I], G.mu66[I], (F.Exx[I], F.Eyy[I], F.Ezz[I], gyz, gxz, gxy))
    ss3_normal!(F, G, I, P, S, vc, dt)
    tp, ts = orzero(G.tp, I), orzero(G.ts, I)
    q = G.J4[I]
    γ = (gyz, gxz, gxy)
    Y, H = (F.Yyz, F.Yxz, F.Yxy), (memory(F, Val(:Hyz)), memory(F, Val(:Hxz)), memory(F, Val(:Hxy)))
    for c in 1:3
        kp, ks = G.Kp[c][I], G.Ks[c][I]
        Y[c][I] = q * (P[3+c] + S[3+c] - (kp + ks) * γ[c])
        ss_cross!(H[c], I, q * (tp * (P[3+c] - kp * γ[c]) + ts * (S[3+c] - ks * γ[c])))
    end
    return nothing
end
@inline Base.@propagate_inbounds ss3_load(H, I) = H[I]
@inline ss3_load(::Nothing, I) = false
"TTI, edges: σ = C̄ γ + the cross terms of the (up to 4) adjacent cells / W."
@inline Base.@propagate_inbounds function ssbp3_tti_edges!(F, G, vc, dt, i, j, k)
    nx, ny, nz = size(F.Sxy, 1), size(F.Sxy, 2), size(F.Sxz, 3)
    I = CartesianIndex(i, j, k)
    T = eltype(F.Sxx)
    if i < nx                                    # x-edge (c, v, v): cells (i, j-1:j, k-1:k)
        γ, y, h = F.Eyz[I], zero(T), zero(T)
        for c in max(k - 1, 1):min(k, nz - 1), b in max(j - 1, 1):min(j, ny - 1)
            y += F.Yyz[i, b, c]; h += ss3_load(memory(F, Val(:Hyz)), CartesianIndex(i, b, c))
        end
        F.Syz[I] += ss_zener(memory(F, Val(:R23)), I, G.C44[I] * γ + y * G.iWx[I], ss_tau(G.C44t, G.iWx, I, γ, h), vc, dt) * dt
    end
    if j < ny                                    # y-edge (v, c, v): cells (i-1:i, j, k-1:k)
        γ, y, h = F.Exz[I], zero(T), zero(T)
        for c in max(k - 1, 1):min(k, nz - 1), a in max(i - 1, 1):min(i, nx - 1)
            y += F.Yxz[a, j, c]; h += ss3_load(memory(F, Val(:Hxz)), CartesianIndex(a, j, c))
        end
        F.Sxz[I] += ss_zener(memory(F, Val(:R13)), I, G.C55[I] * γ + y * G.iWy[I], ss_tau(G.C55t, G.iWy, I, γ, h), vc, dt) * dt
    end
    if k < nz                                    # z-edge (v, v, c): cells (i-1:i, j-1:j, k)
        γ, y, h = F.Exy[I], zero(T), zero(T)
        for b in max(j - 1, 1):min(j, ny - 1), a in max(i - 1, 1):min(i, nx - 1)
            y += F.Yxy[a, b, k]; h += ss3_load(memory(F, Val(:Hxy)), CartesianIndex(a, b, k))
        end
        F.Sxy[I] += ss_zener(memory(F, Val(:R12)), I, G.C66[I] * γ + y * G.iWz[I], ss_tau(G.C66t, G.iWz, I, γ, h), vc, dt) * dt
    end
    return nothing
end

"The loads of the W-weighted stresses on Gx (`Qx`, y-edges), Gy (`Qy`, x-edges) and Gz (`Qz`, cells): the adjoint of the ∂η terms."
@inline Base.@propagate_inbounds function ssbp3_q!(F, G, i, j, k)
    (; Sxx, Syy, Szz, Syz, Sxz, Sxy, Qx, Qy, Qz) = F
    nx, ny, nz = size(Sxy, 1), size(Sxy, 2), size(Sxz, 3)
    T = eltype(Qx)
    I = CartesianIndex(i, j, k)
    ks = max(k - 1, 1):min(k, nz - 1)
    if j < ny
        s = zero(T)
        for b in ks, a in max(i - 1, 1):min(i, nx - 1)
            s += G.BxWc[a, j, b] * Sxx[a, j, b]
        end
        r = zero(T)
        for b in ks
            r += ss_pcvT(a -> @inbounds(G.ByWz[i, a, b] * Sxy[i, a, b]), j, ny)
        end
        Qx[I] = G.CWy[I] * Sxz[I] + s / 4 + r / 2
    end
    if i < nx
        s = zero(T)
        for b in ks, a in max(j - 1, 1):min(j, ny - 1)
            s += G.ByWc[i, a, b] * Syy[i, a, b]
        end
        r = zero(T)
        for b in ks
            r += ss_pcvT(a -> @inbounds(G.BxWz[a, j, b] * Sxy[a, j, b]), i, nx)
        end
        Qy[I] = G.CWx[I] * Syz[I] + s / 4 + r / 2
    end
    if i < nx && j < ny && k < nz
        Qz[I] = G.CWc[I] * Szz[I] + ss_pcvT(a -> ss_pcvT(b -> @inbounds(G.BxWy[a, j, b] * Sxz[a, j, b]), k, nz), i, nx) +
                ss_pcvT(a -> ss_pcvT(b -> @inbounds(G.ByWx[i, a, b] * Syz[i, a, b]), k, nz), j, ny)
    end
    return nothing
end

"The momentum update M v̇ = -𝔅ᵀ W σ with the impedance damping implicit (trapezoidal); `damp = false`: none."
@inline Base.@propagate_inbounds ssbp3_momentum!(F, G, dt, damp, i, j, k) = ssbp3_momentum_pml!(F, G, dt, damp, nothing, i, j, k)
"The same with the x, y and z parts of -𝔅ᵀ W σ stretched in a region `L` of the PML (`nothing`: not)."
@inline Base.@propagate_inbounds function ssbp3_momentum_pml!(F, G, dt, damp, L, i, j, k)
    (; Vx, Vy, Vz, Sxy, Sxz) = F
    nx, ny, nz = size(Sxy, 1), size(Sxy, 2), size(Sxz, 3)
    T = eltype(Vx)
    I = CartesianIndex(i, j, k)
    if j < ny && k < nz
        r = ss3_rx(F, G, L, i, j, k, T)
        b = damp ? G.ax[I] * dt / 2 : zero(T)
        Vx[I] = ((1 - b) * Vx[I] + dt * G.iMx[I] * r) / (1 + b)
    end
    if i < nx && k < nz
        r = ss3_ry(F, G, L, i, j, k, T)
        b = damp ? G.ay[I] * dt / 2 : zero(T)
        Vy[I] = ((1 - b) * Vy[I] + dt * G.iMy[I] * r) / (1 + b)
    end
    if i < nx && j < ny
        r = ss3_rz(F, G, L, i, j, k, T)
        b = damp ? G.az[I] * dt / 2 : zero(T)
        Vz[I] = ((1 - b) * Vz[I] + dt * G.iMz[I] * r) / (1 + b)
    end
    return nothing
end
"-𝔅ᵀ W σ at the vx, vy, vz points (i, j, k) (`L`: a region of the PML, curvilinear_staggered_pml.jl)."
@inline Base.@propagate_inbounds function ss3_rx(F, G, ::Nothing, i, j, k, ::Type{T}) where {T}
    (; Sxx, Sxy, Sxz, Qx) = F
    nx, ny, nz = size(Sxy, 1), size(Sxy, 2), size(Sxz, 3)
    return -(ss_dcvT(a -> @inbounds(G.AxWc[a, j, k] * Sxx[a, j, k]), i, nx, T) + ss_dvcT(a -> @inbounds(G.AyWz[i, a, k] * Sxy[i, a, k]), j, ny, T) +
             ss_dvcT(b -> @inbounds(Qx[i, j, b]), k, nz, T))
end
@inline Base.@propagate_inbounds function ss3_ry(F, G, ::Nothing, i, j, k, ::Type{T}) where {T}
    (; Syy, Sxy, Sxz, Qy) = F
    nx, ny, nz = size(Sxy, 1), size(Sxy, 2), size(Sxz, 3)
    return -(ss_dcvT(a -> @inbounds(G.AyWc[i, a, k] * Syy[i, a, k]), j, ny, T) + ss_dvcT(a -> @inbounds(G.AxWz[a, j, k] * Sxy[a, j, k]), i, nx, T) +
             ss_dvcT(b -> @inbounds(Qy[i, j, b]), k, nz, T))
end
@inline Base.@propagate_inbounds function ss3_rz(F, G, ::Nothing, i, j, k, ::Type{T}) where {T}
    (; Syz, Sxy, Sxz, Qz) = F
    nx, ny, nz = size(Sxy, 1), size(Sxy, 2), size(Sxz, 3)
    return -(ss_dvcT(a -> @inbounds(G.AxWy[a, j, k] * Sxz[a, j, k]), i, nx, T) + ss_dvcT(a -> @inbounds(G.AyWx[i, a, k] * Syz[i, a, k]), j, ny, T) +
             ss_dcvT(b -> @inbounds(Qz[i, j, b]), k, nz, T))
end

# ------------------------------------------------------------------ the operators

"""
The impedance terms of a 3D grid at the sides (vertical faces) and the bottom: a = speed × face area / W. `add(a, v, I, f)` for
every term `a[I] += f(v[I])`: a = :ax, :ay, :az, v the speed (x-sides: normal qP `:vh_x`, SH (C66) `:vsh_y`, S `:vs_z`; y-sides
`:vsh_x`, `:vh_y`, `:vs_z`; bottom: S `:vs_x`, `:vs_y`, vertical P `:vp_z`), f linear (the gradient: the same terms backwards).
"""
function ss_impedance3d(add, part, gx, gy, Zm, WVx, WVy, WVz)
    nx, ny, nz = size(Zm)
    xξc, yψc = diff(gx), diff(gy)
    dl(g, p) = ((p > 1 ? g[p] - g[p-1] : 0.0) + (p < length(g) ? g[p+1] - g[p] : 0.0)) / 2       # dual length at node p
    dzc(i, j, k) = Zm[i, j, k+1] - Zm[i, j, k]
    dzv(i, j, k) = ((k > 1 ? Zm[i, j, k] - Zm[i, j, k-1] : 0.0) + (k < nz ? Zm[i, j, k+1] - Zm[i, j, k] : 0.0)) / 2
    xs, ys = ss_ends(part, 1, nx), ss_ends(part, 2, ny)              # (the sides of the mesh among the local ends)
    for k in 1:nz-1, j in 1:ny-1, i in xs                            # x-sides: normal qP, SH (C66), S
        add(:ax, :vh_x, (i, j, k), v -> v * yψc[j] * (dzc(i, j, k) + dzc(i, j + 1, k)) / 2 / WVx[i, j, k])
    end
    for k in 1:nz-1, j in 1:ny, ig in xs
        i = min(ig, nx - 1)
        add(:ay, :vsh_y, (i, j, k), v -> v * dl(gy, j) * dzc(ig, j, k) / WVy[i, j, k])
    end
    for k in 1:nz, j in 1:ny-1, ig in xs
        i = min(ig, nx - 1)
        add(:az, :vs_z, (i, j, k), v -> v * yψc[j] * (dzv(ig, j, k) + dzv(ig, j + 1, k)) / 2 / WVz[i, j, k])
    end
    for k in 1:nz-1, jg in ys, i in 1:nx                             # y-sides
        j = min(jg, ny - 1)
        add(:ax, :vsh_x, (i, j, k), v -> v * dl(gx, i) * dzc(i, jg, k) / WVx[i, j, k])
    end
    for k in 1:nz-1, j in ys, i in 1:nx-1
        add(:ay, :vh_y, (i, j, k), v -> v * xξc[i] * (dzc(i, j, k) + dzc(i + 1, j, k)) / 2 / WVy[i, j, k])
    end
    for k in 1:nz, jg in ys, i in 1:nx-1
        j = min(jg, ny - 1)
        add(:az, :vs_z, (i, j, k), v -> v * xξc[i] * (dzv(i, jg, k) + dzv(i + 1, jg, k)) / 2 / WVz[i, j, k])
    end
    slope(i, j) = sqrt(1 + ((Zm[i+1, j, 1] - Zm[i, j, 1]) / xξc[i])^2 + ((Zm[i, j+1, 1] - Zm[i, j, 1]) / yψc[j])^2)
    for j in 1:ny-1, i in 1:nx-1                                     # bottom: S, S, vertical P
        add(:az, :vp_z, (i, j, 1), v -> v * xξc[i] * yψc[j] * slope(i, j) / WVz[i, j, 1])
    end
    for j in 1:ny-1, i in 1:nx
        add(:ax, :vs_x, (i, j, 1), v -> v * dl(gx, i) * yψc[j] * slope(clamp(i, 1, nx - 1), j) / WVx[i, j, 1])
    end
    for j in 1:ny, i in 1:nx-1
        add(:ay, :vs_y, (i, j, 1), v -> v * xξc[i] * dl(gy, j) * slope(i, clamp(j, 1, ny - 1)) / WVy[i, j, 1])
    end
    return nothing
end

"""
    ops = ssbp3_operators(model; absorber=:impedance, fq_min=0.05, fq_max=5.0, fq_ref=1.0, density_unit=:kg_m3, backend=CPU(), T=Float64, jump=0.05, par=nothing)

The staggered SBP 2/1 discretisation of a 3D curvilinear model (`simulate_ssbp`): the fields `F`, `momentum!(dt, damp)`,
`stress!(vc, dt)`, the mesh and the norms. With MPI (`par`: `cv_mpi`, subdomains in x and y) on the window of this process
(`ss_part`; the updates on its own nodes).
"""
function ssbp3_operators(model::Union{CartData,DistributedModel}; absorber=:impedance, na=20, fq_min=0.05, fq_max=5.0, fq_ref=1.0,
                         density_unit=:kg_m3, backend=CPU(), T::Type{FT}=Float64, jump=0.05, par=nothing, δm=nothing, tilted=false) where {FT}
    ss_absorber_check(absorber)
    dev(A) = (B = KernelAbstractions.allocate(backend, eltype(A), size(A)); copyto!(B, A); B)
    loc(A) = dev(FT.(A))
    if model isa CartData
        X, Y = model.x.val, model.y.val
        nx, ny, nz = size(X)
        all(k -> view(X, :, :, k) == view(X, :, :, 1), 1:nz) && all(k -> view(Y, :, :, k) == view(Y, :, :, 1), 1:nz) ||
            error("curvilinear grid: the columns of the mesh must be vertical")
        all(j -> view(X, :, j, 1) == view(X, :, 1, 1), 1:ny) && all(i -> view(Y, i, :, 1) == view(Y, 1, :, 1), 1:nx) ||
            error("curvilinear grid: x must not depend on y and y not on x")
        gxg, gyg = 1e3 .* X[:, 1, 1], 1e3 .* Y[1, :, 1]
    else
        nx, ny, nz = length(model.x), length(model.y), model.nzc
        gxg, gyg = 1e3 .* collect(Float64, model.x), 1e3 .* collect(Float64, model.y)
    end
    min(nx, ny, nz) >= 3 || error("sbp = :staggered: at least 3 × 3 × 3 nodes")
    all(>(0), diff(gxg)) && all(>(0), diff(gyg)) || error("curvilinear grid: x and y must increase with the column indices")
    part = ss_part(par, (nx, ny, nz))
    gx, gy = gxg[part.win[1]], gyg[part.win[2]]
    nx, ny = length(gx), length(gy)                          # (the local nodes)
    Zw, f = model_columns(model, part.win[1], part.win[2], 3)
    Zm = 1e3 .* Zw
    haskey(f, :rho) && haskey(f, :vp) && haskey(f, :vs) || error("the model needs fields rho, vp and vs")
    ρn = f.rho .* (density_unit === :g_cm3 ? 1e3 : 1.0)
    vpn, vsn = 1e3 .* f.vp, 1e3 .* f.vs
    ss_window_checks(Zm, vsn, vpn, par)
    sz = (nx, ny, nz)
    qpn = haskey(f, :Qp) ? Float64.(f.Qp) : fill(Inf, sz)
    qsn = haskey(f, :Qs) ? Float64.(f.Qs) : fill(Inf, sz)
    attenuation = model isa CartData ? any(k -> haskey(model.fields, k) && any(isfinite, model.fields[k]), (:Qp, :Qs)) : model.attenuation
    thomsen(k) = haskey(f, k) ? Float64.(f[k]) : zeros(sz)
    # (zero tilt, any azimuth: the VTI kernels, the same scheme; with MPI the same kernels on all processes; `tilted`: the TTI
    # kernels whenever the model has a field `tilt`, for the derivatives with respect to it)
    tti = cv_max(par, Int(haskey(f, :tilt) && (tilted || any(!iszero, f.tilt)))) == 1
    εn, δn, γn = thomsen(:epsilon), thomsen(:delta), thomsen(:gamma)
    θn, φn = (haskey(f, k) ? deg2rad.(Float64.(f[k])) : zeros(sz) for k in (:tilt, :azimuth))
    ts = relaxation_times(fq_min, fq_max)
    zeta = constq_zeta(fq_min, fq_max, ts)
    # the material on either side of every node (interface rows from the columns)
    flat(A) = reshape(A, nx * ny, nz)
    own = part.ownr === nothing ? (1:nx*ny) : vec(LinearIndices((nx, ny))[part.ownr[1], part.ownr[2]])     # (the own columns)
    rows, below = find_blocks(flat(Zm), flat(vpn), flat(vsn); jump, own, red=block_reducer(par))
    function sides(A)
        Dn, Up = copy(A), copy(A)
        for (r, bl) in zip(rows, below), c in 1:nx*ny
            i, j = mod1(c, nx), fld1(c, nx)
            bl[c] ? (Up[i, j, r] = A[i, j, r+1]) : (Dn[i, j, r] = A[i, j, r-1])
        end
        return Dn, Up
    end
    # 1 ρ, 2 vp, 3 vs, 4 wx, 5 wz, 6 s13, 7 C55, 8 C66, 9 τp, 10 τs, 11 horizontal qP, 12 SH (C66) speed, 13 θ, 14 φ
    function moduli(ρ, vp, vs, qp, qs, ε, δ, γ, θ, φ)
        tp = NM * zeta / qp
        tsv = iszero(value(vs)) ? zero(tp) : NM * zeta / qs
        V = vti_moduli(ρ, vp, vs, ε, δ, γ, visco_chi(ts, tp, fq_ref), visco_chi(ts, tsv, fq_ref))
        return (ρ, vp, vs, V..., tp, tsv, vp * sqrt(1 + 2ε), vs * sqrt(1 + 2γ), θ, φ)
    end
    # (Born: the node fields carry the perturbation δm as tangents, `ss_tangents`; everything below is generic in their type)
    nodes = ss_tangents((ρn, vpn, vsn, qpn, qsn, εn, δn, γn, θn, φn), δm, f -> model_columns(f, part.win[1], part.win[2], 3)[2], density_unit, sz)
    MD = moduli.(map(A -> sides(A)[1], nodes)...)
    MU = moduli.(map(A -> sides(A)[2], nodes)...)
    DN = ntuple(q -> getindex.(MD, q), 14)
    UP = ntuple(q -> getindex.(MU, q), 14)
    nodemed() = ss_nodemed(q -> DN[q], q -> UP[q])
    E = eltype(DN[1])                                        # (the node moduli: Float64, or Tan (Born))
    # a location kind t = (ξ, ψ, η), true: between two nodes; `rng`: the nodes around index i along an axis
    rng(c, i) = c ? (i:i+1) : (i:i)
    dims(t) = (nx - t[1], ny - t[2], nz - t[3])
    "the material q at the points of kind t: the mean of the adjacent nodes (cells in η: the upper side of the lower node and the
    lower side of the upper one); η on a node row: the mean of both sides, or their harmonic mean weighted with the volumes
    `w(i, j, k)` (below, above)"
    function mat(q, t; w=nothing)
        D, U = DN[q], UP[q]
        A = zeros(E, dims(t))
        for I in CartesianIndices(A)
            i, j, k = Tuple(I)
            pts = [(a, b) for a in rng(t[1], i), b in rng(t[2], j)]
            if t[3]
                A[I] = (sum(U[a, b, k] for (a, b) in pts) + sum(D[a, b, k+1] for (a, b) in pts)) / 2length(pts)
            else
                d, u = sum(D[a, b, k] for (a, b) in pts) / length(pts), sum(U[a, b, k] for (a, b) in pts) / length(pts)
                A[I] = w === nothing ? (d + u) / 2 : ss_hmean(d, u, w(i, j, k)...)
            end
        end
        return A
    end
    # the metric at the points of kind t: z_ξ, z_ψ, z_η (exact differences between nodes, central on node lines)
    zat(t, i, j, k) = (s = 0.0; c = 0; for a in rng(t[1], i), b in rng(t[2], j), q in rng(t[3], k); s += Zm[a, b, q]; c += 1; end; s / c)
    function zder(t, d, I)
        n = sz[d]
        e(o) = (J = collect(Tuple(I)); J[d] += o; J)
        u = collect(t); u[d] = false; u = Tuple(u)
        if t[d]
            return zat(u, e(1)...) - zat(u, e(0)...)
        end
        p = Tuple(I)[d]
        return p == 1 ? zat(u, e(1)...) - zat(u, e(0)...) : p == n ? zat(u, e(0)...) - zat(u, e(-1)...) :
               (zat(u, e(1)...) - zat(u, e(-1)...)) / 2
    end
    d1(g, i) = (n = length(g); i == 1 ? g[2] - g[1] : i == n ? g[n] - g[n-1] : (g[i+1] - g[i-1]) / 2)
    xξv, yψv = [d1(gx, i) for i in 1:nx], [d1(gy, j) for j in 1:ny]
    xξc, yψc = diff(gx), diff(gy)
    xξ(t, i) = t[1] ? xξc[i] : xξv[i]
    yψ(t, j) = t[2] ? yψc[j] : yψv[j]
    function metric(t)
        Bx, By, C = zeros(dims(t)), zeros(dims(t)), zeros(dims(t))
        for I in CartesianIndices(C)
            i, j, _ = Tuple(I)
            zη = zder(t, 3, I)
            zη > 0 || error("curvilinear grid: the mesh folds")
            Bx[I] = -zder(t, 1, I) / (xξ(t, i) * zη)
            By[I] = -zder(t, 2, I) / (yψ(t, j) * zη)
            C[I] = 1 / zη
        end
        return Bx, By, C
    end
    tc, tx, ty, tz = (true, true, true), (true, false, false), (false, true, false), (false, false, true)
    tvx, tvy, tvz = (false, true, true), (true, false, true), (true, true, false)
    Jc = [xξc[i] * yψc[j] * zder(tc, 3, CartesianIndex(i, j, k)) for i in 1:nx-1, j in 1:ny-1, k in 1:nz-1]
    ss_collective(() -> minimum(Jc) > 0 || error("curvilinear grid: the mesh folds"), par)
    "the dual volumes of the points of kind t: the adjacent cells / 2 per node direction"
    function dual(t)
        W = zeros(dims(t))
        for I in CartesianIndices(W)
            i, j, k = Tuple(I)
            r(c, p, n) = c ? (p:p) : (max(p - 1, 1):min(p, n - 1))
            W[I] = sum(Jc[a, b, q] for a in r(t[1], i, nx), b in r(t[2], j, ny), q in r(t[3], k, nz)) / 2^(3 - sum(t))
        end
        return W
    end
    Wx, Wy, Wz, WVx, WVy, WVz = dual(tx), dual(ty), dual(tz), dual(tvx), dual(tvy), dual(tvz)
    Bxc, Byc, Cc = metric(tc)
    _, Byx, Cx = metric(tx)
    Bxy, _, Cy = metric(ty)
    Bxz, Byz, _ = metric(tz)
    # impedance at the sides (vertical faces) and the bottom: a = speed × face area / W
    ax, ay, az = zeros(E, dims(tvx)), zeros(E, dims(tvy)), zeros(E, dims(tvz))
    if absorber !== :none
        Imp = (; ax, ay, az)
        Spd = (; vh_x=mat(11, tvx), vsh_y=mat(12, tvy), vs_z=mat(3, tvz), vsh_x=mat(12, tvx), vh_y=mat(11, tvy), vs_x=mat(3, tvx),
             vs_y=mat(3, tvy), vp_z=mat(2, tvz))
        ss_impedance3d((a, v, I, f) -> (getfield(Imp, a)[I...] += f(getfield(Spd, v)[I...]); nothing), part, gx, gy, Zm, WVx, WVy, WVz)
    end
    iMx, iMy, iMz = 1 ./ (mat(1, tvx) .* WVx), 1 ./ (mat(1, tvy) .* WVy), 1 ./ (mat(1, tvz) .* WVz)
    wxc, wzc, s13c, mu55c, mu66c, tpc, tsc = mat(4, tc), mat(5, tc), mat(6, tc), mat(7, tc), mat(8, tc), mat(9, tc), mat(10, tc)
    Grec = (; lam=loc(wzc .^ 2 .- 2mu55c), mu=loc(mu55c))
    Axc, Ayc, Axv, Ayv = 1 ./ xξc, 1 ./ yψc, 1 ./ xξv, 1 ./ yψv
    metricG = (; Axc=loc(Axc), Ayc=loc(Ayc), Axv=loc(Axv), Ayv=loc(Ayv), Bxc=loc(Bxc), Byc=loc(Byc), Cc=loc(Cc),
               Cx=loc(Cx), Byx=loc(Byx), Cy=loc(Cy), Bxy=loc(Bxy), Byz=loc(Byz), Bxz=loc(Bxz))
    att(A) = attenuation ? loc(A) : nothing
    vti = (; wx=loc(wxc), wz=loc(wzc), s13=loc(s13c), mu66=loc(mu66c), tp=att(tpc), ts=att(tsc))
    # C55 on the x- and y-edges: at an interface row the harmonic mean of both sides weighted with the volumes of the cells
    # below and above (those of the vy and vx points there)
    below_above(W) = (i, j, k) -> (k > 1 ? W[i, j, k-1] : 0.0, k < nz ? W[i, j, k] : 0.0)
    mux, muy, muz = mat(7, tx; w=below_above(WVy)), mat(7, ty; w=below_above(WVx)), mat(8, tz)
    tsx, tsy, tsz = mat(10, tx), mat(10, ty), mat(10, tz)
    Gs = merge(metricG, vti, (; mux=loc(mux), muy=loc(muy), muz=loc(muz), tsx=att(tsx), tsy=att(tsy), tsz=att(tsz)))
    z(s...) = KernelAbstractions.zeros(backend, FT, s...)
    dc = dims(tc)
    if tti
        θc, φc = mat(13, tc), mat(14, tc)
        # the rotated diagonal shear moduli (yz, xz, xy) of the cells, split into the parts relaxing with Qp and Qs
        # (`coupled[c]`: the shear strain c couples to the other components in the cell)
        unit(c) = ntuple(q -> q == 3 + c ? 1.0 : 0.0, 6)
        Kp, Ks = ntuple(_ -> zeros(E, dc), 3), ntuple(_ -> zeros(E, dc), 3)
        coupled = ntuple(_ -> falses(dc), 3)
        for I in CartesianIndices(θc), c in 1:3
            P, S = ss_tti3(θc[I], φc[I], wxc[I], wzc[I], s13c[I], mu55c[I], mu66c[I], unit(c))
            Kp[c][I], Ks[c][I] = P[3+c], S[3+c]
            coupled[c][I] = any(q -> q != 3 + c && !(iszero(value(P[q])) && iszero(value(S[q]))), 1:6)     # (Born: at the background)
        end
        J4 = Jc ./ 4
        "the J-weighted mean over the adjacent cells of the edges of kind t (component c); edges whose cells all have no
        coupling of c (e.g. no tilt) take `m0` (the modulus of the VTI form: see curvilinear_staggered.jl)"
        function cbar(t, c, w, m0)
            A = zeros(E, dims(t))
            W = dual(t)
            for I in CartesianIndices(A)
                i, j, k = Tuple(I)
                r(cc, p, n) = cc ? (p:p) : (max(p - 1, 1):min(p, n - 1))
                cs = ((a, b, q) for a in r(t[1], i, nx), b in r(t[2], j, ny), q in r(t[3], k, nz))
                A[I] = any(a -> coupled[c][a...], cs) ? sum(J4[a...] * w(a...) for a in cs) / W[I] : m0[I]
            end
            return A
        end
        Cb(t, c, m0) = cbar(t, c, (a, b, q) -> Kp[c][a, b, q] + Ks[c][a, b, q], m0)
        Cbt(t, c, m0, τ) = attenuation ? loc(cbar(t, c, (a, b, q) -> tpc[a, b, q] * Kp[c][a, b, q] + tsc[a, b, q] * Ks[c][a, b, q], τ .* m0)) : nothing
        Gt = merge(vti, (; mu=loc(mu55c), tilt=loc(θc), azim=loc(φc), Kp=map(loc, Kp), Ks=map(loc, Ks), J4=loc(J4)))
        Ge = (; C44=loc(Cb(tx, 1, mux)), C55=loc(Cb(ty, 2, muy)), C66=loc(Cb(tz, 3, muz)), C44t=Cbt(tx, 1, mux, tsx),
              C55t=Cbt(ty, 2, muy, tsy), C66t=Cbt(tz, 3, muz, tsz), iWx=loc(1 ./ Wx), iWy=loc(1 ./ Wy), iWz=loc(1 ./ Wz))
        tfields = merge((; Exx=z(dc...), Eyy=z(dc...), Ezz=z(dc...), Eyz=z(dims(tx)...), Exz=z(dims(ty)...), Exy=z(dims(tz)...),
                           Yyz=z(dc...), Yxz=z(dc...), Yxy=z(dc...)), attenuation ? (; Hyz=z(dc...), Hxz=z(dc...), Hxy=z(dc...)) : (;))
    else
        Gt = Ge = nothing
        tfields = (;)
    end
    Gq = (; BxWc=loc(Bxc .* Jc), ByWc=loc(Byc .* Jc), CWc=loc(Cc .* Jc), CWx=loc(Cx .* Wx), CWy=loc(Cy .* Wy),
          BxWy=loc(Bxy .* Wy), ByWx=loc(Byx .* Wx), ByWz=loc(Byz .* Wz), BxWz=loc(Bxz .* Wz))
    Gm = (; AxWc=loc(Axc .* Jc), AyWc=loc(reshape(Ayc, 1, :) .* Jc), AyWz=loc(reshape(Ayv, 1, :) .* Wz), AxWz=loc(Axv .* Wz),
          AxWy=loc(Axv .* Wy), AyWx=loc(reshape(Ayv, 1, :) .* Wx), iMx=loc(iMx), iMy=loc(iMy), iMz=loc(iMz), ax=loc(ax), ay=loc(ay), az=loc(az))
    mem = attenuation ? (; R11=z(NM, dc...), R22=z(NM, dc...), R33=z(NM, dc...), R23=z(NM, dims(tx)...), R13=z(NM, dims(ty)...),
                         R12=z(NM, dims(tz)...)) : (;)
    F = merge((; Vx=z(dims(tvx)...), Vy=z(dims(tvy)...), Vz=z(dims(tvz)...), Sxx=z(dc...), Syy=z(dc...), Szz=z(dc...),
                 Syz=z(dims(tx)...), Sxz=z(dims(ty)...), Sxy=z(dims(tz)...), Gx=z(dims(ty)...), Gy=z(dims(tx)...), Gz=z(dc...),
                 Qx=z(dims(ty)...), Qy=z(dims(tx)...), Qz=z(dc...)), mem, tfields)
    vel, str = (F.Vx, F.Vy, F.Vz), (F.Sxx, F.Syy, F.Szz, F.Syz, F.Sxz, F.Sxy)
    ckfields = (:Vx, :Vy, :Vz, :Sxx, :Syy, :Szz, :Syz, :Sxz, :Sxy, keys(mem)...)     # (the fields of a checkpoint)
    nd = sz
    G = (; tti, Gq, Gm, Gs, metricG, Gt, Ge)
    # (snapshot planes, `:ps`: the divergence in the cells, the rotation (x, y, z) on the x-, y- and z-edges)
    divrot = (; k=(tc, tx, ty, tz), on! = ssbp3_divrot_on!, G=metricG)
    # (sp: no sponge in the kernels, `ksponge`; MPI: the stages on the own nodes ± their level)
    ownR = part.own
    momentum!(dtT, damp, sp=nothing) = ssbp3_momentum_on!(backend, F, G, dtT, damp, nd, ownR)
    stress!(vc, dtT, sp=nothing) = ssbp3_stress_on!(backend, F, G, vc, dtT, nd, ownR)
    ranges(R) = ((dtT, damp, sp=nothing) -> ssbp3_momentum_on!(backend, F, G, dtT, damp, nd, R),
                 (vc, dtT, sp=nothing) -> ssbp3_stress_on!(backend, F, G, vc, dtT, nd, R))
    layout = (; N=3, gax=(gxg, gyg), velk=(tvx, tvy, tvz), strk=(tc, tc, tc, tx, ty, tz), fcol=(1, 2, 3), iM=(iMx, iMy, iMz),
              mcol=(1, 2, 3, 4, 5, 6), iW=(1 ./ Jc, 1 ./ Jc, 1 ./ Jc, 1 ./ Wx, 1 ./ Wy, 1 ./ Wz), grec=(Grec.lam, Grec.mu), greck=(tc, tc),
              rec_strain=ss_strain_3d, vnames=(:x, :y, :z), snames=(:xx, :yy, :zz, :yz, :xz, :xy), ksponge=nothing)
    pmlmem = (s=(:exx, :eyy, :ezz, :eyzz, :eyzy, :exzz, :exzx, :exyy, :exyx), m=(:vxx, :vxy, :vxz, :vyx, :vyy, :vyz, :vzx, :vzy, :vzz))
    return merge(layout, (; nx, ny, nz, gx, gy, Zm, Zw, rows, attenuation, tti, ts, F, G, nd, Grec, vel, str, ckfields, momentum!, ranges, pmlmem,
                          host=(; absorber, DN, UP, mat, dual, Jc, WVx, WVy, WVz, Wx, Wy, Wz, sz, rows, below, nodes, moduli, part, gx, gy, Zm, rng, dims),
                          stress!, iMx, iMy, iMz, Jc, Wx, Wy, Wz, divrot, nodemed, dev, loc, z), ss_layout(part))
end

# The updates on a set of fields `F` (the solution, or the scratch fields of a teleseismic wave) with the coefficients `G` of
# `ssbp3_operators`, on the whole grid (`R = nothing`) or on node ranges `R = ((lo, ndr), …)` (`ssbp_launch!`).
"v += dt M⁻¹(-𝔅ᵀ W σ) (`damp`: with the impedance terms)."
function ssbp3_momentum_on!(backend, F, G, dtT, damp, nd, R)
    ssbp_launch!(backend, ssbp3_q!, (F, G.Gq), nd, R, false)
    ssbp_launch!(backend, ssbp3_momentum!, (F, G.Gm, dtT, damp), nd, R, false)
end
"σ += dt C 𝔅 v (memory variables if `vc !== nothing`)."
function ssbp3_stress_on!(backend, F, G, vc, dtT, nd, R)
    ssbp_launch!(backend, ssbp3_grad!, (F,), nd, R, false)
    if G.Gt !== nothing                             # (TTI; resolved at compile time)
        ssbp_launch!(backend, ssbp3_strain!, (F, G.metricG), nd, R, false)
        ssbp_launch!(backend, ssbp3_tti_cells!, (F, G.Gt, vc, dtT), nd, R, true)
        ssbp_launch!(backend, ssbp3_tti_edges!, (F, G.Ge, vc, dtT), nd, R, false)
    else
        ssbp_launch!(backend, ssbp3_stress!, (F, G.Gs, vc, dtT), nd, R, false)
    end
end
