# PML of the staggered SBP solvers (`absorber = :pml` or `:mpml`, curvilinear_staggered.jl; experimental): a CFS-PML with
# auxiliary differential equations (ADE, as the collocated solver: `cfs_profile`, `pml_stretch`) in layers of `na` nodes at
# the sides and the bottom, on top of the impedance terms of the outer boundary. Every physical derivative is stretched along
# its axis: ∂x = A ∂ξ + B ∂η (the columns are vertical) with the profile of x, ∂z = C ∂η with that of z (at the height of
# each point, `ss_zp`: a function of z also where the rows are inclined), 3D also ∂y; so the parts are those of the derivatives in x, y and z, not of ξ and η. The
# strain rates (exx: x; ezz: z; γ: its two derivatives) and the momentum terms -𝔅ᵀ W σ (per velocity the transposes of the
# strain parts in x, y, z) each get a memory variable per part. The stretched strain rates feed the constitutive code as they
# are (attenuation, VTI, TTI, fluids). Multiaxial (`:mpml`, M-PML): the damping of a part is d + p Σ d of the other axes
# (`mpml_ratio` = p; 0 for `:pml`). Outside the layers the kernels and their results are those of the other absorbers (the
# regions carry `nothing` there); the layers keep their memory variables only. There is no proof of stability for this
# scheme with a PML (the energy form σ̇ = C𝔅v, Mv̇ = -𝔅ᵀWσ does not hold in the layers): the tests measure where it is stable.

"""
The ADE coefficients (γ₁, γ₂, γ₃, γ₄) of a stretched part (`pml_stretch`) from the profile `g = (d, α, 1/κ)` of its axis, the
damping `dpar` of the other axes at the point and the M-PML ratio `p` (0: the classical CFS-PML), time step `dt` (as
`mpml_gamma`).
"""
@inline function ss_ade(g, dpar, p, dt)
    d, α, iκ = g
    u = (d + p * dpar) * iκ
    c = dt / 2
    iq = inv(1 + c * (α + u))
    return ((1 + c * α) * iκ * iq, -iκ * iq, (1 - c * (α + u)) * iq, u * iq)
end
"The part `x` of a derivative stretched along the axis of profile `g` (the other axes: damping `dpar`) with its memory `m[J]` (updated)."
@inline Base.@propagate_inbounds ss_stretch(m, J, g, dpar, L, x) = pml_stretch(m, J, ss_ade(g, dpar, L.p, L.dt), x, L.dt)
"The index of the point (i, …) in the memory arrays of the region `L`."
@inline ss_mem(L, I::Vararg{Int,N}) where {N} = CartesianIndex(ntuple(d -> I[d] - L.lo[d], Val(N)))
"""
The profile (d, α, 1/κ) of z at a point of the grid: (i, k) and in 3D (i, j, k) plus half the shifts `si`, `sj`, `sk` (1: the
point lies between two nodes along that axis), from its height (the mean of its nodes) above the lowest node of the bottom
(`L.zh`, km; `ssbp_pml`). So the stretching in z is a function of z alone, whatever the rows (inclined, following
topography); above the rows of `L.zh` nothing is damped.
"""
@inline Base.@propagate_inbounds function ss_zp(L, i, k, si, sk)
    Z = L.zh
    k + sk > size(Z, 2) && return ss_zprofile(L, L.zt)
    return ss_zprofile(L, (Z[i, k] + Z[i+si, k] + Z[i, k+sk] + Z[i+si, k+sk]) / 4)
end
@inline Base.@propagate_inbounds function ss_zp(L, i, j, k, si, sj, sk)
    Z = L.zh
    k + sk > size(Z, 3) && return ss_zprofile(L, L.zt)
    return ss_zprofile(L, (Z[i, j, k] + Z[i+si, j, k] + Z[i, j+sj, k] + Z[i+si, j+sj, k] + Z[i, j, k+sk] + Z[i+si, j, k+sk] +
                           Z[i, j+sj, k+sk] + Z[i+si, j+sj, k+sk]) / 8)
end
"`cfs_profile` of the bottom layer at the height `z` (km) above the lowest node: s = 1 at that node, 0 from the top `L.zt` up."
@inline function ss_zprofile(L, z)
    s = clamp((L.zt - z) * L.zit, zero(z), one(z))
    return (L.zd * s^2, L.za * (1 - s), inv(1 + 6 * s^3))
end

# ------------------------------------------------------------------ 2D P-SV (curvilinear_staggered.jl)

@inline Base.@propagate_inbounds ss_normal_strain(F, G, ::Nothing, i, k) = ss_normal_strain(F, G, i, k)
"The normal strain rates of the cell (i, k) stretched in the region `L` of the PML: exx along x, ezz along z."
@inline Base.@propagate_inbounds function ss_normal_strain(F, G, L, i, k)
    exx, ezz = ss_normal_strain(F, G, i, k)
    J = ss_mem(L, i, k)
    gx, gz = L.pxc[i], ss_zp(L, i, k, 1, 1)
    return ss_stretch(L.exx, J, gx, gz[1], L, exx), ss_stretch(L.ezz, J, gz, gx[1], L, ezz)
end
@inline Base.@propagate_inbounds ss_shear_strain(F, G, ::Nothing, i, k) = ss_shear_strain(F, G, i, k)
"The shear strain rate of the vertex (i, k) stretched in `L`: ∂z vx along z, ∂x vz (A ∂ξ vz + B ∂η vz) along x."
@inline Base.@propagate_inbounds function ss_shear_strain(F, G, L, i, k)
    a, b, c = ss_shear_terms(F, G, i, k)
    J = ss_mem(L, i, k)
    gx, gz = L.px[i], ss_zp(L, i, k, 0, 0)
    return ss_stretch(L.gz, J, gz, gx[1], L, a) + ss_stretch(L.gx, J, gx, gz[1], L, b + c)
end
"The load of σxx on ∂η vx at the vertex (i, k) (the part of `Qx` from the x-derivative of exx)."
@inline Base.@propagate_inbounds function ss_qxx(BWc, Sxx, i, k, nx, nz)
    s = zero(eltype(Sxx))
    for b in max(k - 1, 1):min(k, nz - 1), a in max(i - 1, 1):min(i, nx - 1)
        s += BWc[a, b] * Sxx[a, b]
    end
    return s / 4
end
"-𝔅ᵀ W σ at the vx point (i, k) stretched in `L`: the x part (∂ξ σxx and its B ∂η terms), the z part (C ∂η σxz)."
@inline Base.@propagate_inbounds function ss_rx(F, G, L, i, k, ::Type{T}) where {T}
    (; Sxx, Sxz) = F
    nx, nz = size(F.Qx)
    q = L.q
    X = ss_dcvT(a -> @inbounds(G.AWc[a, k] * Sxx[a, k]), i, nx, T) + ss_dvcT(b -> @inbounds(ss_qxx(q.BWc, Sxx, i, b, nx, nz)), k, nz, T)
    Z = ss_dvcT(b -> @inbounds(q.CWv[i, b] * Sxz[i, b]), k, nz, T)
    J = ss_mem(L, i, k)
    gx, gz = L.px[i], ss_zp(L, i, k, 0, 1)
    return -(ss_stretch(L.vxx, J, gx, gz[1], L, X) + ss_stretch(L.vxz, J, gz, gx[1], L, Z))
end
"-𝔅ᵀ W σ at the vz point (i, k) stretched in `L`: the x part (∂ξ σxz and its B ∂η terms), the z part (C ∂η σzz)."
@inline Base.@propagate_inbounds function ss_rz(F, G, L, i, k, ::Type{T}) where {T}
    (; Szz, Sxz) = F
    nx, nz = size(F.Qx)
    q = L.q
    X = ss_dvcT(a -> @inbounds(G.AWv[a, k] * Sxz[a, k]), i, nx, T) +
        ss_dcvT(b -> ss_pcvT(a -> ss_pcvT(c -> @inbounds(q.BWv[a, c] * Sxz[a, c]), b, nz), i, nx), k, nz, T)
    Z = ss_dcvT(b -> @inbounds(q.CWc[i, b] * Szz[i, b]), k, nz, T)
    J = ss_mem(L, i, k)
    gx, gz = L.pxc[i], ss_zp(L, i, k, 1, 0)
    return -(ss_stretch(L.vzx, J, gx, gz[1], L, X) + ss_stretch(L.vzz, J, gz, gx[1], L, Z))
end

# ------------------------------------------------------------------ 2D SH (curvilinear_staggered_sh.jl)

@inline Base.@propagate_inbounds sssh_exy(F, G, ::Nothing, i, k) = sssh_exy(F, G, i, k)
@inline Base.@propagate_inbounds sssh_exy(F, G, L, i, k) = (g = L.pxc[i]; ss_stretch(L.exy, ss_mem(L, i, k), g, ss_zp(L, i, k, 1, 0)[1], L, sssh_exy(F, G, i, k)))
@inline Base.@propagate_inbounds sssh_eyz(F, G, ::Nothing, i, k) = sssh_eyz(F, G, i, k)
@inline Base.@propagate_inbounds sssh_eyz(F, G, L, i, k) = (g = ss_zp(L, i, k, 0, 1); ss_stretch(L.eyz, ss_mem(L, i, k), g, L.px[i][1], L, sssh_eyz(F, G, i, k)))
"-𝔅ᵀ W σ at the vy point (i, k) (`nothing`: as `sssh_momentum!`; `L`: stretched, the x part ∂ξ σxy with its B ∂η terms, the z part C ∂η σyz)."
@inline Base.@propagate_inbounds function ss_ry(F, G, ::Nothing, i, k, ::Type{T}) where {T}
    nx, nz = size(F.Vy)
    return -(ss_dcvT(a -> @inbounds(G.AWxy[a, k] * F.Sxy[a, k]), i, nx, T) + ss_dcvT(b -> @inbounds(F.Qy[i, b]), k, nz, T))
end
@inline Base.@propagate_inbounds function ss_ry(F, G, L, i, k, ::Type{T}) where {T}
    (; Sxy, Syz) = F
    nx, nz = size(F.Vy)
    q = L.q
    X = ss_dcvT(a -> @inbounds(G.AWxy[a, k] * Sxy[a, k]), i, nx, T) + ss_dcvT(b -> @inbounds(ss_qyx(q.BWxy, Sxy, i, b, nx, nz)), k, nz, T)
    Z = ss_dcvT(b -> @inbounds(q.CWyz[i, b] * Syz[i, b]), k, nz, T)
    J = ss_mem(L, i, k)
    gx, gz = L.px[i], ss_zp(L, i, k, 0, 0)
    return -(ss_stretch(L.vyx, J, gx, gz[1], L, X) + ss_stretch(L.vyz, J, gz, gx[1], L, Z))
end
"The load of σxy on ∂η vy at the point (i, k) of kind (v, c) (the part of `Qy` from the x-derivative of exy)."
@inline Base.@propagate_inbounds function ss_qyx(BWxy, Sxy, i, k, nx, nz)
    s = zero(eltype(Sxy))
    for a in max(i - 1, 1):min(i, nx - 1)
        s += ss_pcvT(b -> @inbounds(BWxy[a, b] * Sxy[a, b]), k, nz)
    end
    return s / 2
end

# ------------------------------------------------------------------ 3D (curvilinear_staggered3d.jl)

@inline Base.@propagate_inbounds ss3_normal_strain(F, G, ::Nothing, i, j, k) = ss3_normal_strain(F, G, i, j, k)
"The normal strain rates of the cell (i, j, k) stretched in `L`, each along its axis."
@inline Base.@propagate_inbounds function ss3_normal_strain(F, G, L, i, j, k)
    exx, eyy, ezz = ss3_normal_strain(F, G, i, j, k)
    J = ss_mem(L, i, j, k)
    gx, gy, gz = L.pxc[i], L.pyc[j], ss_zp(L, i, j, k, 1, 1, 1)
    return ss_stretch(L.exx, J, gx, gy[1] + gz[1], L, exx), ss_stretch(L.eyy, J, gy, gx[1] + gz[1], L, eyy),
           ss_stretch(L.ezz, J, gz, gx[1] + gy[1], L, ezz)
end
@inline Base.@propagate_inbounds ss3_eyz(F, G, ::Nothing, i, j, k) = ss3_eyz(F, G, i, j, k)
@inline Base.@propagate_inbounds ss3_exz(F, G, ::Nothing, i, j, k) = ss3_exz(F, G, i, j, k)
@inline Base.@propagate_inbounds ss3_exy(F, G, ::Nothing, i, j, k) = ss3_exy(F, G, i, j, k)
"The shear strain rates of the edges stretched in `L`: each of their two derivatives along its axis."
@inline Base.@propagate_inbounds function ss3_eyz(F, G, L, i, j, k)
    a, b, c = ss3_eyz_terms(F, G, i, j, k)                     # (∂z vy; ∂y vz)
    J = ss_mem(L, i, j, k)
    gx, gy, gz = L.pxc[i], L.py[j], ss_zp(L, i, j, k, 1, 0, 0)
    return ss_stretch(L.eyzz, J, gz, gx[1] + gy[1], L, a) + ss_stretch(L.eyzy, J, gy, gx[1] + gz[1], L, b + c)
end
@inline Base.@propagate_inbounds function ss3_exz(F, G, L, i, j, k)
    a, b, c = ss3_exz_terms(F, G, i, j, k)                     # (∂z vx; ∂x vz)
    J = ss_mem(L, i, j, k)
    gx, gy, gz = L.px[i], L.pyc[j], ss_zp(L, i, j, k, 0, 1, 0)
    return ss_stretch(L.exzz, J, gz, gx[1] + gy[1], L, a) + ss_stretch(L.exzx, J, gx, gy[1] + gz[1], L, b + c)
end
@inline Base.@propagate_inbounds function ss3_exy(F, G, L, i, j, k)
    a, b, c, d = ss3_exy_terms(F, G, i, j, k)                  # (∂y vx; ∂x vy)
    J = ss_mem(L, i, j, k)
    gx, gy, gz = L.px[i], L.py[j], ss_zp(L, i, j, k, 0, 0, 1)
    return ss_stretch(L.exyy, J, gy, gx[1] + gz[1], L, a + b) + ss_stretch(L.exyx, J, gx, gy[1] + gz[1], L, c + d)
end
# The parts of the loads Q (`ssbp3_q!`) at the point (i, j, k) from the x- and y-derivatives of the normal and shear strains
"Qx (y-edges): from exx (σxx) and from exy (σxy)."
@inline Base.@propagate_inbounds function ss3_qx(q, F, i, j, k, nx, ny, nz)
    (; Sxx, Sxy) = F
    s, r = zero(eltype(Sxx)), zero(eltype(Sxx))
    for b in max(k - 1, 1):min(k, nz - 1)
        for a in max(i - 1, 1):min(i, nx - 1)
            s += q.BxWc[a, j, b] * Sxx[a, j, b]
        end
        r += ss_pcvT(a -> @inbounds(q.ByWz[i, a, b] * Sxy[i, a, b]), j, ny)
    end
    return s / 4, r / 2
end
"Qy (x-edges): from eyy (σyy) and from exy (σxy)."
@inline Base.@propagate_inbounds function ss3_qy(q, F, i, j, k, nx, ny, nz)
    (; Syy, Sxy) = F
    s, r = zero(eltype(Syy)), zero(eltype(Syy))
    for b in max(k - 1, 1):min(k, nz - 1)
        for a in max(j - 1, 1):min(j, ny - 1)
            s += q.ByWc[i, a, b] * Syy[i, a, b]
        end
        r += ss_pcvT(a -> @inbounds(q.BxWz[a, j, b] * Sxy[a, j, b]), i, nx)
    end
    return s / 4, r / 2
end
"-𝔅ᵀ W σ at the vx point (i, j, k) stretched in `L`: its x, y and z parts."
@inline Base.@propagate_inbounds function ss3_rx(F, G, L, i, j, k, ::Type{T}) where {T}
    (; Sxx, Sxy, Sxz) = F
    nx, ny, nz = size(Sxy, 1), size(Sxy, 2), size(Sxz, 3)
    q = L.q
    X = ss_dcvT(a -> @inbounds(G.AxWc[a, j, k] * Sxx[a, j, k]), i, nx, T) + ss_dvcT(b -> @inbounds(ss3_qx(q, F, i, j, b, nx, ny, nz)[1]), k, nz, T)
    Y = ss_dvcT(a -> @inbounds(G.AyWz[i, a, k] * Sxy[i, a, k]), j, ny, T) + ss_dvcT(b -> @inbounds(ss3_qx(q, F, i, j, b, nx, ny, nz)[2]), k, nz, T)
    Z = ss_dvcT(b -> @inbounds(q.CWy[i, j, b] * Sxz[i, j, b]), k, nz, T)
    J = ss_mem(L, i, j, k)
    gx, gy, gz = L.px[i], L.pyc[j], ss_zp(L, i, j, k, 0, 1, 1)
    return -(ss_stretch(L.vxx, J, gx, gy[1] + gz[1], L, X) + ss_stretch(L.vxy, J, gy, gx[1] + gz[1], L, Y) +
             ss_stretch(L.vxz, J, gz, gx[1] + gy[1], L, Z))
end
"-𝔅ᵀ W σ at the vy point (i, j, k) stretched in `L`."
@inline Base.@propagate_inbounds function ss3_ry(F, G, L, i, j, k, ::Type{T}) where {T}
    (; Syy, Sxy, Syz, Sxz) = F
    nx, ny, nz = size(Sxy, 1), size(Sxy, 2), size(Sxz, 3)
    q = L.q
    Y = ss_dcvT(a -> @inbounds(G.AyWc[i, a, k] * Syy[i, a, k]), j, ny, T) + ss_dvcT(b -> @inbounds(ss3_qy(q, F, i, j, b, nx, ny, nz)[1]), k, nz, T)
    X = ss_dvcT(a -> @inbounds(G.AxWz[a, j, k] * Sxy[a, j, k]), i, nx, T) + ss_dvcT(b -> @inbounds(ss3_qy(q, F, i, j, b, nx, ny, nz)[2]), k, nz, T)
    Z = ss_dvcT(b -> @inbounds(q.CWx[i, j, b] * Syz[i, j, b]), k, nz, T)
    J = ss_mem(L, i, j, k)
    gx, gy, gz = L.pxc[i], L.py[j], ss_zp(L, i, j, k, 1, 0, 1)
    return -(ss_stretch(L.vyx, J, gx, gy[1] + gz[1], L, X) + ss_stretch(L.vyy, J, gy, gx[1] + gz[1], L, Y) +
             ss_stretch(L.vyz, J, gz, gx[1] + gy[1], L, Z))
end
"-𝔅ᵀ W σ at the vz point (i, j, k) stretched in `L`."
@inline Base.@propagate_inbounds function ss3_rz(F, G, L, i, j, k, ::Type{T}) where {T}
    (; Szz, Syz, Sxz, Sxy) = F
    nx, ny, nz = size(Sxy, 1), size(Sxy, 2), size(Sxz, 3)
    q = L.q
    X = ss_dvcT(a -> @inbounds(G.AxWy[a, j, k] * Sxz[a, j, k]), i, nx, T) +
        ss_dcvT(b -> ss_pcvT(a -> ss_pcvT(c -> @inbounds(q.BxWy[a, j, c] * Sxz[a, j, c]), b, nz), i, nx), k, nz, T)
    Y = ss_dvcT(a -> @inbounds(G.AyWx[i, a, k] * Syz[i, a, k]), j, ny, T) +
        ss_dcvT(b -> ss_pcvT(a -> ss_pcvT(c -> @inbounds(q.ByWx[i, a, c] * Syz[i, a, c]), b, nz), j, ny), k, nz, T)
    Z = ss_dcvT(b -> @inbounds(q.CWc[i, j, b] * Szz[i, j, b]), k, nz, T)
    J = ss_mem(L, i, j, k)
    gx, gy, gz = L.pxc[i], L.pyc[j], ss_zp(L, i, j, k, 1, 1, 0)
    return -(ss_stretch(L.vzx, J, gx, gy[1] + gz[1], L, X) + ss_stretch(L.vzy, J, gy, gx[1] + gz[1], L, Y) +
             ss_stretch(L.vzz, J, gz, gx[1] + gy[1], L, Z))
end

# ------------------------------------------------------------------ the regions and the launches

"""
The launch ranges of the stages with a PML (`ssbp_launch!`): per level of a stage (`tfs_level` + 1; MPI: the own nodes ± the
level, one process: the whole grid) the plain ranges `(lo, ndr)` of the vertices `v` and of the cells `c` (the stages without
a PML version), and the regions `((lo, ndr, L), …)` of the momentum kernels `m` and of the strain kernels on the vertices `s`
and on the cells `sc`: the interior (`L = nothing`) and the layers (`L`: the profiles, the memory variables, `lo` their origin).
"""
struct SSPML{V,M,S}
    v::V
    c::V
    m::M
    s::S
    sc::S
end
"The stage with the PML terms of a stage `f` (`ssbp_launch!` with `SSPML`)."
ss_pmlf(::typeof(ssbp_momentum!)) = ssbp_momentum_pml!
ss_pmlf(::typeof(ssbp_stress!)) = ssbp_stress_pml!
ss_pmlf(::typeof(ssbp_strain!)) = ssbp_strain_pml!
ss_pmlf(::typeof(ssbp_tti_cells!)) = ssbp_tti_cells_pml!
ss_pmlf(::typeof(sssh_momentum!)) = sssh_momentum_pml!
ss_pmlf(::typeof(sssh_stress!)) = sssh_stress_pml!
ss_pmlf(::typeof(sssh_strain!)) = sssh_strain_pml!
ss_pmlf(::typeof(ssbp3_momentum!)) = ssbp3_momentum_pml!
ss_pmlf(::typeof(ssbp3_stress!)) = ssbp3_stress_pml!
ss_pmlf(::typeof(ssbp3_strain!)) = ssbp3_strain_pml!
ss_pmlf(::typeof(ssac_momentum!)) = ssac_momentum_pml!
ss_pmlf(::typeof(ssac_pressure!)) = ssac_pressure_pml!
ss_pmlf(::typeof(ssac3_momentum!)) = ssac3_momentum_pml!
ss_pmlf(::typeof(ssac3_pressure!)) = ssac3_pressure_pml!
const SS_PML_M = Union{typeof(ssbp_momentum!),typeof(sssh_momentum!),typeof(ssbp3_momentum!),typeof(ssac_momentum!),typeof(ssac3_momentum!)}
const SS_PML_S = Union{typeof(ssbp_stress!),typeof(ssbp_strain!),typeof(ssbp_tti_cells!),typeof(sssh_stress!),typeof(sssh_strain!),
                       typeof(ssbp3_stress!),typeof(ssbp3_strain!),typeof(ssac_pressure!),typeof(ssac3_pressure!)}
ssbp_launch!(backend, f, args, nd, R::SSPML, cells) = foreach_cell!(backend, f, args, (cells ? R.c : R.v)[tfs_level(f)+1]...)
ssbp_launch!(backend, f::SS_PML_M, args, nd, R::SSPML, cells) = foreach_region!(backend, ss_pmlf(f), args, R.m[tfs_level(f)+1])
ssbp_launch!(backend, f::SS_PML_S, args, nd, R::SSPML, cells) = foreach_region!(backend, ss_pmlf(f), args, (cells ? R.sc : R.s)[tfs_level(f)+1])

"""
    pml = ssbp_pml(O, na, ratio, fcut, dtT)

The PML of the operators `O` (`absorber = :pml`: `ratio` = 0, `:mpml`: the M-PML ratio) in layers of `na` nodes at the sides
and the bottom, for sources up to `fcut` Hz and the time step `dtT`: the launch ranges `R` (`SSPML`) and the memory variables
`state` (checkpoints). The profiles (d, α, 1/κ) of `cfs_profile` per axis at the nodes and between them: x (and y) from the
node coordinates, both ends; z (the bottom only) at the height of each point above the lowest node of the bottom (`ss_zp`),
with the layer up to the lowest node of the row na + 1.
"""
function ssbp_pml(O, na, ratio, fcut, dtT)
    (; N, nd, off, gsz, gax, Zm, par, pmlmem) = O
    FT = typeof(dtT)
    na >= 4 || error("sbp = :staggered: the PML needs na >= 4 nodes, got na = $na")
    all(d -> gsz[d] >= 2na + 3, 1:N-1) && gsz[N] >= na + 3 ||
        error("sbp = :staggered: the mesh ($(join(gsz, " × ")) nodes) is too small for a PML of na = $na nodes (sides and bottom)")
    prof(x, h, L, top) = (c = cfs_profile(x, h, L, na, fcut; top); (c[1], c[2], 1 / c[3]))
    function axis(x)                                     # (positions in km from the first node; both ends)
        hl, hr, L = x[na+1], x[end] - x[end-na], x[end]
        f(y) = y <= hl ? prof(y, hl, 1e9, true) : prof(y, hr, L, false)
        return f.(x), f.((x[1:end-1] .+ x[2:end]) ./ 2)
    end
    # (z: the heights of the nodes of the rows 1:na+1 above the lowest node of the bottom, km; the top of the layer: the lowest
    # node of the row na + 1. From the whole mesh: the same on every process)
    cols = ntuple(_ -> Colon(), N - 1)
    size(Zm) == nd || error("ssbp_pml: the node heights are not those of the window")
    zmin = -cv_max(par, -minimum(Zm[cols..., 1]))
    # (a curved bottom: the layer under its higher parts is cut short; decided from the whole mesh, told by rank 0)
    dzb, drow = cv_max(par, maximum(Zm[cols..., 1])) - zmin, -cv_max(par, -minimum(Zm[cols..., 2] .- Zm[cols..., 1]))
    dzb > 1e-3 * drow && (par === nothing || par.me == 0) &&
        @warn @sprintf("absorber = :%s: the bottom of the mesh is not flat (its nodes span %.4g m): the bottom layer of the PML is matched only to a flat bottom, and its reflections rise to several percent (below 1 %% on a flat one). Make the deep rows flat (e.g. `curvilinear_mesh`)",
                       ratio == 0 ? "pml" : "mpml", dzb)
    ht =(-cv_max(par, -minimum(Zm[cols..., na+1])) - zmin) / 1e3
    zprof = (; zh=O.dev(FT.((Zm[cols..., 1:na+1] .- zmin) ./ 1e3)), zt=FT(ht), zit=FT(1 / ht),
             zd=FT(cfs_profile(0.0, ht, 1e9, na, fcut)[1]), za=FT(cfs_profile(ht, ht, 1e9, na, fcut)[2]))
    hax = ntuple(d -> axis((gax[d] .- gax[d][1]) ./ 1e3), N - 1)
    dev(v) = O.dev([FT.(t) for t in v])
    # (the window of this process: nodes off+1:off+nd, the points between nodes off+1:off+nd-1)
    win(a, d) = (dev(a[1][off[d]+1:off[d]+nd[d]]), dev(a[2][off[d]+1:off[d]+nd[d]-1]))
    px, pxc = win(hax[1], 1)
    prof_ = merge(N == 3 ? (; px, pxc, py=win(hax[2], 2)[1], pyc=win(hax[2], 2)[2]) : (; px, pxc), zprof)
    # the layers (global node ranges): x-sides over the whole y and depth; 3D: y-sides between them; the bottom between the
    # sides; the interior. A side layer from the node na + 1 inwards is undamped, but the point between the nodes na and
    # na + 1 (right: nx - na and nx - na + 1) is damped: the right layer starts at node nx - na
    side(n) = (1:na, n-na:n, na+1:n-na-1)
    X, Z = side(gsz[1]), (1:na, na+1:gsz[N])
    Y = N == 3 ? side(gsz[2]) : nothing
    layers = N == 3 ? ((X[1], 1:gsz[2], 1:gsz[3]), (X[2], 1:gsz[2], 1:gsz[3]), (X[3], Y[1], 1:gsz[3]), (X[3], Y[2], 1:gsz[3]), (X[3], Y[3], Z[1])) :
             ((X[1], 1:gsz[2]), (X[2], 1:gsz[2]), (X[3], Z[1]))
    inner = N == 3 ? (X[3], Y[3], Z[2]) : (X[3], Z[2])
    # (local: within the window; empty where none of a layer is)
    function loc(r)
        a = ntuple(d -> max(first(r[d]) - off[d], 1), N)
        b = ntuple(d -> min(last(r[d]) - off[d], nd[d]), N)
        return ntuple(d -> b[d] >= a[d] ? a[d] - 1 : 0, N), ntuple(d -> max(b[d] - a[d] + 1, 0), N)
    end
    mems(names, ndr) = NamedTuple{names}(ntuple(_ -> O.z(ndr...), length(names)))
    common(lo) = merge((; lo, dt=dtT, p=FT(ratio)), prof_)
    lay = map(loc, layers)
    mm, ms = map(((_, ndr),) -> mems(pmlmem.m, ndr), lay), map(((_, ndr),) -> mems(pmlmem.s, ndr), lay)
    Lm = map(((lo, _), m) -> merge(common(lo), m, (; q=O.G.Gq)), lay, mm)
    Ls = map(((lo, _), m) -> merge(common(lo), m), lay, ms)
    # per level: the plain ranges (MPI: `O.own`), the regions within them
    lev = O.own === nothing ? ntuple(_ -> ((map(zero, nd), nd), (map(zero, nd), nd .- 1)), TFS_H) :
          ntuple(l -> (O.own.v[l], O.own.c[l]), TFS_H)
    function cut((lo, ndr), (rl, rn))
        a, b = max.(lo, rl), min.(lo .+ ndr, rl .+ rn)
        return a, max.(b .- a, 0)
    end
    regions(r, pay) = ((cut(loc(inner), r)..., nothing), map((l, P) -> (cut(l, r)..., P), lay, pay)...)
    R = SSPML(map(first, lev), map(last, lev), map(l -> regions(l[1], Lm), lev), map(l -> regions(l[1], Ls), lev),
              map(l -> regions(l[2], Ls), lev))
    return (; R, state=(Iterators.flatten(map(values, mm))..., Iterators.flatten(map(values, ms))...))
end

# ------------------------------------------------------------------ the guard

"Kinetic energies after the last source term above this many times the reference stop a simulation with a PML."
const SS_PML_GROWTH = 100.0
"""
The guard of the PML (no proof of stability; the tests measure where it is stable): after the last source term (`g.tact`)
the energy cannot grow, and the kinetic energy (Σ M v², `ss_kinetic`) not above it. The reference `g.E` is the largest
kinetic energy (over the own unknowns of all processes, at the checks of `ssbp_progress`, every `P.every` steps) up to the
first check after `g.tact`, frozen from then on (`g.frozen`; both in the checkpoints): a later kinetic energy above
`SS_PML_GROWTH` times it is an instability of the layers, an error. (A running maximum would follow a slow exponential
growth.) A growth that reaches Inf or NaN earlier stops the simulation in `ssbp_progress`.
"""
function ss_pml_guard(g, P, it)
    e = cv_sum(P.par, sum(map((V, iM) -> Float64(ss_kinetic(ss_owned(V, P.ownr), ss_owned(iM, P.ownr))), P.vel, g.iM)))
    t = P.tbeg + it * P.dt
    if g.frozen[]
        e > SS_PML_GROWTH * g.E[] &&
            error(@sprintf("curvilinear grid: the PML (absorber = :%s, experimental) became unstable: at t = %.4g s, after the last source term (%.4g s), the kinetic energy is %.3g times its value then%s; use absorber = :cerjan",
                           g.absorber, t, g.tact, e / g.E[], ss_dt_hint(P)))
    else
        g.E[] = max(g.E[], e)
        g.frozen[] = t > g.tact && g.E[] > 0
    end
    return nothing
end
"Σ v² M (twice the kinetic energy) of the velocities `V` with their inverse masses `iM` (Born, `Tan`: of the values)."
ss_kinetic(V, iM) = sum(Broadcast.instantiate(Broadcast.broadcasted(ss_mv2, V, iM)))         # (lazy: no array; also on GPUs)
@inline ss_mv2(v, iM) = abs2(value(v)) / value(iM)
"The state of the guard `g` in a checkpoint (`nothing`: no PML), and back (`ss_guard_restore!`)."
ss_guard_state(::Nothing) = nothing
ss_guard_state(g) = (g.E[], g.frozen[])
ss_guard_restore!(g, (E, frozen)) = (g.E[] = E; g.frozen[] = frozen; nothing)
"""
The time after which no source term is above 1e-3 of the peak of its source: the point sources (their amplitudes per step,
`amp_f(n)`, `amp_m(n)`), and the incoming wave of a teleseismic wave in its box (`TS.info.tend`).
"""
function ss_sources_end(amp_f, nf, amp_m, nm, nt, tbeg, dt, TS)
    function last_step(row)
        a = map(row, 1:nt)
        m = maximum(abs, a; init=0.0)
        return m > 0 ? something(findlast(x -> abs(x) > 1e-3 * m, a), 0) : 0
    end
    its = max(maximum(n -> last_step(amp_f(n)), 1:nf; init=0), maximum(n -> last_step(amp_m(n)), 1:nm; init=0))
    t = tbeg + (its + 1) * dt
    return TS === nothing ? t : max(t, TS.info.tend)
end
