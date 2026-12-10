# Teleseismic plane waves on the staggered SBP 2/1 grid (`sbp = :staggered`, 2D P-SV): total-field / scattered-field
# injection along a box, as on the collocated grid (curvilinear_teleseismic.jl), with the same layered background and tables.
# The box holds the total field, the outside only the scattered one: with χ = 1 for the unknowns in the box (vertices and vx:
# columns i1:i2, rows ≥ kB; cells and vz: columns i1:i2-1, rows ≥ kB) the stored field is q = u - (1 - χ) f, f the incoming
# field, and the updates get the source terms
#     v += dt M⁻¹(-𝔅ᵀ W)[(χ_t - χ_s) σ_inc(tₙ)],     σ += dt C 𝔅[(χ_t - χ_s) v_inc(tₙ₊½)]
# (χ_t at the updated unknown, χ_s at those of its stencil). The operator itself is unchanged: energy form, impedance terms and
# time step stay as they are. The source terms come from the solver's own kernels, run on scratch fields over strips of ±TFS_W
# nodes around the box boundary, in two passes: the incoming field at the unknowns outside the box (χ_s = 0) gives the terms of
# those inside (χ_t = 1), the field inside those outside (with the opposite sign). The strips (sides and bottom, not
# overlapping) are wider than the reach of the updates (TTI: 3 nodes), so the surface closures, the metric terms, the
# interface rows and the anisotropy of the corrections are exactly those of the solver.

"Half-width of the strips (nodes) around the box boundary: more than the reach of an update (TTI: 3 nodes)."
const TFS_W = 5
"Nodes between the strips and the sides or the bottom of the mesh (the impedance boundary; the sponge comes on top)."
const TFS_GAP = 5

"The model in the columns `ix` (× `jx` in 3D) of `N` dimensions: heights [m], (ρ, vp, vs, ε, δ, γ, θ, φ) (SI), elastic."
function tfs_columns(model, ix, jx, N, density_unit)
    Zw, f = model_columns(model, ix, jx, N)
    fz(k) = haskey(f, k) ? Float64.(f[k]) : zeros(size(Zw))
    ε, δ, γ, θ, φ = fz(:epsilon), fz(:delta), fz(:gamma), deg2rad.(fz(:tilt)), deg2rad.(fz(:azimuth))
    du = density_unit === :g_cm3 ? 1e3 : 1.0
    mat = [(Float64(f.rho[I]) * du, 1e3f.vp[I], 1e3f.vs[I], ε[I], δ[I], γ[I], θ[I], φ[I]) for I in CartesianIndices(Zw)]
    elastic(k) = haskey(f, k) ? .!isfinite.(f[k]) : trues(size(Zw))
    return 1e3 .* Zw, mat, elastic(:Qp) .& elastic(:Qs)
end

"""
The setup of a TeleseismicWave on the staggered SBP grid (`ops`: `ssbp_operators`): the background and its tables (as
`teleseismic_cv`), the strips around the box boundary, the points of the strips per grid (vx, vz, cells, vertices: index,
position in the tables, time offset, χ) and the scratch fields.
"""
function teleseismic_ssbp(w::TeleseismicWave, ops, model; absorber, na, dt, nt, tbeg, stf, density_unit, T::Type{FT}) where {FT}
    (; nx, nz, gx, Zm, rows, F, dev) = ops
    w.wave === :sh && error("sbp = :staggered: P-SV only (TeleseismicWave :p or :sv)")
    length(w.box) == 3 || error("TeleseismicWave: box needs 3 values in 2D")
    W = TFS_W
    # the box in nodes: columns with x in [xmin, xmax], the row nearest to zmin (`tf_background`)
    i1, i2 = something(findfirst(>=(1e3w.box[1] - 1e-6), gx), nx + 1), something(findlast(<=(1e3w.box[2] + 1e-6), gx), 0)
    margin = W + TFS_GAP + (absorber === :cerjan ? na : 0)
    (i1 > margin && i2 <= nx - margin) ||
        error("TeleseismicWave: the box must keep $margin nodes from the sides (sbp = :staggered: $W around its boundary, and the sponge)")
    i2 - i1 > 2W || error("TeleseismicWave: the box must be wider than $(2W + 1) nodes")
    columns(ix) = tfs_columns(model, ix, 1:1, 2, density_unit)
    # the background: the column at the outer edge of the left strip
    ir = i1 - W
    Zr, mr, _ = columns(ir:ir)
    bg = tf_background(w, vec(Zr), vec(mr), rows, has_anisotropy(model))
    (; zs, kB) = bg
    kB > margin || error("TeleseismicWave: the bottom of the box must keep $margin nodes from the bottom")
    kB + W < nz || error("TeleseismicWave: the box must reach deeper than $W rows below the surface")
    (; hz, zt, nreg, pv, tshift, τ0, dτ, tabs, flip, peak0) = tf_tables(w, bg, 2, false, gx, nothing, dt, nt, tbeg, stf, FT)
    # the strips (vertex ranges (lo, ndr), not overlapping): the sides down to the bottom strip, and the bottom strip
    R = (((i1 - W - 1, kB + W), (2W + 1, nz - kB - W)), ((i2 - W - 1, kB + W), (2W + 1, nz - kB - W)),
         ((i1 - W - 1, kB - W - 1), (i2 - i1 + 2W + 1, 2W + 1)))
    vertices = [(i, k) for (lo, ndr) in R for k in lo[2]+1:lo[2]+ndr[2] for i in lo[1]+1:lo[1]+ndr[1]]
    # the model along the strips: the layered background (elastic, solid, flat surface)
    ix = i1-W:i2+W
    _, mat, elastic = columns(ix)
    for (i, k) in vertices
        q = i - first(ix) + 1
        elastic[q, k] || error("TeleseismicWave: the model must be elastic (no Qp, Qs) along the box boundary")
        mat[q, k][3] > 0 || error("TeleseismicWave: fluids (vs = 0) only inside the box, not along its boundary")
        k == nz && abs(Zm[i, nz] - zs) > 1e-3 * hz &&
            error("TeleseismicWave: the free surface must be flat along the box boundary (at the height of the column $ir outside it)")
        tf_layered(bg, mat[q, k], zs - Zm[i, k], hz) ||
            error("TeleseismicWave: the model must be horizontally layered along the box boundary (it differs at the node $((i, k)))")
    end
    # the points of the strips per grid: (i, k), the position in the table columns (depth), the time offset (horizontal
    # position, delays; Float64 on the host), χ. Grids: offsets of (x, z) from the vertices (0: vertex, 1: cell) and sizes
    zr = view(zt, 1:nreg)
    function points(sx, sz)
        P = (i=Int32[], k=Int32[], d=Float64[], off=Float64[], χ=Int8[])
        for (i, k) in vertices
            (i + sx <= nx && k + sz <= nz) || continue
            x = (gx[i] + gx[i+sx]) / 2
            z = (Zm[i, k] + Zm[i+sx, k] + Zm[i, k+sz] + Zm[i+sx, k+sz]) / 4
            push!(P.i, i); push!(P.k, k); push!(P.d, tf_frac(zr, zs - z)); push!(P.off, tshift + pv[1] * x + τ0)
            push!(P.χ, i1 <= i <= i2 - sx && k >= kB)
        end
        return P
    end
    Sh = (; x=points(0, 1), z=points(1, 0), c=points(1, 1), v=points(0, 0))
    # at rest at the start: the incoming velocities zero in the box
    ins(P) = findall(==(1), P.χ)
    tf_check_start(tabs, (:Vx, :Vz), [Sh.x.d[ins(Sh.x)]; Sh.z.d[ins(Sh.z)]], [Sh.x.off[ins(Sh.x)]; Sh.z.off[ins(Sh.z)]], tbeg, dτ, peak0)
    # (the delays in table steps, split: `tf_steps`)
    S = map(Sh) do P
        o = tf_steps.(P.off ./ dτ, FT)
        (; i=dev(P.i), k=dev(P.k), d=dev(FT.(P.d)), oi=dev(first.(o)), of=dev(last.(o)), χ=dev(P.χ))
    end
    # the scratch fields (no memory variables: the strips are elastic), two sets: the passes with the incoming field outside
    # the box (χs = 0) and inside, in the same launches
    ks = filter(k -> !(k in (:R11, :R22, :R12, :Hxz)), keys(F))
    Fi, Fj = (NamedTuple{ks}(map(k -> zero(getfield(F, k)), ks)) for _ in 1:2)
    reg(cells) = Tuple((lo, cells ? max.(min.(ndr, (nx, nz) .- 1 .- lo), 0) : ndr, Int32(s)) for s in 0:1 for (lo, ndr) in R)
    sets = TFSets((Fi, Fj), reg(false), reg(true))
    tab = map(dev, tabs)
    n = map(P -> length(P.i), S)
    grp(names, P) = (map(k -> Fi[k], names), map(k -> Fj[k], names), map(k -> tab[k], names), map(k -> flip[k], names), P)
    add(names, P) = (map(k -> F[k], names), map(k -> Fi[k], names), map(k -> Fj[k], names), P)
    rst(names, P) = (map(k -> Fi[k], names), map(k -> Fj[k], names), P)
    cs, vs = (:Sxx, :Szz), (:Sxz,)
    momentum = (fill=(grp(cs, S.c), grp(vs, S.v)), nfill=max(n.c, n.v), add=(add((:Vx,), S.x), add((:Vz,), S.z)),
                reset=(rst(cs, S.c), rst(vs, S.v)), nadd=max(n...))
    stress = (fill=(grp((:Vx,), S.x), grp((:Vz,), S.z)), nfill=max(n.x, n.z), add=(add(cs, S.c), add(vs, S.v)),
              reset=(rst((:Vx,), S.x), rst((:Vz,), S.z)), nadd=max(n...))
    return (; F, Fi, sets, momentum, stress, G=ops.G, nd=(nx, nz), R, S, n, tab, flip, dτ,
            info=(; layers=bg.L, zs, kB, i1, i2, p=pv, tshift, τ0, zt=collect(zr)))
end

"""
TF/SF: the incoming field at the time `τ` (table steps, `tf_steps`) at the point `n` of each of the `groups` (arrays of the
pass with the incoming field outside the box, of the pass with it inside, tables, signs, points `S`): into the arrays of
the pass of its χ, zero into the others.
"""
Base.@propagate_inbounds function tfs_fill!(groups, τ, n)
    map(g -> tfs_fill1!(g..., τ, n), groups)
    return nothing
end
Base.@propagate_inbounds function tfs_fill1!(A0s, A1s, tabs, flips, S, τ, n)
    n <= length(S.i) || return nothing
    i, k = S.i[n], S.k[n]
    out = S.χ[n] == 0
    d, f = S.d[n], tf_sub(τ, (S.oi[n], S.of[n]))
    map(A0s, A1s, tabs, flips) do A0, A1, tab, s
        v = s * tf_interp(tab, d, f)
        @inbounds A0[i, k] = out ? v : zero(v)
        @inbounds A1[i, k] = out ? zero(v) : v
        return nothing
    end
    return nothing
end
"""
TF/SF: add the scratch updates to the fields at the point `n` of each of the groups `adds` (fields, scratch of both passes,
points): inside the box those of the pass with the incoming field outside, outside those of the other pass (subtracted);
reset the scratch there and that of the sources, `resets` (scratch of both passes, points).
"""
Base.@propagate_inbounds function tfs_add!(adds, resets, n)
    map(g -> tfs_add1!(g..., n), adds)
    map(g -> tfs_reset1!(g..., n), resets)
    return nothing
end
Base.@propagate_inbounds function tfs_add1!(Bs, A0s, A1s, S, n)
    n <= length(S.i) || return nothing
    i, k = S.i[n], S.k[n]
    ins = S.χ[n] == 1
    map(Bs, A0s, A1s) do B, A0, A1
        @inbounds B[i, k] += ins ? A0[i, k] : -A1[i, k]
        @inbounds A0[i, k] = zero(eltype(A0))
        @inbounds A1[i, k] = zero(eltype(A1))
        return nothing
    end
    return nothing
end
Base.@propagate_inbounds function tfs_reset1!(A0s, A1s, S, n)
    n <= length(S.i) || return nothing
    i, k = S.i[n], S.k[n]
    map((A0, A1) -> (@inbounds A0[i, k] = zero(eltype(A0)); @inbounds A1[i, k] = zero(eltype(A1)); nothing), A0s, A1s)
    return nothing
end

"The TF/SF source terms of the momentum update: the incoming stresses at the time `t` [s]. Both passes in each launch."
function tfs_momentum!(backend, TS, t, dtT)
    τ = tf_steps(t / TS.dτ, typeof(dtT))
    foreach_item!(backend, tfs_fill!, (TS.momentum.fill, τ), TS.momentum.nfill)
    ssbp_momentum_on!(backend, TS.Fi, TS.G, dtT, false, TS.nd, TS.sets)
    foreach_item!(backend, tfs_add!, (TS.momentum.add, TS.momentum.reset), TS.momentum.nadd)
end
"The TF/SF source terms of the stress update: the incoming velocities at the time `t` [s]."
function tfs_stress!(backend, TS, t, dtT)
    τ = tf_steps(t / TS.dτ, typeof(dtT))
    foreach_item!(backend, tfs_fill!, (TS.stress.fill, τ), TS.stress.nfill)
    ssbp_stress_on!(backend, TS.Fi, TS.G, nothing, dtT, TS.nd, TS.sets)
    foreach_item!(backend, tfs_add!, (TS.stress.add, TS.stress.reset), TS.stress.nadd)
end

# ------------------------------------------------------------------ 3D
# The same source terms on the 3D grid. Kinds of unknowns t = (tx, ty, tz) (1: between two nodes): vx (0, 1, 1), vy (1, 0, 1),
# vz (1, 1, 0), cells (1, 1, 1), σyz (1, 0, 0), σxz (0, 1, 0), σxy (0, 0, 1); χ = 1 for i1 ≤ i ≤ i2 - tx, j1 ≤ j ≤ j2 - ty,
# k ≥ kB. The terms (they reach 2 nodes) are computed within ±TFS_R nodes of the box boundary, in five node regions that do
# not overlap (`R`: the sides in x down to the bottom region, the sides in y between them, the bottom region); the model is
# checked within ±TFS_W, as in 2D. Strips of scratch fields as in 2D would cost as much memory as the solution; instead each
# region gets windows (`TFWindow`) of the scratch fields on the nodes within TFS_H of it (B): the incoming field is set on B
# (zero further than TFS_S from the box boundary), the updates run on the nodes within TFS_H - 1 (K: every stage of an update
# reads the next nodes), so they are exact in the region itself, where they are added to the fields. The regions take their
# turns on the same storage: the scratch memory is that of the largest window.
# `scratch = :full`: one window of the whole grid for all regions (the strips of 2D; a check of the windows).

"Half-width of the regions (3D, nodes) around the box boundary in which the source terms are computed (they reach 2)."
const TFS_R = 3
"Nodes around a region whose incoming field its source terms need (with random numbers in the stage arrays of the scratch,
rows not flat and TTI: exact with 3, not with 2)."
const TFS_H = 3
"The incoming field (3D) is set on the nodes within this distance of the box boundary (zero further away): those that reach
the other side."
const TFS_S = 3

"""
    TFWindow(parent, lo, ext, off, dims)

A window onto an array of size `dims` (a grid of the solver), stored in the vector `parent` from the offset `off` with the
extent `ext`: the index `I` is `parent[off + 1 + Σ (I - lo - 1) st]` with the strides `st = (1, ext[1], ext[1] ext[2])`.
Only the indices of the window (`lo .+ 1` to `lo .+ ext`) may be used; they are checked unless `@inbounds`. The kernels of
the solver run on such windows unchanged (`size` is that of the grid). Windows of several regions share a storage (`tfw_at`).
"""
struct TFWindow{T,N,A<:AbstractVector{T}} <: AbstractArray{T,N}
    parent::A
    lo::NTuple{N,Int32}
    ext::NTuple{N,Int32}
    off::Int32
    dims::NTuple{N,Int32}
end
Base.size(W::TFWindow) = map(Int, W.dims)
Base.IndexStyle(::Type{<:TFWindow}) = IndexCartesian()
@inline tfw_strides(e::NTuple{3,Int32}) = (1, Int(e[1]), Int(e[1]) * Int(e[2]))
@inline tfw_index(W, I) = Int(W.off) + 1 + sum(map((i, lo, st) -> (i - Int(lo) - 1) * st, I, W.lo, tfw_strides(W.ext)))
@inline tfw_inside(W, I) = all(map((i, lo, e) -> Int(lo) < i <= Int(lo) + Int(e), I, W.lo, W.ext))
Base.@propagate_inbounds function Base.getindex(W::TFWindow{T,N}, I::Vararg{Int,N}) where {T,N}
    @boundscheck tfw_inside(W, I) || throw(BoundsError(W, I))
    return W.parent[tfw_index(W, I)]
end
Base.@propagate_inbounds function Base.setindex!(W::TFWindow{T,N}, v, I::Vararg{Int,N}) where {T,N}
    @boundscheck tfw_inside(W, I) || throw(BoundsError(W, I))
    W.parent[tfw_index(W, I)] = v
    return W
end
Base.@propagate_inbounds Base.getindex(W::TFWindow{T,N}, I::CartesianIndex{N}) where {T,N} = W[Tuple(I)...]
Base.@propagate_inbounds Base.setindex!(W::TFWindow{T,N}, v, I::CartesianIndex{N}) where {T,N} = (W[Tuple(I)...] = v; W)
Adapt.adapt_structure(to, W::TFWindow) = TFWindow(Adapt.adapt(to, W.parent), W.lo, W.ext, W.off, W.dims)
"The window `W` moved to `w = (lo, ext, off)` of the same storage."
@inline tfw_at(W::TFWindow, w) = TFWindow(W.parent, w[1], w[2], w[3], W.dims)

"""
A window of `A` (indices of the grid) on the nodes `B` (first and last node) with the strides of the extent `e`, in `parent`
from the offset `off`.
"""
tfs_window(parent, A, B, e, off=0) = TFWindow(parent, Int32.(B[1] .- 1), Int32.(e), Int32(off), Int32.(size(A)))
"The window spec `(lo, ext, off)` of the nodes `B` (first and last node) at the offset `off` (`tfw_at`)."
tfw_spec(B, off) = (Int32.(B[1] .- 1), Int32.(B[2] .- B[1] .+ 1), Int32(off))

"""
The setup of a TeleseismicWave on the 3D staggered SBP grid (`ops`: `ssbp3_operators`): the background and its tables (as
`teleseismic_cv`), the regions around the box boundary, the windows of the scratch fields (`scratch = :strips`, or `:full`)
and of the depths of the nodes, the time offsets per column and kind of unknown.
"""
function teleseismic_ssbp3(w::TeleseismicWave, ops, model; absorber, na, dt, nt, tbeg, stf, density_unit, T::Type{FT},
                           scratch=:strips) where {FT}
    (; nx, ny, nz, gx, gy, Zm, rows, F, dev, z) = ops
    length(w.box) == 5 || error("TeleseismicWave: box needs 5 values in 3D")
    scratch in (:strips, :full) || error("TeleseismicWave: scratch = :strips or :full")
    W, H, Wr = TFS_W, TFS_H, TFS_R
    # the box in nodes: columns with x in [xmin, xmax] and y in [ymin, ymax], the row nearest to zmin (`tf_background`)
    cols(g, a, b) = (something(findfirst(>=(1e3a - 1e-6), g), length(g) + 1), something(findlast(<=(1e3b + 1e-6), g), 0))
    (i1, i2), (j1, j2) = cols(gx, w.box[1], w.box[2]), cols(gy, w.box[3], w.box[4])
    margin = W + TFS_GAP + (absorber === :cerjan ? na : 0)
    (i1 > margin && i2 <= nx - margin && j1 > margin && j2 <= ny - margin) ||
        error("TeleseismicWave: the box must keep $margin nodes from the sides (sbp = :staggered: $W around its boundary, and the sponge)")
    (i2 - i1 > 2W && j2 - j1 > 2W) || error("TeleseismicWave: the box must be wider than $(2W + 1) nodes in x and y")
    # the background: the column at the outer corner of the regions
    ir, jr = i1 - W, j1 - W
    Zr, mr, _ = tfs_columns(model, ir:ir, jr:jr, 3, density_unit)
    bg = tf_background(w, vec(Zr), vec(mr), rows, has_anisotropy(model))
    (; zs, kB) = bg
    kB > margin || error("TeleseismicWave: the bottom of the box must keep $margin nodes from the bottom")
    kB + W < nz || error("TeleseismicWave: the box must reach deeper than $W rows below the surface")
    (; hz, zt, nreg, pv, tshift, τ0, dτ, tabs, flip, peak0) = tf_tables(w, bg, 3, false, gx, gy, dt, nt, tbeg, stf, FT)
    # the regions of half-width w (first and last node): the source terms in those of Wr, the checks of the model in those of W
    regions(w) = (((i1 - w, j1 - w, kB + w + 1), (i1 + w, j2 + w, nz)), ((i2 - w, j1 - w, kB + w + 1), (i2 + w, j2 + w, nz)),
                  ((i1 + w + 1, j1 - w, kB + w + 1), (i2 - w - 1, j1 + w, nz)), ((i1 + w + 1, j2 - w, kB + w + 1), (i2 - w - 1, j2 + w, nz)),
                  ((i1 - w, j1 - w, kB - w), (i2 + w, j2 + w, kB + w)))
    R, Rv = regions(Wr), regions(W)
    inR(I) = any(r -> all(r[1] .<= I .<= r[2]), Rv)
    # the model in the regions: the layered background (elastic, solid, flat surface), per plane of nodes in y
    for j in j1-W:j2+W
        _, mat, elastic = tfs_columns(model, i1-W:i2+W, j:j, 3, density_unit)
        for k in kB-W:nz, (q, i) in enumerate(i1-W:i2+W)
            inR((i, j, k)) || continue
            elastic[q, 1, k] || error("TeleseismicWave: the model must be elastic (no Qp, Qs) along the box boundary")
            mat[q, 1, k][3] > 0 || error("TeleseismicWave: fluids (vs = 0) only inside the box, not along its boundary")
            k == nz && abs(Zm[i, j, nz] - zs) > 1e-3 * hz &&
                error("TeleseismicWave: the free surface must be flat along the box boundary (at the height of the column $((ir, jr)) outside it)")
            tf_layered(bg, mat[q, 1, k], zs - Zm[i, j, k], hz) ||
                error("TeleseismicWave: the model must be horizontally layered along the box boundary (it differs at the node $((i, j, k)))")
        end
    end
    # per kind of unknown: the time offsets per column (horizontal position, delays; Float64 on the host, then FT), χ (the
    # box: i1, i2 - tx, j1, j2 - ty, kB); the position in the table columns from the depth (the mean of the nodes around)
    zr = view(zt, 1:nreg)
    mid(g) = (g[1:end-1] .+ g[2:end]) ./ 2
    ox = (tshift + τ0 .+ pv[1] .* gx, tshift + τ0 .+ pv[1] .* mid(gx))
    oy = (pv[2] .* gy, pv[2] .* mid(gy))
    steps(o) = (s = tf_steps.(o ./ dτ, FT); (dev(first.(s)), dev(last.(s))))       # (in table steps, split: `tf_steps`)
    kinds = (vx=(0, 1, 1), vy=(1, 0, 1), vz=(1, 1, 0), c=(1, 1, 1), x=(1, 0, 0), y=(0, 1, 0), z=(0, 0, 1))
    P = map(kinds) do t
        (oxi, oxf), (oyi, oyf) = steps(ox[t[1]+1]), steps(oy[t[2]+1])
        (; oxi, oxf, oyi, oyf, t=Int32.(t), box=Int32.((i1, i2 - t[1], j1, j2 - t[2], kB)))
    end
    # at rest at the start: the incoming velocities zero on the boundary of the box (where the wave comes in)
    depth(t, i, j, k) = zs - sum(Zm[a, b, c] for a in i:i+t[1], b in j:j+t[2], c in k:k+t[3]) / 2^sum(t)
    d0, o0 = Float64[], Float64[]
    for t in (kinds.vx, kinds.vy, kinds.vz), k in kB:nz-t[3], j in j1:j2-t[2], i in i1:i2-t[1]
        (k == kB || i in (i1, i2 - t[1]) || j in (j1, j2 - t[2])) || continue
        push!(d0, tf_frac(zr, depth(t, i, j, k))); push!(o0, ox[t[1]+1][i] + oy[t[2]+1][j])
    end
    tf_check_start(tabs, (:Vx, :Vy, :Vz), d0, o0, tbeg, dτ, peak0)
    # the parts: a window (B: first and last node), the nodes of the updates (K), the regions of its source terms
    nd = (nx, ny, nz)
    clip(lo, hi) = (max.(lo, 1), min.(hi, nd))
    parts = scratch === :full ? [((ntuple(_ -> 1, 3), nd), (ntuple(_ -> 1, 3), nd), R)] :
            [(clip(r[1] .- H, r[2] .+ H), clip(r[1] .- (H - 1), r[2] .+ (H - 1)), (r,)) for r in R]
    ext(B) = B[2] .- B[1] .+ 1
    # the scratch fields (no memory variables: the regions are elastic): the windows of all parts and of both passes (the
    # incoming field outside the box, χs = 0, and inside) in one storage per field, so that a launch takes them all
    ks = filter(k -> !(k in (:R11, :R22, :R33, :R23, :R13, :R12, :Hyz, :Hxz, :Hxy)), keys(F))
    o = cumsum([0; [prod(ext(B)) for (B, _, _) in parts]])
    L = o[end]
    store = NamedTuple{ks}(map(_ -> z(2L), ks))
    win(p, s) = tfw_spec(parts[p][1], s * L + o[p])
    B1 = parts[1][1]
    Fi = NamedTuple{ks}(map(k -> tfs_window(store[k], F[k], B1, ext(B1)), ks))      # (the part 1, χs = 0; `tfw_at` moves them)
    # the depths [m] of the nodes of the windows and the next ones (the unknowns between them), one storage
    Bds = [clip(B[1], B[2] .+ 1) for (B, _, _) in parts]
    od = cumsum([0; map(b -> prod(ext(b)), Bds)])
    Dp = tfs_window(dev(FT.(reduce(vcat, [vec(zs .- Zm[map(:, Bd...)...]) for Bd in Bds]))), Zm, Bds[1], ext(Bds[1]))
    # the regions of the launches (first node - 1, size, payload): the fill on the windows (both passes), the updates on the
    # nodes K (both passes; cells: one fewer at the sides of the mesh), the add on the windows (both passes at once)
    np, ps = length(parts), Tuple(Iterators.product(1:length(parts), 0:1))
    cellsof(lo, n) = max.(min.(n, nd .- 1 .- lo), 0)
    fillreg = map(((p, s),) -> (parts[p][1][1] .- 1, ext(parts[p][1]), (win(p, s), tfw_spec(Bds[p], od[p]), s == 1)), ps)
    sets = TFSets(Fi, map(((p, s),) -> (parts[p][2][1] .- 1, ext(parts[p][2]), win(p, s)), ps),
                  map(((p, s),) -> (parts[p][2][1] .- 1, cellsof(parts[p][2][1] .- 1, ext(parts[p][2])), win(p, s)), ps))
    addreg = ntuple(p -> (parts[p][1][1] .- 1, ext(parts[p][1]), (win(p, 0), win(p, 1), map(r -> map(a -> Int32.(a), r), parts[p][3]))), np)
    tab = map(dev, tabs)
    src(names, Pk) = (map(n -> Fi[n], names), map(n -> tab[n], names), map(n -> flip[n], names), Pk)
    add(names, Pk) = (map(n -> F[n], names), map(n -> Fi[n], names), Pk.box)
    cs, es, vs = (:Sxx, :Syy, :Szz), ((:Syz,), (:Sxz,), (:Sxy,)), ((:Vx,), (:Vy,), (:Vz,))
    momentum = (fill=(src(cs, P.c), map(src, es, (P.x, P.y, P.z))...), add=map(add, vs, (P.vx, P.vy, P.vz)),
                src=map(n -> Fi[n], (cs..., :Syz, :Sxz, :Sxy)))
    stress = (fill=map(src, vs, (P.vx, P.vy, P.vz)), add=(add(cs, P.c), map(add, es, (P.x, P.y, P.z))...), src=map(n -> Fi[n], (:Vx, :Vy, :Vz)))
    return (; F, Fi, store, Dp, sets, fillreg, addreg, momentum, stress, G=ops.G, nd, zr=dev(FT.(zr)), dτ, P, tab, flip,
            info=(; layers=bg.L, zs, kB, i1, i2, j1, j2, p=pv, tshift, τ0, zt=collect(zr), R, nodes_windows=2L,
                  nodes_updates=2sum(((_, K, _),) -> prod(ext(K)), parts), scratch=sum(sizeof, store) + sizeof(Dp.parent)))
end

"TF/SF (3D): the incoming field at the time `τ` (table steps, `tf_steps`) into the arrays of the `groups` (arrays, tables,
signs, kind `P`) at the node `(i, j, k)` if its χ is `χs`, zero there otherwise; the arrays and the depths of the nodes `Dp`
moved to the windows `w`, `wd` of a part (`tfw_at`). `zr`: the depths of the table columns."
Base.@propagate_inbounds function tfs3_fill!(groups, Dp, zr, τ, (w, wd, χs), i, j, k)
    D = tfw_at(Dp, wd)
    map(g -> tfs3_fill1!(map(A -> tfw_at(A, w), g[1]), Base.tail(g)..., D, zr, τ, χs, i, j, k), groups)
    return nothing
end
Base.@propagate_inbounds function tfs3_fill1!(As, tabs, flips, P, Dp, zr, τ, χs, i, j, k)
    (; oxi, oxf, oyi, oyf, box) = P
    tx, ty, tz = P.t
    (i <= length(oxi) && j <= length(oyi) && k <= size(Dp, 3) - tz) || return nothing
    # (only the nodes within TFS_S of the box boundary reach the other side: zero further away)
    inbox(h) = (box[1] + h <= i <= box[2] - h) & (box[3] + h <= j <= box[4] - h) & (k >= box[5] + h)
    if (inbox(0) == χs) & inbox(-TFS_S) & !inbox(TFS_S)
        zd = zero(τ[2])
        for c in k:k+tz, b in j:j+ty, a in i:i+tx
            zd += @inbounds Dp[a, b, c]
        end
        d, f = tfs_frac(zr, zd / (1 << (tx + ty + tz))), (τ[1] - oxi[i] - oyi[j], τ[2] - oxf[i] - oyf[j])
        map((A, tab, s) -> (@inbounds A[i, j, k] = s * tf_interp(tab, d, f); nothing), As, tabs, flips)
    else
        map(A -> (@inbounds A[i, j, k] = zero(eltype(A)); nothing), As)
    end
    return nothing
end
"`tf_frac` on the device: the 0-based fractional column of the depth `d` in the depths `zr` (increasing; above the first: the first)."
Base.@propagate_inbounds function tfs_frac(zr, d)
    d = max(d, zr[1])
    lo, hi = 1, length(zr) - 1                       # the interval j with zr[j] ≤ d < zr[j+1] (clamped)
    while lo < hi
        m = (lo + hi + 1) >> 1
        zr[m] <= d ? (lo = m) : (hi = m - 1)
    end
    return (lo - 1) + (d - zr[lo]) / (zr[lo+1] - zr[lo])
end
"TF/SF (3D): add the scratch updates of the `groups` (fields, scratch fields, box) at the node `(i, j, k)` if it lies in one of
the regions `Rs`: those of the pass with the incoming field outside the box (the windows `w0`) inside it, those of the other
pass (`w1`) outside, subtracted; reset the scratch fields and the sources `src` of both passes there."
Base.@propagate_inbounds function tfs3_add!(groups, src, (w0, w1, Rs), i, j, k)
    inR = any(r -> (r[1][1] <= i <= r[2][1]) & (r[1][2] <= j <= r[2][2]) & (r[1][3] <= k <= r[2][3]), Rs)
    map(g -> tfs3_add1!(g..., inR, w0, w1, i, j, k), groups)
    map(src) do A
        (i <= size(A, 1) && j <= size(A, 2) && k <= size(A, 3)) || return nothing
        @inbounds tfw_at(A, w0)[i, j, k] = zero(eltype(A))
        @inbounds tfw_at(A, w1)[i, j, k] = zero(eltype(A))
        return nothing
    end
    return nothing
end
Base.@propagate_inbounds function tfs3_add1!(Bs, As, box, inR, w0, w1, i, j, k)
    (i <= size(first(Bs), 1) && j <= size(first(Bs), 2) && k <= size(first(Bs), 3)) || return nothing
    χ = (box[1] <= i <= box[2]) & (box[3] <= j <= box[4]) & (k >= box[5])
    map(Bs, As) do B, A
        A0, A1 = tfw_at(A, w0), tfw_at(A, w1)
        @inbounds inR && (B[i, j, k] += χ ? A0[i, j, k] : -A1[i, j, k])
        @inbounds A0[i, j, k] = zero(eltype(A))
        @inbounds A1[i, j, k] = zero(eltype(A))
        return nothing
    end
    return nothing
end

"The TF/SF source terms of the momentum update (3D): the incoming stresses at the time `t` [s]. Each step of it is one
launch for all parts and both passes."
function tfs3_momentum!(backend, TS, t, dtT)
    τ = tf_steps(t / TS.dτ, typeof(dtT))
    tfs_launch!(backend, tfs3_fill!, (TS.momentum.fill, TS.Dp, TS.zr, τ), TS.fillreg)
    ssbp3_momentum_on!(backend, TS.Fi, TS.G, dtT, false, TS.nd, TS.sets)
    tfs_launch!(backend, tfs3_add!, (TS.momentum.add, TS.momentum.src), TS.addreg)
end
"The TF/SF source terms of the stress update (3D): the incoming velocities at the time `t` [s]."
function tfs3_stress!(backend, TS, t, dtT)
    τ = tf_steps(t / TS.dτ, typeof(dtT))
    tfs_launch!(backend, tfs3_fill!, (TS.stress.fill, TS.Dp, TS.zr, τ), TS.fillreg)
    ssbp3_stress_on!(backend, TS.Fi, TS.G, nothing, dtT, TS.nd, TS.sets)
    tfs_launch!(backend, tfs3_add!, (TS.stress.add, TS.stress.src), TS.addreg)
end

# The launches of the source terms: the regions of all parts (3D) and of both passes in one launch each
"Launch `f(front..., payload, i, [j,] k)` on the regions `((lo, ndr, payload), …)` (first node - 1, size), all in one go."
tfs_launch!(backend, f, front, regions) = strips_launch!(backend, f, front, regions)
tfs_launch!(backend::CPU, f, front, regions) = foreach_region!(backend, f, front, regions)
"""
The regions of the updates of the source terms, `v` on vertices and `c` on cells (`(lo, ndr, w)`), with the fields of
each: `Fs` moved to the window `w` (3D, `tfw_at`) or the set `w` of two (2D).
"""
struct TFSets{S,V,C}
    Fs::S
    v::V
    c::C
end
# (the updates of the solver, `ssbp_momentum_on!` etc., on these: `args[1]`, the fields, comes from the payload)
ssbp_launch!(backend, f, args, nd, R::TFSets, cells) = tfs_launch!(backend, tfs_on, (f, R.Fs, Base.tail(args)), cells ? R.c : R.v)
Base.@propagate_inbounds tfs_on(f::F, Fs, args, w, I::Vararg{Int,N}) where {F,N} = f(tfs_fields(Fs, w), args..., I...)
@inline tfs_fields(Fi::NamedTuple, w::Tuple) = map(W -> tfw_at(W, w), Fi)
@inline tfs_fields(Fs::Tuple{S,S}, s::Integer) where {S} = s == 0 ? Fs[1] : Fs[2]
