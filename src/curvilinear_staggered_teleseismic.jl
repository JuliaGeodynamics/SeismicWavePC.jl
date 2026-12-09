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
    # the model in the columns of the strips: heights [m], (ρ, vp, vs, ε, δ, γ, θ, φ) (SI), elastic
    function columns(ix)
        Zw, f = model_columns(model, ix, 1:1, 2)
        fz(k) = haskey(f, k) ? Float64.(f[k]) : zeros(size(Zw))
        ε, δ, γ, θ = fz(:epsilon), fz(:delta), fz(:gamma), deg2rad.(fz(:tilt))
        du = density_unit === :g_cm3 ? 1e3 : 1.0
        mat = [(Float64(f.rho[I]) * du, 1e3f.vp[I], 1e3f.vs[I], ε[I], δ[I], γ[I], θ[I], 0.0) for I in CartesianIndices(Zw)]
        elastic(k) = haskey(f, k) ? .!isfinite.(f[k]) : trues(size(Zw))
        return 1e3 .* Zw, mat, elastic(:Qp) .& elastic(:Qs)
    end
    # the background: the column at the outer edge of the left strip
    ir = i1 - W
    Zr, mr, _ = columns(ir:ir)
    bg = tf_background(w, vec(Zr), vec(mr), rows, has_anisotropy(model))
    (; zs, kB) = bg
    kB > margin || error("TeleseismicWave: the bottom of the box must keep $margin nodes from the bottom")
    kB + W < nz || error("TeleseismicWave: the box must reach deeper than $W rows below the surface")
    (; hz, zt, nreg, pv, tshift, τ0, dτ, tabs, flip) = tf_tables(w, bg, 2, false, gx, nothing, dt, nt, tbeg, stf, FT)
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
    tf_check_start(tabs, (:Vx, :Vz), [Sh.x.d[ins(Sh.x)]; Sh.z.d[ins(Sh.z)]], [Sh.x.off[ins(Sh.x)]; Sh.z.off[ins(Sh.z)]], tbeg, dτ)
    S = map(P -> (; i=dev(P.i), k=dev(P.k), d=dev(FT.(P.d)), off=dev(FT.(P.off)), χ=dev(P.χ)), Sh)
    # the scratch fields (no memory variables: the strips are elastic)
    ks = filter(k -> !(k in (:R11, :R22, :R12, :Hxz)), keys(F))
    Fi = NamedTuple{ks}(map(k -> zero(getfield(F, k)), ks))
    return (; F, Fi, G=ops.G, nd=(nx, nz), R, S, n=map(P -> length(P.i), S), tab=map(dev, tabs), flip, dτ=FT(dτ),
            info=(; layers=bg.L, zs, kB, i1, i2, p=pv, tshift, τ0, zt=collect(zr)))
end

"TF/SF: the incoming field (tables `tabs`, signs `flips`) at the time `t` into `As` at the points `S` with χ = `χs`, zero elsewhere."
Base.@propagate_inbounds function tfs_fill!(As, tabs, flips, S, t, dτ, χs, n)
    i, k = S.i[n], S.k[n]
    on = S.χ[n] == χs
    d, f = S.d[n], (t - S.off[n]) / dτ
    map((A, tab, s) -> (A[i, k] = on ? s * tf_interp(tab, d, f) : zero(eltype(A)); nothing), As, tabs, flips)
    return nothing
end
"TF/SF: add the scratch updates `As` to the fields `Bs` at the points `S` with χ = `χt` (χt = 0: subtract), and reset `As`."
Base.@propagate_inbounds function tfs_add!(Bs, As, S, χt, n)
    i, k = S.i[n], S.k[n]
    T = eltype(first(As))
    s = S.χ[n] != χt ? zero(T) : χt == 1 ? one(T) : -one(T)
    map((B, A) -> (B[i, k] += s * A[i, k]; A[i, k] = zero(s); nothing), Bs, As)      # (not zero(T): Julia 1.10 dispatches a captured type)
    return nothing
end

"The TF/SF source terms of the momentum update: the incoming stresses at the time `t`."
function tfs_momentum!(backend, TS, t, dtT)
    (; F, Fi, S, n, tab, flip) = TS
    for χs in (Int8(0), Int8(1))
        tfs_sources!(backend, TS, (Fi.Sxx, Fi.Szz), (tab.Sxx, tab.Szz), (flip.Sxx, flip.Szz), S.c, t, χs)
        tfs_sources!(backend, TS, (Fi.Sxz,), (tab.Sxz,), (flip.Sxz,), S.v, t, χs)
        ssbp_momentum_on!(backend, Fi, TS.G, dtT, false, TS.nd, TS.R)
        foreach_item!(backend, tfs_add!, ((F.Vx,), (Fi.Vx,), S.x, Int8(1) - χs), n.x)
        foreach_item!(backend, tfs_add!, ((F.Vz,), (Fi.Vz,), S.z, Int8(1) - χs), n.z)
    end
    tfs_sources!(backend, TS, (Fi.Sxx, Fi.Szz), (tab.Sxx, tab.Szz), (flip.Sxx, flip.Szz), S.c, t, Int8(-1))   # (reset)
    tfs_sources!(backend, TS, (Fi.Sxz,), (tab.Sxz,), (flip.Sxz,), S.v, t, Int8(-1))
end
"The TF/SF source terms of the stress update: the incoming velocities at the time `t`."
function tfs_stress!(backend, TS, t, dtT)
    (; F, Fi, S, n, tab, flip) = TS
    for χs in (Int8(0), Int8(1))
        tfs_sources!(backend, TS, (Fi.Vx,), (tab.Vx,), (flip.Vx,), S.x, t, χs)
        tfs_sources!(backend, TS, (Fi.Vz,), (tab.Vz,), (flip.Vz,), S.z, t, χs)
        ssbp_stress_on!(backend, Fi, TS.G, nothing, dtT, TS.nd, TS.R)
        foreach_item!(backend, tfs_add!, ((F.Sxx, F.Szz), (Fi.Sxx, Fi.Szz), S.c, Int8(1) - χs), n.c)
        foreach_item!(backend, tfs_add!, ((F.Sxz,), (Fi.Sxz,), S.v, Int8(1) - χs), n.v)
    end
    tfs_sources!(backend, TS, (Fi.Vx,), (tab.Vx,), (flip.Vx,), S.x, t, Int8(-1))
    tfs_sources!(backend, TS, (Fi.Vz,), (tab.Vz,), (flip.Vz,), S.z, t, Int8(-1))
end
tfs_sources!(backend, TS, As, tabs, flips, S, t, χs) = foreach_item!(backend, tfs_fill!, (As, tabs, flips, S, t, TS.dτ, χs), length(S.i))
