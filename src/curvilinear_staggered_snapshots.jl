# Snapshots (netCDF planes, `Snapshots`) of the staggered SBP solvers (`sbp = :staggered`), as on the collocated curvilinear
# grid (curvilinear_snapshots.jl: the same planes, heights and files): the points are on the node columns, `fs` the top node of
# every column, the `xy` planes and the sections at regular heights, linear in η between two nodes (zero above the topography,
# medium NaN). A plane point is sampled as a station at fractional node indices: every staggered component (multi)linearly
# from its 2^N points around (`ss_weights`, `ss_samp`), every step on the device (no host copy of the wavefield). The
# divergence and rotation (`:ps`) are the strain operator of the solver split into its derivatives: the divergence in the
# cells, the rotation where the shear strains live (2D the vertices, 3D the edges), computed at the snapshot steps only.

"""
The planes of `s` for the staggered SBP operators `O` (`ssbp_operators`, `ssbp_sh_operators`, `ssbp3_operators`): points,
device buffers and files, as `setup_planes_cv`; the files in `dir` (`restart`: those of the interrupted run stay). MPI: the
points of the own columns of this process (`O.ownr`), the files written by rank 0 or in pieces (`write_planes`).
"""
function setup_planes_ssbp(s::Snapshots, O, dir; restart=false)
    (; N, gax, Zm, vel, velk, dev, loc, par, off, gsz) = O
    me = par === nothing ? 0 : par.me
    sh = length(vel) == 1
    N == 2 && (s.xy !== nothing || s.yz !== nothing || s.fs || s.ob) && error("2D snapshots: only xz")
    s.ob && error("curvilinear grids: no ocean bottom (solids only)")
    sh && :ps in s.quantities && error("SH snapshots have no :ps")
    mode = N == 3 ? :p3d : sh ? :sh : :psv
    sz = size(Zm)                                    # (local; the points in global node indices)
    nz = sz[N]
    gx, gy = gax[1], N == 3 ? gax[2] : nothing
    zl = plane_heights(s, cv_max(par, maximum(Zm)), -cv_max(par, -minimum(Zm)), nz)
    # a point: fractional node indices (i, [j,] η), linear in η between two nodes of the column; nothing above or below it
    function column(i, j, z)
        c = N == 2 ? view(Zm, i - off[1], :) : view(Zm, i - off[1], j - off[2], :)
        c[1] - 1e-6 <= z <= c[end] + 1e-6 || return nothing
        k0 = clamp(searchsortedlast(c, z), 1, nz - 1)
        η = clamp(k0 + (z - c[k0]) / (c[k0+1] - c[k0]), 1.0, Float64(nz))
        return N == 2 ? (i, η) : (i, j, η)
    end
    top(i, j) = N == 2 ? (i, Float64(nz)) : (i, j, Float64(nz))
    planes = plane_list(s, N, gsz[1], N == 3 ? gsz[2] : 1, gx, gy, zl, column, top)
    ps = :ps in s.quantities
    kinds = (velk..., (ps ? O.divrot.k : ())...)
    kdims(t) = ntuple(d -> sz[d] - t[d], N)
    nc = length(vel)
    M = O.nodemed()
    fields = snapshot_fields(mode)
    list = map(planes) do (name, point, (A1, A2), axes, col)
        mine(a1, a2) = (c = col(a1, a2); ss_mine(O, (c[1], (N == 3 ? (c[2],) : ())..., 1)))
        pp = plane_pairs(s, A1, A2, mine)
        (; pairs, own, shape) = pp
        pts = [point(pairs[n]...) for n in own]
        # the tables of the own points: per kind the linear indices and weights of its 2^N points around (above the
        # topography: weight 0 at the index 1, read but not used)
        L, w = ones(Int32, length(kinds), 2^N, length(own)), zeros(length(kinds), 2^N, length(own))
        for (n, p) in enumerate(pts), (g, t) in enumerate(kinds)
            p === nothing && continue
            for (a, (l, c, _)) in enumerate(ss_weights_at(O, sz, t, p))
                L[g, a, n], w[g, a, n] = l, c
            end
        end
        # the medium at the points: linear in η between the nodes (NaN above the topography; MPI: collected unless in pieces)
        function med(A)
            v = zeros(length(pairs))
            for (n, p) in zip(own, pts)
                if p === nothing
                    v[n] = NaN
                else
                    k0 = clamp(floor(Int, p[N]), 1, nz - 1)
                    f, I = p[N] - k0, Base.front(p) .- Base.front(off)
                    v[n] = (1 - f) * A[I..., k0] + f * A[I..., k0+1]
                end
            end
            s.pieces || par === nothing || MPI.Allreduce!(v, +, par.comm)
            return v
        end
        medium = map(med, M)
        files = plane_files(s, name, axes, A1, A2, pp, medium, fields, string(mode === :p3d ? "3d" : mode), dir, me; keep=restart)
        m = max(length(own), 1)
        (; name, own, npoints=length(pairs), shape, pts=(; L=dev(L), w=loc(w)), files, pieces=s.pieces,
           B=O.z(m, 2nc + ps * (2nc - 2)), U=O.z(m, nc), PK=O.z(m, 3))
    end
    # the divergence and rotation (`:ps`): their fields (the kinds of `O.divrot.k`) and their update
    D = ps ? map(t -> O.z(kdims(t)...), O.divrot.k) : nothing
    return (; list=Tuple(list), mode, quantities=s.quantities, D, divrot! = ps ? O.divrot.on! : nothing, F=O.F,
            G=ps ? O.divrot.G : nothing, nd=sz, parallel=par !== nothing, me)
end

"""
A plane point `n` (tables `P`: `setup_planes_ssbp`) every step: the velocities `vel` (sampled), the displacement `U` and the peak
values `PK`; at the snapshot steps (`store`) the row of `B`: velocities, displacements and the divergence and rotation `D`
(`nothing`: none) × 1e3 (the writer converts the 1/km of the staggered grid to 1/s).
"""
Base.@propagate_inbounds function ssbp_plane!(B, U, PK, vel, D, P, dt, store, n)
    nv = length(vel)
    v = map((A, c) -> ss_samp(A, P, c, n), vel, ntuple(identity, Val(nv)))
    u = map((c, vc) -> U[n, c] + vc * dt, ntuple(identity, Val(nv)), v)
    for c in 1:nv
        U[n, c] = u[c]
    end
    peaks!(PK, n, v[nv], nv == 3 ? hypot(v[1], v[2]) : abs(v[1]), sqrt(sum(abs2, v)))
    store && store_row!(B, n, (v..., u..., ssbp_plane_ps(D, P, nv, convert(eltype(U), 1e3), n)...))
    return nothing
end
@inline ssbp_plane_ps(::Nothing, P, nv, k, n) = ()
Base.@propagate_inbounds ssbp_plane_ps(D::Tuple, P, nv, k, n) = map((A, c) -> k * ss_samp(A, P, nv + c, n), D, ntuple(identity, Val(length(D))))

"2D P-SV: the divergence ∂x vx + ∂z vz in the cells and the rotation ∂z vx - ∂x vz at the vertices into `D` (`G`: the metric)."
@inline Base.@propagate_inbounds function ssbp_divrot!(D, F, G, i, k)
    nx, nz = size(F.Sxz)
    if i < nx && k < nz
        exx, ezz = ss_normal_strain(F, G, i, k)
        D[1][i, k] = exx + ezz
    end
    a, b, c = ss_shear_terms(F, G, i, k)
    D[2][i, k] = a - (b + c)
    return nothing
end
"3D: the divergence in the cells, the rotation ∂y vz - ∂z vy, ∂z vx - ∂x vz, ∂x vy - ∂y vx on the x-, y- and z-edges (`F.Gx`, … current)."
@inline Base.@propagate_inbounds function ssbp3_divrot!(D, F, G, i, j, k)
    nx, ny, nz = size(F.Sxy, 1), size(F.Sxy, 2), size(F.Sxz, 3)
    if i < nx && j < ny && k < nz
        exx, eyy, ezz = ss3_normal_strain(F, G, i, j, k)
        D[1][i, j, k] = exx + eyy + ezz
    end
    if i < nx
        a, b, c = ss3_eyz_terms(F, G, i, j, k)
        D[2][i, j, k] = (b + c) - a
    end
    if j < ny
        a, b, c = ss3_exz_terms(F, G, i, j, k)
        D[3][i, j, k] = a - (b + c)
    end
    if k < nz
        a, b, c, d = ss3_exy_terms(F, G, i, j, k)
        D[4][i, j, k] = (c + d) - (a + b)
    end
    return nothing
end
ssbp_divrot_on!(backend, D, F, G, nd) = ssbp_launch!(backend, ssbp_divrot!, (D, F, G), nd, nothing, false)
function ssbp3_divrot_on!(backend, D, F, G, nd)
    ssbp_launch!(backend, ssbp3_grad!, (F,), nd, nothing, false)         # (∂η v: unchanged since the stress update)
    ssbp_launch!(backend, ssbp3_divrot!, (D, F, G), nd, nothing, false)
end

"The planes `PL` (`setup_planes_ssbp`) after step `n`: displacement and peaks; at the snapshot steps the files."
function ssbp_planes!(PL, P, n)
    (; backend, snapshot_every) = P
    store = snapshot_every > 0 && n % snapshot_every == 0
    store && PL.D !== nothing && PL.divrot!(backend, PL.D, PL.F, PL.G, PL.nd)
    foreach(p -> isempty(p.own) || foreach_item!(backend, ssbp_plane!, (p.B, p.U, p.PK, P.vel, PL.D, p.pts, P.dtT, store), length(p.own)), PL.list)
    if store
        KernelAbstractions.synchronize(backend)
        write_planes(PL.list, PL.mode, n ÷ snapshot_every + 1, P.tbeg + n * P.dt, 1.0, PL.parallel, PL.me)
    end
    return nothing
end
