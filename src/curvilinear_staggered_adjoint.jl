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
"Σ |v|² of the values (the time step of a Born simulation: the same as that of the simulation)."
ss_sum2(V::AbstractArray{<:Tan}) = sum(abs2, value.(V))

"""
The combinations that Born modelling and misfit gradients of the staggered SBP solvers do not support (yet): several MPI
processes and teleseismic waves.
"""
function ss_driver_checks(what; nproc, sources, kw...)
    prod(nproc) == 1 || error("sbp = :staggered: $what on one process only (not yet with nproc = $nproc)")
    any(s -> s isa TeleseismicWave, sources isa AbstractVector ? sources : [sources]) &&
        error("sbp = :staggered: $what not yet with a TeleseismicWave")
    return nothing
end

"""
Born modelling with the staggered SBP solvers: the simulation with `Tan` numbers (`born`), the node fields carrying the
perturbation (`ss_tangents`); the seismograms of the background and the Born seismograms (the tangents).
"""
function drive_ssbp(d::BornDriver, model; kw...)
    ss_driver_checks("Born modelling"; kw...)
    P = ssbp_setup(model; kw..., δm=d.δm, tilted=true)
    ssbp_steps!(P, P.it0:P.nt)
    KernelAbstractions.synchronize(P.backend)
    return ssbp_seismograms(P, nothing, value), ssbp_seismograms(P, nothing, tangent)
end

"Misfit gradients with the staggered SBP solvers: not yet."
drive_ssbp(d::CurvilinearGradient, model; kw...) = error("sbp = :staggered: no misfit gradients (yet)")
