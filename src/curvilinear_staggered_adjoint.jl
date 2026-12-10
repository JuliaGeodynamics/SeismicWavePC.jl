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

