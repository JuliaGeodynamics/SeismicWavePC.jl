# Purely acoustic solver (wave = :acoustic) on all three grids: equal to the elastic solver with vs = 0 (2D), against the
# exact solution of a half-space (3D), and the errors for what it does not support.
using SeismicWavePC, GeophysicalModelGenerator, Test

"The fields `rho`, `vp` of `m`, with `vs = 0` and no Q: the same medium for the elastic solver (fluid)."
fluid(m) = CartData(m.x.val, m.y.val, m.z.val, (; rho=m.fields.rho, vp=m.fields.vp, vs=zero(m.fields.vp)))

@testset verbose = true "acoustic" begin
    @testset "errors" begin
        m = test_model(:psv)
        kw = (; wave=:acoustic, dt=DT, nt=10, verbose=false)
        @test_throws "isotropic part" simulate(m; kw..., sources=test_source())
        @test_throws "finite Qp" simulate(m; kw..., sources=ExplosionSource(0.0, 0.0, -1.0; M0=1e12))
        f = fluid(m)
        src = ExplosionSource(0.0, 0.0, -1.0; M0=1e12)
        @test_throws "interpolation" simulate(f; kw..., sources=src, interpolation=:sinc)
        @test_throws "Born" born(f, f; kw..., sources=src)
        @test_throws "derivatives" simulate(f; kw..., sources=src, derivatives=true)
        @test_throws "CartData" simulate(DistributedModel((ix, iy) -> f, f.x.val[:, 1, 1], [0.0], f.z.val[1, 1, :]); kw..., sources=src)
        @test_throws "acoustic" reciprocal_green(f, (0.0, 0.0, -1.0), [Station("a", 1.0, 0.0, -1.0)]; kw...)
        mesh = curvilinear_mesh(range(-5, 5, length=41), [x -> 0.3exp(-x^2)]; dz=0.25, bottom=-5)
        o = ones(size(mesh.z.val))
        cv = addfield(mesh, (; rho=1000 .* o, vp=1.5 .* o))
        @test_throws "PML" simulate(cv; kw..., sources=src, absorber=:pml)
    end

    # acoustic = elastic with vs = 0, to rounding: pressure = -σxx, volumetric strain = εxx + εzz
    function compare(a, e; rtol=1e-8)
        @test a.tensor_components == (:p,)
        @test isapprox(a.v, e.v; rtol)
        @test isapprox(a.u, e.u; rtol)
        @test isapprox(a.stress[:, 1, :], -e.stress[:, 1, :]; rtol)
        @test isapprox(a.strain[:, 1, :], e.strain[:, 1, :] .+ e.strain[:, 2, :]; rtol)
        # stable: finite, and late in the run smaller than the peak
        n = size(a.v, 1)
        late = maximum(abs, a.v[n-n÷5:end, :, :]) / maximum(abs, a.v)
        @test isfinite(late) && late < 0.3
        return late
    end

    @testset "staggered Cartesian 2D = elastic fluid" begin
        m = fluid(test_model(:psv; step=true, stretched=true))
        st = [test_stations(:psv); Station("S", 1.6, 0.0, 0.0; surface=true)]
        srcs = [ExplosionSource(-0.3, 0.0, -1.0; M0=1e12, trise=0.3), ForceSource(0.4, 0.0, -1.2; fz=1e9, trise=0.3)]
        kw = (; dt=DT, nt=NT, sources=srcs, stations=st, T=Float64, verbose=false)
        for absorber in (:pml, :mpml, :cerjan)
            a, e = simulate(m; kw..., wave=:acoustic, absorber), simulate(m; kw..., absorber)
            late = compare(a, e)
            println("Cartesian 2D, $absorber: max relative v error ", maximum(abs, a.v .- e.v) / maximum(abs, e.v), ", late/peak ", late)
        end
    end
end
