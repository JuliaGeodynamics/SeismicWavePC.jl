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
end
