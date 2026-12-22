# Curvilinear solver: method and related work

The curvilinear solver was written for SeismicWavePC; unlike the staggered-grid solver it is not a port of an existing
code. It follows no single paper. It combines established ingredients of summation-by-parts (SBP) finite differences with
simultaneous approximation terms (SAT); this page lists them and relates the solver to published SBP-SAT methods for seismic
waves. How to use the solver: [Topography on a curvilinear grid](@ref).

## The scheme

- **Equations.** The first-order velocity–stress form of the visco-elastic wave equation (generalized Zener body and VTI
  anisotropy as in the staggered solver; TTI by rotating the strain rate into the frame of the tilted axis and the stress
  back), transformed to a terrain-following mesh with vertical columns: x = ξ (and y = ψ),
  z = Z(ξ, η). With J = ∂Z/∂η and Jx = −∂Z/∂ξ the momentum equation is ρJ ∂t vᵢ = Dξ(J σᵢₓ) + Dη(Jx σᵢₓ + σᵢ_z), and the
  strain rates use ∂x = Dξ + (Jx/J) Dη, ∂z = Dη / J (3D: the same with ψ and Jy).
- **SBP operators.** Upwind *dual-pairing* operators D₊, D₋ with H D₊ + (H D₋)ᵀ = B (Mattsson, 2017), with the
  boundary-optimized closures of Mattsson, Niemelä & Winters (2027), order 7, from SummationByPartsOperators.jl (Ranocha,
  2021). The momentum equation uses D₋, the strain rates D₊; this pairing gives a discrete energy estimate, as for the
  dual-pairing elastic solvers of Duru, Fung & Williams (2022). In tests on a hill model the boundary-optimized closures gave
  the smallest errors near the free surface among the operators compared (Mattsson, 2017, orders 5 and 7; the
  dispersion-relation-preserving operators of Williams & Duru, 2024); central SBP operators (Mattsson & Nordström, 2004)
  let point sources excite spurious grid-scale modes.
- **Boundaries and interfaces (SAT).** Boundary and interface conditions are imposed weakly with penalty terms (Carpenter,
  Gottlieb & Abarbanel, 1994; reviews: Svärd & Nordström, 2014; Del Rey Fernández, Hicken & Zingg, 2014). The free surface
  removes the traction. The absorbing sides and bottom use impedance (characteristic) conditions, integrated implicitly
  (trapezoidal rule), so they do not limit the time step. Material interfaces are grid lines between blocks: half the
  traction mismatch enters the momentum equations and half the velocity mismatch the strain rates of both sides
  (welded). At fluid–solid interfaces only the normal velocity and normal traction are coupled and the tangential tractions
  are removed (slip); Lotto & Dunham (2015) couple a compressible ocean to an elastic solid with SBP-SAT as well.
- **Stability and time stepping.** With these terms the semi-discrete energy E = ½ Σ H (ρJ |v|² + J σ:C⁻¹σ) is conserved
  (or dissipated at the absorbing boundaries). The time integration is a leapfrog scheme; its time step follows from the
  spectral radius of the spatial operator (power iteration).
- **Absorbing layers.** `absorber = :pml` applies the complex-frequency-shifted PML of OpenSWPC (auxiliary differential
  equations, Zhang & Shen, 2010) to the ξ and η parts of the SBP operators. `absorber = :mpml` is the multiaxial PML
  (Meza-Fajardo & Papageorgiou, 2008) in its complex-frequency-shifted form, as formulated by Zhang, Zhang & Chen (2014) for
  elastic waves on curvilinear grids. Unlike the interior scheme, the layers are not covered by an energy estimate; for
  provably stable PMLs with SBP-SAT see Duru & Kreiss (2014) and Duru, Kozdon & Kreiss (2015).
- **Sources and stations.** Point sources and receivers use a discrete delta: a Kaiser-windowed sinc (Hicks, 2002) where the
  grid is uniform around the point, Lagrange weights near boundaries; stations with `surface = true` sit exactly on the
  topography.
- **Gradients.** The SBP identity H A = −(H J G)ᵀ between the momentum operator A and the strain-rate operator G (SAT terms
  included) gives the exact discrete adjoint by applying the forward operators, so misfit gradients and Born modelling are
  exact for the discrete scheme. Wiratama, Duru & Kim (2026) develop a space-time dual-pairing SBP framework for forward
  and adjoint wave equations.

## Staggered SBP operators (`sbp = :staggered`)

`simulate(model; grid = :curvilinear, sbp = :staggered)` replaces the collocated operators by staggered SBP 2/1 operators,
the discretisation of the staggered solver of MechanicsSBP, in 2D (P-SV and SH) and 3D:

- **Layout.** The mesh nodes are the vertices of a staggered (MAC/Virieux) grid on the logical coordinates (ξ, [ψ,] η). In
  2D P-SV: vx at (vertex, cell), vz at (cell, vertex), σxx and σzz in the cells, σxz at the nodes. In 2D SH: vy at the
  nodes, σxy at (cell, vertex), σyz at (vertex, cell); a tilted axis couples σxy and σyz as the P-SV stresses (the cells
  apply the rotated stiffness to both averaged strains). In 3D: the velocities on the
  faces, the normal stresses in the cells, σyz, σxz and σxy on the x-, y- and z-edges. Second order in the interior,
  first-order one-sided closures at the boundaries. The metric terms come from second-order differences of the node
  coordinates, the cross terms through averages, so any vertical-column mesh works; `curvilinear_mesh(...; sbp = :staggered)`
  makes an equidistant one (2D and 3D).
- **Energy form.** σ̇ = C 𝔅 v and M v̇ = −𝔅ᵀ W σ, where 𝔅 is the strain operator, W holds the cell volumes and the dual
  volumes of the other points, and M = ρ × the dual volumes of the velocity points. The semi-discrete energy is conserved
  on any mesh and for any material. The free surface is natural (no SAT term). The sides and the bottom absorb with an
  impedance condition (`absorber = :impedance`, optionally `:cerjan`, or a PML, below).
- **PML (experimental).** `absorber = :pml` adds a CFS-PML of `na` nodes (at least 4; default 20) at the sides and the
  bottom, with the profiles and auxiliary differential equations of the collocated solver (the frequency shift from
  the highest source frequency, `fq_max` without sources); `:mpml` the multiaxial PML
  (the damping of each direction plus `mpml_ratio` (0.1) times that of the others). The stretching follows the physical
  axes, not ξ and η: with vertical columns ∂x = (∂ξ/∂x) ∂ξ + (∂η/∂x) ∂η is stretched as a whole with the profile of x, and
  ∂z = (∂η/∂z) ∂η with that of z at the height of each point above the lowest node of the bottom (so a function of z
  also where the rows are inclined; the layer reaches up to the lowest node of the row `na + 1`). Each strain rate and each part of −𝔅ᵀ W σ
  keeps a memory variable in the layers only, and the stretched strain rates go through the constitutive code as they
  are (attenuation, VTI, TTI, fluids). Outside the layers the kernels are those of the other absorbers (bit for bit the
  same results with them), and the time step is unchanged. Born modelling works with it (the memory variables are linear
  and the profiles do not depend on the model); misfit gradients do not (an error). In the layers the scheme is no longer
  in energy form, so there is no proof of stability: what is known is measured. Reflections (100 m, `na = 20`, against a
  model 4 times as wide and deep; the maximum relative error over stations at the surface, at depth and near the bottom
  corner): on a flat model (10 s) P-SV 0.11 % (PML) and 6.4 % (M-PML, mostly at grazing incidence; 1.5 % elsewhere),
  against 19.8 % (sponge) and 26.6 % (impedance); SH 0.27 %, 3.3 %, 9.7 % and 18.7 %. With rows following a 0.8 km hill
  down to a flat bottom (as `curvilinear_mesh`; 8 s, a smaller model): P-SV 0.52 % (PML), 5.7 % (M-PML), 19 % (sponge);
  SH 0.53 %, 2.5 %, 7.9 % (0.22 % and 0.45 % flat). The bottom layer is matched only to a flat bottom (a warning
  otherwise): with the rows and the bottom following the hill P-SV 4.8 %, 5.9 %, 23 %, SH 1.8 %, 2.6 %, 10 %, and with the
  deep rows depressed 1.4 %, 5.2 %, 22 %, SH 1.1 %, 2.8 %, 12 %. Topography within `na` nodes of the sides costs the PML its
  advantage, as in any PML (the medium is not invariant along the stretched axis): a 0.8 km hill in a side layer P-SV
  22 %, 25 %, 29 %, SH 11 %, 12 %, 13 %; a uniform surface slope of 0.1 2.2 %, 4.9 %, 17 %. Stability (100 s in 2D, 60 s in 3D, at 100–200 m;
  growth of the late over the early peak velocities): stable with attenuation, VTI, TTI (tilt 30–80°), topography into the
  layers, a fluid layer reaching them, and a dipping interface; the M-PML (ratio 0.1–0.3) also with strong TTI (ε = 0.4,
  δ = −0.2, tilt 40°) and under a soft surface layer (vs 0.35 over 3.35 km/s), where the classical PML grows
  exponentially in P-SV (a factor 10¹⁰ in 100 s; 4·10⁵ with the strong TTI; in 3D under the soft layer too, slower; SH
  stays stable). A guard stops an unstable run: after the last source term (also the incoming teleseismic wave) the
  energy cannot grow, so a kinetic energy (Σ M v², weighted with the masses: waves running into small cells or light
  material do not raise it) above 100 times its largest value up to the first check after the sources is an error that
  suggests `absorber = :cerjan`. The checks run every `nt ÷ 50` steps (the reference is stored in the checkpoints, so a
  restart stops at the same step). Use the M-PML under soft surface layers.
- **Instabilities.** At the same checks every run (any absorber) stops with an error once the velocities are no longer
  finite; with a `dt` given by the user the message says it may lie above the stable time step (the automatic one is 0.9
  times the estimate of the power iteration). With `verbose = true` every fifth check prints a progress line.
- **Materials.** One block: at an interface row the cells on either side take the material of their side, and the shear
  modulus at the interface nodes is the harmonic mean of both sides, weighted with the cell areas below and above (rows of
  different spacing across the interface, e.g. `dz` per layer). Fluids (vs = 0) need no special terms: oceans and also fluid pockets
  that are not whole layers of the mesh.
- **Anisotropy.** VTI (Thomsen `epsilon`, `delta`, `gamma`) in the form of the other solvers: the normal stresses need only
  the normal strains of their cell, and every shear stress only its own strain. A tilted symmetry axis (TTI: `tilt`, and in
  3D `azimuth`) couples normal and shear components, which live at different points. The cells then see the full strain
  tensor (each shear strain averaged from the 4 edges of the cell, Πγ) and apply the rotated stiffness Ĉ; each edge adds
  C̄ γ, where C̄ is the J-weighted mean of the rotated diagonal shear modulus Ĉ_ss of its cells, and gets the remaining cross
  terms of its cells back through Πᵀ. The stored energy is then
  ½ Σ_cells J (ε_n, Πγ)ᵀ Ĉ (ε_n, Πγ) + ½ Σ_s (Σ_edges W C̄ γ² − Σ_cells J Ĉ_ss (Πγ)²): the first sum is positive because Ĉ
  is positive definite, the second by Jensen's inequality. So the scheme stays energy stable for any tilt. In a cell
  without coupling (no tilt) the cross terms vanish and Ĉ_ss (Πγ)² cancels, so an edge whose cells are all of that kind
  may take any C̄ ≥ 0: it takes the modulus of the VTI form (the weighted harmonic mean at an interface row), and a tilt of
  zero is exactly the VTI scheme. A general elastic tensor (`c11` … `c66`) takes the same path with the cell means of C
  for Ĉ (a cell couples where an off-diagonal constant of a shear row is nonzero). Where tilted cells lie on both sides of an interface row, C̄ there is their arithmetic
  mean, not the harmonic one: a limitation for tilted layers that meet at an interface row (the arithmetic mean at an
  interface row of untilted layers changes the results by 2 % at 200 m, 1 % at 100 m). Attenuation uses the same operator with the moduli times τ (generalized Zener body).
- **Teleseismic waves** (2D P-SV and SH, and 3D). A `TeleseismicWave` is injected with the total-field / scattered-field method of the
  collocated solver, with the same exact layered background. With χ = 1 for the unknowns in the box, the stored field
  q = u − (1 − χ) f (f: the incoming field) only adds source terms to the updates, dt M⁻¹(−𝔅ᵀ W)[(χ_t − χ_s) σ_inc] and
  dt C 𝔅[(χ_t − χ_s) v_inc] (χ_t at the updated unknown, χ_s at those of its stencil): the energy form, the absorbing
  boundaries and the time step are unchanged. The source terms come from the solver's own kernels, run on scratch fields
  over strips of ±5 nodes around the box boundary, so the surface closures, the metric terms and the anisotropy at the box
  boundary are exactly those of the solver. Along the strips the model must be layered, elastic and solid (isotropic, VTI
  or TTI layers); inside the box anything goes, also fluid pockets. Absorbers: `:impedance`, `:cerjan` (a sponge of
  `na` nodes), `:pml` or `:mpml` (the box keeps 10 + `na` nodes from the sides and the bottom). The simulation starts at rest: the wave must reach the box after `tbeg`. Stations inside the box
  record the total field, outside the scattered one; within a cell of the box boundary a mix of both (a warning).
  In 2D SH σxy lies on the grid rows, and jumps at an interface row: there the incoming σxy is what the scheme holds for that
  field, the strain of the upper side times the shear modulus of the scheme at that row (the weighted harmonic mean of both
  sides), or, where a cell next to the point is tilted (TTI), the mean of the stresses of both sides weighted with the areas
  of the cells below and above. With the value of either side the box leaks a scattered field of first order in the spacing
  (2.6·10⁻³ instead of 7·10⁻⁴ of the peak at 200 m; tilted layers 2.5·10⁻³ instead of 8.6·10⁻⁴).
  In 3D (P, SV and SH, any backazimuth) the boundary lies in five regions of nodes (the sides in x and y, the bottom).
  Strips of scratch fields as in 2D would cost as much memory as the wavefield itself; instead each region gets windows of
  scratch fields (the nodes within 3 of it), all in one storage, so that each stage of an update is one launch for all
  regions and both passes. The source terms of a region are exact if the last stage of an update runs on the region, the
  stages it reads on one node more and the first ones on two (checked with random numbers in the scratch). The scratch
  memory: 31 MB (isotropic) at 101 × 101 × 67 nodes; 0.8 GB (isotropic) or 1.1 GB (TTI) for a box that fills most of
  400 × 400 × 200 nodes in Float32, against 1.9 or 3.1 GB for one set of scratch fields of the whole grid. The extra work
  grows with the surface of the box, the solver's with the volume: at 101 × 101 × 67 nodes with a box that fills most of
  the model a step costs 1.7–1.9 times one without the wave on the CPU and 2.3–2.4 times on a GPU (Metal, Float32:
  2.5–3.1 ms instead of 1.0–1.3 ms). The injection keeps no state but the time: checkpoints and restarts work with it.
- **Snapshot planes** (`snapshots = Snapshots(...)`, netCDF): the planes, heights and files of the collocated solver. A
  plane point is sampled like a station at fractional node indices (linear in η between two nodes of its column): every
  staggered component from its 2^N points around it, on the device at every step (displacement and peak values), without
  a host copy of the wavefield. The divergence and rotation (`:ps`) are the strain operator split into its derivatives: the
  divergence in the cells, the rotation where the shear strains live (2D: the nodes; 3D: rot_x, rot_y, rot_z on the x-,
  y- and z-edges), computed at the snapshot steps only. The snapshot at t = tbeg + n dt is taken after the step (as the
  `callback` frames): the velocity v(t + dt/2), the displacement u(t + dt) (the stations: v(t), u(t)). The medium in the
  files is in g/cm³ and GPa (as the Cartesian solver). A restart (`restart = true`) appends to the files of the
  interrupted run, which keep the earlier snapshots.
- **Scope.** P-SV and SH in 2D, and 3D; attenuation, VTI and TTI, a general elastic tensor (elastic), force and moment-tensor sources, teleseismic waves (2D
  P-SV and SH, 3D), stations, the wavefield, snapshots (`snapshot_every`), snapshot planes and checkpoints (`checkpoint`,
  `checkpoint_every`, `restart`: a restart continues bit for bit). The kernels run on GPUs (KernelAbstractions; checked on
  Metal in 2D and 3D). MPI in 2D and 3D (below). Born modelling
  ([`born`](@ref), one process): the operators are generic in the type of the node fields, which carry the perturbation as
  tangents, so every coefficient (the means on the grids, the harmonic means of C55 at interface rows, the moduli of VTI and
  TTI, τ, 1/M, the impedance) gets its exact derivative; the discrete switches (interface rows, the VTI form of TTI
  vertices) follow the background, and the time step is computed from it. The switch to the VTI form makes `simulate`
  jump at tilt = 0 where a vertex at an interface row changes from the harmonic to the arithmetic mean of C55: there the
  tilt derivative of Born and of the gradient is that of the VTI form, not of `simulate` (a 1 km bump of tilt 10⁻⁸° across
  an interface moves the seismograms by 0.2 % of their peak, any nonzero tilt in the whole model by 1 %; nothing inside a
  homogeneous layer). Born and `misfit_gradient` warn; start a tilt inversion from a small nonzero tilt. Misfit gradients
  ([`misfit_gradient`](@ref), 2D P-SV and SH and 3D, one process): the exact discrete adjoint of the time loop. The scheme is the gradient
  of a stored energy (also with TTI), so the transpose of the stress update is the constitutive part of the stress kernels
  applied to W⁻¹ × the adjoint stresses, and the transpose of the strains is the momentum operator with unit masses: no
  transposed stencils. The gradient with respect to the stored coefficients (cell moduli, C55 and τ of the vertices or the
  rotated moduli of TTI, 1/M, the impedance; in 3D also C̄ and the shear moduli of the cross terms of TTI per component) goes back to the node fields through the transposes of the averages and the
  partial derivatives of the harmonic means and of the moduli (by tangents). Sources: forces, moment tensors, location (central
  differences of the interpolation weights, one-sided on the boundaries of the model), timing. Exact (to rounding errors, against `born`) also with the sponge. Not
  (yet) supported: misfit gradients with the PML (Born modelling works with it), gradients and Born modelling with MPI. With a
  teleseismic wave the source terms on the strips (3D: regions) around the box, s_v = dt M⁻¹ r(σ_inc) after the momentum update
  and s_σ = dt 𝒞(e_inc) after the stress update (both passes), do not depend on the state: the adjoint recursion is
  unchanged, and their coefficients add ⟨λ, s_v⟩ to the gradient of 1/M (over M⁻¹) and dt ∂⟨η, 𝒞(e_inc)⟩ to that of the
  moduli. The incoming field (the tables of the layered model at the outer edge of the left strip (3D: the outer corner of the regions)) is held fixed, in Born
  modelling too (its tables carry no tangent). SH: at the σxy points of an interface row the incoming stress is that of
  the upper layer times C̄66 / C66 (the scheme's harmonic mean): a coefficient, whose derivative both take
  (-dt ⟨W 𝔅 M⁻¹ λ, σ_inc / C̄66⟩ in the gradient). 3D: the forward run of the gradient takes the scratch fields of the
  source terms on the whole grid (`scratch = :full`, the same results as the windows to rounding), on which the adjoint
  terms are full-grid launches; that costs about 2.5 times the memory of the wavefield arrays more than the windows.
- **Setup.** The coefficients (the means of the material, the metric, the volumes, C̄ of TTI, the sponge) are computed on
  the host point by point, the tables of a teleseismic wave frequency by frequency and depth by depth, threaded
  (`Threads.@threads`; each on its own, so the results do not depend on the number of threads): in 3D about 2 µs per node
  on one thread, 0.5 µs with 8.
- **MPI** (`nproc` processes along x, `(npx, npy)` in 3D, as the collocated solver; also with a `DistributedModel`). A
  process owns the nodes of its part of the columns and every unknown whose indices along x (and y) are among them (the
  points between two nodes: the node on their left). Its arrays hold a window of 4 nodes more towards other processes and none at the sides of the mesh, so
  the boundary closures, the impedance terms and the kernels are those of one process. Each stage of an update runs on the
  own nodes ± its level (the stages that the next one reads next to a node, the shear strains and the loads of the ∂η
  terms, one node further), and after each update 3 indices of every field beyond the own ones come from the neighbours
  (3D: along x, then along y over the whole width, which fills the corners). A teleseismic wave: the box and the strips
  (3D: the regions) around its boundary in global indices; each process sets the incoming field on the strip points of
  its window, runs the updates of the source terms on its own nodes ± their level and adds them to its own unknowns; the
  checks of the model along the box run on the own nodes. Every check of the setup that one process may fail alone (the
  mesh and the material of its window, the model along the box, a source or station outside the model, a missing
  checkpoint file) stops all of them with its message, and a restart needs the files of all processes at the same step.
  The PML: its layers are cut to the own nodes ± the level of each stage (memory variables only where a layer meets the
  window), the profile in z takes the lowest nodes of the bottom and of the row `na + 1` of the whole mesh (a minimum over
  all processes), and its guard sums the energy
  over all processes, so all stop together. There are no other reductions in the time steps (the guard's does not touch
  the fields): with the same `dt` the results equal those of one process bit for bit
  (stations, wavefield, snapshot planes, checkpoints of one file per process). The automatic time step (power iteration)
  starts on several processes from numbers of the global indices, not from the random vector of one process: it differs
  from the serial one by up to ~0.1 % (between decompositions in the last digits: its sums run in another order), and
  `nt = round(tmax/dt)` may differ by a step. Give `dt` for results bit for bit. GPUs with MPI (host copies of the halos, or GPU-aware MPI) are not yet tested.

The validation is in [Staggered SBP operators: validation](@ref). On Garvin's problem the errors drop about 3–5×
per halving of the spacing (1 % at 2.5 m, 0.3 % at 1.25 m on a flat surface); against the collocated solver, waveforms
differ by 1–4 % (2D, 100 m) and by 5–8 % (3D, 250 m), half that at half the spacing, isotropic, VTI and TTI alike.

## Related work

SBP-SAT methods for seismic waves on curvilinear, boundary-conforming meshes have a substantial literature:

- **Duru & Dunham (2016)** solve the first-order elastic wave equation with SBP operators on curvilinear meshes, with weakly
  imposed boundary and interface conditions and semi-discrete energy estimates, for dynamic ruptures on nonplanar faults.
- **Duru, Fung & Williams (2022)** use dual-pairing (upwind) SBP operators for large-scale elastic wave simulations in 3D
  complex geometries, the closest relative of the operators used here; Duru, Williams & Fung (2022, preprint) add
  dispersion-relation-preserving operators that avoid spurious high-frequency modes, for nonlinear ruptures.
- **Petersson & Sjögreen (2015)** discretize the anisotropic elastic wave equation in second-order form on curvilinear grids
  with SBP operators (the code SW4).
- **Almquist & Dunham (2021)** treat the general anisotropic elastic wave equation on curvilinear multiblock grids in
  second-order form, with weakly enforced boundary and interface conditions.
- **Kozdon, Dunham & Nordström (2012)** impose boundary and (frictional) interface conditions for elastodynamics weakly with
  SBP operators, and show the benefit of characteristic variables.
- **Lotto & Dunham (2015)** couple a compressible ocean to an elastic solid with SBP-SAT.
- **Duru & Kreiss (2014)** and **Duru, Kozdon & Kreiss (2015)** analyze the stability of PMLs for the elastic wave
  equation, with SBP-SAT discretizations.
- **O'Reilly et al. (2022)** use SBP operators on *staggered* curvilinear grids with topography (4th order, provably stable),
  for the GPU code AWP-ODC.
- **de la Puente et al. (2014)** take a different route: a fully staggered (Lebedev) grid deformed to the topography, with
  mimetic operators at the free surface (no energy estimate; 4× the memory of a standard staggered grid). Their test,
  Garvin's problem on tilted surfaces, is in [Validation](@ref).

The accuracy of the curvilinear solver on topography, against the staggered grid, is shown in [Validation](@ref)
(free surface on topography).

## References

Almquist, M., and Dunham, E. M. (2021). Elastic wave propagation in anisotropic solids using energy-stable finite
differences with weakly enforced boundary and interface conditions. *Journal of Computational Physics*, 424, 109842.
doi:10.1016/j.jcp.2020.109842

Carpenter, M. H., Gottlieb, D., and Abarbanel, S. (1994). Time-stable boundary conditions for finite-difference schemes
solving hyperbolic systems: methodology and application to high-order compact schemes. *Journal of Computational
Physics*, 111(2), 220–236. doi:10.1006/jcph.1994.1057

Del Rey Fernández, D. C., Hicken, J. E., and Zingg, D. W. (2014). Review of summation-by-parts operators with simultaneous
approximation terms for the numerical solution of partial differential equations. *Computers & Fluids*, 95, 171–196.
doi:10.1016/j.compfluid.2014.02.016

Duru, K., and Dunham, E. M. (2016). Dynamic earthquake rupture simulations on nonplanar faults embedded in 3D
geometrically complex, heterogeneous elastic solids. *Journal of Computational Physics*, 305, 185–207.
doi:10.1016/j.jcp.2015.10.021

Duru, K., Fung, F., and Williams, C. (2022). Dual-pairing summation by parts finite difference methods for large scale
elastic wave simulations in 3D complex geometries. *Journal of Computational Physics*, 454, 110966.
doi:10.1016/j.jcp.2022.110966

Duru, K., Kozdon, J. E., and Kreiss, G. (2015). Boundary conditions and stability of a perfectly matched layer for the
elastic wave equation in first order form. *Journal of Computational Physics*, 303, 372–395.
doi:10.1016/j.jcp.2015.09.048

Duru, K., and Kreiss, G. (2014). Boundary waves and stability of the perfectly matched layer for the two space
dimensional elastic wave equation in second order form. *SIAM Journal on Numerical Analysis*, 52(6), 2883–2904.
doi:10.1137/13093563x

de la Puente, J., Ferrer, M., Hanzich, M., Castillo, J. E., and Cela, J. M. (2014). Mimetic seismic wave modeling
including topography on deformed staggered grids. *Geophysics*, 79(3), T125–T141. doi:10.1190/geo2013-0371.1

Duru, K., Williams, C., and Fung, F. (2022). Accurate simulations of nonlinear dynamic shear ruptures on pre-existing
faults in 3D elastic solids with dual-pairing SBP methods. Preprint, arXiv:2207.07891.

Hicks, G. J. (2002). Arbitrary source and receiver positioning in finite-difference schemes using Kaiser windowed sinc
functions. *Geophysics*, 67(1), 156–166. doi:10.1190/1.1451454

Kozdon, J. E., Dunham, E. M., and Nordström, J. (2012). Interaction of waves with frictional interfaces using
summation-by-parts difference operators: weak enforcement of nonlinear boundary conditions. *Journal of Scientific
Computing*, 50(2), 341–367. doi:10.1007/s10915-011-9485-3

Lotto, G. C., and Dunham, E. M. (2015). High-order finite difference modeling of tsunami generation in a compressible
ocean from offshore earthquakes. *Computational Geosciences*, 19(2), 327–340. doi:10.1007/s10596-015-9472-0

Mattsson, K. (2017). Diagonal-norm upwind SBP operators. *Journal of Computational Physics*, 335, 283–310.
doi:10.1016/j.jcp.2017.01.042

Mattsson, K., Niemelä, O., and Winters, A. R. (2027). Boundary-optimized closures for diagonal-norm upwind SBP operators.
*Journal of Computational Physics*, 568, 115399. doi:10.1016/j.jcp.2026.115399

Mattsson, K., and Nordström, J. (2004). Summation by parts operators for finite difference approximations of second
derivatives. *Journal of Computational Physics*, 199(2), 503–540. doi:10.1016/j.jcp.2004.03.001

Meza-Fajardo, K. C., and Papageorgiou, A. S. (2008). A nonconvolutional, split-field, perfectly matched layer for wave
propagation in isotropic and anisotropic elastic media: stability analysis. *Bulletin of the Seismological Society of
America*, 98(4), 1811–1836. doi:10.1785/0120070223

O'Reilly, O., Yeh, T.-Y., Olsen, K. B., Hu, Z., Breuer, A., Roten, D., and Goulet, C. A. (2022). A high-order
finite-difference method on staggered curvilinear grids for seismic wave propagation applications with topography.
*Bulletin of the Seismological Society of America*, 112(1), 3–22. doi:10.1785/0120210096

Petersson, N. A., and Sjögreen, B. (2015). Wave propagation in anisotropic elastic materials and curvilinear coordinates
using a summation-by-parts finite difference method. *Journal of Computational Physics*, 299, 820–841.
doi:10.1016/j.jcp.2015.07.023

Ranocha, H. (2021). SummationByPartsOperators.jl: A Julia library of provably stable semidiscretization techniques with
mimetic properties. *Journal of Open Source Software*, 6(64), 3454. doi:10.21105/joss.03454

Svärd, M., and Nordström, J. (2014). Review of summation-by-parts schemes for initial–boundary-value problems. *Journal of
Computational Physics*, 268, 17–38. doi:10.1016/j.jcp.2014.02.031

Williams, C., and Duru, K. (2024). Full-spectrum dispersion relation preserving summation-by-parts operators. *SIAM
Journal on Numerical Analysis*, 62(4), 1565–1588. doi:10.1137/23m1586471

Wiratama, K., Duru, K., and Kim, Y. (2026). A space-time dual-pairing summation-by-parts framework for forward and
adjoint wave equations. Preprint, arXiv:2603.17014.

Zhang, W., and Shen, Y. (2010). Unsplit complex frequency-shifted PML implementation using auxiliary differential
equations for seismic wave modeling. *Geophysics*, 75(4), T141–T154. doi:10.1190/1.3463431

Zhang, Z., Zhang, W., and Chen, X. (2014). Complex frequency-shifted multi-axial perfectly matched layer for elastic wave
modelling on curvilinear grids. *Geophysical Journal International*, 198(1), 140–153. doi:10.1093/gji/ggu124
