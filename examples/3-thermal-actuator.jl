"""
Implementation of the linear thermal actuator from
O. Sigmund
Design of multiphysics actuators using topology optimization - Part I: One-material structures
Computer Methods in Applied Mechanics and Engineering (2000)
"""

using TopOptTools

using Ferrite, FerriteGmsh
using TimerOutputs, Printf, GLMakie
import FerriteViz

# power law interpolation of the stiffness (SIMP)
struct SIMP{CT<:SymmetricTensor{4}}
    C_solid::CT # elasticity tensor of the solid material
    C_void::CT # elasticity tensor of the void material
    penal::Float64
end
# interpolated elasticity tensor, used by the stiffness and by the thermal load
elasticity_tensor(simp::SIMP, ρ) = simp.C_void + ρ^simp.penal * (simp.C_solid - simp.C_void)

# element stiffness matrix of linear elasticity, ∫ ∇ˢδu : C(xe) : ∇ˢu dΩ
function (simp::SIMP)(Ke, xe, cellvalues)
    C = elasticity_tensor(simp, xe[1])

    fill!(Ke, 0.0)
    for q in 1:getnquadpoints(cellvalues)
        dΩ = getdetJdV(cellvalues, q)
        for i in 1:getnbasefunctions(cellvalues)
            ∇ˢδu = shape_symmetric_gradient(cellvalues, q, i)
            for j in 1:i # lower triangle, Ke is symmetric
                Ke[i, j] += ∇ˢδu ⊡ C ⊡ shape_symmetric_gradient(cellvalues, q, j) * dΩ
            end
        end
    end
    for j in axes(Ke, 2), i in 1:j-1
        Ke[i, j] = Ke[j, i]
    end
end

# thermal expansion load, the eigenstress uses the interpolated stiffness: σ0 = C(xe) : α ΔT
struct ThermalLoad{S<:SIMP,AT} <: DesignDependentLoad{2}
    simp::S
    α::AT # thermal expansion tensor
    ΔT::Float64
end
# element load vector of the eigenstress, ∫ ∇ˢδu : σ0(xe) dΩ
function TopOptTools.element_load!(fe, xe, cellvalues, load::ThermalLoad)
    σ0 = elasticity_tensor(load.simp, xe[1]) ⊡ load.α * load.ΔT

    fill!(fe, 0.0)
    for q in 1:getnquadpoints(cellvalues)
        dΩ = getdetJdV(cellvalues, q)
        for i in 1:getnbasefunctions(cellvalues)
            fe[i] += shape_symmetric_gradient(cellvalues, q, i) ⊡ σ0 * dΩ
        end
    end
end

function thermal_actuator(volfrac, rρ)
    reset_timer!()

    # read mesh
    mesh_file = "examples/models/mbb.msh" # this example contains a rectangular mesh
    grid = redirect_stdout(() -> togrid(mesh_file), devnull) # suppress print from the Gmsh.jl call inside togrid
    @info "Done reading $(mesh_file): $(getnnodes(grid)) nodes, $(getncells(grid)) elements"

    ip = Lagrange{RefQuadrilateral,1}() # linear elements
    qr = QuadratureRule{RefQuadrilateral}(2) # 2 point quadrature

    # physical sets not defined in the mesh file
    xmax = maximum([n.x[1] for n in getnodes(grid)])
    ymax = maximum([n.x[2] for n in getnodes(grid)])
    addfacetset!(grid, "left", x -> x[1] ≈ 0.0) # left edge
    addfacetset!(grid, "top", x -> x[2] ≈ ymax) # top edge
    addfacetset!(grid, "bottom", x -> x[2] ≈ 0.0) # bottom edge
    addnodeset!(grid, "output", x -> x[1] ≈ xmax && x[2] ≈ 0.0) # bottom right corner

    # BCs
    constraints = [
        Dirichlet(:u, getfacetset(grid, "left"), (x, t) -> [0.0, 0.0]), # fixed
        Dirichlet(:u, getfacetset(grid, "top"), (x, t) -> [0.0, 0.0]), # fixed
        Dirichlet(:u, getfacetset(grid, "bottom"), (x, t) -> 0.0, [2]), # symmetry
    ]

    # FE model
    model = FEModel(; grid, ip, qr, constraints)

    # initialize design variables
    x = fill(volfrac, getncells(grid))
    xmin = zeros(getncells(grid))
    xmax = ones(getncells(grid))

    # isotropic material
    E_solid = 200e3 # MPa
    E_void = 1e-6 # MPa
    nu = 0.31
    S(E) = [1/E -nu/E 0;
        -nu/E 1/E 0;
        0 0 2(1+nu)/E] # plane stress
    C_solid = fromvoigt(SymmetricTensor{4,2,Float64}, inv(S(E_solid)))
    C_void = fromvoigt(SymmetricTensor{4,2,Float64}, inv(S(E_void)))

    # initialize FE solver
    mat_interp = SIMP(C_solid, C_void, 3.0)
    fesolver = FEA(model, mat_interp, Val(1)) # 1 design variable per element

    # loads: uniform heating, depends on the design through the interpolated stiffness
    α = 15e-6 * one(Tensor{2,2}) # K^(-1)
    ΔT = 100.0 # K
    loads = [
        ThermalLoad(mat_interp, α, ΔT),
    ]
    f = zeros(ndofs(model.dh))

    # output: x displacement at node "output", connected to a spring of stiffness kspring
    kspring = 10.0 # N/mm
    L = compute_rhs([NodalLoad("output", (-1.0, 0.0))], model) # flip sign so we maximize it
    output_dof = findfirst(L .!= 0) # we will manually put the spring on this dof

    @timeit "build filters" begin
        @info "Building density filter with radius $rρ"
        density_filter = ConvolutionFilter(rρ, model)
    end

    # initialize MMA
    m, n = 1, length(x)
    a0mma, amma, cmma, dmma = 1.0, zeros(m), fill(1000.0, m), zeros(m)
    mma = MMAWorkspace(m, n, xmin, xmax, a0mma, amma, cmma, dmma, move=0.1)

    @info "Starting optimization"
    try
        # plot initial design
        fig = Figure()
        ax = Axis(fig[1, 1], aspect=DataAspect(), xautolimitmargin=(0, 0), yautolimitmargin=(0, 0))

        ds = FerriteViz.FEData(model.dh, fesolver.solution)
        FerriteViz.cellplot!(ax, ds, x, colormap=:binary)
        display(fig)

        # preallocate sensitivities
        dudx = similar(x)
        dgdx = zeros(1, getncells(grid))
        dudxPhys = similar(x)
        dvdxPhys = model.elemvol / sum(model.elemvol) / volfrac

        maxiter = 500
        for loop in 1:maxiter+1
            @timeit "filter" xPhys = density_filter(x)

            @timeit "assemble stiffness" begin
                update_stiffness!(fesolver, xPhys)
                fesolver.K[output_dof, output_dof] += kspring # the spring does not depend on the design
            end
            @timeit "assemble load vector" f = compute_rhs!(f, loads, model, xPhys)
            @timeit "linear solve" u = solve!(fesolver, f)

            @timeit "evaluate functions" begin
                # Objective: output displacement
                u_out = L ⋅ u

                # Constraint: max volume fraction
                g = [xPhys ⋅ dvdxPhys - 1]
            end

            @timeit "sensitivity analysis" begin
                # adjoint system K λ = L
                adjoint_solve!(fesolver, L)
                # du_out/dxPhys = -λᵀ (∂K/∂xPhys u - ∂f/∂xPhys), includes the design dependent loads
                adjoint_sensitivities!(dudxPhys, fesolver, loads)

                # chain rule through the filter: dJ/dx = Hᵀ dJ/dxPhys
                dudx .= density_filter'(dudxPhys)
                dgdx[1, :] .= density_filter'(dvdxPhys)
            end

            # log and plot
            change = norm(x - mma.xold1, Inf)
            @info @sprintf "It = %4d | u_out = %7.4f | change = %8.2e" (loop - 1) -u_out change
            empty!(ax)
            FerriteViz.cellplot!(ax, ds, xPhys, colormap=:binary)

            # Stopping criterion: max change in the design variables, the move limit is 0.05
            change < 0.01 && break

            @timeit "mma update" x .= mma_update!(mma, x, dudx, g, dgdx)
        end
    catch e
        @warn "Computation interrupted - $(typeof(e))"
        # rethrow()
    finally
        print_timer()
    end
end
