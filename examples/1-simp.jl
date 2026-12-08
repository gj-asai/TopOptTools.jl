"""
Implementation of
E. Andreassen, A. Clausen, M. Schevenels, B. S. Lazarov and O. Sigmund
Efficient topology optimization in MATLAB using 88 lines of code
Structural and Multidisciplinary Optimization (2011)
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
# element stiffness matrix of linear elasticity, ∫ ∇ˢδu : C(xe) : ∇ˢu dΩ
function (simp::SIMP)(Ke, xe, cellvalues)
    ρ = xe[1]
    C = simp.C_void + ρ^simp.penal * (simp.C_solid - simp.C_void)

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

function simp(volfrac, rρ)
    reset_timer!()

    # read mesh
    mesh_file = "examples/models/mbb.msh" # this example contains a rectangular mesh
    grid = redirect_stdout(() -> togrid(mesh_file), devnull) # suppress print from the Gmsh.jl call inside togrid
    @info "Done reading $(mesh_file): $(getnnodes(grid)) nodes, $(getncells(grid)) elements"

    # element interpolation and quadrature
    ip = Lagrange{RefQuadrilateral,1}() # linear elements
    qr = QuadratureRule{RefQuadrilateral}(2) # 2 point quadrature

    # physical sets not defined in the mesh file
    xmax = maximum([n.x[1] for n in getnodes(grid)])
    ymax = maximum([n.x[2] for n in getnodes(grid)])
    addfacetset!(grid, "symmetry", x -> x[1] ≈ 0.0) # left edge
    addnodeset!(grid, "support", x -> x[1] ≈ xmax && x[2] ≈ 0.0) # bottom right corner
    addnodeset!(grid, "force", x -> x[1] ≈ 0.0 && x[2] ≈ ymax) # top left corner

    # loads and BCs
    constraints = [
        Dirichlet(:u, getfacetset(grid, "symmetry"), (x, t) -> 0.0, [1]), # block x displacement
        Dirichlet(:u, getnodeset(grid, "support"), (x, t) -> 0.0, [2]), # block y displacement
    ]
    loads = [
        NodalLoad("force", (0.0, -1.0)),
    ]

    # FE model
    model = FEModel(; grid, ip, qr, constraints)
    f = compute_rhs(loads, model)

    # initialize design variables
    x = fill(volfrac, getncells(grid))
    xmin = zeros(getncells(grid))
    xmax = ones(getncells(grid))

    # isotropic material
    E_solid = 1.0
    E_void = 1e-9
    nu = 0.3
    S(E) = [1/E -nu/E 0;
        -nu/E 1/E 0;
        0 0 2(1+nu)/E] # plane stress
    C_solid = fromvoigt(SymmetricTensor{4,2,Float64}, inv(S(E_solid)))
    C_void = fromvoigt(SymmetricTensor{4,2,Float64}, inv(S(E_void)))

    # initialize FE solver
    mat_interp = SIMP(C_solid, C_void, 3.0)
    fesolver = FEA(model, mat_interp, Val(1)) # 1 design variable per element

    @timeit "build filters" begin
        @info "Building density filter with radius $rρ"
        density_filter = ConvolutionFilter(rρ, model)
    end

    # initialize MMA
    m, n = 1, length(x)
    a0mma, amma, cmma, dmma = 1.0, zeros(m), fill(1000.0, m), zeros(m)
    mma = MMAWorkspace(m, n, xmin, xmax, a0mma, amma, cmma, dmma)

    @info "Starting optimization"
    try
        # plot initial design
        fig = Figure()
        ax = Axis(fig[1, 1], aspect=DataAspect(), xautolimitmargin=(0, 0), yautolimitmargin=(0, 0))

        ds = FerriteViz.FEData(model.dh, fesolver.solution)
        FerriteViz.cellplot!(ax, ds, x, colormap=:binary)
        display(fig)

        # preallocate sensitivities
        dcdx = similar(x)
        dgdx = zeros(1, getncells(grid))
        dcdxPhys = similar(x)
        dvdxPhys = model.elemvol / sum(model.elemvol) / volfrac

        maxiter = 500
        for loop in 1:maxiter+1
            @timeit "filter" xPhys = density_filter(x)

            @timeit "assemble stiffness" update_stiffness!(fesolver, xPhys)
            @timeit "linear solve" u = solve!(fesolver, f)

            @timeit "evaluate functions" begin
                # Objective: compliance
                c = f ⋅ u

                # Constraint: max volume fraction
                g = [xPhys ⋅ dvdxPhys - 1]
            end

            @timeit "sensitivity analysis" begin
                adjoint_sensitivities!(dcdxPhys, fesolver)

                # chain rule through the filter: dJ/dx = Hᵀ dJ/dxPhys
                dcdx .= density_filter'(dcdxPhys)
                dgdx[1, :] .= density_filter'(dvdxPhys)
            end

            # log and plot
            change = norm(x - mma.xold1, Inf)
            @info @sprintf "It = %4d | c = %10.4f | change = %8.2e" (loop - 1) c change
            empty!(ax)
            FerriteViz.cellplot!(ax, ds, xPhys, colormap=:binary)

            # Stopping criterion: max change in the design variables
            change < 0.1 && break

            @timeit "mma update" x .= mma_update!(mma, x, dcdx, g, dgdx)
        end
    catch e
        @warn "Computation interrupted - $(typeof(e))"
        # rethrow()
    finally
        print_timer()
    end
end
