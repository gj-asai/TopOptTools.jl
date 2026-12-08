"""
Implementation of
M. Amani, G. Asai, C. Jansari, A. Luijten, T. Agrawal, J. Wu, F. Lachaud, J. Morlier and K. Masania
Design and three-dimensional printing of eco-efficient multimaterial structures
Materials & Design (2026)
"""

using TopOptTools

using Ferrite, FerriteGmsh
using TimerOutputs, Printf, GLMakie
import FerriteViz

# multi-material interpolation with orientation: 2 densities and 1 angle per element
mutable struct MMSOMP{CT<:SymmetricTensor{4}}
    C1::CT # elasticity tensor of material 1, fibers along the x axis
    C2::CT # elasticity tensor of material 2, fibers along the x axis
    C_void::CT # elasticity tensor of the void
    penal::Float64
end

# element stiffness matrix of linear elasticity, ∫ ∇ˢδu ⊡ C(xe) ⊡ ∇ˢu dΩ
function (mmsomp::MMSOMP)(Ke, xe, cellvalues)
    ρ1, ρ2, θ = xe
    C1, C2, penal = mmsomp.C1, mmsomp.C2, mmsomp.penal
    C = mmsomp.C_void + rotate(
        ρ1^penal * (1 - ρ2^penal) * C1 +
        (1 - ρ1^penal) * ρ2^penal * C2,
        θ)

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
    return nothing
end

function mm_ecotopopt(comp_max, volfrac, rρ, rθ, angle=0; maxiter=1200)
    reset_timer!()

    # read mesh
    mesh_file = "examples/models/mbb.msh" # this example contains a rectangular mesh
    grid = redirect_stdout(() -> togrid(mesh_file), devnull) # suppress print from the Gmsh.jl call inside togrid
    @info "Done reading $(mesh_file): $(getnnodes(grid)) nodes, $(getncells(grid)) elements"

    # loads and BCs
    xmax = maximum([n.x[1] for n in getnodes(grid)])
    ymax = maximum([n.x[2] for n in getnodes(grid)])
    addfacetset!(grid, "symmetry", x -> x[1] ≈ 0.0) # left edge
    addnodeset!(grid, "support", x -> x[1] ≈ xmax && x[2] ≈ 0.0) # bottom right corner
    addnodeset!(grid, "force", x -> x[1] ≈ 0.0 && x[2] ≈ ymax) # top left corner

    constraints = [
        Dirichlet(:u, getfacetset(grid, "symmetry"), (x, t) -> 0.0, [1]), # block x displacement
        Dirichlet(:u, getnodeset(grid, "support"), (x, t) -> 0.0, [2]), # block y displacement
    ]
    loads = [
        NodalLoad("force", (0.0, -100.0)),
    ]

    # orthotropic materials (carbon and bamboo), longitudinal (l) and transversal (t) properties in MPa
    S(; El, Et, nult, Glt) = [1/El -nult/El 0;
        -nult/El 1/Et 0;
        0 0 1/Glt] # plane stress
    Ccarbon = fromvoigt(SymmetricTensor{4,2,Float64}, inv(S(El=16.7e3, Et=3.7e3, nult=0.33, Glt=1.4e3)))
    Cbamboo = fromvoigt(SymmetricTensor{4,2,Float64}, inv(S(El=10.8e3, Et=4.6e3, nult=0.36, Glt=1.7e3)))

    # CO2 impact per volume of each material (gCO2-eq/mm^3): CO2 intensity × mass density
    CO2_carbon = 10.1 * 1.27
    CO2_bamboo = 2.9 * 1.12

    # isotropic void
    E = 1e-3
    nu = 0.3
    Svoid = [1/E -nu/E 0;
        -nu/E 1/E 0;
        0 0 2(1+nu)/E] # plane stress
    C_void = fromvoigt(SymmetricTensor{4,2,Float64}, inv(Svoid))

    mat_interp = MMSOMP(Ccarbon, Cbamboo, C_void, 1.0)

    # element interpolation and quadrature
    ip = Lagrange{RefQuadrilateral,1}() # linear elements
    qr = QuadratureRule{RefQuadrilateral}(2) # 2 point quadrature

    # FE model
    model = FEModel(; grid, ip, qr, constraints)
    f = compute_rhs(loads, model)

    # initialize design variables
    x = collect(Iterators.flatten(zip(
        fill(volfrac, getncells(grid)),
        fill(volfrac, getncells(grid)),
        fill(deg2rad(angle), getncells(grid))
    )))
    xmin = collect(Iterators.flatten(zip(
        fill(0, getncells(grid)),
        fill(0, getncells(grid)),
        fill(-π, getncells(grid))
    )))
    xmax = collect(Iterators.flatten(zip(
        fill(1, getncells(grid)),
        fill(1, getncells(grid)),
        fill(π, getncells(grid))
    )))

    # auxiliary density fields
    xFilt = copy(x)
    xPhys = copy(x)

    # sensitivities with respect to the physical design, CO2 and volume do not depend on the angle
    dCO2dxPhys = zeros(length(x))
    dCO2dxPhys[1:3:end] .= CO2_carbon * model.elemvol
    dCO2dxPhys[2:3:end] .= CO2_bamboo * model.elemvol
    dcdxPhys = zeros(length(x))
    dvdxPhys = zeros(length(x))
    dvdxPhys[1:3:end] .= model.elemvol
    dvdxPhys[2:3:end] .= model.elemvol

    # sensitivities with respect to the design variables
    dCO2dx = similar(x)
    dcdx = similar(x)
    dvdx = similar(x)
    dgdx = zeros(2, 3 * getncells(grid))

    # initialize linear solver
    fesolver = FEA(model, mat_interp, Val(3)) # 3 design variables per element

    @timeit "build filters" begin
        @info "Building density filter with radius $rρ"
        density_filter = ConvolutionFilter(rρ, model)
        @info "Building orientation filter with radius $rθ"
        orientation_filter = ConvolutionFilter(rθ, model)
    end

    # smoothed Heaviside projection and its derivative
    heaviside(x, β, η) = (tanh(β * η) + tanh(β * (x - η))) / (tanh(β * η) + tanh(β * (1 - η)))
    dheaviside(x, β, η) = β * (1 - tanh(β * (x - η))^2) / (tanh(β * η) + tanh(β * (1 - η)))

    # initial impact
    @views CO2_ini =
        CO2_carbon * xPhys[1:3:end] ⋅ model.elemvol +
        CO2_bamboo * xPhys[2:3:end] ⋅ model.elemvol

    # history of the objective
    history = Float64[]

    # initialize MMA
    m, n = 2, length(x)
    a0mma, amma, cmma, dmma = 1.0, zeros(m), fill(1000.0, m), zeros(m)
    mma = MMAWorkspace(m, n, xmin, xmax, a0mma, amma, cmma, dmma, asyinit=0.1, asyincr=1.1, asydecr=0.6, move=0.5)

    beta = 1
    eta = 0.5
    @info "Starting optimization with beta = $(beta) and p = $(mat_interp.penal)"
    try
        # plot initial design
        fig = Figure()
        ax = Axis(fig[1, 1], aspect=DataAspect(), xautolimitmargin=(0, 0), yautolimitmargin=(0, 0), xgridvisible=false, ygridvisible=false)

        # colormaps with transparency for each material
        cmap1 = GLMakie.Colors.alphacolor.(resample_cmap(:Blues, 11), 0.0:0.1:1.0)
        cmap2 = GLMakie.Colors.alphacolor.(resample_cmap(:Reds, 11), 0.0:0.1:1.0)

        ds = FerriteViz.FEData(model.dh, fesolver.solution)
        FerriteViz.cellplot!(ax, ds, xPhys[1:3:end], colormap=cmap1)
        FerriteViz.cellplot!(ax, ds, xPhys[2:3:end], colormap=cmap2)
        display(fig)

        for loop in 1:maxiter
            @timeit "filter" begin
                @views xFilt[1:3:end] .= density_filter(x[1:3:end])
                @views xFilt[2:3:end] .= density_filter(x[2:3:end])
                @views xFilt[3:3:end] .= orientation_filter(x[3:3:end])
            end
            @timeit "project" begin
                @views xPhys[1:3:end] .= heaviside.(xFilt[1:3:end], beta, eta)
                @views xPhys[2:3:end] .= heaviside.(xFilt[2:3:end], beta, eta)
                @views xPhys[3:3:end] .= xFilt[3:3:end]
            end

            @timeit "assemble stiffness" update_stiffness!(fesolver, xPhys)
            @timeit "linear solve" solve!(fesolver, f)

            @timeit "evaluate functions" begin
                # Objective: CO2 impact
                CO2 = @views CO2_carbon * (xPhys[1:3:end] ⋅ model.elemvol) + CO2_bamboo * (xPhys[2:3:end] ⋅ model.elemvol)

                # Constraint: compliance
                c = f ⋅ fesolver.solution

                # Constraint: volume
                v = @views xPhys[1:3:end] ⋅ model.elemvol + xPhys[2:3:end] ⋅ model.elemvol
            end

            @timeit "sensitivity analysis" begin
                # Compliance: dc/dxPhys = -uᵀ ∂K/∂xPhys u 
                adjoint_sensitivities!(dcdxPhys, fesolver)

                # chain rule through the projection and the filters
                @views dCO2dx[1:3:end] .= density_filter'(dheaviside.(xFilt[1:3:end], beta, eta) .* dCO2dxPhys[1:3:end])
                @views dCO2dx[2:3:end] .= density_filter'(dheaviside.(xFilt[2:3:end], beta, eta) .* dCO2dxPhys[2:3:end])

                @views dcdx[1:3:end] .= density_filter'(dheaviside.(xFilt[1:3:end], beta, eta) .* dcdxPhys[1:3:end])
                @views dcdx[2:3:end] .= density_filter'(dheaviside.(xFilt[2:3:end], beta, eta) .* dcdxPhys[2:3:end])
                @views dcdx[3:3:end] .= orientation_filter'(dcdxPhys[3:3:end])

                @views dvdx[1:3:end] .= density_filter'(dheaviside.(xFilt[1:3:end], beta, eta) .* dvdxPhys[1:3:end])
                @views dvdx[2:3:end] .= density_filter'(dheaviside.(xFilt[2:3:end], beta, eta) .* dvdxPhys[2:3:end])
            end

            # all constraints
            g = [c / comp_max - 1, v / volfrac / sum(model.elemvol) - 1]
            dgdx[1, :] .= dcdx / comp_max
            dgdx[2, :] .= dvdx / volfrac / sum(model.elemvol)

            # Stopping criterion: relative change in the objective function
            change = if loop > 1
                abs(CO2 - history[end]) / history[end]
            else
                Inf
            end
            push!(history, CO2)

            # log and plot
            volfracs = [
                xPhys[1:3:end] ⋅ model.elemvol / sum(model.elemvol),
                xPhys[2:3:end] ⋅ model.elemvol / sum(model.elemvol),
            ]
            formatted_volfracs = join([@sprintf("%5.2f", 100 * f) for f in volfracs], ", ")
            @info @sprintf "It = %4d | CO2 = %8.4f | change = %8.2e | c = %9.4f | volfracs = [%s] %%" loop CO2 change c formatted_volfracs
            empty!(ax)
            FerriteViz.cellplot!(ax, ds, xPhys[1:3:end], colormap=cmap1)
            FerriteViz.cellplot!(ax, ds, xPhys[2:3:end], colormap=cmap2)

            # apply continuation
            if (mma.iter >= 100 && change < 1e-4) || mma.iter >= 200
                # if at max beta, stop the optimization
                beta == 64 && break
                # else, increase beta and p
                beta *= 2
                mat_interp.penal = min(3.0, mat_interp.penal + 1.0)
                @info "Updated beta to $(beta) and p to $(mat_interp.penal)"
                restart!(mma)
            end

            # MMA update
            @timeit "mma update" x .= mma_update!(mma, x, dCO2dx / CO2_ini, g, dgdx)
        end
    catch e
        @warn "Computation interrupted - $(typeof(e))"
        # rethrow()
    finally
        print_timer(title="angle=$(angle)")
    end
end
