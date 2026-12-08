"""
Implementation of
G. Asai, C. Jansari, F. Lachaud, K. Masania and J. Morlier
Ecodesign of 3D volumetric fiber-composite structures with topology optimization
Composites: Part A (2025)
"""

using TopOptTools

using Ferrite, FerriteGmsh
using TimerOutputs, Printf, GLMakie
import FerriteViz

# density with power law interpolation and orientation of the fibers around the printing direction,
# 1 density and 1 angle per element
mutable struct SOMP{CT<:SymmetricTensor{4,3},V<:Ferrite.Vec{3}}
    C::CT # elasticity tensor of the solid material, fibers along the x axis
    printing_direction::V # axis of rotation of the fibers
    penal::Float64
end

# element stiffness matrix of linear elasticity, ∫ ∇ˢδu ⊡ C(xe) ⊡ ∇ˢu dΩ
function (somp::SOMP)(Ke, xe, cellvalues)
    ρ, θ = xe
    C = ρ^somp.penal * rotate(somp.C, somp.printing_direction, θ)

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

function printability(ρ, model, print_direction, r_s; overhang_angle=45, β=25)
    d = collect(print_direction / norm(print_direction))
    α = deg2rad(overhang_angle)
    centers = model.centers
    nel = size(centers, 2)

    # slice the domain in layers normal to the printing direction
    elem_size = sum(cbrt, model.elemvol) / nel
    height = vec(d' * centers)
    elm_layer = floor.(Int, (height .- minimum(height)) / elem_size)
    layers = [Int[] for _ in 0:maximum(elm_layer)]
    for e in 1:nel
        push!(layers[elm_layer[e]+1], e)
    end

    # elements in the cone below each element
    NN = TopOptTools.NearestNeighbors
    tree = NN.KDTree(centers, NN.Chebyshev())
    c = [Ferrite.Vec{3}(Tuple(col)) for col in eachcol(centers)]
    dv = Ferrite.Vec{3}(Tuple(d))
    support = map(1:nel) do e
        filter!(NN.inrange(tree, c[e], r_s)) do j
            v = c[j] - c[e]
            j != e && all(<(r_s), abs.(v)) && acos(clamp(-dv ⋅ v / norm(v), -1, 1)) <= π / 2 - α + 1e-3
        end
    end

    # threshold of the projection of the mean printed density of the supports
    T = 3 / 2 / π / (1 - sin(α)) * elem_size^2 / r_s^2
    heaviside(x) = (tanh(β * T) + tanh(β * (x - T))) / (tanh(β * T) + tanh(β * (1 - T)))

    # evaluate the layers from the bottom up
    ϕ = copy(ρ) # printed density
    ρ_s = ones(nel) # self-support
    μ_s = ones(nel) # mean printed density of the supports
    ϕ[layers[1]] .= 1
    bottom = true
    for layer in layers[2:end]
        # the bottom of the part is the first layer that has material, the layers below it are printable
        if bottom && all(<(0.4), ϕ[layer])
            ϕ[layer] .= 1
            continue
        end
        bottom = false

        for e in layer
            μ_s[e] = isempty(support[e]) ? 0.0 : sum(view(ϕ, support[e])) / length(support[e])
        end
        ρ_s[layer] .= heaviside.(μ_s[layer])
        ϕ[layer] .*= ρ_s[layer]
    end

    score = sum(ρ_s .* ρ) / sum(ρ)
    return score, ρ_s .> 0.5
end

function bracket(volfrac, rρ, rθ, angle=nothing; maxiter=100, tol=5e-3, max_grey=0.3)
    reset_timer!()

    # read mesh
    mesh_file = "examples/models/bracket.msh"
    grid = redirect_stdout(() -> togrid(mesh_file), devnull) # suppress print from the Gmsh.jl call inside togrid
    @info "Done reading $(mesh_file): $(getnnodes(grid)) nodes, $(getncells(grid)) elements"

    # element interpolation and quadrature
    ip = Lagrange{RefTetrahedron,1}() # linear elements
    qr = QuadratureRule{RefTetrahedron}(2) # 2 point quadrature

    # loads and BCs
    constraints = [
        Dirichlet(:u, getfacetset(grid, "fixed"), (x, t) -> [0.0, 0.0, 0.0]),
    ]
    loads1 = [
        LinearLoad("force", (0.0, 0.0, 0.39)), # vertical, 355.86 N
    ]
    loads2 = [
        LinearLoad("force", (0.0, -0.414, 0.0)), # horizontal, 378.10 N
    ]

    # transversely isotropic material (flax/PLA) from the rule of mixtures, in MPa
    Efiber, nufiber = 53.5e3, 0.355 # flax
    Ematrix, numatrix = 3.45e3, 0.39 # PLA
    Vfiber = 0.5
    Gfiber, Gmatrix = Efiber / (2(1 + nufiber)), Ematrix / (2(1 + numatrix))
    El = Efiber * Vfiber + Ematrix * (1 - Vfiber)
    Et = Efiber * Ematrix / (Efiber * (1 - Vfiber) + Ematrix * Vfiber)
    nult = nufiber * Vfiber + numatrix * (1 - Vfiber)
    nutt = nult
    Glt = Gfiber * Gmatrix / (Gfiber * (1 - Vfiber) + Gmatrix * Vfiber)
    S = [1/El -nult/El -nult/El 0 0 0;
        -nult/El 1/Et -nutt/Et 0 0 0;
        -nult/El -nutt/Et 1/Et 0 0 0;
        0 0 0 2(1+nutt)/Et 0 0;
        0 0 0 0 1/Glt 0;
        0 0 0 0 0 1/Glt]
    C = fromvoigt(SymmetricTensor{4,3,Float64}, inv(S))

    # fibers rotate around the printing direction (z axis), the penalization starts at 1
    mat_interp = SOMP(C, Ferrite.Vec{3}((0.0, 0.0, 1.0)), 1.0)

    # FE model
    model = FEModel(; grid, ip, qr, constraints)
    f1 = compute_rhs(loads1, model)
    f2 = compute_rhs(loads2, model)

    # passive regions: solid around the bolt holes and the load application
    passive = map(1:getncells(grid)) do i
        sum((model.centers[1:2, i] - [0, 0]) .^ 2) < 10^2 ||
            sum((model.centers[1:2, i] - [0, -38]) .^ 2) < 10^2 ||
            sum((model.centers[1:2, i] - [-148, 18.5]) .^ 2) < 10^2 ||
            sum((model.centers[1:2, i] - [-148, -33.6]) .^ 2) < 10^2 ||
            sum((model.centers[2:3, i] - [-56.8, 44.7]) .^ 2) < 17.8^2
    end

    # initialize design variables
    θ0 = isnothing(angle) ? π * (rand(getncells(grid)) .- 0.5) : fill(deg2rad(angle), getncells(grid))
    x = collect(Iterators.flatten(zip(
        fill(volfrac, getncells(grid)),
        θ0
    )))
    xmin = collect(Iterators.flatten(zip(
        fill(1e-3, getncells(grid)),
        fill(-π, getncells(grid))
    )))
    xmax = collect(Iterators.flatten(zip(
        fill(1, getncells(grid)),
        fill(π, getncells(grid))
    )))
    @views x[1:2:end][passive] .= 1.0

    # sensitivities
    dc1dx = zeros(length(x))
    dc2dx = zeros(length(x))
    dcdx = zeros(length(x))
    dgdx = zeros(1, length(x))
    dgdx[1, 1:2:end] .= model.elemvol / volfrac / sum(model.elemvol) # the volume does not depend on the angle

    # initialize linear solver
    fesolver = FEA(model, mat_interp, Val(2)) # 2 design variables per element

    @timeit "build filters" begin
        @info "Building density filter with radius $rρ"
        density_filter = ConvolutionFilter(rρ, model)
        @info "Building orientation filter with radius $rθ"
        orientation_filter = ConvolutionFilter(rθ, model)
    end

    # fraction of elements with intermediate densities
    greyness(ρ) = count(ρi -> 0.1 < ρi < 0.9, ρ) / length(ρ)

    # history of the objective
    history = Float64[]

    # initialize MMA
    m, n = 1, length(x)
    a0mma, amma, cmma, dmma = 1.0, zeros(m), fill(10000.0, m), zeros(m)
    mma = MMAWorkspace(m, n, xmin, xmax, a0mma, amma, cmma, dmma, asyinit=0.2, asyincr=1.2, asydecr=0.7, move=0.2)

    @info "Starting optimization with p = $(mat_interp.penal)"
    try
        # plot the elements with density above 0.5, colored by the fiber angle
        fig = Figure()
        ax = LScene(fig[1, 1])
        Colorbar(fig[1, 2], colormap=:cyclic_mrybm_35_75_c68_n256, limits=(-180, 180), label="fiber angle (°)")

        ds = FerriteViz.FEData(model.dh, fesolver.solution)
        function plot_design!(ax, x)
            empty!(ax)
            solid = ds |> FerriteViz.CrinkleClip((grid, e) -> x[2*e-1] > 0.5)
            FerriteViz.cellplot!(ax, solid, rad2deg.(x[2:2:end]), colormap=:cyclic_mrybm_35_75_c68_n256, colorrange=(-180, 180))
        end
        plot_design!(ax, x)
        display(fig)

        for loop in 1:maxiter
            @timeit "assemble stiffness" update_stiffness!(fesolver, x)

            # adjoint_sensitivities! uses the primal and adjoint variables of the last solve, so the
            # sensitivities of each load case are computed right after its solve
            @timeit "solve" c1 = f1 ⋅ solve!(fesolver, f1)
            @timeit "sensitivities" adjoint_sensitivities!(dc1dx, fesolver)

            @timeit "solve" c2 = f2 ⋅ solve!(fesolver, f2)
            @timeit "sensitivities" adjoint_sensitivities!(dc2dx, fesolver)

            @timeit "evaluate functions" begin
                # Objective: 8-norm of the compliances of both load cases, differentiable approximation of the max
                obj = (c1^8 + c2^8)^(1 / 8)

                # Constraint: volume
                v = @views x[1:2:end] ⋅ model.elemvol
            end

            @timeit "sensitivity analysis" begin
                # Objective: 8-norm of the compliances
                dcdx .= (c1 / obj)^7 * dc1dx + (c2 / obj)^7 * dc2dx

                # sensitivity filter on the densities
                ρ = @view x[1:2:end]
                @views dcdx[1:2:end] .= density_filter(ρ .* dcdx[1:2:end]) ./ ρ
            end

            # all constraints
            g = [v / volfrac / sum(model.elemvol) - 1]

            # Stopping criterion: relative change in the objective function
            change = if loop > 1
                abs(obj - history[end]) / history[end]
            else
                Inf
            end
            push!(history, obj)

            # log and plot
            grey = @views greyness(x[1:2:end])
            @info @sprintf "It = %4d | obj = %8.4f | change = %8.2e | c1 = %8.4f | c2 = %8.4f | volfrac = %5.2f %% | greyness = %5.2f%%" loop obj change c1 c2 100 * v / sum(model.elemvol) 100grey
            @timeit "plot" plot_design!(ax, x)

            # apply continuation
            if change < tol
                # if the design is penalized and black and white, stop the optimization
                mat_interp.penal >= 3 && grey < max_grey && break
                # else, increase p
                mat_interp.penal += 0.5
                @info "Updated p to $(mat_interp.penal)"
            end

            # MMA update
            @timeit "mma update" x .= mma_update!(mma, x, dcdx, g, dgdx)

            # the passive elements are solid and the angles are filtered in the design variables,
            # weighting each element by its density: θ ← H (ρ θ) / H ρ
            @timeit "orientation filter" begin
                @views x[1:2:end][passive] .= 1.0
                ρ = @view x[1:2:end]
                @views x[2:2:end] .= orientation_filter(ρ .* x[2:2:end]) ./ orientation_filter(ρ)
            end
        end

        # printability of the final design without supports
        @timeit "printability" score, printable = printability(x[1:2:end], model, mat_interp.printing_direction, 1.5 * rρ)
        @info @sprintf "Printability score = %5.2f%%" 100 * score

        # plot the elements with density above 0.5, self-supported in black and not self-supported in red
        ax_print = LScene(fig[1, 3], show_axis=false)
        solid = ds |> FerriteViz.CrinkleClip((grid, e) -> x[2*e-1] > 0.5)
        FerriteViz.cellplot!(ax_print, solid, Float64.(printable), colormap=[:red, :black], colorrange=(0, 1))
    catch e
        @warn "Computation interrupted - $(typeof(e))"
        # rethrow()
    finally
        print_timer(title=isnothing(angle) ? "random initial angles" : "angle=$(angle)")
    end
end
