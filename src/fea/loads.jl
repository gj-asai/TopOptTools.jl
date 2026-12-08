abstract type Load{dim} end
abstract type DesignIndependentLoad{dim} <: Load{dim} end

"""
    DesignDependentLoad{dim}

Supertype of loads that depend on the design variables. Each subtype holds its parameters and defines
the element load vector through a method of [`element_load!`](@ref).

```julia
# thermal expansion: eigenstress σ0 = C(xe) ⊡ α ΔT, with the stiffness interpolated as in SIMP
struct ThermalLoad{CT,AT} <: DesignDependentLoad{2}
    C::CT
    penal::Float64
    α::AT
    ΔT::Float64
end
function TopOptTools.element_load!(fe, xe, cellvalues, load::ThermalLoad)
    σ0 = xe[1]^load.penal * load.C ⊡ load.α * load.ΔT
    fill!(fe, 0.0)
    for q in 1:getnquadpoints(cellvalues)
        dΩ = getdetJdV(cellvalues, q)
        for i in 1:getnbasefunctions(cellvalues)
            fe[i] += shape_symmetric_gradient(cellvalues, q, i) ⊡ σ0 * dΩ # ∫ ∇ˢδu ⊡ σ0 dΩ
        end
    end
    return nothing
end
```
"""
abstract type DesignDependentLoad{dim} <: Load{dim} end

"""
    element_load!(fe::Vector, xe::AbstractVector, cellvalues::CellValues, load::DesignDependentLoad)

Overwrites `fe` with the load vector of one element, given the design variables of that element `xe`
and `cellvalues` reinitialized on it. Defined by the user for each subtype of `DesignDependentLoad`.

The sensitivities are computed with ForwardDiff: the method is called with `xe` and `fe` holding dual numbers,
so it must be generic in the number type. `fe` must be overwritten completely, not accumulated into.
"""
# fallback with a clearer error. The other arguments are untyped, so that any user method for a concrete
# load type is more specific than this one, whether its arguments are typed or not (otherwise ambiguous)
element_load!(_, _, _, load::DesignDependentLoad) =
    error("element_load!(fe, xe, cellvalues, ::$(typeof(load))) is not defined, see the docstring of DesignDependentLoad")

"""
Load applied directly to the nodal load vector.
Uses the degrees of freedom of the nodeset `nodeset_name`.
Given in units of force
"""
struct NodalLoad{dim} <: DesignIndependentLoad{dim}
    nodeset_name::String
    F::NTuple{dim,Float64}
end

"""
Load added to the weak form of the elasticity equation.
Uses the degrees of freedom of the facetset `faceset_name`.
Given in units of force per length
"""
struct LinearLoad{dim} <: DesignIndependentLoad{dim}
    faceset_name::String
    F::NTuple{dim,Float64}
end

# TODO: create BodyLoad

"""
    compute_rhs(loads::Vector{<:Load}, model::FEModel, [x::AbstractVector])
    compute_rhs!(rhs::AbstractVector, loads::Vector{<:Load}, model::FEModel, [x::AbstractVector])

Returns the nodal forces vector corresponding to the load case `loads` after applying the Dirichlet boundary conditions in `model`.
If `loads` contains design dependent loads, the design variables `x` are necessary to compute them.
Their sensitivities are included by passing `loads` to `adjoint_sensitivities!`.
"""
function compute_rhs!(rhs::AbstractVector, loads::Vector{<:Load}, model::FEModel)
    if any([load isa DesignDependentLoad for load in loads])
        @warn "Ignoring design dependent loads. To include them, use compute_rhs!(rhs, loads, model, x) or compute_rhs(loads, model, x)"
    end

    fill!(rhs, 0.0)
    add_design_independent_loads!(rhs, loads, model)
    apply!(rhs, model.ch)
    return rhs
end

function compute_rhs!(rhs::AbstractVector, loads::Vector{<:Load}, model::FEModel, x::AbstractVector)
    fill!(rhs, 0.0)
    add_design_independent_loads!(rhs, loads, model)
    add_design_dependent_loads!(rhs, loads, model, x, length(x) ÷ getncells(model.grid))
    apply!(rhs, model.ch)
    return rhs
end

compute_rhs(loads::Vector{<:Load}, model::FEModel) = compute_rhs!(zeros(ndofs(model.dh)), loads, model)
compute_rhs(loads::Vector{<:Load}, model::FEModel, x::AbstractVector) = compute_rhs!(zeros(ndofs(model.dh)), loads, model, x)

function add_design_independent_loads!(rhs::AbstractVector, loads::Vector{<:Load}, model::FEModel{dim}) where {dim}
    fe = zeros(getnbasefunctions(model.facetvalues))
    for cell in CellIterator(model.dh)
        dofs = celldofs(cell)

        # nodal forces
        for force in filter(f -> f isa NodalLoad, loads)
            for (i, node) in enumerate(getnodes(cell))
                node in getnodeset(model.grid, force.nodeset_name) || continue
                rhs[dofs[dim*(i-1)+1:dim*i]] .+= force.F
            end
        end

        # linear forces
        for force in filter(f -> f isa LinearLoad, loads)
            fill!(fe, 0.0)
            for facet in 1:nfacets(cell)
                (cellid(cell), facet) in getfacetset(model.grid, force.faceset_name) || continue

                Ferrite.reinit!(model.facetvalues, cell, facet)
                for q_point in 1:getnquadpoints(model.facetvalues)
                    dΓ = getdetJdV(model.facetvalues, q_point)
                    for i in 1:getnbasefunctions(model.facetvalues)
                        δu = shape_value(model.facetvalues, q_point, i)
                        fe[i] += (δu ⋅ force.F) * dΓ
                    end
                end
            end
            assemble!(rhs, dofs, fe)
        end
    end
    return rhs
end

function add_design_dependent_loads!(rhs::AbstractVector, loads::Vector{<:Load}, model::FEModel, x::AbstractVector, nvar::Int)
    dd_loads = filter(f -> f isa DesignDependentLoad, loads)
    isempty(dd_loads) && return rhs

    cellvalues = copy(model.cellvalues)
    n_basefuncs = getnbasefunctions(cellvalues)
    fe, fe_load = zeros(n_basefuncs), zeros(n_basefuncs)
    xe = zeros(nvar)
    for cell in CellIterator(model.dh)
        e = cellid(cell)
        Ferrite.reinit!(cellvalues, cell)
        copyto!(xe, 1, x, nvar * (e - 1) + 1, nvar)

        fill!(fe, 0.0)
        for load in dd_loads
            element_load!(fe_load, xe, cellvalues, load)
            fe .+= fe_load
        end
        assemble!(rhs, celldofs(cell), fe)
    end
    return rhs
end

# ForwardDiff tag of the derivatives of the element load vectors
struct LoadTag end

# Adds fbarᵀ ∂f/∂x to dJdx, where f = compute_rhs(loads, model, x).
# The prescribed entries of f do not depend on x, so the prescribed entries of fbar are ignored.
# Uses forward mode automatic differentiation of fe(xe) in each element.
function add_load_sensitivities!(dJdx, fbar::AbstractVector, loads::Vector{<:Load}, model::FEModel, x::AbstractVector)
    dd_loads = filter(f -> f isa DesignDependentLoad, loads)
    isempty(dd_loads) && return dJdx
    nvar = length(x) ÷ getncells(model.grid)
    return add_load_sensitivities!(dJdx, fbar, dd_loads, model, x, Val(nvar))
end

function add_load_sensitivities!(dJdx, fbar::AbstractVector, dd_loads::Vector, model::FEModel, x::AbstractVector, ::Val{nvar}) where {nvar}
    prescribed = falses(ndofs(model.dh))
    prescribed[model.ch.prescribed_dofs] .= true

    cellvalues = copy(model.cellvalues)
    n_basefuncs = getnbasefunctions(cellvalues)
    D = ForwardDiff.Dual{LoadTag,Float64,nvar}
    fe_dual, xe_dual = zeros(D, n_basefuncs), zeros(D, nvar)
    λe = zeros(n_basefuncs)
    for cell in CellIterator(model.dh)
        e = cellid(cell)
        Ferrite.reinit!(cellvalues, cell)
        # xe_dual[i] = xe[i] + ε_i: value of the design variable, unit derivative in direction i
        for i in 1:nvar
            xe_dual[i] = D(x[nvar*(e-1)+i], ForwardDiff.Partials(ntuple(j -> Float64(i == j), Val(nvar))))
        end
        for (i, dof) in enumerate(celldofs(cell))
            λe[i] = prescribed[dof] ? 0.0 : fbar[dof]
        end

        for load in dd_loads
            element_load!(fe_dual, xe_dual, cellvalues, load)
            # λeᵀ ∂fe/∂xe_k
            for k in 1:nvar, i in 1:n_basefuncs
                dJdx[nvar*(e-1)+k] += λe[i] * ForwardDiff.partials(fe_dual[i], k)
            end
        end
    end
    return dJdx
end
