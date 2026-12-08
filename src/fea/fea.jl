"""
Contains the task local data for parallel stiffness assemble
"""
struct StiffnessScratch{CC<:CellCache,CV<:CellValues,F,JCFG<:ForwardDiff.JacobianConfig,A<:Ferrite.AbstractAssembler}
    cell_cache::CC
    cellvalues::CV
    Ke::Matrix{Float64}
    jac::Matrix{Float64}
    element_fun::F
    cfg::JCFG
    assembler::A
end
function StiffnessScratch(model::FEModel, element_stiffness, asm::Ferrite.AbstractAssembler, ::Val{nvar}) where {nvar}
    cell_cache = CellCache(model.dh)
    cellvalues = copy(model.cellvalues)
    n_basefuncs = getnbasefunctions(cellvalues)

    Ke = zeros(n_basefuncs, n_basefuncs)
    jac = zeros(n_basefuncs * n_basefuncs, nvar)

    element_fun = (Ke, xe) -> element_stiffness(Ke, xe, cellvalues)
    cfg = ForwardDiff.JacobianConfig(element_fun, Ke, zeros(nvar), ForwardDiff.Chunk{nvar}())

    return StiffnessScratch(cell_cache, cellvalues, Ke, jac, element_fun, cfg, asm)
end

"""
    FEA(model::FEModel, element_stiffness, ::Val{nvar})

Contains the data necessary for the assembly and the linear system solve, and stores the results.

The physics and the material model are defined by the function `element_stiffness(Ke, xe, cellvalues)`,
which overwrites `Ke` with the stiffness matrix of one element, given the design variables of that element
`xe` (of length `nvar`) and `cellvalues` reinitialized on it. Its return value is ignored.
It can be a closure or a callable struct that holds the parameters of the material model.

The derivatives ∂Ke/∂xe are computed with ForwardDiff: `element_stiffness` is called with `xe` and `Ke`
holding dual numbers, so it must be generic in the number type (no hard-coded `Float64` containers or
annotations). It should not allocate: it is called for every element in each assembly.
`Ke` must be overwritten completely, not accumulated into.

For parameters that change during the optimization, such as a penalization continuation,
use a mutable callable struct:

```julia
# SIMP with linear elasticity, 1 design variable per element
mutable struct SIMP{CT<:SymmetricTensor{4,2}}
    C::CT # elasticity tensor of the solid material
    penal::Float64
end
function (simp::SIMP)(Ke, xe, cv)
    C = xe[1]^simp.penal * simp.C
    fill!(Ke, 0.0)
    for q in 1:getnquadpoints(cv)
        dΩ = getdetJdV(cv, q)
        for i in 1:getnbasefunctions(cv), j in 1:getnbasefunctions(cv)
            Ke[i, j] += shape_symmetric_gradient(cv, q, i) ⊡ C ⊡ shape_symmetric_gradient(cv, q, j) * dΩ
        end
    end
    return nothing
end

E, nu = 1.0, 0.3
S = [1/E -nu/E 0; -nu/E 1/E 0; 0 0 2(1+nu)/E] # isotropic, plane stress, in Voigt notation
simp = SIMP(fromvoigt(SymmetricTensor{4,2,Float64}, inv(S)), 1.0)
fea = FEA(model, simp, Val(1))
simp.penal += 1 # used from the next update_stiffness! on
```
"""
struct FEA{nvar,FEM<:FEModel,EF,SS<:StiffnessScratch}
    model::FEM
    ps::MKLPardisoSolver

    x::Vector{Float64}
    element_stiffness::EF

    K::SparseMatrixCSC{Float64,Int}
    Kl::SparseMatrixCSC{Float64,Int32}
    Kl_idx::Vector{Int}
    ∂Ke∂x::Vector{Matrix{Float64}}

    solution::Vector{Float64}
    adjoint::Vector{Float64} # adjoint vector with the prescribed dofs set to zero
    chnl::Channel{SS}
end
function FEA(model::FEModel, element_stiffness::EF, ::Val{nvar}) where {EF,nvar}
    nvar isa Int && nvar > 0 || throw(ArgumentError("nvar must be a positive integer, got $(repr(nvar))"))

    # preallocate vectors
    x0 = Vector{Float64}(undef, getncells(model.grid) * nvar)
    solution = zeros(ndofs(model.dh))
    adjoint = zeros(ndofs(model.dh))

    # preallocate stiffness and sensitivities
    n_basefuncs = getnbasefunctions(model.cellvalues)
    K = allocate_matrix(model.dh)
    Kl, Kl_idx = lower_triangle(K)
    ∂Ke∂x = [zeros(n_basefuncs, n_basefuncs) for _ in eachindex(x0)] # distinct matrices, filled in place

    # preallocate thread local containers
    # the Channel needs the concrete scratch type, otherwise take! is type unstable
    scratches = map(1:Threads.nthreads()) do _
        asm = start_assemble(K; fillzero=false)
        StiffnessScratch(model, element_stiffness, asm, Val(nvar))
    end
    chnl = Channel{eltype(scratches)}(length(scratches))
    foreach(s -> put!(chnl, s), scratches)

    ps = MKLPardisoSolver()
    set_matrixtype!(ps, Pardiso.REAL_SYM_POSDEF)
    set_iparm!(ps, 1, 1) # to be able to manually set iparm
    set_iparm!(ps, 12, 1) # tells Pardiso we are giving a CSC matrix instead of CSR

    return FEA{nvar,typeof(model),EF,eltype(scratches)}(model, ps, x0, element_stiffness, K, Kl, Kl_idx, ∂Ke∂x, solution, adjoint, chnl)
end

# sparsity pattern of the lower triangle of K with Int32 indices, and the positions of its entries in K.nzval
function lower_triangle(K::SparseMatrixCSC)
    n = size(K, 2)
    colptr = Vector{Int32}(undef, n + 1)
    colptr[1] = 1
    rowval, idx = Int32[], Int[]
    for j in 1:n
        for k in nzrange(K, j)
            K.rowval[k] >= j || continue
            push!(rowval, K.rowval[k])
            push!(idx, k)
        end
        colptr[j+1] = length(rowval) + 1
    end
    Kl = SparseMatrixCSC{Float64,Int32}(size(K, 1), n, colptr, rowval, zeros(length(rowval)))
    return Kl, idx
end

"""
    update_stiffness!(fea::FEA, x::AbstractVector)

Recomputes the stiffness matrix, using the new design variables `x`.
Needed to update the stiffness matrix before calling `solve!` and `adjoint_sensitivities!`
"""
function update_stiffness!(fea::FEA{nvar}, x::AbstractVector) where {nvar}
    fea.x .= x

    @unpack K, chnl = fea

    start_assemble(K) # zero K out before starting
    for color in fea.model.colors
        # one task per chunk: each task takes a scratch from the channel only once
        chunk_size = cld(length(color), Threads.nthreads())
        @sync for chunk in Iterators.partition(color, chunk_size)
            Threads.@spawn begin
                scratch = take!(chnl)
                ∂Ke∂x = fea.∂Ke∂x
                @unpack cell_cache, cellvalues, Ke, element_fun, jac, cfg, assembler = scratch

                for e in chunk
                    Ferrite.reinit!(cell_cache, e)
                    Ferrite.reinit!(cellvalues, cell_cache)

                    xe = @view fea.x[nvar*(e-1)+1:nvar*e]

                    # update Ke and obtain ∂Ke∂x via automatic differentiation
                    ForwardDiff.jacobian!(jac, element_fun, Ke, xe, cfg)
                    for var_idx = 1:nvar
                        copyto!(∂Ke∂x[nvar*(e-1)+var_idx], view(jac, :, var_idx))
                    end

                    assemble!(assembler, celldofs(cell_cache), Ke)
                end

                put!(chnl, scratch)
            end
        end
    end

    # apply boundary conditions
    apply!(K, fea.model.ch)

    # tell Pardiso to recalculate the numerical factorization in the next solve
    # the sparsity pattern of K doesnt change, skip the symbolic factorization
    if get_phase(fea.ps) == Pardiso.SOLVE_ITERATIVE_REFINE
        set_phase!(fea.ps, Pardiso.NUM_FACT_SOLVE_REFINE)
    end
end

# solves K X = B, factorizing K if it changed since the last solve, and stores the result in X
function factorized_solve!(fea::FEA, X::AbstractVector, B::AbstractVector)
    # the phase is SOLVE_ITERATIVE_REFINE only if K was factorized and not updated since: otherwise copy its
    # values to the lower triangle. Done here and not in update_stiffness!, so that changes made to fea.K
    # after the assembly (e.g. a spring) are included
    if get_phase(fea.ps) != Pardiso.SOLVE_ITERATIVE_REFINE
        Knz, Klnz = fea.K.nzval, fea.Kl.nzval
        @inbounds for (i, k) in enumerate(fea.Kl_idx)
            Klnz[i] = Knz[k]
        end
    end
    pardiso(fea.ps, X, fea.Kl, B)
    set_phase!(fea.ps, Pardiso.SOLVE_ITERATIVE_REFINE) # reuse the factorization in the next solves
    return X
end

"""
    solve!(fea::FEA, f::AbstractVector)

Solves the finite element problem with the stiffness matrix stored in `fea` and right hand side `f`.
Stores the result in `fea.solution`
"""
function solve!(fea::FEA, f::AbstractVector)
    factorized_solve!(fea, fea.solution, f)
    copyto!(fea.adjoint, fea.solution)
    return fea.solution
end

"""
    adjoint_solve!(fea::FEA, df::AbstractVector)

Solves the finite element problem with the stiffness matrix stored in `fea` and right hand side `df`.
Stores the result in `fea.adjoint`
"""
function adjoint_solve!(fea::FEA, df::AbstractVector)
    factorized_solve!(fea, fea.adjoint, df)
end

"""
    adjoint_sensitivities!(dJdx, fea::FEA, [loads::Vector{<:Load}])

Uses the adjoint system to compute the sensitivities dJ/dx of a function J(u), where K(x) u = f(x):

    dJ/dx = -λᵀ (∂K/∂x u - ∂f/∂x)

It uses the primal and adjoint variables stored in `fea.solution` and `fea.adjoint`, from the last calls
of `solve!` and `adjoint_solve!`.

In case `adjoint_solve!` is was not called after `solve!`, the adjoint variables are equal to the primal
variables, i.e. the problem is assumed to be auto-adjoint.

If `loads` contains design dependent loads, their contribution λᵀ ∂f/∂x is included.
"""
function adjoint_sensitivities!(dJdx, fea::FEA{nvar}) where {nvar}
    ∂Ke∂x = fea.∂Ke∂x
    for cell in CellIterator(fea.model.dh)
        e = cellid(cell)
        dofs = celldofs(cell)

        @views ue, λe = fea.solution[dofs], fea.adjoint[dofs]
        for i in 1:nvar
            dJdx[nvar*(e-1)+i] = -dot(λe, ∂Ke∂x[nvar*(e-1)+i], ue)
        end
    end
    return dJdx
end

function adjoint_sensitivities!(dJdx, fea::FEA, loads::Vector{<:Load})
    adjoint_sensitivities!(dJdx, fea)
    add_load_sensitivities!(dJdx, fea.adjoint, loads, fea.model, fea.x)
    return dJdx
end
