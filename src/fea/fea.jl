"""
Contains the physics of the problem. Implements the stiffness calculation for each element
"""
abstract type StiffnessBuilder{nvar} end

"""
Contains the task local data for parallel stiffness assemble
"""
struct StiffnessScratch{CC<:CellCache,CV<:CellValues,F<:Function,JCFG<:ForwardDiff.JacobianConfig,A<:Ferrite.AbstractAssembler}
    cell_cache::CC
    cellvalues::CV
    Ke::Matrix{Float64}
    jac::Matrix{Float64}
    element_fun::F
    cfg::JCFG
    assembler::A
end
function StiffnessScratch(model::FEModel, stiff_builder::StiffnessBuilder, asm::Ferrite.AbstractAssembler, nvar::Int)
    cell_cache = CellCache(model.dh)
    cellvalues = copy(model.cellvalues)
    n_basefuncs = getnbasefunctions(cellvalues)

    Ke = zeros(n_basefuncs, n_basefuncs)
    jac = zeros(n_basefuncs * n_basefuncs, nvar)

    element_stiffness(Ke, xe) = element_stiffness!(Ke, xe, cellvalues, stiff_builder)
    cfg = ForwardDiff.JacobianConfig(
        element_stiffness,
        Ke, zeros(nvar),
        ForwardDiff.Chunk{nvar}()
    )

    return StiffnessScratch(cell_cache, cellvalues, Ke, jac, element_stiffness, cfg, asm)
end

"""
Contains the data necessary for the linear system solve and stores the results.
`stiff_builder` contains the physics that will be used to assemble the stiffness matrix.
"""
struct FEA{nvar,FEM<:FEModel,SB<:StiffnessBuilder{nvar},SS<:StiffnessScratch}
    model::FEM
    ps::MKLPardisoSolver

    x::Vector{Float64}
    stiff_builder::SB

    K::SparseMatrixCSC{Float64,Int}
    ∂Ke∂x::Vector{Matrix{Float64}}
    solution::Vector{Float64}
    chnl::Channel{SS}
end
function FEA(model::FEModel, stiff_builder::StiffnessBuilder{nvar}) where {nvar}
    # preallocate vectors
    x0 = Vector{Float64}(undef, getncells(model.grid) * nvar)
    solution = similar(x0, ndofs(model.dh))

    # preallocate stiffness and sensitivities
    n_basefuncs = getnbasefunctions(model.cellvalues)
    K = allocate_matrix(model.dh)
    ∂Ke∂x = [zeros(n_basefuncs, n_basefuncs) for _ in eachindex(x0)] # distinct matrices, filled in place

    # preallocate thread local containers
    # the Channel needs the concrete scratch type, otherwise take! is type unstable
    scratches = map(1:Threads.nthreads()) do _
        asm = start_assemble(K; fillzero=false)
        StiffnessScratch(model, stiff_builder, asm, nvar)
    end
    chnl = Channel{eltype(scratches)}(length(scratches))
    foreach(s -> put!(chnl, s), scratches)

    ps = MKLPardisoSolver()
    set_matrixtype!(ps, Pardiso.REAL_SYM_POSDEF)
    set_iparm!(ps, 1, 1) # to be able to manually set iparm
    set_iparm!(ps, 12, 1) # tells Pardiso we are giving a CSC matrix instead of CSR

    return FEA(model, ps, x0, stiff_builder, K, ∂Ke∂x, solution, chnl)
end

"""
    solve!(fea::FEA, f::AbstractVector)

Solves the finite element problem with the stiffness matrix stored in `fea` and right hand side `f`.
Stores the result in `fea.solution`
"""
function solve!(fea::FEA, f::AbstractVector)
    pardiso(fea.ps, fea.solution, tril(fea.K), f)
    set_phase!(fea.ps, Pardiso.SOLVE_ITERATIVE_REFINE) # reuse K for next solves
end

"""
    adjoint_sensitivities!(dJdx, lambda, displacements, fea::FEA)

Uses the adjoint system to compute the sensitivities ∂J/∂x of a function J(u).

`lambda` is the vector of adjoint variables, obtained from calling `solve!` with right hand side dJ/du.
`displacements` is the vector of nodal displacements, obtained from calling `solve!` with right hand side equal to the forces vector
"""
function adjoint_sensitivities!(dJdx, lambda, displacements, fea::FEA{nvar}) where {nvar}
    model = fea.model
    ∂Ke∂x = fea.∂Ke∂x
    for cell in CellIterator(model.dh)
        e = cellid(cell)
        dofs = celldofs(cell)

        @views ue, lambdae = displacements[dofs], lambda[dofs]
        for i in 1:nvar
            dJdx[nvar*(e-1)+i] = -dot(lambdae, ∂Ke∂x[nvar*(e-1)+i], ue)
        end
    end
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
                @unpack x, ∂Ke∂x = fea
                @unpack cell_cache, cellvalues, Ke, element_fun, jac, cfg, assembler = scratch

                for e in chunk
                    Ferrite.reinit!(cell_cache, e)
                    Ferrite.reinit!(cellvalues, cell_cache)

                    xe = @view x[nvar*(e-1)+1:nvar*e]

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

# xe is a view of the design vector that contains the variables corresponding to one element
function element_stiffness!(::Matrix, ::AbstractVector, ::CellValues, stiff_builder::StiffnessBuilder)
    throw("Method element_stiffness!(Ke::Matrix, xe::AbstractVector, cv::CellValues, ::$(typeof(stiff_builder))) is not defined")
end
