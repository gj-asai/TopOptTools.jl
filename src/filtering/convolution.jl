struct ConvolutionFilter{TH<:SparseMatrixCSC}
    H::TH
end

"""
    ConvolutionFilter(radius::Float64, model::FEModel)

Computes the weights of a convolution filter of radius `radius` for the mesh stored in `model`
"""
function ConvolutionFilter(radius, model::FEModel)
    n = getncells(model.grid)

    radius == 0 && return ConvolutionFilter(sparse(I, n, n))

    centers = model.centers
    tree = BallTree(centers)

    iH, jH = Int32[], Int32[]
    sH = Float64[]

    tmp_s = Float64[]
    idx_cols = Int32[]
    for i in 1:n
        empty!(tmp_s)
        empty!(idx_cols)

        @views inrange!(idx_cols, tree, centers[:, i], radius)
        for j in idx_cols
            dist = @views norm(centers[:, i] - centers[:, j])
            push!(iH, i)
            push!(jH, j)
            push!(tmp_s, radius - dist)
        end

        # normalize row
        tmp_s ./= sum(tmp_s)
        append!(sH, tmp_s)
    end

    H = sparse(iH, jH, sH)
    return ConvolutionFilter(H)
end

"""
    (f::ConvolutionFilter)(x::AbstractVector)

Filters `x`, returns a new vector. Its transpose is applied with `f'(ȳ)`.
"""
(f::ConvolutionFilter)(x::AbstractVector) = f.H * x

Base.adjoint(f::ConvolutionFilter) = TransposedFilter(f)
(t::TransposedFilter{<:ConvolutionFilter})(ȳ::AbstractVector) = t.parent.H' * ȳ
