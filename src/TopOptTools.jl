module TopOptTools

import ForwardDiff

using Ferrite
using LinearAlgebra
using MKL
using NearestNeighbors
using Pardiso
using SparseArrays
using Tensors
using UnPack

export FEModel
export NodalLoad, LinearLoad, compute_rhs, compute_rhs!
export DesignDependentLoad, element_load!
export FEA
export update_stiffness!, solve!, adjoint_solve!, adjoint_sensitivities!
export MMAWorkspace, mma_update!, restart!
export GCMMAWorkspace, gcmma_update!, gcmma_inner_update!
export ConvolutionFilter, PDEFilter

# Finite element analysis
include("fea/femodel.jl")
include("fea/loads.jl")
include("fea/fea.jl")

# MMA
include("mma/subproblem.jl")
include("mma/mma.jl")
include("mma/gcmma.jl")

# Filtering and projection
include("filtering/adjoint.jl")
include("filtering/convolution.jl")
include("filtering/pde.jl")

end # module TopOptTools
