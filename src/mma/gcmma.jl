"""
Preallocates all memory used by the GCMMA solver
"""
mutable struct GCMMAWorkspace
    asyinit::Float64
    asyincr::Float64
    asydecr::Float64
    asymove::Float64
    move::Float64

    a0::Float64
    a::Vector{Float64}
    c::Vector{Float64}
    d::Vector{Float64}
    m::Int
    n::Int

    low::Vector{Float64}
    upp::Vector{Float64}
    alfa::Vector{Float64}
    beta::Vector{Float64}

    p0::Vector{Float64}
    q0::Vector{Float64}
    p::Matrix{Float64}
    q::Matrix{Float64}
    r0::Float64
    r::Vector{Float64}

    # conservativeness parameters (rho in Svanberg's paper)
    raa0::Float64
    raa::Vector{Float64}

    # function values and gradients at the expansion point xold1
    obj::Float64
    cons::Vector{Float64}
    dobjdx::Vector{Float64}
    dconsdx::Matrix{Float64}

    # values of the approximations at the subproblem solution primal_x
    obj_app::Float64
    cons_app::Vector{Float64}

    xmin::Vector{Float64}
    xmax::Vector{Float64}
    xold1::Vector{Float64}
    xold2::Vector{Float64}

    primal_x::Vector{Float64}
    primal_y::Vector{Float64}
    primal_z::Float64
    cur_lambda::Vector{Float64}
    sub::SubproblemScratch

    iter::Int
    inner_iter::Int
end

"""
    GCMMAWorkspace(m::Int, n::Int, xmin, xmax, a0, a, c, d; asyinit=0.5, asyincr=1.2, asydecr=0.7, asymove=0.5, move=0.5)

Prepares an optimization with `m` constraints and `n` design variables.

`a0`, `a`, `c` and `d` are MMA parameters
"""
function GCMMAWorkspace(m::Int, n::Int, xmin, xmax, a0, a, c, d; asyinit=0.5, asyincr=1.2, asydecr=0.7, asymove=0.5, move=0.5)
    a0 > 0 || throw(ArgumentError("a0 must be positive"))
    all(>=(0), a) && all(>=(0), c) && all(>=(0), d) || throw(ArgumentError("a, c and d must be non negative"))
    all(i -> c[i] + d[i] > 0, 1:m) || throw(ArgumentError("c[i] + d[i] must be positive for every constraint"))
    GCMMAWorkspace(
        asyinit, asyincr, asydecr, asymove, move, a0, a, c, d, m, n,
        Vector{Float64}(undef, n), Vector{Float64}(undef, n), Vector{Float64}(undef, n), Vector{Float64}(undef, n), # low upp alfa beta
        Vector{Float64}(undef, n), Vector{Float64}(undef, n), # p0 q0
        Matrix{Float64}(undef, m, n), Matrix{Float64}(undef, m, n), 0.0, Vector{Float64}(undef, m), # p q r0 r
        0.0, Vector{Float64}(undef, m), # raa0 raa
        0.0, Vector{Float64}(undef, m), Vector{Float64}(undef, n), Matrix{Float64}(undef, m, n), # obj cons dobjdx dconsdx
        0.0, Vector{Float64}(undef, m), # obj_app cons_app
        xmin, xmax, Vector{Float64}(undef, n), Vector{Float64}(undef, n), # xmin xmax xold1 xold2
        Vector{Float64}(undef, n), Vector{Float64}(undef, m), 0.0, # primal_x primal_y primal_z
        Vector{Float64}(undef, m), SubproblemScratch(m, n), # cur_lambda sub
        1, 0, # iter inner_iter
    )
end

"""
    gcmma_update!(workspace, x, obj, dobjdx, cons, dconsdx)

Outer GCMMA iteration. Returns a candidate for the updated design variables, solving the GCMMA subproblem with a primal-dual interior point method.

`x` must have size `(n,)`, `obj` is the objective value, `dobjdx` must have size `(n,)`,
`cons` must have size `(m,)`, and `dconsdx` must have size `(m, n)`

The candidate must then be checked with `gcmma_inner_update!` until the approximations are conservative:
```julia
xnew = gcmma_update!(gcmma, x, obj, dobjdx, cons, dconsdx)
for inner in 1:maxinner
    obj_new, cons_new = evaluate(xnew) # only function values are needed, no sensitivities
    conservative, xnew = gcmma_inner_update!(gcmma, obj_new, cons_new)
    conservative && break
end
x .= xnew
```
"""
function gcmma_update!(workspace, x, obj, dobjdx, cons, dconsdx)
    @unpack asyinit, asyincr, asydecr, asymove, move, m, n, iter = workspace
    @unpack low, upp, alfa, beta = workspace
    @unpack xmin, xmax, xold1, xold2 = workspace

    raaeps = 1e-6
    albefa = 0.1

    # store the function values and gradients at the expansion point, needed again by the inner iterations
    workspace.obj = obj
    copyto!(workspace.cons, cons)
    copyto!(workspace.dobjdx, dobjdx)
    copyto!(workspace.dconsdx, dconsdx)

    # update asymptotes
    # no need to do this in parallel because it is much cheaper than solving the subproblem
    raa0 = 0.0
    raa = fill!(workspace.raa, 0.0)
    for j in 1:n
        xmaxmin = max(xmax[j] - xmin[j], 1e-5)

        if iter < 2.5
            low[j] = x[j] - asyinit * xmaxmin
            upp[j] = x[j] + asyinit * xmaxmin
        else
            gamma = 1.0
            variation = (x[j] - xold1[j]) * (xold1[j] - xold2[j])
            if variation < 0
                gamma = asydecr
            elseif variation > 0
                gamma = asyincr
            end

            low[j] = x[j] - gamma * (xold1[j] - low[j])
            upp[j] = x[j] + gamma * (upp[j] - xold1[j])

            low[j] = max(x[j] - 10 * xmaxmin, min(low[j], x[j] - 0.01 * xmaxmin))
            upp[j] = max(x[j] + 0.01 * xmaxmin, min(upp[j], x[j] + 10 * xmaxmin))
        end

        ux = upp[j] - x[j]
        xl = x[j] - low[j]

        # the external move limit is part of the subproblem bounds, so the solution stays a subproblem optimum
        alfa[j] = max(xmin[j], low[j] + albefa * xl, x[j] - asymove * xmaxmin, x[j] - move)
        beta[j] = min(xmax[j], upp[j] - albefa * ux, x[j] + asymove * xmaxmin, x[j] + move)

        # initial conservativeness parameters
        raa0 += abs(dobjdx[j]) * xmaxmin
        for i in 1:m
            raa[i] += abs(dconsdx[i, j]) * xmaxmin
        end
    end
    workspace.raa0 = max(raaeps, 0.1 / n * raa0)
    @. raa = max(raaeps, 0.1 / n * raa)

    # update state, xold1 is now the expansion point of the approximations
    workspace.iter += 1
    workspace.inner_iter = 0
    xold2 .= xold1
    xold1 .= x

    gcmma_approximations!(workspace)
    gcmma_subproblem!(workspace)

    return workspace.primal_x
end

"""
    gcmma_inner_update!(workspace, obj_new, cons_new)

Inner GCMMA iteration. `obj_new` and `cons_new` are the objective and constraint values evaluated at the last candidate returned by
`gcmma_update!` or `gcmma_inner_update!`.

Returns `(conservative, xnew)`. If the approximations are conservative at the candidate, `conservative == true` and `xnew` is the
candidate itself, which should be accepted as the new design. Otherwise, the approximations are made more conservative and the
subproblem is solved again, returning a new candidate `xnew` that must be evaluated and checked again.
"""
function gcmma_inner_update!(workspace, obj_new, cons_new)
    @unpack m, n, low, upp, xmin, xmax, xold1, primal_x, obj_app, cons_app, raa = workspace

    epsimin = 1e-7

    # check if the approximations are conservative at the candidate
    conservative = obj_new <= obj_app + epsimin && all(cons_new[i] <= cons_app[i] + epsimin for i in 1:m)
    conservative && return true, primal_x

    # increase the conservativeness parameters of the non conservative approximations
    raacof = 0.0
    for j in 1:n
        xmaxmin = max(xmax[j] - xmin[j], 1e-5)
        dx = primal_x[j] - xold1[j]
        raacof += dx^2 * (upp[j] - low[j]) / ((upp[j] - primal_x[j]) * (primal_x[j] - low[j]) * xmaxmin)
    end
    raacof = max(raacof, 1e-12)

    if obj_new > obj_app + 0.5 * epsimin
        workspace.raa0 = min(1.1 * (workspace.raa0 + (obj_new - obj_app) / raacof), 10 * workspace.raa0)
    end
    for i in 1:m
        if cons_new[i] > cons_app[i] + 0.5 * epsimin
            raa[i] = min(1.1 * (raa[i] + (cons_new[i] - cons_app[i]) / raacof), 10 * raa[i])
        end
    end

    workspace.inner_iter += 1
    gcmma_approximations!(workspace)
    gcmma_subproblem!(workspace)

    return false, primal_x
end

# builds the approximations around the expansion point xold1 with the current conservativeness parameters
function gcmma_approximations!(workspace)
    @unpack m, n, low, upp, p0, q0, p, q, r = workspace
    @unpack xmin, xmax, xold1, raa0, raa, cons, dobjdx, dconsdx = workspace
    x = xold1

    r0 = workspace.obj
    copyto!(r, cons)
    for j in 1:n
        xmaxmin = max(xmax[j] - xmin[j], 1e-5)
        ux = upp[j] - x[j]
        xl = x[j] - low[j]

        df_plus = max(dobjdx[j], 0)
        df_minus = max(-dobjdx[j], 0)

        p0[j] = ux^2 * (1.001 * df_plus + 0.001 * df_minus + raa0 / xmaxmin)
        q0[j] = xl^2 * (0.001 * df_plus + 1.001 * df_minus + raa0 / xmaxmin)
        r0 -= p0[j] / ux + q0[j] / xl
        for i in 1:m
            dg_plus = max(dconsdx[i, j], 0)
            dg_minus = max(-dconsdx[i, j], 0)

            p[i, j] = ux^2 * (1.001 * dg_plus + 0.001 * dg_minus + raa[i] / xmaxmin)
            q[i, j] = xl^2 * (0.001 * dg_plus + 1.001 * dg_minus + raa[i] / xmaxmin)
            r[i] -= p[i, j] / ux + q[i, j] / xl
        end
    end
    workspace.r0 = r0
end

# solves the subproblem with a primal-dual interior point method, stores the result in primal_x and the approximation values at primal_x
function gcmma_subproblem!(workspace)
    @unpack m, n, low, upp = workspace
    @unpack p0, q0, p, q, r0, r = workspace
    @unpack primal_x, cons_app = workspace

    # solve the subproblem
    solve_subproblem!(workspace)

    # values of the approximations at the subproblem solution, used to check conservativeness
    workspace.obj_app = sum(p0[j] / (upp[j] - primal_x[j]) + q0[j] / (primal_x[j] - low[j]) for j in 1:n) + r0
    for i in 1:m
        cons_app[i] = sum(p[i, j] / (upp[j] - primal_x[j]) + q[i, j] / (primal_x[j] - low[j]) for j in 1:n) + r[i]
    end
end

function restart!(workspace::GCMMAWorkspace)
    workspace.iter = 1
end
