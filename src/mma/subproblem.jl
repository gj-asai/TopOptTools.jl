"""
Preallocated memory for the primal-dual interior point solver of the MMA/GCMMA subproblem
"""
struct SubproblemScratch
    # primal variables x and multipliers of the bounds alfa <= x <= beta, with their Newton directions and line search backups
    x::Vector{Float64}
    xsi::Vector{Float64}
    eta::Vector{Float64}
    dx::Vector{Float64}
    dxsi::Vector{Float64}
    deta::Vector{Float64}
    xold::Vector{Float64}
    xsiold::Vector{Float64}
    etaold::Vector{Float64}
    delx::Vector{Float64}
    diagx::Vector{Float64}

    # variables y, multipliers lam of the constraints, multipliers mu of y >= 0, slacks s of the constraints
    y::Vector{Float64}
    lam::Vector{Float64}
    mu::Vector{Float64}
    s::Vector{Float64}
    dy::Vector{Float64}
    dlam::Vector{Float64}
    dmu::Vector{Float64}
    ds::Vector{Float64}
    yold::Vector{Float64}
    lamold::Vector{Float64}
    muold::Vector{Float64}
    sold::Vector{Float64}
    gvec::Vector{Float64}
    gcol::Vector{Float64}
    dely::Vector{Float64}
    dellam::Vector{Float64}
    diagy::Vector{Float64}

    # reduced (m + 1) x (m + 1) Newton system for (dlam, dz)
    AA::Matrix{Float64}
    bb::Vector{Float64}
end
SubproblemScratch(m::Int, n::Int) = SubproblemScratch((zeros(n) for _ in 1:11)..., (zeros(m) for _ in 1:17)..., zeros(m + 1, m + 1), zeros(m + 1))

"""
    solve_subproblem!(workspace; epsimin=1e-7, maxiter=200)

Solves the MMA/GCMMA subproblem with the primal-dual interior point method of
K. Svanberg, MMA and GCMMA - two methods for nonlinear optimization (2007)

The subproblem is
    min  f̃0(x) + a0 z + Σ (c[i] y[i] + d[i] y[i]^2 / 2)
    s.t. f̃i(x) - a[i] z - y[i] <= 0,  alfa <= x <= beta,  y >= 0,  z >= 0
with f̃0(x) = Σ (p0[j] / (upp[j] - x[j]) + q0[j] / (x[j] - low[j])) and f̃i(x) = Σ (p[i, j] / (upp[j] - x[j]) + q[i, j] / (x[j] - low[j])) + r[i].

The KKT conditions, with the complementarity conditions relaxed by epsi, are solved by a damped Newton method.
epsi is reduced by a factor 10 until it is smaller than `epsimin`.

Uses the fields p0, q0, p, q, r, low, upp, alfa, beta, a0, a, c, d, m, n and sub of the workspace,
and stores the solution in primal_x, primal_y, primal_z and cur_lambda.
"""
function solve_subproblem!(workspace; epsimin=1e-7, maxiter=200)
    @unpack m, n, alfa, beta, c, sub = workspace
    @unpack x, xsi, eta, dx, dxsi, deta, xold, xsiold, etaold = sub
    @unpack y, lam, mu, s, dy, dlam, dmu, ds, yold, lamold, muold, sold = sub

    # initial point
    @. x = (alfa + beta) / 2
    @. xsi = max(1, 1 / (x - alfa))
    @. eta = max(1, 1 / (beta - x))
    fill!(y, 1.0)
    fill!(lam, 1.0)
    fill!(s, 1.0)
    @. mu = max(1, c / 2)
    z = 1.0
    zet = 1.0

    epsi = 1.0
    while epsi > epsimin
        resnorm, resmax = subproblem_residual(workspace, z, zet, epsi)
        iter = 0
        while resmax > 0.9 * epsi && iter < maxiter
            iter += 1

            # Newton direction and largest step that keeps x strictly inside [alfa, beta] and the other variables positive
            dz, dzet, step = subproblem_newton_direction!(workspace, z, zet, epsi)

            # backtracking line search on the norm of the residual
            xold .= x
            xsiold .= xsi
            etaold .= eta
            yold .= y
            lamold .= lam
            muold .= mu
            sold .= s
            zold, zetold = z, zet
            resnew = 2 * resnorm
            for _ in 1:50
                @. x = xold + step * dx
                @. xsi = xsiold + step * dxsi
                @. eta = etaold + step * deta
                @. y = yold + step * dy
                @. lam = lamold + step * dlam
                @. mu = muold + step * dmu
                @. s = sold + step * ds
                z = zold + step * dz
                zet = zetold + step * dzet
                resnew, resmax = subproblem_residual(workspace, z, zet, epsi)
                resnew <= resnorm && break
                step /= 2
            end
            resnorm = resnew
        end
        epsi *= 0.1
    end

    workspace.primal_x .= x
    workspace.primal_y .= y
    workspace.primal_z = z
    workspace.cur_lambda .= lam
    return workspace.primal_x
end

# norm and maximum absolute value of the residual of the relaxed KKT conditions
function subproblem_residual(workspace, z, zet, epsi)
    @unpack a0, a, c, d, m, n, low, upp, alfa, beta, p0, q0, p, q, r, sub = workspace
    @unpack x, xsi, eta, y, lam, mu, s, gvec = sub

    norm2 = 0.0
    resmax = 0.0
    copyto!(gvec, r) # gvec = f̃i(x)
    @inbounds for j in 1:n
        uxinv = 1 / (upp[j] - x[j])
        xlinv = 1 / (x[j] - low[j])
        plam = p0[j]
        qlam = q0[j]
        for i in 1:m
            plam += p[i, j] * lam[i]
            qlam += q[i, j] * lam[i]
            gvec[i] += p[i, j] * uxinv + q[i, j] * xlinv
        end
        rex = plam * uxinv^2 - qlam * xlinv^2 - xsi[j] + eta[j]
        rexsi = xsi[j] * (x[j] - alfa[j]) - epsi
        reeta = eta[j] * (beta[j] - x[j]) - epsi
        norm2 += rex^2 + rexsi^2 + reeta^2
        resmax = max(resmax, abs(rex), abs(rexsi), abs(reeta))
    end
    for i in 1:m
        rey = c[i] + d[i] * y[i] - mu[i] - lam[i]
        relam = gvec[i] - a[i] * z - y[i] + s[i]
        remu = mu[i] * y[i] - epsi
        res = lam[i] * s[i] - epsi
        norm2 += rey^2 + relam^2 + remu^2 + res^2
        resmax = max(resmax, abs(rey), abs(relam), abs(remu), abs(res))
    end
    rez = a0 - zet - a ⋅ lam
    rezet = zet * z - epsi
    norm2 += rez^2 + rezet^2
    resmax = max(resmax, abs(rez), abs(rezet))

    return sqrt(norm2), resmax
end

# Newton direction of the relaxed KKT conditions. The system is reduced to (m + 1) x (m + 1) unknowns (dlam, dz)
# by eliminating the other variables. Stores the directions in sub and returns (dz, dzet, maximum step length)
function subproblem_newton_direction!(workspace, z, zet, epsi)
    @unpack a0, a, c, d, m, n, low, upp, alfa, beta, p0, q0, p, q, r, sub = workspace
    @unpack x, xsi, eta, dx, dxsi, deta, delx, diagx = sub
    @unpack y, lam, mu, s, dy, dlam, dmu, ds, gvec, gcol, dely, dellam, diagy, AA, bb = sub

    # AA[1:m, 1:m] = diag(s / lam + 1 / diagy) + G diag(1 / diagx) G', with G[i, j] = ∂f̃i/∂x[j]
    # bb[1:m] = dellam + dely / diagy - G (delx / diagx)
    fill!(AA, 0.0)
    fill!(bb, 0.0)
    copyto!(gvec, r)
    @inbounds for j in 1:n
        uxinv = 1 / (upp[j] - x[j])
        xlinv = 1 / (x[j] - low[j])
        xainv = 1 / (x[j] - alfa[j])
        bxinv = 1 / (beta[j] - x[j])
        uxinv2 = uxinv^2
        xlinv2 = xlinv^2
        plam = p0[j]
        qlam = q0[j]
        for i in 1:m
            plam += p[i, j] * lam[i]
            qlam += q[i, j] * lam[i]
            gvec[i] += p[i, j] * uxinv + q[i, j] * xlinv
            gcol[i] = p[i, j] * uxinv2 - q[i, j] * xlinv2
        end
        delx[j] = plam * uxinv2 - qlam * xlinv2 - epsi * xainv + epsi * bxinv
        diagx[j] = 2 * (plam * uxinv2 * uxinv + qlam * xlinv2 * xlinv) + xsi[j] * xainv + eta[j] * bxinv
        diagxinv = 1 / diagx[j]
        for k in 1:m
            gk = gcol[k] * diagxinv
            bb[k] -= gk * delx[j]
            for i in 1:m
                AA[i, k] += gcol[i] * gk
            end
        end
    end
    for i in 1:m
        dely[i] = c[i] + d[i] * y[i] - lam[i] - epsi / y[i]
        dellam[i] = gvec[i] - a[i] * z - y[i] + epsi / lam[i]
        diagy[i] = d[i] + mu[i] / y[i]
        AA[i, i] += s[i] / lam[i] + 1 / diagy[i]
        AA[i, m+1] = a[i]
        AA[m+1, i] = a[i]
        bb[i] += dellam[i] + dely[i] / diagy[i]
    end
    AA[m+1, m+1] = -zet / z
    bb[m+1] = a0 - a ⋅ lam - epsi / z # delz

    # solve for (dlam, dz), m is small
    solution = AA \ bb
    dlam .= @view solution[1:m]
    dz = solution[m+1]

    # recover the other directions, and find the largest step that keeps x strictly inside [alfa, beta]
    # and the other variables positive
    stminv = 1.0
    @inbounds for j in 1:n
        uxinv2 = 1 / (upp[j] - x[j])^2
        xlinv2 = 1 / (x[j] - low[j])^2
        Gdlam = 0.0
        for i in 1:m
            Gdlam += (p[i, j] * uxinv2 - q[i, j] * xlinv2) * dlam[i]
        end
        dx[j] = -(delx[j] + Gdlam) / diagx[j]
        xainv = 1 / (x[j] - alfa[j])
        bxinv = 1 / (beta[j] - x[j])
        dxsi[j] = -xsi[j] + (epsi - xsi[j] * dx[j]) * xainv
        deta[j] = -eta[j] + (epsi + eta[j] * dx[j]) * bxinv
        stminv = max(stminv, -1.01 * dx[j] * xainv, 1.01 * dx[j] * bxinv, -1.01 * dxsi[j] / xsi[j], -1.01 * deta[j] / eta[j])
    end
    for i in 1:m
        dy[i] = (-dely[i] + dlam[i]) / diagy[i]
        dmu[i] = -mu[i] + epsi / y[i] - mu[i] * dy[i] / y[i]
        ds[i] = -s[i] + epsi / lam[i] - s[i] * dlam[i] / lam[i]
        stminv = max(stminv, -1.01 * dy[i] / y[i], -1.01 * dlam[i] / lam[i], -1.01 * dmu[i] / mu[i], -1.01 * ds[i] / s[i])
    end
    dzet = -zet + epsi / z - zet * dz / z
    stminv = max(stminv, -1.01 * dz / z, -1.01 * dzet / zet)

    return dz, dzet, 1 / stminv
end
