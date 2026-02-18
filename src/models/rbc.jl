"""
    models/rbc.jl — RBC Model from Ruge-Murcia (2013)

Stochastic growth model with elastic labor supply.
Faithful translation of the MATLAB code:
  growth_model.m, growth_model_ss.m, SGU.m, GMMOF.m

# Model Variables
- States: x = [K, Z] (capital, technology) in log-deviations
- Controls: y = [C, N, Y] (consumption, labor, output) in
  log-deviations

# Model Equations (in levels, before log substitution)
1. Y - C - (K' - (1-δ)K) = 0          (resource constraint)
2. Y - Z·K^α·N^(1-α) = 0              (production function)
3. C^(-γ) - β·C'^(-γ)·(1 + α·Z'·K'^(α-1)·N'^(1-α) - δ) = 0
                                        (Euler equation)
4. χ·C^γ - (1-α)·Z·K^α·N^(-α) = 0    (intratemporal FOC)
5. log(Z') - ρ·log(Z) = 0             (technology process)

After log substitution (v → exp(v)), the Jacobians are computed
analytically and evaluated at the log steady state.

# Reference
Ruge-Murcia (2013), "GMM Estimation of DSGE Models,"
Handbook of Research Methods and Applications in Empirical
Macroeconomics, Hashimzade & Thornton (Eds.), Edward Elgar.
"""

"""
    RBCParams

Parameters of the RBC model.

# Fields
- `β`: discount factor (estimated, default 0.96)
- `δ`: depreciation rate (fixed, default 0.02)
- `α`: capital share (fixed, default 1/3)
- `γ`: CRRA curvature (estimated, default 1.0)
- `ρ`: AR(1) coefficient of technology (estimated, 0.5)
- `σ`: std of technology innovation (estimated, 0.1)
"""
struct RBCParams
    β::Float64
    δ::Float64
    α::Float64
    γ::Float64
    ρ::Float64
    σ::Float64
end

# Default calibration from Ruge-Murcia (2013)
function RBCParams(;
    β=0.96, δ=0.02, α=1/3,
    γ=1.0, ρ=0.5, σ=0.1
)
    return RBCParams(β, δ, α, γ, ρ, σ)
end

"""
    RBCSolution

First-order perturbation solution of the RBC model.

# Fields
- `gx`: 3×2 decision rule (controls = gx * states)
- `hx`: 2×2 state transition (states' = hx * states + η·ε)
- `η`: 2×1 shock loading vector
- `ss`: steady-state values (named tuple)
"""
struct RBCSolution
    gx::Matrix{Float64}
    hx::Matrix{Float64}
    η::Vector{Float64}
    ss::NamedTuple
end

# ============================================================
# Steady State
# ============================================================

"""
    rbc_steady_state(p::RBCParams) → NamedTuple

Compute the deterministic steady state.

Returns both level and log values.

# Reference
growth_model_ss.m
"""
function rbc_steady_state(p::RBCParams)
    (; β, δ, α, γ) = p

    N = 1.0 / 3.0
    Z = 1.0
    K = ((1.0 / β + δ - 1.0) /
         (α * Z * N^(1 - α)))^(1.0 / (α - 1.0))
    Y = Z * K^α * N^(1 - α)
    C = Y - δ * K
    χ = (1 - α) * Z * K^α * N^(-α) * C^(-γ)

    return (
        N=N, Z=Z, K=K, Y=Y, C=C, χ=χ,
        n=log(N), z=log(Z), k=log(K),
        y=log(Y), c=log(C)
    )
end

# ============================================================
# Analytical Jacobians
# ============================================================

"""
    _rbc_jacobians(p::RBCParams) → (nfx, nfxp, nfy, nfyp)

Compute the Jacobian matrices of the model equations
evaluated at the steady state.

The model is written as E[f(y', y, x', x)] = 0 with the
log substitution v → exp(v). The Jacobians are:
  fx  = ∂f/∂x   (5×2)
  fxp = ∂f/∂x'  (5×2)
  fy  = ∂f/∂y   (5×3)
  fyp = ∂f/∂y'  (5×3)

Variables: x = [K, Z], y = [C, N, Y]
Equations: [resource, production, Euler, intratemporal, tech]

The derivatives are computed by hand from the log-substituted
equations and evaluated at the steady state where all
log-deviations equal the log of the steady-state values.

# Reference
growth_model.m lines 15-22 + anal_deriv.m + num_eval.m
"""
function _rbc_jacobians(p::RBCParams)
    ss = rbc_steady_state(p)
    (; β, δ, α, γ, ρ) = p
    (; N, Z, K, Y, C, χ) = ss

    # nx=2, ny=3, neq=5
    nfx  = zeros(5, 2)
    nfxp = zeros(5, 2)
    nfy  = zeros(5, 3)
    nfyp = zeros(5, 3)

    # --------------------------------------------------------
    # Equation 1: f1 = exp(Y) - exp(C) - (exp(K') -
    #             (1-δ)exp(K))
    # ∂f1/∂K = (1-δ)·exp(K) = (1-δ)·K
    nfx[1, 1] = (1.0 - δ) * K
    # ∂f1/∂Z = 0
    nfx[1, 2] = 0.0
    # ∂f1/∂K' = -exp(K') = -K
    nfxp[1, 1] = -K
    # ∂f1/∂Z' = 0
    nfxp[1, 2] = 0.0
    # ∂f1/∂C = -exp(C) = -C
    nfy[1, 1] = -C
    # ∂f1/∂N = 0
    nfy[1, 2] = 0.0
    # ∂f1/∂Y = exp(Y) = Y
    nfy[1, 3] = Y
    # ∂f1/∂C' = 0, ∂f1/∂N' = 0, ∂f1/∂Y' = 0
    nfyp[1, :] .= 0.0

    # --------------------------------------------------------
    # Equation 2: f2 = exp(Y) - exp(Z)·exp(K)^α·exp(N)^(1-α)
    # = exp(Y) - Z·K^α·N^(1-α)
    # ∂f2/∂K = -α·Z·K^α·N^(1-α) = -α·Y
    #   (using chain rule: d/d(log K) of K^α = α·K^α,
    #    and Z·K^α·N^(1-α) = Y at ss)
    nfx[2, 1] = -α * Y
    # ∂f2/∂Z = -Z·K^α·N^(1-α) = -Y
    nfx[2, 2] = -Y
    # ∂f2/∂K' = 0, ∂f2/∂Z' = 0
    nfxp[2, :] .= 0.0
    # ∂f2/∂C = 0
    nfy[2, 1] = 0.0
    # ∂f2/∂N = -(1-α)·Z·K^α·N^(1-α) = -(1-α)·Y
    nfy[2, 2] = -(1 - α) * Y
    # ∂f2/∂Y = exp(Y) = Y
    nfy[2, 3] = Y
    # ∂f2/∂y' = 0
    nfyp[2, :] .= 0.0

    # --------------------------------------------------------
    # Equation 3: f3 = C^(-γ) - β·C'^(-γ)·(1 + α·Z'·K'^(α-1)
    #             ·N'^(1-α) - δ)
    # With log subst: exp(C)^(-γ) - β·exp(C')^(-γ)·
    #   (1 + α·exp(Z')·exp(K')^(α-1)·exp(N')^(1-α) - δ)
    #
    # Let R' = 1 + α·Z'·K'^(α-1)·N'^(1-α) - δ
    # At ss: R = 1/β
    R_ss = 1.0 / β
    # MPK component: α·Z·K^(α-1)·N^(1-α) = α·Y/K
    mpk = α * Y / K

    # ∂f3/∂K = 0 (K only appears via K')
    nfx[3, 1] = 0.0
    # ∂f3/∂Z = 0
    nfx[3, 2] = 0.0
    # ∂f3/∂K' = -β·C^(-γ)·α·(α-1)·Z·K^(α-1)·N^(1-α)·K'
    #   (chain rule on K': d/d(log K') of K'^(α-1) =
    #    (α-1)·K'^(α-1))
    # = -β·C^(-γ)·α·(α-1)·Z·K^(α-1)·N^(1-α)
    # But we need the full expression multiplied by K
    # (from exp(K')·(∂/∂logK') )
    # Actually: ∂f3/∂(log K') =
    #   -β·C'^(-γ)·α·(α-1)·Z'·K'^(α-1)·N'^(1-α)·K'
    # Wait. Let me redo this properly.
    # f3 = exp(C)^(-γ) - β·exp(C')^(-γ)·
    #       (1 + α·exp(Z')·exp(K')^(α-1)·exp(N')^(1-α) - δ)
    #
    # ∂f3/∂(logK') = -β·C'^(-γ)·
    #   α·(α-1)·Z'·K'^(α-1)·N'^(1-α)·K'
    # Wait no. The derivative of exp(K')^(α-1) w.r.t.
    # log(K') is (α-1)·exp(K')^(α-1)·exp(K') no...
    # d/d(logK') [ exp(logK')^(α-1) ]
    #   = d/d(logK') [ exp((α-1)·logK') ]
    #   = (α-1)·exp((α-1)·logK')
    #   = (α-1)·K'^(α-1)
    # So: ∂f3/∂(logK') = -β·C'^(-γ)·
    #   α·(α-1)·Z'·K'^(α-1)·N'^(1-α)
    # At ss: = -β·C^(-γ)·(α-1)·α·Z·K^(α-1)·N^(1-α)
    #        = -β·C^(-γ)·(α-1)·mpk
    #        = -(α-1)·mpk/R_ss  (since β·C^(-γ)·R_ss =
    #          C^(-γ))
    # Wait: β·C^(-γ)·R_ss = C^(-γ) since Euler holds.
    # So β·C^(-γ) = C^(-γ)/R_ss = C^(-γ)·β
    nfxp[3, 1] = -β * C^(-γ) * (α - 1) * mpk
    # ∂f3/∂(logZ') = -β·C'^(-γ)·α·Z'·K'^(α-1)·N'^(1-α)
    # At ss: = -β·C^(-γ)·mpk = -mpk·C^(-γ)·β
    nfxp[3, 2] = -β * C^(-γ) * mpk
    # ∂f3/∂(logC) = -γ·C^(-γ)  (from first term)
    nfy[3, 1] = -γ * C^(-γ)
    # ∂f3/∂(logN) = 0
    nfy[3, 2] = 0.0
    # ∂f3/∂(logY) = 0
    nfy[3, 3] = 0.0
    # ∂f3/∂(logC') = -β·(-γ)·C'^(-γ)·R_ss = γ·β·C^(-γ)·R_ss
    #             = γ·C^(-γ)  (since β·R_ss = 1)
    nfyp[3, 1] = γ * C^(-γ)
    # ∂f3/∂(logN') = -β·C^(-γ)·α·(1-α)·Z·K^(α-1)·N^(1-α)
    #             = -β·C^(-γ)·(1-α)·mpk
    nfyp[3, 2] = -β * C^(-γ) * (1 - α) * mpk
    # ∂f3/∂(logY') = 0
    nfyp[3, 3] = 0.0

    # --------------------------------------------------------
    # Equation 4: f4 = χ·exp(C)^γ - (1-α)·exp(Z)·exp(K)^α·
    #             exp(N)^(-α)
    # ∂f4/∂(logK) = -(1-α)·α·Z·K^α·N^(-α) = -α·(1-α)·Y/N
    # Wait: (1-α)·Z·K^α·N^(-α) = (1-α)·Y/N
    # d/d(logK) of K^α = α·K^α
    # So ∂f4/∂(logK) = -(1-α)·Z·α·K^α·N^(-α)
    #               = -α·(1-α)·Z·K^α·N^(-α)
    w = (1 - α) * Z * K^α * N^(-α)  # real wage at ss
    nfx[4, 1] = -α * w
    # ∂f4/∂(logZ) = -(1-α)·Z·K^α·N^(-α) = -w
    nfx[4, 2] = -w
    # ∂f4/∂x' = 0
    nfxp[4, :] .= 0.0
    # ∂f4/∂(logC) = χ·γ·C^γ
    nfy[4, 1] = χ * γ * C^γ
    # ∂f4/∂(logN) = -(1-α)·Z·K^α·(-α)·N^(-α) = α·w
    nfy[4, 2] = α * w
    # ∂f4/∂(logY) = 0
    nfy[4, 3] = 0.0
    # ∂f4/∂y' = 0
    nfyp[4, :] .= 0.0

    # --------------------------------------------------------
    # Equation 5: f5 = log(exp(Z')) - ρ·log(exp(Z))
    #           = Z' - ρ·Z
    # After log subst: f5 = logZ' - ρ·logZ (linear)
    # ∂f5/∂(logK) = 0, ∂f5/∂(logZ) = -ρ
    nfx[5, 1] = 0.0
    nfx[5, 2] = -ρ
    # ∂f5/∂(logK') = 0, ∂f5/∂(logZ') = 1
    nfxp[5, 1] = 0.0
    nfxp[5, 2] = 1.0
    # ∂f5/∂y = 0, ∂f5/∂y' = 0
    nfy[5, :] .= 0.0
    nfyp[5, :] .= 0.0

    return nfx, nfxp, nfy, nfyp
end

# ============================================================
# Linear RE Solver (solab.m translation)
# ============================================================

"""
    _solab(A, B, nk) → (f, p)

Solve the linear rational expectations system
    A·z(t+1) = B·z(t)
where z = [states; controls] and nk = number of states.

Returns:
- `f`: decision rule — controls = f * states (ny × nk)
- `p`: law of motion — states' = p * states   (nk × nk)

Uses generalized Schur (QZ) decomposition with eigenvalue
reordering.

# Reference
Paul Klein's solab.m; called from gx_hx.m
"""
function _solab(A::Matrix{Float64},
                B::Matrix{Float64}, nk::Int)
    n = size(A, 1)

    # Generalized Schur decomposition: Q'AZ = S, Q'BZ = T
    # Julia: schur(A, B) gives S, T, Q, Z such that
    #   Q * A * Z' = S, Q * B * Z' = T
    # MATLAB: qz(A, B) gives S, T, Q, Z such that
    #   Q' * A * Z' = S, Q' * B * Z' = T
    # So Julia's Q = MATLAB's Q'
    F = schur(A, B)
    S = F.S
    T = F.T

    # Compute eigenvalues: |T(i,i)/S(i,i)|
    # Stable if < 1, unstable if >= 1
    eig_ratios = zeros(n)
    for i in 1:n
        if abs(S[i, i]) < 1e-13
            eig_ratios[i] = Inf
        else
            eig_ratios[i] = abs(T[i, i] / S[i, i])
        end
    end

    # Reorder: stable eigenvalues (< 1) first
    select = eig_ratios .< 1.0
    n_stable = count(select)

    if n_stable != nk
        @warn "Blanchard-Kahn: $n_stable stable " *
              "eigenvalues, need $nk states."
    end

    # Use ordschur to reorder
    OF = ordschur(F, select)
    S = OF.S
    T = OF.T
    Z = OF.Z

    # Julia convention: Q*A*Z' = S, Q*B*Z' = T
    # MATLAB convention: Q*A*Z = S, Q*B*Z = T
    # So MATLAB's Z = Julia's Z'
    # We extract blocks from Zm = Z' (MATLAB's Z)
    Zm = Z'  # n × n, equivalent to MATLAB's Z
    z11 = Zm[1:nk, 1:nk]
    z21 = Zm[nk+1:n, 1:nk]

    if rank(z11) < nk
        @warn "Invertibility condition violated"
    end

    z11i = z11 \ I(nk)
    s11 = S[1:nk, 1:nk]
    t11 = T[1:nk, 1:nk]

    dyn = s11 \ t11

    f = real(z21 * z11i)  # ny × nk (controls = f * states)
    p = real(z11 * dyn * z11i)  # nk × nk (state transition)

    return f, p
end

# ============================================================
# Model Solver
# ============================================================

"""
    rbc_solve(p::RBCParams) → RBCSolution

Solve the RBC model by first-order perturbation.

Computes the decision rules:
  y(t) = gx · x(t)           (controls as fn of states)
  x(t+1) = hx · x(t) + η·ε  (state transition)

where x = [log(K)-log(K_ss), log(Z)-log(Z_ss)]
      y = [log(C)-log(C_ss), log(N)-log(N_ss),
           log(Y)-log(Y_ss)]

# Reference
SGU.m + gx_hx.m
"""
function rbc_solve(p::RBCParams)
    ss = rbc_steady_state(p)
    nfx, nfxp, nfy, nfyp = _rbc_jacobians(p)

    # Form A and B matrices for solab
    # A = [-fxp, -fyp], B = [fx, fy]
    # Both are neq × (nx + ny) = 5 × 5
    A = hcat(-nfxp, -nfyp)
    B = hcat(nfx, nfy)
    nk = 2  # number of states

    gx, hx = _solab(A, B, nk)

    # Shock loading: η = [0, σ]
    η = [0.0, p.σ]

    return RBCSolution(gx, hx, η, ss)
end

"""
    rbc_solve(θ::Vector{Float64}) → RBCSolution

Solve RBC model from parameter vector [β, ρ, σ, γ].
Fixed: α = 1/3, δ = 0.02.

# Reference
GMMOF.m parameter ordering: [betta, rhoz, sigz, gama]
"""
function rbc_solve(θ::Vector{Float64})
    p = RBCParams(
        β=θ[1], ρ=θ[2], σ=θ[3], γ=θ[4],
        α=1/3, δ=0.02)
    return rbc_solve(p)
end

# ============================================================
# Simulation
# ============================================================

"""
    rbc_simulate(p::RBCParams, T::Int, seed::Int;
        drop::Int=100) → Matrix{Float64}

Simulate T observations from the solved RBC model.

Returns T × 3 matrix: [consumption, labor, output] in
**log-deviations from steady state**.

# Reference
SGU.m lines 29-57
"""
function rbc_simulate(
    p::RBCParams, T::Int, seed::Int;
    drop::Int=100
)
    sol = rbc_solve(p)
    return rbc_simulate(sol, T, seed; drop=drop)
end

"""
    rbc_simulate(sol::RBCSolution, T::Int, seed::Int;
        drop::Int=100) → Matrix{Float64}

Simulate from a pre-solved RBC model.
"""
function rbc_simulate(
    sol::RBCSolution, T::Int, seed::Int;
    drop::Int=100
)
    (; gx, hx, η) = sol
    nx = size(hx, 1)
    ny = size(gx, 1)
    bigt = T + drop

    # Initialize
    rng = Random.MersenneTwister(seed)
    pathx = zeros(nx, bigt)
    pathy = zeros(ny, bigt)

    # Simulate
    for t in 2:bigt
        ε = randn(rng)
        shock = η * ε  # 2 × 1
        pathx[:, t] = hx * pathx[:, t-1] + shock
    end

    for t in 1:bigt
        pathy[:, t] = gx * pathx[:, t]
    end

    # Drop burn-in, return T × 3
    data = pathy[:, drop+1:bigt]'

    return data  # T × 3: [C, N, Y] in log-deviations
end

# ============================================================
# Theoretical Moments (analytical)
# ============================================================

"""
    rbc_theoretical_moments(p::RBCParams) → Vector{Float64}
    rbc_theoretical_moments(θ::Vector{Float64}) →
        Vector{Float64}

Compute theoretical (population) moments analytically
from the first-order solution.

Returns 5 moments (matching GMMOF.m):
1. Var(C)
2. Cov(C, N)
3. Var(N)
4. AutoCov₁(C)  (= Cov(C_t, C_{t-1}))
5. AutoCov₁(N)  (= Cov(N_t, N_{t-1}))

All in **raw units** (log-deviations squared). Multiply
by 10000 to match GMM's percentage scaling.

# Reference
GMMOF.m lines 52-88
"""
function rbc_theoretical_moments(p::RBCParams)
    sol = rbc_solve(p)
    return rbc_theoretical_moments(sol)
end

function rbc_theoretical_moments(θ::Vector{Float64})
    sol = rbc_solve(θ)
    return rbc_theoretical_moments(sol)
end

function rbc_theoretical_moments(sol::RBCSolution)
    (; gx, hx, η) = sol
    nx = size(hx, 1)
    ny = size(gx, 1)

    # Variance of shock vector
    varshock = η * η'  # 2 × 2

    # Unconditional variance of states:
    # vec(Var_x) = (I - hx⊗hx)⁻¹ vec(varshock)
    F22 = kron(hx, hx)
    C2 = vec(varshock)
    Qt = (I(nx^2) - F22) \ C2
    varx = reshape(Qt, nx, nx)

    # Variance of controls: Var_y = gx · Var_x · gx'
    vary = gx * varx * gx'

    # First-order autocovariance of states:
    # AutoCov_x(1) = hx · Var_x
    autox = hx * varx

    # First-order autocovariance of controls:
    # AutoCov_y(1) = gx · AutoCov_x(1) · gx'
    autoy = gx * autox * gx'

    # Make real (should already be, but safety)
    var_yy = real(vary)
    auto_y = real(diag(autoy))

    # Select moments (matching GMMOF.m exactly):
    # [Var(C), Cov(C,N), Var(N), AutoCov(C), AutoCov(N)]
    # Controls order: C=1, N=2, Y=3
    gmom = [
        var_yy[1, 1],   # Var(C)
        var_yy[1, 2],   # Cov(C, N)
        var_yy[2, 2],   # Var(N)
        auto_y[1],      # AutoCov₁(C)
        auto_y[2]       # AutoCov₁(N)
    ]

    return gmom
end

# ============================================================
# Sample Moments from Data
# ============================================================

"""
    rbc_sample_moments(data::Matrix{Float64}) →
        Vector{Float64}

Compute sample moments from observed/simulated data.

# Arguments
- `data`: T × 2 matrix [consumption, labor] in
  log-deviations from steady state

Returns 5 moments matching Wtmat.m/Comp.m:
1. mean(C²)
2. mean(C·N)
3. mean(N²)
4. mean(C_t · C_{t-1})
5. mean(N_t · N_{t-1})

# Reference
Wtmat.m (for data) and Comp.m (for simulated data)
"""
function rbc_sample_moments(data::Matrix{Float64};
                            start::Int=2)
    T = size(data, 1)
    nvar = size(data, 2)
    @assert nvar >= 2

    # Cross-products (upper triangle)
    v1 = data[start:T, 1]
    v2 = data[start:T, 2]
    vars = hcat(v1 .* v1, v1 .* v2, v2 .* v2)

    # First-order autocovariances
    autoc1 = data[start:T, :] .*
             data[start-1:T-1, :]

    return vcat(
        vec(mean(vars, dims=1)),
        vec(mean(autoc1[:, 1:2], dims=1)))
end

# ============================================================
# GMM Interface
# ============================================================

"""
    rbc_gmm_objective(θ, data_moments, W;
        scale=10000.0) → Float64

GMM objective function for the RBC model.

    Q(θ) = [m_data - m_model(θ)]' W⁻¹ [m_data - m_model(θ)]

# Arguments
- `θ`: [β, ρ, σ, γ]
- `data_moments`: 5 × 1 vector of data moments
- `W`: 5 × 5 weighting matrix
- `scale`: multiply theoretical moments by this
  (10000 for percentage scaling, 1 for raw)

# Reference
GMMOF.m
"""
function rbc_gmm_objective(
    θ::Vector{Float64},
    data_moments::Vector{Float64},
    W::Matrix{Float64};
    scale::Float64=1.0
)
    # Enforce constraints
    β = θ[1]
    ρ = θ[2]
    σ = abs(θ[3])
    γ = abs(θ[4])

    if β <= 0 || β >= 1 || abs(ρ) >= 1 || σ <= 0 ||
       γ <= 0
        return 1e10
    end

    try
        gmom = rbc_theoretical_moments(
            [β, ρ, σ, γ]) .* scale
        diff = gmom - data_moments
        return (diff' * inv(W) * diff)::Float64
    catch
        return 1e10
    end
end

"""
    rbc_gmm_moment_fn(θ, data_and_W) → Vector{Float64}

Moment function compatible with the `gmm()` interface.

`data_and_W` is a NamedTuple with fields:
- `data_moments`: sample moments
- `W`: weighting matrix
- `scale`: scaling factor

Returns ḡ(θ) = m_model(θ) * scale - m_data (q × 1).
"""
function rbc_gmm_moment_fn(
    θ::Vector{Float64}, info
)
    β = θ[1]
    ρ = θ[2]
    σ = abs(θ[3])
    γ = abs(θ[4])

    if β <= 0 || β >= 1 || abs(ρ) >= 1 || σ <= 0 ||
       γ <= 0
        return fill(1e5, length(info.data_moments))
    end

    try
        gmom = rbc_theoretical_moments(
            [β, ρ, σ, γ]) .* info.scale
        return gmom - info.data_moments
    catch
        return fill(1e5, length(info.data_moments))
    end
end

# ============================================================
# SMM Interface
# ============================================================

"""
    rbc_smm_simulate(θ, T, seed;
        drop=100) → Matrix{Float64}

Simulate RBC data for SMM. Returns T × 2 matrix [C, N].
"""
function rbc_smm_simulate(
    θ::Vector{Float64}, T::Int, seed::Int;
    drop::Int=100
)
    β = θ[1]
    ρ = θ[2]
    σ = abs(θ[3])
    γ = abs(θ[4])

    if β <= 0 || β >= 1 || abs(ρ) >= 1 || σ <= 0 ||
       γ <= 0
        return fill(NaN, T, 2)
    end

    try
        p = RBCParams(
            β=β, ρ=ρ, σ=σ, γ=γ, α=1/3, δ=0.02)
        data = rbc_simulate(p, T, seed; drop=drop)
        return data[:, 1:2]  # [C, N] only
    catch
        return fill(NaN, T, 2)
    end
end
