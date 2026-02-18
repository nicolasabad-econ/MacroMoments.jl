"""
    gmm.jl — Core GMM estimator for MacroMoments

Implements 1-step, 2-step, iterated, and CUE GMM estimation.

# Reference
- Hansen (1982), "Large Sample Properties of GMM Estimators"
- Ruge-Murcia (2013), Section 3.1
"""

"""
    gmm(g, θ0, data; kwargs...) → GMMResult

Estimate parameters by Generalized Method of Moments.

# Arguments
- `g::Function`: moment function `g(θ, data) → Vector{Float64}`
  returning a q × 1 vector of **average** moment conditions
  ḡ(θ) = (1/T) Σ gₜ(θ).
- `θ0::Vector{Float64}`: starting values (k × 1)
- `data`: anything — passed to `g`

# Keyword Arguments
- `W`: `:identity`, `:optimal`, or a q × q matrix
- `stage`: `:onestep`, `:twostep`, `:iterated`, `:cue`
- `optimizer`: `:lbfgs`, `:nelder_mead`, `:bfgs`
- `g_matrix`: optional function `g_matrix(θ, data) →
  Matrix{Float64}` returning T × q matrix for HAC.
  Required for 2-step/iterated/CUE and proper SEs.
- `S_hat`: pre-computed long-run covariance matrix (q × q).
  Use this for minimum-distance style GMM where HAC is
  computed once from data (e.g., Ruge-Murcia RBC model).
  When provided, overrides g_matrix for S estimation.
- `n_obs`: sample size T (for J-test scaling).
  Required for SE computation.
- `max_iter`: max iterations for iterated GMM (default 100)
- `tol`: convergence tolerance for iterated GMM (default 1e-6)
- `optimizer_options`: Optim.Options to pass to optimizer
- `verbose`: print convergence info (default false)

# Returns
- `GMMResult`

# Reference
Ruge-Murcia (2013), GMM.m and GMMOF.m
"""
function gmm(
    g::Function,
    θ0::Vector{Float64},
    data;
    W::Union{Symbol,Matrix{Float64}}=:identity,
    stage::Symbol=:twostep,
    optimizer::Symbol=:lbfgs,
    g_matrix::Union{Function,Nothing}=nothing,
    S_hat::Union{Matrix{Float64},Nothing}=nothing,
    n_obs::Int=0,
    max_iter::Int=100,
    tol::Float64=1e-6,
    optimizer_options::Union{Optim.Options,Nothing}=nothing,
    verbose::Bool=false
)
    k = length(θ0)
    q = length(g(θ0, data))

    if q < k
        error("Underidentified: q=$q moments < " *
              "k=$k parameters")
    end

    # Default optimizer options
    if optimizer_options === nothing
        optimizer_options = Optim.Options(
            iterations=5000,
            f_reltol=1e-8,
            g_tol=1e-8,
            show_trace=verbose
        )
    end

    if stage === :onestep
        return _gmm_onestep(
            g, θ0, data, W, optimizer, q, k,
            n_obs, g_matrix, S_hat,
            optimizer_options)
    elseif stage === :twostep
        return _gmm_twostep(
            g, θ0, data, optimizer, q, k,
            n_obs, g_matrix, S_hat,
            optimizer_options)
    elseif stage === :iterated
        return _gmm_iterated(
            g, θ0, data, optimizer, q, k,
            n_obs, g_matrix, S_hat, max_iter, tol,
            optimizer_options)
    elseif stage === :cue
        return _gmm_cue(
            g, θ0, data, optimizer, q, k,
            n_obs, g_matrix, S_hat,
            optimizer_options)
    else
        error("Unknown stage: $stage. Use " *
              ":onestep, :twostep, :iterated, or :cue")
    end
end

# --- Internal implementations ---

function _gmm_onestep(
    g, θ0, data, W, optimizer, q, k,
    n_obs, g_matrix, S_hat, opts
)
    # Set up weighting matrix
    W_mat = if W === :identity
        Matrix{Float64}(I, q, q)
    elseif W === :optimal
        if S_hat !== nothing
            _safe_inverse(S_hat)
        else
            error("Cannot use :optimal W in one-step " *
                  "without S_hat. Use :twostep instead.")
        end
    else
        W::Matrix{Float64}
    end

    # Optimize
    θ_hat, fval, converged = _optimize_gmm(
        g, data, W_mat, θ0, optimizer, opts)

    # Compute SEs
    S = _get_S(g, g_matrix, S_hat, θ_hat, data, n_obs, q)
    V, se = _compute_gmm_se(
        g, θ_hat, data, W_mat, S, n_obs)

    # J-test
    g_bar = g(θ_hat, data)
    J_stat, J_pval = _j_test(g_bar, S, n_obs, q, k)

    return GMMResult(
        θ_hat, se, V, J_stat, J_pval,
        q, k, n_obs, W_mat, S, converged, 1, fval)
end

function _gmm_twostep(
    g, θ0, data, optimizer, q, k,
    n_obs, g_matrix, S_hat, opts
)
    # Step 1: identity weighting
    W1 = Matrix{Float64}(I, q, q)
    θ1, _, _ = _optimize_gmm(
        g, data, W1, θ0, optimizer, opts)

    # Compute optimal weighting matrix
    S = _get_S(g, g_matrix, S_hat, θ1, data, n_obs, q)
    W2 = _safe_inverse(S)

    # Step 2: optimal weighting
    θ_hat, fval, converged = _optimize_gmm(
        g, data, W2, θ1, optimizer, opts)

    # Recompute S at θ̂ for SEs (if HAC-based)
    S = _get_S(
        g, g_matrix, S_hat, θ_hat, data, n_obs, q)
    W_final = _safe_inverse(S)

    # SEs: efficient GMM V(θ̂) = (1/T)(G'S⁻¹G)⁻¹
    V, se = _efficient_gmm_se(
        g, θ_hat, data, W_final, n_obs)

    # J-test (valid with optimal W)
    g_bar = g(θ_hat, data)
    J_stat, J_pval = _j_test(
        g_bar, S, n_obs, q, k)

    return GMMResult(
        θ_hat, se, V, J_stat, J_pval,
        q, k, n_obs, W_final, S,
        converged, 2, fval)
end

function _gmm_iterated(
    g, θ0, data, optimizer, q, k,
    n_obs, g_matrix, S_hat, max_iter, tol, opts
)
    W_curr = Matrix{Float64}(I, q, q)
    θ_curr = copy(θ0)

    local fval, converged
    iter = 0
    for i in 1:max_iter
        iter = i
        θ_old = copy(θ_curr)

        θ_curr, fval, converged = _optimize_gmm(
            g, data, W_curr, θ_curr, optimizer, opts)

        S = _get_S(
            g, g_matrix, S_hat, θ_curr, data, n_obs, q)
        W_curr = _safe_inverse(S)

        if norm(θ_curr - θ_old) < tol
            break
        end
    end

    S = _get_S(
        g, g_matrix, S_hat, θ_curr, data, n_obs, q)
    W_final = _safe_inverse(S)
    V, se = _efficient_gmm_se(
        g, θ_curr, data, W_final, n_obs)

    g_bar = g(θ_curr, data)
    J_stat, J_pval = _j_test(
        g_bar, S, n_obs, q, k)

    return GMMResult(
        θ_curr, se, V, J_stat, J_pval,
        q, k, n_obs, W_final, S,
        converged, iter, fval)
end

function _gmm_cue(
    g, θ0, data, optimizer, q, k,
    n_obs, g_matrix, S_hat, opts
)
    function cue_obj(θ)
        g_bar = g(θ, data)
        S = _get_S(
            g, g_matrix, S_hat, θ, data, n_obs, q)
        W = _safe_inverse(S)
        return g_bar' * W * g_bar
    end

    θ_hat, fval, converged = _optimize_raw(
        cue_obj, θ0, optimizer, opts)

    S = _get_S(
        g, g_matrix, S_hat, θ_hat, data, n_obs, q)
    W_final = _safe_inverse(S)
    V, se = _efficient_gmm_se(
        g, θ_hat, data, W_final, n_obs)

    g_bar = g(θ_hat, data)
    J_stat, J_pval = _j_test(
        g_bar, S, n_obs, q, k)

    return GMMResult(
        θ_hat, se, V, J_stat, J_pval,
        q, k, n_obs, W_final, S,
        converged, -1, fval)
end

# --- Helper functions ---

"""Optimize the GMM objective Q(θ) = ḡ(θ)' W ḡ(θ)."""
function _optimize_gmm(g, data, W, θ0, optimizer, opts)
    obj = θ -> begin
        gbar = g(θ, data)
        return (gbar' * W * gbar)::Float64
    end
    return _optimize_raw(obj, θ0, optimizer, opts)
end

"""Generic optimization wrapper around Optim.jl."""
function _optimize_raw(obj, θ0, optimizer, opts)
    method = if optimizer === :lbfgs
        Optim.LBFGS()
    elseif optimizer === :nelder_mead
        Optim.NelderMead()
    elseif optimizer === :bfgs
        Optim.BFGS()
    else
        error("Unknown optimizer: $optimizer")
    end

    result = Optim.optimize(obj, θ0, method, opts)
    θ_hat = Optim.minimizer(result)
    fval = Optim.minimum(result)
    converged = Optim.converged(result)

    return θ_hat, fval, converged
end

"""
Get the long-run covariance S. Priority:
1. S_hat (pre-computed, e.g. from data_moments_and_weighting)
2. g_matrix (compute HAC from per-observation moments)
3. Identity fallback
"""
function _get_S(g, g_matrix, S_hat, θ, data, n_obs, q)
    if S_hat !== nothing
        return S_hat
    elseif g_matrix !== nothing
        G_mat = g_matrix(θ, data)  # T × q
        return hac_covariance(G_mat)
    else
        return Matrix{Float64}(I, q, q)
    end
end

"""Safe matrix inverse with ridge if near-singular."""
function _safe_inverse(A::Matrix{Float64})
    try
        return inv(A)
    catch
        ε = 1e-8 * tr(A) / size(A, 1)
        @warn "Near-singular weighting matrix. " *
              "Adding ridge ε=$ε"
        return inv(A + ε * I)
    end
end

"""
Compute GMM standard errors (general sandwich form).

V(θ̂) = (1/T)(G'WG)⁻¹ G'WSWG (G'WG)⁻¹
"""
function _compute_gmm_se(
    g, θ, data, W, S, n_obs
)
    G = numerical_jacobian(θ_ -> g(θ_, data), θ)

    GWG = G' * W * G
    GWG_inv = _safe_inverse(GWG)

    V = GWG_inv * (G' * W * S * W * G) *
        GWG_inv / n_obs
    V = Symmetric(V) |> Matrix
    se = sqrt.(max.(diag(V), 0.0))

    return V, se
end

"""
Efficient GMM SEs when W = S⁻¹ (optimal).

V(θ̂) = (1/T)(G'S⁻¹G)⁻¹
"""
function _efficient_gmm_se(g, θ, data, S_inv, n_obs)
    G = numerical_jacobian(θ_ -> g(θ_, data), θ)
    GSG = G' * S_inv * G
    V = _safe_inverse(GSG) / n_obs
    V = Symmetric(V) |> Matrix
    se = sqrt.(max.(diag(V), 0.0))
    return V, se
end

"""
Compute J-test from moment vector and S matrix.

J = T · ḡ(θ̂)' Ŝ⁻¹ ḡ(θ̂) ~ χ²(q-k) under H₀
"""
function _j_test(g_bar, S, n_obs, q, k)
    df = q - k
    if df <= 0
        return (NaN, NaN)
    end
    S_inv = _safe_inverse(S)
    J_stat = n_obs * (g_bar' * S_inv * g_bar)
    J_pval = 1.0 - cdf(Chisq(df), J_stat)
    return J_stat, J_pval
end
