"""
    smm.jl — Simulated Method of Moments for MacroMoments

# Reference
- McFadden (1989), Lee & Ingram (1991)
- Ruge-Murcia (2013), Section 3.2, SMM.m + SMMOF.m
"""

"""
    smm(simulator, moments_fn, data_moments, θ0;
        kwargs...) → SMMResult

Estimate parameters by Simulated Method of Moments.

# Arguments
- `simulator::Function`: `simulator(θ, T, seed) → data`
  simulates data of length T for given parameters
- `moments_fn::Function`: `moments_fn(data) →
  Vector{Float64}` computes q moments from data
- `data_moments::Vector{Float64}`: q × 1 sample moments
  from actual data
- `θ0::Vector{Float64}`: starting values (k × 1)

# Keyword Arguments
- `n_sim::Int=1`: number of simulation draws S (Ruge-Murcia
  uses S=1 with τ=5T)
- `sim_length::Int`: length of simulated series τ
  (default: same as n_obs)
- `n_obs::Int`: actual data sample size T
- `W`: weighting matrix (q × q), or `:identity`
- `S_mat`: long-run covariance of data moments for SEs
- `stage`: `:onestep` or `:twostep`
- `optimizer`: `:nelder_mead`, `:lbfgs`, `:bfgs`
- `seed::Int=201108`: base seed for simulation
  (matches SMMOF.m)
- `sim_drop::Int=100`: simulation burn-in
- `optimizer_options`: Optim.Options
- `verbose::Bool=false`

# Algorithm (Ruge-Murcia 2013, Section 3.2)
```
For given θ:
  sim_data = simulator(θ, τ, seed)
  m_sim(θ) = moments_fn(sim_data)
  Q(θ) = [m_data - m_sim(θ)]' W [m_data - m_sim(θ)]

θ̂_SMM = argmin_θ Q(θ)
```

# Standard errors (with (1+1/S) correction)
```
V(θ̂) = (1+1/S)/T · (G'WG)⁻¹ · G'WΣ_mWG · (G'WG)⁻¹
```

When W = Σ_m⁻¹ (optimal):
```
V(θ̂) = (1+τ)/T · (G'Σ_m⁻¹G)⁻¹
```
where τ = T/sim_length.

# Reference
Ruge-Murcia (2013), SMM.m and SMMOF.m
"""
function smm(
    simulator::Function,
    moments_fn::Function,
    data_moments::Vector{Float64},
    θ0::Vector{Float64};
    n_sim::Int=1,
    sim_length::Int=0,
    n_obs::Int=0,
    W::Union{Symbol,Matrix{Float64}}=:identity,
    S_mat::Union{Matrix{Float64},Nothing}=nothing,
    stage::Symbol=:twostep,
    optimizer::Symbol=:nelder_mead,
    seed::Int=201108,
    sim_drop::Int=100,
    optimizer_options::Union{Optim.Options,Nothing}=nothing,
    verbose::Bool=false
)
    q = length(data_moments)
    k = length(θ0)

    if q < k
        error("Underidentified: q=$q < k=$k")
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

    # SMM objective function
    # W_mat is the weighting matrix (e.g. S⁻¹ for optimal)
    function smm_obj(θ, W_mat)
        m_sim = _smm_simulated_moments(
            simulator, moments_fn, θ,
            sim_length, seed, sim_drop, n_sim)
        if any(isnan, m_sim)
            return 1e10
        end
        diff = data_moments - m_sim
        return (diff' * W_mat * diff)::Float64
    end

    # Stage 1: identity or user-supplied W
    W1 = if W === :identity
        Matrix{Float64}(I, q, q)
    else
        W::Matrix{Float64}
    end

    if stage === :onestep
        # One-step SMM
        obj1 = θ -> smm_obj(θ, W1)
        θ_hat, fval, converged = _optimize_raw(
            obj1, θ0, optimizer, optimizer_options)

        # SEs
        tao = n_obs > 0 && sim_length > 0 ?
            n_obs / sim_length : 0.0
        V, se = _smm_se(
            simulator, moments_fn, θ_hat,
            data_moments, W1, S_mat, n_obs,
            sim_length, seed, sim_drop, n_sim, tao)

        # J-test with (1+τ) correction
        J_stat, J_pval = _smm_jtest(
            fval, n_obs, q, k, tao)

        return SMMResult(
            θ_hat, se, V, J_stat, J_pval,
            fval, n_sim, sim_length, n_obs,
            W1, S_mat !== nothing ?
                S_mat : Matrix{Float64}(I, q, q),
            converged, 1)
    end

    # Stage 1 optimization
    obj1 = θ -> smm_obj(θ, W1)
    θ1, _, _ = _optimize_raw(
        obj1, θ0, optimizer, optimizer_options)

    # Compute optimal W from data moments' covariance
    W2 = if S_mat !== nothing
        _safe_inverse(S_mat)
    else
        W1  # fallback to identity if no S provided
    end

    # Stage 2 optimization
    obj2 = θ -> smm_obj(θ, W2)
    θ_hat, fval, converged = _optimize_raw(
        obj2, θ1, optimizer, optimizer_options)

    # SEs
    tao = n_obs > 0 && sim_length > 0 ?
        n_obs / sim_length : 0.0
    V, se = _smm_se(
        simulator, moments_fn, θ_hat,
        data_moments, W2, S_mat, n_obs,
        sim_length, seed, sim_drop, n_sim, tao)

    # J-test
    J_stat, J_pval = _smm_jtest(
        fval, n_obs, q, k, tao)

    return SMMResult(
        θ_hat, se, V, J_stat, J_pval, fval,
        n_sim, sim_length, n_obs, W2,
        S_mat !== nothing ?
            S_mat : Matrix{Float64}(I, q, q),
        converged, 2)
end

# --- Internal helpers ---

"""
Compute simulated moments (average over S simulations).
Uses COMMON RANDOM NUMBERS (same seed for all θ).
"""
function _smm_simulated_moments(
    simulator, moments_fn, θ,
    sim_length, seed, sim_drop, n_sim
)
    if n_sim == 1
        sim_data = simulator(θ, sim_length, seed)
        return moments_fn(sim_data)
    else
        # Average over S simulations
        q = 0
        m_sum = nothing
        for s in 1:n_sim
            sim_data = simulator(
                θ, sim_length, seed + s)
            m_s = moments_fn(sim_data)
            if m_sum === nothing
                m_sum = copy(m_s)
                q = length(m_s)
            else
                m_sum .+= m_s
            end
        end
        return m_sum ./ n_sim
    end
end

"""
Compute SMM standard errors with (1+τ) correction.

If W = S⁻¹ (optimal):
  V(θ̂) = (1+τ)/T · (D'W D)⁻¹

General case:
  V(θ̂) = (1+τ)/T · (D'WD)⁻¹ D'WΣWD (D'WD)⁻¹

where τ = T/sim_length = 1/tao_ratio.

# Reference
SMM.m lines 155-163
"""
function _smm_se(
    simulator, moments_fn, θ,
    data_moments, W, S_mat, n_obs,
    sim_length, seed, sim_drop, n_sim, tao
)
    q = length(data_moments)
    k = length(θ)

    # Numerical Jacobian of simulated moments w.r.t. θ
    function sim_mom_fn(θ_)
        return _smm_simulated_moments(
            simulator, moments_fn, θ_,
            sim_length, seed, sim_drop, n_sim)
    end
    D = numerical_jacobian(sim_mom_fn, θ)

    # (1 + τ) correction factor
    # τ = T/sim_length (= 1/tao in SMM.m after `tao=1/tao`)
    correction = 1.0 + tao

    DWD = D' * W * D
    DWD_inv = _safe_inverse(DWD)

    if S_mat !== nothing
        # General sandwich
        V = correction *
            DWD_inv * D' * W * S_mat *
            W * D * DWD_inv / n_obs
    else
        # Assume optimal: V = (1+τ)/T · (D'WD)⁻¹
        V = correction * DWD_inv / n_obs
    end

    V = Symmetric(V) |> Matrix
    se = sqrt.(max.(diag(V), 0.0))
    return V, se
end

"""SMM J-test with (1+τ) correction."""
function _smm_jtest(fval, n_obs, q, k, tao)
    df = q - k
    if df <= 0
        return (NaN, NaN)
    end
    # J = (1+τ) · T · Q(θ̂)
    # Reference: SMM.m line 170: jstat = (1+tao)*fval*smp
    J_stat = (1.0 + tao) * n_obs * fval
    J_pval = 1.0 - cdf(Chisq(df), J_stat)
    return J_stat, J_pval
end
