"""
    indirect_inference.jl — Indirect Inference estimator

Estimates structural parameters by matching auxiliary model
parameters estimated on real vs simulated data.

# Reference
- Gouriéroux, Monfort & Renault (1993), "Indirect Inference"
- Smith (1993)
- Ruge-Murcia (2007), Section 3.4
"""

"""
    indirect_inference(simulator, auxiliary_model, data, θ0;
        kwargs...) → IndirectInferenceResult

Estimate structural parameters by Indirect Inference.

# Arguments
- `simulator::Function`: `simulator(θ, T, seed) → data`
- `auxiliary_model::Function`: `auxiliary_model(data) →
  Vector{Float64}` estimates auxiliary parameters β
- `data`: actual data
- `θ0::Vector{Float64}`: starting values for structural params

# Keyword Arguments
- `n_sim::Int=10`: number of simulation draws S
- `sim_length::Int`: length of simulated series
  (default: same as T)
- `n_obs::Int`: actual data sample size T
- `W`: weighting matrix (q × q), or `:identity`
- `optimizer`: `:nelder_mead`, `:lbfgs`, `:bfgs`
- `seed::Int=12345`: base seed for simulation
- `sim_drop::Int=100`: simulation burn-in
- `optimizer_options`: Optim.Options
- `verbose::Bool=false`

# Algorithm
```
1. β̂_T = auxiliary_model(data)
2. For given θ:
     For s = 1,...,S:
       sim_s = simulator(θ, τ, seed + s)
       β̃_s = auxiliary_model(sim_s)
     β̄_S(θ) = (1/S) Σ β̃_s
3. Q(θ) = [β̂_T - β̄_S(θ)]' W [β̂_T - β̄_S(θ)]
4. θ̂_II = argmin_θ Q(θ)
```

# Standard errors
```
V(θ̂) = (1+1/S)/T · (G'WG)⁻¹ · G'WΣ_βWG · (G'WG)⁻¹
```
where G = ∂β̄_S(θ̂)/∂θ', Σ_β = covariance of β̂_T.

# Reference
Gouriéroux et al. (1993); Ruge-Murcia (2007)
"""
function indirect_inference(
    simulator::Function,
    auxiliary_model::Function,
    data,
    θ0::Vector{Float64};
    n_sim::Int=10,
    sim_length::Int=0,
    n_obs::Int=0,
    W::Union{Symbol,Matrix{Float64}}=:identity,
    Σ_β::Union{Matrix{Float64},Nothing}=nothing,
    optimizer::Symbol=:nelder_mead,
    seed::Int=12345,
    sim_drop::Int=100,
    optimizer_options::Union{Optim.Options,Nothing}=nothing,
    verbose::Bool=false
)
    # Estimate auxiliary model on real data
    β_data = auxiliary_model(data)
    q = length(β_data)
    k = length(θ0)

    if q < k
        error("Underidentified: q=$q aux params < " *
              "k=$k structural params")
    end

    if optimizer_options === nothing
        optimizer_options = Optim.Options(
            iterations=5000,
            f_reltol=1e-8,
            g_tol=1e-8,
            show_trace=verbose
        )
    end

    # Weighting matrix
    W_mat = if W === :identity
        Matrix{Float64}(I, q, q)
    elseif W === :optimal
        if Σ_β !== nothing
            _safe_inverse(Σ_β)
        else
            error("Need Σ_β for optimal weighting")
        end
    else
        W::Matrix{Float64}
    end

    # Objective function
    function ii_obj(θ)
        β_sim = _ii_simulated_auxiliary(
            simulator, auxiliary_model, θ,
            sim_length, seed, n_sim)
        if any(isnan, β_sim)
            return 1e10
        end
        diff = β_data - β_sim
        return (diff' * W_mat * diff)::Float64
    end

    # Optimize
    θ_hat, fval, converged = _optimize_raw(
        ii_obj, θ0, optimizer, optimizer_options)

    # Compute simulated auxiliary params at optimum
    β_sim_hat = _ii_simulated_auxiliary(
        simulator, auxiliary_model, θ_hat,
        sim_length, seed, n_sim)

    # Standard errors
    tao = n_obs > 0 && sim_length > 0 ?
        n_obs / sim_length : 0.0
    correction = 1.0 + 1.0 / n_sim

    # Numerical Jacobian of β̄_S w.r.t. θ
    function β_fn(θ_)
        return _ii_simulated_auxiliary(
            simulator, auxiliary_model, θ_,
            sim_length, seed, n_sim)
    end
    G = numerical_jacobian(β_fn, θ_hat)

    DWD = G' * W_mat * G
    DWD_inv = _safe_inverse(DWD)

    if Σ_β !== nothing
        # Σ_β is the finite-sample Var(β̂) ≈ Ω/T
        # V(θ̂) = (1+1/S) * (G'WG)⁻¹ G'W Σ_β WG (G'WG)⁻¹
        V = correction *
            DWD_inv * G' * W_mat * Σ_β *
            W_mat * G * DWD_inv
    else
        # Crude fallback: assume Var(β̂) ≈ I/T
        V = correction * DWD_inv / n_obs
    end

    V = Symmetric(V) |> Matrix
    se = sqrt.(max.(diag(V), 0.0))

    # Wald test of overidentifying restrictions
    df = q - k
    wald_stat = NaN
    wald_pval = NaN
    if df > 0 && Σ_β !== nothing
        diff = β_data - β_sim_hat
        # Σ_β = Var(β̂) ≈ Ω/T
        # W = diff' Σ_β⁻¹ diff / (1+1/S) ~ χ²(q-k)
        Σ_inv = _safe_inverse(Σ_β)
        wald_stat = (diff' * Σ_inv * diff) /
                    correction
        wald_pval = 1.0 - cdf(Chisq(df), wald_stat)
    end

    return IndirectInferenceResult(
        θ_hat, se, V,
        β_data, β_sim_hat,
        wald_stat, wald_pval,
        n_sim, sim_length, n_obs,
        W_mat, converged)
end

"""Average simulated auxiliary params over S draws."""
function _ii_simulated_auxiliary(
    simulator, auxiliary_model, θ,
    sim_length, seed, n_sim
)
    β_sum = nothing
    q = 0
    n_valid = 0
    for s in 1:n_sim
        local β_s
        try
            sim_data = simulator(θ, sim_length, seed + s)
            if any(isnan, sim_data) || any(isinf, sim_data)
                continue
            end
            β_s = auxiliary_model(sim_data)
        catch
            continue
        end
        if q == 0
            q = length(β_s)
        end
        if any(isnan, β_s) || any(isinf, β_s)
            continue
        end
        if β_sum === nothing
            β_sum = copy(β_s)
        else
            β_sum .+= β_s
        end
        n_valid += 1
    end
    if n_valid == 0
        return fill(NaN, max(q, 1))
    end
    return β_sum ./ n_valid
end
