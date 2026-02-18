"""
    types.jl — Result types for MacroMoments

All result structures are immutable for safety.
"""

"""
    GMMResult

Result of GMM estimation.

# Fields
- `θ_hat`: parameter estimates (k × 1)
- `se`: standard errors (k × 1)
- `V`: variance-covariance matrix (k × k)
- `J_stat`: Hansen J-test statistic
- `J_pvalue`: p-value of J-test (χ²(q-k))
- `n_moments`: number of moment conditions (q)
- `n_params`: number of parameters (k)
- `n_obs`: sample size (T)
- `W`: weighting matrix used (q × q)
- `S`: long-run covariance of moments (q × q)
- `converged`: optimizer convergence flag
- `stage`: estimation stage (1, 2, or iteration count)
- `objective`: final objective function value
"""
struct GMMResult
    θ_hat::Vector{Float64}
    se::Vector{Float64}
    V::Matrix{Float64}
    J_stat::Float64
    J_pvalue::Float64
    n_moments::Int
    n_params::Int
    n_obs::Int
    W::Matrix{Float64}
    S::Matrix{Float64}
    converged::Bool
    stage::Int
    objective::Float64
end

"""
    SMMResult

Result of Simulated Method of Moments estimation.

# Fields
- `θ_hat`: parameter estimates
- `se`: standard errors (with (1+1/S) correction)
- `V`: variance-covariance matrix
- `J_stat`: overidentification test statistic
- `J_pvalue`: p-value of overid test
- `obj_value`: final objective function value
- `n_sim`: number of simulation draws (S)
- `sim_length`: length of each simulated series (τ)
- `n_obs`: actual data sample size (T)
- `W`: weighting matrix used
- `S_mat`: long-run covariance of data moments
- `converged`: optimizer convergence flag
- `stage`: estimation stage
"""
struct SMMResult
    θ_hat::Vector{Float64}
    se::Vector{Float64}
    V::Matrix{Float64}
    J_stat::Float64
    J_pvalue::Float64
    obj_value::Float64
    n_sim::Int
    sim_length::Int
    n_obs::Int
    W::Matrix{Float64}
    S_mat::Matrix{Float64}
    converged::Bool
    stage::Int
end

"""
    IndirectInferenceResult

Result of Indirect Inference estimation.

# Fields
- `θ_hat`: structural parameter estimates
- `se`: standard errors
- `V`: variance-covariance matrix
- `auxiliary_data`: auxiliary params on real data (β̂_T)
- `auxiliary_sim`: auxiliary params from simulated data (β̄_S)
- `wald_stat`: Wald test of overid restrictions
- `wald_pvalue`: p-value of Wald test
- `n_sim`: number of simulation draws
- `sim_length`: length of simulated series
- `n_obs`: actual sample size
- `W`: weighting matrix
- `converged`: optimizer convergence flag
"""
struct IndirectInferenceResult
    θ_hat::Vector{Float64}
    se::Vector{Float64}
    V::Matrix{Float64}
    auxiliary_data::Vector{Float64}
    auxiliary_sim::Vector{Float64}
    wald_stat::Float64
    wald_pvalue::Float64
    n_sim::Int
    sim_length::Int
    n_obs::Int
    W::Matrix{Float64}
    converged::Bool
end

"""
    MinimumDistanceResult

Result of Minimum Distance estimation.
"""
struct MinimumDistanceResult
    θ_hat::Vector{Float64}
    se::Vector{Float64}
    V::Matrix{Float64}
    J_stat::Float64
    J_pvalue::Float64
    n_reduced::Int
    n_params::Int
    converged::Bool
    objective::Float64
end
