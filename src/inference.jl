"""
    inference.jl — Statistical inference for MacroMoments

Hansen J-test, Wald test, confidence regions.
"""

"""
    hansen_j_test(result::GMMResult) → NamedTuple

Report the Hansen J-test of overidentifying restrictions.

    J = T · ḡ(θ̂)' Ŝ⁻¹ ḡ(θ̂) ~ χ²(q - k) under H₀

Only valid when optimal weighting matrix is used
(2-step or iterated GMM).

# Returns
- `(stat, df, pvalue)`

# Reference
Hansen (1982); Ruge-Murcia (2013), Section 3.1
"""
function hansen_j_test(result::GMMResult)
    df = result.n_moments - result.n_params
    if df <= 0
        @warn "J-test has df=$df ≤ 0 " *
              "(just-identified or under)."
        return (stat=NaN, df=df, pvalue=NaN)
    end
    return (stat=result.J_stat, df=df,
            pvalue=result.J_pvalue)
end

"""
    hansen_j_test(result::SMMResult) → NamedTuple

J-test for SMM (already corrected by (1+1/S)).
"""
function hansen_j_test(result::SMMResult)
    q = length(result.θ_hat) +
        (size(result.W, 1) -
         length(result.θ_hat))
    # Recover q from W dimension
    q = size(result.W, 1)
    k = length(result.θ_hat)
    df = q - k
    if df <= 0
        return (stat=NaN, df=df, pvalue=NaN)
    end
    return (stat=result.J_stat, df=df,
            pvalue=result.J_pvalue)
end

"""
    gmm_wald_test(result, R, r) → NamedTuple

Test H₀: R·θ = r where R is j × k.

    W = (Rθ̂ - r)' (RVR')⁻¹ (Rθ̂ - r) ~ χ²(j)

# Arguments
- `result`: GMMResult or SMMResult
- `R::Matrix{Float64}`: j × k restriction matrix
- `r::Vector{Float64}`: j × 1 restriction values

# Returns
- `(stat, df, pvalue)`
"""
function gmm_wald_test(
    result::Union{GMMResult,SMMResult},
    R::Matrix{Float64},
    r::Vector{Float64}
)
    θ = result.θ_hat
    V = result.V
    j = size(R, 1)

    diff = R * θ - r
    RVR = R * V * R'
    W_stat = diff' * inv(RVR) * diff
    pval = 1.0 - cdf(Chisq(j), W_stat)

    return (stat=W_stat, df=j, pvalue=pval)
end

"""
    gmm_confidence_interval(result; level=0.95) →
        NamedTuple

Individual confidence intervals for each parameter.

# Returns
- `(lower, upper, level)` — vectors of bounds
"""
function gmm_confidence_interval(
    result::Union{GMMResult,SMMResult,
                  IndirectInferenceResult,
                  MinimumDistanceResult};
    level::Float64=0.95
)
    z = quantile(Normal(), 1.0 - (1.0 - level) / 2.0)
    lower = result.θ_hat .- z .* result.se
    upper = result.θ_hat .+ z .* result.se
    return (lower=lower, upper=upper, level=level)
end

"""
    type1_error(estimates, true_params, std_errors;
        α=0.05) → Vector{Float64}

Compute empirical Type I error (rejection rate) across
Monte Carlo replications.

Each row of `estimates` and `std_errors` is one replication.

# Reference
GMM.m lines 177-191
"""
function type1_error(
    estimates::Matrix{Float64},
    true_params::Vector{Float64},
    std_errors::Matrix{Float64};
    α::Float64=0.05
)
    nrep, npar = size(estimates)
    z_crit = quantile(Normal(),
                      1.0 - α / 2.0)  # 1.96 for α=0.05
    rejections = zeros(npar)
    for j in 1:npar
        for i in 1:nrep
            t_stat = abs(
                (estimates[i, j] - true_params[j]) /
                std_errors[i, j])
            if t_stat > z_crit
                rejections[j] += 1.0
            end
        end
    end
    return rejections ./ nrep
end

"""
    empirical_size_jtest(j_stats, df;
        α=0.05) → Float64

Compute empirical size of the J-test across MC reps.

# Reference
GMM.m lines 194-204
"""
function empirical_size_jtest(
    j_stats::Vector{Float64},
    df::Int;
    α::Float64=0.05
)
    nrep = length(j_stats)
    rejections = 0
    for i in 1:nrep
        pval = 1.0 - cdf(Chisq(df), j_stats[i])
        if pval < α
            rejections += 1
        end
    end
    return rejections / nrep
end
