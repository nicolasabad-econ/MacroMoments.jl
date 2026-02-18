"""
    minimum_distance.jl — Minimum Distance estimator

Special case of GMM where moment conditions are the difference
between reduced-form estimates and their structural mapping.

# Reference
Ruge-Murcia (2013)
"""

"""
    minimum_distance(θ_reduced, V_reduced, h, θ0;
        kwargs...) → MinimumDistanceResult

Estimate structural parameters by Minimum Distance.

# Arguments
- `θ_reduced::Vector{Float64}`: reduced-form estimates (q × 1)
- `V_reduced::Matrix{Float64}`: covariance of reduced-form
  (q × q)
- `h::Function`: `h(θ_structural) → Vector{Float64}` maps
  structural to reduced-form parameters
- `θ0::Vector{Float64}`: starting values

# Keyword Arguments
- `W`: weighting matrix, or `:optimal` (uses V_reduced⁻¹)
- `optimizer`: `:lbfgs`, `:nelder_mead`, `:bfgs`
- `optimizer_options`: Optim.Options
- `verbose::Bool=false`

# Algorithm
```
θ̂_MD = argmin_θ [θ̂_red - h(θ)]' W [θ̂_red - h(θ)]
```

When W = V̂_reduced⁻¹, this is the efficient minimum
distance estimator.

# Standard errors
```
V(θ̂) = (H'WH)⁻¹ H'W V_red W H (H'WH)⁻¹
```
where H = ∂h/∂θ' evaluated at θ̂.

When W = V_reduced⁻¹:
V(θ̂) = (H' V_red⁻¹ H)⁻¹
"""
function minimum_distance(
    θ_reduced::Vector{Float64},
    V_reduced::Matrix{Float64},
    h::Function,
    θ0::Vector{Float64};
    W::Union{Symbol,Matrix{Float64}}=:optimal,
    optimizer::Symbol=:lbfgs,
    optimizer_options::Union{Optim.Options,Nothing}=nothing,
    verbose::Bool=false
)
    q = length(θ_reduced)
    k = length(θ0)

    if q < k
        error("Underidentified: q=$q < k=$k")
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
    W_mat = if W === :optimal
        _safe_inverse(V_reduced)
    elseif W === :identity
        Matrix{Float64}(I, q, q)
    else
        W::Matrix{Float64}
    end

    # Objective
    function md_obj(θ)
        diff = θ_reduced - h(θ)
        return (diff' * W_mat * diff)::Float64
    end

    θ_hat, fval, converged = _optimize_raw(
        md_obj, θ0, optimizer, optimizer_options)

    # Jacobian H = ∂h/∂θ'
    H = numerical_jacobian(h, θ_hat)

    HWH = H' * W_mat * H
    HWH_inv = _safe_inverse(HWH)

    # Standard errors
    V = HWH_inv * H' * W_mat * V_reduced *
        W_mat * H * HWH_inv
    V = Symmetric(V) |> Matrix
    se = sqrt.(max.(diag(V), 0.0))

    # J-test
    df = q - k
    J_stat = NaN
    J_pval = NaN
    if df > 0
        diff = θ_reduced - h(θ_hat)
        V_inv = _safe_inverse(V_reduced)
        J_stat = diff' * V_inv * diff
        J_pval = 1.0 - cdf(Chisq(df), J_stat)
    end

    return MinimumDistanceResult(
        θ_hat, se, V, J_stat, J_pval,
        q, k, converged, fval)
end
