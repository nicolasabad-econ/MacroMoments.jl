"""
    weighting.jl — HAC covariance estimation for MacroMoments

Implements Newey-West (Bartlett kernel) HAC long-run covariance,
matching Wtmat.m from Ruge-Murcia (2013).
"""

"""
    hac_covariance(g_matrix; kernel=:bartlett,
        bandwidth=:auto) → Matrix{Float64}

Estimate the long-run covariance matrix of moment conditions
using a HAC (heteroskedasticity and autocorrelation consistent)
estimator.

# Arguments
- `g_matrix::Matrix{Float64}`: T × q matrix of moment
  evaluations (each row is one observation's moments)
- `kernel`: `:bartlett` (Newey-West), `:parzen`,
  `:quadratic_spectral`
- `bandwidth`: `:auto` (Newey-West 1994 rule) or an integer

# Returns
- q × q positive semi-definite matrix Ŝ

# Bartlett kernel (Newey-West)
```
Ŝ = Γ̂₀ + Σⱼ₌₁ᵇʷ w(j)·(Γ̂ⱼ + Γ̂ⱼ')
w(j) = 1 - j/(bw+1)
Γ̂ⱼ = (1/T) Σₜ₌ⱼ₊₁ᵀ (gₜ - ḡ)(gₜ₋ⱼ - ḡ)'
```

Note: Ruge-Murcia uses `1/(T-1)` normalization and
`w(j) = 1 - j/(bw+1)` (not `1 - j/bw`).

# Reference
- Newey & West (1987, 1994)
- Ruge-Murcia (2013), Wtmat.m
"""
function hac_covariance(
    g_matrix::Matrix{Float64};
    kernel::Symbol=:bartlett,
    bandwidth::Union{Symbol,Int}=:auto
)
    T, q = size(g_matrix)

    # Automatic bandwidth selection (Newey-West 1994)
    bw = if bandwidth === :auto
        _nw_bandwidth(T)
    else
        bandwidth::Int
    end

    # Demean
    g_bar = mean(g_matrix, dims=1)  # 1 × q
    g_dm = g_matrix .- g_bar        # T × q

    # Lag-0 autocovariance: Γ̂₀ = (1/(T-1)) Σ gₜ gₜ'
    # Match Wtmat.m: divides by (nob-1)
    S = (g_dm' * g_dm) / (T - 1)

    # Add weighted lagged autocovariances
    for j in 1:bw
        w = _kernel_weight(j, bw, kernel)
        # Γ̂ⱼ = (1/(T-1)) Σₜ₌ⱼ₊₁ᵀ gₜ gₜ₋ⱼ'
        Γ_j = zeros(q, q)
        for t in (j+1):T
            Γ_j .+= g_dm[t, :] * g_dm[t-j, :]'
        end
        Γ_j ./= (T - 1)
        S .+= w * (Γ_j + Γ_j')
    end

    return S
end

"""
    _nw_bandwidth(T) → Int

Newey-West (1994) automatic bandwidth for Bartlett kernel.

    bw = floor(4 * (T/100)^(2/9))

# Reference
Ruge-Murcia GMM.m line 65: `maxq = floor(4*(length(vv)/100)^(2/9))`
"""
function _nw_bandwidth(T::Int)
    return floor(Int, 4.0 * (T / 100.0)^(2.0 / 9.0))
end

"""
    _kernel_weight(j, bw, kernel) → Float64

Compute kernel weight for lag j.
"""
function _kernel_weight(j::Int, bw::Int, kernel::Symbol)
    if kernel === :bartlett
        # Bartlett: w(j) = 1 - j/(bw+1)
        # Matches Wtmat.m: (1-iim/(maxq+1))
        return 1.0 - j / (bw + 1.0)
    elseif kernel === :parzen
        x = j / (bw + 1.0)
        if x <= 0.5
            return 1.0 - 6x^2 + 6abs(x)^3
        else
            return 2.0 * (1.0 - abs(x))^3
        end
    elseif kernel === :quadratic_spectral
        x = 6π * j / (5.0 * (bw + 1.0))
        if x ≈ 0.0
            return 1.0
        end
        return 3.0 / x^2 * (sin(x) / x - cos(x))
    else
        error("Unknown kernel: $kernel. Use " *
              ":bartlett, :parzen, or " *
              ":quadratic_spectral.")
    end
end

"""
    data_moments_and_weighting(data; optwt=:optimal,
        bandwidth=:auto) → (moments, W)

Compute sample moments and weighting matrix from data,
matching Wtmat.m exactly.

# Arguments
- `data::Matrix{Float64}`: T × nvar matrix of observables
- `optwt`: `:optimal`, `:diagonal`, or `:identity`
- `bandwidth`: `:auto` or integer

# Returns
- `moments::Vector{Float64}`: q × 1 vector of sample moments
  (variances, cross-products, first-order autocovariances)
- `W::Matrix{Float64}`: q × q weighting matrix

# Moment structure (for nvar=2 variables [v1, v2])
```
moments = [E[v1²], E[v1·v2], E[v2²],
           E[v1(t)·v1(t-1)], E[v2(t)·v2(t-1)]]
```

# Reference
Ruge-Murcia (2013), Wtmat.m
"""
function data_moments_and_weighting(
    data::Matrix{Float64};
    optwt::Symbol=:optimal,
    bandwidth::Union{Symbol,Int}=:auto
)
    T, nvar = size(data)

    # Compute cross-products (upper triangle only)
    # vars: (T-1) × ncross matrix, rows t=2:T
    cross_cols = Vector{Float64}[]
    for i in 1:nvar
        for j in i:nvar
            push!(cross_cols,
                  data[2:T, i] .* data[2:T, j])
        end
    end
    vars = hcat(cross_cols...)  # (T-1) × ncross

    # Autocovariances: v(t)*v(t-1) for each variable
    autoc1 = data[2:T, :] .* data[1:T-1, :]  # (T-1) × nvar

    # Sample moments
    moments = vcat(vec(mean(vars, dims=1)),
                   vec(mean(autoc1, dims=1)))

    # Weighting matrix
    q = length(moments)
    if optwt === :identity
        W = Matrix{Float64}(I, q, q)
    else
        # Stack moment deviations: [vars; autoc]
        # each row t, columns = all moments
        all_moments = hcat(vars, autoc1)  # (T-1) × q
        bw = bandwidth === :auto ?
            _nw_bandwidth(T) : bandwidth::Int

        # HAC estimation matching Wtmat.m
        T_eff = size(all_moments, 1) + 1  # nob
        g_bar = mean(all_moments, dims=1)
        g_dm = all_moments .- g_bar

        W = (g_dm' * g_dm) / (T_eff - 1)
        for j in 1:bw
            w = 1.0 - j / (bw + 1.0)
            # Γ̂ⱼ using indexing matching Wtmat.m
            Γ_j = g_dm[j+1:end, :]' *
                  g_dm[1:end-j, :]
            Γ_j = (Γ_j + Γ_j') / (T_eff - 1)
            W .+= w * Γ_j
        end

        if optwt === :diagonal
            W = Diagonal(diag(W)) |> Matrix
        end
    end

    return moments, W
end
