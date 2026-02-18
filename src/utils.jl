"""
    utils.jl — Utility functions for MacroMoments

Numerical Jacobian via central differences + identification check.
"""

"""
    numerical_jacobian(f, θ; step=1e-5) → Matrix{Float64}

Compute the Jacobian of `f` at `θ` using central differences.

`f(θ)` returns a vector of length q. The Jacobian is q × k
where k = length(θ).

Step size for parameter j: Δ_j = max(|θ_j| * step, 1e-8).

# Reference
Ruge-Murcia (2013) uses forward differences with relative step
1e-6. We use central differences for better accuracy.
"""
function numerical_jacobian(
    f::Function, θ::Vector{Float64};
    step::Float64=1e-5
)
    k = length(θ)
    f0 = f(θ)
    q = length(f0)
    J = zeros(q, k)

    for j in 1:k
        Δ = max(abs(θ[j]) * step, 1e-8)
        θ_plus = copy(θ)
        θ_minus = copy(θ)
        θ_plus[j] += Δ
        θ_minus[j] -= Δ
        J[:, j] = (f(θ_plus) - f(θ_minus)) / (2.0 * Δ)
    end

    return J
end

"""
    forward_jacobian(f, θ; step=1e-6) → Matrix{Float64}

Forward-difference Jacobian, matching the MATLAB code exactly.
Step size: Δ_j = θ_j * step (relative step).

# Reference
GMM.m lines 125-146: `stp = xx * 1e-6` (relative step).
"""
function forward_jacobian(
    f::Function, θ::Vector{Float64};
    step::Float64=1e-6
)
    k = length(θ)
    f0 = f(θ)
    q = length(f0)
    J = zeros(q, k)

    for j in 1:k
        Δ = max(abs(θ[j]) * step, 1e-10)
        θ_plus = copy(θ)
        θ_plus[j] += Δ
        J[:, j] = (f(θ_plus) - f0) / Δ
    end

    return J
end

"""
    check_identification(G, W; tol=1e-10) → NamedTuple

Check local identification: rank of G'WG.

Returns `(identified, rank, condition_number)`.
"""
function check_identification(
    G::Matrix{Float64}, W::Matrix{Float64};
    tol::Float64=1e-10
)
    GWG = G' * W * G
    svs = svd(GWG).S
    r = count(s -> s > tol, svs)
    κ = svs[1] / max(svs[end], eps())
    identified = r == size(GWG, 1)
    return (identified=identified, rank=r,
            condition_number=κ)
end
