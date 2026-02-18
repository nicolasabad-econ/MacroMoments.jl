"""
    models/euler.jl — Consumption Euler Equation

GMM estimation of the Euler equation for asset pricing:

    E[β · R_t · (C_{t+1}/C_t)^{-γ} - 1 | Z_t] = 0

# Reference
- Hansen & Singleton (1982), "Generalized Instrumental
  Variables Estimation of Nonlinear Rational Expectations
  Models"
- Ruge-Murcia (2013), CLAUDE_MOMENTS.md Phase D
"""

"""
    EulerData

Data structure for Euler equation estimation.

# Fields
- `consumption_growth`: C_{t+1}/C_t (T × 1)
- `gross_return`: R_t (T × 1), can be T × n_assets
- `instruments`: Z_t (T × n_inst)
"""
struct EulerData
    consumption_growth::Matrix{Float64}  # T × 1
    gross_return::Matrix{Float64}        # T × n_assets
    instruments::Matrix{Float64}         # T × n_inst
end

"""
    euler_data(consumption, returns;
        instrument_lags=2,
        extra_instruments=nothing) → EulerData

Construct Euler equation dataset.

# Arguments
- `consumption::Vector{Float64}`: consumption levels (T+1)
- `returns::VecOrMat{Float64}`: gross returns (T × n)
- `instrument_lags::Int=2`: lags for instruments
- `extra_instruments`: optional extra instrument matrix

# Returns
Trimmed EulerData with effective sample T - instrument_lags.
"""
function euler_data(
    consumption::Vector{Float64},
    returns::Union{Vector{Float64},Matrix{Float64}};
    instrument_lags::Int=2,
    extra_instruments::Union{Matrix{Float64},Nothing}=nothing
)
    if returns isa Vector
        returns = reshape(returns, :, 1)
    end

    T_raw = size(returns, 1)
    n_assets = size(returns, 2)
    @assert length(consumption) >= T_raw + 1

    # Consumption growth: C_{t+1}/C_t
    cg = consumption[2:T_raw+1] ./ consumption[1:T_raw]

    L = instrument_lags
    T = T_raw - L  # effective sample

    # Trim to effective sample
    cg_eff = cg[L+1:T_raw]
    ret_eff = returns[L+1:T_raw, :]

    # Build instruments: constant + lagged cg and returns
    Z_cols = [ones(T)]  # constant
    for j in 1:L
        push!(Z_cols, cg[L+1-j:T_raw-j])
        for a in 1:n_assets
            push!(Z_cols, returns[L+1-j:T_raw-j, a])
        end
    end

    if extra_instruments !== nothing
        for col in eachcol(
            extra_instruments[L+1:T_raw, :])
            push!(Z_cols, col)
        end
    end

    Z = hcat(Z_cols...)

    return EulerData(
        reshape(cg_eff, :, 1),
        ret_eff,
        Z
    )
end

"""
    euler_moments(θ, data::EulerData) → Vector{Float64}

Average moment conditions for the Euler equation.

# Arguments
- `θ::Vector{Float64}`: [β, γ] (discount factor, CRRA)
- `data::EulerData`

# Model
For each asset i:
    e_{i,t} = β · R_{i,t} · (C_{t+1}/C_t)^{-γ} - 1

Moments: ḡ = (1/T) Σ (e_t ⊗ Z_t)
where e_t = [e_{1,t}, ..., e_{n,t}]
"""
function euler_moments(
    θ::Vector{Float64}, data::EulerData
)
    β, γ = θ[1], θ[2]
    T = size(data.consumption_growth, 1)
    n_assets = size(data.gross_return, 2)
    n_inst = size(data.instruments, 2)

    # Pricing errors for each asset
    cg = data.consumption_growth[:, 1]
    q = n_assets * n_inst
    g = zeros(q)

    idx = 0
    for a in 1:n_assets
        e = β .* data.gross_return[:, a] .*
            cg.^(-γ) .- 1.0
        for j in 1:n_inst
            idx += 1
            g[idx] = mean(e .* data.instruments[:, j])
        end
    end

    return g
end

"""
    euler_moment_matrix(θ, data::EulerData) →
        Matrix{Float64}

Per-observation moment matrix (T × q) for HAC.
"""
function euler_moment_matrix(
    θ::Vector{Float64}, data::EulerData
)
    β, γ = θ[1], θ[2]
    T = size(data.consumption_growth, 1)
    n_assets = size(data.gross_return, 2)
    n_inst = size(data.instruments, 2)
    q = n_assets * n_inst

    cg = data.consumption_growth[:, 1]
    G = zeros(T, q)

    idx = 0
    for a in 1:n_assets
        e = β .* data.gross_return[:, a] .*
            cg.^(-γ) .- 1.0
        for j in 1:n_inst
            idx += 1
            G[:, idx] = e .* data.instruments[:, j]
        end
    end

    return G
end

"""
    simulate_euler(β, γ, T, seed;
        μ_r=1.02, σ_r=0.08, μ_g=1.005,
        σ_g=0.02, ρ_gr=0.2) → (consumption, returns)

Simulate consumption and return data for testing.

Generates:
- log returns ~ N(log(μ_r), σ_r²) with AR(1) dynamics
- consumption growth ~ N(log(μ_g), σ_g²) correlated
  with returns
"""
function simulate_euler(
    β::Float64, γ::Float64, T::Int, seed::Int;
    μ_r::Float64=1.02, σ_r::Float64=0.08,
    μ_g::Float64=1.005, σ_g::Float64=0.02,
    ρ_gr::Float64=0.2, drop::Int=50
)
    rng = Random.MersenneTwister(seed)
    bigt = T + drop + 1  # +1 for consumption lead

    # Correlated shocks
    ε_r = σ_r .* randn(rng, bigt)
    ε_g = ρ_gr .* ε_r .+
          sqrt(1 - ρ_gr^2) .* σ_g .* randn(rng, bigt)

    # Returns
    log_r = log(μ_r) .+ ε_r
    R = exp.(log_r)

    # Consumption levels
    log_cg = log(μ_g) .+ ε_g
    C = ones(bigt)
    for t in 2:bigt
        C[t] = C[t-1] * exp(log_cg[t])
    end

    # Drop burn-in
    C_out = C[drop+1:end]        # T+1 levels
    R_out = R[drop+1:drop+T]     # T returns

    return C_out, R_out
end
