"""
    models/nkpc.jl — New Keynesian Phillips Curve

GMM estimation of the hybrid NKPC:

    π_t = β_f · E_t[π_{t+1}] + β_b · π_{t-1} + κ · mc_t

where π = inflation, mc = real marginal cost (or output gap).

# Moment conditions

    E[(π_t - β_f · π_{t+1} - β_b · π_{t-1} - κ · mc_t) ⊗ Z_t] = 0

where Z_t = instruments (lagged π, mc, output gap, etc.)

# Reference
- Galí & Gertler (1999), "Inflation Dynamics: A Structural
  Econometric Analysis"
- Ruge-Murcia (2013), Section on GMM estimation
- CLAUDE_MOMENTS.md Phase D specification
"""

"""
    NKPCData

Data structure for NKPC estimation.

# Fields
- `π`: inflation series (T × 1)
- `mc`: marginal cost / output gap (T × 1)
- `instruments`: instrument matrix (T × n_inst)
"""
struct NKPCData
    π::Vector{Float64}
    mc::Vector{Float64}
    instruments::Matrix{Float64}
end

"""
    nkpc_data(π, mc; instrument_lags=4,
        extra_instruments=nothing) → NKPCData

Construct NKPC dataset with instruments from lagged
inflation and marginal cost.

# Arguments
- `π::Vector{Float64}`: inflation (T_raw × 1)
- `mc::Vector{Float64}`: marginal cost (T_raw × 1)
- `instrument_lags::Int=4`: number of lags for instruments
- `extra_instruments`: optional T_raw × p matrix

# Returns
Trimmed NKPCData with T = T_raw - instrument_lags - 1
observations (need lead of π and lags of instruments).
"""
function nkpc_data(
    π::Vector{Float64},
    mc::Vector{Float64};
    instrument_lags::Int=4,
    extra_instruments::Union{Matrix{Float64},Nothing}=nothing
)
    T_raw = length(π)
    @assert length(mc) == T_raw

    # We need π_{t+1} (lead) and Z_{t-j} (lags)
    # Effective sample: t = L+1 to T_raw-1
    # where L = instrument_lags
    L = instrument_lags
    T = T_raw - L - 1  # effective sample size

    # Trim series
    π_t = π[L+1:T_raw-1]      # t = L+1,...,T_raw-1
    π_lead = π[L+2:T_raw]     # t+1
    π_lag = π[L:T_raw-2]      # t-1
    mc_t = mc[L+1:T_raw-1]

    # Build instrument matrix: lags of π and mc
    Z = zeros(T, 2 * L)
    for j in 1:L
        Z[:, j] = π[L+1-j:T_raw-1-j]       # π_{t-j}
        Z[:, L+j] = mc[L+1-j:T_raw-1-j]    # mc_{t-j}
    end

    # Add extra instruments if provided
    if extra_instruments !== nothing
        Z_extra = extra_instruments[L+1:T_raw-1, :]
        Z = hcat(Z, Z_extra)
    end

    # Store π with lead and lag info in the struct
    # We'll pass the full info through NKPCData
    # and reconstruct lead/lag in the moment function
    return NKPCData(π_t, mc_t, Z), π_lead, π_lag
end

"""
    nkpc_moments(θ, data_tuple) → Vector{Float64}

Moment conditions for the hybrid NKPC.

# Arguments
- `θ::Vector{Float64}`: [β_f, β_b, κ] or [β_f, κ] for
  purely forward-looking
- `data_tuple`: (nkpc_data, π_lead, π_lag)

# Model
    e_t = π_t - β_f · π_{t+1} - β_b · π_{t-1} - κ · mc_t

Moments: ḡ = (1/T) Σ (e_t · Z_t)
"""
function nkpc_moments(
    θ::Vector{Float64}, data_tuple
)
    nkpc, π_lead, π_lag = data_tuple
    T = length(nkpc.π)

    if length(θ) == 3
        # Hybrid NKPC: [β_f, β_b, κ]
        β_f, β_b, κ = θ
        e = nkpc.π .- β_f .* π_lead .-
            β_b .* π_lag .- κ .* nkpc.mc
    elseif length(θ) == 2
        # Forward-looking NKPC: [β_f, κ]
        β_f, κ = θ
        e = nkpc.π .- β_f .* π_lead .-
            κ .* nkpc.mc
    else
        error("θ must have 2 or 3 elements")
    end

    # Moment conditions: mean of e_t ⊗ Z_t
    n_inst = size(nkpc.instruments, 2)
    g = zeros(n_inst)
    for j in 1:n_inst
        g[j] = mean(e .* nkpc.instruments[:, j])
    end

    return g
end

"""
    nkpc_moment_matrix(θ, data_tuple) → Matrix{Float64}

Per-observation moment matrix (T × q) for HAC estimation.
"""
function nkpc_moment_matrix(
    θ::Vector{Float64}, data_tuple
)
    nkpc, π_lead, π_lag = data_tuple
    T = length(nkpc.π)

    if length(θ) == 3
        β_f, β_b, κ = θ
        e = nkpc.π .- β_f .* π_lead .-
            β_b .* π_lag .- κ .* nkpc.mc
    else
        β_f, κ = θ
        e = nkpc.π .- β_f .* π_lead .-
            κ .* nkpc.mc
    end

    n_inst = size(nkpc.instruments, 2)
    G = zeros(T, n_inst)
    for j in 1:n_inst
        G[:, j] = e .* nkpc.instruments[:, j]
    end

    return G
end

"""
    simulate_nkpc(β_f, β_b, κ, T, seed;
        σ_mc=1.0, ρ_mc=0.8, σ_π=0.5) → (π, mc)

Simulate data from a simple NKPC DGP for testing.

Uses a reduced-form VAR approximation:
  mc_t = ρ_mc · mc_{t-1} + ε_mc
  π_t = (β_b · π_{t-1} + κ · mc_t + σ_π · ε_π) /
        (1 - β_f · ρ_mc)

This is a simplification for testing — not a full
rational expectations solution.
"""
function simulate_nkpc(
    β_f::Float64, β_b::Float64, κ::Float64,
    T::Int, seed::Int;
    σ_mc::Float64=1.0, ρ_mc::Float64=0.8,
    σ_π::Float64=0.5, drop::Int=100
)
    rng = Random.MersenneTwister(seed)
    bigt = T + drop

    mc = zeros(bigt)
    π = zeros(bigt)

    for t in 2:bigt
        mc[t] = ρ_mc * mc[t-1] + σ_mc * randn(rng)
        # Approximate: solve forward for π assuming
        # E[π_{t+1}] ≈ β_b·π_t + κ·ρ_mc·mc_t
        # → π_t = β_b·π_{t-1} + κ·mc_t + noise
        #   (under rational expectations, more complex)
        π[t] = β_b * π[t-1] + κ * mc[t] +
               σ_π * randn(rng)
    end

    return π[drop+1:end], mc[drop+1:end]
end
