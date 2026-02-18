"""
    gmm_rbc_demo.jl — GMM estimation of the RBC model

Validates MacroMoments' GMM implementation on the RBC model
from Ruge-Murcia (2013).

Reference: Ruge-Murcia (2013), GMM.m
"""

using MacroMoments
using Random
using Printf
using LinearAlgebra
using Statistics

# ============================================================
# True parameters (Table 1 of Ruge-Murcia 2013)
# ============================================================
const TRUE_PARAMS = RBCParams(
    β=0.96, δ=0.02, α=1/3,
    γ=1.0, ρ=0.5, σ=0.1
)
const θ_true = [0.96, 0.5, 0.1, 1.0]  # [β, ρ, σ, γ]
const PARAM_NAMES = ["β", "ρ", "σ", "γ"]

# ============================================================
# Step 1: Simulate pseudo-data
# ============================================================
println("=" ^ 60)
println("GMM Estimation of RBC Model")
println("Ruge-Murcia (2013) — Single-Run Validation")
println("=" ^ 60)

smp = 200    # sample size (matches MATLAB)
drop = 100   # burn-in
seed = 42

# Solve and simulate
sol = rbc_solve(TRUE_PARAMS)
println("\nModel solution:")
println("  gx (controls = gx * states):")
for i in 1:3
    @printf("    [%8.5f  %8.5f]\n",
            sol.gx[i,1], sol.gx[i,2])
end
println("  hx (state transition):")
for i in 1:2
    @printf("    [%8.5f  %8.5f]\n",
            sol.hx[i,1], sol.hx[i,2])
end
println("  Eigenvalues of hx: ",
        round.(eigen(sol.hx).values, digits=4))

# Simulate data
data_full = rbc_simulate(sol, smp, seed; drop=drop)
println("\nSimulated data: $(size(data_full)) " *
        "(T × [C, N, Y])")

# Select observables: C and N (columns 1 and 2)
# Scale by 100 to match MATLAB's GMM convention
vv = 100.0 .* data_full[:, 1:2]

# ============================================================
# Step 2: Data moments and HAC weighting matrix
# ============================================================
data_mom, S_hat = data_moments_and_weighting(
    vv; optwt=:optimal)
println("\nData moments (percentage units):")
for (i, name) in enumerate(
    ["Var(C)", "Cov(C,N)", "Var(N)",
     "AutoCov(C)", "AutoCov(N)"])
    @printf("  %-12s %.4f\n", name, data_mom[i])
end

# Compare with theoretical moments (scaled by 10000)
theo_mom = rbc_theoretical_moments(TRUE_PARAMS) .* 10000.0
println("\nTheoretical moments (percentage units):")
for (i, name) in enumerate(
    ["Var(C)", "Cov(C,N)", "Var(N)",
     "AutoCov(C)", "AutoCov(N)"])
    @printf("  %-12s %.4f\n", name, theo_mom[i])
end

# ============================================================
# Step 3: GMM estimation (matching MATLAB exactly)
# ============================================================
println("\n" * "-" ^ 60)
println("2-Step GMM Estimation (with pre-computed HAC)")
println("-" ^ 60)

# Moment function: m_model(θ) * 10000 - m_data
function gmm_moments(θ, info)
    β, ρ, σ, γ = θ[1], θ[2], abs(θ[3]), abs(θ[4])
    if β <= 0 || β >= 1 || abs(ρ) >= 1 || σ <= 0 ||
       γ <= 0
        return fill(1e5, 5)
    end
    try
        m_model = rbc_theoretical_moments(
            [β, ρ, σ, γ]) .* info.scale
        return m_model - info.data_moments
    catch
        return fill(1e5, 5)
    end
end

info = (data_moments=data_mom, scale=10000.0)
θ0 = copy(θ_true)

# Use one-step with optimal W = S⁻¹ (matching MATLAB's
# approach: compute HAC once, use inv(HAC) as weighting)
result = gmm(
    gmm_moments, θ0, info;
    W=:optimal,
    stage=:onestep,
    optimizer=:lbfgs,
    S_hat=S_hat,
    n_obs=smp
)

# ============================================================
# Step 4: Report results
# ============================================================
println("\nResults:")
println("-" ^ 50)
@printf("%-8s  %8s  %8s  %8s  %8s\n",
        "Param", "True", "Estimate", "SE", "t-stat")
println("-" ^ 50)
for i in 1:4
    t_stat = (result.θ_hat[i] - θ_true[i]) /
             result.se[i]
    @printf("%-8s  %8.4f  %8.4f  %8.4f  %8.3f\n",
            PARAM_NAMES[i], θ_true[i],
            result.θ_hat[i], result.se[i], t_stat)
end
println("-" ^ 50)

println("\nConverged: ", result.converged)
println("Objective: ",
        round(result.objective, digits=8))

# J-test
jtest = hansen_j_test(result)
@printf("\nJ-test: J=%.4f  df=%d  p=%.4f\n",
        jtest.stat, jtest.df, jtest.pvalue)

# 95% CIs
ci = gmm_confidence_interval(result; level=0.95)
println("\n95% Confidence Intervals:")
for i in 1:4
    @printf("  %s: [%.4f, %.4f]  %s\n",
            PARAM_NAMES[i], ci.lower[i], ci.upper[i],
            (ci.lower[i] <= θ_true[i] <= ci.upper[i]) ?
                "✓ covers true" : "✗ misses")
end

# ============================================================
# Step 5: Mini Monte Carlo (20 replications)
# ============================================================
println("\n" * "=" ^ 60)
println("Mini Monte Carlo (20 replications)")
println("=" ^ 60)

nrep = 20
coeffs = fill(NaN, nrep, 4)
ses = fill(NaN, nrep, 4)
jstats = fill(NaN, nrep)

function run_mc(nrep, sol, smp, drop, gmm_moments, θ0)
    coeffs = fill(NaN, nrep, 4)
    ses = fill(NaN, nrep, 4)
    jstats = fill(NaN, nrep)
    for it in 1:nrep
        mc_seed = 1000 + it
        mc_data = rbc_simulate(
            sol, smp, mc_seed; drop=drop)
        mc_vv = 100.0 .* mc_data[:, 1:2]
        mc_mom, mc_S = data_moments_and_weighting(
            mc_vv; optwt=:optimal)
        mc_info = (data_moments=mc_mom, scale=10000.0)
        try
            mc_result = gmm(
                gmm_moments, θ0, mc_info;
                W=:optimal,
                stage=:onestep,
                optimizer=:lbfgs,
                S_hat=mc_S,
                n_obs=smp
            )
            if mc_result.converged
                coeffs[it, :] = mc_result.θ_hat
                ses[it, :] = mc_result.se
                jstats[it] = mc_result.J_stat
            end
        catch e
            # Leave as NaN
        end
    end
    return coeffs, ses, jstats
end

coeffs, ses, jstats = run_mc(
    nrep, sol, smp, drop, gmm_moments, θ0)

# Filter valid results
valid = .!isnan.(coeffs[:, 1])
nvalid = count(valid)

println("\nConverged: $nvalid / $nrep")

if nvalid > 5
    vc = coeffs[valid, :]
    vs = ses[valid, :]
    vj = jstats[valid]

    println("\n" * "-" ^ 60)
    @printf("%-6s  %8s  %8s  %8s  %8s  %8s\n",
            "Param", "True", "Mean", "Median",
            "MeanSE", "StdCoef")
    println("-" ^ 60)
    for i in 1:4
        @printf("%-6s  %8.4f  %8.4f  %8.4f  %8.4f  %8.4f\n",
                PARAM_NAMES[i], θ_true[i],
                mean(vc[:, i]),
                median(vc[:, i]),
                mean(vs[:, i]),
                std(vc[:, i]))
    end

    # Type I error
    type1 = type1_error(vc, θ_true, vs)
    println("\nType I error (nom. 5%):")
    for i in 1:4
        @printf("  %s: %.3f\n", PARAM_NAMES[i],
                type1[i])
    end

    # J-test size
    jsize = empirical_size_jtest(vj, 1)
    @printf("\nJ-test empirical size (nom. 5%%): %.3f\n",
            jsize)
end

println("\n" * "=" ^ 60)
println("GMM RBC Demo Complete")
println("=" ^ 60)
