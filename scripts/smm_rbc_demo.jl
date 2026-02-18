"""
    smm_rbc_demo.jl — SMM estimation of the RBC model

Validates MacroMoments' SMM implementation on the RBC model
from Ruge-Murcia (2013).

Key features tested:
- Common random numbers (fixed seed across θ evaluations)
- (1 + 1/S) correction for simulation noise in SEs
- Comparison with GMM estimates

Reference: Ruge-Murcia (2013), SMM.m and SMMOF.m
"""

using MacroMoments
using Optim
using Random
using Printf
using LinearAlgebra
using Statistics

# ============================================================
# True parameters
# ============================================================
const TRUE_PARAMS = RBCParams(
    β=0.96, δ=0.02, α=1/3,
    γ=1.0, ρ=0.5, σ=0.1
)
const θ_true = [0.96, 0.5, 0.1, 1.0]  # [β, ρ, σ, γ]
const PARAM_NAMES = ["β", "ρ", "σ", "γ"]

println("=" ^ 60)
println("SMM Estimation of RBC Model")
println("Ruge-Murcia (2013) — Single-Run Validation")
println("=" ^ 60)

# ============================================================
# Step 1: Simulate pseudo-data (same as GMM)
# ============================================================
smp = 200    # sample size
drop = 100   # burn-in
seed = 42
tao_ratio = 5  # τ = sim_length / smp (matching SMMOF.m)
sim_length = tao_ratio * smp  # = 1000

sol = rbc_solve(TRUE_PARAMS)

# Simulate data
data_full = rbc_simulate(sol, smp, seed; drop=drop)
# SMM: data NOT scaled by 100 (matching SMM.m line 58)
vv = data_full[:, 1:2]

# Data moments and HAC weighting matrix
data_mom, S_hat = data_moments_and_weighting(
    vv; optwt=:optimal)
println("\nData moments (raw log-deviation units):")
for (i, name) in enumerate(
    ["Var(C)", "Cov(C,N)", "Var(N)",
     "AutoCov(C)", "AutoCov(N)"])
    @printf("  %-12s %.6f\n", name, data_mom[i])
end

# ============================================================
# Step 2: Define simulator and moment function
# ============================================================

# Simulator: simulates RBC data, returns T × 2 [C, N]
function rbc_simulator(θ, T, seed)
    return rbc_smm_simulate(θ, T, seed; drop=100)
end

# Moment function: same 5 moments as data
function smm_moments_fn(data)
    return rbc_sample_moments(data; start=3)
end

# Verify simulator works
test_sim = rbc_simulator(θ_true, sim_length, 201108)
test_mom = smm_moments_fn(test_sim)
println("\nSimulated moments at true params (τ=$sim_length):")
for (i, name) in enumerate(
    ["Var(C)", "Cov(C,N)", "Var(N)",
     "AutoCov(C)", "AutoCov(N)"])
    @printf("  %-12s %.6f (data: %.6f)\n",
            name, test_mom[i], data_mom[i])
end

# ============================================================
# Step 3: SMM Estimation
# ============================================================
println("\n" * "-" ^ 60)
println("SMM Estimation (τ/T=$tao_ratio, " *
        "sim_length=$sim_length)")
println("-" ^ 60)

result = smm(
    rbc_simulator,
    smm_moments_fn,
    data_mom,
    copy(θ_true);  # start from true
    n_sim=1,
    sim_length=sim_length,
    n_obs=smp,
    W=inv(S_hat),  # optimal weighting
    S_mat=S_hat,
    stage=:onestep,
    optimizer=:nelder_mead,
    seed=201108,  # matches SMMOF.m
    sim_drop=100,
    optimizer_options=Optim.Options(
        iterations=5000,
        f_reltol=1e-8,
        g_tol=1e-8
    )
)

# ============================================================
# Step 4: Report results
# ============================================================
println("\nResults:")
println("-" ^ 55)
@printf("%-8s  %8s  %8s  %8s  %8s\n",
        "Param", "True", "Estimate", "SE", "t-stat")
println("-" ^ 55)
for i in 1:4
    t_stat = (result.θ_hat[i] - θ_true[i]) /
             result.se[i]
    @printf("%-8s  %8.4f  %8.4f  %8.4f  %8.3f\n",
            PARAM_NAMES[i], θ_true[i],
            result.θ_hat[i], result.se[i], t_stat)
end
println("-" ^ 55)

println("\nConverged: ", result.converged)
println("Objective: ",
        round(result.obj_value, digits=8))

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

function run_smm_mc(nrep, sol, smp, drop, sim_length, θ0)
    coeffs = fill(NaN, nrep, 4)
    ses = fill(NaN, nrep, 4)
    jstats = fill(NaN, nrep)
    for it in 1:nrep
        mc_seed = 2000 + it
        mc_data = rbc_simulate(
            sol, smp, mc_seed; drop=drop)
        mc_vv = mc_data[:, 1:2]  # no 100x scaling for SMM
        mc_mom, mc_S = data_moments_and_weighting(
            mc_vv; optwt=:optimal)
        try
            mc_result = smm(
                rbc_simulator,
                smm_moments_fn,
                mc_mom,
                θ0;
                n_sim=1,
                sim_length=sim_length,
                n_obs=smp,
                W=inv(mc_S),
                S_mat=mc_S,
                stage=:onestep,
                optimizer=:nelder_mead,
                seed=201108,
                sim_drop=100,
                optimizer_options=Optim.Options(
                    iterations=5000,
                    f_reltol=1e-8,
                    g_tol=1e-8
                )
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

coeffs, ses, jstats = run_smm_mc(
    20, sol, smp, drop, sim_length, copy(θ_true))

valid = .!isnan.(coeffs[:, 1])
nvalid = count(valid)
println("\nConverged: $nvalid / 20")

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

    type1 = type1_error(vc, θ_true, vs)
    println("\nType I error (nom. 5%):")
    for i in 1:4
        @printf("  %s: %.3f\n", PARAM_NAMES[i],
                type1[i])
    end

    jsize = empirical_size_jtest(vj, 1)
    @printf("\nJ-test empirical size (nom. 5%%): %.3f\n",
            jsize)
end

println("\n" * "=" ^ 60)
println("SMM RBC Demo Complete")
println("=" ^ 60)
