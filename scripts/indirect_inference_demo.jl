"""
    indirect_inference_demo.jl — Indirect Inference + Minimum
    Distance estimation of the RBC model

Validates MacroMoments' Phase C implementations:
1. Indirect Inference: uses VAR(1) coefficients + residual
   variances on [C,N] as auxiliary model (7 aux params)
2. Minimum Distance: maps structural → reduced-form analytical
   moments, estimates by minimizing distance

Reference: Ruge-Murcia (2013); Gouriéroux et al. (1993)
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
println("Indirect Inference & Minimum Distance")
println("RBC Model — Phase C Validation")
println("=" ^ 60)

# ============================================================
# Step 1: Simulate pseudo-data
# ============================================================
smp = 200    # sample size
drop = 100   # burn-in
seed = 42

sol = rbc_solve(TRUE_PARAMS)
data_full = rbc_simulate(sol, smp, seed; drop=drop)
vv = data_full[:, 1:2]  # [C, N] in log-deviations

println("\nData: $smp observations of [C, N]")

# ============================================================
# Part A: Indirect Inference
# ============================================================
println("\n" * "=" ^ 60)
println("Part A: Indirect Inference")
println("Auxiliary: VAR(1) coeffs + residual variances")
println("=" ^ 60)

# Auxiliary model: VAR(1) coefficients + residual covariance
# y_t = A * y_{t-1} + u_t
# Aux params: [vec(A); vech(Σ_u)] = 4 + 3 = 7 elements
function var1_auxiliary(data::Matrix{Float64})
    T = size(data, 1)
    Y = data[2:T, :]     # (T-1) × 2
    X = data[1:T-1, :]   # (T-1) × 2
    A_hat = (X' * X) \ (X' * Y)  # 2 × 2
    U = Y - X * A_hat             # residuals
    Σ_u = (U' * U) / (T - 1)     # 2 × 2
    # Return: vec(A) + vech(Σ_u)
    return vcat(vec(A_hat),
                [Σ_u[1,1], Σ_u[1,2], Σ_u[2,2]])
end

# Simulator
function ii_simulator(θ, T, seed)
    return rbc_smm_simulate(θ, T, seed; drop=100)
end

# Estimate on real data
β_data = var1_auxiliary(vv)
q_ii = length(β_data)
println("\nAuxiliary params on real data ($q_ii params):")
aux_names = ["A[1,1]", "A[2,1]", "A[1,2]", "A[2,2]",
             "Σ[1,1]", "Σ[1,2]", "Σ[2,2]"]
for i in 1:q_ii
    @printf("  %-8s = %.6f\n", aux_names[i], β_data[i])
end

# Bootstrap covariance of auxiliary params
function bootstrap_auxiliary_cov(data, nboot=500)
    T = size(data, 1)
    q = length(var1_auxiliary(data))
    β_boot = zeros(nboot, q)
    for b in 1:nboot
        rng = MersenneTwister(1000 + b)
        idx = rand(rng, 1:T, T)
        β_boot[b, :] = var1_auxiliary(data[idx, :])
    end
    return cov(β_boot)
end

Σ_β = bootstrap_auxiliary_cov(vv)
println("\nΣ_β diagonal (bootstrap):")
for i in 1:q_ii
    @printf("  %-8s  %.6f\n", aux_names[i], Σ_β[i, i])
end

# Run Indirect Inference
sim_length = 5 * smp  # τ = 1000
println("\n" * "-" ^ 60)
println("II Estimation (n_sim=5, sim_length=$sim_length)")
println("-" ^ 60)

ii_result = indirect_inference(
    ii_simulator,
    var1_auxiliary,
    vv,
    copy(θ_true);
    n_sim=5,
    sim_length=sim_length,
    n_obs=smp,
    W=:identity,
    Σ_β=Σ_β,
    optimizer=:nelder_mead,
    seed=12345,
    sim_drop=100,
    optimizer_options=Optim.Options(
        iterations=10000,
        f_reltol=1e-8,
        g_tol=1e-8
    )
)

println("\nResults:")
println("-" ^ 55)
@printf("%-8s  %8s  %8s  %8s  %8s\n",
        "Param", "True", "Estimate", "SE", "t-stat")
println("-" ^ 55)
for i in 1:4
    t_stat = (ii_result.θ_hat[i] - θ_true[i]) /
             ii_result.se[i]
    @printf("%-8s  %8.4f  %8.4f  %8.4f  %8.3f\n",
            PARAM_NAMES[i], θ_true[i],
            ii_result.θ_hat[i], ii_result.se[i], t_stat)
end
println("-" ^ 55)

println("\nConverged: ", ii_result.converged)

# Auxiliary params comparison
println("\nAuxiliary params comparison:")
@printf("  %-8s  %10s  %10s\n",
        "Param", "Data", "Simulated")
for i in 1:q_ii
    @printf("  %-8s  %10.6f  %10.6f\n",
            aux_names[i],
            ii_result.auxiliary_data[i],
            ii_result.auxiliary_sim[i])
end

if !isnan(ii_result.wald_stat)
    @printf("\nWald test: stat=%.4f  df=%d  p=%.4f\n",
            ii_result.wald_stat,
            q_ii - 4,
            ii_result.wald_pvalue)
end

# 95% CIs
ci = gmm_confidence_interval(ii_result; level=0.95)
println("\n95% Confidence Intervals:")
for i in 1:4
    covers = ci.lower[i] <= θ_true[i] <= ci.upper[i]
    @printf("  %s: [%.4f, %.4f]  %s\n",
            PARAM_NAMES[i], ci.lower[i], ci.upper[i],
            covers ? "✓ covers true" : "✗ misses")
end

# ============================================================
# Part B: Minimum Distance
# ============================================================
println("\n" * "=" ^ 60)
println("Part B: Minimum Distance Estimation")
println("=" ^ 60)

# Reduced-form: 5 moments from data
data_mom, S_hat = data_moments_and_weighting(
    vv; optwt=:optimal)
# V_reduced = S_hat / T (covariance of moment estimates)
V_reduced = S_hat / smp

println("\nReduced-form estimates (5 moments):")
mom_names = ["Var(C)", "Cov(C,N)", "Var(N)",
             "AutoCov(C)", "AutoCov(N)"]
for (i, name) in enumerate(mom_names)
    @printf("  %-12s %.8f  (SE: %.6f)\n",
            name, data_mom[i], sqrt(V_reduced[i, i]))
end

# Structural mapping: h(θ) = theoretical moments
function md_h(θ)
    β, ρ, σ, γ = θ[1], θ[2], abs(θ[3]), abs(θ[4])
    if β <= 0 || β >= 1 || abs(ρ) >= 1 || σ <= 0 ||
       γ <= 0
        return fill(1e5, 5)
    end
    try
        return rbc_theoretical_moments([β, ρ, σ, γ])
    catch
        return fill(1e5, 5)
    end
end

# Minimum Distance estimation
println("\n" * "-" ^ 60)
println("MD Estimation (W = V_reduced⁻¹)")
println("-" ^ 60)

md_result = minimum_distance(
    data_mom,
    V_reduced,
    md_h,
    copy(θ_true);
    W=:optimal,
    optimizer=:lbfgs,
    optimizer_options=Optim.Options(
        iterations=5000,
        f_reltol=1e-8,
        g_tol=1e-8
    )
)

println("\nResults:")
println("-" ^ 55)
@printf("%-8s  %8s  %8s  %8s  %8s\n",
        "Param", "True", "Estimate", "SE", "t-stat")
println("-" ^ 55)
for i in 1:4
    t_stat = (md_result.θ_hat[i] - θ_true[i]) /
             md_result.se[i]
    @printf("%-8s  %8.4f  %8.4f  %8.4f  %8.3f\n",
            PARAM_NAMES[i], θ_true[i],
            md_result.θ_hat[i], md_result.se[i], t_stat)
end
println("-" ^ 55)

println("\nConverged: ", md_result.converged)
@printf("Objective: %.4f\n", md_result.objective)
@printf("J-test: J=%.4f  df=%d  p=%.4f\n",
        md_result.J_stat,
        md_result.n_reduced - md_result.n_params,
        md_result.J_pvalue)

# 95% CIs
ci_md = gmm_confidence_interval(md_result; level=0.95)
println("\n95% Confidence Intervals:")
for i in 1:4
    covers = ci_md.lower[i] <= θ_true[i] <= ci_md.upper[i]
    @printf("  %s: [%.4f, %.4f]  %s\n",
            PARAM_NAMES[i], ci_md.lower[i], ci_md.upper[i],
            covers ? "✓ covers true" : "✗ misses")
end

# ============================================================
# Part C: Compare all estimators
# ============================================================
println("\n" * "=" ^ 60)
println("Comparison: GMM vs SMM vs II vs MD")
println("=" ^ 60)

# Quick GMM estimate for comparison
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

gmm_data_mom, gmm_S = data_moments_and_weighting(
    100.0 .* vv; optwt=:optimal)
gmm_info = (data_moments=gmm_data_mom, scale=10000.0)

gmm_result = gmm(
    gmm_moments, copy(θ_true), gmm_info;
    W=:optimal, stage=:onestep,
    optimizer=:lbfgs, S_hat=gmm_S, n_obs=smp
)

# Quick SMM estimate
function rbc_simulator(θ, T, seed)
    return rbc_smm_simulate(θ, T, seed; drop=100)
end

function smm_moments_fn(data)
    return rbc_sample_moments(data; start=3)
end

smm_result = smm(
    rbc_simulator, smm_moments_fn, data_mom,
    copy(θ_true);
    n_sim=1, sim_length=sim_length, n_obs=smp,
    W=inv(S_hat), S_mat=S_hat,
    stage=:onestep, optimizer=:nelder_mead,
    seed=201108, sim_drop=100,
    optimizer_options=Optim.Options(
        iterations=5000, f_reltol=1e-8, g_tol=1e-8
    )
)

println("\n" * "-" ^ 70)
@printf("%-6s  %6s  %8s  %8s  %8s  %8s\n",
        "Param", "True", "GMM", "SMM", "II", "MD")
println("-" ^ 70)
for i in 1:4
    @printf("%-6s  %6.3f  %8.4f  %8.4f  %8.4f  %8.4f\n",
            PARAM_NAMES[i], θ_true[i],
            gmm_result.θ_hat[i],
            smm_result.θ_hat[i],
            ii_result.θ_hat[i],
            md_result.θ_hat[i])
end
println("-" ^ 70)

println("\nStandard errors:")
println("-" ^ 70)
@printf("%-6s  %6s  %8s  %8s  %8s  %8s\n",
        "Param", "", "GMM", "SMM", "II", "MD")
println("-" ^ 70)
for i in 1:4
    @printf("%-6s  %6s  %8.4f  %8.4f  %8.4f  %8.4f\n",
            PARAM_NAMES[i], "",
            gmm_result.se[i],
            smm_result.se[i],
            ii_result.se[i],
            md_result.se[i])
end
println("-" ^ 70)

println("\n" * "=" ^ 60)
println("Phase C Validation Complete")
println("=" ^ 60)
