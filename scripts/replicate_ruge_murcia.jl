"""
    replicate_ruge_murcia.jl — Monte Carlo replication of
    Ruge-Murcia (2013), Tables 1-2

500 replications of GMM and SMM estimation of the RBC model.
Reports: mean, median, mean SE, std of estimates, Type I
error, J-test empirical size.

Settings match MATLAB code exactly:
- GMM: 100x scaling, optimal HAC, LBFGS, TolFun=1e-5
- SMM: no scaling, τ=5, sim_length=1000, seed=201108,
       NelderMead, TolFun=1e-6, (1+τ) correction

Reference: Ruge-Murcia (2013), "GMM Estimation of DSGE
Models," Handbook of Research Methods and Applications in
Empirical Macroeconomics.
"""

using MacroMoments
using Optim
using Random
using Printf
using LinearAlgebra
using Statistics
using Distributions

# ============================================================
# Settings (matching MATLAB exactly)
# ============================================================
const NREP = 500
const SMP = 200
const DROP = 100
const TAO_RATIO = 5          # τ = sim_length / smp
const SIM_LENGTH = TAO_RATIO * SMP  # = 1000
const SMM_SEED = 201108      # fixed seed for CRN in SMM

const TRUE_PARAMS = RBCParams(
    β=0.96, δ=0.02, α=1/3,
    γ=1.0, ρ=0.5, σ=0.1
)
const θ_true = [0.96, 0.5, 0.1, 1.0]
const PARAM_NAMES = ["β", "ρ", "σ", "γ"]
const NPAR = 4
const NMOM = 5
const DF = NMOM - NPAR  # = 1

println("=" ^ 65)
println("Monte Carlo Replication — Ruge-Murcia (2013)")
println("GMM and SMM Estimation of the RBC Model")
println("=" ^ 65)
@printf("Replications: %d\n", NREP)
@printf("Sample size:  %d\n", SMP)
@printf("Parameters:   [β=%.2f, ρ=%.1f, σ=%.1f, γ=%.1f]\n",
        θ_true...)

# Pre-solve the model once for simulation
const SOL = rbc_solve(TRUE_PARAMS)

# ============================================================
# GMM moment function (matching GMMOF.m)
# ============================================================
function gmm_moments(θ, info)
    β, ρ, σ, γ = θ[1], θ[2], abs(θ[3]), abs(θ[4])
    if β <= 0 || β >= 1 || abs(ρ) >= 1 || σ <= 0 ||
       γ <= 0
        return fill(1e5, NMOM)
    end
    try
        m = rbc_theoretical_moments([β, ρ, σ, γ]) .*
            info.scale
        return m - info.data_moments
    catch
        return fill(1e5, NMOM)
    end
end

# ============================================================
# SMM simulator and moments (matching SMMOF.m + Comp.m)
# ============================================================
function smm_simulator(θ, T, seed)
    return rbc_smm_simulate(θ, T, seed; drop=100)
end

function smm_moments_fn(data)
    return rbc_sample_moments(data; start=3)
end

# ============================================================
# Single GMM replication
# ============================================================
function run_gmm_rep(data_seed)
    # Generate data
    data = rbc_simulate(SOL, SMP, data_seed; drop=DROP)
    vv = 100.0 .* data[:, 1:2]  # 100x scaling

    # Moments and HAC
    data_mom, S_hat = data_moments_and_weighting(
        vv; optwt=:optimal)
    info = (data_moments=data_mom, scale=10000.0)

    # Estimate
    result = gmm(
        gmm_moments, copy(θ_true), info;
        W=:optimal, stage=:onestep,
        optimizer=:lbfgs, S_hat=S_hat, n_obs=SMP,
        optimizer_options=Optim.Options(
            iterations=5000,
            f_reltol=1e-5,
            g_tol=1e-8
        )
    )

    if !result.converged
        return nothing
    end

    return (θ=result.θ_hat, se=result.se,
            J=result.J_stat)
end

# ============================================================
# Single SMM replication
# ============================================================
function run_smm_rep(data_seed)
    # Generate data (no 100x scaling for SMM)
    data = rbc_simulate(SOL, SMP, data_seed; drop=DROP)
    vv = data[:, 1:2]

    # Moments and HAC
    data_mom, S_hat = data_moments_and_weighting(
        vv; optwt=:optimal)

    # Estimate
    result = smm(
        smm_simulator, smm_moments_fn, data_mom,
        copy(θ_true);
        n_sim=1, sim_length=SIM_LENGTH, n_obs=SMP,
        W=inv(S_hat), S_mat=S_hat,
        stage=:onestep, optimizer=:nelder_mead,
        seed=SMM_SEED, sim_drop=100,
        optimizer_options=Optim.Options(
            iterations=5000,
            f_reltol=1e-6,
            g_tol=1e-8
        )
    )

    if !result.converged
        return nothing
    end

    return (θ=result.θ_hat, se=result.se,
            J=result.J_stat)
end

# ============================================================
# Run Monte Carlo
# ============================================================
function run_monte_carlo(nrep, method::Symbol)
    coeffs = fill(NaN, nrep, NPAR)
    ses = fill(NaN, nrep, NPAR)
    jstats = fill(NaN, nrep)
    n_converged = 0
    n_failed = 0

    run_fn = method === :gmm ? run_gmm_rep : run_smm_rep

    for it in 1:nrep
        if it % 50 == 0 || it == 1
            @printf("  %s rep %d/%d (converged: %d)\n",
                    uppercase(string(method)), it, nrep,
                    n_converged)
        end

        data_seed = 1000 + it
        try
            result = run_fn(data_seed)
            if result !== nothing
                coeffs[it, :] = result.θ
                ses[it, :] = result.se
                jstats[it] = result.J
                n_converged += 1
            else
                n_failed += 1
            end
        catch e
            n_failed += 1
        end
    end

    return coeffs, ses, jstats, n_converged, n_failed
end

# ============================================================
# Report results (matching MATLAB output format)
# ============================================================
function report_mc(method_name, coeffs, ses, jstats,
                   n_converged, n_failed, nrep)
    println("\n" * "=" ^ 65)
    println("$method_name Results ($n_converged/$nrep " *
            "converged)")
    println("=" ^ 65)

    # Filter valid results
    valid = .!isnan.(coeffs[:, 1])
    nv = count(valid)
    if nv < 5
        println("Too few valid replications ($nv)")
        return
    end

    vc = coeffs[valid, :]
    vs = ses[valid, :]
    vj = jstats[valid]

    # --- Table 1: Parameter estimates ---
    println("\n" * "-" ^ 65)
    @printf("%-6s  %6s  %8s  %8s  %8s  %8s\n",
            "Param", "True", "Mean", "Median",
            "MeanSE", "StdCoef")
    println("-" ^ 65)
    for j in 1:NPAR
        @printf("%-6s  %6.3f  %8.4f  %8.4f  %8.4f  %8.4f\n",
                PARAM_NAMES[j], θ_true[j],
                mean(vc[:, j]),
                median(vc[:, j]),
                mean(vs[:, j]),
                std(vc[:, j]))
    end
    println("-" ^ 65)

    # --- Bias and RMSE ---
    println("\n" * "-" ^ 65)
    @printf("%-6s  %10s  %10s  %10s\n",
            "Param", "Bias", "RMSE", "MAE")
    println("-" ^ 65)
    for j in 1:NPAR
        bias = mean(vc[:, j]) - θ_true[j]
        rmse = sqrt(mean((vc[:, j] .- θ_true[j]).^2))
        mae = mean(abs.(vc[:, j] .- θ_true[j]))
        @printf("%-6s  %10.5f  %10.5f  %10.5f\n",
                PARAM_NAMES[j], bias, rmse, mae)
    end
    println("-" ^ 65)

    # --- Type I error ---
    # Matching MATLAB: reject if |t-stat| >= 1.96
    type1 = type1_error(vc, θ_true, vs)
    sd_type1 = sqrt.(type1 .* (1.0 .- type1) ./ nv)

    println("\nType I error (nominal 5%):")
    for j in 1:NPAR
        @printf("  %s: %.3f  (SE: %.3f)\n",
                PARAM_NAMES[j], type1[j], sd_type1[j])
    end

    # --- J-test empirical size ---
    # Matching MATLAB: reject if cdf(Chi2, J) > 0.95
    jsize = empirical_size_jtest(vj, DF)
    sd_jsize = sqrt(jsize * (1 - jsize) / nv)
    @printf("\nJ-test empirical size (nominal 5%%): %.3f  (SE: %.3f)\n", jsize, sd_jsize)

    # --- Coverage of 95% CIs ---
    println("\n95% CI coverage:")
    z = quantile(Normal(), 0.975)
    for j in 1:NPAR
        coverage = 0
        for i in 1:nv
            lo = vc[i, j] - z * vs[i, j]
            hi = vc[i, j] + z * vs[i, j]
            if lo <= θ_true[j] <= hi
                coverage += 1
            end
        end
        cov_rate = coverage / nv
        @printf("  %s: %.3f  (%d/%d)\n",
                PARAM_NAMES[j], cov_rate, coverage, nv)
    end
end

# ============================================================
# Run GMM Monte Carlo
# ============================================================
println("\n" * "-" ^ 65)
println("Running GMM Monte Carlo ($NREP replications)...")
println("-" ^ 65)
t_gmm = @elapsed begin
    gmm_c, gmm_s, gmm_j, gmm_nc, gmm_nf =
        run_monte_carlo(NREP, :gmm)
end
@printf("GMM done in %.1f seconds\n", t_gmm)
report_mc("GMM", gmm_c, gmm_s, gmm_j,
          gmm_nc, gmm_nf, NREP)

# ============================================================
# Run SMM Monte Carlo
# ============================================================
println("\n" * "-" ^ 65)
println("Running SMM Monte Carlo ($NREP replications)...")
println("-" ^ 65)
t_smm = @elapsed begin
    smm_c, smm_s, smm_j, smm_nc, smm_nf =
        run_monte_carlo(NREP, :smm)
end
@printf("SMM done in %.1f seconds\n", t_smm)
report_mc("SMM", smm_c, smm_s, smm_j,
          smm_nc, smm_nf, NREP)

# ============================================================
# Side-by-side comparison
# ============================================================
println("\n" * "=" ^ 65)
println("Side-by-Side Comparison: GMM vs SMM")
println("=" ^ 65)

gmm_valid = .!isnan.(gmm_c[:, 1])
smm_valid = .!isnan.(smm_c[:, 1])
gvc = gmm_c[gmm_valid, :]
svc = smm_c[smm_valid, :]
gvs = gmm_s[gmm_valid, :]
svs = smm_s[smm_valid, :]

println("\n" * "-" ^ 65)
@printf("%-6s  %6s  %10s  %10s  %10s  %10s\n",
        "", "True", "GMM Mean", "SMM Mean",
        "GMM RMSE", "SMM RMSE")
println("-" ^ 65)
for j in 1:NPAR
    gmm_rmse = sqrt(mean((gvc[:, j] .- θ_true[j]).^2))
    smm_rmse = sqrt(mean((svc[:, j] .- θ_true[j]).^2))
    @printf("%-6s  %6.3f  %10.4f  %10.4f  %10.5f  %10.5f\n",
            PARAM_NAMES[j], θ_true[j],
            mean(gvc[:, j]), mean(svc[:, j]),
            gmm_rmse, smm_rmse)
end
println("-" ^ 65)

println("\nType I error comparison:")
gmm_t1 = type1_error(gvc, θ_true, gvs)
smm_t1 = type1_error(svc, θ_true, svs)
for j in 1:NPAR
    @printf("  %s: GMM=%.3f  SMM=%.3f\n",
            PARAM_NAMES[j], gmm_t1[j], smm_t1[j])
end

gmm_jsize = empirical_size_jtest(
    gmm_j[gmm_valid], DF)
smm_jsize = empirical_size_jtest(
    smm_j[smm_valid], DF)
@printf("\nJ-test size: GMM=%.3f  SMM=%.3f\n",
        gmm_jsize, smm_jsize)

@printf("\nTotal time: %.1f seconds\n",
        t_gmm + t_smm)
println("\n" * "=" ^ 65)
println("Monte Carlo Replication Complete")
println("=" ^ 65)
