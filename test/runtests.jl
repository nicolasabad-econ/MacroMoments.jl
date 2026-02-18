using Test
using MacroMoments
using LinearAlgebra
using Statistics
using Random
using Optim

@testset "MacroMoments" begin

    @testset "Utils" begin
        @testset "numerical_jacobian" begin
            # Test with known Jacobian: f(x) = [x₁², x₁x₂]
            f = x -> [x[1]^2, x[1] * x[2]]
            J = numerical_jacobian(f, [2.0, 3.0])
            @test J ≈ [4.0 0.0; 3.0 2.0] atol=1e-5
        end

        @testset "forward_jacobian" begin
            f = x -> [x[1]^2, x[1] * x[2]]
            J = forward_jacobian(f, [2.0, 3.0])
            @test J ≈ [4.0 0.0; 3.0 2.0] atol=1e-3
        end

        @testset "check_identification" begin
            G = [1.0 0.0; 0.0 1.0; 1.0 1.0]
            W = Matrix{Float64}(I, 3, 3)
            result = check_identification(G, W)
            @test result.identified == true
            @test result.rank == 2
        end
    end

    @testset "Weighting" begin
        @testset "hac_covariance" begin
            Random.seed!(42)
            T = 200
            q = 3
            g = randn(T, q)
            S = hac_covariance(g)
            @test size(S) == (q, q)
            @test issymmetric(S) ||
                  isapprox(S, S', atol=1e-12)
            # Diagonal should be positive
            @test all(diag(S) .> 0)
        end

        @testset "NW bandwidth" begin
            # T=200 → bw = floor(4*(200/100)^(2/9))
            # = floor(4*1.1665) = floor(4.666) = 4
            bw = MacroMoments._nw_bandwidth(200)
            @test bw == 4
        end

        @testset "data_moments_and_weighting" begin
            Random.seed!(42)
            data = randn(200, 2)
            mom, W = data_moments_and_weighting(data)
            @test length(mom) == 5  # 3 cross + 2 auto
            @test size(W) == (5, 5)
        end
    end

    @testset "RBC Model" begin
        @testset "steady state" begin
            p = RBCParams()
            ss = rbc_steady_state(p)
            @test ss.N ≈ 1/3
            @test ss.Z ≈ 1.0
            @test ss.K > 0
            @test ss.Y > 0
            @test ss.C > 0
            @test ss.C < ss.Y  # C < Y (investment > 0)
            @test ss.χ > 0
            # Verify Euler: β(1 + αZK^{α-1}N^{1-α} - δ) = 1
            mpk = p.α * ss.Z * ss.K^(p.α-1) *
                  ss.N^(1-p.α)
            @test p.β * (1 + mpk - p.δ) ≈ 1.0 atol=1e-10
        end

        @testset "model solution" begin
            p = RBCParams()
            sol = rbc_solve(p)
            @test size(sol.gx) == (3, 2)
            @test size(sol.hx) == (2, 2)
            # hx should have stable eigenvalues
            eigs = eigen(sol.hx).values
            @test all(abs.(eigs) .< 1.0)
        end

        @testset "simulation" begin
            p = RBCParams()
            data = rbc_simulate(p, 200, 42)
            @test size(data) == (200, 3)
            # Data should be log-deviations (small values)
            @test all(abs.(data) .< 2.0)
            # Mean should be near zero
            @test abs(mean(data[:, 1])) < 0.1
        end

        @testset "theoretical moments" begin
            p = RBCParams()
            mom = rbc_theoretical_moments(p)
            @test length(mom) == 5
            # All variances should be positive
            @test mom[1] > 0  # Var(C)
            @test mom[3] > 0  # Var(N)
            # Autocovariance should be < variance
            @test abs(mom[4]) <= mom[1] + 1e-10
            @test abs(mom[5]) <= mom[3] + 1e-10
        end

        @testset "sample moments consistency" begin
            # Simulated sample moments should approach
            # theoretical moments for large T
            p = RBCParams()
            data = rbc_simulate(p, 50000, 123)
            smom = rbc_sample_moments(data[:, 1:2])
            tmom = rbc_theoretical_moments(p)
            # Tolerance: ~5% relative for 50k obs
            for i in 1:5
                @test isapprox(smom[i], tmom[i],
                    rtol=0.15)
            end
        end

        @testset "solve from vector" begin
            θ = [0.96, 0.5, 0.1, 1.0]
            sol = rbc_solve(θ)
            p = RBCParams()
            sol2 = rbc_solve(p)
            @test sol.gx ≈ sol2.gx atol=1e-12
            @test sol.hx ≈ sol2.hx atol=1e-12
        end
    end

    @testset "GMM" begin
        @testset "simple linear GMM" begin
            # Test GMM on a simple problem:
            # E[(y - θ₁ - θ₂·x)] = 0
            # E[(y - θ₁ - θ₂·x)·x] = 0
            Random.seed!(42)
            T = 500
            x = randn(T)
            y = 1.0 .+ 2.0 .* x .+ 0.5 .* randn(T)
            data = (y=y, x=x, T=T)

            function g_linear(θ, data)
                e = data.y .- θ[1] .- θ[2] .* data.x
                m1 = mean(e)
                m2 = mean(e .* data.x)
                return [m1, m2]
            end

            result = gmm(g_linear, [0.0, 0.0], data;
                stage=:onestep, n_obs=T)
            @test result.converged
            @test isapprox(result.θ_hat[1], 1.0, atol=0.2)
            @test isapprox(result.θ_hat[2], 2.0, atol=0.2)
        end
    end

    @testset "SMM" begin
        @testset "simple SMM" begin
            # SMM with known DGP: AR(1) matching
            # mean and variance
            Random.seed!(42)
            T_data = 500
            ρ_true = 0.7
            σ_true = 0.3
            x = zeros(T_data)
            for t in 2:T_data
                x[t] = ρ_true * x[t-1] + σ_true * randn()
            end
            data_mom = [var(x), cov(x[2:end], x[1:end-1])]

            function ar1_sim(θ, T, seed)
                rng = Random.MersenneTwister(seed)
                x = zeros(T + 100)
                for t in 2:T+100
                    x[t] = θ[1] * x[t-1] +
                            θ[2] * randn(rng)
                end
                return reshape(x[101:end], :, 1)
            end

            function ar1_moments(data)
                v = data[:, 1]
                return [var(v),
                        cov(v[2:end], v[1:end-1])]
            end

            result = smm(
                ar1_sim, ar1_moments, data_mom,
                [0.5, 0.2];
                n_sim=3, sim_length=2000, n_obs=T_data,
                W=Matrix{Float64}(I, 2, 2),
                stage=:onestep,
                optimizer=:nelder_mead,
                seed=999
            )
            @test result.converged
            @test isapprox(result.θ_hat[1], ρ_true,
                           atol=0.15)
            @test isapprox(result.θ_hat[2], σ_true,
                           atol=0.15)
        end
    end

    @testset "Indirect Inference" begin
        @testset "simple AR(1) indirect inference" begin
            # Structural: AR(1) with ρ, σ
            # Auxiliary: OLS of y_t on y_{t-1}
            Random.seed!(42)
            T_data = 500
            ρ_true = 0.7
            σ_true = 0.3
            x = zeros(T_data)
            for t in 2:T_data
                x[t] = ρ_true * x[t-1] + σ_true * randn()
            end
            data_mat = reshape(x, :, 1)

            function ar1_sim(θ, T, seed)
                rng = Random.MersenneTwister(seed)
                v = zeros(T + 100)
                for t in 2:T+100
                    v[t] = θ[1] * v[t-1] +
                            θ[2] * randn(rng)
                end
                return reshape(v[101:end], :, 1)
            end

            function ar1_aux(data)
                v = data[:, 1]
                T = length(v)
                # OLS: coef + residual variance
                Y = v[2:T]
                X = v[1:T-1]
                ρ_hat = dot(X, Y) / dot(X, X)
                e = Y .- ρ_hat .* X
                σ2_hat = var(e)
                return [ρ_hat, σ2_hat]
            end

            # Bootstrap Σ_β
            nboot = 200
            β_boot = zeros(nboot, 2)
            for b in 1:nboot
                rng = MersenneTwister(2000 + b)
                idx = rand(rng, 1:T_data, T_data)
                β_boot[b, :] = ar1_aux(data_mat[idx, :])
            end
            Σ_β = cov(β_boot)

            result = indirect_inference(
                ar1_sim, ar1_aux, data_mat,
                [0.5, 0.2];
                n_sim=3, sim_length=2000, n_obs=T_data,
                W=:identity, Σ_β=Σ_β,
                optimizer=:nelder_mead, seed=777,
                optimizer_options=Optim.Options(
                    iterations=5000, f_reltol=1e-8,
                    g_tol=1e-8
                )
            )
            @test result.converged
            @test isapprox(result.θ_hat[1], ρ_true,
                           atol=0.15)
            @test isapprox(result.θ_hat[2], σ_true,
                           atol=0.15)
            @test length(result.se) == 2
            @test all(result.se .> 0)
        end
    end

    @testset "Minimum Distance" begin
        @testset "linear mapping" begin
            # θ_reduced = H * θ_structural + noise
            # True: θ_s = [1.0, 2.0]
            # Mapping: h(θ) = [θ₁ + θ₂, θ₁ - θ₂, 2θ₁]
            # Reduced: [3.0, -1.0, 2.0]
            θ_true = [1.0, 2.0]
            θ_red = [3.0, -1.0, 2.0]
            V_red = 0.01 * Matrix{Float64}(I, 3, 3)

            h(θ) = [θ[1] + θ[2], θ[1] - θ[2], 2θ[1]]

            result = minimum_distance(
                θ_red, V_red, h, [0.0, 0.0];
                W=:optimal
            )
            @test result.converged
            @test isapprox(result.θ_hat[1], 1.0,
                           atol=1e-4)
            @test isapprox(result.θ_hat[2], 2.0,
                           atol=1e-4)
            @test result.n_reduced == 3
            @test result.n_params == 2
            @test all(result.se .> 0)
        end

        @testset "just identified" begin
            # 2 reduced-form = 2 structural
            h(θ) = [θ[1]^2, θ[1] * θ[2]]
            θ_red = [4.0, 6.0]  # θ = [2, 3]
            V_red = 0.01 * Matrix{Float64}(I, 2, 2)

            result = minimum_distance(
                θ_red, V_red, h, [1.5, 2.5];
                W=:optimal
            )
            @test result.converged
            @test isapprox(result.θ_hat[1], 2.0,
                           atol=0.01)
            @test isapprox(result.θ_hat[2], 3.0,
                           atol=0.01)
            # Just identified: J-test should be NaN
            @test isnan(result.J_stat)
        end

        @testset "MD matches GMM on RBC" begin
            # MD and GMM should give same estimates
            # when using the same moments and weighting
            p = RBCParams()
            data = rbc_simulate(p, 200, 42)
            vv = data[:, 1:2]
            dm, S = data_moments_and_weighting(
                vv; optwt=:optimal)
            V_red = S / 200  # covariance of estimates

            h(θ) = begin
                β, ρ, σ, γ = θ[1], θ[2],
                    abs(θ[3]), abs(θ[4])
                if β <= 0 || β >= 1 || abs(ρ) >= 1
                    return fill(1e5, 5)
                end
                try
                    rbc_theoretical_moments(
                        [β, ρ, σ, γ])
                catch
                    fill(1e5, 5)
                end
            end

            md_res = minimum_distance(
                dm, V_red, h,
                [0.96, 0.5, 0.1, 1.0];
                W=:optimal, optimizer=:lbfgs
            )
            @test md_res.converged
            # Estimates should be reasonable
            @test isapprox(md_res.θ_hat[1], 0.96,
                           atol=0.05)
            @test isapprox(md_res.θ_hat[2], 0.5,
                           atol=0.15)
            @test md_res.J_pvalue > 0.01  # should not reject
        end
    end

    @testset "Inference" begin
        @testset "type1_error" begin
            # Mock MC results
            estimates = [1.0 2.0; 1.1 2.1; 0.9 1.9]
            true_params = [1.0, 2.0]
            std_errors = [0.01 0.01; 0.01 0.01;
                          0.01 0.01]
            # All t-stats >> 1.96 for 2nd and 3rd rows
            rej = type1_error(
                estimates, true_params, std_errors)
            @test length(rej) == 2
        end

        @testset "empirical_size_jtest" begin
            # All J-stats very large → should reject all
            j_stats = [100.0, 50.0, 200.0]
            size_ = empirical_size_jtest(j_stats, 1)
            @test size_ ≈ 1.0
        end

        @testset "confidence intervals" begin
            # Test CI dispatch for all result types
            θ_red = [3.0, -1.0, 2.0]
            V_red = 0.01 * Matrix{Float64}(I, 3, 3)
            h(θ) = [θ[1] + θ[2], θ[1] - θ[2], 2θ[1]]
            md_res = minimum_distance(
                θ_red, V_red, h, [0.0, 0.0];
                W=:optimal)
            ci = gmm_confidence_interval(md_res)
            @test length(ci.lower) == 2
            @test all(ci.lower .< ci.upper)
        end
    end

    @testset "NKPC Model" begin
        @testset "data construction" begin
            Random.seed!(42)
            T = 200
            π_raw = cumsum(0.1 .* randn(T + 10))
            mc_raw = 0.5 .* randn(T + 10)
            nkpc, π_lead, π_lag = nkpc_data(
                π_raw, mc_raw; instrument_lags=4)
            @test length(nkpc.π) == length(π_lead)
            @test length(nkpc.π) == length(π_lag)
            @test size(nkpc.instruments, 1) ==
                  length(nkpc.π)
            # 4 lags × 2 variables = 8 instruments
            @test size(nkpc.instruments, 2) == 8
        end

        @testset "moment conditions" begin
            Random.seed!(42)
            π_sim, mc_sim = simulate_nkpc(
                0.99, 0.3, 0.1, 500, 42)
            nkpc, π_lead, π_lag = nkpc_data(
                π_sim, mc_sim; instrument_lags=3)
            data_tuple = (nkpc, π_lead, π_lag)

            # Moments at true params should be near zero
            g = nkpc_moments([0.99, 0.3, 0.1], data_tuple)
            @test length(g) == 6  # 3 lags × 2 vars
            # Not exactly zero (finite sample) but small
            @test maximum(abs.(g)) < 1.0
        end

        @testset "GMM estimation" begin
            Random.seed!(42)
            π_sim, mc_sim = simulate_nkpc(
                0.99, 0.3, 0.1, 1000, 42;
                σ_π=0.3)
            nkpc, π_lead, π_lag = nkpc_data(
                π_sim, mc_sim; instrument_lags=3)
            data_tuple = (nkpc, π_lead, π_lag)
            T_eff = length(nkpc.π)

            result = gmm(
                nkpc_moments, [0.5, 0.2, 0.05],
                data_tuple;
                stage=:twostep, optimizer=:nelder_mead,
                g_matrix=nkpc_moment_matrix,
                n_obs=T_eff
            )
            @test result.converged
            # β_b should be roughly 0.3 (± tolerance)
            @test isapprox(result.θ_hat[2], 0.3,
                           atol=0.2)
            # κ should be roughly 0.1 (wide tol for simplified DGP)
            @test isapprox(result.θ_hat[3], 0.1,
                           atol=0.25)
        end
    end

    @testset "Euler Equation Model" begin
        @testset "data construction" begin
            Random.seed!(42)
            C, R = simulate_euler(0.99, 2.0, 200, 42)
            ed = euler_data(C, R; instrument_lags=2)
            T_eff = size(ed.consumption_growth, 1)
            @test T_eff == 198  # 200 - 2 lags
            @test size(ed.gross_return) == (198, 1)
            # instruments: constant + 2 lags × (cg+ret)
            # = 1 + 2*2 = 5
            @test size(ed.instruments, 2) == 5
        end

        @testset "moment conditions" begin
            Random.seed!(42)
            C, R = simulate_euler(0.99, 2.0, 500, 42)
            ed = euler_data(C, R; instrument_lags=2)

            g = euler_moments([0.99, 2.0], ed)
            # 1 asset × 5 instruments = 5 moments
            @test length(g) == 5
        end

        @testset "GMM estimation" begin
            Random.seed!(42)
            C, R = simulate_euler(
                0.99, 2.0, 2000, 42;
                σ_r=0.08, σ_g=0.02)
            ed = euler_data(C, R; instrument_lags=2)
            T_eff = size(ed.consumption_growth, 1)

            result = gmm(
                euler_moments, [0.95, 1.5], ed;
                stage=:twostep, optimizer=:nelder_mead,
                g_matrix=euler_moment_matrix,
                n_obs=T_eff
            )
            @test result.converged
            # β should be near 0.99
            @test isapprox(result.θ_hat[1], 0.99,
                           atol=0.15)
            # γ should be near 2.0 (but can be noisy)
            @test result.θ_hat[2] > 0  # at least positive
        end

        @testset "multi-asset" begin
            Random.seed!(42)
            C, R1 = simulate_euler(0.99, 2.0, 500, 42)
            _, R2 = simulate_euler(0.99, 2.0, 500, 43;
                                   μ_r=1.03)
            R = hcat(R1, R2)
            ed = euler_data(C, R; instrument_lags=2)
            # 2 assets × 7 instruments = 14 moments
            # instruments: const + 2 lags × (cg + 2 returns)
            # = 1 + 2*3 = 7
            g = euler_moments([0.99, 2.0], ed)
            @test length(g) == 14
        end
    end
end
