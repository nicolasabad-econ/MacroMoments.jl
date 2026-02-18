# MacroMoments

Structural estimation via moments in Julia: **GMM**, **SMM**,
**Indirect Inference**, and **Minimum Distance**.

Translated from the MATLAB code accompanying Ruge-Murcia (2013),
"GMM Estimation of DSGE Models," *Handbook of Research Methods
and Applications in Empirical Macroeconomics*.

This package is **standalone** — it does not depend on JulVar.

## Installation

```julia
using Pkg
Pkg.develop(path="/home/nicolas/quant et code/MacroMoments")
```

## Estimators

### GMM — Generalized Method of Moments

1-step, 2-step, iterated, and CUE estimation with HAC
(Newey-West) covariance.

```julia
using MacroMoments

# Define moment function: g(θ, data) → Vector
result = gmm(moment_fn, θ0, data;
    stage=:twostep,           # :onestep, :twostep, :iterated, :cue
    optimizer=:lbfgs,         # :lbfgs, :nelder_mead, :bfgs
    W=:optimal,               # :identity, :optimal, or Matrix
    g_matrix=per_obs_fn,      # for HAC covariance
    n_obs=T
)

result.θ_hat    # parameter estimates
result.se       # standard errors
result.J_stat   # Hansen J overidentification test
result.J_pvalue # p-value (χ²)
```

### SMM — Simulated Method of Moments

Matches simulated moments to data moments with (1 + 1/τ)
SE correction for simulation noise.

```julia
result = smm(simulator, moment_fn, data_moments, θ0;
    n_sim=1, sim_length=1000, n_obs=200,
    W=W_hat, S_mat=S_hat,
    stage=:onestep, optimizer=:nelder_mead,
    seed=42
)
```

### Indirect Inference

Matches auxiliary model parameters (e.g., VAR coefficients)
between data and simulations.

```julia
result = indirect_inference(
    simulator, auxiliary_fn, β_data, θ0;
    n_sim=50, sim_length=500, n_obs=200,
    W=W_hat, Σ_β=Σ_hat
)
```

### Minimum Distance

Special case of GMM where moments = reduced-form estimates
minus structural mapping.

```julia
result = minimum_distance(
    mapping_fn, θ0, reduced_form;
    V_reduced=V_hat, n_obs=T
)
```

## Models

### RBC Model

Real Business Cycle model with first-order perturbation
solution (Schmitt-Grohe & Uribe method):

```julia
p = RBCParams(β=0.96, δ=0.02, α=1/3, γ=1.0, ρ=0.5, σ=0.1)
sol = rbc_solve(p)
data = rbc_simulate(sol, 200, 42)
moments = rbc_theoretical_moments([0.96, 0.5, 0.1, 1.0])
```

### New Keynesian Phillips Curve

Hybrid NKPC: π_t = β_f E[π_{t+1}] + β_b π_{t-1} + κ mc_t

```julia
nkpc, π_lead, π_lag = nkpc_data(π, mc; instrument_lags=4)
g = nkpc_moments([β_f, β_b, κ], (nkpc, π_lead, π_lag))
```

### Euler Equation

Hansen-Singleton (1982) consumption Euler equation:
E[β R_t (C_{t+1}/C_t)^{-γ} - 1 | Z_t] = 0

```julia
ed = euler_data(consumption, returns; instrument_lags=2)
g = euler_moments([β, γ], ed)
```

## Inference

```julia
# Hansen J-test
hansen_j_test(result)

# Wald test on subset of parameters
gmm_wald_test(result, R, r)

# Confidence intervals
gmm_confidence_interval(result, j; level=0.95)

# Type I error and J-test empirical size (Monte Carlo)
type1_error(coeffs, θ_true, ses)
empirical_size_jtest(jstats, df)
```

## Utilities

```julia
# Numerical Jacobian (central differences)
J = numerical_jacobian(f, x; h=1e-5)

# Forward differences
J = forward_jacobian(f, x; h=1e-7)

# Identification check
check_identification(g, θ0, data)

# HAC covariance (Newey-West / Bartlett kernel)
S = hac_covariance(G; bandwidth=:auto)

# Data moments + optimal weighting matrix
m, W = data_moments_and_weighting(data; optwt=:optimal)
```

## Demo Scripts

| Script | Description |
|--------|-------------|
| `scripts/gmm_rbc_demo.jl` | GMM estimation of RBC model |
| `scripts/smm_rbc_demo.jl` | SMM estimation of RBC model |
| `scripts/indirect_inference_demo.jl` | II + MD estimation |
| `scripts/replicate_ruge_murcia.jl` | 500-rep Monte Carlo (Tables 1-2) |

Run a demo:
```bash
julia --project=. scripts/gmm_rbc_demo.jl
```

## Tests

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

82 tests covering: GMM (identity/optimal/2-step/iterated/CUE),
SMM, Indirect Inference, Minimum Distance, HAC covariance,
inference, RBC model, NKPC, and Euler equation.

## Package Structure

```
src/
├── MacroMoments.jl    # Module, includes, exports
├── types.jl              # GMMResult, SMMResult, etc.
├── utils.jl              # numerical_jacobian, check_identification
├── weighting.jl          # hac_covariance, data_moments_and_weighting
├── gmm.jl               # Core GMM estimator
├── smm.jl               # SMM estimator
├── indirect_inference.jl # Indirect Inference estimator
├── minimum_distance.jl   # Minimum Distance estimator
├── inference.jl          # J-test, Wald test, CIs, Type I error
└── models/
    ├── rbc.jl            # RBC model (solve, simulate, moments)
    ├── nkpc.jl           # New Keynesian Phillips Curve
    └── euler.jl          # Consumption Euler equation
```

## References

- Hansen, L.P. (1982). "Large Sample Properties of Generalized
  Method of Moments Estimators." *Econometrica*, 50(4).
- Hansen, L.P. & Singleton, K.J. (1982). "Generalized Instrumental
  Variables Estimation of Nonlinear Rational Expectations Models."
  *Econometrica*, 50(5).
- Galí, J. & Gertler, M. (1999). "Inflation Dynamics: A Structural
  Econometric Analysis." *Journal of Monetary Economics*, 44(2).
- Ruge-Murcia, F. (2013). "Methods to Estimate Dynamic Stochastic
  General Equilibrium Models." In *Handbook of Research Methods and
  Applications in Empirical Macroeconomics*, Ch. 3.
- Schmitt-Grohe, S. & Uribe, M. (2004). "Solving Dynamic General
  Equilibrium Models Using a Second-Order Approximation to the
  Policy Function." *Journal of Economic Dynamics and Control*.
