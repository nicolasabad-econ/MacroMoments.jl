"""
    MacroMoments

Structural estimation via moments: GMM, SMM, and Indirect
Inference. Translated from Ruge-Murcia (2013) "GMM Estimation
of DSGE Models."

This package is **standalone** — it does NOT depend on StructuralVAR.
"""
module MacroMoments

using LinearAlgebra
using Statistics
using Random
using Optim
using Distributions
using Printf

# --- Types ---
include("types.jl")

# --- Utilities ---
include("utils.jl")

# --- Weighting matrices ---
include("weighting.jl")

# --- Core estimators ---
include("gmm.jl")
include("smm.jl")
include("indirect_inference.jl")
include("minimum_distance.jl")

# --- Inference ---
include("inference.jl")

# --- Models ---
include(joinpath("models", "rbc.jl"))
include(joinpath("models", "nkpc.jl"))
include(joinpath("models", "euler.jl"))

# --- Exports ---

# Types
export GMMResult, SMMResult, IndirectInferenceResult,
       MinimumDistanceResult

# Core estimators
export gmm, smm, indirect_inference, minimum_distance

# Weighting
export hac_covariance, data_moments_and_weighting

# Inference
export hansen_j_test, gmm_wald_test,
       gmm_confidence_interval,
       type1_error, empirical_size_jtest

# Utilities
export numerical_jacobian, forward_jacobian,
       check_identification

# RBC model
export RBCParams, RBCSolution,
       rbc_steady_state, rbc_solve,
       rbc_simulate, rbc_theoretical_moments,
       rbc_sample_moments, rbc_gmm_moment_fn,
       rbc_smm_simulate

# NKPC model
export NKPCData, nkpc_data, nkpc_moments,
       nkpc_moment_matrix, simulate_nkpc

# Euler equation model
export EulerData, euler_data, euler_moments,
       euler_moment_matrix, simulate_euler

end # module
