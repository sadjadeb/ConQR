conda activate pyserini
export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"
export PATH="${JAVA_HOME}/bin:${PATH}"

# ── Bayesian optimization over continuous alpha/beta (50 trials) ─────────────
# python contrastive_pipeline/tune_contrastive.py experiments/dl19_dense --num-trials 50

# ── Full grid (alpha,beta in 0.0,0.02,...,1.0) heatmap + 1-D sweeps ───────────
# grid  : 51x51 = 2601 evals -> grid_heatmap_<metric>.png  (~30-45 min/experiment)
# sweeps: vary alpha (beta=--fixed-beta) and beta (alpha=--fixed-alpha) line plots
# Outputs land in <experiment>/tune_alpha_beta/.

# python contrastive_pipeline/tune_contrastive.py experiments/dl19_dense \
#     --search grid sweeps --grid-step 0.02

# python contrastive_pipeline/tune_contrastive.py experiments/dl19_dense_gpt-51 \
#     --search grid sweeps --grid-step 0.02

# python contrastive_pipeline/tune_contrastive.py experiments/dl19_dense_mugi \
#     --search grid sweeps --grid-step 0.02

# python contrastive_pipeline/tune_contrastive.py experiments/dl20_dense \
#     --search grid sweeps --grid-step 0.02

# python contrastive_pipeline/tune_contrastive.py experiments/dl20_dense_gpt-51 \
#     --search grid sweeps --grid-step 0.02

# python contrastive_pipeline/tune_contrastive.py experiments/dl20_dense_mugi \
#     --search grid sweeps --grid-step 0.02

# python contrastive_pipeline/tune_contrastive.py experiments/scifact_dense \
#     --search grid sweeps --grid-step 0.02

# python contrastive_pipeline/tune_contrastive.py experiments/scifact_dense_gpt-51 \
#     --search grid sweeps --grid-step 0.02

# python contrastive_pipeline/tune_contrastive.py experiments/scifact_dense_mugi \
#     --search grid sweeps --grid-step 0.02


# python contrastive_pipeline/tune_contrastive.py experiments/dl19_dense__prf-grounded_prf-k-10_gpt-51_alpha-002_beta-09_margin-gated_score-all-original_union-pool \
#     --search grid --grid-step 0.02 --penalty-mode relative --output-subdir tune_alpha_beta_relative

# python contrastive_pipeline/tune_contrastive.py experiments/dl20_dense__prf-grounded_prf-k-10_gpt-51_alpha-002_beta-09_margin-gated_score-all-original_union-pool\
#     --search grid --grid-step 0.02 --penalty-mode relative --output-subdir tune_alpha_beta_relative

# python contrastive_pipeline/tune_contrastive.py experiments/scifact_dense__prf-grounded_prf-k-10_gpt-51_alpha-002_beta-09_margin-gated_score-all-original_union-pool \
#     --search grid --grid-step 0.02 --penalty-mode relative --output-subdir tune_alpha_beta_relative


# python contrastive_pipeline/tune_contrastive.py experiments/dl19_dense__prf-grounded_prf-k-10_gpt-51_alpha-002_beta-09_margin-gated_score-all-original_union-pool \
#     --search grid --grid-step 0.02 --penalty-mode relative --output-subdir tune_alpha_beta_relative_b2 --beta-max 2.0

# python contrastive_pipeline/tune_contrastive.py experiments/dl20_dense__prf-grounded_prf-k-10_gpt-51_alpha-002_beta-09_margin-gated_score-all-original_union-pool\
#     --search grid --grid-step 0.02 --penalty-mode relative --output-subdir tune_alpha_beta_relative_b2 --beta-max 2.0

# python contrastive_pipeline/tune_contrastive.py experiments/scifact_dense__prf-grounded_prf-k-10_gpt-51_alpha-002_beta-09_margin-gated_score-all-original_union-pool \
#     --search grid --grid-step 0.02 --penalty-mode relative --output-subdir tune_alpha_beta_relative_b2 --beta-max 2.0

# python contrastive_pipeline/tune_contrastive.py experiments/scifact_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original_neg-oracle \
#     --search grid sweeps --grid-step 0.02 --margin-gated

# python contrastive_pipeline/tune_contrastive.py experiments/scifact_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original_neg-oracle_llm \
#     --search grid sweeps --grid-step 0.02 --margin-gated

# python contrastive_pipeline/tune_contrastive.py experiments/dl20_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original \
#     --search grid sweeps --grid-step 0.02 --margin-gated --output-subdir tune_alpha_beta_margin-gated

# python contrastive_pipeline/tune_contrastive.py experiments/scifact_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original \
#     --search grid sweeps --grid-step 0.02 --margin-gated --output-subdir tune_alpha_beta_margin-gated


# python contrastive_pipeline/tune_contrastive.py final_experiments/dl19_dense__prf-grounded_prf-k-10_gpt-41_lambda-05_relative_score-all-original_2 \
#     --search sweeps --grid-step 0.02 --penalty-mode relative --lambda-max 3.0

# python contrastive_pipeline/tune_contrastive.py experiments/dl20_dense__prf-grounded_prf-k-10_gpt-41_lambda-05_relative_score-all-original \
#     --search sweeps --grid-step 0.02 --penalty-mode relative --lambda-max 3.0

# python contrastive_pipeline/tune_contrastive.py experiments/scifact_dense__prf-grounded_prf-k-10_gpt-41_lambda-05_relative_score-all-original \
#     --search sweeps --grid-step 0.02 --penalty-mode relative --lambda-max 3.0