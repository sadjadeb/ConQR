conda activate pyserini
export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"
export PATH="${JAVA_HOME}/bin:${PATH}"

# =============
# Basic run by bm25 (boolean query mode)
# =============
# python main.py \
#     --dataset msmarco-v1-passage.trecdl2020 \
#     --model gpt-4.1 \
#     --retriever bm25 \
#     --output-dir experiments/dl20_bm25

# =============
# neg_oracle
# =============
# python -m contrastive_pipeline.neg_oracle experiments/dl19_dense --alpha 0.1

# python -m contrastive_pipeline.neg_oracle experiments/dl19_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original \
#     --top-k 3 --num-queries-per-doc 3 --device cuda:0

# python -m contrastive_pipeline.neg_oracle experiments/dl19_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original \
#     --top-k 3 --num-queries-per-doc 3 --device cuda:0 --generator llm --llm-model gpt-5.1

# python -m contrastive_pipeline.neg_oracle experiments/dl20_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original \
#     --top-k 3 --num-queries-per-doc 3 --device cuda:0

# python -m contrastive_pipeline.neg_oracle experiments/dl20_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original \
#     --top-k 3 --num-queries-per-doc 3 --device cuda:0 --generator llm --llm-model gpt-5.1

# python -m contrastive_pipeline.neg_oracle experiments/scifact_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original \
#     --top-k 3 --num-queries-per-doc 3 --device cuda:0

# python -m contrastive_pipeline.neg_oracle experiments/scifact_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original \
#     --top-k 3 --num-queries-per-doc 3 --device cuda:0 --generator llm --llm-model gpt-5.1

# python main.py \
#     --dataset msmarco-v1-passage.trecdl2019  \
#     --model gpt-5.1 \
#     --retriever dense \
#     --contrastive-alpha 0.02 \
#     --contrastive-beta 0.9 \
#     --reformulated-from experiments/dl19_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original/ \
#     --negative-reformulated-from experiments/dl19_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original/oracle_neg_doc2query_doc2query_msmarco-t5-base-v1/ \
#     --skip-reformulate \
#     --score-all-original \
#     --output-dir experiments/dl19_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original_neg-oracle_def0

# python main.py \
#     --dataset msmarco-v1-passage.trecdl2019  \
#     --model gpt-5.1 \
#     --retriever dense \
#     --contrastive-alpha 0.02 \
#     --contrastive-beta 0.9 \
#     --reformulated-from experiments/dl19_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original/ \
#     --negative-reformulated-from experiments/dl19_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original/oracle_neg_llm_gpt-5.1/ \
#     --skip-reformulate \
#     --score-all-original \
#     --output-dir experiments/dl19_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original_neg-oracle_llm_def0

# python main.py \
#     --dataset msmarco-v1-passage.trecdl2020  \
#     --model gpt-5.1 \
#     --retriever dense \
#     --contrastive-alpha 0.02 \
#     --contrastive-beta 0.9 \
#     --reformulated-from experiments/dl20_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original/ \
#     --negative-reformulated-from experiments/dl20_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original/oracle_neg_doc2query_doc2query_msmarco-t5-base-v1/ \
#     --skip-reformulate \
#     --score-all-original \
#     --output-dir experiments/dl20_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original_neg-oracle_def0

# python main.py \
#     --dataset msmarco-v1-passage.trecdl2020  \
#     --model gpt-5.1 \
#     --retriever dense \
#     --contrastive-alpha 0.02 \
#     --contrastive-beta 0.9 \
#     --reformulated-from experiments/dl20_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original/ \
#     --negative-reformulated-from experiments/dl20_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original/oracle_neg_llm_gpt-5.1/ \
#     --skip-reformulate \
#     --score-all-original \
#     --output-dir experiments/dl20_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original_neg-oracle_llm_def0

# python main.py \
#     --dataset scifact \
#     --model gpt-5.1 \
#     --retriever dense \
#     --contrastive-alpha 0.02 \
#     --contrastive-beta 0.4 \
#     --reformulated-from experiments/scifact_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original/ \
#     --negative-reformulated-from experiments/scifact_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original/oracle_neg_doc2query_doc2query_msmarco-t5-base-v1/ \
#     --skip-reformulate \
#     --score-all-original \
#     --output-dir experiments/scifact_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original_neg-oracle

# python main.py \
#     --dataset scifact \
#     --model gpt-5.1 \
#     --retriever dense \
#     --contrastive-alpha 0.02 \
#     --contrastive-beta 0.4 \
#     --reformulated-from experiments/scifact_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original/ \
#     --negative-reformulated-from experiments/scifact_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original/oracle_neg_llm_gpt-5.1/ \
#     --skip-reformulate \
#     --score-all-original \
#     --output-dir experiments/scifact_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original_neg-oracle_llm


# =============
# dense by prompt-2
# =============
# python main.py \
#     --dataset scifact \
#     --model gpt-4.1 \
#     --retriever dense \
#     --output-dir experiments/scifact_dense_p2


# =============
# Basic contrastive reranking using already-reformulated queries
# =============
# python main.py \
#     --dataset scifact \
#     --model gpt-4.1 \
#     --retriever dense \
#     --contrastive-alpha 0.01 \
#     --contrastive-beta 0.4 \
#     --reformulated-from experiments/scifact_dense \
#     --skip-reformulate \
#     --output-dir experiments/scifact_dense_alpha-001_beta-04_margin-gated

# =============
# SciFact dense contrastive, gpt-5.1
# =============
# python main.py \
#     --dataset scifact \
#     --model gpt-5.1 \
#     --retriever dense \
#     --contrastive-alpha 0.01 \
#     --contrastive-beta 0.4 \
#     --reformulated-from experiments/scifact_dense_gpt-51 \
#     --skip-reformulate \
#     --output-dir experiments/scifact_dense_gpt-51_alpha-001_beta-04_margin-gated

# =============
# SciFact dense contrastive + neg reformulations (mugi)
# =============
# python main.py \
#     --dataset scifact \
#     --model gpt-4.1 \
#     --retriever dense \
#     --contrastive-alpha 0.01 \
#     --contrastive-beta 0.4 \
#     --reformulated-from experiments/scifact_dense_mugi \
#     --negative-reformulated-from experiments/scifact_dense \
#     --skip-reformulate \
#     --output-dir experiments/scifact_dense_mugi_alpha-001_beta-04_margin-gated_neg-best

# =============
# SciFact dense phase-2 contrastive + neg reformulations, gpt-5.1
# =============
# python main.py \
#     --dataset scifact \
#     --model gpt-5.1 \
#     --retriever dense \
#     --contrastive-alpha 0.01 \
#     --contrastive-beta 0.4 \
#     --reformulated-from experiments/scifact_dense_p2_gpt-51 \
#     --negative-reformulated-from experiments/scifact_dense \
#     --skip-reformulate \
#     --output-dir experiments/scifact_dense_p2_gpt-51_alpha-001_beta-04_margin-gated_neg-best

# =============
# DL19 dense contrastive fixverify
# =============
# python main.py \
#     --dataset msmarco-v1-passage.trecdl2019 \
#     --model gpt-4.1 \
#     --retriever dense \
#     --contrastive-alpha 0.01 \
#     --contrastive-beta 0.4 \
#     --reformulated-from experiments/dl19_dense \
#     --skip-reformulate \
#     --output-dir experiments/dl19_dense_fixverify

# =============
# BM25 + dense reformulations, contrastive rerank with score norm
# =============
# python main.py \
#     --dataset msmarco-v1-passage.trecdl2019 \
#     --model gpt-4.1 \
#     --retriever bm25 \
#     --reformulation-mode dense \
#     --normalize-contrastive-scores \
#     --contrastive-alpha 0.01 \
#     --contrastive-beta 0.4 \
#     --reformulated-from experiments/dl19_dense_mugi \
#     --skip-reformulate \
#     --output-dir experiments/dl19_bm25_dense-mugi-reform

# python main.py \
#     --dataset msmarco-v1-passage.trecdl2020 \
#     --model gpt-4.1 \
#     --retriever bm25 \
#     --reformulation-mode dense \
#     --normalize-contrastive-scores \
#     --contrastive-alpha 0.01 \
#     --contrastive-beta 0.4 \
#     --reformulated-from experiments/dl20_dense_mugi \
#     --skip-reformulate \
#     --output-dir experiments/dl20_bm25_dense-mugi-reform

# python main.py \
#     --dataset scifact \
#     --model gpt-4.1 \
#     --retriever bm25 \
#     --reformulation-mode dense \
#     --normalize-contrastive-scores \
#     --contrastive-alpha 0.01 \
#     --contrastive-beta 0.4 \
#     --reformulated-from experiments/scifact_dense_mugi \
#     --skip-reformulate \
#     --output-dir experiments/scifact_bm25_dense-mugi-reform

# =============
# DL19 dense contrastive + neg reformulations, gpt-5.1
# =============
# python main.py \
#     --dataset msmarco-v1-passage.trecdl2019  \
#     --model gpt-5.1 \
#     --retriever dense \
#     --contrastive-alpha 0.01 \
#     --contrastive-beta 0.4 \
#     --reformulated-from experiments/dl19_dense_p2_gpt-51 \
#     --negative-reformulated-from experiments/dl19_dense \
#     --skip-reformulate \
#     --output-dir experiments/dl19_dense_p2_gpt-51_alpha-001_beta-04_margin-gated_neg-best

# =============
# DL20 dense contrastive + neg reformulations (mugi)
# =============
# python main.py \
#     --dataset msmarco-v1-passage.trecdl2020  \
#     --model gpt-4.1 \
#     --retriever dense \
#     --contrastive-alpha 0.01 \
#     --contrastive-beta 0.4 \
#     --reformulated-from experiments/dl20_dense_mugi \
#     --negative-reformulated-from experiments/dl20_dense \
#     --skip-reformulate \
#     --output-dir experiments/dl20_dense_mugi_alpha-001_beta-04_margin-gated_neg-best

# =============
# DL20 dense contrastive + neg reformulations, gpt-5.1 phase-2
# =============
# python main.py \
#     --dataset msmarco-v1-passage.trecdl2020  \
#     --model gpt-5.1 \
#     --retriever dense \
#     --contrastive-alpha 0.01 \
#     --contrastive-beta 0.4 \
#     --reformulated-from experiments/dl20_dense_p2_gpt-51 \
#     --negative-reformulated-from experiments/dl20_dense \
#     --skip-reformulate \
#     --output-dir experiments/dl20_dense_p2_gpt-51_alpha-001_beta-04_margin-gated_neg-best

# =============
#  score-all-original mode
# =============
# python main.py \
#     --dataset msmarco-v1-passage.trecdl2019  \
#     --model gpt-4.1 \
#     --retriever dense \
#     --contrastive-alpha 0.02 \
#     --contrastive-beta 0.4 \
#     --reformulated-from experiments/dl19_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original/ \
#     --negative-reformulated-from experiments/dl19_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original/oracle_neg_doc2query_doc2query_msmarco-t5-base-v1/ \
#     --skip-reformulate \
#     --score-all-original \
#     --output-dir experiments/dl19_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original_neg-oracle

# python main.py \
#     --dataset msmarco-v1-passage.trecdl2020  \
#     --model gpt-4.1 \
#     --retriever dense \
#     --contrastive-alpha 0.01 \
#     --contrastive-beta 0.4 \
#     --reformulated-from experiments/dl20_dense_mugi \
#     --skip-reformulate \
#     --score-all-original \
#     --output-dir experiments/dl20_dense_mugi_alpha-001_beta-04_margin-gated_score-all-original

# python main.py \
#     --dataset scifact \
#     --model gpt-4.1 \
#     --retriever dense \
#     --contrastive-alpha 0.01 \
#     --contrastive-beta 0.4 \
#     --reformulated-from experiments/scifact_dense_mugi \
#     --skip-reformulate \
#     --score-all-original \
#     --output-dir experiments/scifact_dense_mugi_alpha-001_beta-04_margin-gated_score-all-original

# =============
#  --prf-grounded --prf-k 10
# =============
# python main.py \
#     --dataset msmarco-v1-passage.trecdl2019  \
#     --model gpt-5.1 \
#     --retriever dense \
#     --contrastive-alpha 0.1 \
#     --contrastive-beta 0.4 \
#     --score-all-original \
#     --prf-grounded \
#     --prf-k 10 \
#     --output-dir experiments/dl19_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original

# python main.py \
#     --dataset msmarco-v1-passage.trecdl2020  \
#     --model gpt-5.1 \
#     --retriever dense \
#     --contrastive-alpha 0.1 \
#     --contrastive-beta 0.4 \
#     --score-all-original \
#     --prf-grounded \
#     --prf-k 10 \
#     --output-dir experiments/dl20_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original

# python main.py \
#     --dataset scifact \
#     --model gpt-5.1 \
#     --retriever dense \
#     --contrastive-alpha 0.1 \
#     --contrastive-beta 0.4 \
#     --score-all-original \
#     --prf-grounded \
#     --prf-k 10 \
#     --output-dir experiments/scifact_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original

# =============
#  Candidate pool: original ∪ positive
# =============
# python main.py \
#     --dataset msmarco-v1-passage.trecdl2019  \
#     --model gpt-5.1 \
#     --retriever dense \
#     --contrastive-alpha 0.02 \
#     --contrastive-beta 0.9 \
#     --reformulated-from experiments/dl19_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original/ \
#     --skip-reformulate \
#     --score-all-original \
#     --margin-gated-penalty \
#     --output-dir experiments/dl19_dense__prf-grounded_prf-k-10_gpt-51_alpha-002_beta-09_margin-gated_score-all-original_union-pool

# python main.py \
#     --dataset msmarco-v1-passage.trecdl2020  \
#     --model gpt-5.1 \
#     --retriever dense \
#     --contrastive-alpha 0.02 \
#     --contrastive-beta 0.9 \
#     --reformulated-from experiments/dl20_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original/ \
#     --skip-reformulate \
#     --score-all-original \
#     --margin-gated-penalty \
#     --output-dir experiments/dl20_dense__prf-grounded_prf-k-10_gpt-51_alpha-002_beta-09_margin-gated_score-all-original_union-pool

# python main.py \
#     --dataset scifact \
#     --model gpt-5.1 \
#     --retriever dense \
#     --contrastive-alpha 0.02 \
#     --contrastive-beta 0.9 \
#     --reformulated-from experiments/scifact_dense__prf-grounded_prf-k-10_gpt-51_alpha-01_beta-04_margin-gated_score-all-original/ \
#     --skip-reformulate \
#     --score-all-original \
#     --margin-gated-penalty \
#     --output-dir experiments/scifact_dense__prf-grounded_prf-k-10_gpt-51_alpha-002_beta-09_margin-gated_score-all-original_union-pool

# =============
#  Lambda
# =============
# python main.py \
#     --dataset msmarco-v1-passage.trecdl2019  \
#     --model gpt-4.1 \
#     --retriever dense \
#     --contrastive-lambda 0.5\
#     --score-all-original \
#     --penalty-mode relative\
#     --prf-grounded \
#     --prf-k 10 \
#     --output-dir experiments/dl19_dense_prf-grounded_prf-k-10_gpt-41_lambda-05_relative_score-all-original_2

# declare -A DATASETS=(
#     [msmarco-v1-passage.trecdl2019]=dl19
#     [msmarco-v1-passage.trecdl2020]=dl20
#     [msmarco-v1-passage.dlhard]=dlhard
#     [scifact]=scifact
#     [fiqa]=fiqa
#     [dbpedia-entity]=dbpedia-entity
#     [trec-covid]=trec-covid
#     [trec-news]=trec-news
# )

declare -A DATASETS=(
    # [scifact]=scifact
    # [fiqa]=fiqa
    [dbpedia-entity]=dbpedia-entity
    # [trec-covid]=trec-covid
)

# declare -A DATASETS=(
#     [msmarco-v1-passage.trecdl2020]=dl20
#     [msmarco-v1-passage.dlhard]=dlhard
# )

# for dataset in "${!DATASETS[@]}"; do
#     name="${DATASETS[$dataset]}"
#     python main.py \
#         --dataset "$dataset" \
#         --model gpt-4.1 \
#         --retriever dense \
#         --positive-method prf \
#         --contrastive-lambda 0.5 \
#         --penalty-mode relative \
#         --score-all-original \
#         --prf-grounded \
#         --prf-k 10 \
#         --prf-positive-k 2 \
#         --output-dir "final_experiments/${name}_dense_prf-grounded_prf-k-10_prf-positive-k-2_gpt-41_lambda-05_relative_score-all-original_prf-positive"
# done

# for dataset in "${!DATASETS[@]}"; do
#     name="${DATASETS[$dataset]}"
#     python contrastive_pipeline/tune_contrastive.py \
#         "final_experiments/${name}_dense_prf-grounded_prf-k-15_prf-max-chars-200_prf-positive-k-4_gpt-41_lambda-05_relative_score-all-original_prf-positive" \
#         --search sweeps \
#         --grid-step 0.02 \
#         --penalty-mode relative \
#         --lambda-max 3.0
# done

# for dataset in "${!DATASETS[@]}"; do
#     name="${DATASETS[$dataset]}"
#     python main.py \
#         --dataset "$dataset" \
#         --model gpt-4.1 \
#         --retriever dense \
#         --contrastive-lambda 0.5 \
#         --reformulated-from "final_experiments/${name}_dense_prf-grounded_prf-k-10_prf-positive-k-3_gpt-41_lambda-05_relative_score-all-original_prf-positive" \
#         --skip-reformulate \
#         --output-dir "final_experiments/${name}_dense_prf-grounded_prf-k-10_prf-positive-k-3_gpt-41_lambda-05_relative_score-all-original_prf-positive_relative"
# done

for dataset in "${!DATASETS[@]}"; do
    name="${DATASETS[$dataset]}"
    python contrastive_pipeline/tune_contrastive.py \
        "final_experiments/${name}_dense_prf-grounded_prf-k-10_prf-positive-k-2_gpt-41_lambda-05_relative_score-all-original_prf-positive" \
        --search grid \
        --grid-step 0.02 \
        --penalty-mode relative \
        --lambda-max 1.0 \
        --fusion interpolate \
        --interp-alpha-max 1.0 \
        --output-subdir "tune_lambda_interp" --interp-alpha-step 0.1
done
