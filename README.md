<h1 align="center">SemGCN: Semantic Initialization and Alignment in Graph-based Recommendation Systems</h1>

<p align="center">
  <a href="https://github.com/Huytutu/SemGCN-Semantic-Initialization-and-Alignment-in-Graph-based-Recommendation-Systems"><img src="https://img.shields.io/badge/GitHub-Code-black" alt="GitHub Code"></a>
  <img src="https://img.shields.io/badge/Python-3.10+-blue" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-ee4c2c" alt="PyTorch">
  <img src="https://img.shields.io/badge/Dataset-Amazon%20Video%20Games-orange" alt="Dataset">
</p>

<p align="center"><b>Huy Nguyen</b></p>

## Overview

### Abstract

Pure collaborative filtering struggles with sparse interactions and long-tail items, and co-interaction alone does
not capture that items can be semantically similar. **SemGCN** (implemented as `LightGCN_Semantic`) extends
[LightGCN](https://arxiv.org/abs/2002.02126) with lightweight item-text semantics:

1. **Semantic warm-start.** Item embeddings are initialised from frozen text vectors
   (`all-MiniLM-L6-v2`, mean-pooled, linearly projected to the embedding size, cached offline).
2. **Alignment regularisation.** The collaborative item embeddings are pulled toward their semantic targets by
   an auxiliary loss `L = L_BPR + L_reg + λ_align · L_align` (`mse` or `cosine`).

The accompanying write-up is `Semantic_Initialization_and_Alignment_in_Graph_based_Recommendation_Systems.pdf`
(LaTeX source: `paper_sections.tex`).

## Highlights

- **Simple and cheap:** text is encoded once offline and cached; training is standard BPR.
- **Built on a common framework:** a SELFRec-style codebase with MF, LightGCN and LightGCN_Semantic.
- **Full-ranking evaluation** on Amazon Video Games (all items scored, training items filtered), Recall/NDCG at
  K = 10 and 20, with a leave-one-out split (one validation and one test item per user).

## Results

Best run saved in `results/` for each model (Amazon Video Games, test split):

| Model | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 |
| --- | ---: | ---: | ---: | ---: |
| LightGCN | 0.05450 | 0.02937 | 0.08265 | 0.03644 |
| LightGCN_Semantic | 0.05784 | 0.03095 | 0.08777 | 0.03847 |

> **Read these numbers with care.**
> - They are the best of several single-seed runs. Other recorded runs differ: LightGCN_Semantic ranges from
>   0.0532 to 0.0581 Recall@10, so some of its runs are *below* the best LightGCN run (0.0545). The reported gain
>   of about 5–6% relative is therefore not established as robust; multi-seed mean ± std is needed.
> - The training loop evaluates on the test split every 5 epochs and keeps the best checkpoint, i.e. model
>   selection uses test data. The validation split (`Video_Games.valid.csv`) is not used for selection.
> - Earlier runs in `results/` (e.g. LightGCN at ~0.018–0.027 Recall@10) used other data (`yelp2018`) or settings and
>   are not comparable.
> - Hyperparameters in `conf/*.yaml` (`n_layer: 1`, `lambda_align: 0.5`, `cosine`) differ from those described
>   in the write-up (L = 2 for the semantic model, λ = 0.1, MSE). Check which setting produced each saved run.

## Usage

### Install

```bash
git clone https://github.com/Huytutu/SemGCN-Semantic-Initialization-and-Alignment-in-Graph-based-Recommendation-Systems.git
cd SemGCN-Semantic-Initialization-and-Alignment-in-Graph-based-Recommendation-Systems
pip install -r requirements.txt   # plus a suitable torch build
```

### Data

`dataset/` contains the Video Games splits (`Video_Games.{train,valid,test}.csv`) and the cleaned item metadata
(`cleaned_meta_Video_Games.jsonl`, joined on `parent_asin`). `data_preprocessing.ipynb` shows how they were built.

### Train and evaluate

```bash
python main.py
# enter one of: LightGCN | MF | LightGCN_Semantic
```

Settings live in `conf/<Model>.yaml`. Semantic vectors are cached in `dataset/semantic_cache/`. Metrics and top-20
lists are written to `results/`; `visualize_results.ipynb` plots the comparison.

## Repository Layout

```text
.
├── model/graph/        # MF.py, LightGCN.py, LightGCN_Semantic.py
├── conf/               # per-model YAML configs
├── base/  data/  util/ # recommender base classes, graph/data loading, sampler, evaluation
├── dataset/            # Video Games splits, metadata, semantic cache
├── results/            # saved runs (performance + top-20 lists)
├── data_preprocessing.ipynb  visualize_results.ipynb
├── main.py  SELFRec.py
├── paper_sections.tex  # write-up source (+ PDF)
└── requirements.txt
```

## Notes

- `results/` is large (hundreds of MB, mostly `*-top-20items.txt`). Consider moving it to a release or Git LFS.
- Built on ideas and code structure from SELFRec / LightGCN; see the references in `paper_sections.tex`.
