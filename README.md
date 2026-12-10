# Item-Specific Rating Scales from Review Text

Do products have their own "rating scale"? The same review text can end up as 3, 4 or 5 stars depending on the item and its audience. This project learns a separate set of star thresholds for every item and uses them to measure how strict or forgiving each item's audience is.

It is the practical part of my master's thesis at FIT ČVUT. The project applies the idea of [this ACM paper](https://dl.acm.org/doi/full/10.1145/3774935.3812702) to products. This is the first version, run on three datasets of different size and domain. See [Limitations](#limitations-and-roadmap) for what is still missing.

## How it works

1. **Text embeddings.** Each review is encoded into a 384-d vector with `all-MiniLM-L6-v2`.
2. **Sparse features.** A top-K sparse autoencoder (1152 latents, K = 32 active) is trained on the train embeddings only and turns each embedding into a sparse code.
3. **Review score.** A linear layer maps the sparse code to one number `y` per review: a "semantic score" of how positive the text is.
4. **Item thresholds.** Every item has four ordered thresholds τ1 < τ2 < τ3 < τ4 that cut the `y` axis into five star zones. The first threshold is a global base value plus a learned item bias, and the gaps are learned per item (passed through `softplus` so the order is always strict). A positive bias means a stricter audience: a higher score is needed for the same stars.
5. **Ordinal likelihood.** `P(rating ≤ k) = sigmoid(τk − y)`, and the probability of each star class is the difference of neighbouring values. The loss is the negative log-likelihood weighted by inverse class frequency, because 5★ dominates all three datasets.

Only items with at least 20 reviews are used, and each item's reviews are split 80/20, so every item is seen in both train and test.

## Datasets and results

| Dataset | Source | Items used | Reviews used (train / test) | Weighted loss, first → last epoch | Item bias range |
|---|---|---|---|---|---|
| [Subscription Boxes](notebooks/01_subscription_boxes.ipynb) | Amazon Reviews 2023 | 112 | 13,657 (10,875 / 2,782) | 1.84 → 1.33 | ≈ −0.6 … +0.85 |
| [Gift Cards](notebooks/02_gift_cards.ipynb) | Amazon Reviews 2023 | 402 | 148,576 (118,700 / 29,876) | 1.56 → 1.26 | ≈ −0.75 … +1.0 |
| [Yelp](notebooks/03_yelp.ipynb) | Yelp Open Dataset, first 100k reviews | 1,187 businesses | 61,681 (48,880 / 12,801) | 1.68 → 1.16 | ≈ −1.1 … +1.05 |

For reference, a uniform guess scores ln 5 ≈ 1.61 on this loss, so the models are 17%, 22% and 28% better than chance.

Share of test reviews of each true rating that is predicted correctly:

| Dataset | 1★ | 2★ | 3★ | 4★ | 5★ |
|---|---|---|---|---|---|
| Subscription Boxes | 0.29 | 0.45 | 0.41 | 0.20 | 0.54 |
| Gift Cards | 0.62 | 0.28 | 0.31 | 0.24 | 0.64 |
| Yelp | 0.70 | 0.30 | 0.42 | 0.23 | 0.70 |

## Findings

- **Items clearly differ in strictness.** Item biases form a bell shape around zero in all three datasets.
- **Strict and forgiving items have different scales.** Strict items have their thresholds shifted to the right and their star zones wider. In Subscription Boxes, τ4 (the 4★→5★ border) is at y ≈ 1.0–1.4 for forgiving items and y ≈ 3.0–3.2 for strict ones, while a typical 5★ review scores about 1.3. A strict item therefore needs a clearly more positive text to reach 5★. In Yelp the same border is at ≈ 0.1–0.4 vs ≈ 3.1–3.4.
- **Examples.**
  - Subscription Boxes: strict Candy Club, Kids Read Daily, SnackSack; forgiving Costa Farms, TheraBox, FaceTory.
  - Gift Cards: strict Spotify, Go Play Golf, Fandango; forgiving Ulta Beauty, Panda Express.
  - Yelp: strict Pho Bistro, Cafe Pontalba, Rittenhouse Market; forgiving The Sweet Life Bakeshop, Alpine Lock and Key, The Sultans of Schlep.
- **The score follows sentiment.** Mean `y` rises steadily from 1★ to 5★ in every dataset, and the extreme ratings are recognised best on the two larger datasets.
- **Errors mostly go to neighbouring ratings.** On Gift Cards and Yelp, 4★ reviews are often predicted as 5★ (0.43 and 0.45), so text alone barely separates the top two ratings.

## Repository structure

```
item-specific-rating-scales/
├── README.md
└── notebooks/
    ├── 01_subscription_boxes.ipynb
    ├── 02_gift_cards.ipynb
    └── 03_yelp.ipynb
```

The three notebooks run the same pipeline. Each is self-contained and follows the same 12 sections: setup, loading, inspection, filtering, split, embeddings, sparse autoencoder, ordinal model, item thresholds, diagnostics, threshold plots, test evaluation.

## Getting started

```bash
pip install torch sentence-transformers datasets pandas numpy scikit-learn matplotlib seaborn kagglehub jupyter
jupyter notebook
```

- Data is **not** included in this repository and is downloaded when a notebook runs, so an internet connection is needed.
- The Amazon notebooks stream the review and metadata files from Hugging Face (`McAuley-Lab/Amazon-Reviews-2023`).
- The Yelp notebook downloads `yelp-dataset/yelp-dataset` through `kagglehub` (Kaggle access required) and reads the first 100,000 lines of the review file.
- A GPU is optional: the code uses CUDA when it is available and falls back to CPU otherwise.

## Limitations and roadmap

Current limitations:
- Evaluation is a confusion matrix on the held-out 20% of each item's reviews. There is no model with global thresholds to compare against, so the gain from item-specific thresholds is not measured yet, and metrics like MAE or weighted kappa are missing.
- Only the training loss is tracked (no validation split or hyperparameter tuning), and the PyTorch seed is not fixed, so numbers may vary slightly between runs.
- Items with few reviews have only about 16 training reviews for four item parameters, so their thresholds are noisy.
- The Yelp data is the first 100,000 lines of the file, not a random sample.
- Product price is not used in this version.

Planned:
- Baseline with global thresholds, extra metrics, and a validation split.
- Visualization of the sparse autoencoder: which latent features respond to which kinds of review text.
- Larger datasets.
- Relating the learned strictness of products to their price.

## References

- Hou et al., *Bridging Language and Items for Retrieval and Recommendation* (2024): the Amazon Reviews 2023 dataset.
- [Yelp Open Dataset](https://www.yelp.com/dataset).
- [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) sentence encoder (Sentence-Transformers).
- [ACM paper](https://dl.acm.org/doi/full/10.1145/3774935.3812702) that the project builds on.

## Tech stack

Python, PyTorch, sentence-transformers, Hugging Face `datasets`, pandas, NumPy, scikit-learn, Matplotlib, Seaborn.
