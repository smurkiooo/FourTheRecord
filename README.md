# FourTheRecord (in progress) 

[Русская версия](ReadmeRUSSIAN.md) · [Simplified Technical English](ASD-STE100-Readme.md)

p.s the name is a play on “for the record,” with four bytes per track in case somebody didn't catch that ;).
The repository currently contains the code for preparing listening histories and assigning track codes. Model comparisons will follow.


p.p.s. i plan to try to implement FLASH (Fast LLM-Aligned SimHash for Generative Recommendation) framework for building semantic IDs from this [paper by researchers from Amazon and the university of Illinois Chicago](https://arxiv.org/pdf/2610.07402) and compare it to RQ-VAE. Authors state that FLASH achieves SOTA  performance across multiple datasets without requiring any tokenizer training, while exhibiting stronger generalization in cold-start scenarios
## Motivation and goals

A recommender that learns a separate vector for every track needs a larger table each time its catalog grows. FourTheRecord asks whether tracks that sound alike can share some of those parameters. Each track gets a four-byte code derived from its audio. The model can then look up a vector for each part of the code and combine the four vectors.

The target is a fourfold reduction in inference package size with a loss of at most 0.5 percentage points in HitRate@20. Package size includes model weights, track identifiers and any codes used for ranking.

## Study design and algorithm

The planned comparison uses one catalog and the same listening histories for three models. The baseline learns a 32-dimensional vector for each track. The second model uses codes derived from audio. The third uses the same codes reassigned among tracks by a fixed random permutation. The last comparison measures how the original audio assignment performs against that permutation.

## Semantic ID theory

### Code capacity

A semantic ID is an ordered sequence of indices. Track $i$ has one index at each of $M$ levels. Each level has $K$ choices. The set of possible codes is $\mathcal{S}$.

$$
S_i=(c_{i,1},\ldots,c_{i,M}),\qquad c_{i,m}\in\{0,\ldots,K-1\},\qquad |\mathcal{S}|=K^M
$$

[Mei et al., *Semantic IDs for Music Recommendation*, §2.1](https://arxiv.org/html/2507.18800v1#S2.SS1)

FourTheRecord uses four levels and 128 choices per level. This gives 268,435,456 possible codes. Two tracks can still receive the same code. Each track keeps its original catalog identifier.

### Residual quantization

Rajput et al. apply residual quantization to the output of a learned encoder. The residual k-means baseline starts with the normalized audio vector $x_i$. At level $m$, the algorithm compares the current residual with each cluster center $q_{m,j}$. The nearest center supplies the next index.

```math
\begin{aligned}
r_{i,0} &= x_i, \\
c_{i,m} &= \underset{j\in\{0,\ldots,K-1\}}{\arg\min}\;\lVert r_{i,m-1}-q_{m,j}\rVert_2^2, \\
r_{i,m} &= r_{i,m-1}-q_{m,c_{i,m}}.
\end{aligned}
```

[Rajput et al., *Recommender Systems with Generative Retrieval*, §3.1, Fig. 3](https://arxiv.org/pdf/2305.05065v3#page=4)

Subtracting the selected center leaves the part of the vector that the next level must approximate. FourTheRecord fits the centers with mini-batch k-means at each level.

### Learned audio tokenizer

The RQ-VAE uses the TIGER encoder, residual quantizer and decoder approach on the prepared audio vectors. Shared content codes have also been evaluated in music recommendation. [TIGER](https://arxiv.org/abs/2305.05065) · [Semantic IDs for Music Recommendation](https://arxiv.org/abs/2507.18800)

The CPU configuration uses a 128-unit hidden layer, a 32-dimensional latent vector and four independent 128-entry codebooks. Three autoencoder warm-up epochs precede residual k-means initialization on up to 8,192 training tracks. Twelve epochs jointly optimize reconstruction, codebook and commitment losses with straight-through gradients. A seeded track split reserves 3,000 tracks for reconstruction-based checkpoint selection. Listening events are only used upstream to select the catalog.

```sh
python -m pip install -r requirements-rqvae.txt
python -m fourtherecord.rqvae
```

The run writes aligned `item_ids`, four-column `uint8` codes and tokenizer weights to `artifacts/rqvae.npz`. The catalog produced 28,659 distinct tuples for 30,000 tracks. A total of 2,273 tracks share their tuple with at least one other track. Active entries by level were 128, 126, 123 and 127. Mean squared reconstruction error per input coordinate on the checkpoint-selection split was 0.001592. Recommendation quality still requires a ranking experiment.

![Number of tracks assigned to each token, sorted within each codebook](docs/figures/rqvae-token-use.png)

### Semantic ID distribution

![Distinct prefixes after each byte: 128, 8,184, 24,778 and 28,659](docs/figures/semantic-id-prefixes.png)

The first three bytes distinguish 24,778 groups of tracks. The fourth byte separates these into 28,659 groups across the 30,000-track catalog.

![Number of full IDs for each observed group size, from one to 27 tracks per ID](docs/figures/semantic-id-multiplicity.png)

Each point counts full IDs shared by a given number of tracks. Of the 28,659 IDs, 27,727 belong to a single track. The remaining 932 are shared by 2,273 tracks (7.58% of the catalog). The largest group contains 27 tracks.

With Matplotlib installed, run `python scripts/plot_rqvae.py` after preparation and tokenizer training to reproduce the tokenizer and catalog figures.

### Shared vectors and track scores

Li et al. describe how to combine a separate token embedding from each level. FourTheRecord plans to use their sum with a scale factor of $1/\sqrt{M}$. The planned score follows from the linearity of the dot product.

$$
v_i=\frac{1}{\sqrt{M}}\sum_{m=1}^{M}E_m[c_{i,m}],\qquad h^\top v_i=\frac{1}{\sqrt{M}}\sum_{m=1}^{M}h^\top E_m[c_{i,m}]
$$

[Li et al., *Tokens are All You Need*, §3.3.1, Eq. (3)](https://arxiv.org/html/2607.24865v2#S3.SS3.SSS1)

The table $E_m$ contains vectors learned from listening histories. The vector $h$ represents the current history. Tracks with the same index at level $m$ share a row of $E_m$. Tracks with identical full codes receive the same score for a given history.

## Work to date

The data preparation code selects all Yambda-50M users who listened during the 120-day training period. It counts a play when the listener completed at least half the track. The catalog contains up to 30,000 tracks with valid audio vectors, selected by training frequency. Validation and test each cover the next 14 days after a 30-minute gap.

The split and code assignment have passed tests on synthetic listening histories. Model training and full-catalog ranking are pending.

## Listening histories in Yambda-50M

The 8,794-user cohort produced 10,612,435 qualifying training plays across 411,527 tracks. The most-played 10% of tracks account for 80.1% of those plays. The curve shows how quickly a catalog ranked by training frequency accumulates listening volume.

![Cumulative share of training plays by share of tracks, ranked from most to least played](docs/figures/track-concentration.png)

A shortlist of the 30,000 most-played training tracks covers 68.9% of validation plays and 65.0% of test plays. Tracks with no plays in this cohort during training account for 5.3% and 9.0% of plays in those periods, respectively. These percentages count listening events before audio-vector filtering.

![Share of qualifying validation and test plays covered by the training shortlist](docs/figures/shortlist-coverage.png)

To reproduce the figures, place the pinned Yambda `flat/50m/listens.parquet` under `data/raw/` and run the notebook with the project requirements, pandas, Matplotlib and a Python Jupyter kernel. [Listening history analysis](notebooks/listening-histories.ipynb)

## Shared catalog coverage

The expanded cohort includes all 8,794 listeners active in the training window. The prepared catalog contains 30,000 training tracks with verified, normalized audio vectors. Listener coverage counts active listeners who retain at least one qualifying play in the period.

| Period | Retained / qualifying plays | Retained / active listeners |
| --- | ---: | ---: |
| Train | 7,806,134 / 10,612,435 (73.56%) | 8,598 / 8,682 (99.03%) |
| Validation | 1,021,646 / 1,506,102 (67.83%) | 7,512 / 7,672 (97.91%) |
| Test | 982,778 / 1,536,609 (63.96%) | 8,108 / 8,377 (96.79%) |

![Share of qualifying plays and active listeners retained by the audio catalog](docs/figures/audio-catalog-coverage.png)

Across the three splits, the catalog retains 9,810,558 of the 46,467,212 listening events in Yambda-50M (21.11%).

## Next step

Train the 32-dimensional track-ID baseline on the fixed catalog. Rank all 30,000 tracks and report user-averaged HitRate@20 alongside catalog coverage and inference package size.

## Results

Recommendation quality and inference package size have yet to be measured. HitRate@20 will measure how often the next observed track appears among the first 20 recommendations, averaged equally across users.

## Conclusion

Whether the audio codes meet the size and quality targets remains open.
