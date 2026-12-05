# FourTheRecord (in progress) 

[Русская версия](ReadmeRUSSIAN.md) · [Simplified Technical English](ASD-STE100-Readme.md)

p.s the name is a play on “for the record,” with four bytes per track in case somebody didn't catch that ;).
The repository prepares listening histories, assigns audio-derived track codes and compares next-track ranking models.

The RQ-VAE package with K=256 was 9.99 times smaller than Dense32. Across three training seeds, mean test HitRate@20 fell from 12.355% to 8.037%. The loss of 4.319 percentage points exceeds the limit of 0.5. The catalog covers 63.96% of qualifying test plays. [Three-seed test results](#three-seed-test-results)

The SimHash experiment uses Stage I of FLASH with audio embeddings. [FLASH SimHash tokenizer](#flash-simhash-tokenizer)


## Motivation and goals

A recommender that learns a separate vector for every track needs a larger table each time its catalog grows. FourTheRecord asks whether tracks that sound alike can share some of those parameters. Each track gets a four-byte code derived from its audio. The model can then look up a vector for each part of the code and combine the four vectors.

The target is a fourfold reduction in inference package size with a loss of at most 0.5 percentage points in HitRate@20. Package size includes model weights, track identifiers and any codes used for ranking.

## Study design and algorithm

The initial comparison uses one catalog and the same listening histories for three models. The baseline learns a 32-dimensional vector for each track. The second model uses codes derived from audio. The third uses the same codes reassigned among tracks by a fixed random permutation. The last comparison measures how the original audio assignment performs against that permutation.

## Semantic ID theory

### Code capacity

A semantic ID is an ordered sequence of indices. Track $i$ has one index at each of $M$ levels. Each level has $K$ choices. The set of possible codes is $\mathcal{S}$.

$$
S_i=(c_{i,1},\ldots,c_{i,M}),\qquad c_{i,m}\in\{0,\ldots,K-1\},\qquad |\mathcal{S}|=K^M
$$

[Mei et al., *Semantic IDs for Music Recommendation*, §2.1](https://arxiv.org/html/2507.18800v1#S2.SS1)

The initial comparison uses four levels and 128 choices per level. This gives 268,435,456 possible codes. Two tracks can still receive the same code. Each track keeps its original catalog identifier.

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

The run writes aligned `item_ids`, four-column `uint8` codes and tokenizer weights to `artifacts/rqvae.npz`. Before collision resolution, the tokenizer produced 28,659 distinct tuples for 30,000 tracks. A total of 2,273 tracks share their tuple with at least one other track. Active entries by level were 128, 126, 123 and 127. Mean squared reconstruction error per input coordinate on the checkpoint-selection split was 0.001592.

![Number of tracks assigned to each token, sorted within each codebook](docs/figures/rqvae-token-use.png)

### Raw RQ-VAE semantic ID distribution

![Distinct prefixes after each byte: 128, 8,184, 24,778 and 28,659](docs/figures/semantic-id-prefixes.png)

The first three bytes distinguish 24,778 groups of tracks. The fourth byte separates these into 28,659 groups across the 30,000-track catalog.

![Number of full IDs for each observed group size, from one to 27 tracks per ID](docs/figures/semantic-id-multiplicity.png)

Each point counts full IDs shared by a given number of tracks. Of the 28,659 IDs, 27,727 belong to a single track. The remaining 932 are shared by 2,273 tracks (7.58% of the catalog). The largest group contains 27 tracks.

With Matplotlib installed, run `python scripts/plot_rqvae.py` after preparation and tokenizer training to reproduce the tokenizer and catalog figures.

### FLASH SimHash tokenizer

FLASH Stage I builds each token from the signs of independent Gaussian projections of a fixed item embedding. FourTheRecord uses the prepared Yambda audio embeddings in place of the paper's LLM text embeddings. Each of four positions has seven hyperplanes. A strictly positive projection sets a bit, with the first plane supplying the least significant bit. The artifact stores zero-based tokens (0–127) for compatibility with the other tokenizers. The paper numbers them from one. Parallel decoding and semantic alignment belong to the subsequent recommendation stage. [Liu et al., §2.1, Eq. (1)](https://arxiv.org/html/2610.07402v1#S2.SS1)

```sh
python -m fourtherecord.simhash
```

The command writes `artifacts/simhash.npz` with catalog-ordered `item_ids`, four-column `uint8` codes, the hyperplanes and the seed (default 101). To obtain raw codes for new tracks, pass their embeddings and the saved hyperplanes to `fourtherecord.simhash.encode`. On the prepared 30,000-track catalog, SimHash initially produced 24,003 distinct tuples. A total of 9,250 tracks shared a tuple with at least one other track.

### Catalog collision resolution

All three tokenizer commands export the model input in `codes` and the original tokenizer output in `raw_codes`, aligned with `item_ids`. Use `codes` for both history lookup and target scoring. For the permutation control, permute the resolved rows once across tracks. Counting both arrays is appropriate for the diagnostic archive; only the resolved lookup is needed for serving a fixed catalog.

The exporter reserves every observed tuple for the track with the lowest item ID in its group. It then processes the remaining tracks in ascending item ID order. At each position it keeps the original token whenever that prefix still has a free completion. Otherwise it chooses the closest token with space below it, breaking distance ties by token index. SimHash uses bit Hamming distance; the residual methods use squared Euclidean distance between centers in the same codebook. For SimHash, position order is a deterministic allocation convention. Occupancy counts let the search skip full prefixes. A catalog larger than the four-token space fails before the artifact is replaced.

| Tokenizer | Raw distinct tuples | Tracks reassigned | Final distinct tuples |
| --- | ---: | ---: | ---: |
| RQ-VAE | 28,659 | 1,341 | 30,000 |
| SimHash (seed 101) | 24,003 | 5,997 | 30,000 |
| Residual k-means | 27,558 | 2,442 | 30,000 |

Only the fourth token changed in these runs. Each track lookup still occupies four bytes. The assignment is deterministic for the fixed catalog; rebuilding with additional tracks can change a previous assignment. Keep the exported mapping with its ranking model. For older archives without `raw_codes`, the existing `codes` are the original tokenizer output.

![Distinct one- to four-byte prefixes before and after resolution for all three tokenizers](docs/figures/collision-prefixes.png)

The first three prefix counts coincide before and after resolution for every tokenizer on this catalog. At four bytes, all three reach 30,000 distinct IDs.

![Share of tracks in full-ID groups of size one, two, three to four, and five or more, before and after resolution](docs/figures/collision-group-sizes.png)

Each bar counts tracks as a percentage of the catalog. Before resolution, 30.83% of SimHash tracks and 7.58% of RQ-VAE tracks shared a full ID. After resolution, every track is in the single-track group. The raw RQ-VAE multiplicity plot above counts distinct IDs at each group size.

To reproduce both comparisons, run `python scripts/plot_collisions.py` with Matplotlib installed after exporting all three tokenizers on the same prepared catalog.

### Shared vectors and track scores

Li et al. describe how to combine a separate token embedding from each level. FourTheRecord uses their sum with a scale factor of $1/\sqrt{M}$. The score follows from the linearity of the dot product.

$$
v_i=\frac{1}{\sqrt{M}}\sum_{m=1}^{M}E_m[c_{i,m}],\qquad h^\top v_i=\frac{1}{\sqrt{M}}\sum_{m=1}^{M}h^\top E_m[c_{i,m}]
$$

[Li et al., *Tokens are All You Need*, §3.3.1, Eq. (3)](https://arxiv.org/html/2607.24865v2#S3.SS3.SSS1)

The table $E_m$ contains vectors learned from listening histories. The vector $h$ represents the current history. Tracks with the same index at level $m$ share a row of $E_m$. Tracks with identical full codes receive the same score for a given history.

## Work to date

The data preparation code selects all Yambda-50M users who listened during the 120-day training period. It counts a play when the listener completed at least half the track. The catalog contains up to 30,000 tracks with valid audio vectors, selected by training frequency. Validation and test each cover the next 14 days after a 30-minute gap.

Synthetic tests cover temporal splits, code assignment, full-catalog scoring and checkpoint reloads.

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

## Next-track ranking experiment

All variants use a single-layer 32-dimensional GRU. A query contains up to 32 earlier catalog tracks from the same listener. Validation and test histories grow as events arrive. A deterministic hash selects up to 128 training targets and 20 targets per evaluation period per listener. The fixed catalog yields 936,572 training targets, 131,879 validation targets and 136,817 test targets.

Dense32 learns one vector per track. Each semantic variant sums four position-specific token embeddings and divides by two. Input and output weights are tied. Each batch uses the same sampled candidates and example order across variants. Validation macro HitRate@20 selects the checkpoint over up to five epochs. Evaluation ranks all 30,000 tracks, permits repeats, breaks exact score ties by ascending track ID and gives each evaluated listener equal weight.

After data preparation and export of all three tokenizers, run:

```sh
python3 -m pip install -r requirements-rqvae.txt
python3 -m fourtherecord.queries
python3 -m fourtherecord.ranking --output artifacts/ranking/dense32 --test
sh scripts/compare_rankers.sh
python3 scripts/report_rankers.py --split validation
python3 scripts/report_rankers.py --split test
```

The comparison trains each tokenizer with resolved codes, raw codes and a fixed permutation of the resolved rows. Training uses seed 17 and the permutation uses seed 103. Each run exports a serving package (`model.pt`), its measured file size, an epoch log and per-listener hit counts. Package size includes the GRU, the embedding weights, catalog identifiers and any code lookup used during ranking. The report computes paired 95% bootstrap intervals over listeners for this training seed.

To retrieve 20 original track IDs from an exported package, run `python3 -m fourtherecord.recommend artifacts/ranking/dense32/model.pt ITEM_ID [ITEM_ID ...]` with the listener’s history in chronological order.

### Dense32 baseline

With seed 17, validation HitRate@20 peaked at **13.376%** in epoch five. The selected checkpoint achieved **12.519%** on 136,817 test targets from 8,089 listeners. The loadable serving package occupied **3,988,029 bytes**. At the project's thresholds, a semantic model needs a package of at most 997,007 bytes and a loss of at most 0.5 percentage points against Dense32. [Epoch log and measured results](docs/results/dense32.json)

### Resolved semantic IDs

| Representation | Validation HitRate@20 | Test HitRate@20 | Test HR@10 | Test NDCG@10 | Package bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense32 | 13.376% | 12.519% | 8.609% | 0.04847 | 3,988,029 |
| RQ-VAE | 7.277% | 7.059% | 4.842% | 0.02815 | 333,815 |
| Residual k-means | 7.034% | 6.800% | 4.546% | 0.02630 | 333,815 |
| SimHash | 5.991% | 5.691% | 4.106% | 0.02434 | 333,815 |

Each resolved-code model achieved 11.95× compression. RQ-VAE had the highest test HitRate@20 among them, 5.459 percentage points below Dense32 in this single-seed run. The project allows a loss of 0.5 points.

### Effect of resolving collisions

| Tokenizer | Raw test HitRate@20 | Resolved minus raw (percentage points) | Paired 95% interval |
| --- | ---: | ---: | ---: |
| RQ-VAE | 6.887% | +0.172 | [+0.029, +0.311] |
| Residual k-means | 6.913% | -0.113 | [-0.265, +0.041] |
| SimHash | 5.704% | -0.013 | [-0.165, +0.142] |

### Audio assignment and the shuffled control

Keeping the audio assignment improved test HitRate@20 over shuffled resolved codes for all three tokenizers. The gains were 2.654 percentage points for RQ-VAE, 2.711 for residual k-means and 1.938 for SimHash. Each paired listener interval excluded zero. These intervals describe listener variation at training seed 17. The K=256 follow-up below repeats the comparison across three training seeds.

![Validation and test HitRate@20 for raw, resolved and shuffled track codes against Dense32](docs/figures/ranking-accuracy.png)

The dashed line shows Dense32. The shaded band spans the permitted 0.5-point loss. Reproduce the figure from the committed run logs with `python3 scripts/plot_ranking.py`. [Full comparison and paired intervals](docs/results/ranking.md) · [Run environment and input checksums](docs/results/run-environment.json)

### Dense8 and the codebook-size study

On the same seed-17 validation queries, Dense8 reached **6.195% HitRate@20** with a **1,084,477-byte** package (3.68× compression). Dense32 reached 13.376% at 3,988,029 bytes. The resolved K=128 RQ-VAE model reached 7.277% at 333,815 bytes. [Dense8 epoch log](docs/results/dense8-validation.json) · [Study protocol and reproduction commands](docs/codebook-study.md)

| RQ-VAE K | Validation HitRate@20 | Package bytes | Compression vs Dense32 |
| ---: | ---: | ---: | ---: |
| 64 | 6.366% | 301,047 | 13.25× |
| 128 | 7.277% | 333,815 | 11.95× |
| 256 | 8.377% | 399,351 | 9.99× |

K=256 had the highest validation HitRate@20 among the models reaching 4× compression. All three exceeded the allowed validation loss. The three-seed comparison uses the frozen K=256 tokenizer. [Validation selection and input checksums](docs/results/codebook-selection.json)

### Three-seed test results

Each of the twelve frozen checkpoints ranked 30,000 tracks for 136,817 targets from 8,089 listeners. HR@10 counts a hit when the next track ranks in the top ten. With one relevant track, NDCG@10 is 1/log₂(1 + r) at ranks r ≤ 10 and zero otherwise. The table shows listener-averaged test metrics. Each seed has equal weight in the mean.

| Model | HR@20 (17) | HR@20 (29) | HR@20 (43) | Mean HR@20 | Mean HR@10 | Mean NDCG@10 | Serving bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense32 | 12.519% | 12.144% | 12.403% | 12.355% | 8.521% | 0.04773 | 3,988,029 |
| Dense8 | 5.807% | 5.780% | 5.695% | 5.761% | 3.507% | 0.01773 | 1,084,477 |
| RQ-VAE K=256 | 8.168% | 7.871% | 8.072% | 8.037% | 5.600% | 0.03303 | 399,351 |
| Shuffled K=256 | 5.432% | 5.383% | 5.416% | 5.411% | 4.399% | 0.03030 | 399,351 |
| Dense32 + recency bonus | 19.677% | 19.571% | 19.572% | 19.607% | 13.971% | 0.08162 | 3,988,029 |
| RQ-VAE K=256 + recency bonus | 18.909% | 18.889% | 18.885% | 18.894% | 13.608% | 0.08034 | 399,351 |

The K=256 package achieved 9.99× compression relative to Dense32. Without the bonus, mean test accuracy fell by 4.319 percentage points (paired 95% interval for RQ-VAE minus Dense32: −4.518 to −4.115). The entire interval exceeds the allowed loss of 0.5 points. RQ-VAE gained 2.626 points over its shuffled control (2.443 to 2.812) and 2.276 points over Dense8 (2.028 to 2.542).

![Validation size and accuracy for five candidates, alongside test HitRate@20 by training seed](docs/figures/codebook-study.png)

The dotted lines mark the maximum package size and minimum validation accuracy allowed by the study targets. Reproduce the figure with `python3 scripts/plot_codebook_study.py`. [Per-seed results, paired intervals and checkpoint checksums](docs/results/codebook-test.json)

### Last-play recency bonus

This experiment measures how many recent repeats a score bonus can recover in the top 20 and how many hits it costs on other tracks. A track receives λ × 2^(−d/8) added to its score, where d counts catalog plays since its last occurrence in the 32-play history. The latest track has d=0. Tracks outside the history get zero bonus.

Each model uses one strength selected by mean validation HR@20 across three seeds from the same grid (0, 0.5, 1, 2, 4, 8, 16, 32, 64). Validation selected 16 for Dense32 and 32 for RQ-VAE. The bonus rows in the main table use the same checkpoints and 136,817 test targets as their baselines. Package sizes refer to the model files. Set the strength with `--recency-strength`. Recency alone reached 18.505% HR@20 on these same targets.

Change in mean test HR@20, in percentage points. The two contributions use the same denominator and sum to the total before rounding.

| Model | Track in history | Track outside history | Total |
| --- | ---: | ---: | ---: |
| Dense32 | +10.960 | -3.709 | +7.252 |
| RQ-VAE K=256 | +13.574 | -2.716 | +10.858 |

The bonus reduced the HR@20 gap between the models from 4.319 to 0.712 percentage points. The permitted loss is 0.5 points.

Reproduce the experiment — `python3 -m scripts.recency_bonus`. [Per-seed results and validation sweep](docs/results/recency-bonus.json)

### Full-stream and historical evaluation

On the latest test window, Dense32 reached 12.518% HR@20 across all eligible catalog targets and 8.149% across all 1,536,609 cleaned plays. RQ-VAE K=256 reached 8.171% and 5.269%, respectively (seed 17). The full-stream metric counts a miss when the target falls outside the catalog or the listener has no earlier catalog play. The comparison also separates organic and recommendation-driven plays and repeats training on earlier windows. [Temporal comparison and reproduction](docs/temporal-comparison.md)

## CPU inference latency and memory

One request returns 20 track IDs from the full 30,000-track catalog. The timer covers the public `recommend` call, including ID lookup, the GRU, scoring, sorting and output. We used the seed-17 packages, one CPU thread, batch size one and the default score without a recency bonus. The host was an Apple M1 running macOS 27.0.1 with PyTorch 2.14.0.

| Model | p50 (ms) | p95 (ms) | Peak RSS (MiB) | Peak increase (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Dense32 | 2.44 | 2.56 | 242.24 | 12.87 |
| Dense8 | 2.40 | 2.50 | 235.93 | 6.52 |
| RQ-VAE K=256 | 2.56 | 2.72 | 235.38 | 6.00 |

Each model ran in six fresh processes. All six model orders were used. Each process used the same 24 warm-up histories and 200 measured histories drawn from held-out targets. Of the 200 histories, 197 contained 32 tracks. The table gives the median of the six process results for each metric. The p95 is the 95th percentile of warm request times within a process. Peak RSS is the process high-water mark through package loading and inference. The increase is measured from that process's peak after imports and input preparation.

On this workload, RQ-VAE used less peak memory than Dense32 and had a higher median latency. The 9.99× reduction in package size produced a much smaller reduction in total process memory. The measurements cover sequential requests to an already loaded model. Concurrent service traffic and start-up latency require separate measurements.

Run `python3 -m scripts.benchmark_inference` from the repository root with the original packages and query archive. [Per-process measurements and environment](docs/results/inference-metrics.json)
