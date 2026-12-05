# FourTheRecord (in progress)

The RQ-VAE package with K=256 was 9.99 times smaller than Dense32. Across three training seeds, mean test HitRate@20 fell from 12.355% to 8.037%. The loss of 4.319 percentage points exceeds the limit of 0.5. The catalog covers 63.96% of qualifying test plays.

## Purpose

A model can store one vector for each track. When the catalog grows, this table needs more memory. This study examines a different method. Tracks with similar audio can use some of the same model parameters.

The size target is one quarter of the baseline package size or less. The maximum permitted decrease in HitRate@20 is 0.5 percentage points.

## Study design and algorithm

The first comparison uses three model designs. All models use the same catalog and the same listening histories.

1. The baseline model uses a separate vector with 32 components for each track.
2. The second model uses a code from the audio vector of each track.
3. The third model uses the same codes after one random change in their assignment to tracks.

## Semantic ID theory

### Code capacity

A semantic ID is an ordered sequence of indices. Track $i$ has one index at each of $M$ levels. Each level has $K$ choices. The set of possible codes is $\mathcal{S}$.

$$
S_i=(c_{i,1},\ldots,c_{i,M}),\qquad c_{i,m}\in\{0,\ldots,K-1\},\qquad |\mathcal{S}|=K^M
$$

[Mei et al., *Semantic IDs for Music Recommendation*, §2.1](https://arxiv.org/html/2507.18800v1#S2.SS1)

The initial comparison uses four levels and 128 choices per level. This gives 268,435,456 possible codes. Two tracks can still receive the same code. Each track keeps its original catalog identifier.

### Residual quantization

Rajput et al. apply residual quantization to the output of a learned encoder. FourTheRecord starts with the normalized audio vector $x_i$. At level $m$, the algorithm compares the current residual with each cluster center $q_{m,j}$. The nearest center supplies the next index.

```math
\begin{aligned}
r_{i,0} &= x_i, \\
c_{i,m} &= \underset{j\in\{0,\ldots,K-1\}}{\arg\min}\;\lVert r_{i,m-1}-q_{m,j}\rVert_2^2, \\
r_{i,m} &= r_{i,m-1}-q_{m,c_{i,m}}.
\end{aligned}
```

[Rajput et al., *Recommender Systems with Generative Retrieval*, §3.1, Fig. 3](https://arxiv.org/pdf/2305.05065v3#page=4)

Subtracting the selected center leaves the part of the vector that the next level must approximate. FourTheRecord fits the centers with mini-batch k-means at each level.

### Shared vectors and track scores

Li et al. describe how to combine a separate token embedding from each level. FourTheRecord uses their sum with a scale factor of $1/\sqrt{M}$. The score follows from the linearity of the dot product.

$$
v_i=\frac{1}{\sqrt{M}}\sum_{m=1}^{M}E_m[c_{i,m}],\qquad h^\top v_i=\frac{1}{\sqrt{M}}\sum_{m=1}^{M}h^\top E_m[c_{i,m}]
$$

[Li et al., *Tokens are All You Need*, §3.3.1, Eq. (3)](https://arxiv.org/html/2607.24865v2#S3.SS3.SSS1)

The table $E_m$ contains vectors learned from listening histories. The vector $h$ represents the current history. Tracks with the same index at level $m$ share a row of $E_m$. Tracks with identical full codes receive the same score for a given history.

## Work to date

The software selects all Yambda-50M users active during the training period. This period is 120 days. A play counts if the listener completed at least half the track. The software selects up to 30,000 tracks with valid audio vectors by their frequency in this period.

The validation period and the test period are 14 days each. A gap of 30 minutes separates adjacent periods. Tests with synthetic data covered the time periods and the track codes.

The training window contains 8,794 listeners. The top 10% of tracks account for 80.1% of the 10,612,435 qualifying training plays. Before the audio check, the top 30,000 training tracks cover 68.9% of validation plays and 65.0% of test plays.

The final catalog retains 7,806,134 training plays, 1,021,646 validation plays and 982,778 test plays. Together they account for 21.11% of the 46,467,212 listening events in Yambda-50M.

## Audio tokenizer

The RQ-VAE ran on a CPU. It assigned 28,659 distinct four-byte codes to 30,000 tracks. A total of 2,273 tracks share a full code with another track. The four levels used 128, 126, 123 and 127 tokens. The mean squared reconstruction error was 0.001592 on the 3,000 tracks used to select the model weights. The test catalog retained 63.96% of plays and 96.79% of active listeners.

![Token use at each level](docs/figures/rqvae-token-use.png)

![Play and listener coverage by period](docs/figures/audio-catalog-coverage.png)

## Comparison results

The first test used training seed 17 and K=128. After collision resolution, test HitRate@20 was 7.059% for RQ-VAE, 6.800% for residual k-means and 5.691% for SimHash. Each package used 333,815 bytes. On validation, RQ-VAE reached 6.366% with K=64, 7.277% with K=128 and 8.377% with K=256. The study selected K=256 for the final test. [Raw, resolved and shuffled codes](docs/results/ranking.md) · [Selection results](docs/results/codebook-selection.json)

Each model ranked 30,000 tracks for 136,817 test targets from 8,089 listeners. HitRate@20 measures how often the next track appears in the first 20 recommendations. HR@10 counts a hit when the next track ranks in the top ten. With one relevant track, NDCG@10 is 1/log₂(1 + r) at ranks r ≤ 10 and zero otherwise. Each listener has equal weight. The mean gives each training seed equal weight.

| Model | HR@20 (17) | HR@20 (29) | HR@20 (43) | Mean HR@20 | Mean HR@10 | Mean NDCG@10 | Package size in bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense32 | 12.519% | 12.144% | 12.403% | 12.355% | 8.521% | 0.04773 | 3,988,029 |
| Dense8 | 5.807% | 5.780% | 5.695% | 5.761% | 3.507% | 0.01773 | 1,084,477 |
| RQ-VAE K=256 | 8.168% | 7.871% | 8.072% | 8.037% | 5.600% | 0.03303 | 399,351 |
| Shuffled K=256 | 5.432% | 5.383% | 5.416% | 5.411% | 4.399% | 0.03030 | 399,351 |
| Dense32 + recency bonus | 19.677% | 19.571% | 19.572% | 19.607% | 13.971% | 0.08162 | 3,988,029 |
| RQ-VAE K=256 + recency bonus | 18.909% | 18.889% | 18.885% | 18.894% | 13.608% | 0.08034 | 399,351 |

Without the bonus, RQ-VAE gained 2.626 percentage points over shuffled codes (paired 95% interval, 2.443 to 2.812). Its loss against Dense32 was 4.319 points (4.115 to 4.518). The intervals measure variation across listeners for this catalog, these periods and these three training seeds. [Study protocol](docs/codebook-study.md) · [Full report](docs/results/codebook-test.json)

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

### Full-stream and historical tests

The latest test contains 1,536,609 cleaned plays. Dense32 reached 12.518% HR@20 on all eligible catalog targets and 8.149% on all cleaned plays. RQ-VAE K=256 reached 8.171% and 5.269% with the same training seed (17). A target outside the catalog counts as a miss. A target with no earlier catalog history also counts as a miss. The study also tests earlier periods and reports results by play source. [Results and procedure](docs/temporal-comparison.md)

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
