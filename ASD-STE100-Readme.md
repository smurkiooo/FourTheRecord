# FourTheRecord (in progress)

This study is in progress. Future versions of this repository will include the model comparisons.

## Purpose

A model can store one vector for each track. When the catalog grows, this table needs more memory. This study examines a different method. Tracks with similar audio can use some of the same model parameters.

The size target is one quarter of the baseline package size or less. The maximum permitted decrease in HitRate@20 is 0.5 percentage points.

## Study design and algorithm

The study will compare three models. All three models will use the same catalog and the same listening histories.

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

FourTheRecord uses four levels and 128 choices per level. This gives 268,435,456 possible codes. Two tracks can still receive the same code. Each track keeps its original catalog identifier.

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

Li et al. describe how to combine a separate token embedding from each level. FourTheRecord plans to use their sum with a scale factor of $1/\sqrt{M}$. The planned score follows from the linearity of the dot product.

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

## Results

The study has no model comparison results yet. The study will measure the size of each inference package. It will also measure how often the next track is in the first 20 recommendations. Each user will have the same weight in this measurement.

## Conclusion

The model comparisons are necessary to determine if the audio codes meet both targets.
