# Full-catalog ranking results

All ten models used training seed 17. Intervals use 2,000 paired listener bootstrap samples. Differences are percentage points. The semantic_ids rows use residual k-means.

## Validation

| Variant | Validation HR@20 | Δ vs Dense32 (pp, 95% CI) | Package bytes | Compression |
| --- | ---: | ---: | ---: | ---: |
| Dense32 | 13.3762% | — | 3,988,029 | 1.00× |
| rqvae_codes | 7.2766% | -6.100 [-6.363, -5.832] | 333,815 | 11.95× |
| rqvae_raw_codes | 7.2705% | -6.106 [-6.370, -5.825] | 333,815 | 11.95× |
| rqvae_shuffled | 4.6412% | -8.735 [-9.038, -8.433] | 333,815 | 11.95× |
| simhash_codes | 5.9912% | -7.385 [-7.669, -7.078] | 333,815 | 11.95× |
| simhash_raw_codes | 5.7640% | -7.612 [-7.904, -7.311] | 333,815 | 11.95× |
| simhash_shuffled | 4.1774% | -9.199 [-9.499, -8.884] | 333,815 | 11.95× |
| semantic_ids_codes | 7.0339% | -6.342 [-6.618, -6.059] | 333,815 | 11.95× |
| semantic_ids_raw_codes | 7.0982% | -6.278 [-6.562, -5.981] | 333,815 | 11.95× |
| semantic_ids_shuffled | 4.4044% | -8.972 [-9.273, -8.673] | 333,815 | 11.95× |

| Tokenizer | Resolved versus | Difference (pp) | Paired 95% CI (pp) |
| --- | --- | ---: | ---: |
| rqvae | raw_codes | +0.006 | [-0.129, +0.139] |
| rqvae | shuffled | +2.635 | [+2.402, +2.857] |
| simhash | raw_codes | +0.227 | [+0.090, +0.369] |
| simhash | shuffled | +1.814 | [+1.601, +2.029] |
| semantic_ids | raw_codes | -0.064 | [-0.205, +0.068] |
| semantic_ids | shuffled | +2.629 | [+2.406, +2.846] |

## Test

| Variant | Test HR@20 | Δ vs Dense32 (pp, 95% CI) | Package bytes | Compression |
| --- | ---: | ---: | ---: | ---: |
| Dense32 | 12.5186% | — | 3,988,029 | 1.00× |
| rqvae_codes | 7.0591% | -5.459 [-5.730, -5.175] | 333,815 | 11.95× |
| rqvae_raw_codes | 6.8868% | -5.632 [-5.896, -5.364] | 333,815 | 11.95× |
| rqvae_shuffled | 4.4052% | -8.113 [-8.397, -7.817] | 333,815 | 11.95× |
| simhash_codes | 5.6905% | -6.828 [-7.105, -6.539] | 333,815 | 11.95× |
| simhash_raw_codes | 5.7035% | -6.815 [-7.090, -6.519] | 333,815 | 11.95× |
| simhash_shuffled | 3.7522% | -8.766 [-9.058, -8.469] | 333,815 | 11.95× |
| semantic_ids_codes | 6.8005% | -5.718 [-5.996, -5.435] | 333,815 | 11.95× |
| semantic_ids_raw_codes | 6.9131% | -5.605 [-5.884, -5.307] | 333,815 | 11.95× |
| semantic_ids_shuffled | 4.0895% | -8.429 [-8.710, -8.129] | 333,815 | 11.95× |

| Tokenizer | Resolved versus | Difference (pp) | Paired 95% CI (pp) |
| --- | --- | ---: | ---: |
| rqvae | raw_codes | +0.172 | [+0.029, +0.311] |
| rqvae | shuffled | +2.654 | [+2.444, +2.859] |
| simhash | raw_codes | -0.013 | [-0.165, +0.142] |
| simhash | shuffled | +1.938 | [+1.727, +2.155] |
| semantic_ids | raw_codes | -0.113 | [-0.265, +0.041] |
| semantic_ids | shuffled | +2.711 | [+2.503, +2.930] |
