# Full-stream next-track evaluation

The study compares Dense32 and RQ-VAE K=256 with training seed 17 on three 14-day test windows. The test windows end 112, 56 and 0 days before the end of the dataset. Each has its own preceding 120-day training window, 14-day validation window and two 30-minute gaps. Each cohort contains the listeners active during that window's training period. Training frequencies and audio availability determine its 30,000-track catalog. Each historical run fits its tokenizer and both rankers on its own inputs. Ranker checkpoint selection uses the original sampled validation HR@20. The zero-offset comparison uses the published seed-17 checkpoints.

## Results

All columns except catalog HR@20 use every cleaned test play. The source columns use the corresponding subset of the full stream. Each row represents one test period and one model.

| Days earlier | Model | Catalog HR@20 | Full HR@20 | Full HR@10 | Full NDCG@10 | Organic HR@20 | Recommendation-driven HR@20 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 112 | recency | 17.843% | 11.908% | 8.341% | 0.04767 | 18.161% | 2.324% |
| 112 | dense32 | 11.358% | 7.788% | 5.239% | 0.02886 | 10.452% | 3.855% |
| 112 | rqvae_k256 | 7.413% | 5.093% | 3.525% | 0.02042 | 6.999% | 2.188% |
| 56 | recency | 19.113% | 12.476% | 8.746% | 0.05105 | 18.308% | 2.399% |
| 56 | dense32 | 11.931% | 7.995% | 5.261% | 0.02883 | 10.583% | 3.695% |
| 56 | rqvae_k256 | 7.973% | 5.305% | 3.675% | 0.02108 | 7.179% | 2.119% |
| 0 | recency | 18.466% | 11.873% | 8.506% | 0.05012 | 17.677% | 2.247% |
| 0 | dense32 | 12.518% | 8.149% | 5.558% | 0.03114 | 10.579% | 3.885% |
| 0 | rqvae_k256 | 8.171% | 5.269% | 3.699% | 0.02177 | 6.981% | 2.231% |

In each period Dense32 occupied 3,988,029 bytes and RQ-VAE occupied 399,351 bytes (9.99× compression). The full-stream HR@20 loss for RQ-VAE ranged from 2.69 to 2.88 percentage points. Recency had the highest full-stream and organic HR@20 in all three periods. Dense32 had the highest HR@20 on recommendation-driven plays.

The full report includes counts, listener-averaged catalog coverage, all three metrics by source and model package checksums. [Results JSON](results/temporal-comparison.json)

## Denominators and history

* **Full stream** includes every cleaned qualifying test play by the cohort, including a listener's first play. A target outside the catalog or without earlier catalog history scores zero. The report gives event counts and catalog coverage. Macro coverage is the mean of the per-listener fractions of targets in the catalog.
* **Catalog** includes every test target in the catalog with at least one earlier catalog play. This exhaustive evaluation includes more queries than the original 20-per-listener sampled test.
* Each model gets up to 32 earlier catalog plays from the same listener. History grows through validation and test. Recency ranks distinct tracks from this same history in reverse chronological order. Each listener has equal weight within a period and source category. HR@20, HR@10 and NDCG@10 use the same definitions as the original test.
* A play qualifies at 50% completion. Identical positive tracks at the same listener timestamp collapse into one event. If the rows for that event disagree on source, the target enters the mixed category. A timestamp with multiple distinct positive tracks is discarded. Organic, recommendation-driven and mixed results describe the source of the target. An empty category has a null metric.
* The periods share some training history and listeners. They describe sensitivity to the evaluation period. The source categories describe observed plays under the historical recommendation system.

## Reproduction

From the repository root, with the pinned raw files and the original seed-17 packages, run:

```sh
python3 -m fourtherecord.prepare --output artifacts/temporal/0/prepared
python3 -m fourtherecord.full_stream --prepared artifacts/temporal/0/prepared \
    --package artifacts/ranking/dense32/model.pt \
    --package artifacts/ranking/rqvae_k256/model.pt > artifacts/temporal/0/test.json
sh scripts/temporal_comparison.sh
```

Preparation writes catalog-filtered train, validation and test files plus the full cleaned validation and test files. The historical comparison writes its queries, tokenizer, packages and test report under each offset in `artifacts/temporal/`. To evaluate validation instead, pass `--split validation` to `fourtherecord.full_stream`. With no model packages, that command evaluates recency alone.
