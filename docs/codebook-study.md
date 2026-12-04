# Dense8 and RQ-VAE codebook study

Use the prepared catalog, query file and seed-17 ranking runs described in the main README. Dense8 has an eight-dimensional item table and an eight-dimensional GRU. Each RQ-VAE variant has four tokens, a 32-dimensional ranking GRU and four independent embedding tables with K entries each. The residual tokenizers share the training split, tokenizer seed and epoch budget.

## Validation sweep

The Dense32 and K=128 pilots already provide the seed-17 validation checkpoints. Train the remaining three models with the same example order and sampled candidates.

```sh
python3 -m fourtherecord.ranking --width 8 --output artifacts/ranking/dense8
for k in 64 256; do
    python3 -m fourtherecord.rqvae --k "$k" --output "artifacts/rqvae_k${k}.npz"
    python3 -m fourtherecord.ranking --k "$k" --tokenizer "artifacts/rqvae_k${k}.npz" --output "artifacts/ranking/rqvae_k${k}"
done
python3 -m scripts.codebook_study select > artifacts/codebook-selection.json
```

Among models achieving 4× compression and at most 0.5 percentage points of validation loss against Dense32, select the smallest package. If none qualify, choose the highest validation HitRate@20 among models with 4× compression. If none reach 4×, consider all three. Break ties in accuracy by size, then by K. The selection records validation metrics, serving-package sizes and checksums for the checkpoints, queries and chosen tokenizer.

## Three-seed test

Freeze K, reuse the seed-17 checkpoints where available and train the outstanding runs for seeds 17, 29 and 43. All shuffled runs use the same row permutation (seed 103). Every run selects its checkpoint by validation. Finish all twelve packages before the joint test evaluation.

```sh
for model in dense32 dense8 semantic shuffled; do
    python3 -m scripts.codebook_study train --model "$model" --selection artifacts/codebook-selection.json
done
python3 -m scripts.codebook_study test --selection artifacts/codebook-selection.json > artifacts/codebook-test.json
```

The test report measures HitRate@20, HitRate@10 and NDCG@10 from the one-based rank of the next track. Each metric gives equal weight to listeners, then to training seeds. For each HitRate@20 comparison, average the three paired differences for each listener and bootstrap the resulting listener differences with 2,000 replicates (seed 109). Intervals describe listener variation conditional on this catalog, these windows and these three training seeds. The seed-17 Dense32 and K=128 test results were already public when this follow-up began.
