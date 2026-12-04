#!/bin/sh
# Train and evaluate each historical window independently on its own catalog.
set -eu
if [ "$#" -eq 0 ]; then set -- 112 56; fi
for offset do
    case "$offset" in 56|112) ;; *) echo "Expected offset 56 or 112" >&2; exit 2 ;; esac
    fold="artifacts/temporal/$offset"
    if [ ! -d "$fold/prepared" ]; then
        python3 -m fourtherecord.prepare --offset-days "$offset" --output "$fold/prepared"
    fi
    if [ ! -f "$fold/queries.npz" ]; then
        python3 -m fourtherecord.queries --prepared "$fold/prepared" --output "$fold/queries.npz"
    fi
    if [ ! -f "$fold/rqvae_k256.npz" ]; then
        python3 -m fourtherecord.rqvae --prepared "$fold/prepared" --output "$fold/rqvae_k256.npz" --k 256
    fi
    if [ ! -f "$fold/dense32/results.json" ]; then
        python3 -m fourtherecord.ranking --queries "$fold/queries.npz" --output "$fold/dense32" --test
    fi
    if [ ! -f "$fold/rqvae_k256/results.json" ]; then
        python3 -m fourtherecord.ranking --queries "$fold/queries.npz" --tokenizer "$fold/rqvae_k256.npz" --k 256 --output "$fold/rqvae_k256" --test
    fi
    python3 -m fourtherecord.full_stream --prepared "$fold/prepared" \
        --package "$fold/dense32/model.pt" --package "$fold/rqvae_k256/model.pt" > "$fold/test.json.tmp"
    mv "$fold/test.json.tmp" "$fold/test.json"
done
