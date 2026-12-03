#!/bin/sh
# Train on the same queries and seed as Dense32. Each completed run is atomic.
set -eu
if [ "$#" -eq 0 ]; then
    set -- rqvae simhash semantic_ids
fi
for name in "$@"; do
    case "$name" in
        rqvae|simhash|semantic_ids) ;;
        *) echo "Unknown tokenizer: $name" >&2; exit 1 ;;
    esac
    for variant in codes raw_codes shuffled; do
        output="artifacts/ranking/${name}_${variant}"
        if [ -f "$output/results.json" ]; then
            continue
        fi
        if [ "$variant" = shuffled ]; then
            python3 -m fourtherecord.ranking --tokenizer "artifacts/$name.npz" --shuffle --test --output "$output"
        else
            python3 -m fourtherecord.ranking --tokenizer "artifacts/$name.npz" --code-key "$variant" --test --output "$output"
        fi
    done
done
