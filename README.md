# Recommendo

[Русская версия](ReadmeRUSSIAN.md) · [Simplified Technical English](ASD-STE100-Readme.md)

This study is in progress. The repository currently contains the code for preparing listening histories and assigning track codes. Model comparisons will follow.

## Motivation and goals

A recommender that learns a separate vector for every track needs a larger table each time its catalog grows. Recommendo asks whether tracks that sound alike can share some of those parameters. Each track gets a four-byte code derived from its audio. The model can then look up a vector for each part of the code and combine the four vectors.

The target is a fourfold reduction in inference package size with a loss of at most 0.5 percentage points in HitRate@20. Package size includes model weights, track identifiers and any codes used for ranking.

## Study design and algorithm

The planned comparison uses one catalog and the same listening histories for three models. The baseline learns a 32-dimensional vector for each track. The second model uses codes derived from audio. The third uses the same codes reassigned among tracks by a fixed random permutation. The last comparison measures how the original audio assignment performs against that permutation.

To build the codes, residual k-means fits 128 cluster centers to normalized audio vectors. Each track receives the index of its nearest center as the first byte. The algorithm subtracts that center from the vector and repeats the step on the residual. Four rounds produce the complete code. Tracks with identical codes keep separate catalog entries.

## Work to date

The data preparation code selects up to 1,000 Yambda users who listened during the 120-day training period. It counts a play when the listener completed at least half the track. The catalog contains up to 30,000 tracks with valid audio vectors, selected by training frequency. Validation and test each cover the next 14 days after a 30-minute gap.

The split and code assignment have passed tests on synthetic listening histories. Model training and full-catalog ranking are pending.

## Results

Recommendation quality and inference package size have yet to be measured. HitRate@20 will measure how often the next observed track appears among the first 20 recommendations, averaged equally across users.

## Conclusion

Whether the audio codes meet the size and quality targets remains open.
