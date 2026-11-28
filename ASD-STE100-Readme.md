# Recommendo

This study is in progress. Future versions of this repository will include the model comparisons.

## Purpose

A model can store one vector for each track. When the catalog grows, this table needs more memory. This study examines a different method. Tracks with similar audio can use some of the same model parameters.

The size target is one quarter of the baseline package size or less. The maximum permitted decrease in HitRate@20 is 0.5 percentage points.

## Study design and algorithm

The study will compare three models. All three models will use the same catalog and the same listening histories.

1. The baseline model uses a separate vector with 32 components for each track.
2. The second model uses a code from the audio vector of each track.
3. The third model uses the same codes after one random change in their assignment to tracks.

The algorithm calculates 128 cluster centers from the normalized audio vectors. For each vector, it finds the nearest center. It records the index of that center as one byte. It subtracts the center from the vector. The difference becomes the input for the next level. The four levels give each track a four-byte code.

## Work to date

The software selects up to 1,000 users from the Yambda training period. This period is 120 days. A play counts if the listener completed at least half the track. The software selects up to 30,000 tracks with valid audio vectors by their frequency in this period.

The validation period and the test period are 14 days each. A gap of 30 minutes separates adjacent periods. Tests with synthetic data covered the time periods and the track codes.

## Results

The study has no model comparison results yet. The study will measure the size of each inference package. It will also measure how often the next track is in the first 20 recommendations. Each user will have the same weight in this measurement.

## Conclusion

The model comparisons are necessary to determine if the audio codes meet both targets.
