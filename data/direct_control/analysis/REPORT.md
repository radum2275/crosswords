# Direct-clue control: results

Solvers: DeepSeek-V4.1-Flash, GLM-5.3, Muse-Spark, Nemotron-3-Ultra, Granite-5.0-230B, Ergo, Inkling-2-Small. GLM-5.3 generated the direct clues; it is excluded from pooled estimates.
Direct clues: 3000 rows, 2643 verified by both verifiers, 346 unverified, 11 missing (no valid clue).
Strata (3 labellers): not_hidden=1456, hidden=1394, other=139.
CIs: 95% puzzle-clustered bootstrap (B=2000).

## Pooled accuracy (%), 6 non-generator models

| stratum | set | LEN | P1 | P2 | P3 | R1 | R2 | R3 |
|---|---|---|---|---|---|---|---|---|
| hidden | Direct | 58.0 | 71.6 | 76.7 | 81.5 | 65.3 | 72.1 | 77.8 |
| hidden | Original | 6.5 | 19.7 | 35.1 | 52.1 | 14.5 | 28.8 | 42.1 |
| not_hidden | Direct | 53.0 | 67.5 | 73.6 | 78.8 | 61.1 | 68.9 | 74.4 |
| not_hidden | Original | 12.1 | 30.2 | 44.6 | 59.2 | 22.9 | 36.5 | 48.3 |
| other | Direct | 38.5 | 50.6 | 62.1 | 67.5 | 47.2 | 59.5 | 62.8 |
| other | Original | 5.5 | 12.7 | 28.1 | 36.3 | 11.9 | 25.4 | 31.1 |

## Difference-in-differences (pp), main analysis

| cond | who | gap_hidden | gap_not_hidden | did | lo | hi |
|---|---|---|---|---|---|---|
| LEN | pooled (6 non-generator) | 51.5 | 40.9 | 10.6 | 8.0 | 13.1 |
| LEN | labellers (DeepSeek, Muse) | 59.2 | 46.0 | 13.2 | 9.9 | 16.5 |
| LEN | independent (other 4) | 47.7 | 38.4 | 9.2 | 6.7 | 11.8 |
| P1 | pooled (6 non-generator) | 51.9 | 37.3 | 14.6 | 12.1 | 16.9 |
| P1 | labellers (DeepSeek, Muse) | 55.6 | 39.3 | 16.3 | 13.4 | 19.2 |
| P1 | independent (other 4) | 50.0 | 36.3 | 13.7 | 11.1 | 16.2 |
| P2 | pooled (6 non-generator) | 41.6 | 29.0 | 12.6 | 10.4 | 14.8 |
| P2 | labellers (DeepSeek, Muse) | 42.5 | 28.0 | 14.5 | 11.5 | 17.3 |
| P2 | independent (other 4) | 41.2 | 29.5 | 11.6 | 9.3 | 14.1 |
| P3 | pooled (6 non-generator) | 29.4 | 19.6 | 9.8 | 7.6 | 11.8 |
| P3 | labellers (DeepSeek, Muse) | 28.3 | 16.6 | 11.7 | 9.0 | 14.3 |
| P3 | independent (other 4) | 30.0 | 21.1 | 8.8 | 6.5 | 11.1 |
| R1 | pooled (6 non-generator) | 50.8 | 38.2 | 12.6 | 10.2 | 15.0 |
| R1 | labellers (DeepSeek, Muse) | 55.8 | 41.3 | 14.5 | 11.5 | 17.4 |
| R1 | independent (other 4) | 48.3 | 36.7 | 11.6 | 9.0 | 14.3 |
| R2 | pooled (6 non-generator) | 43.4 | 32.4 | 11.0 | 8.7 | 13.2 |
| R2 | labellers (DeepSeek, Muse) | 44.9 | 31.8 | 13.1 | 10.2 | 16.0 |
| R2 | independent (other 4) | 42.6 | 32.7 | 9.9 | 7.4 | 12.3 |
| R3 | pooled (6 non-generator) | 35.6 | 26.1 | 9.5 | 7.4 | 11.5 |
| R3 | labellers (DeepSeek, Muse) | 34.4 | 24.4 | 10.0 | 7.3 | 12.6 |
| R3 | independent (other 4) | 36.2 | 27.0 | 9.3 | 6.9 | 11.5 |

## DiD per model (pp)

| who | LEN | P1 | P2 | P3 | R1 | R2 | R3 |
|---|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash | 10.6 | 16.6 | 19.0 | 16.2 | 11.5 | 13.0 | 13.7 |
| Ergo | 11.8 | 16.0 | 16.7 | 13.9 | 13.1 | 10.3 | 12.2 |
| GLM-5.3 | 13.3 | 14.7 | 13.8 | 11.1 | 14.2 | 15.0 | 7.3 |
| Granite-5.0-230B | 7.0 | 9.2 | 8.3 | 8.5 | 7.2 | 7.2 | 8.4 |
| Inkling-2-Small | 15.3 | 19.0 | 12.1 | 5.5 | 20.3 | 14.1 | 9.7 |
| Muse-Spark | 15.9 | 16.0 | 10.0 | 7.1 | 17.5 | 13.2 | 6.3 |
| Nemotron-3-Ultra | 2.9 | 10.6 | 9.3 | 7.5 | 5.9 | 8.1 | 6.7 |

## Robustness: pooled DiD (pp) under other definitions

| subset | LEN | P1 | P2 | P3 | R1 | R2 | R3 |
|---|---|---|---|---|---|---|---|
| len>=4 | 10.4 | 15.3 | 13.4 | 9.9 | 12.3 | 11.5 | 10.2 |
| main | 10.6 | 14.6 | 12.6 | 9.8 | 12.6 | 11.0 | 9.5 |
| verified | 9.3 | 14.0 | 12.7 | 9.8 | 11.5 | 10.5 | 9.1 |
| votes3v0 | 13.6 | 20.6 | 18.5 | 15.2 | 18.0 | 18.3 | 15.4 |

## Prefix vs random letters (pooled accuracy, %)

| set | stratum | k | prefix | random | random_minus_prefix | n_items |
|---|---|---|---|---|---|---|
| original | hidden | 1 | 19.7 | 14.5 | -5.2 | 1394 |
| original | hidden | 2 | 35.1 | 28.8 | -6.3 | 1394 |
| original | hidden | 3 | 52.1 | 42.1 | -10.0 | 1394 |
| original | not_hidden | 1 | 30.2 | 22.9 | -7.3 | 1456 |
| original | not_hidden | 2 | 44.5 | 36.4 | -8.1 | 1456 |
| original | not_hidden | 3 | 59.2 | 48.3 | -10.9 | 1456 |
| direct | hidden | 1 | 71.6 | 65.3 | -6.3 | 1387 |
| direct | hidden | 2 | 76.7 | 72.1 | -4.6 | 1387 |
| direct | hidden | 3 | 81.5 | 77.8 | -3.8 | 1387 |
| direct | not_hidden | 1 | 67.5 | 61.1 | -6.4 | 1452 |
| direct | not_hidden | 2 | 73.6 | 68.9 | -4.7 | 1452 |
| direct | not_hidden | 3 | 78.8 | 74.4 | -4.4 | 1452 |

## ThemCross-short (282 human-written direct clues), accuracy (%)

| model | LEN | P1 | P2 | P3 | R1 | R2 | R3 |
|---|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash | 38.9 | 59.6 | 72.1 | 73.9 | 51.8 | 63.9 | 75.4 |
| Ergo | 45.0 | 62.1 | 74.6 | 76.1 | 53.6 | 63.9 | 75.0 |
| GLM-5.3 | 46.8 | 62.9 | 72.1 | 75.7 | 62.9 | 68.2 | 73.9 |
| Granite-5.0-230B | 27.5 | 34.3 | 43.2 | 49.3 | 32.1 | 45.4 | 50.7 |
| Inkling-2-Small | 66.4 | 76.8 | 87.1 | 90.4 | 73.9 | 85.4 | 90.0 |
| Muse-Spark | 69.6 | 81.1 | 87.9 | 92.9 | 80.7 | 88.6 | 92.9 |
| Nemotron-3-Ultra | 23.9 | 40.4 | 51.1 | 58.6 | 34.6 | 45.7 | 53.2 |

## Error categories, pooled (% of items)

| set | stratum | cond | correct | letters not kept | no answer | one letter off | other word, fits hint | wrong length |
|---|---|---|---|---|---|---|---|---|
| direct | hidden | LEN | 58.0 | 0.0 | 0.0 | 3.1 | 25.4 | 13.5 |
| direct | hidden | P1 | 71.6 | 0.1 | 0.0 | 4.7 | 16.0 | 7.6 |
| direct | hidden | P2 | 76.7 | 0.4 | 0.0 | 4.6 | 13.3 | 5.0 |
| direct | hidden | P3 | 81.5 | 0.4 | 0.0 | 3.5 | 11.1 | 3.4 |
| direct | hidden | R1 | 65.3 | 7.3 | 0.0 | 3.9 | 14.0 | 9.5 |
| direct | hidden | R2 | 72.1 | 6.8 | 0.0 | 3.8 | 10.5 | 6.8 |
| direct | hidden | R3 | 77.8 | 5.2 | 0.0 | 2.8 | 8.8 | 5.4 |
| direct | not_hidden | LEN | 53.0 | 0.0 | 0.0 | 3.4 | 29.1 | 14.5 |
| direct | not_hidden | P1 | 67.5 | 0.1 | 0.0 | 5.7 | 18.2 | 8.5 |
| direct | not_hidden | P2 | 73.6 | 0.7 | 0.0 | 5.3 | 14.5 | 6.0 |
| direct | not_hidden | P3 | 78.8 | 0.6 | 0.0 | 4.2 | 12.5 | 3.9 |
| direct | not_hidden | R1 | 61.1 | 7.9 | 0.0 | 4.4 | 16.8 | 9.8 |
| direct | not_hidden | R2 | 68.9 | 7.2 | 0.0 | 4.0 | 12.6 | 7.3 |
| direct | not_hidden | R3 | 74.4 | 5.6 | 0.0 | 3.1 | 10.7 | 6.1 |
| original | hidden | LEN | 6.5 | 0.0 | 0.0 | 1.0 | 70.7 | 21.8 |
| original | hidden | P1 | 19.7 | 0.2 | 0.0 | 5.0 | 59.2 | 15.8 |
| original | hidden | P2 | 35.1 | 1.5 | 0.0 | 5.9 | 46.4 | 11.2 |
| original | hidden | P3 | 52.1 | 0.8 | 0.0 | 5.0 | 34.0 | 8.1 |
| original | hidden | R1 | 14.5 | 15.4 | 0.0 | 4.1 | 49.9 | 16.1 |
| original | hidden | R2 | 28.8 | 16.0 | 0.0 | 5.1 | 38.0 | 12.1 |
| original | hidden | R3 | 42.1 | 12.4 | 0.0 | 3.7 | 31.3 | 10.4 |
| original | not_hidden | LEN | 12.1 | 0.0 | 0.0 | 1.2 | 65.6 | 21.1 |
| original | not_hidden | P1 | 30.2 | 0.1 | 0.0 | 5.2 | 49.6 | 14.9 |
| original | not_hidden | P2 | 44.5 | 1.3 | 0.0 | 6.3 | 37.4 | 10.5 |
| original | not_hidden | P3 | 59.2 | 0.7 | 0.0 | 5.7 | 27.5 | 6.9 |
| original | not_hidden | R1 | 22.9 | 14.4 | 0.0 | 4.3 | 42.8 | 15.6 |
| original | not_hidden | R2 | 36.4 | 14.0 | 0.0 | 5.2 | 31.9 | 12.5 |
| original | not_hidden | R3 | 48.3 | 11.0 | 0.0 | 4.3 | 26.7 | 9.7 |

