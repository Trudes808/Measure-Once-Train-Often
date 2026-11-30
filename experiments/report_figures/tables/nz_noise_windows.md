**Noise class: the noise observations of each test set, and where its noise windows come from**

| test set | signal observations | noise observations: transmitter silent in a signal window | noise observations: noise windows | arrays | arrays with silent stretches | captures with silence | captures giving training noise | captures giving test noise | candidate windows | dropped by the power gate | real training windows | noise-window sample rates, MS/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| InH · package A | 162,413 | 2,923 | 5,166 | 13,778 | 2,379 | 13 | 5 | 8 | 13,634 | 111 | 250 | 0.192 to 40 |
| InH · package B | 77,223 | 105 | 3,094 | 1,611 | 233 | 13 | 5 | 8 | 5,457 | 225 | 250 | 1.92 to 30.72 |
| POWDER 10-16 · Moran TX | 61,818 | 1,270 | 1,972 | 3,943 | 913 | 6 | 2 | 4 | 2,751 | 0 | 250 | 1.92 to 40 |
| POWDER 10-16 · USTAR TX | 35,487 | 1,153 | 1,144 | 2,290 | 412 | 3 | 1 | 2 | 1,792 | 0 | 250 | 1.92 to 40 |
| POWDER 10-23 · Moran → USTAR roof | 18,754 | 318 | 596 | 1,192 | 209 | 11 | 4 | 7 | 1,576 | 0 | 166 | 0.384 to 40 |
| POWDER 10-23 · EBC → Guesthouse | 21,798 | 586 | 700 | 1,399 | 303 | 2 | 1 | 1 | 1,082 | 6 | 166 | 3.84 to 30.72 |
| POWDER 10-23 · Guesthouse → EBC | 20,890 | 582 | 672 | 1,342 | 274 | 2 | 1 | 1 | 1,007 | 0 | 166 | 3.84 to 30.72 |
| POWDER 11-07 · Moran → USTAR roof | 148,686 | 2,706 | 4,732 | 9,462 | 1,641 | 88 | 30 | 58 | 12,370 | 0 | 166 | 0.384 to 40 |
| POWDER 11-07 · EBC → Guesthouse | 86,318 | 1,586 | 2,748 | 5,494 | 954 | 51 | 17 | 34 | 7,217 | 31 | 166 | 0.192 to 40 |
| POWDER 11-07 · Guesthouse → EBC | 74,303 | 1,409 | 2,366 | 4,732 | 828 | 44 | 15 | 29 | 6,298 | 10 | 166 | 0.192 to 40 |
