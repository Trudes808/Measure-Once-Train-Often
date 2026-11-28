**Test sets: what each one is**

| test set | payloads | receiver | classes | observations | median SNR, dB | SNR p10, dB | SNR p90, dB | share at SNR ≥ 0 dB | SNR measure | CMAT library |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| HCRO · X410 captures | Txpkg captures, 6 classes | X410 | 6 | 72,042 | 13.1 | -7.7 | 24.8 | 83.2% | wideband SNR vs noise floor | HCRO 0937 OFDM capture (308) |
| HCRO · noise-class variant | OFDM swapped for a noise class | X410 | 6 | 72,018 | 13.9 | -7.3 | 24.9 | 68.1% | wideband SNR vs noise floor | HCRO 0937 OFDM capture (308) |
| InH · package A | package A, training payloads | N320 | 32 | 165,336 | 15.9 | 0.8 | 29.7 | 91.5% | 9-tap SINR fit | InH, 13 runs (3,453) |
| InH · package B | package B, independent payloads | N320 | 25 | 77,328 | 17.2 | 4.2 | 30.8 | 96.7% | 9-tap SINR fit | InH, 13 runs (3,453) |
| POWDER 10-09 · emulated, six classes | HCRO synthetic, 6 classes | B210 | 6 | 38,400 | 7.5 | -10.0 | 25.0 | 75.0% | applied AWGN level | POWDER 10-09 train split (36) |
| POWDER 10-09 · real OFDM sounding | OFDM sounding frame, 1 class | B210 | 1 | 13,600 | -4.8 | -29.0 | 7.7 | 25.2% | wideband SNR | POWDER 10-09 train split (36) |
| POWDER 10-16 · Moran TX | lean A, training payloads | B210 | 32 | 63,088 | -9.5 | -21.1 | 0.4 | 11.0% | 9-tap SINR fit | POWDER 10-09 (126) |
| POWDER 10-16 · USTAR TX | lean A, training payloads | B210 | 32 | 36,640 | -19.9 | -23.0 | -11.7 | 3.7% | 9-tap SINR fit | POWDER 10-09 (126) |
| POWDER 10-23 · Moran → USTAR roof | package A, training payloads | X310 | 32 | 19,072 | 13.4 | 9.4 | 21.2 | 99.9% | 9-tap SINR fit | POWDER 10-23 (135) |
| POWDER 10-23 · EBC → Guesthouse | lean A, training payloads | B210 | 32 | 22,384 | 11.1 | 6.7 | 18.4 | 99.5% | 9-tap SINR fit | POWDER 10-23 (135) |
| POWDER 10-23 · Guesthouse → EBC | lean A, training payloads | B210 | 32 | 21,472 | 8.6 | 4.1 | 14.6 | 97.6% | 9-tap SINR fit | POWDER 10-23 (135) |
| POWDER 11-07 · Moran → USTAR roof | package A, training payloads | X310 | 32 | 151,392 | 0.8 | -15.1 | 16.7 | 52.0% | 9-tap SINR fit | POWDER 11-07 (135) |
| POWDER 11-07 · EBC → Guesthouse | package A, training payloads | B210 | 32 | 87,904 | -1.6 | -12.9 | 10.4 | 43.6% | 9-tap SINR fit | POWDER 11-07 (135) |
| POWDER 11-07 · Guesthouse → EBC | package A, training payloads | B210 | 32 | 75,712 | -3.0 | -12.8 | 7.9 | 36.5% | 9-tap SINR fit | POWDER 11-07 (135) |
