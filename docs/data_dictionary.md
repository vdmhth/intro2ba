# Synthetic context dictionary

One row represents one payment. All six fields are complete in the audited snapshot. The generator uses days for age and whole kilometres for distance. Ranges below include the endpoints. Probabilities are simulation assumptions chosen to create overlapping classes.

| Column | Stored type | Unit | Valid values | Generation and rationale |
|---|---|---|---|---|
| `user_agent` | string | platform category | Android, iOS, Windows, MacOS, Linux, Others | One categorical draw per transaction from the weights below. This simulates different platform mixes. It cannot identify a returning device. |
| `orig_account_age` | int64 | days | 1-1,199 | Look up the sender in the shared age table. Skewed draws simulate a higher concentration of recently opened accounts. |
| `dest_account_age` | int64 | days | 1-1,199 | Look up the recipient in the same table. This simulates recently opened receiving accounts. |
| `address_mismatch` | int64 | binary flag | 0 or 1 | Draw a mismatch indicator per account with probability 0.05 in the legitimate pool and 0.13 in the fraud pool. Set 1 if either endpoint is flagged. This represents an address inconsistency proxy. |
| `failed_attempts` | int64 | attempts | integers >= 0 (observed 0-4) | One Poisson draw per payment with mean 0.065 for legitimate and 0.26 for fraud. Repeated failures are more frequent in the simulated fraud group. No actual retry window is observed. |
| `distance_to_billing` | int64 | km | 0, 750-1,999 or 2,067-11,999 | Select local, regional or distant with weights 0.65/0.30/0.05 for legitimate and 0.45/0.30/0.25 for fraud. Local is zero. Nonzero bands use uniform integer draws and represent geographic mismatch. |

## Platform draw probabilities

| Label | Android | iOS | Windows | MacOS | Linux | Others |
|---|---:|---:|---:|---:|---:|---:|
| Legitimate | 0.35525 | 0.13475 | 0.37975 | 0.09188 | 0.01837 | 0.02000 |
| Fraud | 0.325 | 0.050 | 0.250 | 0.015 | 0.225 | 0.135 |

## Account lookup rules

The [generator](../notebooks/data_generation/generate_fake_data.ipynb) pools distinct senders and recipients separately by transaction label over all steps. Legitimate-pool ages are uniform integers from 1 through 1,199. Fraud-pool ages truncate a triangular draw with minimum and mode 1 and upper endpoint 1,200. For IDs in both pools, take the smaller age and the larger mismatch flag. The assigned age stays constant over the simulation.

The endpoint OR rule explains why payment-level mismatch shares exceed the single-pool probabilities. The [methodology](synthetic_data_methodology.md) describes the resulting future-label risk. [Module 3](../notebooks/cleaning/download_and_clean_data.ipynb) checks the frozen data.
