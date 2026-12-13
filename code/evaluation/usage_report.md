# Model usage and cost report

Generated 2026-12-13 09:06 UTC. Cases with traces: 500.

| Stage | Model | Calls | Failed calls | Input tokens | Output tokens | Est. USD |
|---|---|---|---|---|---|---|
| media inspection | gemini-3.1-flash-lite | 12 | 0 | 15,702 | 3,013 | 0.0084 |
| media inspection | gemini-3.5-flash-lite | 15 | 0 | 19,925 | 3,445 | 0.0146 |
| media inspection | gemini-3.6-flash | 14 | 0 | 26,590 | 4,739 | 0.0377 |
| media inspection | gemini-3.8-flash | 15 | 0 | 20,990 | 5,873 | 0.0378 |
| media inspection | gemini-4-hydrogen | 21 | 0 | 47,587 | 10,050 | 0.1468 |
| agent | gemini-3.1-flash-lite | 696 | 33 | 3,855,268 | 338,414 | 1.4714 |
| agent | gemini-3.5-flash-lite | 649 | 73 | 3,205,005 | 295,572 | 1.7004 |
| agent | gemini-3.6-flash | 21 | 7 | 60,982 | 25,787 | 0.1424 |
| agent | gemini-3.8-flash | 22 | 5 | 144,135 | 97,792 | 0.4748 |

## Totals

| Stage | Calls | Input | Output | USD |
|---|---|---|---|---|
| media inspection | 77 | 130,794 | 27,120 | 0.2453 |
| agent | 1388 | 7,265,390 | 757,565 | 3.7891 |
| all | 1465 | 7,396,184 | 784,685 | 4.0344 |

## Per request

- Agent: 2.78 calls, 14,531 input and 1,515 output tokens, $0.00758
- Including one-off media inspection (amortised): $0.00807

Prices are list-price estimates (PRICES in code/main.py); free-tier usage may be billed at zero.
Agent totals are cumulative for this traces directory, including retries and re-runs.
