# Additional analyses

## Paired ROUGE comparisons with Holm correction (15 tests, 30% budget)

| Versus | Metric | Kàwé minus system | Kàwé better | p | p (Holm) |
|---|---|---|---|---|---|
| TextRank | rouge1 | +5.1 | 15/17 | p<0.001 | p=0.002 |
| TextRank | rouge2 | +1.2 | 9/17 | p=0.225 | p=0.760 |
| TextRank | rougeLsum | +5.4 | 16/17 | p<0.001 | p=0.004 |
| Lead | rouge1 | +4.2 | 13/17 | p=0.007 | p=0.080 |
| Lead | rouge2 | +2.9 | 12/17 | p=0.035 | p=0.313 |
| Lead | rougeLsum | +4.5 | 13/17 | p=0.015 | p=0.150 |
| Kàwé, random passages | rouge1 | +0.5 | 11/17 | p=0.431 | p=0.760 |
| Kàwé, random passages | rouge2 | +2.0 | 15/17 | p=0.002 | p=0.027 |
| Kàwé, random passages | rougeLsum | +1.0 | 10/17 | p=0.190 | p=0.760 |
| Kàwé, first passages | rouge1 | +2.2 | 11/17 | p=0.098 | p=0.689 |
| Kàwé, first passages | rouge2 | +2.5 | 15/17 | p=0.013 | p=0.141 |
| Kàwé, first passages | rougeLsum | +1.9 | 11/17 | p=0.145 | p=0.727 |
| LLM, whole document | rouge1 | -2.2 | 4/17 | p=0.109 | p=0.689 |
| LLM, whole document | rouge2 | -2.4 | 4/17 | p=0.064 | p=0.511 |
| LLM, whole document | rougeLsum | -1.4 | 5/17 | p=0.284 | p=0.760 |


## Redundancy: repeated word trigrams within a summary (%, mean and 95% CI over documents)

| System | Repeated trigrams |
|---|---|
| Kàwé | 5.3 [3.4, 7.6] |
| TextRank | 12.9 [10.1, 15.9] |
| Lead | 5.2 [3.4, 7.3] |
| Kàwé, random passages | 3.5 [2.6, 4.6] |
| Kàwé, first passages | 4.3 [3.1, 5.6] |
| LLM, whole document | 12.4 [5.2, 23.2] |


## Length in words (median over documents)

| Text | Reference | 10% | 20% | 30% | 40% | 50% |
|---|---|---|---|---|---|---|
| Reference summary | 222 |  |  |  |  |  |
| Kàwé |  | 220 | 420 | 688 | 895 | 1111 |
| TextRank |  | 240 | 497 | 720 | 956 | 1191 |
| Lead |  | 220 | 420 | 688 | 895 | 1111 |


Length-matched comparison: for each document, the budget at which Kàwé's summary is closest to the reference length (budgets used: {20: 3, 10: 13, 40: 1}; median Kàwé/reference length ratio 1.06).

| Versus | Metric | Kàwé minus system (95% CI) | Kàwé better | p |
|---|---|---|---|---|
| TextRank | rouge1 | +5.7 [+2.3, +9.4] | 12/17 | p=0.007 |
| TextRank | rouge2 | -0.1 [-3.0, +2.9] | 9/17 | p=1.000 |
| TextRank | rougeLsum | +6.2 [+2.3, +10.2] | 12/17 | p=0.007 |
| Lead | rouge1 | +10.0 [+6.7, +13.2] | 15/17 | p<0.001 |
| Lead | rouge2 | +4.5 [+1.9, +7.0] | 14/17 | p=0.003 |
| Lead | rougeLsum | +9.5 [+6.3, +12.4] | 16/17 | p<0.001 |


## Papers and reports (30% budget)

| Documents | n | Kàwé R-Lsum | TextRank | Lead | LLM, whole document | Kàwé supported by cited passage (%) |
|---|---|---|---|---|---|---|
| papers | 12 | 30.3 | 27.0 | 28.1 | 33.1 | 90.8 |
| reports | 5 | 42.2 | 31.5 | 32.2 | 40.3 | 85.1 |


PageRank converged on 17 of 17 documents (14–115 passages), so the uniform-score fallback was never used.


Whole-document baseline inputs cut to fit the GPU: p175280-8be71c83-76a1-4153-bde9-1332eba1a6a3 (first 9000 of 15921 words, 57%); second-quarter-2024-cbn-economic-report (first 6000 of 13880 words, 43%).


## Translation diagnostics

| Language | System | Sections | Forward output loops | Back-translation copies the Nigerian-language text |
|---|---|---|---|---|
| Hausa | llama | 30 | 47% | 90% |
| Hausa | nllb | 30 | 7% | 0% |
| Igbo | llama | 30 | 57% | 90% |
| Igbo | nllb | 30 | 3% | 3% |
| Yoruba | llama | 30 | 83% | 97% |
| Yoruba | nllb | 30 | 23% | 0% |


A looping output exceeds three times the English length or repeats one word trigram four or more times.
