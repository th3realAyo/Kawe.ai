# Evaluation on 17 papers (main budget 30%)

## ROUGE F1 against the authors' abstracts (mean, 95% bootstrap CI over papers)

| System | ROUGE-1 | ROUGE-2 | ROUGE-Lsum | Words |
|---|---|---|---|---|
| Kàwé | 36.5 [31.4, 41.5] | 13.4 [10.6, 16.4] | 33.8 [29.3, 38.2] | 785 |
| TextRank | 31.4 [27.4, 35.7] | 12.1 [9.0, 16.6] | 28.3 [24.6, 32.2] | 818 |
| Lead | 32.3 [28.7, 36.0] | 10.5 [8.8, 12.2] | 29.3 [26.1, 32.5] | 785 |
| Kàwé, random passages | 35.9 [31.5, 40.4] | 11.4 [8.9, 14.2] | 32.8 [28.9, 36.7] | 755 |
| Kàwé, first passages | 34.3 [30.3, 38.1] | 10.9 [9.2, 12.6] | 31.9 [28.3, 35.4] | 775 |
| LLM, whole document | 38.6 [32.6, 44.3] | 15.8 [12.3, 19.6] | 35.2 [29.6, 40.5] | 687 |


## Paired comparisons with Kàwé (difference, 95% CI, wins out of papers, Wilcoxon)

| Versus | Metric | Kàwé minus system | Kàwé better | p |
|---|---|---|---|---|
| TextRank | rouge1 | +5.1 [+2.6, +8.3] | 15/17 | p<0.001 |
| TextRank | rouge2 | +1.2 [-1.1, +3.7] | 9/17 | p=0.225 |
| TextRank | rougeLsum | +5.4 [+2.7, +8.9] | 16/17 | p<0.001 |
| Lead | rouge1 | +4.2 [+1.8, +6.7] | 13/17 | p=0.007 |
| Lead | rouge2 | +2.9 [+0.6, +5.2] | 12/17 | p=0.035 |
| Lead | rougeLsum | +4.5 [+1.9, +7.2] | 13/17 | p=0.015 |
| Kàwé, random passages | rouge1 | +0.5 [-0.7, +1.8] | 11/17 | p=0.431 |
| Kàwé, random passages | rouge2 | +2.0 [+0.9, +3.1] | 15/17 | p=0.002 |
| Kàwé, random passages | rougeLsum | +1.0 [-0.3, +2.3] | 10/17 | p=0.190 |
| Kàwé, first passages | rouge1 | +2.2 [+0.2, +4.3] | 11/17 | p=0.098 |
| Kàwé, first passages | rouge2 | +2.5 [+0.5, +4.4] | 15/17 | p=0.013 |
| Kàwé, first passages | rougeLsum | +1.9 [-0.0, +3.9] | 11/17 | p=0.145 |
| LLM, whole document | rouge1 | -2.2 [-5.3, +1.3] | 4/17 | p=0.109 |
| LLM, whole document | rouge2 | -2.4 [-5.0, -0.1] | 4/17 | p=0.064 |
| LLM, whole document | rougeLsum | -1.4 [-4.7, +2.1] | 5/17 | p=0.284 |


## ROUGE-Lsum by summary budget

| System | 10% | 20% | 30% | 40% | 50% |
|---|---|---|---|---|---|
| Kàwé | 39.4 | 37.8 | 33.8 | 29.9 | 27.4 |
| TextRank | 34.8 | 31.5 | 28.3 | 25.5 | 23.1 |
| Lead | 30.6 | 32.0 | 29.3 | 27.5 | 25.2 |


## Abstractiveness: novel n-grams relative to the body (%)

| System | Unigrams | Bigrams | Trigrams |
|---|---|---|---|
| Kàwé | 3.7 | 33.8 | 58.9 |
| Kàwé, random passages | 5.5 | 37.0 | 61.1 |
| Kàwé, first passages | 4.4 | 35.4 | 59.4 |
| LLM, whole document | 3.3 | 19.3 | 33.1 |
| TextRank | 0.0 | 1.9 | 4.3 |
| Lead | 0.0 | 0.0 | 0.0 |


## Provenance: distance from each abstract sentence's best-matching passage to the nearest summarized passage

| Selection | Mean distance (fraction of paper) | Selected from first 20% |
|---|---|---|
| Kàwé | 0.017 | 18% |
| Kàwé, random passages | 0.023 | 23% |
| Kàwé, first passages | 0.238 | 68% |
| TextRank | 0.056 | 19% |
| Abstract (oracle) | 0 | 30% |


## Faithfulness (NLI, threshold 0.5; pooled rate, 95% CI resampling papers)

| System | Sentences | Supported by cited passage | Contradicted by cited passage | Supported by another section (control) | Supported by best of 5 retrieved passages |
|---|---|---|---|---|---|
| Kàwé | 705 | 88.5 [85.0, 92.0] | 3.5 [1.6, 5.4] | 11.1 [7.7, 15.8] | 91.5 [88.6, 94.5] |
| Kàwé, random passages | 697 | 85.8 [80.3, 90.6] | 3.6 [1.6, 6.4] | 8.3 [6.0, 11.2] | 90.4 [87.3, 93.4] |
| Kàwé, first passages | 714 | 87.7 [85.3, 90.5] | 3.1 [1.4, 5.2] | 9.1 [6.5, 12.2] | 93.1 [91.3, 95.2] |
| LLM, whole document | 495 | – | – | – | 74.5 [58.5, 88.5] |


## Supported sentences per paper (Kàwé, cited passage)

| Paper | Sentences | Supported |
|---|---|---|
| Conflict and violence (World Bank/NBS) | 58 | 86% |
| University education (NG) | 20 | 100% |
| Codec-ASR | 20 | 95% |
| AI and the two margins of work | 48 | 85% |
| National production networks | 60 | 85% |
| Trade competitiveness brief (NG) | 11 | 91% |
| Penalty shootouts | 39 | 95% |
| Audit firms and tax avoidance (NG) | 30 | 90% |
| Demographic Bulletin 2023 (NBS) | 34 | 79% |
| Eight things about LLMs | 37 | 89% |
| AI tools and learning | 39 | 95% |
| Financial innovation and banks (CBN) | 29 | 93% |
| S&P 500 volatility | 36 | 94% |
| LLM-as-a-judge | 29 | 83% |
| Nigeria Development Update (World Bank) | 90 | 93% |
| CBN Economic Report Q2 2024 | 88 | 77% |
| Sentiment and volatility | 37 | 95% |


## Kàwé processing time at the main budget (warm GPU, seconds)

| Paper | Passages | Embed | Rank | Rewrite | Total |
|---|---|---|---|---|---|
| Conflict and violence (World Bank/NBS) | 22 | 6.7 | 0.0 | 95.2 | 102.0 |
| University education (NG) | 7 | 6.2 | 0.0 | 30.5 | 36.7 |
| Codec-ASR | 7 | 3.2 | 0.0 | 32.4 | 35.6 |
| AI and the two margins of work | 20 | 8.5 | 0.0 | 83.7 | 92.2 |
| National production networks | 23 | 14.6 | 0.0 | 105.0 | 119.7 |
| Trade competitiveness brief (NG) | 4 | 3.7 | 0.0 | 16.3 | 20.0 |
| Penalty shootouts | 13 | 4.2 | 0.0 | 65.9 | 70.2 |
| Audit firms and tax avoidance (NG) | 10 | 5.6 | 0.0 | 45.6 | 51.2 |
| Demographic Bulletin 2023 (NBS) | 14 | 6.7 | 0.0 | 69.3 | 76.0 |
| Eight things about LLMs | 13 | 6.4 | 0.0 | 61.2 | 67.7 |
| AI tools and learning | 14 | 5.3 | 0.0 | 64.2 | 69.5 |
| Financial innovation and banks (CBN) | 10 | 3.3 | 0.0 | 43.9 | 47.2 |
| S&P 500 volatility | 13 | 5.4 | 0.0 | 56.8 | 62.2 |
| LLM-as-a-judge | 10 | 4.3 | 0.0 | 49.0 | 53.3 |
| Nigeria Development Update (World Bank) | 34 | 11.1 | 0.0 | 158.0 | 169.2 |
| CBN Economic Report Q2 2024 | 33 | 9.1 | 0.1 | 162.9 | 172.1 |
| Sentiment and volatility | 13 | 3.7 | 0.0 | 55.2 | 59.0 |
| Mean | 15.3 | 6.4 | 0.0 | 70.3 | 76.7 |

First-call (cold) times: embed 24.44s, summarize 3.86s; embed 20.65s, summarize 3.77s


Passage rewrites that began with a chat preamble (removed by clean_summary): 0 of 641.
