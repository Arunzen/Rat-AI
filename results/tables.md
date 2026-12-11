_Deployed variant: **style_only**_

### T1 in-domain (HC3 test)

| System | n | Accuracy | Balanced acc. | Precision | Recall | F1 | FPR | TP/FP/TN/FN | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| fused_gate | 2486 | 0.959 | 0.959 | 0.948 | 0.971 | 0.959 | 0.053 | 1207/66/1177/36 | 0.994 |
| fused | 2486 | 0.959 | 0.959 | 0.929 | 0.993 | 0.960 | 0.076 | 1234/94/1149/9 | 0.994 |
| style_weighted | 2486 | 0.947 | 0.947 | 0.927 | 0.969 | 0.948 | 0.076 | 1205/95/1148/38 | 0.988 |
| style_only | 2486 | 0.923 | 0.923 | 0.927 | 0.918 | 0.922 | 0.072 | 1141/90/1153/102 | 0.970 |
| perplexity-only | 2486 | 0.965 | 0.965 | 0.938 | 0.994 | 0.966 | 0.065 | 1236/81/1162/7 | 0.993 |
| RoBERTa-OpenAI (0.5) | 2486 | 0.944 | 0.944 | 0.945 | 0.943 | 0.944 | 0.055 | 1172/68/1175/71 | 0.985 |

Uncertain (abstained) rate, deployed variant: 0.068

### T2 LinkedIn seed (frontier AI vs seed humans)

| System | n | Accuracy | Balanced acc. | Precision | Recall | F1 | FPR | TP/FP/TN/FN | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| fused_gate | 68 | 0.250 | 0.466 | 0.600 | 0.058 | 0.105 | 0.125 | 3/2/14/49 | 0.478 |
| fused | 68 | 0.309 | 0.505 | 0.778 | 0.135 | 0.230 | 0.125 | 7/2/14/45 | 0.478 |
| style_weighted | 68 | 0.397 | 0.562 | 0.867 | 0.250 | 0.388 | 0.125 | 13/2/14/39 | 0.671 |
| style_only | 68 | 0.485 | 0.620 | 0.905 | 0.365 | 0.521 | 0.125 | 19/2/14/33 | 0.757 |
| perplexity-only | 68 | 0.235 | 0.478 | 0.500 | 0.019 | 0.037 | 0.062 | 1/1/15/51 | 0.255 |
| RoBERTa-OpenAI (0.5) | 68 | 0.221 | 0.469 | 0.000 | 0.000 | 0.000 | 0.062 | 0/1/15/52 | 0.527 |

Uncertain (abstained) rate, deployed variant: 0.250

### T2 recall by generator

| | ChatGPT | Claude | Gemini | Grok |
|---|---|---|---|---|
| fused_gate | 0.250 | 0.000 | 0.000 | 0.000 |
| fused | 0.500 | 0.000 | 0.000 | 0.083 |
| style_weighted | 0.833 | 0.000 | 0.071 | 0.167 |
| style_only | 0.750 | 0.214 | 0.214 | 0.333 |
| perplexity-only | 0.083 | 0.000 | 0.000 | 0.000 |
| RoBERTa-OpenAI (0.5) | 0.000 | 0.000 | 0.000 | 0.000 |

### T2b frontier AI vs real LinkedIn humans

| System | n | Accuracy | Balanced acc. | Precision | Recall | F1 | FPR | TP/FP/TN/FN | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| fused_gate | 1052 | 0.944 | 0.524 | 0.231 | 0.058 | 0.092 | 0.010 | 3/10/990/49 | 0.664 |
| fused | 1052 | 0.941 | 0.559 | 0.292 | 0.135 | 0.184 | 0.017 | 7/17/983/45 | 0.664 |
| style_weighted | 1052 | 0.927 | 0.606 | 0.255 | 0.250 | 0.252 | 0.038 | 13/38/962/39 | 0.801 |
| style_only | 1052 | 0.915 | 0.655 | 0.253 | 0.365 | 0.299 | 0.056 | 19/56/944/33 | 0.852 |
| perplexity-only | 1052 | 0.936 | 0.502 | 0.059 | 0.019 | 0.029 | 0.016 | 1/16/984/51 | 0.430 |
| RoBERTa-OpenAI (0.5) | 1052 | 0.853 | 0.449 | 0.000 | 0.000 | 0.000 | 0.103 | 0/103/897/52 | 0.253 |

Uncertain (abstained) rate, deployed variant: 0.089

### T2c open-model LinkedIn AI vs real LinkedIn humans

| System | n | Accuracy | Balanced acc. | Precision | Recall | F1 | FPR | TP/FP/TN/FN | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| fused_gate | 1105 | 0.950 | 0.781 | 0.857 | 0.571 | 0.686 | 0.010 | 60/10/990/45 | 0.941 |
| fused | 1105 | 0.955 | 0.834 | 0.809 | 0.686 | 0.742 | 0.017 | 72/17/983/33 | 0.941 |
| style_weighted | 1105 | 0.938 | 0.838 | 0.664 | 0.714 | 0.688 | 0.038 | 75/38/962/30 | 0.927 |
| style_only | 1105 | 0.919 | 0.815 | 0.562 | 0.686 | 0.618 | 0.056 | 72/56/944/33 | 0.898 |
| perplexity-only | 1105 | 0.934 | 0.721 | 0.750 | 0.457 | 0.568 | 0.016 | 48/16/984/57 | 0.899 |
| RoBERTa-OpenAI (0.5) | 1105 | 0.845 | 0.625 | 0.264 | 0.352 | 0.302 | 0.103 | 37/103/897/68 | 0.627 |

Uncertain (abstained) rate, deployed variant: 0.080

### T3 adversarial (HC3 paraphrased)

| System | n | Accuracy | Balanced acc. | Precision | Recall | F1 | FPR | TP/FP/TN/FN | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| fused_gate | 200 | 0.965 | 0.965 | 0.979 | 0.950 | 0.964 | 0.020 | 95/2/98/5 | 0.996 |
| fused | 200 | 0.960 | 0.960 | 0.951 | 0.970 | 0.960 | 0.050 | 97/5/95/3 | 0.996 |
| style_weighted | 200 | 0.960 | 0.960 | 0.960 | 0.960 | 0.960 | 0.040 | 96/4/96/4 | 0.987 |
| style_only | 200 | 0.925 | 0.925 | 0.967 | 0.880 | 0.921 | 0.030 | 88/3/97/12 | 0.971 |
| perplexity-only | 200 | 0.945 | 0.945 | 0.959 | 0.930 | 0.944 | 0.040 | 93/4/96/7 | 0.989 |
| RoBERTa-OpenAI (0.5) | 200 | 0.935 | 0.935 | 0.978 | 0.890 | 0.932 | 0.020 | 89/2/98/11 | 0.979 |

Uncertain (abstained) rate, deployed variant: 0.105

### T3 recall on the same texts before paraphrase

| System | Recall |
|---|---|
| fused_gate | 0.930 |
| fused | 0.980 |
| style_weighted | 0.930 |
| style_only | 0.890 |
| perplexity-only | 1.000 |
| RoBERTa-OpenAI (0.5) | 0.980 |

### T3 recall after paraphrase

| System | Recall |
|---|---|
| fused_gate | 0.950 |
| fused | 0.970 |
| style_weighted | 0.960 |
| style_only | 0.880 |
| perplexity-only | 0.930 |
| RoBERTa-OpenAI (0.5) | 0.890 |

### T4 fairness FPR (all human)

| | toefl | us8 | toefl_polished |
|---|---|---|---|
| fused_gate | 0.154 | 0.114 | 0.088 |
| fused | 0.198 | 0.170 | 0.088 |
| style_weighted | 0.143 | 0.307 | 0.110 |
| style_only | 0.099 | 0.352 | 0.088 |
| perplexity-only | 0.319 | 0.023 | 0.055 |
| RoBERTa-OpenAI (0.5) | 0.571 | 0.091 | 0.044 |

### T5 joint: paraphrased frontier AI vs real LinkedIn humans

| System | n | Accuracy | Balanced acc. | Precision | Recall | F1 | FPR | TP/FP/TN/FN | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| fused_gate | 1052 | 0.947 | 0.553 | 0.375 | 0.115 | 0.176 | 0.010 | 6/10/990/46 | 0.840 |
| fused | 1052 | 0.948 | 0.626 | 0.452 | 0.269 | 0.337 | 0.017 | 14/17/983/38 | 0.840 |
| style_weighted | 1052 | 0.944 | 0.779 | 0.449 | 0.596 | 0.512 | 0.038 | 31/38/962/21 | 0.907 |
| style_only | 1052 | 0.932 | 0.818 | 0.391 | 0.692 | 0.500 | 0.056 | 36/56/944/16 | 0.913 |
| perplexity-only | 1052 | 0.939 | 0.530 | 0.200 | 0.077 | 0.111 | 0.016 | 4/16/984/48 | 0.609 |
| RoBERTa-OpenAI (0.5) | 1052 | 0.862 | 0.545 | 0.088 | 0.192 | 0.121 | 0.103 | 10/103/897/42 | 0.601 |

Uncertain (abstained) rate, deployed variant: 0.082

### T5 recall on seed AI before paraphrase

| System | Recall |
|---|---|
| fused_gate | 0.058 |
| fused | 0.135 |
| style_weighted | 0.250 |
| style_only | 0.365 |
| perplexity-only | 0.019 |
| RoBERTa-OpenAI (0.5) | 0.000 |

### T5 recall after paraphrase

| System | Recall |
|---|---|
| fused_gate | 0.115 |
| fused | 0.269 |
| style_weighted | 0.596 |
| style_only | 0.692 |
| perplexity-only | 0.077 |
| RoBERTa-OpenAI (0.5) | 0.192 |

### Zero-shot statistics: ROC-AUC [DeLong 95% CI]

| | T1 | T2c | T2b |
|---|---|---|---|
| ppl_mean_nll (sign -1) | [0.992830648089478, np.float64(0.9888890678656411), np.float64(0.996772228313315)] | [0.8995809523809523, np.float64(0.8677533222639824), np.float64(0.9314085824979224)] | [0.41689423076923077, np.float64(0.3391028624733184), np.float64(0.49468559906514314)] |
| gltr_top10 (sign +1) | [0.9933458421059785, np.float64(0.9897906701272519), np.float64(0.9969010140847052)] | [0.8679857142857144, np.float64(0.8338030198742855), np.float64(0.902168408697143)] | [0.3660096153846154, np.float64(0.2942519691547429), np.float64(0.4377672616144879)] |

### T6 ablation: layout features removed (F1)

| | HC3 test | frontier vs LinkedIn humans |
|---|---|---|
| with layout / style_only | 0.922 | 0.299 |
| with layout / fused_gate | 0.959 | 0.092 |
| without layout / style_only | 0.907 | 0.021 |
| without layout / fused_gate | 0.959 | 0.065 |

### T6 ablation: stylometry ROC-AUC on frontier vs LinkedIn humans

```
{
  "with layout": [
    0.8523653846153846,
    0.8054207134200047,
    0.8993100558107645
  ],
  "without layout": [
    0.5865769230769231,
    0.518551770312834,
    0.6546020758410123
  ],
  "layout features only": [
    0.6656634615384616,
    0.586991224895396,
    0.7443356981815271
  ]
}
```

### T7 latency (ms)

| | n | p50_ms | p95_ms | max_ms |
|---|---|---|---|---|
| cuda | 100 | 30.100 | 44.600 | 61.100 |
| cpu | 100 | 351.500 | 421.200 | 433.800 |

### T8 leave-one-generator-out selection

| | chosen | held_out_hits | held_out_n |
|---|---|---|---|
| ChatGPT | style_only | 9 | 12 |
| Claude | style_only | 3 | 14 |
| Gemini | style_only | 3 | 14 |
| Grok | style_only | 4 | 12 |
