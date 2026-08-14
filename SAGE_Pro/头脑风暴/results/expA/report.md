# Exp-A Report — PE vs U (controlling for VC)

**Total branches:** 899  |  **Clean (no NaN):** 899

---

## 1. Full Spearman Correlations

| Pair | r | p |
|------|---|---|
| PE ~ U | -0.2111 | 1.633e-10 |
| PE ~ VC_enc | 0.4851 | 2.982e-54 |
| PE ~ VC_flow | -0.0065 | 8.451e-01 |
| U ~ VC_enc | -0.0358 | 2.838e-01 |
| U ~ VC_flow | -0.0329 | 3.241e-01 |

---

## 2. Partial Correlations (Primary Metric)

| Control variable | r(PE, U \| VC) | p-value |
|-----------------|-----------------|---------|
| VC_enc | -0.2167 | 5.197e-11 |
| VC_flow | -0.2142 | 8.688e-11 |

**Interpretation:**
- VC_enc control: **SIGNIFICANT** (|r|=0.217 ≥ 0.15, p=5.197e-11 < 0.01)
- Direction: VC_enc control gives negative, VC_flow gives negative — **CONSISTENT**

---

## 3. Four-Quadrant Confusion Table (median-split PE × U)

Medians: PE=35.0926, U=0.5339  |  Total: 899

| | Low U | High U |
|---|---|---|
| **Low PE** | 20.47% | 29.59% |
| **High PE** | 29.59% | 20.36% |

**'Bad' quadrants:**
- Low PE & Low U (familiar-but-useless): 20.47%  ≤ 30% ✓
- High PE & High U (surprise-but-useful): 20.36%  ≤ 30% ✓

---

## 4. Leave-One-Scene-Out Check

- Mean r(PE,U|VC_enc): -0.2167  ±  0.0075
- Positive: 0 / 29  Negative: 29
- Direction consistent (≥80% same sign): **YES ✓**

---

## 5. Conditional Correlation by VC_enc Quartile

| VC Quartile | n | Spearman(PE,U) | p |
|------------|---|----------------|---|
| Q1 | 225 | -0.2931 | 7.821e-06 |
| Q2 | 225 | -0.1779 | 7.469e-03 |
| Q3 | 224 | -0.2232 | 7.687e-04 |
| Q4 | 225 | -0.2913 | 8.932e-06 |

---

## 6. U_geo Discriminability Check

std(U_geo) = 0.6801  (sufficient variance ✓)

---

## 7. Figures

- `figs/scatter_PE_U_VC.png` — PE vs U coloured by VC_enc
- `figs/residual_scatter.png` — residual scatter after partialling out VC
- `figs/heatmap_quadrants.png` — four-quadrant heatmap
- `figs/histogram_PE_U.png` — marginal distributions

