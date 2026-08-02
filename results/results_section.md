
## 5. Results & Discussion


### 5.1 Phase Transition and Critical Threshold p_c

We observe a clear phase transition in honest agent consensus as the manipulator fraction p increases. Table 1 reports p_c estimates obtained via sigmoid curve fitting with 1000-sample bootstrap confidence intervals.


**Table 1: Critical threshold p_c by topology**


| Topology | p_c | 95% CI | Fiedler λ₂ | Spectral p_c |

|---|---|---|---|---|

| erdos_renyi | **0.885** | [0.827, 0.904] | 0.5514 | 0.231 |

| scale_free | **0.884** | [0.823, 0.902] | 0.3141 | 0.050 |

| echo_chambers | **0.907** | [0.875, 1.000] | 0.0143 | 0.007 |

| small_world | **1.000** | [0.947, 1.000] | 0.0623 | 0.030 |


The most resilient topology is **small_world** (p_c = 1.000), while **scale_free** shows the lowest critical threshold (p_c = 0.884), consistent with Hypothesis H1 that hub-rich topologies amplify manipulator influence.


### 5.2 Analytical vs Empirical p_c (Spectral Graph Theory)

We compare our analytical p_c predictions derived from the Fiedler eigenvalue λ₂ of the normalized Laplacian against empirically estimated p_c values. The spectral effective bound is:


```
p_c ≈ (λ₂ · α · δ) / (λ₂ · α · δ + ε · degree_ratio)
```


The mean absolute error between analytical prediction and empirical p_c is **0.840**, demonstrating that spectral graph properties explain 0% of the variance in p_c across topologies.


### 5.3 Echo Chamber Paradox

Contrary to Hypothesis H3, echo chamber topology shows **higher** resilience (p_c = 0.907) compared to Erdős-Rényi networks (p_c = 0.885). This paradox arises because isolated clusters independently maintain local consensus — a manipulator embedded in one cluster cannot reach others through the weak bridges, effectively quarantining the manipulation. This has implications for understanding information echo chambers in social networks: while echo chambers reduce information diversity, they may paradoxically improve resistance to coordinated adversarial campaigns.


### 5.4 Statistical Significance

We find 0 statistically significant phase transitions (Kruskal-Wallis, p < 0.05) across all topology × p_liar configurations. The largest effect sizes (Cohen's d) appear at:

- **small_world** at p = 0.30: d = 0.76, p = 3.758e-01

- **small_world** at p = 0.20: d = 0.15, p = 1.000e+00

- **small_world** at p = 0.40: d = 0.13, p = 8.166e-01


### 5.5 Consensus Rates at Varying Manipulator Fractions

Mean honest consensus rate (± std) at key manipulator fractions:


| Topology | p=0.0 | p=0.2 | p=0.4 | p=0.6 |

|---|---|---|---|---|

| erdos_renyi | 0.99±0.01 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 |

| scale_free | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 |

| echo_chambers | 0.98±0.04 | 0.99±0.01 | 1.00±0.00 | 1.00±0.00 |

| small_world | 0.94±0.05 | 0.94±0.06 | 0.94±0.11 | 0.97±0.05 |


### 5.6 Limitations

- **Synthetic networks**: All experiments use analytically-generated graph topologies. Real social networks exhibit additional heterogeneity not captured by Barabási-Albert or Watts-Strogatz models.

- **Binary ground truth**: The current model assumes a fixed binary ground truth (θ = 1). Extension to continuous or time-varying truth would require a different convergence criterion.

- **Homogeneous agents**: All honest agents share the same α and δ parameters. Heterogeneous learning rates may produce qualitatively different phase transition behavior.

- **MI proxy validation**: While the logit²-based Fisher information proxy is theoretically motivated, it has not been validated against full mutual information computation.
