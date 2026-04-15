## Monte Carlo Approximation of TAWE Graph Embeddings
A research codebase for generating and evaluating **Topological Walk Embeddings (TAWE)** on synthetic graphs. The project investigates three research questions around exact vs. Monte Carlo approximation, variance reduction via importance sampling, and downstream clustering quality.

---

## Project Structure

```
project/
├── tawe/
│   ├── core.py                  # TAWE samplers (Exact, MC, IS variants, Control Variate)
│   └── __init__.py
├── utils/
│   ├── graphs.py                # Synthetic graph builders and node role assignments
│   ├── embeddings.py            # Vocab building, matrix conversion, cosine similarity
│   ├── metrics.py               # Jensen-Shannon divergence
│   ├── plots.py                 # All visualisation functions (RQ1, RQ2, RQ3)
│   └── process.py               # Subprocess timeout wrapper
├── rq1.py                       # RQ1: MC convergence and scaling analysis
├── rq2.py                       # RQ2: Importance sampling variance reduction
├── rq3.py                       # RQ3: Downstream clustering evaluation
├── graph_visualization.py       # Standalone graph role visualiser
├── config.py                    # All hyperparameters and constants
└── README.md
```

---

## Research Questions

### RQ1 — Baseline Reproduction & Convergence
*How well does Monte Carlo sampling approximate the exact TAWE distribution?*

**Run:**
```bash
python rq1.py
```
**Outputs** saved to `results/rq1/`:
- `rq1_js_divergence.png` — JS divergence vs. sample size
- `rq1_mse_decomposition.png` — Bias & variance decomposition
- `rq1_scaling_analysis.png` — Runtime: exact vs. MC
- `rq1_taw_explosion.png` — Unique walk patterns vs. walk length
- `run_log.txt` — Full console log

---

### RQ2 — Variance Reduction via Importance Sampling
*Can biased walk proposals reduce estimator variance compared to naive MC?*

**Run:**
```bash
python rq2.py
```
**Outputs** saved to `results/rq2/`:
- `rq2_vrf_variance_<graph_type>.png` — Per-role VRF and variance
- `rq2_vrf_summary.png` — Combined VRF across all graph types
- Graph role visualisations: `barabasi_albert.png`, `barbell.png`, `hierarchical.png`
- `run_log.txt` — Full console log

---

### RQ3 — Downstream Task Evaluation
*Does approximation quality translate to downstream clustering performance?*

**Run:**
```bash
python rq3.py
```
**Outputs** saved to `results/rq3/`:
- `rq3_clustering_convergence.png` — ARI, silhouette, cosine sim vs. sample size
- `barbell_graph.png` — Graph visualisation with role coloring
- `run_log.txt` — Full console log

---

## Configuration

All hyperparameters are centralised in `config.py`:

---

## Key Design Decisions

**Timeout handling.** Exact TAWE is run in a subprocess with a configurable timeout (default 90 s). If it times out, the experiment skips that configuration and logs it.

**CV train/test split.** Control Variate baselines are fitted on a held-out `fit_nodes` set (50% of eval nodes) and measured on a separate `measure_nodes` set, preventing leakage and ensuring fair comparison against other samplers.

**Stratified node sampling.** Evaluation nodes in RQ2 are sampled by degree quantile to ensure coverage of hub, connector, and periphery nodes rather than clustering in one structural role.

**Shared vocabulary.** In RQ3, exact and MC embedding matrices are built over a joint vocabulary so cosine similarity comparisons are column-aligned and fair.

---

## Dependencies

```
networkx
numpy
scikit-learn
matplotlib
```

Install with:
```bash
pip install networkx numpy scikit-learn matplotlib
```