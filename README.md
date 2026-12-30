# Recovering Censored Demand in Luxury Retail (EM + Newsvendor Optimization)

A first-principles statistical modeling and inventory optimization pipeline built around **XY Retail Data Sciences Group Open Problems 03 (Censored Demand Recovery) and 05 (Newsvendor Allocation)**.

When a luxury SKU sells out, point-of-sale data stops recording customer demand at the inventory cap. Treating observed sales as true demand systematically biases forecasts downward and triggers chronic under-ordering. This project recovers latent weekly demand from right-censored sales using a **Poisson Expectation-Maximization (EM) algorithm**—quantified with a **500-iteration nonparametric bootstrap**—and translates the recovered distribution into an optimal weekly order via the **Newsvendor critical ratio**.

---

## Key Results Summary

Simulated single-SKU, single-store luxury history (`N = 100` weeks, starting stock drawn from `{2, 3, 4}` units with probabilities `[0.35, 0.40, 0.25]`, **58.0% stockout rate**, **88 unobserved lost sales**):

| Policy | Demand Rate ($\lambda$) | Recommended Order ($Q^*$) | $P(D \le Q^*)$ | Stockout Prob. (True DGP) | Fill Rate | Expected Profit / Week | Regret vs. Oracle |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive (observed sales)** | 2.270 | 3 | 0.805 | 39.7% | 75.3% | INR 156,732 | −INR 15,773 |
| **EM 95% CI Low** | 2.676 | 4 | 0.867 | 21.9% | 87.7% | INR 172,505 | INR 0 |
| **EM (recovered)** | **3.074** | **4** | 0.803 | **21.9%** | **87.7%** | **INR 172,505** | **INR 0** |
| **Oracle (true DGP)** | 3.200 | 4 | 0.781 | 21.9% | 87.7% | INR 172,505 | INR 0 |
| **EM 95% CI High** | 3.463 | 5 | 0.862 | 10.5% | 94.5% | INR 172,250 | −INR 255 |

* **Bias reduction:** EM lowered estimation bias versus the unobservable true rate (`3.200`) from **−0.930 (−29.1%)** down to **−0.126 (−3.9%)**—an **86.5% reduction**—in **14 iterations**, landing within `0.076` units of the true 100-week sample mean (`3.150`).
* **Calibrated uncertainty:** The 500-resample bootstrap 95% CI (`[2.676, 3.463]`) spans both `3.150` and `3.200` while excluding the naive baseline (`2.270`).
* **Decision impact:** Under flagship luxury economics (Price = INR 100,000, Cost = INR 30,000, Salvage = INR 10,000), EM recovered the exact oracle order (`Q* = 4`), lifting expected profit by **INR 15,773/week (+10.1%)**—or **INR 820,208/year** for one SKU in one store—and remained within INR 255/week of optimal across the entire 95% CI.
* **Monte Carlo check (10,000 future weeks):** Simulated average profit closely matched analytical expectations (`INR 156,729/wk` at `Q* = 3` vs. `INR 171,946/wk` at `Q* = 4`).

---

## Methodology

### 1. Right-Censored Data-Generating Process (`01_simulate_data.py`)
True weekly demand follows $D_t \sim \text{Poisson}(\lambda = 3.2)$, capped by starting inventory $S_t \in \{2, 3, 4\}$. Observed sales are $Y_t = \min(D_t, S_t)$, with censoring indicator $c_t = \mathbb{1}(Y_t = S_t)$ (conservatively flagging exact sell-outs as censored, matching real POS data). The algorithm never accesses `true_demand` or `lost_sales`.

### 2. Closed-Form Poisson EM (`02_em_recovery.py`)
Initialized at the naive observed mean $\hat{\lambda}^{(0)} = \bar{Y}$, each iteration alternates:

* **E-step (censored weeks only, $c_t = 1$):** Replace the capped sales count with the exact conditional expectation:
  $$E[D_t \mid D_t \ge S_t, \lambda] = \lambda \cdot \frac{P(D \ge S_t - 1)}{P(D \ge S_t)}$$
* **M-step:** Update $\lambda$ to the sample mean across exact uncensored weeks and imputed censored weeks until $\vert{}\lambda^{(k+1)} - \lambda^{(k)}\vert{} < 10^{-6}$.

![EM Algorithm Convergence](figures/fig1_em_convergence.png)

### 3. Newsvendor Order Rule (`03_newsvendor_backtest.py`)
With underage cost $c_u = \text{Price} - \text{Cost} = \text{INR } 70{,}000$ and overage cost $c_o = \text{Cost} - \text{Salvage} = \text{INR } 20{,}000$, the critical ratio is:

$$CR = \frac{c_u}{c_u + c_o} = \frac{70{,}000}{90{,}000} \approx 0.7778$$

The optimal order $Q^*$ is the smallest integer satisfying $P(D \le Q^*) \ge 0.7778$ under the estimated Poisson distribution. Because lost luxury margin costs 3.5× more than an unsold unit, the profit curve penalizes under-ordering far more steeply than over-ordering.

![Newsvendor Weekly Profit Curve](figures/fig2_newsvendor_profit.png)

---

## Assumptions & Known Limitations

* **Stationary Poisson arrivals:** Assumes mean equals variance ($\text{Var}[D] = \mathbb{E}[D]$) and constant weekly rate. Real luxury demand often exhibits **overdispersion** (variance > mean) and seasonality; extending the estimator to a censored Negative Binomial or Hierarchical Bayes model would widen tail quantiles appropriately.
* **No price-demand endogeneity or cross-SKU substitution:** Treats retail price as fixed and assumes stockouts do not shift demand to neighboring sizes or styles.
* **Independent weeks:** Ignores inventory carryover between weeks (single-period Newsvendor formulation).
* **Single-SKU scope:** Demonstrates the core statistical estimator and payoff mechanism; production rollout across stores requires empirical Bayes shrinkage for ultra-sparse or newly launched styles.

---

## Repository Structure

```text
luxury-retail-censored-demand/
├── 01_simulate_data.py        # Simulates 100 weeks of censored luxury SKU sales (seed=42)
├── 02_em_recovery.py          # Closed-form Poisson EM + 500-iteration bootstrap CI
├── 03_newsvendor_backtest.py  # Newsvendor policy, analytical evaluation & 10k-wk Monte Carlo
├── simulated_luxury_sales.csv # Generated synthetic dataset
├── newsvendor_results.csv     # Exact profit, stockout prob. & fill rate for Q = 1..8
├── figures/
│   ├── fig1_em_convergence.png
│   └── fig2_newsvendor_profit.png
└── README.md
```

---

## Reproduce Locally

```bash
git clone [https://github.com/avinashtrivedix/luxury-retail-censored-demand.git](https://github.com/avinashtrivedix/luxury-retail-censored-demand.git)
cd luxury-retail-censored-demand
pip install numpy pandas scipy matplotlib

python 01_simulate_data.py
python 02_em_recovery.py
python 03_newsvendor_backtest.py
```

All random number generators use fixed seeds (`default_rng(42)` for simulation and bootstrap; `default_rng(123)` for the 10,000-week validation check) for exact reproducibility.

---

## Author

**Avinash Trivedi** — M.Sc. Data Science & AI, BITS Pilani Digital  
GitHub: [@avinashtrivedix](https://github.com/avinashtrivedix)
