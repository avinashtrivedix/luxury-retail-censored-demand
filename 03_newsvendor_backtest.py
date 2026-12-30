import numpy as np
import pandas as pd
from scipy.stats import poisson
import matplotlib.pyplot as plt

df = pd.read_csv("simulated_luxury_sales.csv")
obs = df["observed_sales"].values
cens = df["is_censored"].values

# Re-run EM so this script is completely self-contained
def fit_censored_poisson_em(obs_sales, is_censored, tol=1e-6, max_iter=100):
    lam = float(np.mean(obs_sales))
    for _ in range(max_iter):
        imputed = obs_sales.astype(float).copy()
        cens_mask = (is_censored == 1)
        if np.any(cens_mask):
            S = obs_sales[cens_mask]
            imputed[cens_mask] = lam * (poisson.sf(S - 2, lam) / poisson.sf(S - 1, lam))
        new_lam = float(np.mean(imputed))
        if abs(new_lam - lam) < tol:
            return new_lam
        lam = new_lam
    return lam

TRUE_LAMBDA = 3.2
lam_naive = float(np.mean(obs))
lam_em = fit_censored_poisson_em(obs, cens)

rng_boot = np.random.default_rng(42)
boot_lams = [
    fit_censored_poisson_em(obs[idx], cens[idx])
    for idx in (rng_boot.integers(0, len(obs), size=len(obs)) for _ in range(500))
]
ci_low, ci_high = np.percentile(boot_lams, [2.5, 97.5])

# 1. Luxury jacket unit economics (INR)
PRICE = 100_000    # Full-price selling price
COST = 30_000      # Landed cost per unit
SALVAGE = 10_000   # End-of-season clearance value
c_u = PRICE - COST     # Underage cost (lost margin): 70,000
c_o = COST - SALVAGE   # Overage cost (unsold loss): 20,000
CR = c_u / (c_u + c_o) # Critical ratio: 7/9 = 0.7778

# 2. Recommended weekly order Q* under each demand estimate
policies = [
    ("Naive (observed)", lam_naive),
    ("EM 95% CI Low", ci_low),
    ("EM (recovered)", lam_em),
    ("Oracle (true DGP)", TRUE_LAMBDA),
    ("EM 95% CI High", ci_high),
]

print(f"Critical Ratio: {CR:.4f} (c_u={c_u:,}, c_o={c_o:,})\n")
print("=== RECOMMENDED WEEKLY ORDER QUANTITY (Q*) ===")
policy_q = {}
for name, lam in policies:
    q_star = int(poisson.ppf(CR, lam))
    policy_q[name] = q_star
    print(f"{name:20s} | lambda={lam:.3f} | Q*={q_star} | P(D<=Q*)={poisson.cdf(q_star, lam):.3f}")

# 3. Exact expected profit & service metrics under true Poisson(3.2)
ks = np.arange(0, 30)
pmf = poisson.pmf(ks, TRUE_LAMBDA)

rows = []
for Q in range(1, 9):
    sold = np.minimum(ks, Q)
    leftover = np.maximum(Q - ks, 0)
    exp_profit = float(np.sum(pmf * (sold * PRICE + leftover * SALVAGE - Q * COST)))
    stockout_prob = float(poisson.sf(Q, TRUE_LAMBDA))
    fill_rate = float(np.sum(pmf * sold) / TRUE_LAMBDA)
    rows.append((Q, exp_profit, stockout_prob, fill_rate))

results_df = pd.DataFrame(rows, columns=["Q", "exact_profit", "stockout_prob", "fill_rate"])
results_df.to_csv("newsvendor_results.csv", index=False)

# 10,000-week Monte Carlo sanity check
rng_sim = np.random.default_rng(123)
future_demand = rng_sim.poisson(lam=TRUE_LAMBDA, size=10_000)

q_naive = policy_q["Naive (observed)"]
q_em = policy_q["EM (recovered)"]

def sim_profit(Q):
    sold = np.minimum(future_demand, Q)
    leftover = np.maximum(Q - future_demand, 0)
    return float(np.mean(sold * PRICE + leftover * SALVAGE - Q * COST))

print("\n=== EXACT EVALUATION UNDER TRUE DEMAND (Poisson 3.2) ===")
for _, r in results_df.iterrows():
    print(f"Q={int(r.Q)} | E[Profit]=INR {r.exact_profit:,.0f}/wk | "
          f"Stockout={r.stockout_prob*100:4.1f}% | Fill Rate={r.fill_rate*100:5.1f}%")

p_naive = results_df.loc[results_df.Q == q_naive, "exact_profit"].values[0]
p_em = results_df.loc[results_df.Q == q_em, "exact_profit"].values[0]
diff = p_em - p_naive

print("\n=== BUSINESS IMPACT (EM vs NAIVE) ===")
print(f"Naive Q*={q_naive}: INR {p_naive:,.0f}/wk (10k-wk sim: INR {sim_profit(q_naive):,.0f}/wk)")
print(f"EM    Q*={q_em}: INR {p_em:,.0f}/wk (10k-wk sim: INR {sim_profit(q_em):,.0f}/wk)")
print(f"Weekly profit lift:  INR {diff:,.0f} ({diff / p_naive * 100:+.1f}%)")
print(f"52-week lift (1 SKU, 1 store): INR {diff * 52:,.0f}")

# 4. Figure 2: Expected Profit Curve & Stockout Risk
fig, ax1 = plt.subplots(figsize=(7.2, 4.4))
qs = results_df["Q"].values
profits_k = results_df["exact_profit"].values / 1000.0

ax1.plot(qs, profits_k, marker="o", linewidth=2.2, color="#1f4e79", label="Expected Weekly Profit")
ax1.scatter([q_naive], [p_naive / 1000.0], s=140, color="#c62828", zorder=5,
            label=f"Naive Order (Q*={q_naive}): INR {p_naive/1000:.1f}k")
ax1.scatter([q_em], [p_em / 1000.0], s=140, color="#2e7d32", zorder=5,
            label=f"EM / Oracle Order (Q*={q_em}): INR {p_em/1000:.1f}k")

# Annotate the INR lift
ax1.annotate(f"+INR {diff/1000:.1f}k / wk\n(+{diff/p_naive*100:.1f}%)",
             xy=(q_em, p_em / 1000.0), xytext=(q_em + 0.55, p_em / 1000.0 - 24),
             arrowprops=dict(arrowstyle="->", color="#2e7d32", lw=1.4),
             fontsize=9.5, fontweight="bold", color="#2e7d32")

ax1.set_title("Newsvendor Weekly Profit Under True Demand ($\\lambda = 3.2$)", fontsize=12, fontweight="bold")
ax1.set_xlabel("Weekly Order Quantity ($Q$ units)")
ax1.set_ylabel("Expected Weekly Profit (INR thousands)", color="#1f4e79")
ax1.set_xticks(qs)
ax1.grid(alpha=0.25)

# Secondary axis: stockout probability
ax2 = ax1.twinx()
ax2.plot(qs, results_df["stockout_prob"].values * 100, linestyle="--", marker="s",
         markersize=4.5, color="#ef6c00", alpha=0.85, label="Stockout Probability (%)")
ax2.set_ylabel("Stockout Probability (%)", color="#ef6c00")
ax2.set_ylim(0, 100)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower center", fontsize=8.5, frameon=True)

fig.tight_layout()
fig.savefig("figures/fig2_newsvendor_profit.png", dpi=300)
print("\nSaved chart to figures/fig2_newsvendor_profit.png")
