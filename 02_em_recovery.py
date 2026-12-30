import numpy as np
import pandas as pd
from scipy.stats import poisson
import matplotlib.pyplot as plt

df = pd.read_csv("simulated_luxury_sales.csv")

def fit_censored_poisson_em(obs_sales, is_censored, tol=1e-6, max_iter=100):
    """Recovers true Poisson rate lambda from right-censored sales data."""
    lam = float(np.mean(obs_sales))  # Start at naive baseline
    history = [lam]

    for _ in range(max_iter):
        imputed = obs_sales.astype(float).copy()
        cens_mask = (is_censored == 1)

        if np.any(cens_mask):
            S = obs_sales[cens_mask]
            # Exact closed-form E[D | D >= S, lam]
            p_ge_S = poisson.sf(S - 1, lam)
            p_ge_S_minus_1 = poisson.sf(S - 2, lam)
            imputed[cens_mask] = lam * (p_ge_S_minus_1 / p_ge_S)

        # M-step: new lambda is the mean of observed + imputed demands
        new_lam = float(np.mean(imputed))
        history.append(new_lam)

        if abs(new_lam - lam) < tol:
            lam = new_lam
            break
        lam = new_lam

    return lam, history

# 1. Fit EM using ONLY observable data (never touching true_demand)
obs = df["observed_sales"].values
cens = df["is_censored"].values

lam_naive = obs.mean()
lam_em, em_history = fit_censored_poisson_em(obs, cens)
lam_true_sample = df["true_demand"].mean()

# 2. Bootstrap 95% Confidence Interval for honest uncertainty
rng = np.random.default_rng(42)
n = len(obs)
boot_lams = []
for _ in range(500):
    idx = rng.integers(0, n, size=n)
    b_lam, _ = fit_censored_poisson_em(obs[idx], cens[idx])
    boot_lams.append(b_lam)

ci_low, ci_high = np.percentile(boot_lams, [2.5, 97.5])

print("=== DEMAND RECOVERY RESULTS ===")
print(f"True underlying lambda (DGP):       3.200")
print(f"True sample mean (unobservable):    {lam_true_sample:.3f}")
print(f"Naive baseline (observed sales):    {lam_naive:.3f}  (Bias: {lam_naive - 3.2:+.3f})")
print(f"EM recovered lambda:                {lam_em:.3f}  (Bias: {lam_em - 3.2:+.3f})")
print(f"EM 95% Bootstrap CI:                [{ci_low:.3f}, {ci_high:.3f}]")
print(f"Converged in:                       {len(em_history) - 1} iterations")

# 3. Generate Figure 1: EM Convergence vs Naive & True
plt.figure(figsize=(7, 4.2))
plt.plot(range(len(em_history)), em_history, marker="o", linewidth=2, color="#1f4e79", label="EM Estimate ($\\hat{\\lambda}_{EM}$)")
plt.axhline(3.2, color="#2e7d32", linestyle="--", linewidth=1.8, label="True $\\lambda = 3.20$")
plt.axhline(lam_naive, color="#c62828", linestyle=":", linewidth=1.8, label=f"Naive Baseline ({lam_naive:.2f})")
plt.axhspan(ci_low, ci_high, color="#1f4e79", alpha=0.12, label=f"EM 95% Bootstrap CI [{ci_low:.2f}, {ci_high:.2f}]")
plt.title("EM Algorithm Recovery of Censored Luxury Demand", fontsize=12, fontweight="bold")
plt.xlabel("EM Iteration")
plt.ylabel("Estimated Weekly Demand Rate ($\\lambda$)")
plt.legend(frameon=True)
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("figures/fig1_em_convergence.png", dpi=300)
print("\nSaved chart to figures/fig1_em_convergence.png")
