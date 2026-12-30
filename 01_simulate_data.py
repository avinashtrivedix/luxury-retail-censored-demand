import numpy as np
import pandas as pd
# reproducibility
rng = np.random.default_rng(42)
N_WEEKS = 100
TRUE_LAMBDA = 3.2   # Secret true average weekly demand
# 1. Generate true customer demand (sparse luxury counts: 0, 1, 2, 3...)
true_demand = rng.poisson(lam=TRUE_LAMBDA, size=N_WEEKS)
# 2. Generate weekly store stock levels (tight luxury inventory: 2, 3, or 4 units)
stock_level = rng.choice([2, 3, 4], size=N_WEEKS, p=[0.35, 0.40, 0.25])
# 3. Observed sales are CAPPED by available stock (right-censoring)
observed_sales = np.minimum(true_demand, stock_level)
is_censored = (observed_sales == stock_level).astype(int)
df = pd.DataFrame({
    "week": np.arange(1, N_WEEKS + 1),
    "stock_level": stock_level,
    "true_demand": true_demand,
    "observed_sales": observed_sales,
    "is_censored": is_censored,
    "lost_sales": true_demand - observed_sales,
})
df.to_csv("simulated_luxury_sales.csv", index=False)
print("=== FIRST 10 WEEKS ===")
print(df.head(10).to_string(index=False))
print("\n=== SUMMARY ===")
print(f"True average demand (secret):    {df['true_demand'].mean():.3f} units/week")
print(f"Naive average (observed sales):  {df['observed_sales'].mean():.3f} units/week")
print(f"Stockout rate (censored weeks):  {df['is_censored'].mean()*100:.1f}%")
print(f"Total lost sales over 100 weeks: {df['lost_sales'].sum()} units")
