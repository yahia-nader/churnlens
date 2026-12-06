from churnlens import make_synthetic_churn_data, train_baseline

customers = make_synthetic_churn_data(n_samples=3000, random_state=123)
result = train_baseline(customers, threshold=0.40)

print("Evaluation metrics")
for name, value in result.metrics.items():
    print(f"{name:>16}: {value:.3f}")

print("\nHighest-risk examples")
print(result.predictions.sort_values("churn_probability", ascending=False).head(10))
