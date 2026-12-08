# IoT-IDS Model Comparison Report

**Model Bundle Size:** 8.77 MB

| Model | Accuracy | Precision | Recall | F1-Score | False Positive Rate | Zero-Day Recall | Latency (ms/flow) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 99.53% | 99.98% | 99.54% | 99.76% | 0.68% | 100.0% | 0.0005 |
| Isolation Forest | 97.64% | 99.99% | 97.60% | 98.78% | 0.52% | 99.4% | 0.0031 |
| Hybrid (RF + IF) | 99.54% | 99.98% | 99.54% | 99.76% | 0.68% | 100.0% | 0.0035 |

## Deployment Recommendation

Recommended Architecture: Two-Stage Hybrid (RF + IF) at the IoT Gateway/Edge.
- Random Forest achieves 0.998 F1 with 0.68% FPR on known attacks.
- Isolation Forest achieves 0.988 F1 with 0.52% FPR without needing attack labels.
- On unseen zero-day attacks, Random Forest recalled 100.0%, Isolation Forest recalled 99.4%, and Hybrid recalled 100.0% at 0.68% FPR.
- Pair the Hybrid engine with the WindowedAlertEngine (e.g., 3+ hits in 10s) and run in Shadow/Monitor mode before enabling automated blocking.
