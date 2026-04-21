# Senior Data Mining Upgrade

## What Changed

This project was strengthened from a standard predictive ML notebook into a more defensible data mining project with:

- behavior segmentation using unsupervised clustering
- group-aware validation by `module-presentation`
- feature group ablation study
- leakage-safe preprocessing with pipeline-based cross-validation
- permutation importance for model interpretation

The executable pipeline is in [enhanced_data_mining_pipeline.py](D:\Data Mining\enhanced_data_mining_pipeline.py).

## Why This Is Stronger

The original notebook already built a useful early-warning classifier. The upgraded version improves the data mining quality in four ways:

1. It does not rely only on supervised prediction.
   Behavioral clusters reveal meaningful student segments before modeling.

2. It tests generalization more realistically.
   Validation is performed across `module-presentation` groups instead of only random stratified splits.

3. It measures the contribution of each feature family.
   This turns the project from “best model wins” into an analysis of which data sources matter most.

4. It improves interpretability.
   Permutation importance highlights stable feature effects at the original feature level.

## Key Results

### Best supervised model

- Best model: `full_enhanced__gradient_boosting`
- Test Accuracy: `0.8236`
- Test F1: `0.8226`
- Test ROC-AUC: `0.9043`

### Group-aware validation

When validating across `module-presentation` groups:

- Mean F1: `0.8065`
- Mean ROC-AUC: `0.8851`

This is important because it shows the model still performs well when evaluated in a more realistic setting.

### Feature ablation

| Feature set | Group CV F1 | Group CV ROC-AUC |
| --- | ---: | ---: |
| `full_enhanced` | `0.8053` | `0.8843` |
| `demographic_plus_behavior` | `0.7967` | `0.8762` |
| `assessment_only` | `0.7911` | `0.8542` |
| `engagement_only` | `0.7381` | `0.8197` |
| `demographic_only` | `0.6399` | `0.6525` |

Interpretation:

- assessment signals are the strongest standalone predictors
- VLE engagement helps, but not as much as assessment behavior
- demographics alone are weak
- combining behavior, context, and demographics gives the best generalization

### Behavior clusters

The clustering step identified four early-course student behavior segments:

- Cluster `0`: very low engagement, very low submission rate, very high risk (`93.38%`)
- Cluster `1`: moderate engagement, decent submissions, medium-high risk (`62.46%`)
- Cluster `3`: solid engagement and assessment behavior, medium risk (`42.83%`)
- Cluster `2`: very high engagement and high scores, low risk (`24.98%`)

This is a strong data mining contribution because it produces interpretable student profiles, not just predictions.

## Most Important Features

Permutation importance ranked these features highest:

- `mean_score`
- `assessment_submission_rate`
- `code_module`
- `total_days_active`
- `std_score`
- `activity_trend`
- `mean_days_early_late`

This supports the core argument that early academic behavior is more predictive than static demographic information.

## Artifact Files

Generated outputs are stored in [artifacts](D:\Data Mining\artifacts):

- `cluster_silhouette_scores.csv`
- `behavior_cluster_profiles.csv`
- `enhanced_model_search_results.csv`
- `group_validation_results.csv`
- `feature_ablation_results.csv`
- `permutation_importance_top20.csv`
- `best_model_classification_report.csv`

## Recommended Presentation Angle

Use this framing in the final report:

- Problem: early identification of at-risk students using only the first 25% of course activity
- Data mining goal: extract actionable patterns from demographics, assessments, and online learning behavior
- Core methods: feature engineering, clustering, predictive classification, ablation analysis, group-aware validation
- Main finding: assessment behavior and early learning engagement are the strongest signals for dropout risk

## Run Command

```powershell
python enhanced_data_mining_pipeline.py
```
