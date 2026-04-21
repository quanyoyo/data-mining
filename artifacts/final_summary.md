# Final Project Summary

## Problem

Predict students at risk of dropout/failure using only the first 25% of course activity in OULAD.

## Best Model

- Best model: `full_enhanced__gradient_boosting`
- Test Accuracy: `0.8236`
- Test Precision: `0.8767`
- Test Recall: `0.7748`
- Test F1: `0.8226`
- Test ROC-AUC: `0.9043`

## Group-Aware Validation

- Mean F1 across module-presentation groups: `0.8065`
- Mean ROC-AUC across module-presentation groups: `0.8851`
- Mean Precision: `0.8382`
- Mean Recall: `0.7797`

## Feature Group Ablation

- `full_enhanced`: F1=`0.8053`, ROC-AUC=`0.8843`
- `demographic_plus_behavior`: F1=`0.7967`, ROC-AUC=`0.8762`
- `assessment_only`: F1=`0.7911`, ROC-AUC=`0.8542`
- `engagement_only`: F1=`0.7381`, ROC-AUC=`0.8197`
- `demographic_only`: F1=`0.6399`, ROC-AUC=`0.6525`

## Behavior Clusters

- Cluster `0`: students=`8203`, risk_rate=`0.9338`, submission_rate=`0.0332`, mean_score=`2.32`, mean_clicks=`58.04`
- Cluster `1`: students=`610`, risk_rate=`0.6246`, submission_rate=`0.9426`, mean_score=`72.76`, mean_clicks=`157.03`
- Cluster `3`: students=`18080`, risk_rate=`0.4283`, submission_rate=`0.9264`, mean_score=`73.44`, mean_clicks=`380.52`
- Cluster `2`: students=`5700`, risk_rate=`0.2498`, submission_rate=`0.9669`, mean_score=`80.57`, mean_clicks=`1609.11`

## Top Important Features

- `mean_score`: importance=`0.0803`
- `assessment_submission_rate`: importance=`0.0664`
- `code_module`: importance=`0.0169`
- `total_days_active`: importance=`0.0111`
- `std_score`: importance=`0.0062`
- `activity_trend`: importance=`0.0049`
- `mean_days_early_late`: importance=`0.0042`
- `code_presentation`: importance=`0.0038`
- `clicks_quiz`: importance=`0.0018`
- `imd_band`: importance=`0.0016`

## Data Mining Contributions

- Multi-table data integration from OULAD
- Early-window feature engineering
- Student behavior segmentation with clustering
- Predictive classification for early-risk detection
- Feature ablation analysis
- Group-aware validation for robust evaluation
- Model interpretation with permutation importance
