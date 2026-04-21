from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset"
ARTIFACT_DIR = ROOT / "artifacts"


def load_data(data_dir: Path) -> Dict[str, pd.DataFrame]:
    return {
        "student_info": pd.read_csv(data_dir / "studentInfo.csv"),
        "courses": pd.read_csv(data_dir / "courses.csv"),
        "assessments": pd.read_csv(data_dir / "assessments.csv"),
        "student_assessment": pd.read_csv(data_dir / "studentAssessment.csv"),
        "student_registration": pd.read_csv(data_dir / "studentRegistration.csv"),
        "student_vle": pd.read_csv(data_dir / "studentVle.csv"),
        "vle": pd.read_csv(data_dir / "vle.csv"),
    }


def engineer_features(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    student_info = data["student_info"].copy()
    courses = data["courses"].copy()
    assessments = data["assessments"].copy()
    student_assessment = data["student_assessment"].copy()
    student_registration = data["student_registration"].copy()
    student_vle = data["student_vle"].copy()
    vle = data["vle"].copy()

    courses = courses.rename(columns={"module_presentation_length": "length"})
    courses["cutoff_25pct"] = (courses["length"] * 0.25).astype(int)

    demo_cols = [
        "code_module",
        "code_presentation",
        "id_student",
        "gender",
        "region",
        "highest_education",
        "imd_band",
        "age_band",
        "num_of_prev_attempts",
        "studied_credits",
        "disability",
        "final_result",
    ]
    df = student_info[demo_cols].copy()
    df["imd_band"] = df["imd_band"].fillna("Unknown").replace("", "Unknown")
    df["is_at_risk"] = df["final_result"].isin(["Withdrawn", "Fail"]).astype(int)

    registration = student_registration[
        ["code_module", "code_presentation", "id_student", "date_registration"]
    ].copy()
    registration["date_registration"] = pd.to_numeric(
        registration["date_registration"], errors="coerce"
    )

    assess_full = student_assessment.merge(
        assessments[
            ["id_assessment", "code_module", "code_presentation", "date", "weight"]
        ],
        on="id_assessment",
        how="left",
    ).merge(
        courses[["code_module", "code_presentation", "cutoff_25pct"]],
        on=["code_module", "code_presentation"],
        how="left",
    )
    assess_full["date"] = pd.to_numeric(assess_full["date"], errors="coerce")
    assess_full["date_submitted"] = pd.to_numeric(
        assess_full["date_submitted"], errors="coerce"
    )
    assess_full["score"] = pd.to_numeric(assess_full["score"], errors="coerce")
    assess_early = assess_full[assess_full["date"] <= assess_full["cutoff_25pct"]].copy()
    assess_early["days_early_late"] = (
        assess_early["date_submitted"] - assess_early["date"]
    )
    assess_early["is_late"] = (assess_early["days_early_late"] > 0).astype(int)

    expected_counts = (
        assessments.merge(
            courses[["code_module", "code_presentation", "cutoff_25pct"]],
            on=["code_module", "code_presentation"],
            how="left",
        )
        .assign(date=lambda x: pd.to_numeric(x["date"], errors="coerce"))
        .query("date <= cutoff_25pct")
        .groupby(["code_module", "code_presentation"])
        .size()
        .reset_index(name="num_assessments_expected")
    )

    assess_agg = (
        assess_early.groupby(["code_module", "code_presentation", "id_student"])
        .agg(
            num_assessments_submitted=("score", "count"),
            mean_score=("score", "mean"),
            std_score=("score", "std"),
            mean_days_early_late=("days_early_late", "mean"),
            num_late_submissions=("is_late", "sum"),
            is_banked_any=("is_banked", "max"),
        )
        .reset_index()
    )
    assess_agg["std_score"] = assess_agg["std_score"].fillna(0)
    assess_agg = assess_agg.merge(
        expected_counts, on=["code_module", "code_presentation"], how="left"
    )
    assess_agg["assessment_submission_rate"] = (
        assess_agg["num_assessments_submitted"]
        / assess_agg["num_assessments_expected"]
    ).clip(upper=1.0)

    vle_early = student_vle.merge(
        courses[["code_module", "code_presentation", "cutoff_25pct"]],
        on=["code_module", "code_presentation"],
        how="left",
    )
    vle_early = vle_early[vle_early["date"] <= vle_early["cutoff_25pct"]].copy()

    vle_agg = (
        vle_early.groupby(["code_module", "code_presentation", "id_student"])
        .agg(
            total_clicks=("sum_click", "sum"),
            total_days_active=("date", "nunique"),
            num_distinct_materials=("id_site", "nunique"),
            first_activity_date=("date", "min"),
            last_activity_date=("date", "max"),
        )
        .reset_index()
    )
    vle_agg["mean_clicks_per_day"] = (
        vle_agg["total_clicks"] / vle_agg["total_days_active"]
    )

    vle_early_typed = vle_early.merge(
        vle[["id_site", "activity_type"]], on="id_site", how="left"
    )
    top_activities = vle_early_typed["activity_type"].value_counts().head(6).index.tolist()
    vle_activity_pivot = (
        vle_early_typed[vle_early_typed["activity_type"].isin(top_activities)]
        .groupby(
            ["code_module", "code_presentation", "id_student", "activity_type"]
        )["sum_click"]
        .sum()
        .unstack(fill_value=0)
        .reset_index()
    )
    vle_activity_pivot = vle_activity_pivot.rename(
        columns={
            col: f"clicks_{col}"
            for col in vle_activity_pivot.columns
            if col not in {"code_module", "code_presentation", "id_student"}
        }
    )

    trend = vle_early.merge(
        courses[["code_module", "code_presentation", "cutoff_25pct"]],
        on=["code_module", "code_presentation"],
        how="left",
        suffixes=("", "_dup"),
    )
    if "cutoff_25pct_dup" in trend.columns:
        trend = trend.drop(columns=["cutoff_25pct_dup"])
    trend["half"] = np.where(
        trend["date"] <= trend["cutoff_25pct"] / 2, "first_half", "second_half"
    )
    trend = (
        trend.groupby(["code_module", "code_presentation", "id_student", "half"])[
            "sum_click"
        ]
        .sum()
        .unstack(fill_value=0)
        .reset_index()
    )
    if "first_half" not in trend.columns:
        trend["first_half"] = 0
    if "second_half" not in trend.columns:
        trend["second_half"] = 0
    trend["activity_trend"] = trend["second_half"] - trend["first_half"]
    vle_trend = trend[
        ["code_module", "code_presentation", "id_student", "activity_trend"]
    ]

    merge_keys = ["code_module", "code_presentation", "id_student"]
    df = (
        df.merge(registration, on=merge_keys, how="left")
        .merge(assess_agg, on=merge_keys, how="left")
        .merge(vle_agg, on=merge_keys, how="left")
        .merge(vle_activity_pivot, on=merge_keys, how="left")
        .merge(vle_trend, on=merge_keys, how="left")
    )

    fill_zero_cols = [
        "num_assessments_submitted",
        "mean_score",
        "std_score",
        "mean_days_early_late",
        "num_late_submissions",
        "is_banked_any",
        "num_assessments_expected",
        "assessment_submission_rate",
        "total_clicks",
        "total_days_active",
        "num_distinct_materials",
        "mean_clicks_per_day",
        "activity_trend",
    ]
    fill_zero_cols.extend([col for col in df.columns if col.startswith("clicks_")])
    for col in fill_zero_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    df["first_activity_date"] = df["first_activity_date"].fillna(-999)
    df["last_activity_date"] = df["last_activity_date"].fillna(-999)
    df["date_registration"] = df["date_registration"].fillna(
        df["date_registration"].median()
    )
    df["module_presentation"] = (
        df["code_module"].astype(str) + "_" + df["code_presentation"].astype(str)
    )
    return df


def add_behavior_segments(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    behavior_features = [
        "assessment_submission_rate",
        "mean_score",
        "mean_days_early_late",
        "total_clicks",
        "total_days_active",
        "num_distinct_materials",
        "mean_clicks_per_day",
        "activity_trend",
    ]
    segment_df = df[behavior_features].copy()
    scaler = StandardScaler()
    X_segment = scaler.fit_transform(segment_df)

    silhouette_rows = []
    best_k = 2
    best_score = -1.0
    for n_clusters in range(2, 7):
        model = KMeans(
            n_clusters=n_clusters, n_init=20, random_state=RANDOM_STATE
        )
        labels = model.fit_predict(X_segment)
        score = silhouette_score(X_segment, labels)
        silhouette_rows.append(
            {"n_clusters": n_clusters, "silhouette_score": round(score, 4)}
        )
        if score > best_score:
            best_score = score
            best_k = n_clusters

    final_model = KMeans(n_clusters=best_k, n_init=20, random_state=RANDOM_STATE)
    df["behavior_cluster"] = final_model.fit_predict(X_segment).astype(str)

    cluster_profile = (
        df.groupby("behavior_cluster")
        .agg(
            student_count=("id_student", "size"),
            risk_rate=("is_at_risk", "mean"),
            mean_submission_rate=("assessment_submission_rate", "mean"),
            mean_score=("mean_score", "mean"),
            mean_clicks=("total_clicks", "mean"),
            mean_days_active=("total_days_active", "mean"),
            mean_activity_trend=("activity_trend", "mean"),
        )
        .reset_index()
        .sort_values("risk_rate", ascending=False)
    )

    return pd.DataFrame(silhouette_rows), cluster_profile


def build_feature_blocks(df: pd.DataFrame) -> Dict[str, List[str]]:
    demographic = [
        "gender",
        "region",
        "highest_education",
        "imd_band",
        "age_band",
        "num_of_prev_attempts",
        "studied_credits",
        "disability",
    ]
    registration = ["date_registration"]
    assessment = [
        "num_assessments_submitted",
        "mean_score",
        "std_score",
        "mean_days_early_late",
        "num_late_submissions",
        "is_banked_any",
        "num_assessments_expected",
        "assessment_submission_rate",
    ]
    vle_basic = [
        "total_clicks",
        "total_days_active",
        "num_distinct_materials",
        "mean_clicks_per_day",
        "activity_trend",
    ]
    vle_by_type = [col for col in df.columns if col.startswith("clicks_")]
    contextual = ["code_module", "code_presentation", "behavior_cluster"]

    return {
        "demographic_only": demographic,
        "assessment_only": assessment,
        "engagement_only": vle_basic + vle_by_type,
        "demographic_plus_behavior": demographic + registration + assessment + vle_basic + vle_by_type,
        "full_enhanced": demographic
        + registration
        + assessment
        + vle_basic
        + vle_by_type
        + contextual,
    }


def build_preprocessor(feature_list: List[str]) -> Tuple[ColumnTransformer, List[str], List[str]]:
    categorical_cols = [
        col
        for col in feature_list
        if col
        in {
            "gender",
            "region",
            "highest_education",
            "imd_band",
            "age_band",
            "disability",
            "code_module",
            "code_presentation",
            "behavior_cluster",
        }
    ]
    numeric_cols = [col for col in feature_list if col not in categorical_cols]

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, categorical_cols),
            ("numeric", numeric_pipeline, numeric_cols),
        ],
        remainder="drop",
    )
    return preprocessor, categorical_cols, numeric_cols


def evaluate_models(
    df: pd.DataFrame, feature_blocks: Dict[str, List[str]]
) -> Tuple[pd.DataFrame, pd.DataFrame, str, GridSearchCV, List[str]]:
    target = df["is_at_risk"]
    group_labels = df["module_presentation"]

    X_train, X_test, y_train, y_test, group_train, group_test = train_test_split(
        df,
        target,
        group_labels,
        test_size=0.2,
        stratify=target,
        random_state=RANDOM_STATE,
    )

    model_configs = {
        "logistic_regression": {
            "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            "params": {
                "classifier__C": [0.1, 1.0, 3.0],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "random_forest": {
            "estimator": RandomForestClassifier(
                random_state=RANDOM_STATE, n_jobs=-1
            ),
            "params": {
                "classifier__n_estimators": [150, 250],
                "classifier__max_depth": [8, None],
                "classifier__min_samples_leaf": [1, 3],
            },
        },
        "gradient_boosting": {
            "estimator": GradientBoostingClassifier(random_state=RANDOM_STATE),
            "params": {
                "classifier__n_estimators": [100, 150],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_depth": [2, 3],
            },
        },
    }

    feature_candidates = {
        "demographic_plus_behavior": feature_blocks["demographic_plus_behavior"],
        "full_enhanced": feature_blocks["full_enhanced"],
    }

    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
    search_rows = []
    best_name = ""
    best_score = -1.0
    best_search = None
    best_features: List[str] = []

    for feature_set_name, feature_list in feature_candidates.items():
        preprocessor, _, _ = build_preprocessor(feature_list)
        X_train_view = X_train[feature_list]
        for model_name, config in model_configs.items():
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("classifier", clone(config["estimator"])),
                ]
            )
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=config["params"],
                scoring="f1",
                cv=cv,
                n_jobs=-1,
                refit=True,
            )
            search.fit(X_train_view, y_train)
            y_pred = search.predict(X_test[feature_list])
            y_proba = search.predict_proba(X_test[feature_list])[:, 1]
            row = {
                "feature_set": feature_set_name,
                "model": model_name,
                "cv_f1": round(search.best_score_, 4),
                "test_accuracy": round(accuracy_score(y_test, y_pred), 4),
                "test_precision": round(precision_score(y_test, y_pred), 4),
                "test_recall": round(recall_score(y_test, y_pred), 4),
                "test_f1": round(f1_score(y_test, y_pred), 4),
                "test_roc_auc": round(roc_auc_score(y_test, y_proba), 4),
                "best_params": str(search.best_params_),
            }
            search_rows.append(row)
            if row["test_f1"] > best_score:
                best_score = row["test_f1"]
                best_name = f"{feature_set_name}__{model_name}"
                best_search = search
                best_features = feature_list

    search_results = pd.DataFrame(search_rows).sort_values(
        ["test_f1", "test_roc_auc"], ascending=False
    )

    if best_search is None:
        raise RuntimeError("Model search failed to produce a best estimator.")

    group_cv = GroupKFold(n_splits=5)
    group_scores = cross_validate(
        best_search.best_estimator_,
        df[best_features],
        target,
        groups=group_labels,
        cv=group_cv,
        scoring={
            "f1": "f1",
            "roc_auc": "roc_auc",
            "precision": "precision",
            "recall": "recall",
        },
        n_jobs=-1,
    )
    group_results = pd.DataFrame(
        {
            "fold": np.arange(1, len(group_scores["test_f1"]) + 1),
            "f1": np.round(group_scores["test_f1"], 4),
            "roc_auc": np.round(group_scores["test_roc_auc"], 4),
            "precision": np.round(group_scores["test_precision"], 4),
            "recall": np.round(group_scores["test_recall"], 4),
        }
    )
    group_results.loc["mean"] = {
        "fold": "mean",
        "f1": round(group_results["f1"].mean(), 4),
        "roc_auc": round(group_results["roc_auc"].mean(), 4),
        "precision": round(group_results["precision"].mean(), 4),
        "recall": round(group_results["recall"].mean(), 4),
    }

    y_pred_best = best_search.predict(X_test[best_features])
    report = classification_report(y_test, y_pred_best, output_dict=True)
    report_df = pd.DataFrame(report).transpose().round(4)
    report_df["best_model"] = best_name
    report_df["train_group_count"] = group_train.nunique()
    report_df["test_group_count"] = group_test.nunique()
    report_df["train_rows"] = len(X_train)
    report_df["test_rows"] = len(X_test)
    report_df.to_csv(ARTIFACT_DIR / "best_model_classification_report.csv", index=True)

    return search_results, group_results, best_name, best_search, best_features


def run_ablation_study(
    df: pd.DataFrame, feature_blocks: Dict[str, List[str]]
) -> pd.DataFrame:
    rows = []
    groups = df["module_presentation"]
    y = df["is_at_risk"]

    for feature_set_name, feature_list in feature_blocks.items():
        preprocessor, _, _ = build_preprocessor(feature_list)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", GradientBoostingClassifier(random_state=RANDOM_STATE)),
            ]
        )
        scores = cross_validate(
            pipeline,
            df[feature_list],
            y,
            groups=groups,
            cv=GroupKFold(n_splits=5),
            scoring={"f1": "f1", "roc_auc": "roc_auc"},
            n_jobs=-1,
        )
        rows.append(
            {
                "feature_set": feature_set_name,
                "group_cv_f1_mean": round(scores["test_f1"].mean(), 4),
                "group_cv_f1_std": round(scores["test_f1"].std(), 4),
                "group_cv_roc_auc_mean": round(scores["test_roc_auc"].mean(), 4),
            }
        )

    return pd.DataFrame(rows).sort_values("group_cv_f1_mean", ascending=False)


def compute_permutation_importance(
    df: pd.DataFrame, best_search: GridSearchCV, best_features: List[str]
) -> pd.DataFrame:
    X_train, X_test, y_train, y_test = train_test_split(
        df[best_features],
        df["is_at_risk"],
        test_size=0.2,
        stratify=df["is_at_risk"],
        random_state=RANDOM_STATE,
    )
    best_search.best_estimator_.fit(X_train, y_train)
    importance = permutation_importance(
        best_search.best_estimator_,
        X_test,
        y_test,
        n_repeats=8,
        scoring="f1",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    feature_names = best_features
    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    return importance_df


def save_artifacts(
    silhouette_df: pd.DataFrame,
    cluster_profile: pd.DataFrame,
    model_results: pd.DataFrame,
    group_results: pd.DataFrame,
    ablation_results: pd.DataFrame,
    importance_df: pd.DataFrame,
) -> None:
    ARTIFACT_DIR.mkdir(exist_ok=True)
    silhouette_df.to_csv(ARTIFACT_DIR / "cluster_silhouette_scores.csv", index=False)
    cluster_profile.to_csv(ARTIFACT_DIR / "behavior_cluster_profiles.csv", index=False)
    model_results.to_csv(ARTIFACT_DIR / "enhanced_model_search_results.csv", index=False)
    group_results.to_csv(ARTIFACT_DIR / "group_validation_results.csv", index=False)
    ablation_results.to_csv(ARTIFACT_DIR / "feature_ablation_results.csv", index=False)
    importance_df.head(20).to_csv(
        ARTIFACT_DIR / "permutation_importance_top20.csv", index=False
    )


def build_summary_markdown(
    best_name: str,
    model_results: pd.DataFrame,
    cluster_profile: pd.DataFrame,
    ablation_results: pd.DataFrame,
    group_results: pd.DataFrame,
    importance_df: pd.DataFrame,
) -> str:
    best_row = model_results.iloc[0]
    group_mean = group_results[group_results["fold"] == "mean"].iloc[0]

    lines = [
        "# Final Project Summary",
        "",
        "## Problem",
        "",
        "Predict students at risk of dropout/failure using only the first 25% of course activity in OULAD.",
        "",
        "## Best Model",
        "",
        f"- Best model: `{best_name}`",
        f"- Test Accuracy: `{best_row['test_accuracy']}`",
        f"- Test Precision: `{best_row['test_precision']}`",
        f"- Test Recall: `{best_row['test_recall']}`",
        f"- Test F1: `{best_row['test_f1']}`",
        f"- Test ROC-AUC: `{best_row['test_roc_auc']}`",
        "",
        "## Group-Aware Validation",
        "",
        f"- Mean F1 across module-presentation groups: `{group_mean['f1']}`",
        f"- Mean ROC-AUC across module-presentation groups: `{group_mean['roc_auc']}`",
        f"- Mean Precision: `{group_mean['precision']}`",
        f"- Mean Recall: `{group_mean['recall']}`",
        "",
        "## Feature Group Ablation",
        "",
    ]

    for _, row in ablation_results.iterrows():
        lines.append(
            f"- `{row['feature_set']}`: F1=`{row['group_cv_f1_mean']}`, ROC-AUC=`{row['group_cv_roc_auc_mean']}`"
        )

    lines.extend(
        [
            "",
            "## Behavior Clusters",
            "",
        ]
    )

    for _, row in cluster_profile.iterrows():
        lines.append(
            "- "
            f"Cluster `{row['behavior_cluster']}`: students=`{int(row['student_count'])}`, "
            f"risk_rate=`{row['risk_rate']:.4f}`, submission_rate=`{row['mean_submission_rate']:.4f}`, "
            f"mean_score=`{row['mean_score']:.2f}`, mean_clicks=`{row['mean_clicks']:.2f}`"
        )

    lines.extend(
        [
            "",
            "## Top Important Features",
            "",
        ]
    )

    for _, row in importance_df.head(10).iterrows():
        lines.append(
            f"- `{row['feature']}`: importance=`{row['importance_mean']:.4f}`"
        )

    lines.extend(
        [
            "",
            "## Data Mining Contributions",
            "",
            "- Multi-table data integration from OULAD",
            "- Early-window feature engineering",
            "- Student behavior segmentation with clustering",
            "- Predictive classification for early-risk detection",
            "- Feature ablation analysis",
            "- Group-aware validation for robust evaluation",
            "- Model interpretation with permutation importance",
            "",
        ]
    )

    return "\n".join(lines)


def main() -> None:
    ARTIFACT_DIR.mkdir(exist_ok=True)
    data = load_data(DATA_DIR)
    df = engineer_features(data)
    silhouette_df, cluster_profile = add_behavior_segments(df)
    feature_blocks = build_feature_blocks(df)
    model_results, group_results, best_name, best_search, best_features = evaluate_models(
        df, feature_blocks
    )
    ablation_results = run_ablation_study(df, feature_blocks)
    importance_df = compute_permutation_importance(df, best_search, best_features)
    save_artifacts(
        silhouette_df,
        cluster_profile,
        model_results,
        group_results,
        ablation_results,
        importance_df,
    )
    summary_md = build_summary_markdown(
        best_name,
        model_results,
        cluster_profile,
        ablation_results,
        group_results,
        importance_df,
    )
    (ARTIFACT_DIR / "final_summary.md").write_text(summary_md, encoding="utf-8")

    print("=== Enhanced Data Mining Pipeline Complete ===")
    print(f"Best model: {best_name}")
    print()
    print("Top model search results:")
    print(model_results.head(5).to_string(index=False))
    print()
    print("Behavior cluster profiles:")
    print(cluster_profile.to_string(index=False))
    print()
    print("Feature ablation study:")
    print(ablation_results.to_string(index=False))
    print()
    print("Group-aware validation summary:")
    print(group_results.to_string(index=False))
    print()
    print("Top permutation importance:")
    print(importance_df.head(15).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
