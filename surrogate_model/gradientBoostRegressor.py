import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score, mean_absolute_error, f1_score
from sklearn.ensemble import GradientBoostingRegressor

# Load respiration stats
df_test_all = pd.read_csv("respiration/model_using_postcce/surrogate_model/test_stats_with_depth.csv")
df_train_all = pd.read_csv("respiration/model_using_postcce/surrogate_model/train_stats_with_depth.csv")
pred_train = pd.read_csv("respiration/model_using_postcce/surrogate_model/final_pred_focal_loss_train.csv")
pred_test = pd.read_csv("respiration/model_using_postcce/surrogate_model/final_pred_focal_loss.csv")
df_test_all["BaselineDropPct"] = (
    df_test_all["BaselineDropPct"]
    .str.rstrip("%")
    .astype(float)
)
df_train_all["BaselineDropPct"] = (
    df_train_all["BaselineDropPct"]
    .str.rstrip("%")
    .astype(float)
)

label_to_id = {0: "low", 1: "Medium", 2: "High"}
FEATURE_COLUMNS = [
    "zoneMinutes",
    "IE_ratio",
    "BaselineDropPct",
    "standardDev",
    "avgBreathRate",
    "respirationVariability",
    "avg_inhale_duration",
    "avg_exhale_duration",
    "average_depth",
    "minBreathRate",
    "maxBreathRate",
    "median",
    "ZoneReentryCount",
    "MaxZoneStreak",
    "timeToZone",
]

top6_features = [
    "zoneMinutes",
    "IE_ratio",
    "standardDev",
    # "numberTimesReenterZoneAfterFirstDropIn",
    "average_depth",
    # "avg_exhale_duration",
    "avg_inhale_duration",
    "respirationVariability",
    # "longestStreakOfMinutesContinuously",
]

# Keep only top 6
df_test= df_test_all[top6_features].copy()
df_train = df_train_all[top6_features].copy()

# -------------------------
# Feature columns (respiration)
# -------------------------
image_ids = df_train_all["image_id"].tolist()
df_test_all.drop(columns=["image_id", "label"], axis =1, inplace=True)
df_train_all.drop(columns=["image_id", "label"], axis =1, inplace=True)


# df: pandas DataFrame with only feature columns
corr_pearson = df_train_all.corr(method="pearson")
corr_spearman = df_train_all.corr(method="spearman")

# print("Pearson correlation:")
# print(corr_pearson)

# print("\nSpearman correlation:")
# print(corr_spearman)

resp_features = df_test_all.columns
print(resp_features)

X_test = df_test.values
X_train = df_train.values
y_test = pred_test['pred'].values
y_train = pred_train['pred'].values
print(y_train.shape, X_train.shape)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# Base regressor
# surrogate = GradientBoostingRegressor(
#     n_estimators=300,
#     learning_rate=0.05,
#     max_depth=3,
#     random_state=42
# )

from sklearn.ensemble import RandomForestClassifier

# surrogate = RandomForestClassifier(
#     n_estimators=300,
#     max_depth=4,
#     random_state=42
# )

from xgboost import XGBClassifier


surrogate = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="mlogloss",
    random_state=42
)

from sklearn.svm import SVC
from sklearn.pipeline import Pipeline

# # SVR surrogate model
# surrogate = Pipeline([
#     ("scaler", StandardScaler()),   # REQUIRED for SVR
#     ("svr", SVC(
#         kernel="rbf",
#         C=10.0,
#         gamma="scale"
#     ))
# ])
# clf.fit(X_train_s, y_class.loc[X_train_s.shape[0]*[True]])



# Multi-output surrogate
# surrogate = MultiOutputRegressor(base_model)

# Train surrogate
surrogate.fit(X_train_s, y_train)

# Predictions
y_pred = surrogate.predict(X_test_s)
y_pred = [np.round(x) for x in y_pred]

# Per-output metrics

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test[:], y_pred[:])
print(f" R2 = {r2:.3f} | MAE = {mae:.3f}")
print(f1_score(y_test, y_pred, average="macro"))

# Overall fidelity
print("Overall R2:", r2_score(y_test, y_pred, multioutput="uniform_average"))

import matplotlib.pyplot as plt
import shap

explainer = shap.TreeExplainer(surrogate)
explainer = shap.TreeExplainer(
    surrogate,
    feature_perturbation="interventional"
)
# background = shap.sample(X_train_s, 100, random_state=0)
# explainer = shap.KernelExplainer(
#     surrogate.predict,
#     background
# )
raw = explainer.shap_values(X_test_s)
if isinstance(raw, list):
    values_2d = raw[0]
elif hasattr(raw, "values"):
    values_2d = raw.values
else:
    values_2d = raw

# 🚨 HARD FAIL if still 3D
if values_2d.ndim == 3:
    values_2d = values_2d.sum(axis=2)

print("FINAL SHAPE:", values_2d.shape)
sessions = []
def get_top_k_shap(row_shap, feature_names, k=6):
    abs_vals = np.abs(row_shap)
    top_idx = np.argsort(abs_vals)[-k:][::-1]
    return {
        feature_names[i]: float(row_shap[i])
        for i in top_idx
    }
for i, row in df_test_all.iterrows():
    session = {
        "session_id": image_ids[i],

        # 15 respiration features
        "respiration_features": {
            feat: float(row[feat]) for feat in FEATURE_COLUMNS
        },

        # Top-6 SHAP values
        "shap_values": get_top_k_shap(
            values_2d[i],
            FEATURE_COLUMNS,
            k=6
        ),

        # Model prediction
        "model_prediction": label_to_id[y_train[i]]
        # "model_prediction": {
        #     "equanimity": row["predicted_equanimity"],
        #     "confidence": float(row["confidence"])
        # }
    }

    sessions.append(session)

###
import json
from typing import List, Dict

def create_gpt_input(
    session_id: str,
    respiration_features: Dict[str, float],
    shap_values: Dict[str, float],
    model_prediction: Dict[str, str],
):
    """
    Create a single GPT input example for session-level explanation.
    """

    prompt = f"""
You are an expert in physiological signal interpretation and mindfulness research.

Below are respiration-derived features extracted from a meditation session,
along with SHAP values indicating the contribution of the most important features
to the model's prediction.

Respiration Features (15 total):
{json.dumps(respiration_features, indent=2)}

Top Contributing Features (SHAP values):
{json.dumps(shap_values, indent=2)}

Model Prediction:
{json.dumps(model_prediction, indent=2)}

Task:
Summarize the respiration features. Also indicate how the important respiration features patterns influenced the predicted session quality.
Focus on physiological interpretation and avoid technical jargon.
"""

    return {
        "session_id": session_id,
        "respiration_features": respiration_features,
        "shap_values": shap_values,
        "model_prediction": model_prediction,
        "prompt": prompt.strip()
    }


def build_jsonl_dataset(
    sessions: List[Dict],
    output_path: str = "gpt_surrogate_inputs_test.jsonl"
):
    """
    Build a JSONL file for GPT inference or fine-tuning.
    """

    with open(output_path, "w") as f:
        for s in sessions:
            example = create_gpt_input(
                session_id=s["session_id"],
                respiration_features=s["respiration_features"],
                shap_values=s["shap_values"],
                model_prediction=s["model_prediction"],
            )
            f.write(json.dumps(example) + "\n")

    print(f"Saved {len(sessions)} samples to {output_path}")


# build_jsonl_dataset(sessions)
explanation = shap.Explanation(
    values=values_2d,
    base_values=np.zeros(values_2d.shape[0]),
    data=X_test_s,
    feature_names=df_test.columns.tolist()
)

# plt.figure(figsize=(8, 6))
# shap.summary_plot(
#     shap_values,
#     X_df,
#     plot_type="dot",
#     max_display=11,   # matches your figure
#     show=True
# )
plt.figure()
shap.plots.beeswarm(
    explanation,
    max_display=15
)
# shap.summary_plot(
#     shap_values,
#     df_test,
#     max_display = 15,
#     plot_type='dot',
#     # feature_names=resp_features,
#     show=True   # IMPORTANT
# )

plt.tight_layout()
plt.savefig("shap_respiration_composite_XGBOOST_6_final.pdf", dpi=300, bbox_inches="tight")
plt.close()


