import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# 1. Load Dataset
df = pd.read_csv("data/ai4i2020.csv")
df = df.drop(columns=["UDI", "Product ID"])

# Encode Machine Type (L, M, H)
le = LabelEncoder()
df["Type"] = le.fit_transform(df["Type"])

# 2. Domain-Specific Feature Engineering (Sensor Physics)
df["Temp_Diff_K"] = df["Process temperature [K]"] - df["Air temperature [K]"]
df["Power_W"] = df["Torque [Nm]"] * (df["Rotational speed [rpm]"] * 2 * np.pi / 60)
df["Wear_Strain"] = df["Tool wear [min]"] * df["Torque [Nm]"]

# Clean column names
df.columns = [col.replace("[", "").replace("]", "").replace(" ", "_") for col in df.columns]

failure_types = ["TWF", "HDF", "PWF", "OSF", "RNF"]
X = df.drop(columns=["Machine_failure"] + failure_types)
y_main = df["Machine_failure"]
y_modes = df[failure_types]

# 3. Train-Test Split
X_train, X_test, y_train, y_test, ym_train, ym_test = train_test_split(
    X, y_main, y_modes, test_size=0.2, random_state=42, stratify=y_main
)

# 4. Handle Class Imbalance with SMOTE
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

model_main = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    random_state=42,
    eval_metric="logloss"
)
model_main.fit(X_train_res, y_train_res)

# 5. Train Multi-Output Model for Exact Failure Mode Diagnosis
model_modes = MultiOutputClassifier(
    XGBClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=25,
        random_state=42,
        eval_metric="logloss"
    )
)
model_modes.fit(X_train, ym_train)

# 6. Evaluation
y_pred = model_main.predict(X_test)
y_prob = model_main.predict_proba(X_test)[:, 1]
print("--- Main Failure Model Report ---")
print(classification_report(y_test, y_pred))
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")

# 7. Save Models, Background Sample & Metadata
os.makedirs("models", exist_ok=True)
artifact = {
    "model_main": model_main,
    "model_modes": model_modes,
    "features": list(X.columns),
    "failure_types": failure_types,
    "importances": model_main.feature_importances_,
    "encoder": le
}
joblib.dump(artifact, "models/failure_model.pkl")
print("Upgraded model & SHAP-ready artifacts saved successfully!")