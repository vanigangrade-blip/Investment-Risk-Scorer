"""
Train a Random Forest model on the real estate risk dataset.
Saves model.pkl with model + metadata for use in Flask app.
"""

import os, sys, pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA   = os.path.join(BASE, "data", "dataset.csv")
OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl")

# Generate dataset if missing
if not os.path.exists(DATA):
    print("Dataset not found. Generating...")
    sys.path.insert(0, os.path.join(BASE, "data"))
    import generate_dataset  # runs the script

# ── Load data ─────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA)

FEATURES = [
    "property_price_lakhs",
    "location_tier",
    "property_age_years",
    "area_sqft",
    "price_per_sqft",
    "amenity_score",
    "market_trend",
    "rental_yield_pct",
    "ltv_ratio_pct",
    "builder_reputation",
]

X = df[FEATURES].values
y = df["risk_label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Train ─────────────────────────────────────────────────────────────────────
print("Training Random Forest...")
clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=4,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
clf.fit(X_train, y_train)

# ── Evaluate ──────────────────────────────────────────────────────────────────
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Low", "Medium", "High"]))

# Feature importances
print("\nFeature Importances:")
for feat, imp in sorted(zip(FEATURES, clf.feature_importances_), key=lambda x: -x[1]):
    print(f"  {feat:<30} {imp:.4f}")

# ── Save ──────────────────────────────────────────────────────────────────────
payload = {
    "model":               clf,
    "feature_names":       FEATURES,
    "accuracy":            acc,
    "feature_importances": dict(zip(FEATURES, clf.feature_importances_)),
}
with open(OUTPUT, "wb") as f:
    pickle.dump(payload, f)

print(f"\nModel saved → {OUTPUT}")
