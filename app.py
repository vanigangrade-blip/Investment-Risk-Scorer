"""
Investment Risk Scorer — Flask Web Application
Group 3 | Real Estate ML Risk Assessment
"""

import os, pickle
import numpy as np
from flask import Flask, render_template, request, redirect, url_for

app = Flask(__name__)

# ── Load model ────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "model.pkl")

try:
    with open(MODEL_PATH, "rb") as f:
        _data = pickle.load(f)
    MODEL    = _data["model"]
    FEATURES = _data["feature_names"]
    IMPORTANCES = _data["feature_importances"]
    MODEL_ACCURACY = _data["accuracy"]
    print(f"Model loaded. Accuracy: {MODEL_ACCURACY*100:.1f}%")
except FileNotFoundError:
    print("ERROR: model/model.pkl not found.")
    print("Please run:  python model/train.py")
    MODEL = None

# ── Risk reason engine ────────────────────────────────────────────────────────

def get_risk_reasons(feat_dict):
    """
    Evaluate each input feature against risk thresholds.
    Return top-3 reasons sorted by feature importance.
    """
    checks = [
        (
            "property_age_years",
            feat_dict["property_age_years"] > 20,
            f"Property age of {feat_dict['property_age_years']:.0f} years raises maintenance and depreciation risk.",
        ),
        (
            "ltv_ratio_pct",
            feat_dict["ltv_ratio_pct"] > 75,
            f"Loan-to-value ratio of {feat_dict['ltv_ratio_pct']:.0f}% creates high financial exposure.",
        ),
        (
            "rental_yield_pct",
            feat_dict["rental_yield_pct"] < 3.0,
            f"Rental yield of {feat_dict['rental_yield_pct']:.1f}% is below the healthy 3% threshold.",
        ),
        (
            "market_trend",
            feat_dict["market_trend"] == 0,
            "Falling market trend indicates declining property values in this area.",
        ),
        (
            "builder_reputation",
            feat_dict["builder_reputation"] < 5,
            f"Builder reputation of {feat_dict['builder_reputation']:.1f}/10 raises construction quality concerns.",
        ),
        (
            "amenity_score",
            feat_dict["amenity_score"] < 5,
            f"Amenity score of {feat_dict['amenity_score']:.1f}/10 affects livability and future resale value.",
        ),
        (
            "location_tier",
            feat_dict["location_tier"] == 3,
            "Tier 3 city location has lower liquidity and limited buyer demand.",
        ),
        (
            "price_per_sqft",
            feat_dict["price_per_sqft"] > 9000,
            f"Price of ₹{feat_dict['price_per_sqft']:,.0f}/sq ft may indicate market overvaluation.",
        ),
        (
            "ltv_ratio_pct",
            feat_dict["ltv_ratio_pct"] > 85,
            f"Very high LTV of {feat_dict['ltv_ratio_pct']:.0f}% significantly increases default risk.",
        ),
    ]

    triggered = []
    seen_features = set()
    for feat, condition, reason in checks:
        if condition and feat not in seen_features:
            importance = IMPORTANCES.get(feat, 0)
            triggered.append((importance, reason))
            seen_features.add(feat)

    triggered.sort(reverse=True)

    if not triggered:
        return [
            "Property age is within acceptable range.",
            "Rental yield indicates healthy income potential.",
            "Market conditions appear stable and favorable.",
        ]

    reasons = [r for _, r in triggered[:3]]

    # Pad to always return 3
    defaults = [
        "Consider standard legal due diligence before purchase.",
        "Verify builder RERA registration and past projects.",
        "Evaluate locality infrastructure development plans.",
    ]
    while len(reasons) < 3:
        reasons.append(defaults[len(reasons) - 1])

    return reasons


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if MODEL is None:
        return "<h2>Model not loaded. Run <code>python model/train.py</code> first.</h2>", 500

    try:
        price   = float(request.form["property_price_lakhs"])
        tier    = int(request.form["location_tier"])
        age     = float(request.form["property_age_years"])
        area    = float(request.form["area_sqft"])
        amenity = float(request.form["amenity_score"])
        trend   = int(request.form["market_trend"])
        yld     = float(request.form["rental_yield_pct"])
        ltv     = float(request.form["ltv_ratio_pct"])
        rep     = float(request.form["builder_reputation"])

        ppsf = (price * 100_000) / area

        X = np.array([[price, tier, age, area, ppsf, amenity, trend, yld, ltv, rep]])

        proba     = MODEL.predict_proba(X)[0]   # [low, med, high]
        pred      = MODEL.predict(X)[0]

        # Risk score: 0–100 derived from probabilities
        raw_score = proba[1] * 50 + proba[2] * 100
        risk_score = int(np.clip(raw_score, 2, 98))

        LABELS = ["Low Risk", "Medium Risk", "High Risk"]
        COLORS = ["#27ae60", "#f39c12", "#e74c3c"]
        BG     = ["#eafaf1", "#fef9e7", "#fdf0f0"]

        risk_label = LABELS[pred]
        risk_color = COLORS[pred]
        risk_bg    = BG[pred]

        feat_dict = {
            "property_price_lakhs": price,
            "location_tier":        tier,
            "property_age_years":   age,
            "area_sqft":            area,
            "price_per_sqft":       ppsf,
            "amenity_score":        amenity,
            "market_trend":         trend,
            "rental_yield_pct":     yld,
            "ltv_ratio_pct":        ltv,
            "builder_reputation":   rep,
        }
        reasons = get_risk_reasons(feat_dict)

        TIER_NAMES  = {1: "Tier 1 — Metro City", 2: "Tier 2 — Urban City", 3: "Tier 3 — Semi-Urban"}
        TREND_NAMES = {0: "Falling ↓", 1: "Stable →", 2: "Rising ↑"}

        summary = {
            "Property Price":       f"₹{price:.1f} Lakhs",
            "Location":             TIER_NAMES[tier],
            "Property Age":         f"{age:.0f} years",
            "Area":                 f"{area:,.0f} sq ft",
            "Price per Sq Ft":      f"₹{ppsf:,.0f}",
            "Amenity Score":        f"{amenity:.1f} / 10",
            "Market Trend":         TREND_NAMES[trend],
            "Rental Yield":         f"{yld:.1f}%",
            "Loan-to-Value":        f"{ltv:.0f}%",
            "Builder Reputation":   f"{rep:.1f} / 10",
        }

        return render_template("result.html",
            risk_score=risk_score,
            risk_label=risk_label,
            risk_color=risk_color,
            risk_bg=risk_bg,
            reasons=reasons,
            summary=summary,
            low_pct=round(proba[0]*100, 1),
            med_pct=round(proba[1]*100, 1),
            high_pct=round(proba[2]*100, 1),
        )

    except (ValueError, KeyError) as e:
        return f"<p>Invalid input: {e}</p><a href='/'>Go back</a>", 400


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=True, port=5000)
