"""
Generate a realistic Indian real estate investment dataset.
Produces 1500 samples with 10 features and a risk label.
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)
N = 1500

# ── Feature generation ────────────────────────────────────────────────────────

location_tier = np.random.choice([1, 2, 3], size=N, p=[0.35, 0.40, 0.25])

# Price in Lakhs — varies by tier
property_price_lakhs = np.where(
    location_tier == 1,
    np.random.uniform(60, 500, N),
    np.where(location_tier == 2,
             np.random.uniform(25, 180, N),
             np.random.uniform(10, 80, N))
)

# Area in sqft
area_sqft = np.where(
    location_tier == 1,
    np.random.uniform(500, 4000, N),
    np.where(location_tier == 2,
             np.random.uniform(600, 3500, N),
             np.random.uniform(700, 3000, N))
)

# Price per sqft (derived)
price_per_sqft = (property_price_lakhs * 100000) / area_sqft

# Property age in years
property_age_years = np.random.uniform(0, 45, N)

# Amenity score 1–10 (metro cities score higher on avg)
amenity_score = np.clip(
    np.where(location_tier == 1,
             np.random.normal(7, 1.5, N),
             np.where(location_tier == 2,
                      np.random.normal(5.5, 1.8, N),
                      np.random.normal(4, 2, N))),
    1, 10
)

# Market trend: 0=Falling, 1=Stable, 2=Rising
market_trend = np.random.choice([0, 1, 2], size=N, p=[0.25, 0.40, 0.35])

# Rental yield % — higher yield = safer investment
rental_yield_pct = np.clip(
    np.where(location_tier == 1,
             np.random.normal(3.5, 1.2, N),
             np.where(location_tier == 2,
                      np.random.normal(4.2, 1.4, N),
                      np.random.normal(4.8, 1.6, N))),
    0.5, 10
)

# Loan-to-Value ratio %
ltv_ratio_pct = np.clip(np.random.normal(68, 14, N), 30, 95)

# Builder reputation 1–10
builder_reputation = np.clip(np.random.normal(6, 2, N), 1, 10)


# ── Risk score computation ────────────────────────────────────────────────────

def compute_risk(i):
    score = 0

    # Location tier
    tier = location_tier[i]
    if tier == 3:
        score += 18
    elif tier == 2:
        score += 8

    # Property age
    age = property_age_years[i]
    if age > 30:
        score += 22
    elif age > 20:
        score += 14
    elif age > 10:
        score += 6

    # Price vs expected per sqft for that tier
    expected = {1: 10000, 2: 5500, 3: 3000}
    ratio = price_per_sqft[i] / expected[tier]
    if ratio > 1.6:
        score += 18
    elif ratio > 1.3:
        score += 10
    elif ratio > 1.1:
        score += 5

    # Rental yield
    ry = rental_yield_pct[i]
    if ry < 2.0:
        score += 20
    elif ry < 3.0:
        score += 12
    elif ry < 4.0:
        score += 5

    # LTV ratio
    ltv = ltv_ratio_pct[i]
    if ltv > 85:
        score += 16
    elif ltv > 75:
        score += 9
    elif ltv > 65:
        score += 4

    # Market trend
    mt = market_trend[i]
    if mt == 0:   # falling
        score += 14
    elif mt == 1: # stable
        score += 4

    # Builder reputation
    br = builder_reputation[i]
    if br < 3.5:
        score += 14
    elif br < 5.5:
        score += 7
    elif br < 7:
        score += 3

    # Amenity score
    am = amenity_score[i]
    if am < 3.5:
        score += 10
    elif am < 5.5:
        score += 5

    # Add small noise
    score += np.random.normal(0, 4)
    return int(np.clip(score, 0, 100))


raw_scores = np.array([compute_risk(i) for i in range(N)])

# Classify into 3 risk levels
def classify(score):
    if score <= 33:
        return 0   # Low
    elif score <= 66:
        return 1   # Medium
    else:
        return 2   # High

risk_label = np.array([classify(s) for s in raw_scores])

# ── Build DataFrame ───────────────────────────────────────────────────────────
df = pd.DataFrame({
    "property_price_lakhs": np.round(property_price_lakhs, 2),
    "location_tier":        location_tier,
    "property_age_years":   np.round(property_age_years, 1),
    "area_sqft":            np.round(area_sqft, 0).astype(int),
    "price_per_sqft":       np.round(price_per_sqft, 0).astype(int),
    "amenity_score":        np.round(amenity_score, 1),
    "market_trend":         market_trend,
    "rental_yield_pct":     np.round(rental_yield_pct, 2),
    "ltv_ratio_pct":        np.round(ltv_ratio_pct, 1),
    "builder_reputation":   np.round(builder_reputation, 1),
    "risk_label":           risk_label,
})

out = os.path.join(os.path.dirname(__file__), "dataset.csv")
df.to_csv(out, index=False)
print(f"Dataset saved → {out}")
print(f"Shape: {df.shape}")
print(f"\nRisk Distribution:\n{df['risk_label'].value_counts().sort_index().rename({0:'Low',1:'Medium',2:'High'})}")
