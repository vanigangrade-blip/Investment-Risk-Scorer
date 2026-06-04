# 🏠 Investment Risk Scorer — Real Estate
### Group 3 | Machine Learning Project

An AI-powered web application that analyses real estate investment risk using a
Random Forest ML model trained on realistic Indian property data.

---

## 📁 Project Structure

```
investment_risk_scorer/
├── app.py                  ← Flask web application
├── run.py                  ← One-click setup + launch script
├── requirements.txt
├── data/
│   ├── generate_dataset.py ← Generates realistic Indian RE dataset
│   └── dataset.csv         ← Auto-generated (1500 samples)
├── model/
│   ├── train.py            ← Trains & saves the Random Forest model
│   └── model.pkl           ← Auto-generated trained model
├── templates/
│   ├── index.html          ← Property input form
│   ├── result.html         ← Risk score result page
│   └── about.html          ← How it works page
└── static/
    └── style.css
```

---

## 🚀 Quick Start (2 steps)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run everything
```bash
python run.py
```

This will:
- Generate the dataset (`data/dataset.csv`)
- Train the ML model (`model/model.pkl`)
- Launch the web app at **http://127.0.0.1:5000**

---

## 🔧 Manual Setup (optional)

```bash
# Generate dataset
python data/generate_dataset.py

# Train model
python model/train.py

# Start app
python app.py
```

---

## 🤖 ML Model Details

| Item            | Detail                          |
|-----------------|---------------------------------|
| Algorithm       | Random Forest Classifier        |
| Training samples| 1,500                           |
| Features        | 10                              |
| Target classes  | Low / Medium / High Risk        |
| Trees           | 200                             |

### Input Features
1. Property Price (₹ Lakhs)
2. Location Tier (1=Metro, 2=Urban, 3=Semi-Urban)
3. Property Age (Years)
4. Area (sq ft)
5. Price per Sq Ft (auto-calculated)
6. Amenity Score (1–10)
7. Market Trend (Falling / Stable / Rising)
8. Rental Yield (%)
9. Loan-to-Value Ratio (%)
10. Builder Reputation (1–10)

---

## 📊 Output

- **Risk Score**: 0–100
- **Risk Label**: Low / Medium / High
- **Model Confidence**: probability breakdown
- **Top 3 Risk Factors**: plain-English explanations

---

> ⚠️ For educational purposes only. Not financial advice.
