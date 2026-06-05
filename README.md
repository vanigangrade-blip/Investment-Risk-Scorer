# 🏠 Investment Risk Scoring System for Real Estate

An AI-powered web application that helps investors evaluate the risk associated with real estate investments using Machine Learning.

The system analyzes multiple property and market-related factors such as property price, location, rental yield, market trends, property age, and builder reputation to generate a risk score and classify investments as **Low Risk**, **Medium Risk**, or **High Risk**.

---

## 📌 Problem Statement

Real estate investment decisions often involve significant financial risk. Investors typically rely on manual analysis, market intuition, and fragmented information when evaluating investment opportunities.

This approach can lead to:

* Poor investment decisions
* Increased financial losses
* Inconsistent risk assessment
* Time-consuming property evaluation

There is a need for an intelligent system that can analyze multiple investment factors simultaneously and provide a reliable estimate of investment risk.

---

## 💡 Proposed Solution

The Investment Risk Scoring System uses a Machine Learning model to assess the risk level of a real estate investment.

Users enter property details through a web interface, and the system:

1. Processes the investment data
2. Evaluates important risk indicators
3. Predicts the investment risk category
4. Generates a risk score
5. Provides confidence-based results

This enables investors to make more informed and data-driven decisions.

---

## 🎯 Objectives

* Automate real estate investment risk assessment
* Reduce uncertainty in investment decisions
* Provide quick and consistent property evaluations
* Support investors with AI-driven insights
* Improve decision-making through predictive analytics

---

## 🚀 Key Features

✅ AI-based investment risk prediction

✅ Random Forest Machine Learning model

✅ Real estate-focused risk assessment

✅ Automated dataset generation

✅ Automated model training

✅ Interactive web interface

✅ Risk score generation

✅ Risk categorization (Low / Medium / High)

---

## 🏗️ System Workflow

1. User enters property information.
2. The application validates the input.
3. The trained Random Forest model analyzes the data.
4. The system calculates investment risk.
5. Results are displayed with risk classification and confidence scores.

---

## 📁 Project Structure

```text
investment_risk_scorer/
├── app.py                  # Flask web application
├── run.py                  # One-click setup and launch
├── requirements.txt
│
├── data/
│   ├── generate_dataset.py
│   └── dataset.csv
│
├── model/
│   ├── train.py
│   └── model.pkl
│
├── templates/
│   ├── index.html
│   ├── result.html
│   └── about.html
│
└── static/
    └── style.css
```

---

## 🤖 Machine Learning Model

| Parameter        | Value                    |
| ---------------- | ------------------------ |
| Algorithm        | Random Forest Classifier |
| Training Samples | 1,500                    |
| Features         | 10                       |
| Risk Classes     | Low, Medium, High        |
| Number of Trees  | 200                      |

### Input Features

1. Property Price (₹ Lakhs)
2. Location Tier
3. Property Age (Years)
4. Area (sq ft)
5. Price per Sq Ft
6. Amenity Score
7. Market Trend
8. Rental Yield (%)
9. Loan-to-Value Ratio (%)
10. Builder Reputation

### Output

* Investment Risk Score
* Risk Classification
* Model Confidence
* Investment Recommendation

---

## ⚙️ Installation

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Run the Complete Project

```bash
python run.py
```

This will:

* Generate the dataset
* Train the machine learning model
* Save the trained model
* Launch the web application

Open:

```text
http://127.0.0.1:5000
```

---

## 🔧 Manual Execution

Generate Dataset:

```bash
python data/generate_dataset.py
```

Train Model:

```bash
python model/train.py
```

Run Application:

```bash
python app.py
```

---

## 📈 Expected Impact

The system assists:

* Real Estate Investors
* Property Consultants
* Financial Analysts
* Investment Advisors

by providing a structured and data-driven approach to evaluating investment opportunities and minimizing investment risk.

---

## 📚 Academic Project

Developed as a Machine Learning-based Real Estate Investment Risk Assessment System.
