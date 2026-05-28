# 🏥 Disease Risk Predictor with Explainable AI (SHAP)

An interactive, state-of-the-art Streamlit dashboard designed to predict patient disease risk using machine learning and explain predictions in real-time using Explainable AI (XAI) concepts (SHAP values).

This application integrates two distinct machine learning models—**Logistic Regression** and **Random Forest**—and explains individual predictions in plain English and through dynamic visualizations, bridging the gap between high-performance black-box modeling and clinical interpretability.

---

## 🌟 Key Features

- **Dual-Model Ensemble Evaluation**: Computes and displays risk probabilities from both a robust baseline (**Logistic Regression**) and an ensemble classifier (**Random Forest**).
- **Interactive Patient Profiler**: Comprehensive sidebar allows clinicians to input patient demographics, clinical measurements, and lifestyle factors.
- **Explainable AI (SHAP Waterfall Plots)**: Leverages SHAP (SHapley Additive exPlanations) values to visualize exactly how each input feature contributed to that specific patient's risk rating.
- **Plain English Explanations**: Automatically extracts and translates the top 3 risk-increasing and risk-decreasing factors for simple comprehension.
- **Clinical Reference Ranges**: An built-in interactive table automatically compares the patient's vitals against established clinical guidelines (e.g., pre-diabetic, hypertensive, obese thresholds).
- **Intelligent Consensus Warning**: Notifies users if the two underlying models disagree, highlighting borderline clinical cases that require higher scrutiny.
- **Optimized Caching**: Automatically trains the models on the first run and serializes the trained models (`model.pkl`) and SHAP tree explainers (`explainer.pkl`) to disk for near-instant subsequent loads.

---

## 🛠️ Tech Stack

- **Frontend Interface**: [Streamlit](https://streamlit.io/) (Responsive web design & interactive widgets)
- **Data Engineering & Wrangling**: [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/)
- **Machine Learning**: [scikit-learn](https://scikit-learn.org/) (Preprocessing Pipelines, ColumnTransformers, Estimators, and Metrics)
- **Explainable AI (XAI)**: [SHAP](https://shap.readthedocs.io/) (TreeExplainer)
- **Visualization**: [Matplotlib](https://matplotlib.org/)

---

## 📊 Feature & Parameter Specifications

The models utilize the following patient attributes to predict disease presence:

### 1. Demographics & Lifestyle Factors
- **Age**: Ranges from 10 to 100 years.
- **Gender**: Male / Female.
- **Smoking**: Yes / No.
- **Alcohol Consumption**: Yes / No.
- **Physical Activity**: Low / Medium / High.
- **Family History**: Family history of the disease (Yes / No).

### 2. Clinical Measurements & Reference Values
- **Glucose (mg/dL)**: Fasting blood sugar level.
  - *Normal*: < 100 mg/dL | *Pre-diabetic*: 100–125 mg/dL | *High*: ≥ 126 mg/dL
- **Cholesterol (mg/dL)**: Total cholesterol.
  - *Normal*: < 200 mg/dL | *Borderline High*: 200–239 mg/dL | *High*: ≥ 240 mg/dL
- **Systolic BP (mmHg)**: Blood pressure during contraction.
  - *Normal*: < 120 mmHg | *Elevated*: 120–129 mmHg | *High (Hypertension)*: ≥ 130 mmHg
- **Diastolic BP (mmHg)**: Blood pressure during relaxation.
  - *Normal*: < 80 mmHg | *Elevated*: 80–89 mmHg | *High*: ≥ 90 mmHg
- **BMI (Body Mass Index)**: Metric weight-to-height ratio.
  - *Underweight*: < 18.5 | *Normal*: 18.5–24.9 | *Overweight*: 25.0–29.9 | *Obese*: ≥ 30.0
- **Heart Rate (bpm)**: Resting heart beats per minute.

---

## 🏗️ Under the Hood: Machine Learning Architecture

```mermaid
graph TD
    A[Patient Input Data] --> B[Pipeline Preprocessor]
    B --> C[StandardScaler: Numerical Features]
    B --> D[OneHotEncoder: Categorical Features]
    C & D --> E[Transformed Patient Vector]
    E --> F[Logistic Regression Pipeline]
    E --> G[Random Forest Pipeline]
    F --> H[Probability LR]
    G --> I[Probability RF]
    G --> J[SHAP TreeExplainer]
    J --> K[SHAP Waterfall Visualization]
```

### 1. Preprocessing Pipeline
To guarantee clean data feeding, we employ a Scikit-learn `ColumnTransformer` embedded inside a master execution `Pipeline`:
- **Numerical Scaling**: Scaled using standard normalization ($\mu=0, \sigma=1$) to prevent features with higher magnitude (like Cholesterol) from overshadowing others.
- **Categorical Encoding**: Categorical features are dynamically encoded using one-hot encoding, handling unseen categories gracefully.

### 2. The Predictive Models
- **Logistic Regression Classifier**: Acts as a highly generalizable linear estimator using L2 regularization.
- **Random Forest Classifier**: Consists of an ensemble of `200` estimators (Decision Trees) that capture complex non-linear combinations and interactions between clinical conditions.

### 3. SHAP Explanation Pipeline
- SHAP values measure the average marginal contribution of each feature to the model's output across all possible feature combinations.
- A **SHAP TreeExplainer** is trained using a background subset of the training corpus.
- It translates logits or probability shifts into a neat waterfall chart showing positive (risk-increasing) and negative (risk-reducing) vectors.

---

## 📂 Project Structure

```bash
DISEASE PREDICTOR/
│
├── app.py                            # Streamlit Web Application & Training Pipeline
├── Disease_Predictor_explained.ipynb  # Comprehensive Jupyter Notebook (EDA, Model Selection, SHAP analysis)
├── requirements.txt                  # Python Dependencies
├── disease_prediction.csv            # Patient dataset (Required on first execution for model training)
└── README.md                         # Extensive documentation (This file)
```

---

## 🚀 Getting Started

### 📋 Prerequisites
Ensure you have Python 3.9 to 3.11 installed. (Note: SHAP libraries have optimal support on these versions).

### 🔧 Installation & Setup

1. **Clone the Repository**
   ```bash
   git clone https://github.com/sko2004/disease-predictor.git
   cd disease-predictor
   ```

2. **Create a Virtual Environment**
   *On Windows (PowerShell/CMD):*
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```
   *On macOS/Linux:*
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify Dataset**
   Make sure the `disease_prediction.csv` file is placed in the project root directory. If the model hasn't been cached, the application will automatically train a fresh model on this dataset.

5. **Run the Streamlit Application**
   ```bash
   streamlit run app.py
   ```

6. Open your browser and navigate to `http://localhost:8501`.

---

## 📖 How to Interpret SHAP Explanations

When you generate a prediction, a SHAP waterfall plot is displayed:

- **Baseline Value ($E[f(x)]$ or $E[f(X)]$ )**: This represents the baseline prediction probability (the average outcome probability across our background dataset).
- **Output Value ($f(x)$)**: The final predicted probability of the disease for your specific patient.
- **Red Horizontal Bars (pointing right)**: Factors that **increased** the probability of disease. For instance, high glucose or smoking.
- **Blue Horizontal Bars (pointing left)**: Factors that **decreased** the risk probability. For instance, young age or high physical activity.
- **Bar Magnitudes**: Show the size of the feature impact. A longer bar signifies that the corresponding metric played a major role in driving the model's final classification decision.

---

## ⚠️ Medical Disclaimer

This application is created solely for **educational, demonstration, and research purposes**. The underlying models have been trained on synthetic or clinical trial data, and **should not be used as a primary diagnostic tool** or to replace professional medical advice, clinical consultations, or professional healthcare judgements. Always consult a certified physician for medical diagnoses.

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to open a pull request or submit an issue in the issue tracker.

---

*Developed using Streamlit, Scikit-learn, and SHAP.*
