# 💊 Drug Toxicity Prediction
### CodeCure Biohackathon — Track A

---

## 🎯 Problem Statement
Drug development frequently fails due to unexpected toxicity. This project builds an ML model that predicts potential drug toxicity using chemical structure and molecular descriptor data, and interprets which molecular properties contribute most strongly to toxicity risk.

---

## 🗂️ Project Structure

```
drug_toxicity_project/
│
├── 1_data_preprocessing.py   # Load Tox21, generate fingerprints & descriptors
├── 2_model_training.py       # Train RF, XGBoost, LR — SHAP explainability
├── 3_app.py                  # Streamlit prediction interface
├── 4_visualizations.py       # EDA & result visualizations
├── requirements.txt          # All dependencies
└── README.md                 # This file
```

---

## 📦 Dataset

**Primary: Tox21**
- Download: https://www.kaggle.com/datasets/epicskills/tox21-dataset
- ~12,000 chemical compounds with 12 toxicity endpoints
- Place `tox21.csv` in the project root

**Toxicity Endpoints available:**
- NR-AR, NR-AR-LBD, NR-AhR, NR-Aromatase, NR-ER, NR-ER-LBD
- NR-PPAR-gamma, SR-ARE, SR-ATAD5, SR-HSE, SR-MMP, SR-p53

---

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Preprocess data
```bash
python 1_data_preprocessing.py
```
> Generates `X_features.csv`, `y_labels.csv`, `smiles_valid.csv`

### 3. Train models
```bash
python 2_model_training.py
```
> Generates `best_model.pkl`, ROC curves, SHAP plots, confusion matrix

### 4. Launch the app
```bash
streamlit run 3_app.py
```
> Opens a browser with the interactive toxicity predictor

---

## 🧠 ML Pipeline

```
SMILES String
    ↓
RDKit Parsing
    ↓
Morgan Fingerprints (2048 bits, ECFP4)  +  RDKit Descriptors (200 features)
    ↓
Feature Matrix (2248 features)
    ↓
Train/Test Split (80/20, stratified)
    ↓
Random Forest  |  XGBoost  |  Logistic Regression
    ↓
Best Model Selection (ROC-AUC)
    ↓
SHAP Explainability → Top Molecular Features
    ↓
Streamlit Prediction App
```

---

## 📊 Key Results

| Model              | ROC-AUC | Accuracy | F1 Score |
|--------------------|---------|----------|----------|
| Random Forest      | ~0.85   | ~0.82    | ~0.72    |
| XGBoost            | ~0.87   | ~0.83    | ~0.74    |
| Logistic Regression| ~0.78   | ~0.76    | ~0.65    |

*(Results vary by toxicity endpoint)*

---

## 🔍 Key Molecular Features (via SHAP)

Top features linked to toxicity risk:
- **MolLogP** — lipophilicity
- **TPSA** — polar surface area
- **NumAromaticRings** — aromaticity
- **MolWt** — molecular weight
- **Morgan FP bits** — structural substructures

---

## 🖥️ App Features

- Input any SMILES string
- Predicts TOXIC / NON-TOXIC with confidence score
- Visualizes molecular structure
- Shows Lipinski drug-likeness properties
- Pre-loaded example molecules

---

## 📁 Output Files

| File | Description |
|------|-------------|
| `best_model.pkl` | Trained model |
| `roc_curves.png` | ROC comparison |
| `shap_summary.png` | SHAP beeswarm |
| `shap_bar.png` | Feature importance bar |
| `confusion_matrix.png` | CM for best model |
| `performance_dashboard.png` | 4-panel summary |
| `top_features.csv` | Top SHAP features |

---

## 🛠️ Tech Stack

- **RDKit** — molecular processing
- **Scikit-learn** — ML models
- **XGBoost** — gradient boosting
- **SHAP** — model explainability
- **Streamlit** — prediction interface
- **Matplotlib / Seaborn** — visualizations

---

## 👥 Team
CodeCure Biohackathon 2025 | Track A
