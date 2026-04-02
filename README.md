# 💊 Drug Toxicity Predictor AI
### CodeCure Biohackathon — Track A

---

## 🎯 Present Project Overview
This project predicts compound toxicity from SMILES using machine learning on molecular fingerprints + descriptors.

Current implementation includes:
- ✅ Data preprocessing from Tox21
- ✅ Multi-model toxicity training (Random Forest, XGBoost, Logistic Regression)
- ✅ SHAP-based feature importance analysis
- ✅ Streamlit interface for new-compound prediction
- ✅ Optional molecular-property visualizations

---

## 🌐 Deployment Link
**Live App:** [Drug Toxicity Predictor AI](https://your-deploy-link-here)

**Local App:** [http://localhost:8501](http://localhost:8501)

> Replace `https://your-deploy-link-here` with your final deployed URL (for example, Streamlit Community Cloud link).

---

## 🗂️ Project Structure

```
iit_BHU/
├── 1_data_preprocessing.py   # Build fingerprints/descriptors from tox21.csv
├── 2_model_training.py       # Train models + evaluation + SHAP
├── 3_app.py                  # Streamlit UI (Predict + About)
├── 4_visualizations.py       # Optional EDA/relationship visualizations
├── requirements.txt
└── README.md
```

---

## 📦 Dataset
**Primary dataset:** Tox21  
Download: https://www.kaggle.com/datasets/epicskills/tox21-dataset

Place `tox21.csv` in the project root.

Default training target in this project: `NR-AR` (binary toxicity endpoint).

---

## 🚀 Run Workflow

### 1) Install dependencies
```bash
pip install -r requirements.txt
```

### 2) Preprocess data
```bash
python 1_data_preprocessing.py
```
Generates:
- `X_features.csv`
- `y_labels.csv`
- `smiles_valid.csv`

### 3) Train models + SHAP
```bash
python 2_model_training.py
```
Generates:
- `best_model.pkl`
- `roc_curves.png`
- `confusion_matrix.png`
- `shap_summary.png`
- `shap_bar.png`
- `top_features.csv`

### 4) Launch prediction app
```bash
streamlit run 3_app.py
```

---

## 🧠 ML Pipeline
SMILES → RDKit parsing → Morgan FP (2048) + RDKit descriptors → feature matrix → train/test split → model comparison → best model → SHAP interpretation → Streamlit prediction.

---

## 📊 Current Outputs in This Repo
- Model: `best_model.pkl`
- Evaluation: `roc_curves.png`, `confusion_matrix.png`
- Explainability: `shap_summary.png`, `shap_bar.png`, `top_features.csv`
- Optional visualizations: `endpoint_distribution.png`, `molecular_properties.png`

---

## 🖥️ App Features
- Predict toxicity from SMILES input
- Confidence/risk score + threshold display
- Molecule structure rendering
- Lipinski-related property table
- Expanded example molecules to reduce typing errors
- About page with short model description
- Dark-mode friendly UI styling

---

## 🛠️ Tech Stack
- RDKit
- scikit-learn
- XGBoost
- SHAP
- Streamlit
- Pandas / NumPy
- Matplotlib / Seaborn

---

## 👤 Author
**Pratibha Kumari**
