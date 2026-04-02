# ============================================================
# STEP 2: MODEL TRAINING
# Drug Toxicity Prediction - CodeCure Biohackathon Track A
# ============================================================

import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    classification_report, confusion_matrix, roc_curve
)
from xgboost import XGBClassifier
import shap
import warnings
warnings.filterwarnings('ignore')


# -------------------------------------------------------
# LOAD PREPROCESSED DATA
# -------------------------------------------------------

def load_data():
    X = pd.read_csv('X_features.csv')
    y = pd.read_csv('y_labels.csv').squeeze()

    X = X.apply(pd.to_numeric, errors='coerce')
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))
    float32_max = np.finfo(np.float32).max
    X = X.clip(lower=-float32_max, upper=float32_max)

    print(f"Features: {X.shape}, Labels: {y.shape}")
    print(f"Class balance: {y.value_counts().to_dict()}")
    return X, y


# -------------------------------------------------------
# TRAIN MULTIPLE MODELS & COMPARE
# -------------------------------------------------------

def train_models(X_train, X_test, y_train, y_test):
    models = {
        'Random Forest': RandomForestClassifier(
            n_estimators=200, max_depth=10, class_weight='balanced',
            random_state=42, n_jobs=-1
        ),
        'XGBoost': XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
            use_label_encoder=False, eval_metric='logloss',
            random_state=42
        ),
        'Logistic Regression': LogisticRegression(
            class_weight='balanced', max_iter=1000, random_state=42
        )
    }

    results = {}
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        results[name] = {
            'model': model,
            'accuracy': accuracy_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_proba),
            'f1': f1_score(y_test, y_pred),
            'y_pred': y_pred,
            'y_proba': y_proba
        }
        print(f"  Accuracy: {results[name]['accuracy']:.4f}")
        print(f"  ROC-AUC:  {results[name]['roc_auc']:.4f}")
        print(f"  F1 Score: {results[name]['f1']:.4f}")

    return results


# -------------------------------------------------------
# PLOT: ROC CURVES FOR ALL MODELS
# -------------------------------------------------------

def plot_roc_curves(results, y_test):
    plt.figure(figsize=(8, 6))
    colors = ['#2196F3', '#4CAF50', '#FF5722']
    for (name, res), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, res['y_proba'])
        plt.plot(fpr, tpr, color=color, lw=2,
                 label=f"{name} (AUC = {res['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], 'k--', lw=1)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves - Drug Toxicity Prediction')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('roc_curves.png', dpi=150)
    plt.close()
    print("Saved: roc_curves.png")


# -------------------------------------------------------
# PLOT: CONFUSION MATRIX
# -------------------------------------------------------

def plot_confusion_matrix(y_test, y_pred, model_name='Best Model'):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Non-Toxic', 'Toxic'],
                yticklabels=['Non-Toxic', 'Toxic'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150)
    plt.close()
    print("Saved: confusion_matrix.png")


# -------------------------------------------------------
# SHAP FEATURE IMPORTANCE (Explainability)
# -------------------------------------------------------

def shap_analysis(model, X_test, feature_names, top_n=20):
    print("\nRunning SHAP analysis (this may take a moment)...")
    X_shap = X_test.sample(n=min(500, len(X_test)), random_state=42)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_shap)

    # For binary classification, use class 1 (toxic)
    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values

    if isinstance(sv, np.ndarray) and sv.ndim == 3:
        sv = sv[:, :, 1]

    # Summary plot
    plt.figure()
    shap.summary_plot(sv, X_shap, feature_names=feature_names,
                      max_display=top_n, show=False)
    plt.title('SHAP Feature Importance - Top Molecular Descriptors')
    plt.tight_layout()
    plt.savefig('shap_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: shap_summary.png")

    # Bar plot
    plt.figure()
    shap.summary_plot(sv, X_shap, feature_names=feature_names,
                      plot_type='bar', max_display=top_n, show=False)
    plt.title('Mean |SHAP| - Feature Importance')
    plt.tight_layout()
    plt.savefig('shap_bar.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: shap_bar.png")

    # Return top features
    mean_shap = np.abs(sv).mean(axis=0)
    top_features = pd.Series(mean_shap, index=feature_names).sort_values(ascending=False).head(top_n)
    print(f"\nTop {top_n} Most Important Features:\n{top_features}")
    top_features.to_csv('top_features.csv')
    return top_features


# -------------------------------------------------------
# MAIN PIPELINE
# -------------------------------------------------------

def main():
    # Load data
    X, y = load_data()

    # Train/test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    # Train all models
    results = train_models(X_train, X_test, y_train, y_test)

    # Pick best model by ROC-AUC
    best_name = max(results, key=lambda k: results[k]['roc_auc'])
    best = results[best_name]
    print(f"\n✅ Best Model: {best_name} (ROC-AUC: {best['roc_auc']:.4f})")
    print(classification_report(y_test, best['y_pred'],
                                 target_names=['Non-Toxic', 'Toxic']))

    # Plots
    plot_roc_curves(results, y_test)
    plot_confusion_matrix(y_test, best['y_pred'], best_name)

    # SHAP (prefer Random Forest for compatibility)
    shap_model = results.get('Random Forest', results.get('XGBoost'))['model']
    top_feats = shap_analysis(shap_model, X_test, X.columns.tolist())

    # Save best model
    joblib.dump(best['model'], 'best_model.pkl')
    print(f"\nSaved best model: best_model.pkl")

    return best['model'], X_test, y_test


if __name__ == '__main__':
    model, X_test, y_test = main()
