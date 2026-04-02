# ============================================================
# STEP 4: VISUALIZATIONS & EDA
# Drug Toxicity Prediction - CodeCure Biohackathon Track A
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem, Draw
from rdkit.Chem.Draw import rdMolDraw2D
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style='whitegrid', palette='muted')


# -------------------------------------------------------
# 1. TOXICITY ENDPOINT DISTRIBUTION
# -------------------------------------------------------

def plot_endpoint_distribution(df, toxicity_cols):
    """Bar chart showing % positive (toxic) for each endpoint."""
    pos_rates = {}
    for col in toxicity_cols:
        subset = df[col].dropna()
        pos_rates[col] = (subset == 1).mean() * 100

    pos_series = pd.Series(pos_rates).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#ef5350' if v > 15 else '#66bb6a' for v in pos_series.values]
    bars = ax.barh(pos_series.index, pos_series.values, color=colors, edgecolor='white')
    ax.set_xlabel('% Toxic Compounds')
    ax.set_title('Toxicity Rate per Endpoint (Tox21)', fontsize=14, fontweight='bold')
    for bar, val in zip(bars, pos_series.values):
        ax.text(val + 0.3, bar.get_y() + bar.get_height()/2, f'{val:.1f}%', va='center', fontsize=9)
    plt.tight_layout()
    plt.savefig('endpoint_distribution.png', dpi=150)
    plt.show()
    print("Saved: endpoint_distribution.png")


# -------------------------------------------------------
# 2. MOLECULAR PROPERTY DISTRIBUTIONS
# -------------------------------------------------------

def plot_molecular_properties(smiles_list, labels, sample_n=500):
    """Compare MW, LogP, TPSA between toxic and non-toxic compounds."""
    records = []
    for smi, label in zip(smiles_list[:sample_n], labels[:sample_n]):
        mol = Chem.MolFromSmiles(smi)
        if mol:
            records.append({
                'MW': Descriptors.MolWt(mol),
                'LogP': Descriptors.MolLogP(mol),
                'TPSA': Descriptors.TPSA(mol),
                'HBD': Descriptors.NumHDonors(mol),
                'HBA': Descriptors.NumHAcceptors(mol),
                'Label': 'Toxic' if label == 1 else 'Non-Toxic'
            })

    prop_df = pd.DataFrame(records)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    props = ['MW', 'LogP', 'TPSA', 'HBD', 'HBA']
    palette = {'Toxic': '#f44336', 'Non-Toxic': '#4caf50'}

    for ax, prop in zip(axes.flatten(), props):
        sns.histplot(data=prop_df, x=prop, hue='Label', ax=ax,
                     palette=palette, kde=True, alpha=0.6, bins=30)
        ax.set_title(f'{prop} Distribution', fontweight='bold')
        ax.set_xlabel(prop)

    axes.flatten()[-1].axis('off')  # Hide last unused subplot
    plt.suptitle('Molecular Property Distributions: Toxic vs Non-Toxic', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('molecular_properties.png', dpi=150)
    plt.show()
    print("Saved: molecular_properties.png")


# -------------------------------------------------------
# 3. FEATURE CORRELATION HEATMAP
# -------------------------------------------------------

def plot_top_feature_correlations(X, y, top_n=20):
    """Heatmap of top features most correlated with toxicity."""
    corr = X.corrwith(y).abs().sort_values(ascending=False).head(top_n)
    top_X = X[corr.index]

    corr_matrix = top_X.corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=False, cmap='coolwarm',
                center=0, ax=ax, linewidths=0.5, cbar_kws={'shrink': 0.8})
    ax.set_title(f'Correlation Heatmap - Top {top_n} Features vs Toxicity', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('feature_correlation.png', dpi=150)
    plt.show()
    print("Saved: feature_correlation.png")


# -------------------------------------------------------
# 4. MOLECULE GRID: MOST TOXIC vs LEAST TOXIC
# -------------------------------------------------------

def plot_molecule_grid(smiles_list, probas, n=8):
    """Show top toxic and non-toxic predicted molecules."""
    paired = sorted(zip(probas, smiles_list), reverse=True)
    top_toxic = [s for _, s in paired[:n]]
    top_safe  = [s for _, s in paired[-n:]]

    def draw_grid(smiles_group, title, filename):
        mols = [Chem.MolFromSmiles(s) for s in smiles_group if Chem.MolFromSmiles(s)]
        img = Draw.MolsToGridImage(mols[:8], molsPerRow=4, subImgSize=(300, 250), returnPNG=False)
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.imshow(img)
        ax.axis('off')
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"Saved: {filename}")

    draw_grid(top_toxic, '⚠️ Highest Predicted Toxicity Compounds', 'top_toxic_molecules.png')
    draw_grid(top_safe,  '✅ Lowest Predicted Toxicity Compounds',  'top_safe_molecules.png')


# -------------------------------------------------------
# 5. MODEL PERFORMANCE SUMMARY DASHBOARD
# -------------------------------------------------------

def plot_performance_dashboard(results, y_test):
    """Create a 4-panel performance summary figure."""
    from sklearn.metrics import roc_curve, confusion_matrix

    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    colors = ['#2196F3', '#4CAF50', '#FF5722']
    names = list(results.keys())

    # --- Panel 1: ROC Curves ---
    ax1 = fig.add_subplot(gs[0, 0])
    for (name, res), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, res['y_proba'])
        ax1.plot(fpr, tpr, color=color, lw=2, label=f"{name} ({res['roc_auc']:.3f})")
    ax1.plot([0,1],[0,1],'k--',lw=1)
    ax1.set_title('ROC Curves', fontweight='bold')
    ax1.set_xlabel('FPR'); ax1.set_ylabel('TPR')
    ax1.legend(fontsize=8)

    # --- Panel 2: Metric Comparison Bar ---
    ax2 = fig.add_subplot(gs[0, 1])
    metrics = ['accuracy', 'roc_auc', 'f1']
    x = np.arange(len(metrics))
    width = 0.25
    for i, (name, res) in enumerate(results.items()):
        vals = [res[m] for m in metrics]
        ax2.bar(x + i*width, vals, width, label=name, color=colors[i], alpha=0.85)
    ax2.set_xticks(x + width)
    ax2.set_xticklabels(['Accuracy', 'ROC-AUC', 'F1'])
    ax2.set_ylim(0, 1.1)
    ax2.set_title('Model Metric Comparison', fontweight='bold')
    ax2.legend(fontsize=8)

    # --- Panel 3: Confusion Matrix (Best Model) ---
    ax3 = fig.add_subplot(gs[1, 0])
    best_name = max(results, key=lambda k: results[k]['roc_auc'])
    cm = confusion_matrix(y_test, results[best_name]['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax3,
                xticklabels=['Non-Toxic','Toxic'], yticklabels=['Non-Toxic','Toxic'])
    ax3.set_title(f'Confusion Matrix\n({best_name})', fontweight='bold')
    ax3.set_ylabel('Actual'); ax3.set_xlabel('Predicted')

    # --- Panel 4: Probability Distribution ---
    ax4 = fig.add_subplot(gs[1, 1])
    best_probas = results[best_name]['y_proba']
    ax4.hist(best_probas[y_test == 0], bins=30, alpha=0.6, color='#4caf50', label='Non-Toxic')
    ax4.hist(best_probas[y_test == 1], bins=30, alpha=0.6, color='#f44336', label='Toxic')
    ax4.axvline(0.5, color='black', linestyle='--', lw=1.5, label='Threshold')
    ax4.set_title('Predicted Probability Distribution', fontweight='bold')
    ax4.set_xlabel('Toxic Probability'); ax4.set_ylabel('Count')
    ax4.legend(fontsize=9)

    plt.suptitle('Drug Toxicity Prediction — Model Performance Dashboard',
                 fontsize=15, fontweight='bold', y=1.01)
    plt.savefig('performance_dashboard.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved: performance_dashboard.png")


# -------------------------------------------------------
# RUN ALL VISUALIZATIONS
# -------------------------------------------------------

if __name__ == '__main__':
    print("Run this after model training.")
    print("Import and call individual functions from your notebook or pipeline.")
    print("""
    Example:
        from 4_visualizations import plot_molecular_properties, plot_performance_dashboard
        plot_molecular_properties(smiles_list, y_labels)
        plot_performance_dashboard(results, y_test)
    """)
