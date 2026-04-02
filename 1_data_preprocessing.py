# ============================================================
# STEP 1: DATA PREPROCESSING
# Drug Toxicity Prediction - CodeCure Biohackathon Track A
# ============================================================

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem
from rdkit.Chem import Draw
import warnings
warnings.filterwarnings('ignore')

# -------------------------------------------------------
# LOAD TOX21 DATASET
# Download from: https://www.kaggle.com/datasets/epicskills/tox21-dataset
# Place the CSV in the same folder as this script
# -------------------------------------------------------

def load_tox21(filepath='tox21.csv'):
    df = pd.read_csv(filepath)
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    return df


# -------------------------------------------------------
# GENERATE MOLECULAR FINGERPRINTS FROM SMILES
# Morgan Fingerprints (ECFP4) - most common for toxicity
# -------------------------------------------------------

def smiles_to_morgan_fp(smiles, radius=2, n_bits=2048):
    """Convert SMILES string to Morgan fingerprint (bit vector)."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
        return list(fp)
    except:
        return None


# -------------------------------------------------------
# GENERATE RDKIT MOLECULAR DESCRIPTORS
# These are interpretable features (MW, logP, etc.)
# -------------------------------------------------------

def smiles_to_descriptors(smiles):
    """Extract 200 RDKit molecular descriptors from SMILES."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        desc = {}
        for name, func in Descriptors.descList:
            try:
                desc[name] = func(mol)
            except:
                desc[name] = np.nan
        return desc
    except:
        return None


# -------------------------------------------------------
# MAIN PREPROCESSING PIPELINE
# -------------------------------------------------------

def preprocess(filepath='tox21.csv', target_col='NR-AR', smiles_col='smiles'):
    """
    Full preprocessing pipeline:
    - Load data
    - Drop rows with missing SMILES or target
    - Generate fingerprints + descriptors
    - Save processed dataset
    """
    df = load_tox21(filepath)

    # Drop rows where SMILES or target is missing
    df = df[[smiles_col, target_col]].dropna()
    df = df[df[target_col].isin([0, 1])]  # Keep only binary labels
    print(f"\nAfter filtering: {df.shape[0]} samples for target '{target_col}'")

    # --- Generate Morgan Fingerprints ---
    print("\nGenerating Morgan fingerprints...")
    fps = df[smiles_col].apply(smiles_to_morgan_fp)
    valid_mask = fps.notna()
    df = df[valid_mask].reset_index(drop=True)
    fps = fps[valid_mask].reset_index(drop=True)

    fp_df = pd.DataFrame(fps.tolist(), columns=[f'fp_{i}' for i in range(2048)])

    # --- Generate Molecular Descriptors ---
    print("Generating molecular descriptors...")
    desc_list = df[smiles_col].apply(smiles_to_descriptors)
    desc_df = pd.DataFrame(desc_list.tolist())

    # Drop constant or all-NaN columns
    desc_df = desc_df.dropna(axis=1, how='all')
    desc_df = desc_df.loc[:, desc_df.nunique() > 1]
    desc_df = desc_df.fillna(desc_df.median())

    # --- Combine all features ---
    X = pd.concat([fp_df.reset_index(drop=True), desc_df.reset_index(drop=True)], axis=1)
    y = df[target_col].reset_index(drop=True)

    print(f"\nFinal feature matrix shape: {X.shape}")
    print(f"Label distribution:\n{y.value_counts()}")

    # Save
    X.to_csv('X_features.csv', index=False)
    y.to_csv('y_labels.csv', index=False)
    df[smiles_col].to_csv('smiles_valid.csv', index=False)
    print("\nSaved: X_features.csv, y_labels.csv, smiles_valid.csv")

    return X, y


if __name__ == '__main__':
    X, y = preprocess(
        filepath='tox21.csv',
        target_col='NR-AR',    # Change to any toxicity endpoint you want
        smiles_col='smiles'
    )
