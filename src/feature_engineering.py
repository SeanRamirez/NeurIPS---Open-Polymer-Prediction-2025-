"""
Feature engineering module for polymer prediction
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression


def calculate_molecular_descriptors(smiles_list):
    """Calculate molecular descriptors from SMILES strings"""
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, rdMolDescriptors
        from rdkit.Chem import AllChem
    except ImportError:
        print("RDKit not available. Install with: pip install rdkit-pypi")
        return pd.DataFrame()
    
    descriptors = []
    
    for i, smiles in enumerate(smiles_list):
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                # Basic descriptors
                desc = {}
                desc['mol_weight'] = Descriptors.MolWt(mol)
                desc['logp'] = Descriptors.MolLogP(mol)
                desc['hbd'] = Descriptors.NumHDonors(mol)
                desc['hba'] = Descriptors.NumHAcceptors(mol)
                desc['rotatable_bonds'] = Descriptors.NumRotatableBonds(mol)
                desc['aromatic_rings'] = Descriptors.NumAromaticRings(mol)
                desc['saturated_rings'] = Descriptors.NumSaturatedRings(mol)
                desc['tpsa'] = Descriptors.TPSA(mol)
                
                # Morgan fingerprints
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
                fp_array = np.array(fp)
                
                # Add fingerprint bits as features
                for j, bit in enumerate(fp_array):
                    desc[f'morgan_bit_{j}'] = int(bit)
                
                descriptors.append(desc)
            else:
                descriptors.append({})
        except:
            descriptors.append({})
    
    return pd.DataFrame(descriptors)


def engineer_features(df, target_cols=None, is_training=True, encoders=None):
    """Engineer features for the dataset"""
    df_eng = df.copy()
    
    # Identify column types
    numeric_cols = df_eng.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df_eng.select_dtypes(include=['object']).columns.tolist()
    
    # Remove target columns from features
    if target_cols and is_training:
        numeric_cols = [col for col in numeric_cols if col not in target_cols]
    
    # Handle categorical variables
    if is_training:
        encoders = {}
        
        for col in categorical_cols:
            if df_eng[col].nunique() < 100:  # Only encode if reasonable number of categories
                le = LabelEncoder()
                df_eng[f'{col}_encoded'] = le.fit_transform(df_eng[col].fillna('missing'))
                encoders[col] = le
            else:
                # For high cardinality, drop or use other encoding
                print(f"High cardinality column {col}: {df_eng[col].nunique()} unique values")
    else:
        # Apply existing encoders
        if encoders:
            for col, le in encoders.items():
                if col in df_eng.columns:
                    df_eng[f'{col}_encoded'] = le.transform(df_eng[col].fillna('missing'))
    
    # Create interaction features for numeric columns
    if len(numeric_cols) > 1:
        for i in range(min(len(numeric_cols), 5)):  # Limit to avoid too many features
            for j in range(i+1, min(len(numeric_cols), 5)):
                col1, col2 = numeric_cols[i], numeric_cols[j]
                df_eng[f'{col1}_times_{col2}'] = df_eng[col1] * df_eng[col2]
    
    # Polynomial features for important numeric columns
    important_numeric = numeric_cols[:3]  # Take first 3 for polynomial features
    for col in important_numeric:
        df_eng[f'{col}_squared'] = df_eng[col] ** 2
    
    # Statistical features
    if len(numeric_cols) > 0:
        df_eng['numeric_mean'] = df_eng[numeric_cols].mean(axis=1)
        df_eng['numeric_std'] = df_eng[numeric_cols].std(axis=1)
    
    if is_training:
        return df_eng, encoders
    else:
        return df_eng


def select_features(X, y, k=100):
    """Select top k features using statistical tests"""
    selector = SelectKBest(score_func=f_regression, k=min(k, X.shape[1]))
    X_selected = selector.fit_transform(X, y)
    
    # Get selected feature names
    selected_features = X.columns[selector.get_support()].tolist()
    
    return X_selected, selected_features, selector
