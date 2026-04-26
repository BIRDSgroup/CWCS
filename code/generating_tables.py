"""
Generate tables for the CWCS paper (plain tabular text format, no LaTeX).

Tables:
1. Validation data (PMIDs, total genes, OMIM-listed genes per disease)
2. Graph structure per disease (nodes, G->D edges, G->G edges, total edges)
3. Confusion matrix comparison across all methods
4. Comprehensive classification metrics (cut-off, precision, recall, F1, macro avg, PR-AUC)

Usage: python generating_tables.py
"""

import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_curve, auc, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.preprocessing import QuantileTransformer, MinMaxScaler
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# CONFIG
# ============================================================================

BIB_FILE = '../data/complete_data_bibliometrics_with_all_diseases_biobert_svm_prediction_updated.tsv'
OMNIPATH_FILE = '../data/omnipath_gene_regulatory_network.tsv'
RESULTS_FILE = '../results/cwcs_output/result_data_v17.csv'

K_RRF = 60

DISEASE_DISPLAY_NAMES = {
    'Breast_cancer_somatic': 'Breast cancer',
    'Colorectal_cancer_somatic': 'Colorectal cancer',
    'Gastric_cancer_somatic': 'Gastric cancer',
    'Hepatocellular_carcinoma_somatic': 'Hepatocellular carcinoma',
    'Leukemia_acute_myeloid_somatic': 'Leukemia acute myeloid',
    'Myocardial_infarction_susceptibility_to': 'Myocardial infarction',
    'Ovarian_cancer_somatic': 'Ovarian cancer',
    'Tetralogy_of_Fallot': 'Tetralogy of Fallot',
    'Alzheimer_Disease': 'Alzheimer Disease',
    'Parkinson_Disease': 'Parkinson Disease',
}


# ============================================================================
# TABLE 1: Validation data (PMIDs, total genes, OMIM-listed genes)
# ============================================================================

def generate_validation_data_table():
    bib = pd.read_csv(BIB_FILE, sep='\t')

    rows = []
    for disease in bib['disease'].unique():
        ds = bib[bib['disease'] == disease]
        rows.append({
            'Disease': DISEASE_DISPLAY_NAMES.get(disease, disease),
            'PMIDs': len(ds),
            'Total Genes': ds['id1'].nunique(),
            'OMIM Genes': ds[ds['label'] == 1]['id1'].nunique(),
        })

    df = pd.DataFrame(rows)
    return df


# ============================================================================
# TABLE 2: Graph structure per disease
# ============================================================================

def generate_graph_table():
    bib = pd.read_csv(BIB_FILE, sep='\t')
    omni = pd.read_csv(OMNIPATH_FILE, sep='\t')

    rows = []
    for disease in bib['disease'].unique():
        ds = bib[bib['disease'] == disease]
        n_genes = ds['id1'].nunique()
        nodes = n_genes + 1  # +1 for disease node
        gd_edges = n_genes
        symbols = set(ds['Symbol'].dropna().astype(str).unique())
        gg_mask = omni['source_gene'].isin(symbols) & omni['target_gene'].isin(symbols)
        gg_edges = gg_mask.sum()
        total = gd_edges + gg_edges

        rows.append({
            'Disease': DISEASE_DISPLAY_NAMES.get(disease, disease),
            'Nodes': nodes,
            'G-D Edges': gd_edges,
            'G-G Edges': gg_edges,
            'Total Edges': total,
        })

    df = pd.DataFrame(rows)
    return df


# ============================================================================
# TABLE 3: Confusion matrix comparison
# ============================================================================

def generate_confusion_table():
    df = pd.read_csv(RESULTS_FILE)
    df = df[df['label'].notna() & (df['paper_count'] > 1)].copy()

    # Compute RRF fusions
    r_mc = df['MultiCens_Score'].fillna(0).rank(ascending=False)
    for mcol, mname in [('Causal_Ratio', 'CausalRatio'), ('OpenAI', 'GPT-4o'), ('MedLLaMA', 'MMedLlama-3')]:
        r2 = df[mcol].fillna(0).rank(ascending=False)
        df[f'RRF_MultiCens_{mname}'] = (1.0 / (K_RRF + r_mc)) + (1.0 / (K_RRF + r2))

    # Scale
    qt = QuantileTransformer(output_distribution='uniform', random_state=42)
    for col in ['MultiCens_Score', 'Fusion_RRF',
                'RRF_MultiCens_CausalRatio', 'RRF_MultiCens_GPT-4o', 'RRF_MultiCens_MMedLlama-3']:
        df[col] = qt.fit_transform(df[[col]])

    scaler = MinMaxScaler()
    for col in ['VQ_star', 'Causal_Ratio', 'OpenAI', 'MedLLaMA']:
        df[col] = scaler.fit_transform(df[[col]])

    methods = [
        ('VQ_star', 'CWCS-TD'),
        ('Causal_Ratio', 'CausalRatio'),
        ('OpenAI', 'GPT-4o'),
        ('MedLLaMA', 'MMedLlama-3'),
        ('MultiCens_Score', 'CWCS-Net'),
        ('RRF_MultiCens_CausalRatio', 'CWCS-Net+CausalRatio'),
        ('RRF_MultiCens_GPT-4o', 'CWCS-Net+GPT-4o'),
        ('RRF_MultiCens_MMedLlama-3', 'CWCS-Net+MMedLlama-3'),
        ('Fusion_RRF', 'CWCS-Net+CWCS-TD'),
    ]

    y = df['label'].astype(int).values
    rows = []
    for col, name in methods:
        scores = df[col].fillna(0).values
        prec, rec, thresh = precision_recall_curve(y, scores)
        f1 = [2 * p * r / (p + r) if (p + r) > 0 else 0 for p, r in zip(prec[:-1], rec[:-1])]
        best_t = thresh[int(np.argmax(f1))]
        y_pred = (scores >= best_t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
        rows.append({'Model': name, 'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn})

    out = pd.DataFrame(rows)
    return out


# ============================================================================
# TABLE 4: Comprehensive classification metrics
# ============================================================================

def generate_classification_metrics_table():
    df = pd.read_csv(RESULTS_FILE)
    df = df[df['label'].notna() & (df['paper_count'] > 1)].copy()

    r_mc = df['MultiCens_Score'].fillna(0).rank(ascending=False)
    for mcol, mname in [('Causal_Ratio', 'CausalRatio'), ('OpenAI', 'GPT-4o'), ('MedLLaMA', 'MMedLlama-3')]:
        r2 = df[mcol].fillna(0).rank(ascending=False)
        df[f'RRF_MultiCens_{mname}'] = (1.0 / (K_RRF + r_mc)) + (1.0 / (K_RRF + r2))

    np.random.seed(42)
    df['Random_Score'] = np.random.uniform(0, 1, size=len(df))

    qt = QuantileTransformer(output_distribution='uniform', random_state=42)
    for col in ['MultiCens_Score', 'Fusion_RRF',
                'RRF_MultiCens_CausalRatio', 'RRF_MultiCens_GPT-4o', 'RRF_MultiCens_MMedLlama-3']:
        df[col] = qt.fit_transform(df[[col]])

    scaler = MinMaxScaler()
    for col in ['VQ_star', 'Causal_Ratio', 'OpenAI', 'MedLLaMA']:
        df[col] = scaler.fit_transform(df[[col]])

    methods = [
        ('Random_Score', 'Random Classifier'),
        ('Causal_Ratio', 'CausalRatio'),
        ('VQ_star', 'CWCS-TD'),
        ('OpenAI', 'GPT-4o'),
        ('MedLLaMA', 'MMedLlama-3'),
        ('MultiCens_Score', 'CWCS-Net'),
        ('RRF_MultiCens_CausalRatio', 'CWCS-Net+CausalRatio'),
        ('RRF_MultiCens_GPT-4o', 'CWCS-Net+GPT-4o'),
        ('RRF_MultiCens_MMedLlama-3', 'CWCS-Net+MMedLlama-3'),
        ('Fusion_RRF', 'CWCS-Net+CWCS-TD'),
    ]

    y = df['label'].astype(int).values
    rows = []
    for col, name in methods:
        scores = df[col].fillna(0).values
        prec, rec, thresh = precision_recall_curve(y, scores)
        f1 = [2 * p * r / (p + r) if (p + r) > 0 else 0 for p, r in zip(prec[:-1], rec[:-1])]
        best_t = thresh[int(np.argmax(f1))]
        y_pred = (scores >= best_t).astype(int)

        rows.append({
            'Model': name,
            'Cut-off': round(best_t, 2),
            'Causal_Prec': round(precision_score(y, y_pred, pos_label=1, zero_division=0), 3),
            'Causal_Recall': round(recall_score(y, y_pred, pos_label=1, zero_division=0), 3),
            'Causal_F1': round(f1_score(y, y_pred, pos_label=1, zero_division=0), 3),
            'Macro_Prec': round(precision_score(y, y_pred, average='macro', zero_division=0), 3),
            'Macro_Recall': round(recall_score(y, y_pred, average='macro', zero_division=0), 3),
            'Macro_F1': round(f1_score(y, y_pred, average='macro', zero_division=0), 3),
            'PR-AUC': round(auc(rec, prec), 3),
        })

    out = pd.DataFrame(rows)
    return out


# ============================================================================
# HELPER: Print table nicely
# ============================================================================

def _print_table(title, df):
    width = max(len(title), 60)
    print("=" * width)
    print(title)
    print("=" * width)
    print(df.to_string(index=False))
    print()


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)

    _print_table("TABLE 1: Validation data", generate_validation_data_table())
    _print_table("TABLE 2: Graph structure per disease", generate_graph_table())
    _print_table("TABLE 3: Confusion matrix comparison", generate_confusion_table())
    _print_table("TABLE 4: Comprehensive classification metrics", generate_classification_metrics_table())
