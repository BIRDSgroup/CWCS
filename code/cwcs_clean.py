#!/usr/bin/env python3

import pandas as pd
import numpy as np
import networkx as nx
import scipy.sparse as sp
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc, classification_report, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer
import os
import sys
import warnings
warnings.filterwarnings('ignore')
# ============================================================================
# CONFIGURATION
# ============================================================================
BASE_PATH = '../data'
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)) if '__file__' in dir() else os.getcwd())

try:
    from calculate_pagerank_rrf import load_unified_data, build_graph
except ImportError:
    print("Warning: Could not import load_unified_data. Ensure paths are correct.")

INPUT_FILE = os.path.join(BASE_PATH, 'complete_data_bibliometrics_with_all_diseases_biobert_svm_prediction_updated.tsv')
OMNIPATH_FILE = os.path.join(BASE_PATH, 'omnipath_gene_regulatory_network.tsv')
OUTPUT_DIR = '../results/cwcs_output'

# LLM Files
OPENAI_FILE = '../results/llm_results/GPT-4o_results.csv'
MEDLLAMA_FILE = '../results/llm_results/MMedLlama_3_results.csv'

# Hyperparameters
ALPHA = 0.5           # Damping factor
OMEGA = 0.5             
K_RRF = 60             

# ============================================================================
# UTILS & MATRIX BUILDERS
# ============================================================================




def row_normalize(M):
    """Row-normalize sparse matrix using LIL format for efficiency."""
    M = M.tolil()
    row_sums = np.array(M.sum(axis=1)).flatten()
    sinks = np.where(row_sums == 0)[0]
    for i in sinks:
        M[i, i] = 1.0
        row_sums[i] = 1.0
    M = M.tocsr()
    r_inv = sp.diags(1.0 / row_sums)
    return r_inv.dot(M)



def scale_scores(df, columns):
    """Scale scores to 0-1."""
    for col in columns:
        if col in df.columns:
            min_val = df[col].min()
            max_val = df[col].max()
            if max_val > min_val:
                df[col] = (df[col] - min_val) / (max_val - min_val)
            else:
                df[col] = 0.5
    return df




def build_supra_adjacency_fixed(G_biblio, omnipath_edges, all_genes, seeds, target_id, omega=0.5):
    """
    Builds the Supra-Adjacency Matrix with directed edges.
    
    Note: build_graph() already creates Disease → Gene edges, so we add them
    as directed edges (no bidirectional conversion needed).
    """
    n = len(all_genes)
    gene_to_idx = {str(gene): i for i, gene in enumerate(all_genes)}
    
    # print(f"\n   [BUILD] Creating Supra-Adjacency Matrix...")
    # print(f"   [BUILD] Total nodes: {n}")
    # print(f"   [BUILD] Target Disease: {target_id}")
    
    dis_idx = gene_to_idx.get(str(target_id))
    if dis_idx is None:
        print(f"   [BUILD] WARNING: Disease '{target_id}' not in gene_to_idx!")
    
    # --- LAYER 1: BIBLIOMETRIC (DIRECTED) ---
    A_bib = sp.lil_matrix((n, n))
    
    edge_count = 0
    disease_edge_count = 0
    
    # Iterate through ALL edges in NetworkX graph
    for u, v, data in G_biblio.edges(data=True):
        u_str = str(u)
        v_str = str(v)
        
        if u_str in gene_to_idx and v_str in gene_to_idx:
            weight = data.get('weight', 1.0)
            i, j = gene_to_idx[u_str], gene_to_idx[v_str]
            
            # Add edge as directed (build_graph already creates Disease → Gene)
            A_bib[i, j] = weight
            
            edge_count += 1
            
            # Track Disease edges
            if u_str == str(target_id) or v_str == str(target_id):
                disease_edge_count += 1
    
    # Add self-loops to preserve weight ratios after row normalization
    # Without this, row_normalize makes every single-edge gene row = 1.0 (losing weights)
    # Self-loop = (1 - weight) so gene with evidence 0.8 sends 80% to disease, keeps 20%
    if dis_idx is not None:
        for u, v, data in G_biblio.edges(data=True):
            u_str, v_str = str(u), str(v)
            if v_str == str(target_id) and u_str in gene_to_idx:
                weight = min(data.get('weight', 1.0), 1.0)
                i = gene_to_idx[u_str]
                A_bib[i, i] = max(A_bib[i, i], 1.0 - weight)

    # print(f"   [BUILD] Total edges added: {edge_count}")
    # print(f"   [BUILD] Disease-Gene edges: {disease_edge_count}")
    
    # Verify Disease connectivity
    if dis_idx is not None:
        dis_out = A_bib[dis_idx, :].nnz
        dis_in = A_bib[:, dis_idx].nnz
        # print(f"   [BUILD] Disease outgoing edges: {dis_out}")
        # print(f"   [BUILD] Disease incoming edges: {dis_in}")
    
    A_bib = A_bib.tocsr()
    
    # --- LAYER 2: OmniPath (DIRECTED) ---
    A_reg = sp.lil_matrix((n, n))
    omnipath_added = 0
    for s, t, w in omnipath_edges:
        s_str, t_str = str(s), str(t)
        if s_str in gene_to_idx and t_str in gene_to_idx:
            i, j = gene_to_idx[s_str], gene_to_idx[t_str]
            A_reg[i, j] = float(w)  # Directed causal edge
            omnipath_added += 1

    # --- EXPERIMENT 3: add self-loops to G-G layer (preserve weights) ---
    # If row sum > 1: rescale all edges so sum = 1 (no self-loop needed)
    # If 0 < row sum <= 1: add self-loop = 1 - row_sum (so row sums to 1, original edge weights preserved)
    # If row sum = 0: standard sink handling (self-loop = 1 by row_normalize later)
    for i in range(n):
        row_sum = float(A_reg[i, :].sum())
        if row_sum > 1.0:
            for j in range(n):
                if A_reg[i, j] != 0:
                    A_reg[i, j] = A_reg[i, j] / row_sum
        elif 0 < row_sum < 1.0:
            A_reg[i, i] = 1.0 - row_sum

    A_reg = A_reg.tocsr()
    # print(f"   [BUILD] OmniPath edges added: {omnipath_added}")
    
    # Normalize Layers
    A_bib_norm = row_normalize(A_bib)
    A_reg_norm = row_normalize(A_reg)
    
    # --- EXPERIMENT 4: coupling = omega for all genes in G-G, 0 for others ---
    I_coupling = sp.lil_matrix((n, n))
    # Note: row sums have been modified by self-loops from Exp 3, so use original presence check
    reg_has_edge = [False] * n
    for s, t, w in omnipath_edges:
        s_str, t_str = str(s), str(t)
        if s_str in gene_to_idx:
            reg_has_edge[gene_to_idx[s_str]] = True
        if t_str in gene_to_idx:
            reg_has_edge[gene_to_idx[t_str]] = True
    for idx in range(n):
        if reg_has_edge[idx]:
            I_coupling[idx, idx] = omega
    I_coupling = I_coupling.tocsr()
    
    # Build Block Matrix
    A_bib_scaled = A_bib_norm * (1 - omega)
    A_reg_scaled = A_reg_norm * (1 - omega)
    
    M_supra = sp.bmat([
        [A_bib_scaled, I_coupling],
        [I_coupling,   A_reg_scaled]
    ], format='csr')
    
    M_supra = row_normalize(M_supra)
    return M_supra, gene_to_idx, n


# ============================================================================
# CORE MULTICENS FUNCTIONS
# ============================================================================



def right_new_local_centrality_st(A_tilde_full, num_layers, target_tissue, target_gene_weights_local, p=0.9):
    N = A_tilde_full.shape[0]
    n = int(N / num_layers)
    start_row = target_tissue * n
    end_row = (target_tissue + 1) * n
    
    sub_A = A_tilde_full[start_row:end_row, start_row:end_row]
    
    v_sub = np.zeros(n)
    for idx, weight in target_gene_weights_local.items():
        if idx < n: v_sub[idx] = float(weight)
            
    if v_sub.sum() > 0: v_sub = v_sub / v_sub.sum()
        
    l_sub = v_sub.copy()
    # sub_A_t = sub_A.T
    sub_A_t = sub_A 
    
    for _ in range(100):
        l_new = p * sub_A_t.dot(l_sub) + (1 - p) * v_sub
        if np.linalg.norm(l_new - l_sub, 1) < 1e-6:
            l_sub = l_new
            break
        l_sub = l_new
    l_full = np.zeros(N)
    l_full[start_row:end_row] = l_sub
    return l_full



def right_target_global_centrality_t(A_tilde_full, num_layers, target_tissue, target_gene_weights_local, p=0.9):
    N = A_tilde_full.shape[0]
    n = int(N / num_layers)
    
    l = right_new_local_centrality_st(A_tilde_full, num_layers, target_tissue, target_gene_weights_local, p)
    
    A = A_tilde_full.copy()
    A[:n, n:] = 0
    A[n:, :n] = 0
    C = A_tilde_full - A 
    
    v = np.zeros(N)
    start_row = target_tissue * n
    for idx, weight in target_gene_weights_local.items():
        v[start_row + idx] = float(weight)
        
    if v.sum() > 0: v = v / v.sum()
        
    g = v.copy()
    # M_t = A_tilde_full.T
    M_t = A_tilde_full
    # C_t = C.T
    C_t = C
    injection = p * C_t.dot(l)
    
    for _ in range(100):
        g_new = p * M_t.dot(g) + injection + (1 - p) * v
        if np.linalg.norm(g_new - g, 1) < 1e-6:
            g = g_new
            break
        g = g_new
    
    new_g = g.copy()
    if target_tissue == 1:
        if new_g[:n].max() > 0: new_g[:n] = g[:n] / g[:n].max()
    elif target_tissue == 0:
        if new_g[n:].max() > 0: new_g[n:] = g[n:] / g[n:].max()
            
    return l, new_g


# ============================================================================
# PATH CONNECTIVITY DIAGNOSTICS
# ============================================================================



def calculate_rrf(matrix_scores, vq_map, k=60):
    genes = list(matrix_scores.keys())
    if not genes: return {}
    results = []
    for gene in genes:
        results.append({'gene': gene, 'mat': matrix_scores.get(gene, 0), 'vq': vq_map.get(gene, 0)})
    df = pd.DataFrame(results)
    
    df['r_mat'] = df['mat'].rank(ascending=False)
    df['r_vq'] = df['vq'].rank(ascending=False)
    
    df['score'] = (1 / (k + df['r_mat'])) + (1 / (k + df['r_vq']))
    return dict(zip(df['gene'], df['score']))



def load_llm_scores(filepath, df_full):
    if not os.path.exists(filepath): return {}
    llm_df = pd.read_csv(filepath)
    if 'id1' in llm_df.columns: llm_df['id1'] = llm_df['id1'].astype(str).str.replace(r'\.0$', '', regex=True)
    if 'id2' in llm_df.columns: llm_df['id2'] = llm_df['id2'].astype(str).str.replace(r'\.0$', '', regex=True)
    
    dis_map = {}
    if 'disease' in df_full.columns:
        temp = df_full[['id2', 'disease']].drop_duplicates()
        dis_map = dict(zip(temp['id2'].astype(str).str.replace(r'\.0$', '', regex=True), temp['disease']))
    
    score_map = {}
    for _, row in llm_df.iterrows():
        d_key = str(row['id2'])
        d_name = dis_map.get(d_key, d_key)
        val = float(row.get('score', row.get('probability', row.get('llm_score', 0))))
        relationship_status = row.get('relationship', row.get('llm_relationship', row.get('label', row.get('prediction', ''))))
        if isinstance(relationship_status, str):
            status_lower = relationship_status.lower()
            if ('negative' in status_lower or 'not causal' in status_lower or 
                'non-causal' in status_lower or 'no association' in status_lower):
                if val > 0.5: val = 1.0 - val
            elif('causal' in status_lower):
                if val < 0.5: val = 1.0 - val
        if pd.notna(val): score_map[(d_name, str(row['id1']))] = val
            
    return score_map



def analyze_regulatory_network_effect(G_biblio, omnipath_edges, g_map, n_genes, s_total, target_id, label_map):
    """
    Deep analysis of regulatory network effect on rankings.
    """
    
    # Identify genes in each layer
    bib_genes = set()
    reg_genes = set()
    
    # Genes in bibliometric layer (have Disease->Gene edge)
    target_str = str(target_id)
    if target_str in G_biblio.nodes():
        bib_genes = set([str(g) for g in G_biblio.successors(target_str)])
    
    # Genes in regulatory layer (appear in OmniPath edges)
    for s, t, w in omnipath_edges:
        reg_genes.add(str(s))
        reg_genes.add(str(t))
    
    # Classify genes
    only_bib = bib_genes - reg_genes
    only_reg = reg_genes - bib_genes
    both_layers = bib_genes & reg_genes
    
    
    # Analyze scores by layer
    only_bib_scores = {g: s_total.get(g, 0) for g in only_bib if g in s_total}
    only_reg_scores = {g: s_total.get(g, 0) for g in only_reg if g in s_total}
    both_scores = {g: s_total.get(g, 0) for g in both_layers if g in s_total}
    
    # Top genes from each category
    
    
    
    all_ranked = sorted(s_total.items(), key=lambda x: x[1], reverse=True)
    all_ranked = [(g, s) for g, s in all_ranked if str(g) != target_str]

    top_10_reg = [g for g, _ in all_ranked[:10] if str(g) in only_reg]
    
    return {
        'only_bib': list(only_bib),
        'only_reg': list(only_reg),
        'both_layers': list(both_layers),
        'only_bib_scores': only_bib_scores,
        'only_reg_scores': only_reg_scores,
        'both_scores': both_scores,
        'top_10_reg': top_10_reg
    }


# ============================================================================
# MAIN
# ============================================================================



def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Loading Data...")
    df_full = load_unified_data(min_papers=1, file_path=INPUT_FILE)
    df_full['id1'] = df_full['id1'].astype(str).str.replace(r'\.0$', '', regex=True)
    
    openai_map = load_llm_scores(OPENAI_FILE, df_full)
    medllama_map = load_llm_scores(MEDLLAMA_FILE, df_full)

    omnipath_edges = []
    sym_map = {}
    if os.path.exists(OMNIPATH_FILE) and 'Symbol' in df_full.columns:
        c_df = pd.read_csv(OMNIPATH_FILE, sep='\t')
        sym_map = dict(zip(df_full['Symbol'].astype(str), df_full['id1'].astype(str)))
        for _, row in c_df.iterrows():
            s = sym_map.get(str(row['source_gene']))
            t = sym_map.get(str(row['target_gene']))
            w = row.get('score', 1.0)
            if s and t: omnipath_edges.append((s, t, w))  # hub scoring: natural direction
    
    # Analyze regulatory network genes
            
    diseases = df_full['disease'].unique()
    all_results = []
    disease_metrics = []
    
    for disease in diseases:
        df_sub = df_full[df_full['disease'] == disease].copy()
        if len(df_sub) < 20: continue
        
        # print(f"\n{'='*60}")
        # print(f"PROCESSING: {disease}")
        # print(f"{'='*60}")

        if 'pred_label' in df_sub.columns:
            causal_ratio_map = df_sub.groupby('id1')['pred_label'].mean().to_dict()
        else:
            causal_ratio_map = {}
        
        vq_map = dict(zip(df_sub['id1'].astype(str), df_sub['vq*']))
        label_map = dict(zip(df_sub['id1'].astype(str), df_sub['label'].fillna(0)))
        paper_counts = df_sub.groupby('id1').size().to_dict()

        # Build NetworkX graph
        G, target_id, omim_seeds = build_graph(df_sub, omnipath_df=None)
        
        
        # --- SELECT SEEDS ---
        if 'pred_label' in df_sub.columns:
            svm_seeds_raw = df_sub[df_sub['pred_label'] == 1]['id1'].unique()
            seeds = [s for s in svm_seeds_raw if s in G.nodes()]
        else:
            seeds = omim_seeds
        
        
        
        
        universe = list(G.nodes())
        
        # --- BUILD SUPRA MATRIX (FIXED VERSION) ---
        M_supra, g_map, n_genes = build_supra_adjacency_fixed(
            G, omnipath_edges, universe, seeds, target_id, omega=OMEGA
        )

        # --- EXPERIMENT 4: disease-only restart ---
        seeds_local_weights = {}
        target_str = str(target_id)
        if target_str in g_map:
            seeds_local_weights[g_map[target_str]] = 1.0
        
        # # --- RUN MULTICENS ---
        # print("\n--- RUNNING MULTICENS ---")
        
        l_vec, g_vec = right_target_global_centrality_t(
            A_tilde_full=M_supra, num_layers=2, target_tissue=0, 
            target_gene_weights_local=seeds_local_weights, p=0.75
        )
        
        s_total = {}
        for gene, idx in g_map.items():
            raw_sum = g_vec[idx] + g_vec[idx + n_genes]
            s_total[gene] = raw_sum  # No log transformation, use raw score
        
        # --- REGULATORY NETWORK EFFECT ANALYSIS ---
        reg_analysis = analyze_regulatory_network_effect(
            G, omnipath_edges, g_map, n_genes, s_total, target_id, label_map
        )
            

        # --- METRICS ---
        f_rrf = calculate_rrf(s_total, vq_map, K_RRF)
        
        temp_res = []
        for gene, score in s_total.items():
            if str(gene) == str(target_id): continue
            temp_res.append({
                'gene': gene,
                'MultiCens_Score': score,
                'label': label_map.get(gene, 0),
                'paper_count': paper_counts.get(gene, 1)
            })
        
        temp_df = pd.DataFrame(temp_res)
        if not temp_df.empty:
            temp_df = scale_scores(temp_df, ['MultiCens_Score'])
            temp_mask = temp_df['paper_count'] > 1
            if temp_mask.sum() > 5:
                y_d = temp_df.loc[temp_mask, 'label'].astype(int)
                s_d = temp_df.loc[temp_mask, 'MultiCens_Score']
                if y_d.sum() > 0:
                    precision, recall, _ = precision_recall_curve(y_d, s_d)
                    curr_auc = auc(recall, precision)
                    disease_metrics.append({'disease': disease, 'PR-AUC': curr_auc})
                    # print(f"   PR-AUC for {disease}: {curr_auc:.4f}")

        # Add to results with layer information
        for gene, score in s_total.items():
            if str(gene) == str(target_id): continue
            gene_str = str(gene)
            layer_type = 'unknown'
            if gene_str in reg_analysis['only_bib']:
                layer_type = 'bibliometric_only'
            elif gene_str in reg_analysis['only_reg']:
                layer_type = 'regulatory_only'
            elif gene_str in reg_analysis['both_layers']:
                layer_type = 'both_layers'
            
            all_results.append({
                'disease': disease,
                'gene': gene,
                'MultiCens_Score': score,
                'Fusion_RRF': f_rrf.get(gene, 0),
                'VQ_star': vq_map.get(gene, 0),
                'OpenAI': openai_map.get((disease, gene), 0),
                'MedLLaMA': medllama_map.get((disease, gene), 0),
                'Causal_Ratio': causal_ratio_map.get(gene, 0),
                'label': label_map.get(gene, 0),
                'paper_count': paper_counts.get(gene, 1),
                'layer_type': layer_type
            })
        
    results_df = pd.DataFrame(all_results)
    results_df = scale_scores(results_df, ['MultiCens_Score', 'Fusion_RRF'])
    results_df_filtered = results_df[results_df['paper_count'] > 1].copy()
    output_file = os.path.join(OUTPUT_DIR, 'result_data_v17.csv')
    results_df_filtered.to_csv(output_file, index=False)
    plt.figure(figsize=(8, 6))
    mask = results_df_filtered['label'].notna()
    y_true = results_df_filtered.loc[mask, 'label'].astype(int).values
    pos_rate = y_true.mean()
    plt.axhline(y=pos_rate, ls='--', color='gray', label=f'Random ({pos_rate:.3f})')

    methods = [
        ('Fusion_RRF', 'CWCS-Net + CWCS-TD', 'green'),
        ('MultiCens_Score','CWCS-Net','orange'),
        ('Causal_Ratio', 'Causal Ratio', 'cyan'),
        ('VQ_star', 'CWCS-TD', 'blue'),
        ('OpenAI', 'GPT-4o', 'purple'),
        ('MedLLaMA', 'MMedLlama-3', 'red')

    ]
    for col, label, color in methods:
        if col not in results_df_filtered.columns: continue
        scores = results_df_filtered.loc[mask, col].values
        if np.all(scores == 0): continue
        precision, recall, _ = precision_recall_curve(y_true, scores)
        s = auc(recall, precision)
        plt.plot(recall, precision, lw=2, color=color, label=f'{label} ({s:.3f})')

    plt.xlabel('Recall')
    plt.ylabel('Precision')
    # plt.title('Overall Precision-Recall Curve (All Diseases)')
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.5)
    plt.tight_layout()
    
    # Save PR curve plot
    pr_curve_file = os.path.join(OUTPUT_DIR, 'precision_recall_curve.png')
    plt.savefig(pr_curve_file, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Saved PR curve to: {pr_curve_file}")
    plt.figure(figsize=(8, 6))
    total_positives = y_true.sum()
    max_k = min(len(y_true), 200)
    x_k = np.arange(1, max_k + 1)

    for col, label, color in methods:
        if col not in results_df_filtered.columns: continue
        scores = results_df_filtered.loc[mask, col].values
        if np.all(scores == 0): continue
        sorted_indices = np.argsort(scores)[::-1]
        sorted_labels = y_true[sorted_indices]
        cum_tp = np.cumsum(sorted_labels)
        recall_at_k = cum_tp[:max_k] / total_positives
        plt.plot(x_k, recall_at_k, lw=2, color=color, label=f'{label}')

    plt.xlabel('K (Top Genes Retrieved)')
    plt.ylabel('Recall @ K')
    # plt.title('Overall Recall @ K (All Diseases)')
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.5)
    plt.tight_layout()
    
    # Save Recall @ K plot
    recall_k_file = os.path.join(OUTPUT_DIR, 'recall_at_k_curve.png')
    plt.savefig(recall_k_file, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Saved Recall @ K curve to: {recall_k_file}")
    
    
    
    
    print(f"\nResults saved to {output_file}")



# =============================================================================
# EVALUATION CONFIGURATION (from Cell 1)
# =============================================================================

RESULTS_FILE = "../results/cwcs_output/result_data_v17.csv"

# Methods to combine with MultiCens for RRF (each gets its own RRF fusion)
RRF_PARTNER_METHODS = [
    ('VQ_star', 'CWCS-TD'),
    ('Causal_Ratio', 'CausalRatio'),
    ('OpenAI', 'GPT-4o'),
    ('MedLLaMA', 'MMedLlama-3')
]

# Base methods to analyze
BASE_METHODS = [
    ('MultiCens_Score', 'CWCS-Net'),
    ('VQ_star', 'CWCS-TD'),
    ('Causal_Ratio', 'CausalRatio'),
    ('OpenAI', 'GPT-4o'),
    ('MedLLaMA', 'MMedLlama-3')
]


# =============================================================================
# PART 2: EVALUATION & REPORTING
# =============================================================================
# Reads the output CSV from main() and generates:
#   - Disease-wise PR-AUC, Recall@K, F1 scores
#   - Classification reports with optimal cutoffs
#   - PR curves and Recall@K plots
#   - Global summary across all diseases
# =============================================================================

def calculate_rrf_pairwise(df, method1, method2, k=60):
    """
    Calculate Reciprocal Rank Fusion (RRF) score combining exactly 2 methods.
    Uses pandas .rank() to match the original multicens_with_TD.py implementation.
    
    RRF formula: RRF(d) = sum over all rankings r: 1 / (k + r(d))
    where k is a constant (typically 60) and r(d) is the rank of document d in ranking r.
    
    Args:
        df: DataFrame with method scores
        method1: First method column name (e.g., 'MultiCens_Score')
        method2: Second method column name (e.g., 'VQ_star')
        k: RRF constant (default 60)
    
    Returns:
        Series with RRF scores for each row
    """
    # Use pandas rank() to match original implementation exactly
    r1 = df[method1].fillna(0).rank(ascending=False)
    r2 = df[method2].fillna(0).rank(ascending=False)
    
    rrf_scores = (1.0 / (k + r1)) + (1.0 / (k + r2))
    
    return rrf_scores


def calculate_recall_at_k(y_true, scores, k):
    """Calculate Recall@K."""
    if len(y_true) == 0 or np.sum(y_true) == 0:
        return 0.0
    
    sorted_indices = np.argsort(scores)[::-1]
    sorted_labels = np.array(y_true)[sorted_indices]
    
    top_k_labels = sorted_labels[:k]
    tp_at_k = np.sum(top_k_labels)
    total_positives = np.sum(y_true)
    
    return tp_at_k / total_positives if total_positives > 0 else 0.0


def calculate_pr_auc(y_true, scores):
    """Calculate PR-AUC."""
    if len(y_true) == 0 or np.sum(y_true) == 0:
        return 0.0
    
    try:
        precision, recall, _ = precision_recall_curve(y_true, scores)
        return auc(recall, precision)
    except:
        return 0.0


def find_optimal_threshold(y_true, scores):
    """Find optimal threshold that maximizes F1 score."""
    if len(y_true) == 0 or np.sum(y_true) == 0:
        return 0.5, {}
    
    try:
        precision, recall, thresholds = precision_recall_curve(y_true, scores)
        
        # Calculate F1 for each threshold
        f1_scores = []
        for i in range(len(thresholds)):
            if precision[i] + recall[i] > 0:
                f1 = 2 * precision[i] * recall[i] / (precision[i] + recall[i])
            else:
                f1 = 0
            f1_scores.append(f1)
        
        if len(f1_scores) == 0:
            return 0.5, {}
        
        best_idx = np.argmax(f1_scores)
        best_threshold = thresholds[best_idx]
        
        # Generate predictions with optimal threshold
        y_pred = (scores >= best_threshold).astype(int)
        
        return best_threshold, {
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'threshold': best_threshold
        }
    except:
        return 0.5, {}


def generate_classification_report_at_threshold(y_true, scores, threshold):
    """Generate classification report at a specific threshold."""
    y_pred = (scores >= threshold).astype(int)
    
    try:
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        return report
    except:
        return {}


def plot_pr_curve_all_methods(df, methods, output_dir, title_suffix=''):
    """
    Generate and save PR curve for all methods.
    
    Args:
        df: DataFrame with method scores and labels
        methods: List of (col_name, display_name) tuples
        output_dir: Directory to save plot
        title_suffix: Optional suffix for title (e.g., disease name)
    """
    y_true = df['label'].astype(int).values
    if np.sum(y_true) == 0:
        return None
    
    fig, ax = plt.subplots(figsize=(8, 6))
    pos_rate = y_true.mean()
    ax.axhline(y=pos_rate, ls='--', color='gray', alpha=0.5, label=f'Random ({pos_rate:.3f})')

    # Distinct color mapping for each method
    method_colors = {
        'CWCS-Net+CWCS-TD': 'green',           # Sea Green
        'CWCS-Net+CausalRatio': 'cyan',    # Tomato Red
        'CWCS-Net+GPT-4o': 'purple',         # Medium Purple
        'CWCS-Net+MMedLlama-3': 'red',      # Dark Orange
    }
    
    # Fallback colors for any other methods
    # fallback_colors = ['#4169E1', '#32CD32', '#FF1493', '#00CED1', '#FFD700', '#8B4513']
    fallback_colors = ['red']
    
    
    auc_scores = {}
    color_idx = 0
    for col, label in methods:
        # Only plot RRF fusion methods (skip single methods)
        if not label.startswith('CWCS-Net+'):
            continue
            
        if col not in df.columns:
            continue
        scores = df[col].fillna(0).values
        if np.all(scores == 0):
            continue
        
        precision, recall, _ = precision_recall_curve(y_true, scores)
        auc_val = auc(recall, precision)
        auc_scores[label] = auc_val
        
        # Get color from mapping or fallback
        color = method_colors.get(label, fallback_colors[color_idx % len(fallback_colors)])
        color_idx += 1
        
        ax.plot(recall, precision, lw=2.5, color=color, label=f'{label} ({auc_val:.3f})')
    
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    title = f'Precision-Recall Curve: All Methods{" - " + title_suffix if title_suffix else ""}'
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    # ax.set_xlim([0, 1])
    # ax.set_ylim([0, 1])
    
    plt.tight_layout()
    safe_suffix = title_suffix.replace(' ', '_').replace('/', '_') if title_suffix else 'overall'
    filename = os.path.join(output_dir, f'pr_curve_{safe_suffix}.png')
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    
    return auc_scores, filename


def plot_recall_at_k_all_methods(df, methods, output_dir, max_k=200, title_suffix=''):
    """
    Generate and save Recall@K curve for all methods.
    
    Args:
        df: DataFrame with method scores and labels
        methods: List of (col_name, display_name) tuples
        output_dir: Directory to save plot
        max_k: Maximum K value to plot
        title_suffix: Optional suffix for title
    """
    y_true = df['label'].astype(int).values
    total_positives = np.sum(y_true)
    if total_positives == 0:
        return None
    
    max_k = min(max_k, len(y_true))
    x_k = np.arange(1, max_k + 1)
    
    fig, ax = plt.subplots(figsize=(8, 6))

    # Distinct color mapping for each method
    method_colors = {
        'CWCS-Net+CWCS-TD': 'green',           # Sea Green
        'CWCS-Net+CausalRatio': 'cyan',    # Tomato Red
        'CWCS-Net+GPT-4o': 'purple',         # Medium Purple
        'CWCS-Net+MMedLlama-3': 'red',      # Dark Orange
    }

    
    # Fallback colors for any other methods
    # fallback_colors = ['#4169E1', '#32CD32', '#FF1493', '#00CED1', '#FFD700', '#8B4513']
    fallback_colors = ['red']
    
    
    color_idx = 0
    for col, label in methods:
        # Only plot RRF fusion methods (skip single methods)
        if not label.startswith('CWCS-Net+'):
            continue
            
        if col not in df.columns:
            continue
        scores = df[col].fillna(0).values
        if np.all(scores == 0):
            continue
        
        sorted_indices = np.argsort(scores)[::-1]
        sorted_labels = y_true[sorted_indices]
        cum_tp = np.cumsum(sorted_labels)
        recall_at_k = cum_tp[:max_k] / total_positives
        
        # Get color from mapping or fallback
        color = method_colors.get(label, fallback_colors[color_idx % len(fallback_colors)])
        color_idx += 1
        
        ax.plot(x_k, recall_at_k, lw=2.5, color=color, label=f'{label}')
    
    ax.set_xlabel('K (Top Genes Retrieved)')
    ax.set_ylabel('Recall @ K')
    title = f'Recall @ K: All Methods{" - " + title_suffix if title_suffix else ""}'
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    # ax.set_xlim([1, max_k])
    # ax.set_ylim([0, 1])
    
    plt.tight_layout()
    safe_suffix = title_suffix.replace(' ', '_').replace('/', '_') if title_suffix else 'overall'
    filename = os.path.join(output_dir, f'recall_at_k_{safe_suffix}.png')
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    
    return filename


def evaluate():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # print("=" * 80)
    # print("DISEASE-WISE REPORT GENERATOR")
    # print("=" * 80)
    
    # Load data
    if not os.path.exists(RESULTS_FILE):
        print(f"ERROR: Results file not found: {RESULTS_FILE}")
        print("Please run multicens_with_TD.py first to generate results.")
        return
    
    df = pd.read_csv(RESULTS_FILE)

    # Filter valid samples
    df = df[df['label'].notna() & (df['paper_count'] > 1)].copy()
    
    # Calculate RRF of MultiCens with EACH method individually
    # Matching multicens_with_TD.py logic exactly:
    # - Fusion_RRF (CWCS-Net+CWCS-TD) already exists in data (calculated before filtering and scaled)
    # - For other methods, calculate RRF using same logic then scale
    # Other partner methods to combine with MultiCens via RRF
    other_partner_methods = [
        ('Causal_Ratio', 'CausalRatio'),
        ('OpenAI', 'GPT-4o'),
        ('MedLLaMA', 'MMedLlama-3')
    ]
    
    # Calculate RRF for other methods using same logic as multicens_with_TD.py
    rrf_columns = []
    for method_col, method_name in other_partner_methods:
        if method_col in df.columns and 'MultiCens_Score' in df.columns:
            rrf_col_name = f'RRF_MultiCens_{method_name}'
            # Use pandas rank() exactly like multicens_with_TD.py
            r1 = df['MultiCens_Score'].fillna(0).rank(ascending=False)
            r2 = df[method_col].fillna(0).rank(ascending=False)
            df[rrf_col_name] = (1.0 / (K_RRF + r1)) + (1.0 / (K_RRF + r2))
            rrf_columns.append(rrf_col_name)
    
    # Scale new RRF columns to 0-1 (matching scale_scores in multicens_with_TD.py)
    for col in rrf_columns:
        min_val = df[col].min()
        max_val = df[col].max()
        if max_val > min_val:
            df[col] = (df[col] - min_val) / (max_val - min_val)
    
    # Build complete METHODS list: Fusion_RRF first, then other RRF combinations, then base methods
    METHODS = [('Fusion_RRF', 'CWCS-Net+CWCS-TD')]  # Use existing Fusion_RRF
    
    for method_col, method_name in other_partner_methods:
        rrf_col_name = f'RRF_MultiCens_{method_name}'
        if rrf_col_name in df.columns:
            METHODS.append((rrf_col_name, f'CWCS-Net+{method_name}'))
    
    # Add base methods
    METHODS.extend(BASE_METHODS)

    # Add Random Classifier
    np.random.seed(42)  # For reproducibility
    df['Random_Score'] = np.random.uniform(0, 1, size=len(df))
    METHODS.append(('Random_Score', 'Random_Classifier'))
    
    # Columns with highly skewed distributions - use QuantileTransformer
    skewed_columns = ['MultiCens_Score', 'Fusion_RRF'] + rrf_columns
    
    # Other columns - use MinMaxScaler  
    normal_columns = ['VQ_star', 'Causal_Ratio', 'OpenAI', 'MedLLaMA']
    
    # Apply QuantileTransformer for skewed columns (uniform output)
    qt = QuantileTransformer(output_distribution='uniform', random_state=42)
    for col in skewed_columns:
        if col in df.columns:
            orig_median = df[col].median()
            df[col] = qt.fit_transform(df[[col]])
            new_median = df[col].median()
            # print(f"{col}: QuantileTransform (median: {orig_median:.4f} -> {new_median:.4f})")
    
    # Apply MinMaxScaler for normal columns
    scaler = MinMaxScaler()
    for col in normal_columns:
        if col in df.columns:
            orig_min = df[col].min()
            orig_max = df[col].max()
            if orig_max > orig_min:
                df[col] = scaler.fit_transform(df[[col]])
                # print(f"{col}: MinMaxScale [{orig_min:.4f}, {orig_max:.4f}] -> [0, 1]")
                
    final_results_path = os.path.join(OUTPUT_DIR, 'final_results_RRF_fusion.csv')
    df.to_csv(final_results_path, index=False)

    diseases = df['disease'].unique()
    all_metrics = []
    all_classification_reports = []

    for disease in diseases:
        disease_df = df[df['disease'] == disease].copy()

        y_true = disease_df['label'].astype(int).values
        n_positives = np.sum(y_true)

        for method_col, method_name in METHODS:
            if method_col not in disease_df.columns:
                continue
            
            scores = disease_df[method_col].fillna(0).values
            
            if np.all(scores == 0):
                continue
            
            # Calculate metrics
            pr_auc = calculate_pr_auc(y_true, scores)
            recall_20 = calculate_recall_at_k(y_true, scores, 20)
            recall_50 = calculate_recall_at_k(y_true, scores, 50)
            recall_100 = calculate_recall_at_k(y_true, scores, 100)
            
            # Find optimal threshold and metrics
            opt_threshold, opt_metrics = find_optimal_threshold(y_true, scores)
            
            # Store metrics
            all_metrics.append({
                'Disease': disease,
                'Method': method_name,
                'PR_AUC': pr_auc,
                'Recall@20': recall_20,
                'Recall@50': recall_50,
                'Recall@100': recall_100,
                'Optimal_Threshold': opt_threshold,
                'Precision@OptThresh': opt_metrics.get('precision', 0),
                'Recall@OptThresh': opt_metrics.get('recall', 0),
                'F1@OptThresh': opt_metrics.get('f1', 0),
                'N_Genes': len(disease_df),
                'N_Positives': n_positives
            })
            
            # Generate classification report at optimal threshold
            cls_report = generate_classification_report_at_threshold(y_true, scores, opt_threshold)
            if cls_report:
                all_classification_reports.append({
                    'Disease': disease,
                    'Method': method_name,
                    'Threshold': opt_threshold,
                    'Class_0_Precision': cls_report.get('0', {}).get('precision', 0),
                    'Class_0_Recall': cls_report.get('0', {}).get('recall', 0),
                    'Class_0_F1': cls_report.get('0', {}).get('f1-score', 0),
                    'Class_0_Support': cls_report.get('0', {}).get('support', 0),
                    'Class_1_Precision': cls_report.get('1', {}).get('precision', 0),
                    'Class_1_Recall': cls_report.get('1', {}).get('recall', 0),
                    'Class_1_F1': cls_report.get('1', {}).get('f1-score', 0),
                    'Class_1_Support': cls_report.get('1', {}).get('support', 0),
                    'Macro_F1': cls_report.get('macro avg', {}).get('f1-score', 0),
                    'Weighted_F1': cls_report.get('weighted avg', {}).get('f1-score', 0),
                    'Accuracy': cls_report.get('accuracy', 0)
                })
        
    
    # Create DataFrames (kept in-memory for global summary; disease-wise CSVs not saved)
    metrics_df = pd.DataFrame(all_metrics)
    cls_reports_df = pd.DataFrame(all_classification_reports)

    # Generate GLOBAL summary statistics
    # print("\n\n" + "=" * 80)
    # print("GLOBAL SUMMARY STATISTICS (CALCULATED ON ALL DATA COMBINED)")
    # print("=" * 80)
    
    y_true_all = df['label'].astype(int).values

    global_summary_data = []
    
    for method_col, method_name in METHODS:
        if method_col not in df.columns:
            continue
        
        scores = df[method_col].fillna(0).values
        
        if np.all(scores == 0):
            continue
        
        # Calculate global metrics on ALL data at once
        pr_auc = calculate_pr_auc(y_true_all, scores)
        recall_20 = calculate_recall_at_k(y_true_all, scores, 20)
        recall_50 = calculate_recall_at_k(y_true_all, scores, 50)
        recall_100 = calculate_recall_at_k(y_true_all, scores, 100)
        
        # Find optimal threshold and metrics globally
        opt_threshold, opt_metrics = find_optimal_threshold(y_true_all, scores)
        
        global_summary_data.append({
            'Method': method_name,
            'PR_AUC': pr_auc,
            'Recall@20': recall_20,
            'Recall@50': recall_50,
            'Recall@100': recall_100,
            'Optimal_Threshold': opt_threshold,
            'Precision@OptThresh': opt_metrics.get('precision', 0),
            'Recall@OptThresh': opt_metrics.get('recall', 0),
            'F1@OptThresh': opt_metrics.get('f1', 0)
        })
    
    summary = pd.DataFrame(global_summary_data).set_index('Method')

    y_true_all = df['label'].astype(int).values
    overall_report_data = []

    for method_col, method_name in METHODS:
        if method_col not in df.columns:
            continue
        scores = df[method_col].values
        
        if np.all(scores == 0):
            continue
        
        # Find optimal threshold for this method globally
        opt_threshold, _ = find_optimal_threshold(y_true_all, scores)
        y_pred = (scores >= opt_threshold).astype(int)
        
        # Get sklearn-style classification report
        cm = confusion_matrix(y_true_all, y_pred)
        
        # Calculate PR-AUC for this method
        pr_auc = calculate_pr_auc(y_true_all, scores)

        # Store overall report data (use numeric keys for output_dict)
        report_dict = classification_report(y_true_all, y_pred, output_dict=True, zero_division=0)
        overall_report_data.append({
            'Method': method_name,
            'Optimal_Threshold': opt_threshold,
            'Non_Causal_Precision': report_dict.get('0', {}).get('precision', 0),
            'Non_Causal_Recall': report_dict.get('0', {}).get('recall', 0),
            'Non_Causal_F1': report_dict.get('0', {}).get('f1-score', 0),
            'Non_Causal_Support': report_dict.get('0', {}).get('support', 0),
            'Causal_Precision': report_dict.get('1', {}).get('precision', 0),
            'Causal_Recall': report_dict.get('1', {}).get('recall', 0),
            'Causal_F1': report_dict.get('1', {}).get('f1-score', 0),
            'Causal_Support': report_dict.get('1', {}).get('support', 0),
            'Macro_Precision': report_dict.get('macro avg', {}).get('precision', 0),
            'Macro_Recall': report_dict.get('macro avg', {}).get('recall', 0),
            'Macro_F1': report_dict.get('macro avg', {}).get('f1-score', 0),
            'Weighted_F1': report_dict.get('weighted avg', {}).get('f1-score', 0),
            'Accuracy': report_dict.get('accuracy', 0),
            'TN': cm[0,0],
            'FP': cm[0,1],
            'FN': cm[1,0],
            'TP': cm[1,1],
            'PR_AUC': pr_auc
        })
    
    overall_report_df = pd.DataFrame(overall_report_data)
    overall_report_file = os.path.join(OUTPUT_DIR, 'overall_classification_matrix_RRF_fusion.csv')
    overall_report_df.to_csv(overall_report_file, index=False)
    print(f"Saved: {overall_report_file}")

    overall_report_df = overall_report_df.rename(columns={'Optimal_Threshold': 'Cut-off'})
    summary_cols = ['Method', 'Cut-off', 'Macro_Precision', 'Macro_Recall', 'Macro_F1', 'Causal_Precision', 'Causal_Recall', 'Causal_F1', 'PR_AUC']
    print(overall_report_df[summary_cols].round(4).to_string(index=False))
    
    # ==========================================================================
    # GENERATE PR AND RECALL@K PLOTS
    # ==========================================================================

    # These write pr_curve_RRF_fusion.png and recall_at_k_RRF_fusion.png
    # (comparing the four CWCS-Net+X RRF fusion variants)
    pr_result = plot_pr_curve_all_methods(df, METHODS, OUTPUT_DIR, title_suffix='RRF_fusion')
    if pr_result:
        auc_scores, pr_file = pr_result
        print(f"Saved: {pr_file}")

    recall_file = plot_recall_at_k_all_methods(df, METHODS, OUTPUT_DIR, max_k=200, title_suffix='RRF_fusion')
    if recall_file:
        print(f"Saved: {recall_file}")
    
    print(f"\nAll outputs saved to: {OUTPUT_DIR}")


# =============================================================================
# PART 3: LLM INFERENCE (Azure OpenAI GPT-4o)
# =============================================================================
# Runs GPT-4o on gene-disease pairs to generate causal relationship scores.
# This is a data generation step that runs BEFORE the main CWCS pipeline.
# Output: llm_results/<dataset>_llm_results_cred.csv
# =============================================================================

try:
    from openai import AzureOpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

import datetime
import concurrent.futures
import threading
import json as json_module

class NpEncoder(json_module.JSONEncoder):
    """Custom encoder to handle Pandas/Numpy types during JSON logging."""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if pd.isna(obj):
            return None
        return super(NpEncoder, self).default(obj)


LLM_SYSTEM_PROMPT = (
    "You are a biomedical expert. Your task is to determine whether a Causal "
    "relationship exists between @GeneSrc$ and @DiseaseTgt$ in overall text data "
    "provided to you and your confidence score for the prediction.\n\n"
    "You will be provided with abstracts from various published papers and predictions "
    "from BioBERT+SVM for each abstract, including a 'Label' (1=Causal, 0=Not Causal) "
    "and a 'Confidence Score'.\n\n"
    "**Instructions:**\n"
    "- Analyze all the text evidence for explicit causal links.\n"
    "- Use the provided 'Prior Model Predictions' as supplementary signals.\n"
    "- Associations are NOT necessarily causal relations. Look for explicit mention of causal link.\n"
    "- score value depends on strength of evidence, try to be variable in score based on evidence\n"
    'Respond ONLY with valid JSON in this exact format:\n'
    '{\n'
    '  "relationship": "Causal" or "Not causal",\n'
    '  "score": <float between 0 and 1>,\n'
    '}\n'
)


def build_llm_user_prompt(evidence_context, gene, disease):
    return (
        f"Gene: {gene}\n"
        f"Disease: {disease}\n\n"
        f"EVIDENCE & PRIOR PREDICTIONS:\n"
        f"{evidence_context}\n\n"
        f"Task: Does {gene} cause {disease}?\n"
        f"Consider both the text semantics and the provided model confidence scores.\n"
        f"Return only valid JSON."
    )


def llm_inference(data_path=None, dataset_name="All_disease", max_workers=10):
    """
    Run GPT-4o inference on gene-disease pairs.

    Parameters:
        data_path:     Path to TSV with gene-disease data (default: INPUT_FILE)
        dataset_name:  Name for output files
        max_workers:   Parallel API call threads
    """
    if not HAS_OPENAI:
        print("ERROR: openai package not installed. Run: pip install openai")
        return

    if data_path is None:
        data_path = INPUT_FILE

    # Azure config
    AZURE_OPENAI_API_KEY = os.environ.get("AZURE_OPENAI_API_KEY", "")
    AZURE_OPENAI_ENDPOINT = "https://teccspazureopenai.openai.azure.com/"
    AZURE_DEPLOYMENT = "gpt-4o"

    if not AZURE_OPENAI_API_KEY:
        print("ERROR: Set AZURE_OPENAI_API_KEY environment variable")
        return

    client = AzureOpenAI(
        api_key=AZURE_OPENAI_API_KEY,
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_version="2024-02-01"
    )
    log_lock = threading.Lock()

    # Load data
    print(f"Loading data from {data_path}...")
    try:
        data = pd.read_csv(data_path, sep='\t')
    except FileNotFoundError:
        print(f"ERROR: File not found: {data_path}")
        return

    required_cols = {"id1", "id2", "sentence"}
    if not required_cols.issubset(data.columns):
        print(f"ERROR: Missing columns. Found: {list(data.columns)}")
        return

    if "pred_label" not in data.columns:
        data["pred_label"] = "N/A"
    if "pred_proba" not in data.columns:
        data["pred_proba"] = "N/A"

    # Find label column
    label_col = None
    for col in ["label", "Label", "labels", "Labels", "ground_truth", "class"]:
        if col in data.columns:
            label_col = col
            break

    # Group by gene-disease pairs
    grouped_data = []
    for (id1, id2), group in data.groupby(["id1", "id2"]):
        evidence_list = []
        for _, row in group.iterrows():
            sent = row["sentence"]
            p_label = row.get("pred_label", "N/A")
            p_proba = row.get("pred_proba", "N/A")
            evidence_list.append(
                f'- Text: "{sent}"\n  (Prior Model Prediction: {p_label}, Confidence: {p_proba})'
            )

        full_evidence = "\n".join(evidence_list)
        label = None
        if label_col:
            unique_labels = group[label_col].dropna().unique()
            if len(unique_labels) >= 1:
                label = group[label_col].mode().iloc[0] if not group[label_col].mode().empty else unique_labels[0]

        grouped_data.append({
            "id1": id1, "id2": id2,
            "evidence_context": full_evidence,
            "original_label": label
        })

    print(f"Processing {len(grouped_data)} unique gene-disease pairs...")

    # Output paths
    results_dir = "llm_results"
    os.makedirs(results_dir, exist_ok=True)
    summary_csv = os.path.join(results_dir, f"{dataset_name}_llm_results_cred.csv")
    log_jsonl = os.path.join(results_dir, f"{dataset_name}_raw_responses_cred.jsonl")

    for fpath in [summary_csv, log_jsonl]:
        if os.path.exists(fpath):
            os.remove(fpath)

    def call_api(item):
        id1, id2 = item["id1"], item["id2"]
        evidence = item["evidence_context"]
        original_label = item["original_label"]

        try:
            resp = client.chat.completions.create(
                model=AZURE_DEPLOYMENT,
                messages=[
                    {"role": "system", "content": LLM_SYSTEM_PROMPT},
                    {"role": "user", "content": build_llm_user_prompt(evidence, id1, id2)}
                ],
                max_tokens=200,
                temperature=0,
                response_format={"type": "json_object"},
            )
            content = resp.choices[0].message.content
            parsed = json_module.loads(content)

            log_entry = {
                "timestamp": datetime.datetime.now().isoformat(),
                "id1": str(id1), "id2": str(id2),
                "original_label": original_label,
                "evidence_snippet": evidence[:200],
                "response": parsed
            }
            with log_lock:
                with open(log_jsonl, "a", encoding="utf-8") as f:
                    f.write(json_module.dumps(log_entry, cls=NpEncoder) + "\n")

            return {
                "id1": id1, "id2": id2, "original_label": original_label,
                "llm_relationship": parsed.get("relationship", "Unknown"),
                "llm_score": parsed.get("score", 0.0),
                "llm_reasoning": parsed.get("reasoning", "")
            }
        except Exception as e:
            return {
                "id1": id1, "id2": id2, "original_label": original_label,
                "llm_relationship": "Error", "llm_score": 0.0,
                "llm_reasoning": str(e), "error_msg": str(e)
            }

    # Run parallel
    start_time = datetime.datetime.now()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(call_api, item) for item in grouped_data]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())

    df_results = pd.DataFrame(results)
    cols = ["id1", "id2", "original_label", "llm_relationship", "llm_score", "llm_reasoning", "error_msg"]
    for c in cols:
        if c not in df_results.columns:
            df_results[c] = None
    df_results = df_results[cols]
    df_results.to_csv(summary_csv, index=False)

    elapsed = datetime.datetime.now() - start_time
    print(f"\nDone! Time: {elapsed}")
    print(f"Results saved to: {summary_csv}")
    if not df_results.empty:
        causal_count = (df_results['llm_relationship'] == 'Causal').sum()
        print(f"Causal found: {causal_count}/{len(df_results)}")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'evaluate':
        evaluate()
    elif len(sys.argv) > 1 and sys.argv[1] == 'llm':
        llm_inference()
    else:
        main()
