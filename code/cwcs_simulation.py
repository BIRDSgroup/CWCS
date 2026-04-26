"""
CWCS MultiCens Simulation
=========================
Runs the full CWCS algorithm on any custom gene-disease network to show:
  - How the supra-adjacency matrix is built
  - How scores propagate through both layers
  - Which genes get linked to the disease (including indirect links)

USAGE:
------
  Scroll to the bottom (INPUT SECTION), edit the three lists to describe your network,
  then run:
      python cwcs_simulation.py

  You can add as many edges and seed genes as you want — the algorithm handles
  any number of G->D edges, G->G edges, and seed genes.
"""

import numpy as np
import scipy.sparse as sp


# =============================================================================
# STEP 1: ROW NORMALIZE
# =============================================================================

def row_normalize(M):
    """Row-normalize sparse matrix. Sinks get self-loops to avoid div-by-zero."""
    M = M.tolil()
    row_sums = np.array(M.sum(axis=1)).flatten()
    sinks = np.where(row_sums == 0)[0]
    for i in sinks:
        M[i, i] = 1.0
        row_sums[i] = 1.0
    M = M.tocsr()
    r_inv = sp.diags(1.0 / row_sums)
    return r_inv.dot(M)


# =============================================================================
# STEP 2: BUILD SUPRA-ADJACENCY MATRIX
# =============================================================================

def build_supra_matrix(gd_edges, gg_edges, all_nodes, disease_id, seed_genes, omega=0.5):
    """
    Build 2-layer supra-adjacency matrix:
      Layer 1 (Bibliometric): Gene -> Disease edges with self-loops
      Layer 2 (Regulatory):   Gene -> Gene edges
      Coupling:               Diagonal, only for seed genes
    """
    n = len(all_nodes)
    node_to_idx = {str(node): i for i, node in enumerate(all_nodes)}
    dis_idx = node_to_idx.get(str(disease_id))

    # --- LAYER 1: BIBLIOMETRIC (Gene -> Disease) ---
    # Step 1: build the raw matrix with only G->D edges (no self-loops yet)
    A_bib_raw = sp.lil_matrix((n, n))
    for gene, disease, weight in gd_edges:
        g_str, d_str = str(gene), str(disease)
        if g_str in node_to_idx and d_str in node_to_idx:
            i, j = node_to_idx[g_str], node_to_idx[d_str]
            A_bib_raw[i, j] = weight

    # Step 2: add self-loops of weight (1 - w) to preserve evidence strength
    A_bib = A_bib_raw.copy()
    for gene, disease, weight in gd_edges:
        g_str, d_str = str(gene), str(disease)
        if g_str in node_to_idx and d_str in node_to_idx:
            i = node_to_idx[g_str]
            A_bib[i, i] = max(A_bib[i, i], 1.0 - min(weight, 1.0))
    A_bib_raw = A_bib_raw.tocsr()
    A_bib = A_bib.tocsr()

    # --- LAYER 2: REGULATORY (Gene -> Gene) ---
    A_reg_raw = sp.lil_matrix((n, n))
    for src, tgt, weight in gg_edges:
        s_str, t_str = str(src), str(tgt)
        if s_str in node_to_idx and t_str in node_to_idx:
            i, j = node_to_idx[s_str], node_to_idx[t_str]
            A_reg_raw[i, j] = float(weight)

    # EXPERIMENT 3: add self-loops to G-G layer (preserve edge weights)
    A_reg = A_reg_raw.copy()
    for i in range(n):
        row_sum = float(A_reg[i, :].sum())
        if row_sum > 1.0:
            for j in range(n):
                if A_reg[i, j] != 0:
                    A_reg[i, j] = A_reg[i, j] / row_sum
        elif 0 < row_sum < 1.0:
            A_reg[i, i] = 1.0 - row_sum

    A_reg_raw = A_reg_raw.tocsr()
    A_reg = A_reg.tocsr()

    # --- NORMALIZE LAYERS ---
    A_bib_norm = row_normalize(A_bib)
    A_reg_norm = row_normalize(A_reg)

    print(f"\n{'='*70}")
    print("STEP 1: BUILDING SUPRA-ADJACENCY MATRIX")
    print(f"{'='*70}")
    print(f"  Nodes per layer: {n}  (ordering: {all_nodes})")
    print(f"  Disease node: {disease_id} (idx {dis_idx})")
    print(f"  Seed genes: {seed_genes}")
    print(f"  Omega (coupling strength): {omega}")

    print(f"\n  [Layer 1 - Bibliometric, original A_bib (only G->D edges, no self-loops)]")
    _print_matrix(A_bib_raw.toarray(), all_nodes)
    print(f"\n  [Layer 1 - Bibliometric, after adding self-loops (1 - w) and row-normalization]")
    _print_matrix(A_bib_norm.toarray(), all_nodes)

    print(f"\n  [Layer 2 - Regulatory, original A_reg (only G->G edges, no self-loops)]")
    _print_matrix(A_reg_raw.toarray(), all_nodes)
    print(f"\n  [Layer 2 - Regulatory, after adding self-loops and row-normalization]")
    _print_matrix(A_reg_norm.toarray(), all_nodes)

    # --- COUPLING MATRIX (EXPERIMENT 2: omega for all genes with G-G edges) ---
    I_coupling = sp.lil_matrix((n, n))
    # A gene has G-G presence if it appears as source OR target in gg_edges
    reg_has_edge = set()
    for s, t, w in gg_edges:
        s_str, t_str = str(s), str(t)
        if s_str in node_to_idx:
            reg_has_edge.add(node_to_idx[s_str])
        if t_str in node_to_idx:
            reg_has_edge.add(node_to_idx[t_str])
    for idx in reg_has_edge:
        I_coupling[idx, idx] = omega
    I_coupling = I_coupling.tocsr()

    print(f"\n  [Coupling matrix (diagonal, all genes with G-G edges get omega)]")
    for node in all_nodes:
        ni = node_to_idx[node]
        has = ni in reg_has_edge
        tag = "" if has else "(no G-G edges)"
        print(f"    {node:<12} (idx {ni}): coupling = {I_coupling[ni, ni]:.4f}  {tag}")

    # --- BUILD SUPRA MATRIX ---
    A_bib_scaled = A_bib_norm * (1 - omega)
    A_reg_scaled = A_reg_norm * (1 - omega)

    M_supra = sp.bmat([
        [A_bib_scaled, I_coupling],
        [I_coupling,   A_reg_scaled]
    ], format='csr')

    M_supra = row_normalize(M_supra)

    print(f"\n  [Supra Matrix M_supra (shape {M_supra.shape}, final row-normalized)]")
    _print_supra(M_supra.toarray(), all_nodes)

    return M_supra, node_to_idx, n


# =============================================================================
# STEP 3: MULTICENS - LOCAL CENTRALITY (NO TRANSPOSE)
# =============================================================================

def local_centrality(M_supra, num_layers, target_layer, seed_weights, p=0.75, all_nodes=None):
    """Power iteration on target layer sub-matrix. No transpose."""
    N = M_supra.shape[0]
    n = N // num_layers
    start, end = target_layer * n, (target_layer + 1) * n
    sub_A = M_supra[start:end, start:end]

    # --- RESTART VECTOR (length n) for local centrality ---
    # r_i = w_i / Z for seed genes (w_i = G->D edge weight)
    # r_i = 1   / Z for the disease node
    # r_i = 0       otherwise
    # Z normalizes so sum(r) = 1.
    v = np.zeros(n)
    for idx, weight in seed_weights.items():
        if idx < n:
            v[idx] = float(weight)
    if v.sum() > 0:
        v = v / v.sum()

    print(f"\n  [Restart vector for LOCAL centrality, length n={n}]")
    if all_nodes is not None:
        for i, node in enumerate(all_nodes):
            print(f"    r^(loc)[{node}] = {v[i]:.6f}")
    print(f"    (sum = {v.sum():.6f})")

    # Power iteration: l_new = p * sub_A . l + (1 - p) * v
    l = v.copy()
    for _ in range(100):
        l_new = p * sub_A.dot(l) + (1 - p) * v
        if np.linalg.norm(l_new - l, 1) < 1e-6:
            l = l_new
            break
        l = l_new
    return l


# =============================================================================
# STEP 4: MULTICENS - GLOBAL CENTRALITY (NO TRANSPOSE)
# =============================================================================

def global_centrality(M_supra, num_layers, target_layer, seed_weights, p=0.75, all_nodes=None):
    """Power iteration on full supra matrix. No transpose."""
    N = M_supra.shape[0]
    n = N // num_layers

    print(f"\n{'='*70}")
    print("STEP 2: RUNNING MULTICENS (NO TRANSPOSE - follows edges as stored)")
    print(f"{'='*70}")

    l_local = local_centrality(M_supra, num_layers, target_layer, seed_weights, p, all_nodes=all_nodes)
    print(f"\n  [Local centrality result on Layer {target_layer} (Bibliometric)]")
    if all_nodes is not None:
        for i, node in enumerate(all_nodes):
            print(f"    l[{node}] = {l_local[i]:.6f}")

    # Pad local centrality to full supra size
    l = np.zeros(N)
    l[target_layer * n : (target_layer + 1) * n] = l_local

    # Cross-layer coupling matrix C (off-diagonal blocks only)
    A_diag = M_supra.copy()
    A_diag[:n, n:] = 0
    A_diag[n:, :n] = 0
    C = M_supra - A_diag

    # --- RESTART VECTOR (length 2n) for global centrality ---
    # Same seed/disease weights as local, but padded with zeros in positions
    # [n, 2n-1] (the G->G layer). The walker never restarts in the regulatory
    # layer directly; it can only reach it via the coupling matrix I_coupling
    # (which is non-zero only for seed genes).
    v = np.zeros(N)
    start = target_layer * n
    for idx, weight in seed_weights.items():
        v[start + idx] = float(weight)
    if v.sum() > 0:
        v = v / v.sum()

    print(f"\n  [Restart vector for GLOBAL centrality, length 2n={N}]")
    if all_nodes is not None:
        for i, node in enumerate(all_nodes):
            print(f"    r^(glob)[{node}_L1] = {v[i]:.6f}")
        for i, node in enumerate(all_nodes):
            print(f"    r^(glob)[{node}_L2] = {v[i + n]:.6f}")
    print(f"    (sum = {v.sum():.6f}, bib half sums to 1, reg half is all zero)")

    g = v.copy()
    injection = p * C.dot(l)

    for iteration in range(100):
        g_new = p * M_supra.dot(g) + injection + (1 - p) * v
        if np.linalg.norm(g_new - g, 1) < 1e-6:
            g = g_new
            print(f"\n  Global centrality converged at iteration {iteration+1}")
            break
        g = g_new

    new_g = g.copy()
    if target_layer == 0 and new_g[n:].max() > 0:
        new_g[n:] = g[n:] / g[n:].max()
    elif target_layer == 1 and new_g[:n].max() > 0:
        new_g[:n] = g[:n] / g[:n].max()

    return l, new_g


# =============================================================================
# STEP 5: FULL SIMULATION
# =============================================================================

def run_simulation(gd_edges, gg_edges, seed_genes, disease_id=None, omega=0.5, p=0.75):
    """
    Run the complete CWCS MultiCens pipeline on any custom network.

    Parameters:
        gd_edges:    list of (gene, disease, weight) tuples
        gg_edges:    list of (source_gene, target_gene, weight) tuples
        seed_genes:  list of gene IDs marked as causal seeds
        disease_id:  disease node ID (auto-detected from gd_edges if None)
        omega:       layer coupling strength (default 0.5)
        p:           damping factor (default 0.75)

    Returns:
        scores:      dict {gene_id: total_score}
        g_vec:       full supra-layer score vector (length 2n)
        node_to_idx: mapping from node ID to index
        n:           number of nodes per layer
    """
    if not gd_edges:
        raise ValueError("gd_edges cannot be empty - need at least one Gene->Disease edge")

    if disease_id is None:
        diseases = list(set(d for _, d, _ in gd_edges))
        if len(diseases) > 1:
            raise ValueError(f"Multiple diseases found: {diseases}. Pass disease_id explicitly.")
        disease_id = diseases[0]

    all_nodes_set = {str(disease_id)}
    for g, d, _ in gd_edges:
        all_nodes_set.add(str(g))
        all_nodes_set.add(str(d))
    for s, t, _ in gg_edges:
        all_nodes_set.add(str(s))
        all_nodes_set.add(str(t))
    all_nodes = sorted(all_nodes_set)

    M_supra, node_to_idx, n = build_supra_matrix(
        gd_edges, gg_edges, all_nodes, disease_id, seed_genes, omega
    )

    # --- EXPERIMENT 1: disease-only restart vector ---
    seed_weights = {}
    target_str = str(disease_id)
    if target_str in node_to_idx:
        seed_weights[node_to_idx[target_str]] = 1.0
    # Seed entries removed — restart is only at disease

    print(f"\n  [Restart vector (seed weights, before normalization)]")
    idx_to_node = {v: k for k, v in node_to_idx.items()}
    for idx, w in seed_weights.items():
        print(f"    {idx_to_node[idx]}: {w}")

    l_vec, g_vec = global_centrality(
        M_supra, num_layers=2, target_layer=0,
        seed_weights=seed_weights, p=p, all_nodes=all_nodes
    )

    # --- Global centrality values per layer, BEFORE summing across layers ---
    print(f"\n{'='*70}")
    print("GLOBAL CENTRALITY (before summing layers)")
    print(f"{'='*70}")
    print(f"  {'Node':<12} {'L1 (Bib)':<14} {'L2 (Reg)':<14}")
    print(f"  {'-'*42}")
    for node, idx in node_to_idx.items():
        l1 = g_vec[idx]
        l2 = g_vec[idx + n]
        print(f"  {node:<12} {l1:<14.6f} {l2:<14.6f}")

    raw_scores = {}
    for node, idx in node_to_idx.items():
        if node == target_str:
            continue
        raw_scores[node] = g_vec[idx] + g_vec[idx + n]

    # Min-max scale raw scores to [0, 1] — matches cwcs_clean.py's scale_scores()
    scores = {}
    if raw_scores:
        min_v = min(raw_scores.values())
        max_v = max(raw_scores.values())
        if max_v > min_v:
            for g, s in raw_scores.items():
                scores[g] = (s - min_v) / (max_v - min_v)
        else:
            scores = dict(raw_scores)

    print(f"\n{'='*70}")
    print("STEP 3: FINAL GENE SCORES  (raw = L1+L2, scaled = min-max in [0,1])")
    print(f"{'='*70}")
    print(f"  {'Rank':<5} {'Gene':<10} {'Scaled':<10} {'Raw':<10} {'L1 (Bib)':<12} {'L2 (Reg)':<12} {'Seed?'}")
    print(f"  {'-'*76}")

    for rank, (gene, scaled) in enumerate(sorted(scores.items(), key=lambda x: x[1], reverse=True), 1):
        idx = node_to_idx[gene]
        l1 = g_vec[idx]
        l2 = g_vec[idx + n]
        raw = raw_scores[gene]
        is_seed = "YES" if gene in [str(s) for s in seed_genes] else "no"
        print(f"  {rank:<5} {gene:<10} {scaled:<10.4f} {raw:<10.4f} {l1:<12.4f} {l2:<12.4f} {is_seed}")

    # --- Report indirect links ---
    direct_gd_genes = set(str(g) for g, _, _ in gd_edges)
    seed_set = set(str(s) for s in seed_genes)
    indirect = [g for g in scores if g not in direct_gd_genes and g not in seed_set and scores[g] > 1e-4]

    if indirect:
        print(f"\n{'='*70}")
        print("INDIRECT LINKS DETECTED")
        print(f"{'='*70}")
        print(f"  Genes with NO direct Gene->Disease edge but got a non-zero score")
        print(f"  (linked purely through the regulatory network):")
        for g in sorted(indirect, key=lambda x: scores[x], reverse=True):
            print(f"    {g}: total score = {scores[g]:.6f}")

    return scores, g_vec, node_to_idx, n


# =============================================================================
# HELPERS: Pretty-print matrices
# =============================================================================

def _print_matrix(mat, nodes):
    header = "         " + " ".join(f"{str(node):>10}" for node in nodes)
    print(f"    {header}")
    for i, node in enumerate(nodes):
        row_str = " ".join(f"{mat[i, j]:>10.4f}" for j in range(len(nodes)))
        print(f"    {str(node):<8} {row_str}")


def _print_supra(mat, nodes):
    n = len(nodes)
    labels = [f"{node}_L1" for node in nodes] + [f"{node}_L2" for node in nodes]
    header = "              " + " ".join(f"{lbl:>12}" for lbl in labels)
    print(f"    {header}")
    for i, lbl in enumerate(labels):
        row_str = " ".join(f"{mat[i, j]:>12.4f}" for j in range(2 * n))
        print(f"    {lbl:<12} {row_str}")


# =============================================================================
# INPUT SECTION - Edit the three lists below to describe your network.
# You can add as many G->D edges, G->G edges, and seed genes as you want.
# Uncomment or add extra lines freely.
# =============================================================================

if __name__ == "__main__":

    gd_edges = [
        ("Gene1", "Disease_X", 0.85),
        ("Gene2", "Disease_X", 0.60),
        # ("Gene4", "Disease_X", 0.25),
        # ("Gene5", "Disease_X", 0.50),
    ]

    gg_edges = [
        ("Gene3", "Gene2", 0.7),
        # ("Gene1", "Gene4", 0.4),
        # ("Gene2", "Gene5", 0.6),
    ]

    seed_genes = ["Gene1", "Gene2"]

    # Hyperparameters
    omega = 0.5      # layer coupling strength
    p = 0.75         # damping factor

    run_simulation(
        gd_edges=gd_edges,
        gg_edges=gg_edges,
        seed_genes=seed_genes,
        omega=omega,
        p=p,
    )
