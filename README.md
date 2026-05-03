# CWCS - Corpus-Wide Causal Scoring Framework

We develop a method to infer Corpus-Wide Causal Score (CWCS) of a gene-disease (G-D) pair by integrating two pieces of evidence:
(i) network-based causal signals in a prior gene regulatory network, quantified as a CWCS-Net score using an existing multilayer network centrality algorithm; and (ii) corpus-wide literature evidence, quantified as a CWCS-TD (TD for Truth Discovery) score using a newly-developed TD algorithm.
## Project Structure

```
CWCS/
├── application/                                # Real-world application
│   ├── AD/                                     # Alzheimer's disease
│   │   ├── run_AD.py                           # Entry point
│   │   ├── AD_complete_data_with_omim_rich.tsv # Bibliometric + predictions corpus
│   │   └── result_data_v17.csv                 # Gene scores per disease
│   └── PD/                                     # Parkinson's disease
│       ├── run_PD.py
│       ├── PD_complete_data_with_omim_rich.tsv
│       └── result_data_v17.csv
│
├── code/                                       # Source code
│   ├── cwcs_clean.py                           # Main pipeline (algorithm + evaluation + LLM)
│   ├── calculate_pagerank_rrf.py               # Graph building & data loading
│   ├── cwcs_simulation.py                      # Standalone simulation
│   ├── generating_tables.py                    # Generate tables of manuscript
│   ├── AD_complete_data_generation.ipynb       # Generate AD data (PubMed -> Pubtator -> BioBERT+SVM -> bibliometrics)
│   ├── PD_complete_data_generation.ipynb       # Same pipeline for PD
│   ├── CWCS_TD.ipynb                           # CWCS-TD truth-discovery: learns reliability weights (beta) and per-gene VQ*
│   ├── CWCS_algo_and_plot_code.ipynb
│   └── LLM_Inference_All_disease.ipynb
│
├── data/                                       # Shared input data (OMIM validation corpus)
│   ├── complete_data_bibliometrics_with_all_diseases_biobert_svm_prediction_updated.tsv
│   ├── cred_doc_causality_with_preds.csv       # CRED-labeled sentences with BioBERT+SVM predictions (input for CWCS_TD)
│   └── omnipath_gene_regulatory_network.tsv    # Originally based on OmniPath data, but here mentioned a simulated network due to OmniPath redistribution restrictions.
│
├── results/                                    # OMIM validation results (10 diseases)
│   ├── cwcs_output/
│   │   ├── result_data_v17.csv                             # Gene scores per disease (from main)
│   │   ├── precision_recall_curve.png                      # PR curve, individual methods (from main)
│   │   ├── recall_at_k_curve.png                           # Recall@K, individual methods (from main)
│   │   ├── pr_curve_RRF_fusion.png                         # PR curve, RRF fusion variants (from evaluate)
│   │   ├── recall_at_k_RRF_fusion.png                      # Recall@K, RRF fusion variants (from evaluate)
│   │   ├── final_results_RRF_fusion.csv                    # Scaled scores for all methods + RRF variants (from evaluate)
│   │   └── overall_classification_matrix_RRF_fusion.csv    # Per-method Precision/Recall/F1/PR-AUC at optimal threshold (from evaluate)
│   └── llm_results/                            # GPT-4o and MMedLlama-3 baselines
│       ├── GPT-4o_results.csv
│       └── MMedLlama_3_results.csv
│
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

```bash
git clone https://github.com/BIRDSgroup/CWCS.git
cd CWCS
pip install -r requirements.txt
```

## Usage

### Run the real-world AD application

```bash
cd application/AD
python run_AD.py
```

Writes `result_data_v17.csv` next to `run_AD.py`.

### Run the real-world PD application

```bash
cd application/PD
python run_PD.py
```

### Run the OMIM 10-disease validation pipeline

```bash
cd code
python cwcs_clean.py
```

Writes to `results/cwcs_output/`:
- `result_data_v17.csv` — per-gene scores (MultiCens, VQ*, Fusion_RRF, labels)
- `precision_recall_curve.png` — PR curves comparing individual methods (CWCS-Net, CWCS-TD, Fusion_RRF, Causal_Ratio, GPT-4o, MMedLlama-3)
- `recall_at_k_curve.png` — Recall@K for the same set of individual methods

### Run evaluation / reporting

```bash
cd code
python cwcs_clean.py evaluate
```

Reads `results/cwcs_output/result_data_v17.csv` (from the previous step), computes four RRF-fusion combinations (CWCS-Net+CWCS-TD, CWCS-Net+CausalRatio, CWCS-Net+GPT-4o, CWCS-Net+MMedLlama-3) after QuantileTransformer/MinMaxScaler normalization, then writes:
- `pr_curve_RRF_fusion.png` — PR curves for the four RRF-fusion variants
- `recall_at_k_RRF_fusion.png` — Recall@K for the same four variants
- `final_results_RRF_fusion.csv` — scaled scores for every method and RRF fusion variant
- `overall_classification_matrix_RRF_fusion.csv` — per-method global Precision, Recall, F1, and PR-AUC at the optimal F1 threshold

### Run LLM inference (GPT-4o baseline)

```bash
export AZURE_OPENAI_API_KEY="your-key"
cd code
python cwcs_clean.py llm
```

### Run a custom simulation

```python
from cwcs_simulation import run_simulation

scores = run_simulation(
    gd_edges=[("GeneA", "Disease1", 0.8), ("GeneB", "Disease1", 0.7)],
    gg_edges=[("GeneC", "GeneB", 0.6)],
    seed_genes=["GeneA, GeneB"],
    omega=0.5, p=0.75,
)
```

## License

GNU General Public License v3.0 - see [LICENSE](LICENSE).
