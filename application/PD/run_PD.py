#!/usr/bin/env python3
"""Run the CWCS pipeline on the Parkinson's disease (PD) rich corpus (human-only)."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))

sys.path.insert(0, os.path.join(ROOT, 'code'))

import cwcs_clean

cwcs_clean.INPUT_FILE = os.path.join(HERE, 'PD_complete_data_with_omim_rich.tsv')
cwcs_clean.OMNIPATH_FILE = os.path.join(ROOT, 'data', 'omnipath_gene_regulatory_network.tsv')
cwcs_clean.OUTPUT_DIR = HERE
cwcs_clean.OPENAI_FILE = os.path.join(ROOT, 'results', 'llm_results', 'GPT-4o_results.csv')
cwcs_clean.MEDLLAMA_FILE = os.path.join(ROOT, 'results', 'llm_results', 'MMedLlama_3_results.csv')

if __name__ == '__main__':
    cwcs_clean.main()
