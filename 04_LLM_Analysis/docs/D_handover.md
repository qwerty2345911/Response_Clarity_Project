# Member D Handover Summary Document: LLM Extension and Comprehensive Analysis

**Handover Modules:** LLM Experiments, Error Analysis, Efficiency Analysis, Result Analysis
**Status:** All tasks completed. Code and results have been pushed to the final release branch.

---

## 1. Core Deliverables Checklist (Where is everything?)

### 1.1 Analysis Reports & Prompts (Markdown)
*   `04_LLM_Analysis/llm_prompt.md`: The standardized prompt design used for LLM-only and LLM-assisted settings.
*   `04_LLM_Analysis/docs/llm_analysis.md`: Experimental design and comparative analysis of LLM-only vs. LLM-assisted.
*   `04_LLM_Analysis/docs/efficiency_analysis.md`: Cost-benefit analysis of inference time, memory usage, and API latency.
*   `04_LLM_Analysis/docs/D_handover.md`: This handover document.
*   `05_Evaluation/result_analysis.md`: (Ultimate Group Conclusion) Aggregated all data and proposed the "Cascade Architecture".

### 1.2 Core Data Tables (CSV)
*   `04_LLM_Analysis/error_analysis.csv`: Detailed records of test samples where models made errors.
*   `04_LLM_Analysis/no_majority_samples.csv`: List of the 33 special test samples with no annotator consensus.
*   `04_LLM_Analysis/efficiency_results.csv`: Inference latency and throughput comparison between PLMs and LLMs.
*   `05_Evaluation/all_results.csv`: Ultimate Group Summary Table (Accuracy, Macro-F1, ECE, Brier).

### 1.3 Key Figures
Located in the `04_LLM_Analysis/figures/` directory:
*   `cm_soft_voting.png`: The collapse of the ensemble model (severe bias toward Explicit).
*   `cm_llm_assisted.png`: The rescue performance of the LLM (successfully identified long-tail classes).


---

## 2. Data Protocol and Notes (Extremely Important)

1.  **Unified Evaluation Protocol:** All core comparisons in `all_results.csv` are strictly based on the **275 valid majority-voted samples**. The 33 samples with `No_Majority` were excluded from metric calculation to ensure fairness.
2.  **No ECE/Brier Computed for LLM:** In `all_results.csv`, LLM's ECE/Brier are `N/A`. Generative models use Token Logprobs, which have different mathematical characteristics from the Softmax probabilities of discriminative models.
3.  **Test Set Sample Size:** Total size is 308 (275 valid for evaluation).

---

## 3. Environment and Reproduction Instructions

*   **Prerequisite**: Ensure you have run the scripts in `01_Data`, `02_Baselines`, and `03_Ensemble` to generate the required model prediction files in the `inputs/` directory (specifically the Soft Voting probabilities).
*   **LLM Model**: DeepSeek-Flash (via API). You **MUST** set your API key before running:
    ```bash
    # Windows PowerShell: $env:DEEPSEEK_API_KEY="sk-xxx"
    # Mac/Linux:
    export DEEPSEEK_API_KEY="your_api_key_here"

    # Run LLM Experiments
    python 04_LLM_Analysis/llm_experiment.py

    # Merge Multi-model Data
    python 04_LLM_Analysis/merge_analysis_data.py

    # Generate Error Analysis & Figures
    python 04_LLM_Analysis/error_analysis.py

    # Calculate final Accuracy / Macro-F1
    python 04_LLM_Analysis/calc_metrics.py

    # Collect and process efficiency (latency/throughput) data
    python 04_LLM_Analysis/collect_efficiency.py

    # Run model ablation evaluation 
    python 04_LLM_Analysis/eval_model_ablation.py
    ```
    
