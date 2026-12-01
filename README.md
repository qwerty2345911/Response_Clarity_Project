# Confidence-Aware Model Ensemble and LLM Reasoning for Response Clarity Classification

## 1. Project Overview

This project investigates fine-grained response clarity classification using the QEvasion dataset.

Given a political interview question and its corresponding answer, the task is to classify the response into one of nine response strategies.

We implement and compare:

- Three pretrained language models: RoBERTa-base, DeBERTa-v3-base, and XLNet-base-cased.
- Two ensemble methods: Hard Voting and Soft Voting.
- Temperature Scaling for probability calibration.
- Model ablation experiments.
- LLM-only and LLM-assisted classification using DeepSeek-Flash.

## 2. Dataset

**Dataset:** [ailsntua/QEvasion](https://huggingface.co/datasets/ailsntua/QEvasion)

The original dataset contains 3,448 training samples and 308 test samples.

The training set is divided into:

| Split | Samples |
|---|---:|
| Training | 2,700 |
| Validation | 748 |
| Test | 308 |

The official test set contains 275 samples with valid majority-vote labels. The remaining 33 samples have no majority consensus.

The project uses the 275-sample majority-vote subset for unified comparisons across the main experimental methods, while the 308-sample annotator-mean evaluation is reported separately as supplementary analysis.

The nine-class label mapping is maintained in `01_Data/label_mapping.json`. All experimental modules must use the same label order.

## 3. Environment Setup

Python and the Hugging Face ecosystem are used for model training and inference.

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r 02_Baselines/environment/requirements.txt
```

Additional environment details are available in:

```text
02_Baselines/environment/environment_setup.md
```

GPU resources are recommended for baseline model training.

## 4. Reproduction Steps

Run the following modules in order.

### Step 1: Data Preparation

Download the QEvasion dataset from Hugging Face and place the original data under `01_Data/data/raw/`.

Run the following scripts in order:

```bash
python 01_Data/preprocess_dataset.py
python 01_Data/add_majority_vote.py
python 01_Data/create_data_splits.py
```

### Step 2: Train Baseline Models

Run the three training scripts:

```bash
python 02_Baselines/scripts/train_roberta.py
python 02_Baselines/scripts/train_deberta.py
python 02_Baselines/scripts/train_xlnet.py
```

The models use a common random seed of 42, maximum sequence length of 256, three training epochs, and an effective training batch size of 8.

The best checkpoint is selected according to validation Macro-F1.

After training, the prediction files, probability files, validation logits, and evaluation results are saved under `02_Baselines/artifacts/`.

### Step 3: Baseline Comparison

Run:

```bash
python 02_Baselines/scripts/compare_baselines.py \
  --inputs-root 02_Baselines/artifacts \
  --test-file 01_Data/data_splits/test.csv \
  --benchmark-file 02_Baselines/comparison/inference_benchmark.csv \
  --output-dir 02_Baselines/comparison
```

The inference benchmark should be generated using `benchmark_baseline_inference.py` beforehand. For a fair comparison, all three models must be tested in the same GPU session with the same settings.

### Step 4: Ensemble and Calibration

This module implements ensemble learning, probability calibration, and ablation experiments for the three baseline models.

#### Features

- **Hard Voting** (`C1_hard_voting.py`): Combines predictions from the three baseline models using majority voting, with probability-based tie-breaking.
- **Soft Voting** (`C2_soft_voting.py`): Averages predicted class probabilities across models to generate final predictions.
- **Temperature Scaling** (`C3_temperature_scaling.py`): Fits temperature parameters using validation data and generates calibrated test probabilities.
- **Ensemble Strategy Comparison** (`C4_1_Comparison.py`): Compares the best individual model, Hard Voting, Soft Voting, and Soft Voting with Temperature Scaling.
- **Model Ablation** (`C4_2_model_ablation.py`): Evaluates different combinations of the three baseline models using Soft Voting.
- **Shared Utilities** (`common.py`, `soft_voting_utils.py`): Provides reusable functions for data loading, validation, probability processing, and Soft Voting.


#### Usage

Run the following commands from the project root directory:

```powershell
python .\03_Ensemble\C1_hard_voting.py
python .\03_Ensemble\C2_soft_voting.py
python .\03_Ensemble\C3_temperature_scaling.py
python .\03_Ensemble\C4_1_Comparison.py
python .\03_Ensemble\C4_2_model_ablation.py
```

### Step 5: LLM Experiments and Analysis

Configure a valid DeepSeek API key before running the LLM experiments. Do not commit API credentials to the repository.

Run:

```bash
python 04_LLM_Analysis/llm_experiment.py
python 04_LLM_Analysis/merge_analysis_data.py
python 04_LLM_Analysis/error_analysis.py
python 04_LLM_Analysis/calc_metrics.py
python 04_LLM_Analysis/collect_efficiency.py
python 04_LLM_Analysis/eval_model_ablation.py
```

The standardized prompts are available in:

```text
04_LLM_Analysis/llm_prompt.md
```

### Step 6: Final Evaluation

The final evaluation and aggregated results are maintained in:

```text
05_Evaluation/
├── evaluation.py
├── all_results.csv
└── result_analysis.md
```

Refer to these files for the final metrics and comprehensive experimental analysis.


## 5. Repository Structure

```text
Project-Root/
│
├── README.md
├── 01_Data/
├── 02_Baselines/
├── 03_Ensemble/
├── 04_LLM_Analysis/
└── 05_Evaluation/
```

Each module contains its implementation scripts, relevant experimental outputs, and supporting documentation.

## 6. Reproducibility Notes

- Use the same dataset version and label mapping across all experiments.
- Keep the official test set separate from training and validation.
- Use validation data only for model selection and Temperature Scaling fitting.
- Ensure that sample IDs and probability columns are aligned across all models.
- Use the same effective training batch size for baseline comparisons.
- Do not commit API keys or private credentials.
- Large model weights and checkpoints are stored in Kaggle Notebook Output rather than GitHub.

The baseline model checkpoints can be retrieved from the corresponding Kaggle notebooks:

| Model | Kaggle Notebook |
|---|---|
| RoBERTa-base | `roberta-task2-qevasion-recovered` |
| DeBERTa-v3-base | `deberta-v3-task2-qevasion` |
| XLNet-base-cased | `xlnet-base-task2-qevasion` |
| Baseline comparison | [Kaggle Notebook](https://www.kaggle.com/code/wuhuilan0819/task2-baseline-comparison) |


## 7. Project Contributions

| Member | Responsibility | Main Contributions |
|:---:|---|---|
| Zhao Ziyu | Dataset & Evaluation | Dataset preparation, label taxonomy, data preprocessing, evaluation metrics, and experimental setup. |
| Wu Huilan | Individual Baselines | Implementation and training of the three baseline models (RoBERTa, DeBERTa, and XLNet), including training configurations and baseline performance evaluation. |
| Liu Xiatong | Ensemble & Calibration | Implementation and evaluation of ensemble methods, including Hard Voting, Soft Voting, Temperature Scaling, and model ablation experiments. |
| Sun Jiahui | LLM & Analysis | LLM-based experiments, LLM-assisted classification, error analysis, and computational efficiency analysis. |