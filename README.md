# 🛡️ KAVACH-LM — Indian Cyber-Fraud Intelligence & Forensic Triage

**KAVACH-LM is an AI-assisted cyber-fraud triage project designed to classify digital communications as `SCAM`, `SUSPICIOUS`, or `LEGITIMATE` and generate structured forensic-style explanations.**

The project uses a Qwen-family base language model with parameter-efficient LoRA fine-tuning. Its workflow includes dataset preparation, model fine-tuning, LoRA weight fusion, comparative evaluation, and local interactive inference.

> **Project status:** This repository contains Colab notebooks, datasets, a local inference script, dependency information, and preliminary evaluation artifacts. The notebooks are research workflows, not a claim that every experiment has been independently reproduced from a clean environment. See [Known Issues & Reproducibility](#18-known-issues--reproducibility) before running them.

## Project Resources

| Resource | Link |
|---|---|
| **Kaggle dataset** | [KAVACH-LM Indian Cyber-Fraud Triage Dataset](https://www.kaggle.com/datasets/darshanhv296/kavach-train-dataset) |
| **Google Drive files and model artifacts** | [Open KAVACH-LM Google Drive folder](https://drive.google.com/drive/folders/1z2Npllc9rxL7Bxjhc46oCVpYX6wu7077?usp=sharing) |
| **Hugging Face** | [Published KAVACH-LM model](https://huggingface.co/darshanhv296/kavach-lm-qwen3.5-4b) |

> **Hugging Face link:** The exact KAVACH-LM Hugging Face repository URL was not included in the supplied information. Replace the placeholder above with the actual public model or dataset URL before publishing this README. Do not link the base Qwen model as though it were your own KAVACH-LM release.

---

## Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Solution and Intended Capabilities](#3-solution-and-intended-capabilities)
4. [What Makes KAVACH-LM Different](#4-what-makes-kavach-lm-different)
5. [Dataset](#5-dataset)
6. [Model and Fine-Tuning Method](#6-model-and-fine-tuning-method)
7. [System Architecture](#7-system-architecture)
8. [Google Colab Workflow](#8-google-colab-workflow)
9. [Notebook Guide](#9-notebook-guide)
10. [Model Fusion](#10-model-fusion)
11. [Evaluation and Preliminary Results](#11-evaluation-and-preliminary-results)
12. [Local Interactive Chat](#12-local-interactive-chat)
13. [Repository Structure](#13-repository-structure)
14. [Technology Stack](#14-technology-stack)
15. [Installation and Usage](#15-installation-and-usage)
16. [Output Format](#16-output-format)
17. [Responsible Use, Safety and Privacy](#17-responsible-use-safety-and-privacy)
18. [Known Issues & Reproducibility](#18-known-issues--reproducibility)
19. [Limitations and Future Work](#19-limitations-and-future-work)

---

## 1. Project Overview

Digital fraud often begins with a message that appears to come from a bank, payment provider, courier company, government service, employer, or familiar brand. These messages may use urgency, threats, rewards, fake verification requests, or suspicious links to persuade recipients to reveal information or transfer money.

KAVACH-LM is designed to analyze the content and context of such communications. Rather than returning only a binary spam/not-spam decision, the intended system produces a three-way verdict and a structured explanation that can help a person understand why a message may be risky.

**Primary objective:** Convert an unstructured digital communication into an explainable cyber-fraud triage result.

KAVACH-LM is a decision-support prototype. It does not independently verify a sender, prove that a person committed fraud, or replace official cybercrime investigation.

## 2. Problem Statement

Common fraud-detection approaches can leave users with three important gaps:

1. **Limited classification:** A basic spam label does not explain the evidence behind a prediction.
2. **Context sensitivity:** Legitimate and fraudulent messages can use similar language. A banking or OTP reference alone is not proof of fraud.
3. **Lack of next steps:** Users need practical precautions and an explanation, not only a category.

KAVACH-LM explores the use of a domain-adapted language model to provide classification together with structured, human-readable analysis.

## 3. Solution and Intended Capabilities

The model is designed around three primary verdicts:

| Verdict | Intended interpretation |
|---|---|
| `SCAM` | The communication contains indicators consistent with fraudulent or malicious activity. |
| `SUSPICIOUS` | The communication contains concerning indicators but needs independent verification. |
| `LEGITIMATE` | The communication appears genuine based on the information supplied. |

The intended analysis can cover:

- Bank, UPI and payment-related impersonation.
- KYC and account-blocking messages.
- Phishing links and suspicious websites.
- Courier and delivery notifications.
- Government-service and tax-related impersonation.
- Fake investment and financial opportunities.
- OTP and account-verification manipulation.
- Social-engineering tactics, urgency and threats.
- Brand impersonation and reward messages.

These are intended analysis areas, not a guarantee that every fraud type or language variant is reliably detected.

## 4. What Makes KAVACH-LM Different

KAVACH-LM is designed as a **forensic triage assistant**, rather than only a conventional spam classifier.

### 4.1 Structured forensic-style response

The model is prompted to return a structured response that can include:

| Field | Purpose |
|---|---|
| `verdict` | SCAM, SUSPICIOUS, or LEGITIMATE classification. |
| `risk_score` | Model-generated risk indicator. It is not automatically a calibrated probability. |
| `scam_taxonomy` | Suspected fraud category. |
| `evidence` | Indicators supporting the assessment. |
| `manipulation_tactics` | Possible social-engineering techniques. |
| `extracted_iocs` | Potential indicators such as URLs, phone numbers or UPI identifiers, when present in the message. |
| `golden_hour_action` | Suggested immediate protective steps. |
| `ncrp_complaint_draft` | A draft complaint for the user to review and correct. |

The exact keys and completeness of a response depend on the prompt and model output. Consumers of the output should validate the JSON and treat extracted indicators as untrusted data.

### 4.2 Indian digital-fraud context

The dataset and prompts are intended to represent fraud scenarios relevant to Indian digital communications, including UPI, banking, KYC, courier and government-service contexts.

### 4.3 Explanation alongside classification

The intended output provides supporting evidence and a rationale, so users can inspect the indicators behind a verdict.

### 4.4 Action-oriented triage

The model can suggest protective actions and prepare a complaint draft. These are recommendations for human review, not automatic reporting or enforcement.

### 4.5 Adapter-based model customization

LoRA allows the project to adapt a base language model without updating every base-model parameter. The adapter can also be merged into the base model to create a standalone fused model.

## 5. Dataset

The repository includes two JSONL datasets:

| File | Records | Intended use |
|---|---:|---|
| `kavach_train_lm.jsonl` | 20,905 | Fine-tuning data |
| `kavach_test_lm.jsonl` | 1,500 | Held-out evaluation data |
| **Total** | **22,405** | Supplied dataset records |

### 5.1 Dataset fields

The supplied JSONL records use these fields:

| Field | Description |
|---|---|
| `prompt` | The input instruction or message context. |
| `completion` | The expected model response, commonly represented as structured text/JSON. |
| `domain` | Domain/category metadata. |
| `expand_row_source` | Dataset expansion/source metadata. |

The exact values and availability of optional metadata can vary by record.

### 5.2 Example record shape

The following is an illustrative schema example, not a verbatim dataset record:

```json
{
  "prompt": "Analyze the supplied message for possible cyber fraud.",
  "completion": "{\"verdict\":\"SCAM\",\"risk_score\":95}",
  "domain": "governance",
  "expand_row_source": "example"
}
```

### 5.3 Dataset publication

- **Kaggle:** [KAVACH-LM Indian Cyber-Fraud Triage Dataset](https://www.kaggle.com/datasets/darshanhv296/kavach-train-dataset)
- **Google Drive:** [KAVACH-LM shared project folder](https://drive.google.com/drive/folders/1z2Npllc9rxL7Bxjhc46oCVpYX6wu7077?usp=sharing)
- **Hugging Face:** Add the exact public KAVACH-LM model/dataset repository URL when available.

Keep the training and test partitions separate. Do not train on the held-out test examples or use test results to tune the model and then report the same test set as an untouched final evaluation.

## 6. Model and Fine-Tuning Method

### 6.1 Configured base model

The end-to-end training notebook defaults to:

`Qwen/Qwen3.5-4B`

The notebook also contains commented alternative model IDs:

- `Qwen/Qwen3-4B-Instruct-2507`
- `Qwen/Qwen2.5-3B-Instruct`
- `Qwen/Qwen2.5-7B-Instruct`
- `google/gemma-3-4b-it`
- `meta-llama/Llama-3.2-3B-Instruct`

These are configuration alternatives in the notebook. Their presence does **not** mean that all of them have been trained or evaluated for this project. Some gated models may require Hugging Face authentication and acceptance of their model terms.

### 6.2 LoRA configuration in the supplied training notebook

The notebook's default configuration is:

| Parameter | Notebook default |
|---|---:|
| LoRA rank (`r`) | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Epochs | 3 |
| Learning rate | 0.0002 |
| Per-device batch size | 2 |
| Gradient accumulation | 8 |
| Effective batch size per device | 16 |
| Maximum sequence length | 1,024 |
| Warmup ratio | 0.05 |
| Weight decay | 0.01 |
| Evaluation batch size | 4 |

These are notebook defaults, not proof that a particular published checkpoint was trained with every setting unchanged. Record the actual settings from the executed run when publishing a model.

### 6.3 LoRA and QLoRA

LoRA (Low-Rank Adaptation) adds trainable low-rank matrices to selected model layers. This reduces the number of trainable parameters compared with full fine-tuning.

The training notebook installs and uses BitsAndBytes and includes a 4-bit quantization configuration for QLoRA. Quantized loading can reduce GPU memory requirements, but actual feasibility depends on the selected model, GPU, software versions and sequence length.

### 6.4 Training objective

The end-to-end notebook formats examples as supervised chat sequences and masks the prompt portion of the labels so that the training loss is applied to the assistant response tokens.

The notebook currently contains a dataset-field compatibility issue described in [Known Issues & Reproducibility](#18-known-issues--reproducibility). Resolve that issue before treating the notebook as a runnable reproduction of training.

## 7. System Architecture

```text
                  KAVACH-LM DATA
                        |
             +----------+----------+
             |                     |
        Train JSONL            Test JSONL
      20,905 records          1,500 records
             |
             v
      Hugging Face Base Model
          Qwen family
             |
             v
       Quantized Model Setup
          (QLoRA)
             |
             v
       LoRA Fine-Tuning
             |
             v
       Trained LoRA Adapter
             |
             v
       Adapter + Base Model
             |
             v
        Weight Fusion
       merge_and_unload()
             |
             v
       Standalone Fused Model
             |
       +-----+----------------+
       |                      |
       v                      v
  Evaluation             Local Inference
       |                      |
       v                      v
 Metrics, CSVs          Message Analysis
 and Graphs             Structured Output
       |
       v
 Google Drive Artifacts
```

### Main stages

1. Upload the training and test datasets to the Colab runtime.
2. Load the configured base model and tokenizer from Hugging Face.
3. Prepare the training examples and chat-template formatting.
4. Configure LoRA and quantized model loading.
5. Fine-tune the adapter on the training partition.
6. Save the adapter and training artifacts.
7. Load the base model in the precision required for fusion.
8. Attach the adapter and merge its weights.
9. Save the standalone fused model.
10. Run inference on held-out evaluation examples.
11. Parse model responses and calculate metrics.
12. Save predictions, reports and plots.

## 8. Google Colab Workflow

The project uses Google Colab for GPU-based training, fusion and evaluation. Google Drive is used by the notebooks for persistent output storage.

### 8.1 Open Colab

Visit https://colab.research.google.com/ and sign in.

### 8.2 Upload the notebook

For the complete training workflow, open:

`kavach_end_to_end_lora_finetune_and_eval.ipynb`

### 8.3 Select a GPU runtime

In Colab, select **Runtime → Change runtime type → GPU**. The available GPU depends on the account, region and current Colab availability.

The notebook checks `torch.cuda.is_available()` and stops if CUDA is unavailable.

### 8.4 Upload the datasets

The first notebook cell requests both files from the local computer:

- `kavach_train_lm.jsonl`
- `kavach_test_lm.jsonl`

Select both files in the upload dialog. The notebook stores them under `/content/kavach_datasets`.

### 8.5 Configure and run training

The next configuration cell selects the base model and defines LoRA/training parameters. Run the notebook cells in order after resolving the dataset schema issue described below.

### 8.6 Save artifacts

The notebook is configured to use Google Drive paths for the fused model and training/evaluation outputs. Mounting Drive requires authorization. Ensure the Drive account has enough free storage for model weights, checkpoints and generated reports.

### 8.7 Internet and storage usage

- The base model must be downloaded from Hugging Face unless it is already cached in the runtime.
- Installing Python packages requires internet access.
- Uploading the dataset from the PC uses the Colab upload connection.
- Saving outputs to Drive uses the Google Drive connection.
- Colab `/content` storage is temporary and can be cleared when the runtime ends.
- Drive storage is persistent, subject to available quota and successful file writes.

## 9. Notebook Guide

### 9.1 `cloud_to_cloud_hf_kaggle_uploader.ipynb`

**Purpose:** Cloud-to-cloud publishing/upload workflow for project resources associated with Hugging Face and Kaggle.

Use this notebook to manage the cloud upload workflow rather than manually transferring large artifacts through the local machine. Review its configuration cells, authentication requirements, destination repository IDs and selected files before running it. Never commit Hugging Face or Kaggle access tokens to GitHub or include them in notebook output.

### 9.2 `kavach_end_to_end_lora_finetune_and_eval.ipynb`

**Purpose:** Main end-to-end training workflow.

The notebook includes:

1. Dependency installation and imports.
2. GPU availability and memory checks.
3. Manual upload of training and test JSONL files.
4. Base-model selection.
5. LoRA and training hyperparameter configuration.
6. Dataset loading and formatting.
7. Base-model and tokenizer loading from Hugging Face.
8. Quantized model preparation and LoRA fine-tuning.
9. Adapter saving and model fusion.
10. Evaluation and result generation.
11. Google Drive artifact storage.
12. Optional fused-model ZIP export.

Use this notebook when you want to train an adapter from the supplied training dataset and then create/evaluate a fused model.

### 9.3 `kavach_fuser.ipynb`

**Purpose:** Fuse an already-existing LoRA adapter with its compatible base model.

The notebook includes:

1. Dependency installation and Drive mounting.
2. Manual upload of a LoRA adapter ZIP and test dataset.
3. Adapter extraction.
4. Reading `adapter_config.json` to identify the configured base model.
5. Loading the base model from Hugging Face.
6. Attaching the adapter.
7. Merging adapter weights using PEFT.
8. Saving the fused model to Google Drive.
9. Running base-versus-fused inference and evaluation.
10. Exporting prediction and evaluation artifacts.

This notebook is for **merging an existing adapter**. It does not train a new adapter from scratch.

### 9.4 `kavach_base_vs_fused_eval.ipynb`

**Purpose:** Compare an existing fused model against the untouched base model.

The notebook loads a test dataset, loads the fused model from its configured Google Drive directory, evaluates it, loads the base model from Hugging Face, and runs the same prompts for comparison. It then creates prediction CSVs and evaluation visualizations.

The fused model must already exist at the path configured in the notebook. Check the notebook's path and dataset-loading cells before running it.

## 10. Model Fusion

LoRA training produces adapter weights separately from the base model. Fusion combines the learned adapter updates with the base model weights to create a standalone model.

The notebooks use PEFT's `merge_and_unload()` operation for this step.

Conceptually:

```text
Original Base Model
        +
Trained LoRA Adapter
        |
        v
Merge Adapter Weights
        |
        v
Standalone Fused Model
```

The fused model can be loaded directly for inference without separately attaching the LoRA adapter.

**Compatibility matters:** Use the same base-model architecture and compatible base-model revision that were used to train the adapter. An adapter configuration may identify a model repository, but it does not by itself prove that every model revision or tokenizer is interchangeable.

The fusion notebook and end-to-end notebook are separate workflows: one merges an existing adapter; the other includes adapter training before fusion.

## 11. Evaluation and Preliminary Results

The repository contains a preliminary paired benchmark summary and a percentage comparison graph.

### 11.1 Preliminary 1500 example paired benchmark

The supplied benchmark artifacts were previously summarized as follows:

| Metric | Base Qwen/Qwen3.5-4B | KAVACH-LM v2 |
|---|---:|---:|
| Accuracy | 42.00% | 98.67% |
| Macro F1-score | 47.99% | 98.22% |
| SCAM recall | 37.70% | 98.36% |
| SUSPICIOUS recall | 65.38% | 100.00% |
| LEGITIMATE recall | 36.51% | 98.41% |
| Valid JSON | 8.67% | 100.00% |

### 11.2 Metric explanations

- **Accuracy:** Fraction of evaluated examples for which the predicted class matches the expected class.
- **Macro F1:** Mean of the class-level F1 scores, giving each class equal weight.
- **Recall:** Fraction of actual examples in a class that the model correctly identifies.
- **Valid JSON:** Fraction of outputs that pass the JSON validity check used by the evaluation code. This does not establish factual correctness.
- **Unparsed prediction:** An output from which the evaluation parser cannot extract a recognized class.

### 11.3 Evaluation limitations

The preliminary benchmark is a limited paired comparison. A larger evaluation should report the complete sample count, class-wise precision/recall/F1, confusion matrix, JSON validity, false-positive behavior, and relevant subgroup results. Avoid making claims about real-world detection effectiveness without independent testing on representative real-world data.

The separate full-dataset evaluation notebook is intended for a larger run, but its actual results must be generated and saved before reporting them.

## 12. Local Interactive Chat

File:

`kavach_lm_local_chat.py`

This script provides a local interactive command-line interface for testing a model directory.

### Model selection

The application supports selecting a model folder through a folder picker. It can work with:

- A standalone fused model directory.
- A LoRA adapter directory containing its adapter configuration and weights.

For an adapter directory, the script loads the configured base model and attaches/merges the adapter for inference.

### Basic usage

From the repository directory:

```bash
python kavach_lm_local_chat.py
```

Select the model folder when prompted, then enter a message to analyze.

The application supports these commands:

| Command | Purpose |
|---|---|
| `switch` | Select another model folder. |
| `exit` | Close the application. |

The script uses the model's generated response. Review the complete output rather than relying only on any extracted verdict or risk score.

### Hardware considerations

A 4B model can require substantial RAM/VRAM. CPU execution may be slow and may not be practical on every computer. GPU execution requires a compatible PyTorch/CUDA setup and sufficient memory. The actual requirements depend on model precision, quantization and runtime configuration.

## 13. Repository Structure

The following reflects the repository layout supplied for this release:

```text
C:\\ADAPTION_LABS\\GITHUB/
│
├── DATASET/
│   ├── kavach_train_lm.jsonl
│   └── kavach_test_lm.jsonl
│
├── RESULTS/
│   ├── base_vs_v2_percentage_graphs.png
│   └── base_vs_v2_summary.csv
│
├── cloud_to_cloud_hf_kaggle_uploader.ipynb
├── kavach_base_vs_fused_eval.ipynb
├── kavach_end_to_end_lora_finetune_and_eval.ipynb
├── kavach_fuser.ipynb
├── kavach_lm_local_chat.py
├── README.md
└── requirements.txt
```

### File-by-file explanation

| File or folder | Description |
|---|---|
| `DATASET/kavach_train_lm.jsonl` | Training partition containing 20,905 records. |
| `DATASET/kavach_test_lm.jsonl` | Test partition containing 1,500 records. |
| `RESULTS/base_vs_v2_summary.csv` | Preliminary base-versus-V2 benchmark summary. |
| `RESULTS/base_vs_v2_percentage_graphs.png` | Graphical representation of the preliminary comparison. |
| `cloud_to_cloud_hf_kaggle_uploader.ipynb` | Notebook for the cloud-to-cloud upload workflow involving Hugging Face and Kaggle. |
| `kavach_end_to_end_lora_finetune_and_eval.ipynb` | Main Colab notebook for QLoRA fine-tuning, fusion and evaluation. |
| `kavach_fuser.ipynb` | Notebook for loading an existing adapter, fusing it with the base model and evaluating it. |
| `kavach_base_vs_fused_eval.ipynb` | Notebook for comparing an existing fused model against the base model. |
| `kavach_lm_local_chat.py` | Local interactive inference application with model-folder selection. |
| `requirements.txt` | Core Python dependencies for local inference and model tooling. |
| `README.md` | Project overview, setup, architecture, notebook instructions, evaluation scope and limitations. |

Model weights are not included in the listed GitHub repository structure. The notebooks download the configured base model from Hugging Face and save generated artifacts to Google Drive. The shared [Google Drive project folder](https://drive.google.com/drive/folders/1z2Npllc9rxL7Bxjhc46oCVpYX6wu7077?usp=sharing) is the supplied location for associated project files and artifacts.

## 14. Technology Stack

| Layer | Technology |
|---|---|
| Base model | Qwen model family; default `Qwen/Qwen3.5-4B` |
| Deep learning | PyTorch |
| Model loading | Hugging Face Transformers |
| Fine-tuning | PEFT / LoRA |
| Quantization | BitsAndBytes / QLoRA |
| Dataset processing | Hugging Face Datasets, Pandas |
| Evaluation | Scikit-learn |
| Numerical processing | NumPy |
| Visualization | Matplotlib, Seaborn |
| Notebook execution | Google Colab |
| Model and dataset access | Hugging Face |
| Persistent output storage | Google Drive |
| Local inference | Python |

## 15. Installation and Usage

### 15.1 Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/KAVACH-LM.git
cd KAVACH-LM
```

Replace `YOUR_USERNAME` with the GitHub account that hosts the repository.

### 15.2 Create a virtual environment

**Windows:**

```cmd
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 15.3 Install dependencies

```bash
pip install -r requirements.txt
```

The supplied requirements file is a small core dependency list. The Colab notebooks install additional packages for training, quantization, evaluation and plotting. A compatible PyTorch build and, for GPU execution, compatible CUDA drivers/runtime may need to be installed for the target machine.

### 15.4 Run local inference

```bash
python kavach_lm_local_chat.py
```

Select a local fused-model or adapter folder when prompted.

### 15.5 Run training in Colab

Open `kavach_end_to_end_lora_finetune_and_eval.ipynb` in Google Colab, select a GPU runtime, upload both JSONL files, verify the data mapping, and execute the cells in order.

### 15.6 Run adapter fusion

Open `kavach_fuser.ipynb`, upload the existing adapter ZIP and test data when requested, verify base-model compatibility, and run the fusion/evaluation workflow.

### 15.7 Run base-versus-fused evaluation

Open `kavach_base_vs_fused_eval.ipynb`. Confirm that the fused-model Drive path points to the model you intend to evaluate and that the evaluation data is correctly mapped.

## 16. Output Format

A simplified illustrative response shape is shown below. It is not a guarantee that every model output contains every field.

```json
{
  "verdict": "SCAM",
  "risk_score": 95,
  "scam_taxonomy": "Banking impersonation",
  "evidence": [
    "Requests urgent account verification through an untrusted link"
  ],
  "manipulation_tactics": [
    "Urgency",
    "Account-threat language"
  ],
  "extracted_iocs": {
    "urls": [],
    "phone_numbers": [],
    "upi_ids": []
  },
  "golden_hour_action": [
    "Do not open the link",
    "Contact the bank using its official channel"
  ],
  "ncrp_complaint_draft": "Draft for review and correction by the user."
}
```

The `risk_score` is a model-generated score and must not be interpreted as a statistically calibrated probability unless calibration has been independently measured. Extracted URLs, phone numbers and identifiers must be treated as untrusted input.

## 17. Responsible Use, Safety and Privacy

KAVACH-LM is an AI-assisted triage tool. It is not a replacement for a bank, payment provider, cybersecurity professional, law-enforcement agency or official cybercrime reporting service.

- A model verdict is not proof of fraud or criminal conduct.
- False positives and false negatives are possible.
- Verify messages using independently obtained official contact details.
- Never share OTPs, PINs, passwords or banking credentials.
- Do not open suspicious links or install unknown APKs based only on a model's assessment.
- Review and correct complaint drafts before submitting them.
- Do not upload private or sensitive communications without appropriate consent and safeguards.
- Do not automatically block, accuse, report or take financial action against a person solely because of a model prediction.
- Treat model-generated explanations and extracted indicators as unverified until checked.

## 18. Known Issues & Reproducibility

The supplied files should be treated as the source of truth for the current repository state. The following points need attention before claiming that the repository reproduces a complete training run.

### 18.1 Dataset schema mismatch

The supplied JSONL dataset uses:

- `prompt`
- `completion`
- `domain`
- `expand_row_source`

However, the existing `kavach_fuser.ipynb` contains data-loading code configured for fields such as `input` and `output`. The end-to-end training notebook also contains a formatter that accesses `item["input"]` and `item["output"]` for its non-`messages` branch.

**Action required:** Update the training and evaluation data-loading code to map the actual dataset fields correctly. For example, use `prompt` as the user-side text and `completion` as the expected assistant response, while preserving any relevant metadata. Validate a few records and verify the label parser before running a full job.

Do not assume that changing only the column names is sufficient: inspect whether each `prompt` already contains the full instruction and whether the `completion` is the exact target format expected by the tokenizer and evaluator.

### 18.2 Training versus adapter fusion

These notebooks perform different tasks:

- `kavach_end_to_end_lora_finetune_and_eval.ipynb` includes a new LoRA fine-tuning workflow.
- `kavach_fuser.ipynb` loads and merges an existing LoRA adapter.
- `kavach_base_vs_fused_eval.ipynb` evaluates an already-saved fused model against the base model.

Merging an existing adapter is not the same as training a new adapter. Keep the adapter, fused model and experiment results clearly versioned.

### 18.3 Benchmark sample size

The published preliminary comparison is based on 150 paired examples. The supplied test dataset contains 1,500 records. These are different evaluation scopes and must not be conflated.

### 18.4 Record the actual experiment configuration

For each new training run, record:

- Base model repository and exact revision.
- Dataset version and checksums.
- Training and test record counts.
- LoRA rank, alpha, dropout and target modules.
- Quantization configuration.
- Epochs, learning rate and effective batch size.
- Random seed.
- GPU model and available VRAM.
- Training loss and checkpoint details.
- Evaluation sample count and metrics.

### 18.5 Model and data licensing

Confirm that the dataset content can be redistributed under the license selected for the dataset. The base model and third-party packages have their own licenses and terms.

## 19. Limitations and Future Work

### Current limitations

1. Model predictions can be incorrect.
2. Dataset coverage may not represent all current fraud patterns.
3. Language and regional coverage require broader evaluation.
4. Valid JSON does not guarantee factual accuracy.
5. Risk-score calibration has not been established by the supplied benchmark summary.
6. The preliminary benchmark is limited to 150 paired examples.
7. Notebook dataset-field compatibility needs correction before a clean reproduction.
8. Local 4B inference can require substantial memory and may be slow on CPU.
9. A model-generated complaint draft requires user review.

### Potential future work

- Expand independently validated Indian-language and Hinglish examples.
- Evaluate on additional real-world and out-of-distribution data.
- Measure false-positive and false-negative rates by fraud category.
- Calibrate risk scores.
- Improve extraction and validation of URLs and other indicators.
- Add safe integrations with URL reputation and threat-intelligence sources.
- Build a web-based forensic triage interface.
- Provide a documented inference API.
- Publish versioned model artifacts and reproducible evaluation reports.

### Acknowledgements

KAVACH-LM uses and builds upon the open-source machine-learning ecosystem, including:

- PyTorch
- Hugging Face Transformers
- Hugging Face PEFT
- BitsAndBytes
- Hugging Face Datasets
- Scikit-learn
- Google Colab

The configured default base model is from the Qwen model family.

This project is being developed as part of the **Adaption Adaptive Intelligence Challenge, organised by HackCulture**.

---

## Project Summary

KAVACH-LM explores domain-adapted language-model-based cyber-fraud triage for Indian digital communications.

Its workflow connects:

**Custom Dataset → QLoRA Fine-Tuning → LoRA Fusion → Comparative Evaluation → Structured Forensic Inference**

**KAVACH-LM — Detect the deception. Understand the evidence. Respond with confidence.**
