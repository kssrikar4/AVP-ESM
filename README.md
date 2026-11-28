# Active Virulence Prediction using Evolutionary Scale Modeling
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face Transformers](https://img.shields.io/badge/Transformers-FFC000?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers/index)
[![Meta](https://img.shields.io/badge/Meta-0078D4?style=for-the-badge&logo=meta&logoColor=white)](https://ai.meta.com/research/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)

![Placeholder for Web interface](.plots/app.png)

This repository contains the code used for training the protein virulence classification model, sequence redundancy reduction pipelines, extensive benchmark evaluations, and a web interface for making predictions. The project fine-tunes Evolutionary Scale Modeling (`ESM-2`) protein language models to accurately classify whether a protein sequence is a bacterial virulence factor or a non-virulent protein.

## Repository Structure

  * `app.py`: The Streamlit web interface code for making interactive predictions.
  * `training.py`: The Python script used for training the ESM-2 model with an active learning approach.
  * `data_splits.py`: Pipeline for sequence redundancy reduction (CD-HIT & Diamond BLASTp) and generating deduplicated non-redundant benchmark splits.
  * `benchmark.py`: Complete evaluation script benchmarking fine-tuned ESM-2 models against homology search and sequence-composition baselines.
  * `data_splits/`: Directory containing the training set and deduplicated non-redundant evaluation splits.
  * `.plots/`: Directory containing all active learning, embedding, and benchmark plots:
    * `.plots/benchmark_plots/`: Publication-ready figures evaluating model performance on non-redundant splits.

## Web Interface

The `app.py` script provides a user-friendly web interface built with **Streamlit** that allows you to paste a protein sequence and get a real-time prediction. It supports fine-tuned models hosted on Hugging Face:
  * [`kssrikar4/AVP-ESM2-8m`](https://huggingface.co/kssrikar4/AVP-ESM2-8m) (8M parameters)
  * [`kssrikar4/AVP-ESM2-35m`](https://huggingface.co/kssrikar4/AVP-ESM2-35m) (35M parameters)
  * [`kssrikar4/AVP-ESM2-150m`](https://huggingface.co/kssrikar4/AVP-ESM2-150m) (150M parameters)

### How to Run the App

1.  **Clone this repository:**
    ```bash
    git clone https://github.com/kssrikar4/AVP-ESM.git
    cd AVP-ESM
    ```
2.  **Install dependencies:**
    ```bash
    python -m venv py
    source py/bin/activate  # On Windows: `py\Scripts\activate`
    pip install -r requirements.txt
    ```
3.  **Run the Streamlit app:**
    ```bash
    streamlit run app.py
    ```
    
## Model Details

The core of this project is a fine-tuned `ESM-2` protein language model. It is designed for binary classification of protein sequences, distinguishing between virulence factors and non-virulence factors.

**Intended Use:** The primary purpose of this model is to assist in bioinformatics research, antimicrobial target discovery, and bacterial pathogen analysis. It is **not intended for clinical diagnostic purposes**.

### Data Sources

The model was trained on a curated dataset of protein sequences from various sources:

  * **Positive Data (Virulence Factors):**
      * **VFDB** (Virulence Factor Database)
      * **VPAgs-Dataset4ML**
      * **VirulentPred 2.0**

  * **Negative Data (Non-Virulence Factors):**
      * **VPAgs-Dataset4ML**
      * **VirulentPred 2.0**
      * **InterPro**

![Sequence Length Distribution](.plots/sequence_length_distribution.png)

_Distribution of protein sequence lengths across the training and evaluation dataset._

### Training Procedure

The model is fine-tuned using a multi-iteration **active learning approach** to improve its performance by focusing on the most challenging examples.

**Training Strategy:**

1.  **Initial Training:** The model was initially trained on a small, randomly sampled subset of the labeled data.
2.  **Iterative Querying:** The model predicted on a large pool of unlabeled data.
3.  **Uncertainty Sampling:** The most uncertain samples were identified using a **Least Confidence querying strategy**.
4.  **Re-labeling and Retraining:** These newly selected samples were added to the labeled training set, and the model was retrained on the expanded dataset.

---

## Evaluation & Performance of 8M model

The model's performance was evaluated on a held-out test set to provide an unbiased measure of its effectiveness.

#### Intermediate Evaluation on Validation Set
This report reflects the model's performance on a validation set used during the training loop to monitor progress and guide the active learning strategy.

| Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| Non-Virulent | 0.99 | 0.99 | 0.99 | 2479 |
| Virulent | 0.99 | 1.00 | 0.99 | 2620 |
| **Accuracy** | **-** | **-** | **0.99** | **5099** |
| **Macro Avg** | **0.99** | **0.99** | **0.99** | **5099** |
| **Weighted Avg** | **0.99** | **0.99** | **0.99** | **5099** |

* **Intermediate Evaluation Confusion Matrix:**
![Intermediate Confusion Matrix 8M](.plots/8m-validation.png)

_A detailed breakdown of correct and incorrect predictions on the validation set._

#### Final Evaluation on Held-out Test Set
This report presents the model's final performance on the held-out test set.

* **Final Test Accuracy:** 0.9534
* **Final Test F1 Score (Macro):** 0.9534

| Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| Negative | 0.96 | 0.95 | 0.95 | 6492 |
| Positive | 0.95 | 0.96 | 0.95 | 6491 |
| **Accuracy** | **-** | **-** | **0.95** | **12983** |
| **Macro Avg** | **0.95** | **0.95** | **0.95** | **12983** |
| **Weighted Avg** | **0.95** | **0.95** | **0.95** | **12983** |

* **Final Test Accuracy Confusion Matrix:**
![Final Test Confusion Matrix 8M](.plots/8m-test.png)

_A detailed breakdown of correct and incorrect predictions on the test set._

---

## Evaluation & Performance of 35M model

#### Intermediate Evaluation on Validation Set

| Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| Non-Virulent | 1.00 | 1.00 | 1.00 | 2451 |
| Virulent | 1.00 | 1.00 | 1.00 | 2648 |
| **Accuracy** | **-** | **-** | **1.00** | **5099** |
| **Macro Avg** | **1.00** | **1.00** | **1.00** | **5099** |
| **Weighted Avg** | **1.00** | **1.00** | **1.00** | **5099** |

* **Intermediate Evaluation Confusion Matrix:**
![Intermediate Confusion Matrix 35M](.plots/35m-validation.png)

_A detailed breakdown of correct and incorrect predictions on the validation set._

#### Final Evaluation on Held-out Test Set

* **Final Test Accuracy:** 0.9570
* **Final Test F1 Score (Macro):** 0.9570

| Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| Negative | 0.96 | 0.95 | 0.96 | 6491 |
| Positive | 0.96 | 0.97 | 0.96 | 6492 |
| **Accuracy** | **-** | **-** | **0.96** | **12983** |
| **Macro Avg** | **0.96** | **0.96** | **0.96** | **12983** |
| **Weighted Avg** | **0.96** | **0.96** | **0.96** | **12983** |

* **Final Test Accuracy Confusion Matrix:**
![Final Test Confusion Matrix 35M](.plots/35m-test.png)

_A detailed breakdown of correct and incorrect predictions on the test set._

---

## Evaluation & Performance of 150M model

#### Intermediate Evaluation on Validation Set

| Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| Non-Virulent | 1.00 | 1.00 | 1.00 | 2625 |
| Virulent | 1.00 | 1.00 | 1.00 | 2474 |
| **Accuracy** | **-** | **-** | **1.00** | **5099** |
| **Macro Avg** | **1.00** | **1.00** | **1.00** | **5099** |
| **Weighted Avg** | **1.00** | **1.00** | **1.00** | **5099** |

* **Intermediate Evaluation Confusion Matrix:**
![Intermediate Confusion Matrix 150M](.plots/150m-validation.png)

_A detailed breakdown of correct and incorrect predictions on the validation set._

#### Final Evaluation on Held-out Test Set

* **Final Test Accuracy:** 0.9601
* **Final Test F1 Score (Macro):** 0.9601

| Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| Negative | 0.96 | 0.96 | 0.96 | 6491 |
| Positive | 0.96 | 0.96 | 0.96 | 6492 |
| **Accuracy** | **-** | **-** | **0.96** | **12983** |
| **Macro Avg** | **0.96** | **0.96** | **0.96** | **12983** |
| **Weighted Avg** | **0.96** | **0.96** | **0.96** | **12983** |

* **Final Test Accuracy Confusion Matrix:**
![Final Test Confusion Matrix 150M](.plots/150m-test.png)

_A detailed breakdown of correct and incorrect predictions on the test set._

---

## Visualizations

| Plot | Description |
| :--- | :--- |
| **Active Learning Performance** | Shows the model's accuracy improvement over successive active learning iterations. |
| **CLS Embeddings (t-SNE)** | Shows the separability of the positive and negative classes in a reduced-dimension space using t-SNE. |
| **CLS Embeddings (UMAP)** | Shows the separability of the positive and negative classes in a reduced-dimension space using UMAP. |

### Visualizations of 8M model

* **Active Learning Performance:**
![Active Learning Performance 8M](.plots/8m-alp.png)

_This plot shows the 8M model's accuracy improvement over successive active learning iterations._

* **CLS Embeddings Visualization (t-SNE):**
![CLS Embeddings t-SNE 8M](.plots/8m-tsne.png)

_This plot shows the separability of positive and negative classes in a 2D t-SNE projection of 8M CLS embeddings._

* **CLS Embeddings Visualization (UMAP):**
![CLS Embeddings UMAP 8M](.plots/8m-umap.png)

_This plot shows the separability of positive and negative classes in a 2D UMAP projection of 8M CLS embeddings._

### Visualizations of 35M model

* **Active Learning Performance:**
![Active Learning Performance 35M](.plots/35m-alp.png)

_This plot shows the 35M model's accuracy improvement over successive active learning iterations._

* **CLS Embeddings Visualization (t-SNE):**
![CLS Embeddings t-SNE 35M](.plots/35m-tsne.png)

_This plot shows the separability of positive and negative classes in a 2D t-SNE projection of 35M CLS embeddings._

* **CLS Embeddings Visualization (UMAP):**
![CLS Embeddings UMAP 35M](.plots/35m-umap.png)

_This plot shows the separability of positive and negative classes in a 2D UMAP projection of 35M CLS embeddings._

### Visualizations of 150M model

* **Active Learning Performance:**
![Active Learning Performance 150M](.plots/150m-alp.png)

_This plot shows the 150M model's accuracy improvement over successive active learning iterations._

* **CLS Embeddings Visualization (t-SNE):**
![CLS Embeddings t-SNE 150M](.plots/150m-tsne.png)

_This plot shows the separability of positive and negative classes in a 2D t-SNE projection of 150M CLS embeddings._

* **CLS Embeddings Visualization (UMAP):**
![CLS Embeddings UMAP 150M](.plots/150m-umap.png)

_This plot shows the separability of positive and negative classes in a 2D UMAP projection of 150M CLS embeddings._

---

## Sequence Redundancy Reduction & Benchmark Evaluation

### Motivation & Methodology
In protein classification tasks, random train/test splits frequently suffer from **sequence leakage**—where test sequences share high sequence similarity with training homologs. Under random splitting, simple alignment-based search can yield deceptively high performance through direct memorization.

To evaluate genuine out-of-distribution biological generalization, we established a rigorous redundancy reduction pipeline:
1. **Cross-set Homology Filtering:** Using sensitive **Diamond BLASTp** against the 47,131 training sequences, all test sequences sharing $\ge 40\%$ and $\ge 30\%$ global sequence identity were removed.
2. **Internal Cluster Deduplication:** The filtered test subsets were clustered internally using **CD-HIT** (`-c 0.4 -n 2 -d 0`) to eliminate pairwise redundancy within the test set itself.

This produced four non-redundant benchmark splits:
* **Non-Redundant 40% (Cross-set)**: $N = 1,106$ sequences ($<40\%$ identity to train set)
* **Non-Redundant 40% (CD-HIT Clustered)**: $N = 1,028$ clusters ($<40\%$ identity to train set, internally clustered)
* **Non-Redundant 30% (Cross-set)**: $N = 823$ sequences ($<30\%$ twilight-zone identity to train set)
* **Non-Redundant 30% (CD-HIT Clustered)**: $N = 763$ clusters ($<30\%$ identity to train set, internally clustered)

### Baseline Methods
We benchmarked the fine-tuned ESM-2 models against four reference bioinformatics baselines:
1. **Diamond BLASTp (Top-1 Nearest Neighbor):** Predicts the label of the closest training homolog ($E\text{-value} \le 10^{-3}$), defaulting to majority class if no hit exists.
2. **Diamond BLASTp (Top-5 Weighted):** Computes bitscore-weighted consensus probability over the top-5 training matches.
3. **Di-Peptide Composition (DPC, 2-mer) + Logistic Regression:** Relative frequencies of all 400 amino acid pairs fitted with regularized logistic regression.
4. **Amino Acid Composition (AAC) + Logistic Regression:** 20-dimensional amino acid composition fitted with regularized logistic regression.
5. **Majority Class Baseline:** Predicts the most prevalent training class.

---

### Benchmark Comparison Across Non-Redundant Splits

| Model / Baseline | NR 40% (Cross-set)<br>*(N=1,106)* | NR 40% (Clustered)<br>*(N=1,028)* | NR 30% (Cross-set)<br>*(N=823)* | NR 30% (Clustered)<br>*(N=763)* |
| :--- | :---: | :---: | :---: | :---: |
| **Majority Class Baseline** | 54.79% (F1: 35.4%) | 54.18% (F1: 35.1%) | 51.52% (F1: 34.0%) | 50.98% (F1: 33.8%) |
| **AAC + Logistic Regression** | 65.28% (F1: 64.0%) | 65.37% (F1: 64.2%) | 62.58% (F1: 61.8%) | 62.65% (F1: 61.9%) |
| **DPC (2-mer) + Logistic Reg** | 67.09% (F1: 64.9%) | 67.80% (F1: 65.8%) | 63.18% (F1: 61.4%) | 63.83% (F1: 62.2%) |
| **Diamond BLASTp (Top-1)** | 69.71% (F1: 68.7%) | 70.04% (F1: 69.0%) | 62.45% (F1: 58.2%) | 62.39% (F1: 57.9%) |
| **Diamond BLASTp (Top-5 Weighted)** | 69.71% (F1: 68.7%) | 70.04% (F1: 69.0%) | 62.45% (F1: 58.3%) | 62.39% (F1: 57.9%) |
| **AVP-ESM2-8m (8M params)** | **95.30% (F1: 95.3%)** | **95.23% (F1: 95.2%)** | **94.41% (F1: 94.4%)** | **94.23% (F1: 94.2%)** |
| **AVP-ESM2-35m (35M params)** | **96.38% (F1: 96.3%)** | **96.30% (F1: 96.3%)** | **96.11% (F1: 96.1%)** | **96.07% (F1: 96.1%)** |
| **AVP-ESM2-150m (150M params)** | **95.93% (F1: 95.9%)** | **95.82% (F1: 95.8%)** | **95.14% (F1: 95.1%)** | **95.02% (F1: 95.0%)** |

---

### Detailed Multi-Metric Profile (NR 40% Split, N=1,106)

| Model / Baseline | Accuracy | Balanced Acc | Macro F1 | Virulent F1 | Non-Virulent F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Diamond BLASTp (Top-1)** | 69.71% | 72.08% | 68.72% | 63.15% | 74.29% | 79.20% | 80.54% |
| **AAC + Logistic Regression** | 65.28% | 64.08% | 64.03% | 70.73% | 57.33% | 68.86% | 69.41% |
| **DPC (2-mer) + Logistic Reg** | 67.09% | 65.31% | 64.94% | 73.62% | 56.25% | 70.39% | 71.30% |
| **AVP-ESM2-8m** | **95.30%** | **95.24%** | **95.25%** | **95.72%** | **94.79%** | **97.67%** | **98.24%** |
| **AVP-ESM2-35m** | **96.38%** | **96.33%** | **96.35%** | **96.71%** | **95.99%** | **98.67%** | **98.92%** |
| **AVP-ESM2-150m** | **95.93%** | **95.87%** | **95.89%** | **96.30%** | **95.49%** | **98.75%** | **99.04%** |

---

### Benchmark Figures & Visualizations

The following diagnostic plots illustrate the benchmark findings across all non-redundant splits:

#### 1. Grouped Bar Chart Comparison
![Benchmark Grouped Bars](.plots/benchmark_plots/1_benchmark_grouped_bars.png)

_Side-by-side comparison of overall Accuracy (A) and Macro F1-score (B) across non-redundant splits (40% and 30% sequence identity cutoffs) for fine-tuned ESM-2 models and reference baselines._

---

#### 2. Generalization Trajectory Across Redundancy Cutoffs
![Homology Trajectory](.plots/benchmark_plots/2_homology_collapse_trajectory.png)

_Accuracy trajectory across non-redundant splits. While homology search (Diamond BLASTp) collapses by >34 percentage points down to 62.45% at the 30% identity threshold, ESM-2 models maintain stable, robust performance (>94.4%)._

---

#### 3. Balanced Performance Profile (Area Under Curves & Class F1)
![Balanced Performance Profile](.plots/benchmark_plots/3_sequence_identity_leakage_distribution.png)

_Area Under the ROC and Precision-Recall Curves (A) and class-specific F1-scores for virulent and non-virulent proteins (B) on the Non-Redundant 40% split._

---

#### 4. Normalized Confusion Matrices Grid
![Confusion Matrices Grid](.plots/benchmark_plots/4_confusion_matrices_grid.png)

_Normalized $2 \times 2$ confusion matrices comparing prediction error distributions between Diamond BLASTp and fine-tuned ESM-2 models (8M, 35M, and 150M) on the Non-Redundant 40% split._

---

#### 5. Multi-Metric Radar Comparison
![Radar Multi-Metric Profile](.plots/benchmark_plots/5_radar_multimetric_profile.png)

_Six-axis radar comparison (Accuracy, Balanced Accuracy, Macro F1, Virulent F1, Non-Virulent F1, and ROC-AUC) demonstrating the comprehensive performance margin of ESM-2 models over baseline methods._

---

#### 6. ESM-2 Parameter Scaling Dynamics
![Model Scaling Dynamics](.plots/benchmark_plots/6_model_scaling_dynamics.png)

_Classification accuracy as a function of ESM-2 parameter count (8M, 35M, 150M) across cross-set and clustered non-redundant evaluation splits._

---

### Key Benchmark Findings

1. **Homology Transfer Fails on Remote Sequences:** When sequence identity to the training set is capped below 40%, Diamond BLASTp accuracy falls to **69.71%**. At the strict 30% twilight-zone threshold, it collapses to **62.45%**, performing no better than simple di-peptide composition (**63.18%**).
2. **ESM-2 Models Learn True Evolutionary Representations:** Unlike alignment lookups or sequence composition models, fine-tuned ESM-2 transformers capture non-linear structural and functional motifs, retaining **$\ge 94.4\%$ accuracy and $\ge 98\%$ ROC-AUC** even below 30% sequence identity.
3. **Optimal Model Capacity at 35M Parameters:** The **AVP-ESM2-35m** checkpoint achieved the highest generalization score across all benchmarks (**96.38%** on NR 40%, **96.11%** on NR 30%).
4. **Fast and Lightweight Inference with 8M:** The compact **AVP-ESM2-8m** model delivers **95.30%** accuracy on non-redundant proteins, providing a highly efficient option for rapid large-scale proteome screening.

---

## Acknowledgements

I would like to express my gratitude to the following organizations and projects for their foundational work and resources that made this project possible:

  * **Facebook AI Research (FAIR):** For creating and open-sourcing the **ESM-2** protein language model.
  * **PyTorch:** For providing an efficient deep learning framework used for all model training and inference.
  * **Hugging Face `transformers`:** For the user-friendly library that simplified the use of the pre-trained ESM-2 model and its tokenizer.
  * **Data Providers:** For making their valuable datasets publicly available. Our project was built upon data from:
      * [**VFDB**](https://www.mgc.ac.cn/VFs/download.htm)
      * [**VPAgs-Dataset4ML**](https://data.mendeley.com/datasets/w78tyrjz4z/1)
      * [**VirulentPred 2.0**](https://bioinfo.icgeb.res.in/virulent2/down.html)
      * [**InterPro**](https://www.ebi.ac.uk/interpro/)
  * **Google Gemini:** For its assistance in generating code.

## Licensing

This project is licensed under the **GNU Lesser General Public License v2.1 (LGPL-2.1)**.
