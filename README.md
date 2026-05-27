# MLOps Assignment 2 — Hugging Face Fine-Tuning, Experiment Tracking & Model Deployment

**IIT Jodhpur | PGD AI Program | MLOps Course**

---

## Project Overview

This project demonstrates a complete end-to-end MLOps workflow for text classification using Hugging Face Transformers, Kaggle GPU training, Weights & Biases (W&B) experiment tracking, and Hugging Face model deployment.

A pre-trained DistilBERT model (`distilbert-base-cased`) was fine-tuned on the AG News dataset for 4-class topic classification:

* World
* Sports
* Business
* Sci/Tech

The main objective of this assignment was to understand the practical MLOps workflow including model training, experiment tracking, reproducibility, secure credential management, and public model deployment.

---

## MLOps Pipeline

```text
AG News Dataset
        ↓
Tokenization
        ↓
DistilBERT Fine-Tuning
        ↓
W&B Experiment Tracking
        ↓
Model Evaluation
        ↓
Hugging Face Deployment
        ↓
GitHub Documentation
```

---

## Features

* Fine-tuning using Hugging Face Trainer API
* Experiment tracking using Weights & Biases
* GPU-based training on Kaggle
* Secure credential handling using Kaggle Secrets
* Automatic model upload to Hugging Face Hub
* Evaluation metrics logging
* Reproducible training workflow

---

## Tech Stack

* Python 3.10
* Hugging Face Transformers
* Hugging Face Datasets
* PyTorch
* Weights & Biases (W&B)
* Kaggle Notebooks
* Scikit-learn

---

## Repository Structure

```text
mlops-assignment2/
├── mlops-assignment2.ipynb   # Main Kaggle training notebook
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## Kaggle Training Workflow

1. Imported the starter notebook into Kaggle
2. Enabled GPU T4 x2 accelerator
3. Enabled internet access in Kaggle settings
4. Added API credentials using Kaggle Secrets:

   * `WANDB_API_KEY`
   * `HF_TOKEN`
5. Loaded and preprocessed the AG News dataset
6. Fine-tuned the DistilBERT model
7. Logged training metrics and hyperparameters to W&B
8. Evaluated model performance
9. Uploaded the trained model to Hugging Face Hub

---

## Secure Credential Management

Kaggle Secrets was used to securely store:

* `WANDB_API_KEY`
* `HF_TOKEN`

These credentials were loaded securely during runtime using `kaggle_secrets`.

```python
from kaggle_secrets import UserSecretsClient

secrets = UserSecretsClient()

os.environ['WANDB_API_KEY'] = secrets.get_secret('WANDB_API_KEY')
os.environ['HF_TOKEN'] = secrets.get_secret('HF_TOKEN')
```


---

## Training Configuration

| Parameter           | Value                       |
| ------------------- | --------------------------- |
| Base Model          | `distilbert-base-cased`     |
| Dataset             | AG News                     |
| Task                | 4-Class Text Classification |
| Epochs              | 3                           |
| Train Batch Size    | 16                          |
| Eval Batch Size     | 32                          |
| Learning Rate       | 3e-5                        |
| Max Sequence Length | 128                         |
| Platform            | Kaggle GPU T4 x2            |

---

## Results

| Metric            | Score  |
| ----------------- | ------ |
| Accuracy          | 0.9100 |
| Weighted F1 Score | 0.9105 |
| Eval Loss         | 0.6638 |


---


## Reproducibility

The following practices were used to make the workflow reproducible:

* Hyperparameters tracked using W&B
* Training metrics automatically logged
* Evaluation report saved as a W&B Artifact
* Public Hugging Face model versioning
* Secure credential management using Kaggle Secrets

---


## Submission Links

| Resource           | Link                                                                                 
| ------------------ | 
| GitHub Repository  | https://github.com/rnema4/mlops-assignment2                                          |
| Kaggle Notebook    | https://www.kaggle.com/code/ruchirnemag25ait2090/mlops-assignment2                   |
| Hugging Face Model | https://huggingface.co/rnema4/distilbert-agnews-topics                               |
| W&B Dashboard      | https://wandb.ai/g25ait2090-indian-institute-of-technology-jodhpur/mlops-assignment2 |

---