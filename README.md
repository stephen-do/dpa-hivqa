# DPA-HiVQA: Enhancing Structured Radiology Reporting with Dual-Path Cross-Attention

## Overview

Structured radiology reporting can improve clinical decision support by standardizing and abnormal clinical findings into hierarchical formats. However, thousands of questions in structured report templates about findings is prohibitively time-consuming that can limit the clinical adoption. Furthermore, early existence of medical VQA dataset basically focused on free-text and independent question-answer pair, while recent dataset Rad-ReStruct introduced a hierarchical VQA but the accompanied model still replies heavily on flattened embedding representation and single path text-image fusion mechanisms that inadequately handle complex hierarchical dependencies responses. In the paper,  we propose DPA-HiVQA (Dual-Path Cross-Attention for Hierarchical VQA), addressing these limitations through two key contributions: (1) multi-scale image embedding representing global semantic embeddings with patch-level spatial features from domain-specific BioViL encoder; (2) dual-path cross-attention mechanism enabling simultaneous holistic semantic information and fine-grained spatial reasoning. By evaluating on the Rad-ReStruct benchmark, the model substantially outperforms the previous state-of-the-art method with an overall F1-score and Level 3 F1-score improvement by 21.48\% and 31.4\% respectively. The proposed model demonstrates that dual-path cross-attention architectures can effectively connect holistic semantic understanding and fine-grained spatial detail, paving the way for practical AI-assisted structured reporting systems that reduce radiologist burden while maintaining diagnostic accuracy.

#### Architecture Overview: 

<img src="figures/architecture.png" alt="pipeline" width="100%"/>

## Setup

### 1. Clone Repository
```bash
git clone https://github.com/stephen-do/rad-restruct.git
cd dpa-hivqa
```

### 2. Install Requirements
```bash
conda create -n rad python=3.8
conda activate rad
pip install torch==1.10.0+cu113 torchvision==0.11.1+cu113 --index-url https://download.pytorch.org/whl/cu113
pip install -r requirements.txt
```

### 3. Download Data

**Rad-ReStruct Dataset**:
- Download images from https://openi.nlm.nih.gov/imgs/collections/NLMCXR_png.tgz
- Unpack and copy image files into `data/radrestruct/images`

## Training

### Standard Training (with model_global.py)
```bash
python train.py \
  --run_name "run_namme" \
  --batch_size 32 \
  --epochs 50 \
  --lr 1e-5 \
  --progressive \
  --aug_history \
  --mixed_precision \
  --classifier_dropout 0.2 \
  --acc_grad_batches 2 \
  --image_res 448 \
  --resize_size 512 \
```

### Key Training Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--progressive` | True | Use history in questions (CRITICAL) |
| `--aug_history` | True | Random history augmentation |
| `--mixed_precision` | True | FP16 training for speed |
| `--classifier_dropout` | 0.2 | Dropout before classifier |
| `--level_weight_strategy` | retention | Loss weighting strategy |
| `--acc_grad_batches` | 2 | Gradient accumulation steps |
| `--image_res` | 448 | Final crop size (DO NOT CHANGE) |
| `--resize_size` | 512 | Resize before crop (DO NOT CHANGE) |

## Evaluation

### Run Evaluation
```bash
python evaluate.py \
  --batch_size 1 \
  --progressive \
  --match_instances \
  --use_pretrained \
  --model_dir "checkpoints_radrestruct/your_run/best.ckpt" \
  --image_res 448 \
  --resize_size 512
```

## Project Structure

```
rad-restruct/
├── model.py                    # Dual-branch model (global + patch features)
├── model_global.py             # Simplified model (global features only) - DEFAULT
├── train.py                    # Training script
├── evaluate.py                 # Evaluation script
├── data_utils/
│   ├── data_radrestruct.py     # Dataset, tokenization, history encoding
│   └── preprocessing_radrestruct.py
├── evaluation/
│   ├── evaluator_radrestruct.py      # Metrics, hierarchy enforcement
│   └── predict_autoregressive.py     # Autoregressive inference
└── data/radrestruct/
    ├── report_keys.json              # 3,500 vector indices to question paths
    ├── answer_options.json           # 96 answer classes
    ├── template_final_clean.json     # Report hierarchy tree
    └── images/                       # Chest X-ray images
```

## Important Notes

### Image Preprocessing
BioViL-T requires exact preprocessing to match pretraining:
```python
transforms.Resize(512)           # Resize SHORT EDGE to 512
transforms.CenterCrop(448)       # Center crop to 448×448
transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                     std=[0.229, 0.224, 0.225])
```

### Training Modes
- **Training step**: Batched question-level training with level-weighted loss
- **Epoch end**: Full autoregressive report generation for true hierarchical performance

### Checkpoint Loading
Use `strict=False` when loading checkpoints - different model variants may have different keys.

## Monitoring Training

TensorBoard logs available at `runs/<run_name>/`:
```bash
tensorboard --logdir runs
```

**Key Metrics**:
- `Loss/train`, `Loss/val`: BCEWithLogitsLoss
- `F1/val`, `F1/train`: Primary evaluation metric
