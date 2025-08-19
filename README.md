# SVD-Transformer: Efficient Language Model Fine-tuning

This repository implements a vanilla transformer architecture with efficient fine-tuning capabilities using Singular Value Decomposition (SVD). It includes training on Wiki40B and fine-tuning on conversational datasets.

### 📐 What is SVD Fine-Tuning?

Given a weight matrix $W \in \mathbb{R}^{m \times n}$, Singular Value Decomposition (SVD) factorizes it as:

$$
W = U \Sigma V^\top,
$$

where  
- $U \in \mathbb{R}^{m \times r}$ and $V \in \mathbb{R}^{n \times r}$ are (semi-)orthogonal matrices,  
- $\Sigma = \mathrm{diag}(\sigma_1, \sigma_2, \dots, \sigma_r)$ is the diagonal matrix of singular values.

---

In our **fine-tuning approach**, we freeze $U$ and $V$ and only train a new set of scalar multipliers $z \in \mathbb{R}^r$ applied to the singular values:

$$
\Sigma' = \mathrm{diag}(z_1 \sigma_1, \; z_2 \sigma_2, \; \dots, \; z_r \sigma_r).
$$

The adapted weight matrix is then:

$$
W' = U \Sigma' V^\top.
$$

---

This method:
- reduces fine-tuning to updating only $r$ parameters (the vector $z$) per weight matrix,  
- preserves the structure of the pretrained weights,  
- and enables efficient adaptation of large models to new domains.

In this repository:
- The vanilla transformer is first trained on **Wiki40B**,  
- then fine-tuned on **OASST1** by learning only the $z$ vector for each decomposed weight matrix.


## 🏗️ Architecture

The project consists of several key components:

- **`vanilla_transformer.py`**: Core transformer implementation with self-attention, feed-forward layers, and generation capabilities
- **`train_wiki40b.py`**: Training script for language modeling on Wiki40B dataset
- **`fine_tune_oasst1.py`**: Fine-tuning script using SVD for conversational AI
- **`svd_ft.py`**: SVD-based fine-tuning utilities
- **`generate.py`**: Text generation script for trained models
- **`generate_svf.py`**: Text generation script for fine-tuned models

## 📋 Requirements

```bash
pip install -r requirements.txt
```

## 🚀 Quick Start

### 1. Train Base Language Model

Train a transformer on Wiki40B for general language understanding:

```bash
python train_wiki40b.py \
    --block_size 512 \
    --n_layers 12 \
    --n_heads 12 \
    --embed_dim 768 \
    --batch_size 8 \
    --steps 6000000 \
    --lr 5e-4 \
    --warmup_steps 1000
```

This transformer would have 123,966,720 parameters. It will take about 1.2M steps in this configuration to go over one epoch in training.

**Parameters:**
- `--block_size`: Sequence length (default: 512)
- `--n_layers`: Number of transformer layers (default: 12)
- `--n_heads`: Number of attention heads (default: 12)
- `--embed_dim`: Embedding dimension (default: 768)
- `--batch_size`: Training batch size (default: 8)
- `--steps`: Number of training steps (default: 6000000)
- `--lr`: Learning rate (default: 5e-4)
- `--warmup_steps`: Warmup steps for learning rate (default: 1000)

### 2. Fine-tune for Conversations

In this repository we fine-tune the pre-trained model on conversational data from OASST1 using SVD:

```bash
python fine_tune_oasst1.py \
    --base_ckpt checkpoints_vanilla_wiki40b/ckpt_step20000.pt \
    --steps 6000 \
    --svf_rank 512 \
    --lr 5e-4
```

**Parameters:**
- `--base_ckpt`: Path to pre-trained checkpoint
- `--steps`: Fine-tuning steps (default: 6000)
- `--svf_rank`: SVD rank for parameter reduction (default: None)
- `--lr`: Learning rate (default: 5e-4)
- `--reg_lambda`: L2 regularization (default: 1e-4)

### 3. Generate Text

Generate text from trained models:

```bash
python generate.py \
    --checkpoint checkpoints_vanilla_wiki40b/ckpt_step6000000.pt \
    --prompt "Once upon a time" \
    --max_new_tokens 100 \
    --temperature 0.8
```

**Parameters:**
- `--checkpoint`: Path to model checkpoint
- `--prompt`: Starting text for generation
- `--max_new_tokens`: Number of tokens to generate
- `--temperature`: Sampling temperature (0.1-2.0)
- `--top_k`: Top-k sampling (default: 50)
- `--top_p`: Nucleus sampling (default: 0.9)
- `--model_config`: Model configuration preset (default: default)

For running the fine-tuned version:

```bash
python generate_svf.py \
    --base_checkpoint checkpoints_vanilla_wiki40b/ckpt_step6000000.pt \
    --svf_state svf_dailydialog_state.pt \
    --prompt "[USER] Hello, how are you? [/USR]" \
    --max_new_tokens 100 \
    --temperature 0.8
```

**Parameters:**
- `--base_checkpoint`: Path to base Wiki-40B trained checkpoint
- `--svf_state`: Path to SVD fine-tuned state file (default: svf_dailydialog_state.pt)
- `--prompt`: Starting prompt in conversation format (default: [USER] Hello, how are you? [/USR])
- `--max_new_token`s: Number of tokens to generate (default: 100)
- `--temperature`: Sampling temperature 0.1-2.0 (default: 0.8)
- `--top_k`: Top-k sampling (default: 50)
- `--top_p`: Nucleus sampling (default: 0.9)
- `--svf_rank`: SVD rank for parameter reduction (default: None)
- `--model_config`: Model configuration preset (default: default)

## 📁 File Structure

```
SVD-transformer/
├── vanilla_transformer.py      # Core transformer implementation
├── train_wiki40b.py            # Base model training
├── fine_tune_oasst1.py         # SVD fine-tuning
├── svd_ft.py                   # SVD utilities
├── generate.py                 # Text generation
├── generate_svf.py             # Text generation
├── requirements.txt            # Dependencies
└── checkpoints_vanilla_wiki40b/  # Training checkpoints
    ├── ckpt_step20000.pt
    ├── ckpt_step40000.pt
    └── ...
```

## 📚 References

- **Transformer Architecture**: "Attention Is All You Need" (Vaswani et al., 2017)
- **SVD Fine-tuning**: SVFit: "Parameter-Efficient Fine-Tuning of Large Pre-Trained Models Using Singular Values" (Sun et al., 2024)
- **Wiki40B**: Language modeling dataset
- **OASST1**: OpenAssistant conversational dataset

## 🤝 Contributing

Feel free to submit issues and enhancement requests!
