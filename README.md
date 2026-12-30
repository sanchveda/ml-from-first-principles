# ML from first principles

Machine learning built from scratch, from linear regression to GRPO, in NumPy and PyTorch.

Each topic is one short file: the idea, the code, and something to run at the bottom.

```
python3 mlfp/classical/kmeans.py
```

*This is a work in progress, and some topics are still outlines.*

## Contents

1. [Classical ML](#1-classical-ml)
2. [Deep learning](#2-deep-learning)
3. [Transformers](#3-transformers)
4. [LLM training](#4-llm-training)
5. [Inference](#5-inference)

### 1. Classical ML

| Topic | What it's about |
|---|---|
| [Linear regression](mlfp/classical/linear_regression.py) | Fitting a line with gradient descent |
| [Logistic regression](mlfp/classical/logistic_regression.py) | Sigmoid, binary cross-entropy and their gradients |
| [K-means](mlfp/classical/kmeans.py) | Grouping points by alternating assign and update steps |
| [PCA](mlfp/classical/pca.py) | Finding the main directions in data with SVD |

### 2. Deep learning

| Topic | What it's about |
|---|---|
| [Softmax](mlfp/deep_learning/softmax/) | The function, its derivative, and a version that doesn't overflow |
| [Cross-entropy](mlfp/deep_learning/cross_entropy.py) | The classification loss and its simple gradient |
| [Activations](mlfp/deep_learning/activations.py) | Sigmoid to GELU, each with its derivative |
| [Loss functions](mlfp/deep_learning/losses.py) | MSE, MAE, Huber, hinge, cross-entropy and KL |
| [MLP](mlfp/deep_learning/mlp.py) | Backpropagation written by hand |
| [Training loop](mlfp/deep_learning/training_loop.py) | Training and evaluating a model in PyTorch |
| [Optimizers](mlfp/deep_learning/optimizers.py) | Adam from its update rule |
| [Normalization](mlfp/deep_learning/normalization.py) | LayerNorm and RMSNorm |
| [InfoNCE](mlfp/deep_learning/infonce.py) | Contrastive learning from matching pairs |

### 3. Transformers

| Topic | What it's about |
|---|---|
| [Attention](mlfp/transformers/attention.py) | Queries, keys and values |
| [Masking](mlfp/transformers/masking.py) | Hiding future tokens and padding |
| [Multi-head attention](mlfp/transformers/multihead_attention.py) | Several attention heads in parallel |
| [Positional encoding](mlfp/transformers/positional.py) | Sinusoidal positions |
| [RoPE](mlfp/transformers/rope.py) | Encoding position by rotating queries and keys |
| [Feed-forward and SwiGLU](mlfp/transformers/ffn.py) | The layer between attention layers |
| [Transformer block](mlfp/transformers/block.py) | Residual connections, pre-norm and post-norm |
| [Decoder-only transformer](mlfp/transformers/transformer.py) | Putting the pieces together |
| [Tokenizer](mlfp/transformers/tokenizer.py) | Turning characters into batches |
| [Training](mlfp/transformers/train.py) | Overfitting one batch, then training for real |
| [Grouped-query attention](mlfp/transformers/gqa.py) | Sharing keys and values between heads |

### 4. LLM training

| Topic | What it's about |
|---|---|
| [LoRA](mlfp/llm_training/lora.py) | Fine-tuning with small low-rank updates |
| [SFT](mlfp/llm_training/sft.py) | Learning from prompt and response pairs |
| [DPO](mlfp/llm_training/dpo.py) | Learning from preferred and rejected answers |
| [PPO](mlfp/llm_training/ppo.py) | The clipped policy objective |
| [GRPO](mlfp/llm_training/grpo.py) | Comparing answers within a group |

### 5. Inference

| Topic | What it's about |
|---|---|
| [Sampling](mlfp/inference/sampling.py) | Temperature, top-k and top-p |
| [KV cache](mlfp/inference/kv_cache.py) | Generating text without repeating work |
