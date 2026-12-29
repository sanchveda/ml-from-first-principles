# ML from first principles

Core machine learning built from scratch, from linear regression to GRPO, in NumPy and PyTorch.

Each file covers one topic. The code comes first, and the checks or sample data are at the bottom.
Run a file directly to try it:

```
python3 mlfp/deep_learning/activations.py
```

## Roadmap

Work through it in this order. Ticked items are finished.

### 1. Classical ML
- [x] [Linear regression](mlfp/classical/linear_regression.py)
- [x] [Logistic regression](mlfp/classical/logistic_regression.py)
- [x] [K-means](mlfp/classical/kmeans.py)
- [ ] [PCA with SVD](mlfp/classical/pca.py)

### 2. Deep learning
- [ ] [Stable softmax](mlfp/deep_learning/softmax.py)
- [ ] [Cross-entropy](mlfp/deep_learning/cross_entropy.py)
- [ ] [Activations](mlfp/deep_learning/activations.py)
- [ ] [MLP with manual backprop](mlfp/deep_learning/mlp.py)
- [ ] [Loss functions](mlfp/deep_learning/losses.py)
- [ ] [PyTorch training loop](mlfp/deep_learning/training_loop.py)
- [ ] [Adam](mlfp/deep_learning/optimizers.py)
- [ ] [LayerNorm and RMSNorm](mlfp/deep_learning/normalization.py)
- [ ] [InfoNCE](mlfp/deep_learning/infonce.py)

### 3. Transformers: building blocks
- [ ] [Scaled dot-product attention](mlfp/transformers/attention.py)
- [ ] [Causal and padding masks](mlfp/transformers/masking.py)
- [ ] [Multi-head attention](mlfp/transformers/multihead_attention.py)
- [ ] [Sinusoidal positional encoding](mlfp/transformers/positional.py)
- [ ] [RoPE](mlfp/transformers/rope.py)
- [ ] [FFN and SwiGLU](mlfp/transformers/ffn.py)
- [ ] [Residual connections, pre-norm and post-norm](mlfp/transformers/block.py)

### 4. Transformers: a complete model
- [ ] [Decoder-only transformer](mlfp/transformers/transformer.py)
- [ ] [Character-level tokenizer and batching](mlfp/transformers/tokenizer.py)
- [ ] [Overfit one batch, then train](mlfp/transformers/train.py)
- [ ] [Temperature, top-k and top-p sampling](mlfp/inference/sampling.py)
- [ ] [Grouped-query attention](mlfp/transformers/gqa.py)
- [ ] [KV caching](mlfp/inference/kv_cache.py)

### 5. LLM training
- [ ] [LoRA](mlfp/llm_training/lora.py)
- [ ] [SFT](mlfp/llm_training/sft.py)
- [ ] [DPO](mlfp/llm_training/dpo.py)
- [ ] [PPO objective](mlfp/llm_training/ppo.py)
- [ ] [GRPO objective](mlfp/llm_training/grpo.py)
