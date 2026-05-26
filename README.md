# PixelDRL-MG (PyTorch reproduction + RL-side improvements)

PyTorch reproduction of **"Pixel level deep reinforcement learning for accurate and robust medical image segmentation"** (Liu et al., *Scientific Reports*, 2025), with a set of RL-side improvements built on top of the original algorithm.

> Liu, Y., Yuan, D., Xu, Z., Zhan, Y., Zhang, H., Lu, J., & Lukasiewicz, T. (2025). Pixel level deep reinforcement learning for accurate and robust medical image segmentation. *Scientific Reports* **15**, 8213. https://doi.org/10.1038/s41598-025-92117-2

---

## 1. Algorithm overview and contributions

### 1.1 The problem the paper attacks

Modern medical-image segmentation has converged on the U-Net family, and progress comes from bolting more sophisticated blocks onto it (attention gates, nested skips, Swin-Transformer encoders, etc.). The paper argues this path is unsustainable: parameter counts and deployment cost keep growing, and boundary accuracy — what segmentation tasks actually need — barely improves. The few existing deep-RL segmentation methods sidestep that ceiling but introduce their own problems:

1. **High training cost.** They typically need a pre-trained segmenter to produce a coarse mask, or human-supplied hints, before the RL loop kicks in.
2. **Independent iterative process.** Each refinement step looks at the mask in isolation, ignoring global context and neighboring pixels.
3. **High uncertainty of the mask.** Final masks come from thresholding a continuous probability map, which introduces quantization error.

### 1.2 PixelDRL-MG, what's new

The paper proposes **PixelDRL-MG** — *Pixel-level Deep Reinforcement Learning with Mask Generation* — built on three design choices:

1. **End-to-end pixel-by-pixel mask generation.** No pre-trained coarse mask, no user clicks. The policy network directly emits, *for every pixel*, one of two actions: "set to 0" (background) or "do nothing" (foreground). The output mask is therefore binary by construction, eliminating threshold-induced error.
2. **PA3C: Pixel-level Asynchronous Advantage Actor-Critic.** A re-purposing of A3C (Mnih et al., 2016) in which *each pixel is its own agent*, but all agents share a single fully-convolutional policy/value network. The reward, advantage, and gradient equations are all expressed in matrix form (Eqs. 13–16) so the per-pixel updates can be computed in one tensor pass.
3. **Dynamic iterative update policy.** Each episode is `t_max = 10` steps. Two architectural choices make the per-step decision use far more than a single pixel:

   - **Self-Attention Module (SAM)** on the fused multi-scale feature map gives each pixel access to *global* context: `M_att = Softmax(W · f_att + f_att)` (Eq. 1).
   - **Dilated convolutions (DC)** in every layer of the policy and value heads expand each pixel's receptive field over its *local* neighborhood without further downsampling, and avoid the resolution loss that plagues vanilla U-Net.

### 1.3 The MDP precisely

| Component | Definition |
|---|---|
| State `s^(t)` | The current per-pixel mask values (`s^(0) = I`, the input image). |
| Action `a^(t)` | Per pixel, a 2-way categorical: 0 = background, 1 = keep / foreground. |
| Transition | Deterministic: action 0 zeros the pixel, action 1 leaves it. |
| Reward `r^(t)` | `‖f^(t-1) − G‖² − ‖f^(t) − G‖²` per pixel (Eq. 12). |
| Return `R^(t)` | `r^(t) + γ · Σⱼ ω_{i-j} V(s_j^(t+1))` (Eq. 8); the convolutional weighting ω is realized by the dilated convs in the value head. |

The PA3C objective is the standard A3C one applied per pixel and averaged:

- **Value loss:** mean squared error between `R^(t)` and `V(s^(t))` (Eq. 13).
- **Policy loss:** `−log π(a | s) · A(a, s)`, with `A = R − V` treated as a constant (Eq. 15).

The full architecture: input image and current mask are concatenated and pass through a **half-channel dilated VGG16** feature extractor (32/64/128/256 channels instead of the usual 64/128/256/512). The multi-scale source feature maps `conv1-2`, `conv2-2`, `conv3-3` are fused, processed by SAM, and fed to the policy and value heads, both of which contain dilated convolutions. The whole thing is fully convolutional, so it accepts any input resolution.

### 1.4 Reported results

| Dataset | Δ BIoU vs. 2nd-best | Δ Dice vs. 2nd-best DL | Parameters |
|---|---|---|---|
| Cardiac (MSD Task02) | +3.4% | competitive | smallest of all baselines |
| Brain (LGG)          | +3.0% | +1.51% | smallest of all baselines |

It also wins under 50-shot and 100-shot data constraints, supporting the claim that the inductive bias of per-pixel RL is data-efficient.

---

## 2. Code organization

```
pixeldrl_mg/
├── configs/
│   ├── cardiac.yaml              # paper-faithful Cardiac config
│   ├── brain.yaml                # paper-faithful Brain config
│   ├── cardiac_optimized.yaml    # config showcasing the section-3 improvements
│   └── smoke.yaml                # tiny config for the smoke test
├── pixeldrl_mg/
│   ├── models/
│   │   ├── feature_extractor.py  # VGG16HalfDilated (half-channel + dilation)
│   │   ├── self_attention.py     # Non-Local-style SAM with optional downsampling
│   │   ├── heads.py              # PolicyHead + ValueHead with DilatedStack
│   │   └── pixeldrl_mg.py        # Full PixelDRL_MG model + config
│   ├── rl/
│   │   ├── environment.py        # MDP wrapper, rollout(), apply_action()
│   │   ├── rewards.py            # Paper reward + 4 improved variants
│   │   └── loss.py               # PA3C loss with optional GAE
│   ├── data/
│   │   └── datasets.py           # 2D medical dataset + synthetic + dataloaders
│   ├── evaluation/
│   │   ├── metrics.py            # Dice, PPV, SEN, IoU, BIoU, HD95
│   │   └── evaluator.py          # Full eval pass with no_grad + AMP
│   ├── training/
│   │   └── trainer.py            # Training loop (AMP, grad accum, schedulers)
│   └── utils/common.py           # Seeding, logging, config IO, checkpointing
├── scripts/
│   ├── train.py                  # `python scripts/train.py --config ...`
│   └── evaluate.py               # `python scripts/evaluate.py --checkpoint ...`
├── tests/smoke_test.py           # End-to-end smoke test on synthetic data
└── requirements.txt
```

### 2.1 Install and quick start

```bash
pip install -r requirements.txt

# Smoke test (synthetic data, ~30 s on CPU):
python tests/smoke_test.py

# Synthetic-data sanity run via the actual training entry point:
python scripts/train.py --config configs/smoke.yaml --synthetic

# Real Cardiac training (paper config):
python scripts/train.py --config configs/cardiac.yaml

# Brain training:
python scripts/train.py --config configs/brain.yaml

# Optimized config with the improvements from section 3 below:
python scripts/train.py --config configs/cardiac_optimized.yaml

# Evaluate a checkpoint:
python scripts/evaluate.py --config configs/cardiac.yaml \
    --checkpoint checkpoints/cardiac/best.pt
```

### 2.2 Data layout

For real datasets, point the config at a directory laid out as:

```
data/cardiac/train/
    images/  case01_slice017.png
             case01_slice018.png
             ...
    masks/   case01_slice017.png
             case01_slice018.png
             ...
```

Image and mask filenames must share the same stem. PNG, JPG, BMP, TIFF, NPY, and NIfTI are all supported. The paper's preprocessing — slice Cardiac volumes transversely and drop slices with no foreground — must be done offline before pointing at the directory.

### 2.3 Large-scale training and GPU efficiency

Several knobs in `TrainerConfig` exist specifically to scale the model up to bigger datasets and bigger GPUs than the paper used (which was constrained to `batch_size=2` on a single 3090):

- `use_amp: true` enables `torch.amp.autocast(float16)` and `GradScaler`, halving memory and roughly doubling throughput on Ampere+.
- `grad_accum_steps: N` simulates a larger batch without spending more memory.
- `sam_downsample: 2` downsamples the SAM input by 2× — the attention matrix is the model's quadratic-memory bottleneck, so this is a big win for large inputs.
- `num_workers` + `persistent_workers=True` + `prefetch_factor=4` keep the GPU fed.
- DDP is supported: launch with `torchrun --nproc-per-node=N scripts/train.py ...` after flipping `distributed: true` in the config.

### 2.4 Smoke test

`tests/smoke_test.py` exercises every module without ever needing a real dataset:

1. Forward shape check on the model.
2. Full rollout of the environment with sampled actions.
3. All four reward functions on a hand-crafted input where the answer is known.
4. Three training epochs on a tiny synthetic dataset, checking that losses are finite and rewards stay non-trivial.
5. A full evaluation pass producing all six metrics, each within their valid range.

Run it with `python tests/smoke_test.py` — finishes in well under a minute on CPU.

---

## 3. Algorithm optimizations — focus on the RL side

The paper deliberately keeps the RL machinery minimal so the contribution stays focused. That leaves several well-validated improvements on the table; all of them are implemented and can be turned on or off via the config.

### 3.1 Reward shaping (`pixeldrl_mg/rl/rewards.py`)

The paper's reward (Eq. 12) is local, dense, and unweighted. That makes it easy to learn but ignores three known issues:

| Problem | Fix in this repo | Mechanism |
|---|---|---|
| Boundary errors and bulk errors get equal weight, even though BIoU is what the paper actually wins on. | `BoundaryAwareReward` | Computes a soft boundary band around the GT mask via morphological dilation/erosion and multiplies the base reward by `1 + w · band`. The agent now earns more for fixing the very pixels that drive the BIoU score. |
| The reward is local; the agent gets no signal about whether its *overall* mask actually improved structurally. | `DiceImprovementReward` | Adds an image-level Dice-gain term broadcast across pixels, in addition to a small local term. The Dice term measures exactly the metric we report. |
| Extreme foreground/background imbalance — the easy "this is background" pixels dominate the gradient. | `FocalImprovementReward` | Scales the reward by `(1 − agreement)^γ` (focal-loss-style), so well-classified pixels contribute much less. |
| Want to combine several effects? | `CompositeReward` | Weighted sum of any subset of the above. |

All variants share the same interface, so they're drop-in. The recommended starting point is the boundary-aware reward — it directly targets the paper's headline metric without sacrificing convergence speed.

### 3.2 Advantage estimation upgrades (`pixeldrl_mg/rl/loss.py`)

The paper uses the original A3C n-step advantage. Two improvements with strong empirical track records are wired in:

1. **Generalized Advantage Estimation (GAE; Schulman et al., 2016).** Smooths the advantage with an extra `λ` parameter and reduces variance dramatically. Enable with `use_gae: true, gae_lambda: 0.95`.
2. **Per-batch advantage normalization** (zero-mean, unit-std). A standard PPO trick that stabilizes A3C-style updates as well, especially when reward magnitudes change across episodes. Enable with `advantage_normalize: true`.

Both have negligible cost — both are computed per-pixel in vectorized form.

### 3.3 State and exploration tweaks

- **Concatenate the current state with the input image** at every step. The paper's diagram describes feeding `s^(t)` as the input, but the *image itself* is the most informative signal — the model's `forward` does `cat([image, state], dim=1)` so neither is lost.
- **Entropy bonus** is a standard A3C addition that the paper does not list explicitly. Defaults to `0.01`; the optimized config raises it to `0.05` to keep the policy from collapsing to a trivial action distribution early in training.
- **Gradient clipping** to `‖g‖ ≤ 1.0` (`0.5` in the optimized config) is essential for A3C stability on long rollouts.

### 3.4 Architecture-side improvements

These are minor but worth noting:

- **Zero-initialized SAM output projection.** A small detail from the Non-Local paper: SAM starts as an identity map, so early training isn't perturbed by random attention. Cuts the warmup time noticeably.
- **HDC dilation pattern (1, 2, 4, 2, 1) in the policy and value heads.** Avoids the gridding artifact of monotonically increasing dilations described in the dilated-residual-network literature, while preserving the receptive-field gain.
- **Downsampled SAM** (`sam_downsample` > 1). The attention matrix is the model's only `O((HW)²)` cost — downsampling its input by 2× quarters that cost with negligible quality loss because the bilinear upsample at the end fills in the high-frequency detail anyway.

### 3.5 Pieces deliberately not included

A few well-known RL upgrades were *considered* and rejected because they fight the paper's design rather than complement it:

- **PPO / clipped surrogate.** Tempting, but the per-pixel agent setup gives each update O(HW) "samples", which already provides the variance reduction PPO is famous for; the extra clipping mostly slows convergence here.
- **Curiosity / intrinsic reward.** The reward signal is already dense and well-defined; adding intrinsic motivation tends to bias the agent toward exploring useless pixel-flip patterns.
- **Multi-agent communication channels.** The dilated convs + SAM already give every pixel sufficient access to global and neighbor information; an explicit message-passing layer would mostly duplicate that, at a real compute cost.

---

## 4. Reproducing the paper's headline numbers

```bash
# Cardiac
python scripts/train.py --config configs/cardiac.yaml
python scripts/evaluate.py --config configs/cardiac.yaml \
    --checkpoint checkpoints/cardiac/best.pt

# Brain
python scripts/train.py --config configs/brain.yaml
python scripts/evaluate.py --config configs/brain.yaml \
    --checkpoint checkpoints/brain/best.pt
```

The configs match the paper's hyperparameters: Adam, `lr=1e-3` with 0.9× decay every 25 epochs, 200 epochs, batch size 2, `t_max=10`, `γ=0.95`. For the improved version compare against:

```bash
python scripts/train.py --config configs/cardiac_optimized.yaml
```

which switches the reward to `boundary_aware`, enables GAE + advantage normalization, uses cosine LR decay, and bumps the entropy coefficient — all of the section-3 improvements at once.

---

## 5. Citation

If you use this code, please cite the original paper:

```bibtex
@article{liu2025pixeldrl,
  title   = {Pixel level deep reinforcement learning for accurate and robust medical image segmentation},
  author  = {Liu, Yunxin and Yuan, Di and Xu, Zhenghua and Zhan, Yuefu and Zhang, Hongwei and Lu, Jun and Lukasiewicz, Thomas},
  journal = {Scientific Reports},
  volume  = {15},
  number  = {1},
  pages   = {8213},
  year    = {2025},
  doi     = {10.1038/s41598-025-92117-2}
}
```
