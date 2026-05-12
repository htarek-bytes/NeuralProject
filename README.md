# NeuralProject — MLP Hyperparameter Study on Fashion-MNIST

> Systematic study of how architectural and training decisions affect learning dynamics — not just final accuracy.

---

## What this is

A from-scratch MLP trained on Fashion-MNIST, used as a controlled testbed to understand **why** certain configurations behave the way they do. Every experiment isolates one variable against a fixed baseline, so the results are comparable.

The goal wasn't to maximize accuracy. It was to build intuition about the signal — how it degrades, stabilizes, or overfits depending on each choice.

---

## Architecture — Baseline

```
Input (784) → FC(64) → ReLU → FC(64) → ReLU → FC(10) → raw logits
```

| Layer | Shape | Parameters |
|-------|-------|-----------|
| fc1 | 784 → 64 | 50,240 |
| fc2 | 64 → 64 | 4,160 |
| fc3 | 64 → 10 | 650 |
| **Total** | | **55,050** |

55K parameters for 60K training images — enough capacity to generalize, not enough to memorize.

Loss: `CrossEntropyLoss` (raw logits → log-softmax internally)  
Optimizer: SGD, `lr=0.05`, `batch=64`, 20 epochs

---

## Experiments — What I changed and what I learned

### Normalization (Exp 1)
**Change:** removed input normalization  
**Result:** 88.5% → 67% — and the loss curve oscillates instead of converging

The model doesn't just perform worse. It *behaves* differently — jagged loss, no clean descent. This told me normalization isn't just a performance trick, it's a stability condition. The gradient landscape changes shape entirely when input magnitudes are uncontrolled.

---

### Depth (Exp 2) — single hidden layer H1=70
**Change:** removed one hidden layer, increased H1 to match parameter count (~55,660)  
**Result:** 88.5% → 87.5%

Only 1 point drop despite losing a full layer. The second layer adds *representation depth*, but Fashion-MNIST is simple enough that one layer captures most of the signal. The diverging train/test loss after epoch 10 suggests the single-layer model starts to overfit slightly sooner — less structure to regularize representations.

---

### Learning Rate (Exp 3 & 4)
| LR | Test Acc | Behavior |
|----|----------|----------|
| 0.05 (baseline) | 88.5% | Stable convergence |
| 0.1 | 86.9% | Fast start, slight instability, train/test gap widens |
| 0.01 | 81.0% | Still climbing at epoch 20 — not converged, not bad |

The update rule `w_{t+1} = w_t - η∇L(w_t)` makes this concrete: LR=0.01 takes steps 5× smaller than baseline. It's not a bad setting — it just needs more time. LR=0.1 overshoots slightly on each step, which shows up as a persistent train/test gap rather than clean convergence.

---

### Loss Function (Exp 5 & 6)
**Hinge (MultiMarginLoss):** 87% — nearly identical to baseline. Once the margin between correct/incorrect class scores exceeds 1, the gradient goes to zero. The model stops pushing further, which is enough for this task.

**MSE:** 44% — the loss curve looks clean but accuracy is chaotic. This is the clearest example in the study of a metric lying. MSE minimizes euclidean distance between output vectors and one-hot targets. A prediction of 0.4 for the right class vs 0.45 for the wrong class produces a small MSE gradient — but it's a classification error. Cross-entropy is sensitive to exactly this kind of mistake; MSE isn't.

---

### Architecture Shape (Exp 7 & 8) — same total parameters, different order
| Config | H1 | H2 | Test Acc |
|--------|----|----|----------|
| Inverse funnel | 48 | 300 | 86.0% |
| Forward funnel | 300 | 48 | 86.5% |
| Baseline | 64 | 64 | 88.5% |

Both use ~55,400 parameters (within 1% of baseline). The difference is architectural, not capacity-based.

784 → 48 compresses immediately — the second layer of 300 neurons reconstructs from an already-lossy representation. 784 → 300 extracts richly first, then compresses to the 48 most discriminative features. The "extract
