# NEMO-YOLO: Network Enhanced with Multi-adaptive Operations for Marine Fish Detection

⚠️ **This repository is only partially available as the paper is currently under review! Full release of the model, as well as the weights, will be provided after the paper is published.**

PyTorch code implementation for NEMO attention module:
⚠️ The ACR and ADR block will be released after the paper is published, so stay tuned!

```python
class NEMO(nn.Module):
    def __init__(self, c1, c2, ratio=32):
        super(NEMO, self).__init__()
        self.ratio = ratio
        self.ACR = ACR(c1, c2, self.ratio)
        self.ADR = ADR(c1, c2, self.ratio)
        self.reconstruct = nn.Sequential(
                nn.Conv2d(c1, c1 // self.ratio, kernel_size=1),
                nn.Conv2d(c1 // self.ratio, c1 // self.ratio, kernel_size=3, padding=1),
                nn.LeakyReLU(),
                nn.BatchNorm2d(c1 // ratio),
                nn.Conv2d(c1 // self.ratio, c1, kernel_size=1),
                nn.LeakyReLU(),
                nn.BatchNorm2d(c1),
                nn.Dropout(0.4),
            )
    def forward(self, x):
        a = x
        x = self.reconstruct(x)
        x = x + a
        x = self.ACR(x)
        x += a
        a2 = x
        x = self.reconstruct(x)
        x += a2
        out = self.ADR(x)
        out += a2
        return out
```

## NEMO Ablation Study on DeepFish Dataset

### Attention Weights Activation

| **Settings** | **Parameters (M)** | **GFLOPs** | **mAP0.50 (%)** | **mAP0.50:0.95 (%)** |
|---|---|---|---|---|
| Softmax | 1.391 | 8.3 | 96.3 | 59.0 |
| Temperature (k = γ) | 1.391 | 8.3 | 96.2 | 58.9 |
| **Softmax (k = 0.1)** | **1.391** | **8.3** | **97.0** | **61.1** |

### Value of Channel Reduction `r` inside the Bottleneck of both ACR and ADR

| **Settings** | **Parameters (M)** | **GFLOPs** | **mAP0.50 (%)** | **mAP0.50:0.95 (%)** |
|---|---|---|---|---|
| r = 2 | 1.457 | 8.4 | 96.9 | 60.0 |
| r = 4 | 1.416 | 8.4 | 96.1 | 59.9 |
| r = 8 | 1.401 | 8.3 | 96.1 | 60.2 |
| r = 16 | 1.394 | 8.3 | 96.5 | 60.0 |
| **r = 32** | **1.391** | **8.3** | **97.0** | **61.1** |
| r = 64 | 1.389 | 8.3 | 96.6 | 60.4 |

### Normalization

| **Settings** | **Parameters (M)** | **GFLOPs** | **mAP0.50 (%)** | **mAP0.50:0.95 (%)** |
|---|---|---|---|---|
| Layer Norm | 1.390 | 8.3 | 96.3 | 59.7 |
| **Dynamic Tanh** | **1.391** | **8.3** | **97.0** | **61.1** |

### Placement

| **Settings** | **Parameters (M)** | **GFLOPs** | **mAP0.50 (%)** | **mAP0.50:0.95 (%)** |
|---|---|---|---|---|
| After SPPF | 1.391 | 8.3 | 96.4 | 60.5 |
| **Before SPPF** | **1.391** | **8.3** | **97.0** | **61.1** |

### ACR and ADR Module Structures

| **Settings** | **Parameters (M)** | **GFLOPs** | **mAP0.50 (%)** | **mAP0.50:0.95 (%)** |
|---|---|---|---|---|
| Parallel (Sum) | 1.391 | 8.3 | 95.6 | 58.4 |
| Parallel (Concat) | 1.391 | 8.3 | 96.4 | 59.0 |
| **Sequential** | **1.391** | **8.3** | **97.0** | **61.1** |

### Module Component

| **Settings** | **Parameters (M)** | **GFLOPs** | **mAP0.50 (%)** | **mAP0.50:0.95 (%)** |
|---|---|---|---|---|
| ACR only | 1.385 | 8.3 | 96.7 | 60.1 |
| ADR only | 1.385 | 8.3 | 96.1 | 59.7 |
| Reconstruct only | 1.386 | 8.3 | 96.4 | 60.3 |
| ACR & ADR | 1.390 | 8.3 | 96.6 | 60.7 |
| **ACR & ADR & Reconstruct (Ours)** | **1.391** | **8.3** | **97.0** | **61.1** |

> **Note:** The channel reduction mentioned above is the `Bottleneck_(c/r)` within the ACR and ADR block.
