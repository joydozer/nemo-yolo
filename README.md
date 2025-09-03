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
