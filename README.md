# PyTorch Baselines for Physiological Time Series

Three neural-network architectures for classifying fixed-length, multichannel signals. This repository contains model definitions and an inference example. For data preparation, see the [PainMonit notebooks](https://github.com/MohammadHosenBalaghi/pian-files).

| Architecture | Input | Source |
| --- | --- | --- |
| 1D CNN | `(batch, channels, time)` | [`MODEL_CNN1D`](base_modeles/cnn_model.py) |
| LSTM | `(batch, time, features)` | [`LSTM_model`](base_modeles/lstm_model.py) |
| CNN–LSTM | `(batch, channels, time)` | [`CNNLSTM1D`](base_modeles/cnn_lstm_model.py) |

All models return logits of shape `(batch, classes)`. The CNN–LSTM extracts features with 1D convolutions and passes the resulting feature sequence to an LSTM. The LSTM examples assume batch-first inputs and fixed-length sequences.

## Quick start

Install PyTorch in your Python environment and run this from the repository root:

```python
import torch

from base_modeles.cnn_model import MODEL_CNN1D
from base_modeles.cnn_lstm_model import CNNLSTM1D
from base_modeles.lstm_model import LSTM_model

signals = torch.randn(4, 3, 256)
examples = (
    (MODEL_CNN1D(in_ch=3, n_classes=2), signals),
    (LSTM_model(input_size=3, hidden_size=16, n_classes=2), signals.transpose(1, 2)),
    (CNNLSTM1D(in_ch=3, n_classes=2, lstm_hidden=16), signals),
)
for model, values in examples:
    model.eval()
    with torch.inference_mode():
        logits = model(values)
    assert logits.shape == (4, 2)
```

The inputs above are synthetic. This repository does not include a trained clinical model or report the thesis's evaluation results. When evaluating on real recordings, document the split at the participant level and report preprocessing and labeling choices.
