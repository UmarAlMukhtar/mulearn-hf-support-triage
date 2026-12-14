# Local verification

Run on 2026-12-14 with Python 3.14 and the standard library. The four tests passed using `python3 -B -m unittest discover -s tests -v`. `python3 -B train.py` produced 20 correct predictions out of 32 (62.5% accuracy), with macro F1 of 0.6262. The model missed 12 cases and abstained on none of the test messages.

An independent calculation rebuilt token counts and the 493-word vocabulary from the 96 training rows. It reproduced all 32 test predictions and their scores within floating-point tolerance, along with the confusion matrix and reported metrics. Each class has 24 training and 8 test examples. All 128 IDs and normalized messages are unique across the corpus. A second training run reproduced all three artifact files byte for byte.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `data/messages.json` | 17,838 | `900c73fb3b647da4cc643a0e8f573f53beff03ef4637f31998e4a5bcec435e90` |
| `artifacts/model.json` | 19,419 | `df6ec0f84550102c50ddb059ae258f74443c1434acc6f17018694408b216746f` |
| `artifacts/metrics.json` | 1,192 | `0a6db5da81466f2ac77b4b59ea3d0660db503d52cb8e0a921d6b79b2ac6833c6` |
| `artifacts/predictions.json` | 12,229 | `f7eb36785196891612f341e3f608405de7c653596a88bd29d3bea0c281a6e7da` |

All Python files compiled. The app maps the four model categories to readable labels, sends invalid input feedback through a separate view, and loads the saved model at startup. The app was checked statically in this run because Gradio was unavailable locally. Hosted inference requires its own check. These results apply to the synthetic holdout and do not establish accuracy on real support messages.

## Tensor inference

All six tests passed in an existing Python environment with PyTorch 2.9.1+cpu. CPU inference with 64-bit tensors reproduced every held-out classification and all 128 saved scores, with a maximum absolute difference of `3.56e-15`. Empty, non-text, oversized, and entirely unknown inputs produced the same validation messages as the standard library model. Training still ran with the standard library and reproduced the four hashes above. Hosted CUDA execution was outside this local check.
