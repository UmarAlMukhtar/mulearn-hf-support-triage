---
title: Support Message Triage
emoji: 📬
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
license: mit
short_description: Classify fictional English support messages.
---

# Support message triage

This μLearn Production project trains a multinomial Naive Bayes model to suggest one of four categories for a short English support message: bug report, feature request, usage question, or praise. The Gradio interface shows a suggestion and the relative scores for all four categories. Enter a fictional message or choose an example, then select **Classify**.

[Open the Hugging Face Space](https://huggingface.co/spaces/UmarAlMukhtar1/support-message-triage) or [view the source on GitHub](https://github.com/UmarAlMukhtar/mulearn-hf-support-triage).

## How it works

The model learns token frequencies from 96 synthetic training messages. Evaluation uses 32 separate, authored test messages. See [dataset provenance](DATA.md), [evaluation metrics and confusion matrix](artifacts/metrics.json), and [individual test predictions](artifacts/predictions.json). The model correctly classified 20 of 32 messages (62.5% accuracy), with a macro F1 of 0.626 and 12 misclassifications. This small synthetic test does not establish performance on real support messages.

The app loads the [saved model](artifacts/model.json) at startup and evaluates its scores with PyTorch. The classifier is small enough to run on a CPU. This Space uses Hugging Face ZeroGPU, so hosted inference can involve a queue or usage quota. Empty messages, messages longer than 2,000 characters, and messages without any known words receive a validation message.

## Reproduce

Run training and unit tests with Python's standard library.

```sh
python3 train.py
python3 -m unittest discover -s tests -v
```

To run the optional interface locally, use a Python environment with the packages listed in [requirements.txt](requirements.txt) available. Select the CPU for local inference:

```sh
TRIAGE_DEVICE=cpu python3 app.py
```

Gradio and PyTorch versions are pinned for reproducibility. See the [Hugging Face ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu) for hosted runtime details.

## Limitations

Scores are uncalibrated. The model treats text as a bag of words and may miss context, sarcasm, unfamiliar vocabulary, and messages with mixed intents. Results on real support messages are unknown. Use fictional English examples and review the suggestions manually. The dataset, code, and documentation were created with Codex assistance.

See [Gradio documentation](https://www.gradio.app/docs) for the interface framework.
