---
title: Support Message Triage
emoji: 📬
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
license: mit
short_description: Classify fictional English support messages.
---

# Support message triage

This μLearn Production project trains a multinomial Naive Bayes model to suggest one of four categories for a short English support message: bug report, feature request, usage question, or praise. The Gradio interface shows a suggestion and the relative scores for all four categories. Enter a fictional message or choose an example, then select **Classify**.

[Open the Hugging Face Space](https://huggingface.co/spaces/UmarAlMukhtar1/support-message-triage) or [view the source on GitHub](https://github.com/UmarAlMukhtar/mulearn-hf-support-triage).

## How it works

The model learns token frequencies from 96 synthetic training messages. Evaluation uses 32 separate, authored test messages. See [dataset provenance](DATA.md), [evaluation metrics and confusion matrix](artifacts/metrics.json), and [individual test predictions](artifacts/predictions.json). The model correctly classified 20 of 32 messages (62.5% accuracy), with a macro F1 of 0.626 and 12 misclassifications. This small synthetic test does not establish performance on real support messages.

The app loads the [saved model](artifacts/model.json) at startup. Empty messages, messages longer than 2,000 characters, and messages without any known words receive a validation message.

## Reproduce

Run training and unit tests with Python's standard library.

```sh
python3 train.py
python3 -m unittest discover -s tests -v
```

To run the optional interface locally in a Python environment with Gradio available:

```sh
python3 app.py
```

The dependency version for the interface is pinned in [requirements.txt](requirements.txt). The same app is designed for [Hugging Face Spaces](https://huggingface.co/docs/hub/spaces-sdks-gradio).

## Limitations

Scores are uncalibrated. The model treats text as a bag of words and may miss context, sarcasm, unfamiliar vocabulary, and messages with mixed intents. Results on real support messages are unknown. Use fictional English examples and review the suggestions manually. The dataset, code, and documentation were created with Codex assistance.

See [Gradio documentation](https://www.gradio.app/docs) for the interface framework.
