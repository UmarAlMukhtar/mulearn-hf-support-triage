# Support message triage deployment

## Purpose and task

Complete μLearn Production (#cl-ai-hfdeploy, 200 Karma offered): generate a dataset, train an original model, build a Gradio interface, and publish both a public Hugging Face Space and GitHub repository. Submit once in #ai after checking public inference. The task was pending and the user's exact Discord hashtag search returned no results on 2026-12-14. Hugging Face is signed in as UmarAlMukhtar1; GitHub CLI is UmarAlMukhtar.

## Design

A small English support-message classifier suggests bug report, feature request, usage question, or praise. A multinomial Naive Bayes model trains on an original, labeled synthetic corpus using only Python's standard library. Separate authored training and test messages avoid exact text overlap. Scores are uncalibrated model scores; reject empty, oversized, or entirely unseen input. This is an educational demo, never an automatic support router. Report the full held-out predictions and confusion matrix, including failures. No local package, dataset, or model downloads.

The interface uses a concise title, labeled multiline input, Classify button, four scores and a short interpretation. Examples demonstrate intended use. A visible limitations note states synthetic data, English-only bag-of-words behavior, no calibrated confidence, and AI assistance. Use readable native fonts and responsive Gradio rows; no external assets or custom animation.

## Ownership and sequence

1. Data worker owns data/messages.json and DATA.md: original split-tagged messages, balanced labels, no personal data or external corpus. Produce dataset independently of model results; never revise it to improve held-out metrics.
2. Model worker owns model.py, train.py and tests/test_model.py. Tests first cover genuine training behavior, score normalization, JSON round trip and invalid inputs. Verifier runs the red tests before implementation, then runs all tests and training. Model interface: train(rows) -> dictionary artifact; predict(artifact, text) -> label/score dictionary. Train uses only rows marked train. Paths resolve from each script's directory.
3. UI worker owns app.py, requirements.txt, README.md, LICENSE and .gitignore. app.py loads artifacts/model.json and calls model.predict; no training on server startup. README contains Hugging Face Gradio metadata, reproduction, data and limitations. Pin a verified published Gradio version for remote build; local training needs no dependencies.
4. Verifier owns generated artifacts/model.json, artifacts/metrics.json and artifacts/predictions.json plus its verification report. Run stdlib unittest, train, independently replay predictions, check split integrity, inspect app syntax and artifact size. Root reviews combined files before publishing.
5. Root publishes with the user's Git identity, verifies GitHub attribution and anonymous public links, uploads the same reviewed sources to a free Hugging Face Space, checks hosted valid and invalid inference in the browser, then submits the exact links with factual AI disclosure once in #ai. Never publish a failed demo. Update local project notes and capture receipt.

## Review focus

No training/test overlap or test-fitted vocabulary. Reject whitespace, all-unknown text and more than 2000 characters. Probabilities must be finite and sum to one; label scores must agree after JSON serialization. Report synthetic holdout limits and no real-world validity claim. Do not download locally or accidentally include unrelated files or credentials.

## Hosting adjustment

Ruling: use genuine tensor scoring on the free ZeroGPU runtime, retaining the same trained Naive Bayes counts and standard-library reference. The new-Space form disabled CPU Basic, and its settings rejected a free CPU downgrade without PRO. No subscription or paid hardware is authorized. This tiny model does not need GPU acceleration; the tensor adapter meets the available hosting runtime and incurs queue/quota limits. Verify tensor scores against every reference holdout score on an existing local CPU-only PyTorch environment, then verify actual hosted GPU inference before submission. No local installation is permitted.
