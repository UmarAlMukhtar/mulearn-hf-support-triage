# Support message dataset

These 128 fictional English messages were written with Codex assistance for the μLearn model deployment challenge. They contain no real customer messages or personal data. No external dataset was used.

| Label | Meaning | Training | Test |
| --- | --- | ---: | ---: |
| `bug_report` | Reports a malfunction or incorrect behavior | 24 | 8 |
| `feature_request` | Suggests a change or new capability | 24 | 8 |
| `usage_question` | Asks about how an existing product or feature works | 24 | 8 |
| `praise` | Expresses satisfaction with a product or service | 24 | 8 |
| **Total** | | **96** | **32** |

Each row in `data/messages.json` contains a stable `id`, a `split`, one `label`, and the message `text`. The test messages were authored separately from the training messages and frozen before model evaluation. Some messages contain multiple signals. Their labels reflect the main reason the writer would contact support.

This small, balanced sample uses invented app features and one label per message. Real support traffic can have a different mix of intents, vocabulary, languages, and ambiguous requests. Use the test scores to describe performance on this sample.
