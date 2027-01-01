# Contributing

Thanks for your interest in improving this project.

## Before you start

- Read the [README](README.md) for what the project does and how to build
  and run it locally.
- For anything larger than a small fix, open an issue first so the
  approach can be agreed before you spend time on it.

The test split is the benchmark: `data/test.jsonl` is fixed, and CI
replays it to check the row count and the ceiling score. Open an issue
before proposing any change to it.

## Pull requests

- Keep the change focused — one concern per pull request.
- Follow the existing style and structure of the files you touch.
- Update documentation when behaviour changes.
- Make sure the project's checks pass. CI runs on every push to `main`
  and on every pull request.
- Describe what changed and why in the pull request description.

## Reporting bugs and requesting features

Use the issue templates under
[`.github/ISSUE_TEMPLATE/`](.github/ISSUE_TEMPLATE/) — they ask for the
details that make a report reproducible.
