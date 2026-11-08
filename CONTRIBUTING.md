# Contributing to `numdiff-kit`

Thank you for your interest in `numdiff-kit`.

## Current Maintenance Policy

`numdiff-kit` is currently maintained in a small, focused scope. Before opening a large pull request, please open an issue on `https://github.com/a2o-labs/numdiff-kit/issues` describing the bug or proposed change.

## Development & Testing

1. Install in editable mode with test dependencies:

   ```bash
   pip install -e ".[dev]"
   ```

2. Run the unit and counterexample test suite:

   ```bash
   pytest -v
   ```

## Design Rules for Contributions

- **No hardcoded numerical thresholds**: Thresholds belong to the caller (`--max-abs-threshold`, `--max-ulp-threshold`, `--max-argmax-flips`), never inside library defaults.
- **Strict fingerprint allowlist**: Any addition to `fingerprint.py` must update `ALLOWED_SCHEMA` and pass counterexample tests verifying that hostnames, IPs, user paths, emails, and device UUIDs cannot leak.
- **License**: All contributions are licensed under the Apache License, Version 2.0 (`LICENSE`).
