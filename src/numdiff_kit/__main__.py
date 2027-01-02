# Copyright 2026 The numdiff-kit Authors
# SPDX-License-Identifier: MIT

"""Module entrypoint for `python -m numdiff_kit`."""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
