"""Shared test setup: the pipeline modules live in pipeline/ and read SPACEDIFF_DATA at import,
so point it at a throwaway folder before anything imports them."""

import os
import sys
import tempfile
from pathlib import Path

os.environ["SPACEDIFF_DATA"] = tempfile.mkdtemp(prefix="spacediff_test_")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
