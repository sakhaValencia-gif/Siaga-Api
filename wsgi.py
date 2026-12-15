"""Vercel entrypoint for the SIAGA-API Flask dashboard."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "deployment"))

from deployment.app import app
