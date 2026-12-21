"""The SDK package lives in ``sdk/src`` (not installed in the backend environment): put it on the path for these tests."""

import sys
from pathlib import Path

SDK_SRC = Path(__file__).resolve().parents[3] / "sdk" / "src"
if str(SDK_SRC) not in sys.path:
    sys.path.insert(0, str(SDK_SRC))
