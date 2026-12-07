#!/usr/bin/env python3
"""Source-checkout wrapper; installed entry point is ai_extract.tools.residual_gate_eval."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_extract.tools.residual_gate_eval import main

if __name__ == "__main__":
    main()
