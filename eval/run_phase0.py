"""Phase 0 entry point: the ffmpeg + gifsicle baseline only. Same flags as eval/run_eval.py.

  python eval/run_phase0.py [--manifest samples/clips.json] [--out results] [--caps 1.0 1.5 1.9]
"""
import sys

from media import PipelineError
from run_eval import main

if __name__ == "__main__":
    try:
        main(default_methods=("baseline",))
    except PipelineError as e:
        sys.exit(f"ERROR: {e}")
