import sys

from media import PipelineError
from run_eval import main

if __name__ == "__main__":
    try:
        main(default_methods=("baseline",))
    except PipelineError as e:
        sys.exit(f"ERROR: {e}")
