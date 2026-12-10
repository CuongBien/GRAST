"""Run the installed grast demo command, retaining its live logs and arguments."""

import sys

from llm_scratch.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["demo", *sys.argv[1:]]))
