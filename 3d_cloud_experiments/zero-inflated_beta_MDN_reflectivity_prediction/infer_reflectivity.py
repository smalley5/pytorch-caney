"""Dedicated inference entry point for the reflectivity experiment."""

import sys

from ptc_cli_reflectivity import main


if __name__ == "__main__":
    main(["--mode", "infer", *sys.argv[1:]])
