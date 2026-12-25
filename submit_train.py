"""Submit one Slurm array task per configured seed. Extra options go to fit.py."""
import argparse
from pathlib import Path
import shlex
import subprocess

from configuration import CONFIG, ROOT, load_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=CONFIG, help="Training YAML file")
    parser.add_argument("--dry-run", action="store_true", help="Print the command without submitting")
    args, extra = parser.parse_known_args(argv)
    if any(opt.split("=")[0] in ("--seed", "--seed-index", "--all-seeds") for opt in extra):
        parser.error("Array tasks select seeds automatically. Set seeds in the YAML file.")
    config = args.config.resolve()
    seeds = load_config(config)["seeds"]
    command = ["sbatch", "--parsable", f"--array=0-{len(seeds) - 1}",
               "train.sbatch", "--config", str(config), *extra]
    if args.dry_run:
        print(shlex.join(command))
    else:
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
