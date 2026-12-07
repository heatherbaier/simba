"""Deprecated wrapper kept for old run scripts.

Runs SIMBA on every test instance of a trained model. Equivalent to:

    python -m simba.cli.main explain --model MODEL --ckpt-dir CKPT_DIR \
        --data-root DATA_ROOT --prefix PREFIX

which processes the test split in one process (the model is loaded once),
resumes if interrupted, and writes results to CKPT_DIR/simba/.
"""
import argparse

from simba.cli.main import app


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--prefix", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--data-root", default="./data")
    args, rest = p.parse_known_args()
    app(["explain", "--model", args.model, "--ckpt-dir", args.ckpt_dir,
         "--data-root", args.data_root, "--prefix", args.prefix, *rest])


if __name__ == "__main__":
    main()
