"""Download a W&B artifact (for example a checkpoint bundle) into a local directory.

    pip install -e '.[wandb]'
    python scripts/download_wandb_artifact.py --entity ENTITY --project PROJECT --artifact NAME:VERSION --out DIR

Authenticate beforehand with ``wandb login`` or the WANDB_API_KEY environment variable. Nothing is
uploaded and no defaults point at any particular account.
"""
from __future__ import annotations

import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entity", required=True)
    p.add_argument("--project", required=True)
    p.add_argument("--artifact", required=True, help="artifact name with alias or version, e.g. bundle-v16:latest")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import wandb

    path = wandb.Api().artifact(f"{args.entity}/{args.project}/{args.artifact}").download(root=args.out)
    print(path)


if __name__ == "__main__":
    main()
