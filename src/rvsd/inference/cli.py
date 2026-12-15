"""``rvsd-score``: calibrated LLR and spoof/bona fide decision for audio files."""
from __future__ import annotations

import argparse
import json

from .ensemble import SYSTEMS, Ensemble


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rvsd-score", description=__doc__)
    p.add_argument("--bundle", required=True, help="directory with the checkpoints (and optionally calibrator/lock JSON)")
    p.add_argument("--system", required=True, choices=SYSTEMS)
    p.add_argument("--config", default=None, help="override the ensemble YAML (default: <bundle>/<system>_ensemble.yaml, then the packaged rvsd/configs)")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"),
                   help="auto = cuda if available, else cpu; mps is opt-in and fails for SLS-AASIST members")
    p.add_argument("--no-verify", action="store_true", help="skip SHA-256 verification of the bundle (not for reported numbers)")
    p.add_argument("--json", action="store_true", help="print one JSON document with member scores")
    p.add_argument("audio", nargs="+", help="audio files readable by libsndfile (FLAC, WAV, OGG, ...)")
    args = p.parse_args(argv)

    ens = Ensemble.from_bundle(args.bundle, args.system, device=args.device, config=args.config, verify=not args.no_verify)
    results = ens.score_files(args.audio)
    if args.json:
        print(json.dumps({"system": args.system, "threshold": ens.threshold, "results": [r.to_dict() for r in results]}, indent=2))
        return 0
    print(f"# system={args.system} threshold={ens.threshold:.4f} (llr >= threshold -> spoof)")
    for r in results:
        print(f"{r.path}\tllr={r.llr:+.4f}\t{r.decision}\twindows={r.n_windows}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
