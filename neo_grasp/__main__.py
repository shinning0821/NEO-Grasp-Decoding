"""Print aggregate metrics to stdout. No automatic downloads or file exports."""
import argparse
import csv
from pathlib import Path
import sys

from .experiment import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Synthetic CPU example")
    real = commands.add_parser("run", help="Use local BDF recordings")
    real.add_argument("--data", type=Path, required=True)
    real.add_argument("--pairs", nargs="+", type=int, default=[0, 5],
                      help="Target calibration budgets. Full calibration is always included.")
    real.add_argument("--checkpoint", type=Path, help="Local Universal Brain checkpoint directory")
    real.add_argument("--contacts", type=Path, help="MNI152 contact table for the encoder")
    real.add_argument("--device", default="cpu", help="Torch device for the optional encoder")
    real.add_argument("--flatten", action="store_true", help="Add logistic probes on all tokens")
    args = parser.parse_args()

    if args.command == "demo":
        from .demo import demo

        print("Synthetic inputs only. Metrics are software checks.", file=sys.stderr)
        subjects = demo()
        results = run(subjects, [0, 5], probes=False)
    else:
        from .features import Encoder
        from .io import coordinates, load_subjects

        if any(k < 0 for k in args.pairs):
            parser.error("--pairs expects nonnegative integers")
        if bool(args.checkpoint) != bool(args.contacts) or (args.flatten and not args.checkpoint):
            parser.error("Supply --checkpoint and --contacts together for encoder runs")
        subjects = load_subjects(args.data, args.pairs)
        positions = coordinates(args.contacts, subjects) if args.contacts else None
        encoder = Encoder(args.checkpoint, args.device) if args.checkpoint else None
        results = run(subjects, args.pairs, encoder=encoder, positions=positions,
                      flatten=args.flatten)

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["model", "training", "evaluation", "participants", "auc", "bacc"])
    for label, (auc, bacc) in sorted(results.items()):
        writer.writerow([*label, len(subjects), f"{auc:.8f}", f"{bacc:.8f}"])


if __name__ == "__main__":
    main()
