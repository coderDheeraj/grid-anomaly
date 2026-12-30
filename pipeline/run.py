"""python -m pipeline.run all

Steps are separate on purpose: ingest and transform can be re-run without
refitting, and the dashboard only needs the tables to exist.
"""

import argparse

from . import checks, config, evaluate, ingest, model, transform


def main():
    p = argparse.ArgumentParser(description="GB demand anomaly pipeline")
    p.add_argument("step", choices=["all", "ingest", "transform", "score", "evaluate", "checks"], nargs="?", default="all")
    args = p.parse_args()

    if args.step in ("all", "ingest"):
        ingest.ingest()
    if args.step in ("all", "transform"):
        transform.transform()
    if args.step in ("all", "score"):
        model.score_all()
    if args.step in ("all", "evaluate"):
        evaluate.evaluate()
    if args.step in ("all", "checks"):
        dq = checks.run_checks()
        fails = (dq["status"] == "fail").sum()
        if fails:
            raise SystemExit(f"{fails} data quality checks failed")

    if args.step == "all":
        print(f"\ndone. db: {config.DB_PATH}")


if __name__ == "__main__":
    main()
