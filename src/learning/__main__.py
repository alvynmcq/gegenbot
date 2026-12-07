"""python -m src.learning {run,status,rollback}

run       weekly champion/challenger training (cron runs it daily under nice; it
          only trains after a new gameweek is finalized)
status    show the champion and the last decisions
rollback  restore the previous champion (or none, so ep_next is used)
"""
import argparse
import json
import logging
import os
from pathlib import Path

from src.learning.store import Store


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state-dir", type=Path, default=Path(os.getenv("STATE_DIR", "data")))
    parser.add_argument("--models-dir", type=Path, default=Path(os.getenv("MODELS_DIR", "models")))
    parser.add_argument("--log", type=Path, default=Path(os.getenv("LEARNING_LOG", "logs/learning.log")))
    commands = parser.add_subparsers(dest="command", required=True)
    run_cmd = commands.add_parser("run")
    run_cmd.add_argument("--force", action="store_true", help="train even if no new gameweek has finished")
    commands.add_parser("status")
    commands.add_parser("rollback")
    args = parser.parse_args()
    store = Store(args.models_dir)

    if args.command == "run":
        from src.learning.loop import run

        result = run(args.state_dir, args.models_dir, args.log, force=args.force)
        print(f"{result['decision']}: {result.get('reason', '')}")
        raise SystemExit(1 if result["decision"] == "failed" else 0)
    if args.command == "rollback":
        print(f"Champion is now: {store.rollback() or 'none (ep_next is used)'}")
        return
    current = store.current()
    print(f"Champion: {current or 'none'}")
    if current:
        meta = json.loads((store.root / current / "meta.json").read_text(encoding="utf-8"))
        print(json.dumps({k: meta.get(k) for k in ("recipe", "role", "trained_through", "holdout_rmse",
                                                   "holdout_rmse_where_ep_next_known", "reason")}, indent=2))
    if args.log.exists():
        print("".join(args.log.read_text(encoding="utf-8").splitlines(keepends=True)[-5:]))


if __name__ == "__main__":
    main()
