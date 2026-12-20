#!/usr/bin/env python3
"""
Smart auto-setup: analyse a scan and propose the best parameters (with reasons).

  python tools/auto_setup.py data/scans/cup01_...            # show proposals
  python tools/auto_setup.py data/scans/cup01_... --apply    # write them to config.yaml
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scanner.autotune import apply, auto_setup      # noqa: E402
from scanner.config import load_config              # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    print("Analysing ...")
    res = auto_setup(cfg, a.session)
    print("\nPROPOSALS")
    for p in res["proposals"]:
        mark = "*" if p["changed"] else " "
        print(f" {mark} {p['key']:46s} {str(p['current']):>22s} -> {str(p['proposed']):22s} "
              f"conf {p['confidence']:.2f}  {p['reason']}")
    for a_ in res["advice"]:
        print(f"  ADVICE: {a_}")
    d = res["diagnostics"]
    print(f"\n  analysed in {d['total_s']} s (parameter search {d['search_s']} s)")
    if a.apply:
        n = apply(cfg["_config_path"], res["proposals"])
        print(f"  applied {n} settings to config.yaml")


if __name__ == "__main__":
    main()
