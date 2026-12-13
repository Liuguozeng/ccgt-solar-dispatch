"""Reproduce the manuscript tables and, optionally, all twelve data figures."""

import argparse
from pathlib import Path

from ccgt_dispatch.tables import export_tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tables-only", action="store_true", help="export the twelve summary tables (default)")
    mode.add_argument("--render-figures", action="store_true", help="also render the twelve data figures")
    args = parser.parse_args()

    tables = export_tables(args.data_dir, args.out_dir)
    print(f"Wrote {len(tables)} tables to {args.out_dir / 'tables'}")
    if args.render_figures:
        import matplotlib

        matplotlib.use("Agg")
        from ccgt_dispatch.figures import render_all

        directory = args.out_dir / "figures"
        paths = render_all(args.data_dir, directory)
        print(f"Wrote {len({p.stem for p in paths})} figures ({len(paths)} files) to {directory}")


if __name__ == "__main__":
    main()
