"""steer-report — emit an HTML/markdown report card for a steering vector.

Primary path is CPU-only and reads *existing* sweep CSVs (produced by the
GPU/Modal harness in ``experiments/modal_app.py``): load the vector for its
provenance + per-layer norms, parse the dose-response and layer-sweep CSVs,
analyse them, and render the four-part card as markdown + self-contained HTML.

Only the CSV → report path is needed for a report; it requires
``steerbench[report]`` (matplotlib). Passing a vector to summarise additionally
needs ``steerbench[vectors]`` (torch + gguf). The heavy model/Modal work lives
behind ``steerbench[gpu]`` and is reached only via ``--run`` (which shells out
to ``modal``; core never imports the harness).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import report

_DEFAULT_DOSE_CSV = Path("artifacts/dose_response.csv")
_DEFAULT_LAYER_CSV = Path("artifacts/layer_sweep.csv")


def _summarise_vector(path: Path) -> tuple[str | None, str | None]:
    """Load a steering vector, print provenance + per-layer L2 norms, and return
    its ``(model_id, repeng_version)`` so they can be stamped on the card.

    Imported lazily so the CSV → report path works without torch/gguf.
    """
    from .vectors import load_vector

    vec = load_vector(path)
    print(f"[steerbench] vector: {path}")
    if vec.model_id:
        print(f"  source model : {vec.model_id}")
    if vec.concept:
        print(f"  concept      : {vec.concept}")
    norms = vec.layer_norms()
    print(f"  layers       : {len(norms)} ({min(norms)}..{max(norms)})")
    for layer in sorted(norms):
        print(f"    L{layer:<3d} ‖dir‖ = {norms[layer]:.4f}")
    return vec.model_id, vec.repeng_version


def _ensure_side_csv(side_csv: Path | None, out_dir: Path) -> Path:
    """Return a side-effects CSV, synthesising a header-only stub if absent.

    The M0 sweep does not yet emit a side-effects benchmark file; ``build_report``
    requires one, so we write an empty (header-only) CSV that renders as an empty
    "Side effects" table rather than failing.
    """
    if side_csv is not None and side_csv.exists():
        return side_csv
    out_dir.mkdir(parents=True, exist_ok=True)
    stub = out_dir / "side_effects.csv"
    stub.write_text("benchmark,unsteered_acc,steered_acc\n", encoding="utf-8")
    return stub


def _run_modal(function: str, extra: list[str]) -> int:
    """Shell out to the Modal harness (``steerbench[gpu]``). Core never imports it."""
    app = Path("experiments/modal_app.py")
    if not app.exists():
        print(f"[steerbench] {app} not found", file=sys.stderr)
        return 1
    cmd = ["modal", "run", f"{app}::{function}", *extra]
    print(f"[steerbench] $ {' '.join(cmd)}")
    return subprocess.call(cmd)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="steer-report",
        description="Render a steering-vector report card from existing sweep CSVs.",
    )
    parser.add_argument(
        "vector",
        nargs="?",
        type=Path,
        help="optional path to a steering vector (.gguf or .pt) to summarise",
    )
    parser.add_argument("--model", help="HF model id (recorded in output; informational)")
    parser.add_argument(
        "--dose-csv", type=Path, default=_DEFAULT_DOSE_CSV, help="dose-response sweep CSV"
    )
    parser.add_argument(
        "--layer-csv", type=Path, default=_DEFAULT_LAYER_CSV, help="layer-sweep CSV"
    )
    parser.add_argument(
        "--side-csv",
        type=Path,
        default=None,
        help="side-effects CSV (benchmark,unsteered_acc,steered_acc); optional",
    )
    parser.add_argument(
        "--hardware",
        help="GPU/CPU the sweep ran on, stamped on the card (e.g. 'A100-40GB')",
    )
    parser.add_argument(
        "--wall-clock-s",
        type=float,
        help="sweep wall-clock in seconds, stamped on the card",
    )
    parser.add_argument("--out", type=Path, default=Path("report_out"), help="output directory")
    parser.add_argument("--stem", default="report", help="output filename stem")
    parser.add_argument(
        "--run",
        metavar="FUNCTION",
        help="run a Modal harness function (needs steerbench[gpu]) instead of rendering",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the written artifact paths as a single JSON object (suppresses human text)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args, extra = parser.parse_known_args(argv)

    if not args.stem.strip():
        parser.error("output stem must not be empty")

    if args.run:
        return _run_modal(args.run, extra)

    model_id: str | None = args.model
    repeng_version: str | None = None
    if args.vector is not None:
        # The vector's own metadata is authoritative; --model is the fallback
        # for a card rendered from CSVs alone.
        vector_model_id, repeng_version = _summarise_vector(args.vector)
        model_id = vector_model_id or model_id

    for label, csv_path in (("dose-response", args.dose_csv), ("layer-sweep", args.layer_csv)):
        if not csv_path.exists():
            parser.error(f"{label} CSV not found: {csv_path}")

    # An explicitly named side CSV must exist; only an *unspecified* one may
    # fall back to the header-only stub.
    if args.side_csv is not None and not args.side_csv.exists():
        parser.error(f"side-effects CSV not found: {args.side_csv}")

    side_csv = _ensure_side_csv(args.side_csv, args.out)
    provenance = report.Provenance(
        model_id=model_id,
        repeng_version=repeng_version,
        hardware=args.hardware,
        wall_clock_s=args.wall_clock_s,
    )
    outputs = report.build_report(
        dose_csv=args.dose_csv,
        layer_csv=args.layer_csv,
        side_csv=side_csv,
        out_dir=args.out,
        stem=args.stem,
        provenance=provenance,
    )
    stamped = report.summarise_provenance(args.dose_csv, args.layer_csv, base=provenance)
    if args.json:
        payload: dict[str, object] = {kind: str(path) for kind, path in outputs.items()}
        payload["provenance"] = stamped.as_dict()
        print(json.dumps(payload))
    else:
        print("[steerbench] wrote:")
        for kind, path in outputs.items():
            print(f"  {kind:9s} {path}")
        if stamped.below_seed_contract:
            print(
                f"[steerbench] warning: {stamped.n_seeds} seed(s) per point, below the "
                f">= {report.MIN_SEEDS}-seed reproducibility contract",
                file=sys.stderr,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
