"""
Generate perturbed dataset files for all 4 perturbation types × 40 cases.

Reads test_cases/dataset.json, applies each perturbation to every case, and
writes one JSON file per perturbation type to test_cases/perturbed/:

  test_cases/perturbed/paraphrase.json
  test_cases/perturbed/distractor.json
  test_cases/perturbed/typos.json
  test_cases/perturbed/reorder.json

Each output file has the same schema as dataset.json but with `input_text`
replaced by the perturbed version. The originals are preserved in
`original_input_text` for easy comparison.

Usage:
    C:\Python313\python.exe evaluation/generate_perturbed_datasets.py
    C:\Python313\python.exe evaluation/generate_perturbed_datasets.py --perturb paraphrase
    C:\Python313\python.exe evaluation/generate_perturbed_datasets.py --out-dir path/to/dir
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from noise_perturbations import apply_perturbation, PERTURBATION_TYPES  # noqa: E402

DATASET_PATH = PROJECT_ROOT / "test_cases" / "dataset.json"
DEFAULT_OUT_DIR = PROJECT_ROOT / "test_cases" / "perturbed"


def generate(perturbation: str, cases: list, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    perturbed_cases = []
    for case in cases:
        perturbed_text = apply_perturbation(
            perturbation=perturbation,
            input_text=case["input_text"],
            case_id=case["case_id"],
        )
        entry = dict(case)
        entry["original_input_text"] = case["input_text"]
        entry["input_text"] = perturbed_text
        entry["perturbation"] = perturbation
        perturbed_cases.append(entry)

    out_path = out_dir / f"{perturbation}.json"
    payload = {
        "perturbation": perturbation,
        "total_cases": len(perturbed_cases),
        "cases": perturbed_cases,
    }
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  [{perturbation:<12}]  {len(perturbed_cases)} cases  →  {out_path.relative_to(PROJECT_ROOT)}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pre-generate perturbed dataset files for Test 3."
    )
    parser.add_argument(
        "--perturb", choices=PERTURBATION_TYPES, default=None,
        help="Generate only one perturbation type. Omit to generate all four.",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=DEFAULT_OUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUT_DIR.relative_to(PROJECT_ROOT)})",
    )
    args = parser.parse_args()

    with open(DATASET_PATH, encoding="utf-8") as f:
        ds = json.load(f)
    cases = ds["cases"]

    perturbations = [args.perturb] if args.perturb else list(PERTURBATION_TYPES)
    print(f"Generating {len(perturbations)} perturbation type(s) × {len(cases)} cases")
    print(f"Output dir : {args.out_dir.relative_to(PROJECT_ROOT)}")
    print()

    for p in perturbations:
        generate(p, cases, args.out_dir)

    print()
    print(f"Done. Files written to {args.out_dir.relative_to(PROJECT_ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())