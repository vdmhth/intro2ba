"""Assemble upload-ready folders for two Hugging Face Docker Spaces (API and dashboard).

    python -m scripts.prepare_hf_space
    hf auth login
    hf upload <user>/fraud-scoring-api build/hf-api . --repo-type=space
    hf upload <user>/fraud-review-dashboard build/hf-dashboard . --repo-type=space

Then, in the dashboard Space settings, add the variable API_URL=https://<user>-fraud-scoring-api.hf.space
and the secret ADMIN_TOKEN (the same value as the API Space secret ADMIN_TOKEN).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

IGNORE_PATTERNS = shutil.ignore_patterns("__pycache__", "*.pyc", ".gitkeep", "*.tmp")

SPACES = {
    "hf-api": {
        "title": "Fraud Scoring API",
        "emoji": "🛡️",
        "dockerfile": "Dockerfile",
        "files": [
            "src/fraud/features/transactions.py",
            "src/fraud/features/online.py",
            "src/fraud/models/catboost.py",
            "models/model.joblib",
            "models/model.json",
            "models/serving.json",
            "models/recipient_history.npz",
        ],
        "folders": ["app/api"],
        "description": (
            "Real-time scoring API for TRANSFER and CASH_OUT payments. Open `/docs` for the "
            "interactive API documentation."
        ),
    },
    "hf-dashboard": {
        "title": "Fraud Review Dashboard",
        "emoji": "🔎",
        "dockerfile": "deploy/dashboard.Dockerfile",
        "files": [
            "tests/golden/golden_stream.parquet",
        ],
        "folders": ["app/dashboard", "reports/monitoring"],
        "description": "Analyst review queue, live scoring and monitoring dashboard for the fraud scoring API.",
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("build"))
    args = parser.parse_args()
    for name, spec in SPACES.items():
        target = args.output / name
        if target.exists():
            shutil.rmtree(target)
        for file in spec.get("files", []):
            destination = target / file
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, destination)
        for folder in spec.get("folders", []):
            shutil.copytree(folder, target / folder, ignore=IGNORE_PATTERNS, dirs_exist_ok=True)
        shutil.copy2(spec["dockerfile"], target / "Dockerfile")
        (target / "README.md").write_text(
            "---\n"
            f"title: {spec['title']}\n"
            f"emoji: {spec['emoji']}\n"
            "colorFrom: indigo\n"
            "colorTo: red\n"
            "sdk: docker\n"
            "app_port: 7860\n"
            "pinned: false\n"
            "---\n\n"
            f"# {spec['title']}\n\n{spec['description']}\n\n"
            "Built from the course project repository (Business Analytics, e-commerce payment fraud).\n",
            encoding="utf-8",
        )
        size = sum(path.stat().st_size for path in target.rglob("*") if path.is_file()) / 1e6
        print(f"{target}: {size:.1f} MB")


if __name__ == "__main__":
    main()
