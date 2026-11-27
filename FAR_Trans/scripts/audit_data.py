#!/usr/bin/env python3
"""Reproduce the Session 1 data audit. No models or ranking metrics are run."""

import argparse
from collections import Counter
import csv
from datetime import date
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def audit(data_dir):
    manifest = json.loads((ROOT / "evidence/source_manifest.json").read_text())
    expected = manifest["files_sha256"]
    hashes = {}
    for name in expected:
        hashes[name] = hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
        if hashes[name] != expected[name]:
            raise ValueError("Input does not match pinned release: " + name)

    def rows(name):
        with (data_dir / name).open(newline="", encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))

    assets = rows("asset_information.csv")
    transactions = rows("transactions.csv")
    customers = rows("customer_information.csv")
    example = assets[0]
    return {
        "source": manifest["archive_url"],
        "source_doi": manifest["doi"],
        "files_sha256": hashes,
        "counts": {
            "asset_snapshot_rows": len(assets),
            "unique_assets": len({r["ISIN"] for r in assets}),
            "transaction_rows": len(transactions),
            "unique_customers": len({r["customerID"] for r in transactions}),
            "buy_rows": sum(r["transactionType"] == "Buy" for r in transactions),
            "customer_snapshot_rows": len(customers),
        },
        "asset_category_rows": dict(Counter(r["assetCategory"] for r in assets)),
        "transaction_date_range": [min(r["timestamp"] for r in transactions),
                                   max(r["timestamp"] for r in transactions)],
        "customer_rows_questionnaire_after_snapshot": sum(
            bool(r["lastQuestionnaireDate"]) and
            date.fromisoformat(r["lastQuestionnaireDate"]) > date.fromisoformat(r["timestamp"])
            for r in customers),
        "negative_transaction_id_rows": sum(int(r["transactionID"]) < 0 for r in transactions),
        "buy_rows_on_2018_01_02": sum(
            r["transactionType"] == "Buy" and r["timestamp"] == "2018-01-02"
            for r in transactions),
        "provenance_note": "The dataset paper describes reconstructed and retimed transactions. The release README does not document negative IDs as a synthetic-record flag; exclusions by ID sign are diagnostic only.",
        "example": {"file": "asset_information.csv", "csv_line_including_header": 2,
                    "record_id": example["ISIN"], "record": example},
        "status": "Only source inspection and data audit were run; no recommender training, LLM inference or ranking evaluation.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=ROOT / "data" / "raw" / "FAR-Trans")
    parser.add_argument("--output", type=Path, help="Save audit JSON; otherwise print to stdout.")
    parser.add_argument("--verify", action="store_true",
                        help="Compare with committed evidence/data_audit.json.")
    args = parser.parse_args()
    result = audit(args.data_dir)
    if args.verify:
        expected = json.loads((ROOT / "evidence/data_audit.json").read_text())
        if result != expected:
            raise SystemExit("Audit differs from committed evidence.")
        print("PASS: audit exactly matches committed evidence.")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    elif not args.verify:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
