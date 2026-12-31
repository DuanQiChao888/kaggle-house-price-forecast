"""Offline integrity checks. Run with python -m unittest test_verify_submission."""

import hashlib
import subprocess
import sys
import unittest

from verify_submission import ROOT, check_csv, check_linkage, read_json


class SubmissionChecks(unittest.TestCase):
    def test_release_from_outside_repository(self):
        result = subprocess.run(
            [sys.executable, "-I", "-S", str(ROOT / "verify_submission.py")],
            cwd=ROOT.parent,
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("SHA-256 OK"), 7)
        self.assertIn("public summaries agree", result.stdout)

    def test_invalid_csv_even_with_matching_hash(self):
        for rows in (
            "SalePrice,Id\n100,1\n200,2",
            "Id,SalePrice\n2,200\n1,100",
            "Id,SalePrice\n1,100\n1,200",
            "Id,SalePrice\n1,100",
            "Id,SalePrice\n1,100\n2,200\n3,300",
            "Id,SalePrice\n1,100,extra\n2,200",
            *(f"Id,SalePrice\n1,{price}\n2,200" for price in ("", "-1", "0", "nan", "inf")),
        ):
            data = rows.encode()
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                check_csv(data, ["1", "2"], hashlib.sha256(data).hexdigest())

    def test_changed_positive_price(self):
        digest = hashlib.sha256(b"Id,SalePrice\n1,100\n").hexdigest()
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            check_csv(b"Id,SalePrice\n1,101\n", ["1"], digest)

    def test_inconsistent_linkage_reports(self):
        reports = ROOT / "historical_linkage" / "reports"
        score = read_json(reports / "kaggle_linkage.json")
        report = read_json(reports / "linkage_report.json")
        checks = read_json(reports / "verification.json")
        weighted = read_json(ROOT / "reports" / "kaggle.json")["submission"]
        with self.assertRaisesRegex(ValueError, "baseline"):
            check_linkage(score, report, checks, score["submission"], 1459)
        report["test"]["matching_attribute_counts"]["79"] -= 1
        with self.assertRaisesRegex(ValueError, "counts"):
            check_linkage(score, report, checks, weighted, 1459)


if __name__ == "__main__":
    unittest.main()
