import csv
import glob
import json
import os
import py_compile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestDpdlcicdArtifacts(unittest.TestCase):
    def test_vocab_json_is_valid_non_empty_mapping(self):
        vocab_path = os.path.join(REPO_ROOT, "data", "preprocessed", "vocab", "vocab.json")
        with open(vocab_path, "r", encoding="utf-8") as fh:
            vocab = json.load(fh)
        self.assertIsInstance(vocab, dict)
        self.assertGreater(len(vocab), 100)

    def test_training_logs_have_14_complete_runs_with_valid_metrics(self):
        pattern = os.path.join(REPO_ROOT, "models", "self_attention", "results", "run_train_*", "training_log.csv")
        logs = sorted(glob.glob(pattern))
        self.assertEqual(len(logs), 14)

        for log_path in logs:
            with open(log_path, "r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertGreater(len(rows), 0)
            last = rows[-1]
            val_acc = float(last["val_accuracy"])
            val_auc = float(last["val_auc"])
            self.assertGreater(val_acc, 0.7)
            self.assertLessEqual(val_acc, 1.0)
            self.assertGreater(val_auc, 0.8)
            self.assertLessEqual(val_auc, 1.0)

    def test_split_summary_documents_expected_counts(self):
        summary_path = os.path.join(REPO_ROOT, "data", "preprocessed", "balanced_splits", "split_summary.txt")
        with open(summary_path, "r", encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("18,945", text)
        self.assertIn("311,547", text)
        self.assertIn("614,667", text)

    def test_python_sources_compile(self):
        for root, _, files in os.walk(REPO_ROOT):
            if "/.git" in root or "/tests" in root or "__pycache__" in root:
                continue
            for fn in files:
                if fn.endswith(".py"):
                    py_compile.compile(os.path.join(root, fn), doraise=True)


if __name__ == "__main__":
    unittest.main()
