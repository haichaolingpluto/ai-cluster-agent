import csv
import tempfile
import unittest
from pathlib import Path
from ai_cluster_agent.release_inputs import load_complete_jobs


class ReleaseInputTests(unittest.TestCase):
    def load(self, tasks, jobs=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (root / "pai_job_table.csv").open("w", newline="") as f:
                csv.writer(f).writerows(jobs or [["j", "", "", "", "1.25", "999"]])
            with (root / "pai_task_table.csv").open("w", newline="") as f:
                csv.writer(f).writerows(tasks)
            return load_complete_jobs(root)

    def role(self, name="gpu", instances="2", gpu="100"):
        return ["j", name, instances, "Terminated", "9", "999", "100", "1", gpu, "MISC"]

    def test_exact_requests_and_future_fields_excluded(self):
        jobs, _ = self.load([self.role()])
        self.assertEqual(jobs[0]["total_gpus"], 2)
        self.assertEqual(jobs[0]["arrival_raw"], "1.25")
        self.assertEqual(jobs[0]["roles"][0]["inst_num_raw"], "2")
        self.assertNotIn("999", str(jobs))
        self.assertNotIn("Terminated", str(jobs))

    def test_cpu_or_bad_role_rejects_entire_job(self):
        for gpu in ("0", "50", "NaN", "Infinity", "-100", "bad"):
            with self.subTest(gpu=gpu):
                jobs, audit = self.load([self.role(), self.role("other", gpu=gpu)])
                self.assertEqual(jobs, [])
                self.assertEqual(audit["rejected_unsupported_or_invalid_role"], 1)

    def test_fractional_instances_never_rounded(self):
        for inst in ("2.5", "NaN", "Infinity", "0", "-1"):
            self.assertEqual(self.load([self.role(instances=inst)])[0], [])

    def test_duplicate_and_malformed_roles_reject_job(self):
        self.assertEqual(self.load([self.role(), self.role()])[0], [])
        self.assertEqual(self.load([self.role(), ["j", "broken"]])[0], [])

    def test_duplicate_job_not_overwritten(self):
        jobs = [["j", "", "", "", "1", ""], ["j", "", "", "", "2", ""]]
        self.assertEqual(self.load([self.role()], jobs)[0], [])

    def test_unattributable_task_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "unattributable"):
            self.load([self.role(), ["", "broken"]])

    def test_all_roles_counted_and_bounds_checked(self):
        jobs, _ = self.load([self.role(), self.role("other", instances="3")])
        self.assertEqual(jobs[0]["total_gpus"], 5)
        self.assertEqual(len(jobs[0]["roles"]), 2)
        self.assertEqual(self.load([self.role(instances="9")])[0], [])
