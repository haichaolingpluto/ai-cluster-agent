import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from ai_cluster_agent.release_fair import FairEngine
from ai_cluster_agent.release_opportunities import audit_trace
from ai_cluster_agent.release_scale import (PARAMETERS, checked_json, chronological_splits,
                                            freeze, profiles, write_json)
from ai_cluster_agent.release_search import Job


class ScaleInputTests(unittest.TestCase):
    def rows(self, times):
        return [dict(arrival_raw=str(t), job_id=f"j{i:04}", total_gpus=2) for i,t in enumerate(times)]

    def test_strict_cutoff_and_boundary_ties(self):
        rows = self.rows(["1.00", "1.01", "2", "2.0", "3", "3.0", "4"])
        splits, skipped = chronological_splits(rows, "1", {"j0000"},
                                               {"development": 2, "validation": 1, "test": 1})
        self.assertEqual([splits[k][0]["job_id"] for k in splits], ["j0001", "j0004", "j0006"])
        self.assertEqual(skipped, ["j0003", "j0005"])

    def test_no_refill_by_repeating_or_reusing_old_ids(self):
        rows = self.rows([1, 2])
        with self.assertRaisesRegex(ValueError, "insufficient"):
            chronological_splits(rows, "0", set(), {"development": 3})
        with self.assertRaisesRegex(ValueError, "historical"):
            chronological_splits(rows, "0", {"j0001"}, {"development": 2})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            chronological_splits(rows[:1]*2, "0", set(), {"development": 2})
        with self.assertRaisesRegex(ValueError, "unsorted"):
            chronological_splits(rows[::-1], "0", set(), {"development": 2})

    def test_no_overwrite_and_detect_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileExistsError):
                freeze(root, root)
            path = root/"test.json"
            digest = write_json(path, [1])
            with self.assertRaises(FileExistsError):
                write_json(path, [2])
            path.write_text("[]")
            with self.assertRaisesRegex(ValueError, "hash"):
                checked_json(path, digest)

    def test_same_jobs_reanchored_and_only_payload_scaled(self):
        def profile(row, anchor, capacity):
            t, i, _ = row
            return Job(i, (t-anchor)/10000, (0,1), 10, 1, 25, 9, 2)
        rows = self.rows(range(48))
        small = profiles(rows, 24, 1, profile)
        large = profiles(rows, 48, 1, profile)[0]
        stressed = profiles(rows, 48, 2, profile)[0]
        self.assertEqual([j.id for j in small[0]+small[1]], [j.id for j in large])
        self.assertEqual(small[1][0].arrival_us, 0)
        self.assertEqual(large[24].arrival_us, 24/10000)
        self.assertEqual(stressed, [replace(j, input_bytes_per_rank=50) for j in large])
        with self.assertRaises(ValueError):
            profiles(rows[:-1], 24, 1, profile)


class ScaleOpportunityTests(unittest.TestCase):
    def jobs(self):
        return [Job("a", 0, (0,1), 1, 2, 24000, 1, 2),
                Job("b", 0, (2,3), 1, 1, 20000, 1, 1),
                Job("c", 0, (0,3), 2, 1, 100, 2, 1),
                Job("future", 100, (2,3), 3, 1, 100, 3, 1)]

    def simulate(self, jobs):
        return FairEngine(jobs, policy="release_set", **PARAMETERS).run()

    def test_joint_actions_and_repeated_ready_sets(self):
        jobs = self.jobs()
        counts = audit_trace(jobs, self.simulate(jobs))
        self.assertGreater(counts["multi_ready"], 1)
        self.assertEqual(counts["joint_actions"], counts["multi_ready"])
        self.assertEqual(counts["unique_ready_groups"], 1)
        self.assertEqual(counts["arrived_by_first_send"], 3)

    def test_multi_ready_does_not_mean_search_has_a_choice(self):
        jobs = self.jobs()[:2]
        counts = audit_trace(jobs, self.simulate(jobs))
        self.assertGreater(counts["multi_ready"], 0)
        self.assertEqual(counts["different_actions"], 0)
        self.assertEqual(counts["joint_ready"], 0)

    def test_candidates_can_all_prefer_same_ready_sender(self):
        jobs = self.jobs()
        jobs[2] = replace(jobs[2], placement=(2,3))
        counts = audit_trace(jobs, self.simulate(jobs))
        self.assertGreater(counts["multi_ready"], 0)
        self.assertEqual(counts["different_actions"], 0)

    def test_future_or_hidden_snapshot_fields_rejected(self):
        jobs = self.jobs()
        for key in ("future", "finish"):
            result = self.simulate(jobs)
            states = result["audit"][0]["snapshot"]["jobs"]
            if key == "future":
                states[key] = states["a"]
            else:
                states["a"][key] = 2
            with self.assertRaisesRegex(ValueError, "future"):
                audit_trace(jobs, result)

    def test_corrupted_event_traces_rejected(self):
        jobs = self.jobs()
        for kind, field, bad in (("release", "time_us", 0), ("receive", "bytes", 1),
                                 ("admit", "placement", [0,0]), ("send", "bytes", 0)):
            with self.subTest(event=kind):
                result = self.simulate(jobs)
                next(e for e in result["events"] if e["event"] == kind)[field] = bad
                with self.assertRaises(ValueError):
                    audit_trace(jobs, result)
