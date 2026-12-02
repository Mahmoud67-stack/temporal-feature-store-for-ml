import tempfile
import unittest
from pathlib import Path

from demo import DAY, example
from store import Event, FeatureStore


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "store.db"

    def test_future_and_late_arrivals_excluded_from_historical_features(self):
        result = example(self.path)
        first, second = result["batch_v1"]
        self.assertEqual((first["event_count"], first["total_cents"]), (1, 300))
        self.assertEqual((second["event_count"], second["total_cents"]), (2, 800))
        self.assertEqual(result["batch_v2"][0]["total_cents"], 500)
        self.assertEqual(result["training_v1"], [{**first, "label": 1}])
        self.assertEqual(result, example(self.path))

    def test_cutoff_boundaries_and_empty_entity(self):
        store = FeatureStore(self.path)
        store.ingest(
            [
                Event("boundary", "A", 3 * DAY, 10 * DAY, 10),
                Event("same", "A", 10 * DAY, 10 * DAY, 100),
            ]
        )
        rows = store.batch_inference([("A", 10 * DAY), ("B", 10 * DAY)], "v1")
        self.assertEqual([row["total_cents"] for row in rows], [10, 0])

    def test_conflicting_duplicate_rolls_back_batch(self):
        store = FeatureStore(self.path)
        store.ingest([Event("id", "A", 1, 1, 10)])
        with self.assertRaises(ValueError):
            store.ingest([Event("new", "A", 2, 2, 20), Event("id", "A", 1, 1, 11)])
        self.assertEqual(store.batch_inference([("A", 3)], "v1")[0]["total_cents"], 10)
