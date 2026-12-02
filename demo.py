"""Print training and batch-inference examples from a synthetic history."""

import argparse
import json
from pathlib import Path

from store import Event, FeatureStore

DAY = 86400


def example(path):
    store = FeatureStore(path)
    store.ingest(
        [
            Event("older", "A", DAY, DAY, 200),
            Event("known", "A", 9 * DAY, 9 * DAY, 300),
            Event("late", "A", 8 * DAY, 12 * DAY, 500),
            Event("future", "A", 14 * DAY, 14 * DAY, 1000),
        ]
    )
    return {
        "training_v1": store.training_rows([("A", 10 * DAY, 1)], "v1"),
        "batch_v1": store.batch_inference([("A", 10 * DAY), ("A", 13 * DAY)], "v1"),
        "batch_v2": store.batch_inference([("A", 10 * DAY)], "v2"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(example(args.db), indent=2))
