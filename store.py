"""Point-in-time-correct rolling features for training and batch inference."""

import sqlite3
from contextlib import closing
from dataclasses import dataclass

WINDOWS = {"v1": 7 * 86400, "v2": 30 * 86400}


@dataclass(frozen=True)
class Event:
    event_id: str
    entity: str
    occurred: int
    available: int
    cents: int

    def __post_init__(self):
        if not self.event_id or not self.entity:
            raise ValueError("event and entity IDs are required")
        if any(type(value) is not int for value in (self.occurred, self.available, self.cents)):
            raise ValueError("time and amount must be integers")
        if self.occurred < 0 or self.available < self.occurred or self.cents < 0:
            raise ValueError("invalid timestamps or amount")


class FeatureStore:
    def __init__(self, path):
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS events (
                  event_id TEXT PRIMARY KEY, entity TEXT NOT NULL, occurred INTEGER NOT NULL,
                  available INTEGER NOT NULL, cents INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS events_entity_time ON events(entity, occurred);
            """)

    def ingest(self, events):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for event in events:
                values = (
                    event.event_id,
                    event.entity,
                    event.occurred,
                    event.available,
                    event.cents,
                )
                existing = db.execute(
                    "SELECT event_id, entity, occurred, available, cents "
                    "FROM events WHERE event_id=?",
                    (event.event_id,),
                ).fetchone()
                if existing is None:
                    db.execute("INSERT INTO events VALUES (?,?,?,?,?)", values)
                elif existing != values:
                    raise ValueError("event ID reused with a different payload")

    def features(self, queries, version):
        if version not in WINDOWS:
            raise ValueError("unknown feature version")
        output = []
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            for entity, cutoff in queries:
                if not entity or type(cutoff) is not int or cutoff < 0:
                    raise ValueError("entity and a nonnegative UTC cutoff are required")
                count, cents = db.execute(
                    "SELECT COUNT(*), COALESCE(SUM(cents), 0) FROM events "
                    "WHERE entity=? AND occurred>=? AND occurred<? AND available<=?",
                    (entity, cutoff - WINDOWS[version], cutoff, cutoff),
                ).fetchone()
                output.append(
                    {
                        "entity": entity,
                        "cutoff": cutoff,
                        "version": version,
                        "event_count": count,
                        "total_cents": cents,
                    }
                )
        return output

    def training_rows(self, labels, version):
        labels = list(labels)
        rows = self.features(((entity, cutoff) for entity, cutoff, _ in labels), version)
        return [{**row, "label": label} for row, (_, _, label) in zip(rows, labels, strict=True)]

    def batch_inference(self, queries, version):
        return self.features(queries, version)
