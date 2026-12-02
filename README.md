# Temporal Feature Store for ML

Compute point-in-time event counts and total cents from an append-only SQLite event history.
Training rows and batch inference use the same SQL and accept explicit version identifiers.

```powershell
python -m unittest -v
python demo.py --db features.db
```

Each event stores its occurrence timestamp and the timestamp when it became available.
Timestamps are UTC epoch seconds. Features include events occurring from the rolling
window start up to but excluding the cutoff and available at or before the cutoff.
Version `v1` uses seven days and `v2` uses thirty days. Repeating identical event IDs is
idempotent. A conflicting replay rolls back the entire ingestion batch.

The demo shows an event that occurred before a training cutoff but became available only
later, a future event, and a version-dependent result. Extend the version map by adding
versions rather than changing published windows. This local reference implementation is
designed for batch experiments and does not provide online replication or access control.
