"""SQLite-backed append-only events for final-test authorization use.

The ledger is tamper-evident for accidental or unsophisticated changes. It is
not tamper-proof against an owner or administrator who can rewrite both the
database and the separately retained head checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import uuid
from pathlib import Path
from typing import Any


class RunLedgerError(ValueError):
    """Raised when the run ledger is invalid or cannot record an event."""


_EMPTY_HASH = "0" * 64
_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    sequence INTEGER PRIMARY KEY,
    event_id TEXT NOT NULL UNIQUE,
    authorization_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    event_type TEXT NOT NULL CHECK (event_type IN ('consumed', 'completed', 'failed', 'interrupted')),
    payload_json TEXT NOT NULL,
    previous_hash TEXT NOT NULL,
    event_hash TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS one_consumption_per_authorization
    ON events(authorization_id) WHERE event_type = 'consumed';
CREATE UNIQUE INDEX IF NOT EXISTS one_terminal_event_per_run
    ON events(run_id) WHERE event_type IN ('completed', 'failed', 'interrupted');
CREATE TRIGGER IF NOT EXISTS prevent_event_update
BEFORE UPDATE ON events BEGIN SELECT RAISE(ABORT, 'ledger events are immutable'); END;
CREATE TRIGGER IF NOT EXISTS prevent_event_delete
BEFORE DELETE ON events BEGIN SELECT RAISE(ABORT, 'ledger events are immutable'); END;
"""


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(
            value, ensure_ascii=False, allow_nan=False, sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise RunLedgerError(f"Ledger event is not canonical JSON: {exc}") from exc


def _event_hash(event: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(event)).hexdigest()


def _read_checkpoint(path: Path) -> tuple[int, str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RunLedgerError(f"Could not read ledger head checkpoint: {exc}") from exc
    if (
        not isinstance(data, dict)
        or set(data) != {"schema_version", "sequence", "event_hash"}
        or type(data["schema_version"]) is not int
        or data["schema_version"] != 1
        or isinstance(data["sequence"], bool)
        or not isinstance(data["sequence"], int)
        or data["sequence"] < 0
        or not isinstance(data["event_hash"], str)
        or len(data["event_hash"]) != 64
        or any(character not in "0123456789abcdef" for character in data["event_hash"])
    ):
        raise RunLedgerError("Ledger head checkpoint has an invalid structure.")
    return data["sequence"], data["event_hash"]


def _write_checkpoint(path: Path, sequence: int, event_hash: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _canonical({"schema_version": 1, "sequence": sequence, "event_hash": event_hash}) + b"\n"
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            temp_name = handle.name
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except OSError as exc:
        if temp_name is not None:
            try:
                Path(temp_name).unlink(missing_ok=True)
            except OSError:
                pass
        raise RunLedgerError(f"Could not update separate ledger head checkpoint: {exc}") from exc


def _connect(database_path: Path, *, create: bool = False) -> sqlite3.Connection:
    if create:
        database_path.parent.mkdir(parents=True, exist_ok=True)
    elif not database_path.is_file():
        raise RunLedgerError("Final-test run ledger database is missing.")
    try:
        connection = sqlite3.connect(database_path, timeout=30, isolation_level=None)
        connection.execute("PRAGMA busy_timeout = 30000")
        if create:
            connection.executescript(_SCHEMA)
        return connection
    except sqlite3.Error as exc:
        raise RunLedgerError(f"Could not open final-test run ledger: {exc}") from exc


def initialize_ledger(database_path: str | Path, checkpoint_path: str | Path) -> None:
    """Create an empty ledger and its separate head checkpoint, without resetting either."""
    database = Path(database_path)
    checkpoint = Path(checkpoint_path)
    database_existed = database.exists()
    checkpoint_existed = checkpoint.exists()
    if database_existed != checkpoint_existed:
        raise RunLedgerError("Ledger database and separate head checkpoint must both exist or both be absent.")
    connection = _connect(database, create=not database_existed)
    try:
        try:
            count = connection.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            if not checkpoint_existed:
                if count:
                    raise RunLedgerError("A non-empty ledger has no separately retained head checkpoint.")
                _write_checkpoint(checkpoint, 0, _EMPTY_HASH)
        finally:
            connection.close()
    except sqlite3.Error as exc:
        raise RunLedgerError(f"Could not initialize final-test run ledger: {exc}") from exc
    verify_ledger(database, checkpoint)


def _verified_rows(connection: sqlite3.Connection) -> tuple[int, str, list[tuple[Any, ...]]]:
    required_objects = {
        ("table", "events"),
        ("trigger", "prevent_event_update"),
        ("trigger", "prevent_event_delete"),
        ("index", "one_consumption_per_authorization"),
        ("index", "one_terminal_event_per_run"),
    }
    try:
        objects = set(connection.execute(
            "SELECT type,name FROM sqlite_master WHERE name IN "
            "('events','prevent_event_update','prevent_event_delete',"
            "'one_consumption_per_authorization','one_terminal_event_per_run')"
        ).fetchall())
    except sqlite3.Error as exc:
        raise RunLedgerError(f"Could not inspect ledger schema: {exc}") from exc
    if not required_objects.issubset(objects):
        raise RunLedgerError("Ledger schema is missing required append-only or uniqueness protections.")
    try:
        rows = connection.execute(
            "SELECT sequence,event_id,authorization_id,run_id,event_type,payload_json,"
            "previous_hash,event_hash FROM events ORDER BY sequence"
        ).fetchall()
    except sqlite3.Error as exc:
        raise RunLedgerError(f"Could not read ledger events: {exc}") from exc
    previous = _EMPTY_HASH
    last_sequence = 0
    seen_events: set[str] = set()
    consumed: set[str] = set()
    terminal: set[str] = set()
    runs_by_authorization: dict[str, str] = {}
    for expected_sequence, row in enumerate(rows, start=1):
        sequence, event_id, authorization_id, run_id, event_type, payload_json, prior, digest = row
        if sequence != expected_sequence:
            raise RunLedgerError("Ledger event sequence is incomplete or reordered.")
        if event_type not in {"consumed", "completed", "failed", "interrupted"}:
            raise RunLedgerError(f"Ledger contains unsupported event type at sequence {sequence}.")
        if event_id in seen_events:
            raise RunLedgerError("Ledger contains duplicate event identifiers.")
        seen_events.add(event_id)
        if event_type == "consumed":
            if authorization_id in consumed:
                raise RunLedgerError("An authorization has more than one consumption event.")
            consumed.add(authorization_id)
            runs_by_authorization[authorization_id] = run_id
        elif event_type in {"completed", "failed", "interrupted"}:
            if authorization_id not in consumed:
                raise RunLedgerError("A terminal event appears before authorization consumption.")
            if runs_by_authorization.get(authorization_id) != run_id:
                raise RunLedgerError("Ledger terminal event run ID does not match consumption.")
            if authorization_id in terminal:
                raise RunLedgerError("A run has more than one terminal event.")
            terminal.add(authorization_id)
        if prior != previous:
            raise RunLedgerError(f"Ledger hash chain is broken at sequence {sequence}.")
        event = {
            "sequence": sequence,
            "event_id": event_id,
            "authorization_id": authorization_id,
            "run_id": run_id,
            "event_type": event_type,
            "payload": json.loads(payload_json),
            "previous_hash": prior,
        }
        if _event_hash(event) != digest:
            raise RunLedgerError(f"Ledger event hash is invalid at sequence {sequence}.")
        previous = digest
        last_sequence = sequence
    return last_sequence, previous, rows


def verify_ledger(database_path: str | Path, checkpoint_path: str | Path) -> dict[str, Any]:
    """Verify sequence, unique IDs, event hashes, chain and externalized head."""
    database = Path(database_path)
    checkpoint = Path(checkpoint_path)
    if not database.is_file() or not checkpoint.is_file():
        raise RunLedgerError("Ledger database or separately retained head checkpoint is missing.")
    try:
        connection = _connect(database)
        try:
            sequence, digest, rows = _verified_rows(connection)
        finally:
            connection.close()
    except sqlite3.Error as exc:
        raise RunLedgerError(f"Could not verify final-test run ledger: {exc}") from exc
    checkpoint_sequence, checkpoint_hash = _read_checkpoint(checkpoint)
    if (checkpoint_sequence, checkpoint_hash) != (sequence, digest):
        raise RunLedgerError(
            "Ledger tail does not match its separately retained head checkpoint; "
            "events may have been removed or the checkpoint may be stale."
        )
    return {"event_count": len(rows), "sequence": sequence, "head_hash": digest}


def _append_event(
    database_path: str | Path,
    checkpoint_path: str | Path,
    *,
    authorization_id: str,
    run_id: str,
    event_type: str,
    payload: dict[str, Any],
) -> str:
    database = Path(database_path)
    checkpoint = Path(checkpoint_path)
    event_id = str(uuid.uuid4())
    try:
        connection = _connect(database)
        try:
            connection.execute("BEGIN IMMEDIATE")
            sequence, previous_hash, existing_rows = _verified_rows(connection)
            prior_for_authorization = [
                row for row in existing_rows if row[2] == authorization_id
            ]
            if event_type == "consumed" and any(
                row[4] in {"completed", "failed", "interrupted"} for row in prior_for_authorization
            ):
                raise RunLedgerError("Final-test authorization has already been consumed and completed.")
            if event_type in {"completed", "failed", "interrupted"} and not any(
                row[4] == "consumed" and row[3] == run_id
                for row in prior_for_authorization
            ):
                raise RunLedgerError("A terminal event requires a prior consumption for the same run.")
            if event_type in {"completed", "failed", "interrupted"} and any(
                row[4] in {"completed", "failed", "interrupted"} for row in prior_for_authorization
            ):
                raise RunLedgerError("A terminal event has already been recorded for this run.")
            checkpoint_head = _read_checkpoint(checkpoint)
            if checkpoint_head != (sequence, previous_hash):
                raise RunLedgerError("Ledger head checkpoint does not match the current ledger.")
            next_sequence = sequence + 1
            event = {
                "sequence": next_sequence,
                "event_id": event_id,
                "authorization_id": authorization_id,
                "run_id": run_id,
                "event_type": event_type,
                "payload": payload,
                "previous_hash": previous_hash,
            }
            digest = _event_hash(event)
            connection.execute(
                "INSERT INTO events(sequence,event_id,authorization_id,run_id,event_type,"
                "payload_json,previous_hash,event_hash) VALUES(?,?,?,?,?,?,?,?)",
                (
                    next_sequence, event_id, authorization_id, run_id, event_type,
                    _canonical(payload).decode("utf-8"), previous_hash, digest,
                ),
            )
            # Update the separately retained checkpoint before commit while the
            # write transaction excludes competing consumers. Any crash-window
            # mismatch fails closed and requires operator reconciliation.
            _write_checkpoint(checkpoint, next_sequence, digest)
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
    except sqlite3.IntegrityError as exc:
        if event_type == "consumed":
            raise RunLedgerError("Final-test authorization has already been consumed.") from exc
        raise RunLedgerError("A terminal event has already been recorded for this run.") from exc
    except sqlite3.Error as exc:
        raise RunLedgerError(f"Could not append final-test ledger event: {exc}") from exc
    return event_id


def consume_authorization(
    database_path: str | Path,
    checkpoint_path: str | Path,
    *,
    authorization_id: str,
    run_id: str,
    provenance: dict[str, Any] | None = None,
) -> str:
    """Atomically record the one-time consumption event before scoring starts."""
    return _append_event(
        database_path, checkpoint_path,
        authorization_id=authorization_id,
        run_id=run_id,
        event_type="consumed",
        payload={"stage": "scoring_started", "provenance": provenance or {}},
    )


def record_terminal_event(
    database_path: str | Path,
    checkpoint_path: str | Path,
    *,
    authorization_id: str,
    run_id: str,
    outcome: str,
    result_sha256: str | None = None,
    error_type: str | None = None,
) -> str:
    """Record completion or failure without editing the consumption event."""
    if outcome not in {"completed", "failed", "interrupted"}:
        raise RunLedgerError("Terminal outcome must be 'completed', 'failed', or 'interrupted'.")
    payload = {"result_sha256": result_sha256, "error_type": error_type}
    return _append_event(
        database_path, checkpoint_path,
        authorization_id=authorization_id,
        run_id=run_id,
        event_type=outcome,
        payload=payload,
    )
