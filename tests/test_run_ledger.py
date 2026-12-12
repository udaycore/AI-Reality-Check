"""Synthetic integrity and concurrency tests for the final-test event ledger."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing
import sqlite3

import pytest

from evaluation.run_ledger import (
    RunLedgerError,
    consume_authorization,
    initialize_ledger,
    record_terminal_event,
    verify_ledger,
)


def _ledger(tmp_path):
    database = tmp_path / "private" / "ledger.sqlite3"
    checkpoint = tmp_path / "checkpoint" / "ledger-head.json"
    initialize_ledger(database, checkpoint)
    return database, checkpoint


def _consume_authorization_process(args):
    database, checkpoint, run_id = args
    try:
        consume_authorization(
            database, checkpoint, authorization_id="auth-process-once", run_id=run_id
        )
        return "consumed"
    except RunLedgerError:
        return "rejected"


def test_ledger_records_consumption_and_terminal_event(tmp_path) -> None:
    database, checkpoint = _ledger(tmp_path)
    consume_authorization(database, checkpoint, authorization_id="auth-1", run_id="run-1")
    record_terminal_event(
        database, checkpoint, authorization_id="auth-1", run_id="run-1",
        outcome="completed", result_sha256="a" * 64,
    )
    report = verify_ledger(database, checkpoint)
    assert report["event_count"] == 2
    assert report["sequence"] == 2


def test_ledger_records_interrupted_terminal_event(tmp_path) -> None:
    database, checkpoint = _ledger(tmp_path)
    consume_authorization(database, checkpoint, authorization_id="auth-interrupt", run_id="run-interrupt")
    record_terminal_event(
        database, checkpoint, authorization_id="auth-interrupt", run_id="run-interrupt",
        outcome="interrupted", error_type="KeyboardInterrupt",
    )
    assert verify_ledger(database, checkpoint)["event_count"] == 2


def test_concurrent_consumption_allows_only_one_attempt(tmp_path) -> None:
    database, checkpoint = _ledger(tmp_path)

    def consume(run_id):
        try:
            consume_authorization(database, checkpoint, authorization_id="auth-once", run_id=run_id)
            return "consumed"
        except RunLedgerError:
            return "rejected"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(consume, ("run-a", "run-b")))
    assert sorted(outcomes) == ["consumed", "rejected"]
    assert verify_ledger(database, checkpoint)["event_count"] == 1


def test_multiprocess_consumption_allows_only_one_attempt(tmp_path) -> None:
    database, checkpoint = _ledger(tmp_path)
    args = [
        (str(database), str(checkpoint), "process-a"),
        (str(database), str(checkpoint), "process-b"),
    ]
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        outcomes = list(pool.map(_consume_authorization_process, args))
    assert sorted(outcomes) == ["consumed", "rejected"]
    assert verify_ledger(database, checkpoint)["event_count"] == 1


def test_ledger_detects_changed_event_and_broken_hash_chain(tmp_path) -> None:
    database, checkpoint = _ledger(tmp_path)
    consume_authorization(database, checkpoint, authorization_id="auth-1", run_id="run-1")
    with sqlite3.connect(database) as connection:
        connection.execute("DROP TRIGGER prevent_event_update")
        connection.execute("UPDATE events SET payload_json='{}' WHERE sequence=1")
        connection.execute(
            "CREATE TRIGGER prevent_event_update BEFORE UPDATE ON events "
            "BEGIN SELECT RAISE(ABORT, 'ledger events are immutable'); END"
        )
    with pytest.raises(RunLedgerError, match="hash is invalid"):
        verify_ledger(database, checkpoint)


def test_separate_checkpoint_detects_removed_trailing_event(tmp_path) -> None:
    database, checkpoint = _ledger(tmp_path)
    consume_authorization(database, checkpoint, authorization_id="auth-1", run_id="run-1")
    with sqlite3.connect(database) as connection:
        connection.execute("DROP TRIGGER prevent_event_delete")
        connection.execute("DELETE FROM events WHERE sequence=1")
        connection.execute(
            "CREATE TRIGGER prevent_event_delete BEFORE DELETE ON events "
            "BEGIN SELECT RAISE(ABORT, 'ledger events are immutable'); END"
        )
    with pytest.raises(RunLedgerError, match="tail does not match"):
        verify_ledger(database, checkpoint)


def test_duplicate_event_identifiers_are_rejected(tmp_path) -> None:
    database, checkpoint = _ledger(tmp_path)
    consume_authorization(database, checkpoint, authorization_id="auth-1", run_id="run-1")
    consume_authorization(database, checkpoint, authorization_id="auth-2", run_id="run-2")
    with sqlite3.connect(database) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("UPDATE events SET event_id='duplicate' WHERE sequence=2")
    assert verify_ledger(database, checkpoint)["event_count"] == 2


def test_ledger_detects_reordered_events(tmp_path) -> None:
    database, checkpoint = _ledger(tmp_path)
    consume_authorization(database, checkpoint, authorization_id="auth-1", run_id="run-1")
    consume_authorization(database, checkpoint, authorization_id="auth-2", run_id="run-2")
    with sqlite3.connect(database) as connection:
        connection.execute("DROP TRIGGER prevent_event_update")
        connection.execute("UPDATE events SET sequence=10 WHERE sequence=1")
        connection.execute("UPDATE events SET sequence=1 WHERE sequence=2")
        connection.execute("UPDATE events SET sequence=2 WHERE sequence=10")
        connection.execute(
            "CREATE TRIGGER prevent_event_update BEFORE UPDATE ON events "
            "BEGIN SELECT RAISE(ABORT, 'ledger events are immutable'); END"
        )
    with pytest.raises(RunLedgerError, match="sequence|hash chain|hash is invalid"):
        verify_ledger(database, checkpoint)
