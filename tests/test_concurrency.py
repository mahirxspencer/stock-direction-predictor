import threading
import time

import numpy as np

from src import config, storage


def _payload(value: int = 1) -> dict:
    return {
        "model": np.full(200_000, float(value)),
        "feature_columns": [f"feature_{index}" for index in range(21)],
        "ticker": "AAA",
    }


def test_new_bytes_are_staged_before_the_swap(artifacts, monkeypatch):
    """The destination keeps its old, complete content until the atomic replace."""
    path = config.model_path("AAA", "random_forest")
    storage.atomic_joblib_dump(_payload(1), path)
    previous = path.read_bytes()

    observed = {}
    real_replace = storage._replace

    def spy(source, destination):
        observed["destination_bytes"] = destination.read_bytes()
        observed["temp_exists"] = source.exists()
        observed["temp_suffix"] = source.suffix
        real_replace(source, destination)

    monkeypatch.setattr(storage, "_replace", spy)
    storage.atomic_joblib_dump(_payload(2), path)

    assert observed["destination_bytes"] == previous
    assert observed["temp_exists"] is True
    assert observed["temp_suffix"] == ".tmp"
    assert storage.load_joblib(path)["model"][0] == 2.0


def test_concurrent_reader_never_sees_a_partial_model(artifacts):
    """A reader loading while a writer replaces the file always gets a valid bundle."""
    path = config.model_path("AAA", "random_forest")
    storage.atomic_joblib_dump(_payload(1), path)

    failures = []
    written = []
    stop = threading.Event()

    def writer():
        try:
            for value in range(2, 12):
                storage.atomic_joblib_dump(_payload(value), path)
                written.append(value)
                time.sleep(0.005)
        except Exception as exc:  # noqa: BLE001 - a failed write must fail the test
            failures.append(exc)

    def reader():
        while not stop.is_set():
            time.sleep(0.02)
            try:
                loaded = storage.load_joblib(path)
            except Exception as exc:  # noqa: BLE001 - any read failure is the bug
                failures.append(exc)
                return
            if loaded["ticker"] != "AAA" or loaded["model"].shape != (200_000,):
                failures.append(AssertionError("reader saw an unexpected payload"))
                return

    reader_thread = threading.Thread(target=reader)
    reader_thread.start()
    writer_thread = threading.Thread(target=writer)
    writer_thread.start()
    writer_thread.join()
    stop.set()
    reader_thread.join()

    assert failures == []
    assert written == list(range(2, 12))
    assert not list(config.MODEL_DIR.glob("*.tmp"))
