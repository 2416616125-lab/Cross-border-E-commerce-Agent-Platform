from collections.abc import Callable
from threading import Lock

from jun_commerce.domain.supply_chain import CheckpointRepository, WorkflowCheckpoint


class InMemoryCheckpointStore(CheckpointRepository):
    def __init__(self) -> None:
        self._lock = Lock()
        self._runs: dict[str, WorkflowCheckpoint] = {}
        self._keys: dict[str, str] = {}

    def _purchase_rollback(self) -> Callable[[], None]:
        with self._lock:
            _runs = self._runs.copy()
            _keys = self._keys.copy()

        def rollback() -> None:
            with self._lock:
                self._runs = _runs
                self._keys = _keys

        return rollback

    def get(self, run_id: str) -> WorkflowCheckpoint | None:
        with self._lock:
            return self._runs.get(run_id)

    def get_by_idempotency_key(self, idempotency_key: str) -> WorkflowCheckpoint | None:
        with self._lock:
            run_id = self._keys.get(idempotency_key)
            return self._runs[run_id] if run_id is not None else None

    def save(self, checkpoint: WorkflowCheckpoint) -> None:
        key, run_id = checkpoint.idempotency_key, checkpoint.run_id
        with self._lock:
            previous = self._runs.get(run_id)
            if self._keys.get(key, run_id) != run_id or (
                previous is not None and previous.idempotency_key != key
            ):
                raise ValueError("idempotency_conflict")
            self._runs[run_id] = checkpoint
            self._keys[key] = run_id

    def list_all(self) -> tuple[WorkflowCheckpoint, ...]:
        with self._lock:
            return tuple(self._runs.values())
