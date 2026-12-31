"""Immutable audit trail for model lifecycle events.
Records training runs, deployments, predictions, and configuration changes."""

import fcntl
import hashlib
import json
import logging
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

logger = logging.getLogger(__name__)


class AuditEventType(str, Enum):
    MODEL_TRAINED = "model_trained"
    MODEL_EVALUATED = "model_evaluated"
    MODEL_DEPLOYED = "model_deployed"
    MODEL_RETIRED = "model_retired"
    DATA_VALIDATED = "data_validated"
    DRIFT_DETECTED = "drift_detected"
    CONFIG_CHANGED = "config_changed"
    PREDICTION_FLAGGED = "prediction_flagged"
    HUMAN_REVIEW = "human_review"
    FAIRNESS_EVALUATED = "fairness_evaluated"


@dataclass
class AuditEvent:
    event_type: str
    timestamp: str
    actor: str  # user or system component
    details: dict
    model_version: str = ""
    checksum: str = ""  # SHA-256 of event for integrity
    hash_version: int = 2


_DIR_LOCKS: dict[str, threading.Lock] = {}
_DIR_LOCKS_GUARD = threading.Lock()


def _serialize_event_payload(
    event_type: str,
    timestamp: str,
    actor: str,
    details: dict,
    model_version: str,
    hash_version: int,
) -> str:
    if type(hash_version) is int and hash_version == 2:
        return json.dumps(
            {
                "v": 2,
                "type": event_type,
                "timestamp": timestamp,
                "actor": actor,
                "details": details,
                "model": model_version,
            },
            sort_keys=True,
        )
    if type(hash_version) is int and hash_version == 1:
        return json.dumps(
            {
                "type": event_type,
                "actor": actor,
                "details": details,
                "model": model_version,
            }
        )
    raise ValueError(f"Unsupported audit hash_version: {hash_version}")


def _dir_lock(log_dir: Path) -> threading.Lock:
    key = str(log_dir.resolve())
    with _DIR_LOCKS_GUARD:
        lock = _DIR_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _DIR_LOCKS[key] = lock
        return lock


def _read_last_nonempty_line(path: Path) -> str:
    """Read the last non-empty UTF-8 line from a file by seeking from the end."""
    with open(path, "rb") as f:
        f.seek(0, 2)
        end = f.tell()
        if end == 0:
            return ""
        chunk_size = 4096
        pos = end
        buf = b""
        while pos > 0:
            read_size = min(chunk_size, pos)
            pos -= read_size
            f.seek(pos)
            buf = f.read(read_size) + buf
            lines = [ln.strip() for ln in buf.splitlines() if ln.strip()]
            if len(lines) >= 2 or (pos == 0 and lines):
                return lines[-1].decode("utf-8")
        return ""


class AuditTrail:
    """Append-only audit log with integrity verification."""

    def __init__(self, log_dir: str = "logs/audit"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._lock = _dir_lock(self.log_dir)
        self._lock_path = self.log_dir / ".audit.lock"

    @contextmanager
    def _locked(self):
        with self._lock:
            with open(self._lock_path, "a+") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _load_last_checksum(self) -> str:
        log_files = sorted(self.log_dir.glob("audit_*.jsonl"))
        for log_file in reversed(log_files):
            last_line = _read_last_nonempty_line(log_file)
            if last_line:
                try:
                    parsed = json.loads(last_line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Malformed audit tail row in {log_file}: {exc}") from exc
                if not isinstance(parsed, dict):
                    raise ValueError(
                        f"Malformed audit tail row in {log_file}: expected JSON object"
                    )
                checksum = parsed.get("checksum")
                if not isinstance(checksum, str) or not checksum:
                    raise ValueError(f"Malformed audit tail row in {log_file}: missing checksum")
                return checksum
        return ""

    def _compute_checksum(self, prev_checksum: str, event_data: str) -> str:
        """Chain checksums for tamper detection."""
        content = f"{prev_checksum}{event_data}"
        return hashlib.sha256(content.encode()).hexdigest()

    def log_event(
        self, event_type: AuditEventType, actor: str, details: dict, model_version: str = ""
    ):
        """Record an audit event."""
        with self._locked():
            now = datetime.now(timezone.utc)
            timestamp = now.isoformat()
            event_data = _serialize_event_payload(
                event_type=event_type.value,
                timestamp=timestamp,
                actor=actor,
                details=details,
                model_version=model_version,
                hash_version=2,
            )
            prev_checksum = self._load_last_checksum()
            checksum = self._compute_checksum(prev_checksum, event_data)

            event = AuditEvent(
                event_type=event_type.value,
                timestamp=timestamp,
                actor=actor,
                details=details,
                model_version=model_version,
                checksum=checksum,
                hash_version=2,
            )

            log_file = self.log_dir / f"audit_{now.strftime('%Y-%m')}.jsonl"
            with open(log_file, "a") as f:
                f.write(json.dumps(asdict(event)) + "\n")
                f.flush()

        logger.info(f"Audit: {event_type.value} by {actor} [{checksum[:8]}]")
        return event

    def log_training(self, actor: str, model_version: str, config: dict, metrics: dict):
        return self.log_event(
            AuditEventType.MODEL_TRAINED,
            actor,
            {"config": config, "metrics": metrics},
            model_version,
        )

    def log_evaluation(self, actor: str, model_version: str, metrics: dict):
        return self.log_event(
            AuditEventType.MODEL_EVALUATED, actor, {"metrics": metrics}, model_version
        )

    def log_deployment(self, actor: str, model_version: str, environment: str):
        return self.log_event(
            AuditEventType.MODEL_DEPLOYED, actor, {"environment": environment}, model_version
        )

    def log_drift(self, severity: str, details: dict, model_version: str = ""):
        return self.log_event(
            AuditEventType.DRIFT_DETECTED,
            "monitoring_system",
            {"severity": severity, **details},
            model_version,
        )

    def log_human_review(self, reviewer: str, prediction_id: str, decision: str, notes: str = ""):
        return self.log_event(
            AuditEventType.HUMAN_REVIEW,
            reviewer,
            {"prediction_id": prediction_id, "decision": decision, "notes": notes},
        )

    def verify_integrity(self) -> bool:
        """Verify the chain of checksums hasn't been tampered with."""
        with self._locked():
            log_files = sorted(self.log_dir.glob("audit_*.jsonl"))
            prev_checksum = ""

            for log_file in log_files:
                try:
                    with open(log_file, encoding="utf-8") as f:
                        for line in f:
                            stripped = line.strip()
                            if not stripped:
                                continue
                            event = json.loads(stripped)
                            if not isinstance(event, dict):
                                raise ValueError("expected JSON object")
                            hash_version = event.get("hash_version", 1)
                            event_data = _serialize_event_payload(
                                event_type=event["event_type"],
                                timestamp=event["timestamp"],
                                actor=event["actor"],
                                details=event["details"],
                                model_version=event["model_version"],
                                hash_version=hash_version,
                            )
                            checksum = event["checksum"]
                            if not isinstance(checksum, str):
                                raise ValueError("checksum must be a string")
                            expected = hashlib.sha256(
                                f"{prev_checksum}{event_data}".encode()
                            ).hexdigest()
                            if checksum != expected:
                                logger.error(f"Integrity check FAILED at {event['timestamp']}")
                                return False
                            prev_checksum = checksum
                except (
                    OSError,
                    UnicodeDecodeError,
                    json.JSONDecodeError,
                    KeyError,
                    TypeError,
                    ValueError,
                ) as exc:
                    logger.error(f"Integrity check FAILED: malformed audit log {log_file} ({exc})")
                    return False

        logger.info("Audit trail integrity verified")
        return True

    def get_events(self, event_type: AuditEventType = None, limit: int = 100) -> list[dict]:
        """Query recent audit events."""
        if limit <= 0:
            return []
        events = []
        with self._locked():
            log_files = sorted(self.log_dir.glob("audit_*.jsonl"), reverse=True)

            for log_file in log_files:
                with open(log_file) as f:
                    for line in f:
                        stripped = line.strip()
                        if not stripped:
                            continue
                        event = json.loads(stripped)
                        if event_type is None or event["event_type"] == event_type.value:
                            events.append(event)
                        if len(events) >= limit:
                            return events
        return events


# Global singleton
audit_trail = AuditTrail()
