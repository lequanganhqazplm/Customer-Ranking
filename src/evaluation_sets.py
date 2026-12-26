"""Stable, shared identifiers for evaluation cohorts."""

import hashlib
import json
from pathlib import Path
from contextlib import contextmanager

RANK_ORDER = ("Diamond", "Gold", "Silver", "Bronze")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = PROJECT_ROOT / "outputs" / "metrics" / "evaluation_set_registry.json"
LEGACY_IDS = {
    "d7a7397e032aaab2": "ES01",
    "376a39f573ea8df9": "ES02",
    "5a734f7f4cd1dd19": "ES03",
}


def evaluation_set_fingerprint(customer_ids, thresholds=None):
    """Fingerprint test membership plus the rank-label convention and cutoffs."""
    normalized = sorted(str(value) for value in customer_ids)
    contract = {
        "target": "FutureSpend",
        "rank_order": list(RANK_ORDER),
        "rule": "positive spend: Diamond >= q85, Gold >= q50, otherwise Silver; zero/nonpositive: Bronze",
        "threshold_rule": "q50/q85 fitted from train positive FutureSpend only; fixed four-rank mapping",
        "thresholds": None if thresholds is None else {
            "q50": float(thresholds.q50 if hasattr(thresholds, "q50") else thresholds["q50"]),
            "q85": float(thresholds.q85 if hasattr(thresholds, "q85") else thresholds["q85"]),
        },
    }
    payload = json.dumps({"customer_ids": normalized, "label_contract": contract}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _membership_fingerprint(customer_ids):
    values = json.dumps(sorted(str(value) for value in customer_ids), separators=(",", ":"))
    return hashlib.sha256(values.encode("utf-8")).hexdigest()


@contextmanager
def _registry_lock():
    lock_path = REGISTRY_PATH.with_suffix(REGISTRY_PATH.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as stream:
        stream.seek(0)
        if stream.read(1) == b"":
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            import msvcrt
        except ImportError:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        else:
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def evaluation_set_id(customer_ids, thresholds=None):
    """Return the registered ES code for a cohort, allocating the next code once."""
    normalized_ids = sorted(str(value) for value in customer_ids)
    fingerprint = evaluation_set_fingerprint(normalized_ids, thresholds)
    membership = _membership_fingerprint(normalized_ids)
    with _registry_lock():
        if REGISTRY_PATH.exists():
            registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        else:
            registry = {"version": 1, "sets": []}
        for item in registry.get("sets", []):
            if item.get("fingerprint") == fingerprint:
                return item["evaluation_set_id"]
        if thresholds is None:
            matches = [item for item in registry.get("sets", []) if item.get("membership_fingerprint") == membership]
            if len(matches) == 1:
                return matches[0]["evaluation_set_id"]
            legacy_hash = hashlib.sha256("\n".join(normalized_ids).encode("utf-8")).hexdigest()[:16]
            if legacy_hash in LEGACY_IDS:
                return LEGACY_IDS[legacy_hash]
        next_number = max((int(item["evaluation_set_id"][2:]) for item in registry.get("sets", []) if str(item.get("evaluation_set_id", "")).startswith("ES") and str(item["evaluation_set_id"])[2:].isdigit()), default=0) + 1
        code = f"ES{next_number:02d}"
        registry.setdefault("sets", []).append({"evaluation_set_id": code, "fingerprint": fingerprint, "membership_fingerprint": membership})
        temporary = REGISTRY_PATH.with_suffix(REGISTRY_PATH.suffix + ".tmp")
        temporary.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(REGISTRY_PATH)
        return code

