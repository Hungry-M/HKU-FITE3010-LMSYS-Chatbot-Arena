"""Durable decisions for the Qwen R pilot, written by its coordinating process."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def strategy_records(output):
    path = output / "strategy-checkpoints.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def save_strategy(output, *, stage, protocol, event, progress, evidence, decision, reason, next_action):
    records = strategy_records(output)
    identity = {"stage": stage, "protocol": protocol, "event": event, "progress": progress}
    for entry in reversed(records):
        if all(entry[field] == value for field, value in identity.items()):
            return entry
    entry = {
        **identity, "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "evidence": evidence, "decision": decision, "reason": reason, "next_action": next_action,
    }
    # The coordinator is the sole writer. Replace the entire small file so a
    # crash cannot leave a partial record or destroy earlier decisions.
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=output, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            for record in [*records, entry]:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(output / "strategy-checkpoints.jsonl")
    finally:
        temporary.unlink(missing_ok=True)
    return entry


def segment_evidence(progress, before, wall_seconds, limit):
    added = sum(gpu["committed"] - prior["committed"] for gpu, prior in zip(progress, before, strict=True))
    remaining = sum(gpu["expected"] - gpu["committed"] for gpu in progress)
    rate = added / wall_seconds if added and wall_seconds > 0 else None
    if rate is None and not remaining:
        elapsed = max(gpu["inference_seconds"] for gpu in progress)
        # A recovered complete shard has inference timings but no reliable wall clock.
        rate = sum(gpu["committed"] for gpu in progress) / elapsed if elapsed > 0 else None
    # Target a 15-minute segment, with an even cap so the GPUs get equal limits.
    suggested = max(2, min(512, 2 * int(rate * 900 / 2))) if rate else limit
    return {
        "new_pairs": added, "remaining_pairs": remaining, "wall_seconds": wall_seconds,
        "pairs_per_second": rate, "rate_uses_inference_time_only": not added and rate is not None,
        "segment_limit": limit, "recommended_next_limit": suggested,
        "estimated_remaining_seconds": remaining / rate if rate else None,
    }


def screen_decision(report):
    losses = {name: entry["log_loss"] for name, entry in report["strategies"].items()}
    if losses["blind"] < min(losses["fixed"], losses["blind_shuffled"]):
        if losses["automatic"] > losses["blind"]:
            return ("review_router_boundary_cases",
                    "Blind routing beats both controls and automatic routing trails blind routing.")
        return ("retain_routing_signal",
                "Blind routing beats both controls. A future automatic candidate needs independent audit.")
    return ("run_reread_pilot", "Blind routing did not beat both fixed and shuffled controls.")
