"""Recipient history for real-time scoring.

The offline ``build_features`` function sees the whole timeline at once. A
scoring service sees one transaction at a time, so it keeps the same history in
memory: a compact snapshot of every recipient seen up to a cutoff step, plus the
updates received since the service started. Each transaction is scored with the
history *before* it and then added to that history, which reproduces the
offline rule that equal steps are ordered by arrival.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

LOOKBACK = 23
_ACCOUNT_PATTERN = re.compile(r"[CM]\d{1,17}")


def _hash_account(name: str) -> int:
    digest = hashlib.blake2b(name.encode("utf-8"), digest_size=8).digest()
    # Hashed keys are negative so they never collide with the numeric encoding.
    return -(int.from_bytes(digest, "big") & ((1 << 62) - 1)) - 1


def encode_account(name: str) -> int:
    """Map an account name such as ``C1231006815`` to a stable 64-bit key."""
    if _ACCOUNT_PATTERN.fullmatch(name):
        return int(name[1:]) * 2 + (name[0] == "M")
    return _hash_account(name)


def encode_accounts(names: pd.Series) -> np.ndarray:
    """Vectorised ``encode_account`` for a column of account names."""
    names = names.astype("string")
    if names.isna().any():
        raise ValueError("Account names must be present")
    regular = names.str.fullmatch(_ACCOUNT_PATTERN.pattern).to_numpy(dtype=bool)
    keys = np.empty(len(names), dtype=np.int64)
    if regular.any():
        values = names[regular]
        keys[regular] = values.str.slice(1).astype("int64").to_numpy() * 2 + (
            values.str.slice(0, 1) == "M"
        ).to_numpy(dtype=np.int64)
    for index in np.flatnonzero(~regular):
        keys[index] = _hash_account(names.iloc[index])
    return keys


class RecipientHistory:
    """Recipient counts and recent receipt steps, updated in arrival order.

    The snapshot is kept in sorted numpy arrays (about 35 MB for 2.5 million
    recipients); only the transactions received after the snapshot live in
    Python dictionaries. ``reset`` drops those updates.
    """

    def __init__(self, keys, counts, last_seen, recent_keys, recent_steps, last_step):
        order = np.argsort(keys, kind="stable")
        self._keys = np.asarray(keys, dtype=np.int64)[order]
        if len(self._keys) > 1 and (np.diff(self._keys) == 0).any():
            raise ValueError("Snapshot keys must be unique")
        self._counts = np.asarray(counts, dtype=np.int32)[order]
        self._last_seen = np.asarray(last_seen, dtype=np.int16)[order]
        self.snapshot_step = int(last_step)
        recent_keys = np.asarray(recent_keys, dtype=np.int64)
        recent_steps = np.asarray(recent_steps, dtype=np.int16)
        order = np.lexsort((recent_steps, recent_keys))
        self._recent_keys = recent_keys[order]
        self._recent_steps = recent_steps[order]
        self.reset()

    # ------------------------------------------------------------------ build
    @classmethod
    def from_transactions(cls, transactions: pd.DataFrame) -> "RecipientHistory":
        """Summarise every receipt in a chronological frame (all types)."""
        steps = transactions["step"].to_numpy(dtype=np.int64)
        if len(steps) and (np.diff(steps) < 0).any():
            raise ValueError("Transactions must be in chronological order")
        if len(steps) and steps[-1] > np.iinfo(np.int16).max:
            raise ValueError("Steps above 32767 are not supported by the snapshot format")
        keys = encode_accounts(transactions["nameDest"])
        last_step = int(steps[-1]) if len(steps) else -1
        unique, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
        last_seen = np.full(len(unique), -1, dtype=np.int64)
        np.maximum.at(last_seen, inverse, steps)
        recent = steps >= last_step - LOOKBACK
        return cls(unique, counts, last_seen, keys[recent], steps[recent], last_step)

    @classmethod
    def load(cls, path: str | Path) -> "RecipientHistory":
        with np.load(path) as data:
            return cls(
                data["keys"], data["counts"], data["last_seen"],
                data["recent_keys"], data["recent_steps"], int(data["last_step"]),
            )

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            keys=self._keys,
            counts=self._counts,
            last_seen=self._last_seen,
            recent_keys=self._recent_keys,
            recent_steps=self._recent_steps,
            last_step=np.int64(self.snapshot_step),
        )

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Discard every update received since the snapshot."""
        self.last_step = self.snapshot_step
        self.updates = 0
        self._new_recipients = 0
        self._extra_counts: dict[int, int] = {}
        self._extra_last: dict[int, int] = {}
        self._extra_recent: dict[int, list[int]] = {}

    @property
    def recipients(self) -> int:
        return len(self._keys) + self._new_recipients

    def _base(self, key: int) -> tuple[int, int]:
        index = int(np.searchsorted(self._keys, key))
        if index < len(self._keys) and self._keys[index] == key:
            return int(self._counts[index]), int(self._last_seen[index])
        return 0, -1

    def _snapshot_window(self, key: int, step: int) -> int:
        low = int(np.searchsorted(self._recent_keys, key, side="left"))
        high = int(np.searchsorted(self._recent_keys, key, side="right"))
        if low == high:
            return 0
        steps = self._recent_steps[low:high]
        return int(((steps >= step - LOOKBACK) & (steps <= step)).sum())

    def _prune(self, step: int) -> None:
        for key in [key for key, steps in self._extra_recent.items() if steps[-1] < step - LOOKBACK]:
            del self._extra_recent[key]

    # ---------------------------------------------------------------- scoring
    def features(self, step: int, name_dest: str, *, update: bool = True) -> dict:
        """History features for one transaction, then record it if ``update``."""
        if step < 0:
            raise ValueError("step must be nonnegative")
        if update and step < self.last_step:
            raise ValueError(
                f"step {step} arrives after step {self.last_step}; history must be chronological"
            )
        key = encode_account(name_dest)
        base_count, base_last = self._base(key)
        prior = base_count + self._extra_counts.get(key, 0)
        previous = self._extra_last.get(key, base_last)
        in_window = self._snapshot_window(key, step)
        recent = self._extra_recent.get(key)
        if recent:
            in_window += sum(1 for value in recent if step - LOOKBACK <= value <= step)
        result = {
            "dest_prior_count": prior,
            "is_new_dest": int(prior == 0),
            "dest_steps_since_last": float(step - previous) if prior else np.nan,
            "dest_recv_24h": in_window,
        }
        if update:
            if step // 24 != self.last_step // 24:
                self._prune(step)
            if prior == 0:
                self._new_recipients += 1
            self._extra_counts[key] = self._extra_counts.get(key, 0) + 1
            self._extra_last[key] = step
            if recent is None:
                self._extra_recent[key] = [step]
            else:
                if recent[0] < step - LOOKBACK:
                    recent[:] = [value for value in recent if value >= step - LOOKBACK]
                recent.append(step)
            self.last_step = step
            self.updates += 1
        return result


def transaction_features(transactions: pd.DataFrame, history: RecipientHistory, *,
                         update: bool = True, context_columns=()) -> pd.DataFrame:
    """Online counterpart of ``build_features`` for rows arriving in order."""
    steps = transactions["step"].to_numpy(dtype=np.int64)
    if update and len(steps):
        if (np.diff(steps) < 0).any():
            raise ValueError("Rows in a batch must be in chronological order")
        if steps[0] < history.last_step:
            raise ValueError(
                f"Batch starts at step {steps[0]} but history is already at step {history.last_step}"
            )
    amount = transactions["amount"].to_numpy(dtype=np.float64, na_value=np.nan)
    if np.isinf(amount).any() or (amount < 0).any():
        raise ValueError("amount must be finite and nonnegative when present")
    hour_angle = steps % 24 * (2 * np.pi / 24)
    history_rows = [
        history.features(int(step), str(name), update=update)
        for step, name in zip(steps.tolist(), transactions["nameDest"].tolist())
    ]
    history_frame = pd.DataFrame(history_rows, index=transactions.index,
                                 columns=["dest_prior_count", "is_new_dest",
                                          "dest_steps_since_last", "dest_recv_24h"])
    features = pd.DataFrame(
        {
            "amount_log": np.log1p(amount),
            "type": transactions["type"].to_numpy(),
            "hour_sin": np.sin(hour_angle),
            "hour_cos": np.cos(hour_angle),
        },
        index=transactions.index,
    )
    features = pd.concat([features, history_frame.astype({
        "dest_prior_count": np.int64, "is_new_dest": np.int8, "dest_recv_24h": np.int64,
    })], axis=1)
    for name in context_columns:
        features[name] = transactions[name].to_numpy()
    return features
