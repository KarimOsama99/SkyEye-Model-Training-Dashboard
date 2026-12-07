"""Live timing configuration for the sensing + identity pipeline.

Every number that decides *when* something happens lives here, so it can be changed from the
dashboard while the server runs (no restart) and is validated before it is applied.

Two kinds of knobs, and the difference matters:

* **features** - what the model sees (window length, resample grid, EMA). Changing these changes
  the meaning of every feature vector, so a model trained under one setting is not valid under
  another. `signature()` captures them; identity.py stores it with the model and refuses to make
  identity decisions when it no longer matches (the data is never touched - just retrain).
* **decision / calibration / alarm** - post-processing and session timing. Safe to change live.

The file is written atomically and only after validation passes, so a bad edit can never leave a
half-broken config on disk.
"""
from __future__ import annotations

import json
import os
import threading

DEFAULTS = {
    "features": {
        "win_sec": 3.5,          # analysis window; recorded windows are exactly this long
        "grid_hz": 16.0,         # resample rate of every link onto a common time grid
        "warmup_steps": 12,      # samples dropped so the EMA baseline is settled
        "ema_alpha": 0.05,       # moving-baseline adaptation rate
        "motion_smooth": 0.7,    # smoothing of the motion index
        "thr_k": 4.0,            # motion threshold = mean + k * std of the empty room
        "min_thr": 0.35,         # floor for that threshold
    },
    "decision": {
        "hop_sec": 0.5,          # how often the engine re-evaluates
        "id_win": 10,            # votes kept for the identity decision
        "id_min_win": 5,         # votes required before deciding at all
        "known_frac": 0.50,      # share of known votes needed to name someone
        "stranger_frac": 0.25,   # share of known votes at/below which it is a stranger
        "min_person_share": 0.52,  # winner's share of the vote needed to commit to a name
        "enter_confirm": 3,      # consecutive occupied ticks to confirm entry
        "exit_confirm": 5,       # consecutive empty ticks to confirm exit
        "known_confirm": 3,      # consecutive decisions to announce a name
        "switch_confirm": 6,     # consecutive decisions to switch between two known people
        "stranger_confirm": 4,   # consecutive decisions to raise the stranger alarm
        "revoke_confirm": 6,     # consecutive decisions to clear a stranger alarm
        "max_stale_sec": 3.0,    # reuse a cached per-link window this long when a link stalls
    },
    "calibration": {
        "empty_sec": 15,
        "static_sec": 10,
        "moving_sec": 15,
        "both_sec": 18,
        "empty_lead_sec": 8,     # countdown before an EMPTY phase
        "lead_sec": 5,           # countdown before any other phase
        "rounds": 3,             # rounds per guided session
        "settle_start_sec": 0.5,  # trimmed from the start of a recording
        "settle_end_sec": 0.3,    # trimmed from the end of a recording
    },
    "alarm": {
        "blink_ms": 400,         # LED blink half-period
        "keepalive_sec": 1.5,    # re-send the alarm command this often
        "failsafe_sec": 10,      # board returns to its own colour after this silence
        "max_alarm_sec": 60,     # worst case: stop alarming after this long
    },
}

# group -> key -> (min, max, is_int, human label)
SPEC = {
    "features": {
        "win_sec": (1.5, 8.0, False, "analysis window (s)"),
        "grid_hz": (8.0, 30.0, False, "resample rate (Hz)"),
        "warmup_steps": (4, 40, True, "EMA warm-up samples"),
        "ema_alpha": (0.01, 0.5, False, "EMA adaptation rate"),
        "motion_smooth": (0.0, 0.95, False, "motion smoothing"),
        "thr_k": (1.0, 10.0, False, "motion threshold k·σ"),
        "min_thr": (0.05, 2.0, False, "motion threshold floor"),
    },
    "decision": {
        "hop_sec": (0.2, 1.5, False, "evaluation interval (s)"),
        "id_win": (3, 40, True, "identity votes kept"),
        "id_min_win": (2, 40, True, "identity votes required"),
        "known_frac": (0.2, 1.0, False, "known-vote share"),
        "stranger_frac": (0.0, 0.9, False, "stranger-vote share"),
        "min_person_share": (0.3, 1.0, False, "winner vote share"),
        "enter_confirm": (1, 20, True, "entry confirmations"),
        "exit_confirm": (1, 20, True, "exit confirmations"),
        "known_confirm": (1, 20, True, "name confirmations"),
        "switch_confirm": (1, 20, True, "identity switch confirmations"),
        "stranger_confirm": (1, 20, True, "stranger confirmations"),
        "revoke_confirm": (1, 20, True, "alarm-clear confirmations"),
        "max_stale_sec": (0.5, 10.0, False, "stale link reuse (s)"),
    },
    "calibration": {
        "empty_sec": (5, 120, False, "EMPTY phase (s)"),
        "static_sec": (5, 120, False, "STATIC phase (s)"),
        "moving_sec": (5, 120, False, "MOVING phase (s)"),
        "both_sec": (5, 120, False, "BOTH phase (s)"),
        "empty_lead_sec": (0, 30, False, "EMPTY countdown (s)"),
        "lead_sec": (0, 30, False, "phase countdown (s)"),
        "rounds": (1, 20, True, "rounds per session"),
        "settle_start_sec": (0.0, 3.0, False, "start trim (s)"),
        "settle_end_sec": (0.0, 3.0, False, "end trim (s)"),
    },
    "alarm": {
        "blink_ms": (100, 2000, True, "LED blink half-period (ms)"),
        "keepalive_sec": (0.5, 10.0, False, "alarm keepalive (s)"),
        "failsafe_sec": (3, 60, False, "board failsafe (s)"),
        "max_alarm_sec": (10, 600, False, "max continuous alarm (s)"),
    },
}

GROUPS = ("features", "decision", "calibration", "alarm")

_lock = threading.Lock()
_cfg: dict | None = None


def defaults() -> dict:
    return {g: dict(v) for g, v in DEFAULTS.items()}


def _coerce(group: str, key: str, value):
    lo, hi, is_int, _ = SPEC[group][key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{group}.{key} must be a number")
    v = float(value)
    if v != v:  # NaN
        raise ValueError(f"{group}.{key} must be a number")
    if is_int:
        if abs(v - round(v)) > 1e-9:
            raise ValueError(f"{group}.{key} must be a whole number")
        v = int(round(v))
    if v < lo or v > hi:
        raise ValueError(f"{group}.{key} must be between {lo} and {hi} (got {value})")
    return v


def validate(raw: dict) -> tuple[dict, list[str]]:
    """Return (normalised config, errors). Missing keys fall back to the current/default value."""
    base = _cfg if _cfg is not None else defaults()
    out = {g: dict(base[g]) for g in GROUPS}
    errors: list[str] = []
    if not isinstance(raw, dict):
        return out, ["body must be a JSON object of timing groups"]
    for group, values in raw.items():
        if group not in out:
            errors.append(f"unknown group '{group}'")
            continue
        if not isinstance(values, dict):
            errors.append(f"group '{group}' must be an object")
            continue
        for key, value in values.items():
            if key not in SPEC[group]:
                errors.append(f"unknown knob '{group}.{key}'")
                continue
            try:
                out[group][key] = _coerce(group, key, value)
            except ValueError as e:
                errors.append(str(e))

    # Coupled constraints: individually valid values can still be nonsense together.
    f, d, c, a = out["features"], out["decision"], out["calibration"], out["alarm"]
    if d["hop_sec"] > f["win_sec"] / 2:
        errors.append("decision.hop_sec must be at most half of features.win_sec "
                      f"(hop {d['hop_sec']}s > window {f['win_sec']}s / 2)")
    if d["id_min_win"] > d["id_win"]:
        errors.append("decision.id_min_win cannot exceed decision.id_win")
    if d["stranger_frac"] >= d["known_frac"]:
        errors.append("decision.stranger_frac must be below decision.known_frac")
    if a["failsafe_sec"] < a["keepalive_sec"] * 2:
        errors.append("alarm.failsafe_sec must be at least twice alarm.keepalive_sec")
    samples = f["win_sec"] * f["grid_hz"]
    if not (24 <= samples <= 240):
        errors.append(f"features.win_sec × features.grid_hz must stay between 24 and 240 "
                      f"samples per window (got {samples:.0f})")
    if c["settle_start_sec"] + c["settle_end_sec"] >= min(c["static_sec"], c["moving_sec"], c["empty_sec"]):
        errors.append("calibration trims are longer than the shortest phase")
    return out, errors


def signature(cfg: dict | None = None) -> str:
    """Fingerprint of the feature-affecting knobs: a model trained under another one is stale."""
    cfg = cfg or get()
    f = cfg["features"]
    return (f"{f['win_sec']:.3f}|{f['grid_hz']:.3f}|{f['warmup_steps']}|"
            f"{f['ema_alpha']:.4f}|{f['motion_smooth']:.3f}|{f['thr_k']:.3f}|{f['min_thr']:.3f}")


def effective_seconds(cfg: dict | None = None) -> dict:
    """Translate count-based knobs into the wall-clock time they actually take."""
    cfg = cfg or get()
    f, d = cfg["features"], cfg["decision"]
    hop = d["hop_sec"]
    warm = f["warmup_steps"] / max(f["grid_hz"], 1e-6)
    window = f["win_sec"] + warm
    return {
        "tick": hop,
        "vote_window": d["id_win"] * hop,
        "vote_min": d["id_min_win"] * hop,
        "enter": d["enter_confirm"] * hop,
        "exit": d["exit_confirm"] * hop,
        "known_confirm": d["known_confirm"] * hop,
        "stranger_confirm": d["stranger_confirm"] * hop,
        "switch_confirm": d["switch_confirm"] * hop,
        "revoke_confirm": d["revoke_confirm"] * hop,
        # Time from someone walking in to a committed decision (the number people care about).
        "response_known": window + d["id_min_win"] * hop + d["known_confirm"] * hop,
        "response_stranger": window + d["id_min_win"] * hop + d["stranger_confirm"] * hop,
        "response_exit": d["exit_confirm"] * hop,
    }


def public_spec() -> dict:
    """Ranges and labels for the dashboard: {group: {key: {min, max, int, label}}}."""
    return {g: {k: {"min": lo, "max": hi, "int": is_int, "label": label}
                for k, (lo, hi, is_int, label) in SPEC[g].items()}
            for g in GROUPS}


def load(path: str) -> dict:
    global _cfg
    with _lock:
        raw = {}
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    raw = json.load(f)
            except Exception as e:  # a corrupt file must not stop the server
                print(f"timing: could not read {path} ({e!r}); using defaults", flush=True)
                raw = {}
        cfg = defaults()
        for group in GROUPS:
            values = raw.get(group) if isinstance(raw, dict) else None
            if isinstance(values, dict):
                for key, value in values.items():
                    if key in SPEC[group]:
                        try:
                            cfg[group][key] = _coerce(group, key, value)
                        except ValueError:
                            pass
        _cfg = cfg
        return {g: dict(cfg[g]) for g in GROUPS}


def save(path: str, cfg: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def get() -> dict:
    global _cfg
    if _cfg is None:
        _cfg = defaults()
    with _lock:
        return {g: dict(_cfg[g]) for g in GROUPS}


def set_config(raw: dict, path: str) -> tuple[dict | None, list[str]]:
    """Validate, persist and publish. Returns (new config, errors); nothing changes on errors."""
    global _cfg
    with _lock:
        cfg, errors = validate(raw)
        if errors:
            return None, errors
        save(path, cfg)
        _cfg = cfg
        return {g: dict(cfg[g]) for g in GROUPS}, []
