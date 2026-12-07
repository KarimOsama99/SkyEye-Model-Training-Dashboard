"""Person identification, co-presence (BOTH), stranger detection, and LED alarm engine.

Ports the MATLAB pipeline (csi_identity_dashboard_v4_fixed.m) onto the 9-link
ESP32-S3 mesh in wifi-sensing-kit, adding:
- Uniform time-grid resampling across links with different packet rates
- Per-link EMA moving-baseline filter + empty-room shape deviation (static person detector)
- Stage 1: Presence / Activity Random Forest (EMPTY / STATIC / MOVING)
- Stage 2: Fisher-ranked Identity Random Forest + Centroid Distance Gate (known / BOTH / STRANGER)
- Stage 3: Debounced voting & security state machine (logicStep) + physical UDP LED alarm
- Optional per-node zone attribution when two registered individuals are separated across nodes
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import os
import shutil
import socket
import struct
import threading
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier

WIN_SEC = 3.5
N_GRID = 56                 # 16 Hz uniform grid over WIN_SEC
GRID_HZ = N_GRID / WIN_SEC
HOP_SEC = 0.5
MIN_FRAMES = 6
MAX_STALE_SEC = 3.0

WARMUP_STEPS = 12
# Recorded windows always start after WARMUP_STEPS of EMA warm-up; the live window must be
# warmed the same way, otherwise every live feature sits a fixed distance off the centroids
# and the identity gate never opens (observed: distance ratio pinned just above 1.0).
WARM_SEC = WARMUP_STEPS / GRID_HZ
EMA_ALPHA = 0.05
MOTION_SMOOTH = 0.7
THR_K = 4.0
MIN_THR = 0.35

N_PRES_SEL = 24             # Fisher-selected features across links for presence
N_ID_SEL = 60               # Fisher-selected features across links for identity
N_TREES = 150
MIN_LEAF = 3

THR_PCT = 95.0
DIST_MARGIN = 1.15

ID_WIN = 10
ID_MIN_WIN = 5
KNOWN_FRAC = 0.50
STRANGER_FRAC = 0.25
MIN_PERSON_SHARE = 0.52
KNOWN_CONFIRM = 3
SWITCH_CONFIRM = 6
STRANGER_CONFIRM = 6
REVOKE_CONFIRM = 6
ENTER_CONFIRM = 3
EXIT_CONFIRM = 5

LED_CTRL_PORT = 5006
LED_CTRL_MAGIC = 0xC5110099
ALARM_KEEPALIVE = 1.5   # re-send the alarm while it is on, so the board failsafe never trips
MAX_ALARM = 60.0        # never alarm forever: give up after this long and log it
ALARM_BLINK_MS = 400    # LED blink half-period, pushed to the boards in the control packet
ALARM_FAILSAFE = 10     # seconds of silence after which a board returns to its own colour

CLASS_EMPTY = 1
CLASS_STATIC = 2
CLASS_MOVING = 3
CLASS_NAMES = {CLASS_EMPTY: "EMPTY", CLASS_STATIC: "STATIC", CLASS_MOVING: "MOVING"}

# Recording trims (seconds), live-configurable; see kit/timing.py.
SETTLE_START = 0.5
SETTLE_END = 0.3
N_PRES_HIST = 5         # presence votes averaged before a class is shown
PRES_CONFIRM = 2        # consecutive agreeing ticks needed to change the activity class


def apply_timing(cfg: dict) -> None:
    """Re-point the module constants at a validated timing config (called on every live change).

    The engine reads these as module globals inside its functions, so rebinding them here makes
    the new timing take effect on the next tick without restarting anything.
    """
    global WIN_SEC, N_GRID, GRID_HZ, HOP_SEC, MAX_STALE_SEC, WARM_SEC
    global WARMUP_STEPS, EMA_ALPHA, MOTION_SMOOTH, THR_K, MIN_THR
    global ID_WIN, ID_MIN_WIN, KNOWN_FRAC, STRANGER_FRAC, MIN_PERSON_SHARE
    global KNOWN_CONFIRM, SWITCH_CONFIRM, STRANGER_CONFIRM, REVOKE_CONFIRM
    global ENTER_CONFIRM, EXIT_CONFIRM, SETTLE_START, SETTLE_END, ALARM_KEEPALIVE, MAX_ALARM
    global ALARM_BLINK_MS, ALARM_FAILSAFE

    f, d, c, a = cfg["features"], cfg["decision"], cfg["calibration"], cfg["alarm"]
    WIN_SEC = float(f["win_sec"])
    N_GRID = max(8, int(round(WIN_SEC * float(f["grid_hz"]))))
    GRID_HZ = N_GRID / WIN_SEC
    WARMUP_STEPS = int(f["warmup_steps"])
    WARM_SEC = WARMUP_STEPS / GRID_HZ
    EMA_ALPHA = float(f["ema_alpha"])
    MOTION_SMOOTH = float(f["motion_smooth"])
    THR_K = float(f["thr_k"])
    MIN_THR = float(f["min_thr"])

    HOP_SEC = float(d["hop_sec"])
    ID_WIN = int(d["id_win"])
    ID_MIN_WIN = int(d["id_min_win"])
    KNOWN_FRAC = float(d["known_frac"])
    STRANGER_FRAC = float(d["stranger_frac"])
    MIN_PERSON_SHARE = float(d["min_person_share"])
    ENTER_CONFIRM = int(d["enter_confirm"])
    EXIT_CONFIRM = int(d["exit_confirm"])
    KNOWN_CONFIRM = int(d["known_confirm"])
    SWITCH_CONFIRM = int(d["switch_confirm"])
    STRANGER_CONFIRM = int(d["stranger_confirm"])
    REVOKE_CONFIRM = int(d["revoke_confirm"])
    MAX_STALE_SEC = float(d["max_stale_sec"])

    SETTLE_START = float(c["settle_start_sec"])
    SETTLE_END = float(c["settle_end_sec"])
    ALARM_KEEPALIVE = float(a["keepalive_sec"])
    MAX_ALARM = float(a["max_alarm_sec"])
    ALARM_BLINK_MS = int(a["blink_ms"])
    ALARM_FAILSAFE = int(a["failsafe_sec"])


def feature_signature() -> str:
    """Fingerprint of the knobs that define what a feature vector *is* (not how it is judged)."""
    return (f"{WIN_SEC:.3f}|{N_GRID}|{WARMUP_STEPS}|{EMA_ALPHA:.4f}|"
            f"{MOTION_SMOOTH:.3f}|{THR_K:.3f}|{MIN_THR:.3f}")


def resample_frames(t_arr: np.ndarray, amp_arr: np.ndarray, t0: float, t1: float, n_steps: int) -> np.ndarray | None:
    """Resample (N, 52) frames in [t0, t1] onto n_steps uniform timestamps."""
    if len(t_arr) == 0:
        return None
    mask = (t_arr >= t0 - 0.5) & (t_arr <= t1 + 0.05)
    if mask.sum() < MIN_FRAMES:
        return None
    ts = t_arr[mask]
    amps = amp_arr[mask]
    if len(ts) > 1 and np.any(np.diff(ts) < 0):
        order = np.argsort(ts)
        ts, amps = ts[order], amps[order]
    grid = np.linspace(t0, t1, n_steps)
    # Vectorized linear interpolation across all 52 subcarriers
    idx = np.searchsorted(ts, grid, side="right") - 1
    idx = np.clip(idx, 0, len(ts) - 1)
    nxt = np.clip(idx + 1, 0, len(ts) - 1)
    dt = ts[nxt] - ts[idx]
    w = np.where(dt > 1e-9, (grid - ts[idx]) / np.where(dt > 1e-9, dt, 1.0), 0.0)
    w = np.clip(w, 0.0, 1.0)[:, None]
    out = amps[idx] * (1.0 - w) + amps[nxt] * w
    return out.astype(np.float32)


def prepare_stream(frames: np.ndarray, alpha: float = EMA_ALPHA, smooth: float = MOTION_SMOOTH) -> tuple[np.ndarray, np.ndarray]:
    """Run frame-by-frame EMA moving-baseline removal and smoothed motion index."""
    t_len, n_sc = frames.shape
    d_out = np.zeros((t_len, n_sc), dtype=np.float32)
    m_out = np.zeros(t_len, dtype=np.float32)
    if t_len == 0:
        return d_out, m_out
    base = frames[0].copy()
    ms = 0.0
    for i in range(t_len):
        x = frames[i]
        d = x - base
        a = max(alpha, 1.0 / (i + 1))
        base = (1.0 - a) * base + a * x
        m = float(np.abs(d).mean())
        ms = m if i == 0 else (smooth * ms + (1.0 - smooth) * m)
        d_out[i] = d
        m_out[i] = ms
    return d_out, m_out


def shape_dev(seg: np.ndarray, ref_shape: np.ndarray) -> float:
    sh = seg.mean(axis=0)
    sh = sh / (sh.mean() + 1e-6)
    return float(np.abs(sh - ref_shape).mean())


def extract_link_presence(seg: np.ndarray, dw: np.ndarray, mw: np.ndarray,
                          ref_shape: np.ndarray, ref_dev0: float, thr: float) -> np.ndarray:
    """Presence/activity features for one link (110 features, matching MATLAB + filter cues)."""
    sd = seg.std(axis=0)
    md = np.abs(np.diff(seg, axis=0)).mean(axis=0)
    sd_d = float(dw.std(axis=0).mean())
    md_d = float(np.abs(np.diff(dw, axis=0)).mean())
    m_rel = mw / (thr + 1e-6)
    s_dev = shape_dev(seg, ref_shape) / (ref_dev0 + 1e-6)
    return np.concatenate([
        sd, md,
        np.array([sd.mean(), md.mean(), np.median(md), sd_d, md_d,
                  float(m_rel.mean()), float(m_rel.max()), float(m_rel.std()), s_dev], dtype=np.float32)
    ]).astype(np.float32)


def extract_link_id(seg: np.ndarray, dw: np.ndarray, mw: np.ndarray,
                    ref_shape: np.ndarray, ref_dev0: float, thr: float) -> np.ndarray:
    """Identity features for one link (278 features): profile, raw std/diff, FFT cadence, filtered std/diff, shape/motion."""
    g = float(np.abs(seg).mean()) + 1e-6
    mu_raw = seg.mean(axis=0)
    mu = (mu_raw - mu_raw.mean()) / g
    sd = seg.std(axis=0) / g
    md = np.abs(np.diff(seg, axis=0)).mean(axis=0) / g
    s0 = seg - mu_raw[None, :]
    fft_mag = np.abs(np.fft.rfft(s0, axis=0))[1:17].mean(axis=1)
    fft_mag = fft_mag / (fft_mag.sum() + 1e-6)
    sd_d = dw.std(axis=0) / g
    md_d = np.abs(np.diff(dw, axis=0)).mean(axis=0) / g
    s_dev = shape_dev(seg, ref_shape) / (ref_dev0 + 1e-6)
    m_rel = float(mw.mean()) / (thr + 1e-6)
    return np.concatenate([
        mu, sd, md, fft_mag, sd_d, md_d,
        np.array([s_dev, m_rel], dtype=np.float32)
    ]).astype(np.float32)


def fisher_score(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    mu = X.mean(axis=0)
    num = np.zeros(X.shape[1], dtype=np.float64)
    den = np.zeros(X.shape[1], dtype=np.float64)
    for c in np.unique(y):
        xc = X[y == c]
        nc = len(xc)
        if nc == 0:
            continue
        num += nc * (xc.mean(axis=0) - mu) ** 2
        den += nc * xc.var(axis=0)
    return num / (den + 1e-9)


def wilson_ci(k: int, n: float) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    z = 1.96
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / den
    h = z * np.sqrt(max(0.0, p * (1.0 - p) / n + z * z / (4.0 * n * n))) / den
    return float(max(0.0, c - h) * 100.0), float(min(1.0, c + h) * 100.0)


@dataclass
class LiveLinkFilter:
    base: np.ndarray | None = None
    ms: float = 0.0
    n: int = 0
    buf: deque = field(default_factory=lambda: deque(maxlen=N_GRID))
    last_t: float = 0.0

    def step(self, x: np.ndarray, t: float) -> tuple[np.ndarray, float]:
        self.n += 1
        if self.base is None:
            self.base = x.copy()
        d = x - self.base
        a = max(EMA_ALPHA, 1.0 / self.n)
        self.base = (1.0 - a) * self.base + a * x
        m = float(np.abs(d).mean())
        self.ms = m if self.n == 1 else (MOTION_SMOOTH * self.ms + (1.0 - MOTION_SMOOTH) * m)
        self.buf.append((t, d, self.ms))
        self.last_t = t
        return d, self.ms


def vote_decision(hist: list[tuple[np.ndarray, bool]], class_names: list[str]) -> tuple[str, float]:
    if len(hist) < ID_MIN_WIN:
        return "IDENTIFYING", 0.0
    known_flags = [1.0 if k else 0.0 for _, k in hist]
    fk = float(np.mean(known_flags))
    if fk <= STRANGER_FRAC:
        return "STRANGER", 0.0
    if fk < KNOWN_FRAC:
        return "IDENTIFYING", 0.0
    known_scores = np.array([sc for sc, k in hist if k], dtype=np.float64)
    if len(known_scores) == 0:
        return "IDENTIFYING", 0.0
    ms = known_scores.mean(axis=0)
    tot = float(ms.sum())
    if tot <= 0:
        return "IDENTIFYING", 0.0
    k = int(np.argmax(ms))
    conf = float(ms[k] / tot)
    if conf >= MIN_PERSON_SHARE:
        return class_names[k], conf
    return "IDENTIFYING", conf


class LogicState:
    """Debounced occupancy, identity, stranger alarm, and event log state machine."""

    def __init__(self, class_names: list[str]):
        self.class_names = list(class_names)
        self.init = False
        self.occ = False
        self.occ_cnt = 0
        self.empty_cnt = 0
        self.entry_time: float | None = None
        self.entry_count = 0
        self.stranger_count = 0
        self.alarm = False
        self.alarm_since = 0.0
        self.visit_stranger = False
        self.id_hist: deque = deque(maxlen=ID_WIN)
        self.announced = ""
        self.dec_cand = ""
        self.dec_count = 0
        self.id_conf = 0.0
        self.last_event = "SYSTEM READY"
        self.events: deque = deque(maxlen=40)

    def _log(self, msg: str, now: float):
        ts = time.strftime("%H:%M:%S", time.localtime(now))
        entry = f"{ts} | {msg}"
        self.events.appendleft(entry)
        self.last_event = msg

    def reset_id(self):
        self.id_hist.clear()
        self.announced = ""
        self.dec_cand = ""
        self.dec_count = 0
        self.id_conf = 0.0
        self.visit_stranger = False

    def step(self, cls: int, scores: np.ndarray, known: bool, now: float) -> str:
        """Advance one prediction tick. Returns '', 'ON', or 'OFF' when alarm changes."""
        alarm_evt = ""
        occ_now = (cls != CLASS_EMPTY)

        # A stuck alarm is worse than a missed one: never blink forever.
        if self.alarm and self.alarm_since and (now - self.alarm_since) > MAX_ALARM:
            self.alarm = False
            alarm_evt = "OFF"
            self._log(f"ALARM TIMEOUT AFTER {int(now - self.alarm_since)}s", now)

        if not self.init:
            self.init = True
            if occ_now:
                self.occ = True
                self.entry_time = now
                self._log("AREA OCCUPIED AT STARTUP", now)

        if occ_now:
            self.occ_cnt += 1
            self.empty_cnt = 0
        else:
            self.empty_cnt += 1
            self.occ_cnt = 0

        if not self.occ and self.occ_cnt >= ENTER_CONFIRM:
            self.occ = True
            self.entry_count += 1
            self.entry_time = now
            self._log("PERSON ENTERED - IDENTIFYING", now)
        elif self.occ and self.empty_cnt >= EXIT_CONFIRM:
            who = self.announced or "UNIDENTIFIED"
            dur = int(max(0.0, now - (self.entry_time or now)))
            self._log(f"EXITED - {who} ({dur // 60:02d}:{dur % 60:02d})", now)
            if self.alarm:
                self.alarm = False
                self.alarm_since = 0.0
                alarm_evt = "OFF"
                self._log("ALARM STOPPED - AREA EMPTY", now)
            self.reset_id()
            self.occ = False
            self.entry_time = None

        if not self.occ and not occ_now:
            self.id_hist.clear()
            self.dec_cand = ""
            self.dec_count = 0

        if occ_now and len(self.class_names) > 0:
            self.id_hist.append((scores.copy(), bool(known)))
            dec, conf = vote_decision(list(self.id_hist), self.class_names)
            if conf > 0:
                self.id_conf = conf

            if dec == self.dec_cand:
                self.dec_count += 1
            else:
                self.dec_cand = dec
                self.dec_count = 1

            if self.occ and dec != "IDENTIFYING" and dec != self.announced:
                if dec == "STRANGER":
                    need = STRANGER_CONFIRM
                elif not self.announced:
                    need = KNOWN_CONFIRM
                elif self.announced == "STRANGER":
                    need = REVOKE_CONFIRM
                else:
                    need = SWITCH_CONFIRM

                if self.dec_count >= need:
                    prev = self.announced
                    self.announced = dec
                    if dec == "STRANGER":
                        self.alarm = True
                        self.alarm_since = now
                        alarm_evt = "ON"
                        if not self.visit_stranger:
                            self.stranger_count += 1
                            self.visit_stranger = True
                        self._log("STRANGER DETECTED - LED ALARM ON", now)
                    elif prev == "STRANGER":
                        self.alarm = False
                        self.alarm_since = 0.0
                        alarm_evt = "OFF"
                        self._log(f"ALARM CANCELLED - IDENTIFIED {dec}", now)
                    elif not prev:
                        self._log(f"IDENTIFIED: {dec}", now)
                    else:
                        self._log(f"IDENTITY CHANGED: {prev} -> {dec}", now)
        return alarm_evt


class LedAlarmClient:
    """Sends lightweight UDP LED control packets to ESP32-S3 boards on port 5006."""

    def __init__(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._last_sent = 0.0
        self._last_mode = 0
        self._test_until = 0.0

    def trigger_test(self, secs: float = 4.0):
        self._test_until = time.time() + secs

    def sync(self, active: bool, ips: list[str], now: float):
        want_alarm = active or (now < self._test_until)
        mode = 1 if want_alarm else 0
        if mode != self._last_mode or (want_alarm and now - self._last_sent >= ALARM_KEEPALIVE):
            pkt = struct.pack("<IBBBBHB", LED_CTRL_MAGIC, mode,
                              160 if want_alarm else 0, 0, 0,
                              ALARM_BLINK_MS, ALARM_FAILSAFE)
            for ip in ips:
                if ip:
                    try:
                        self._sock.sendto(pkt, (ip, LED_CTRL_PORT))
                    except OSError:
                        pass
            self._last_mode = mode
            self._last_sent = now


class IdentityEngine:
    """Calibration recorder, trainer, and live inference engine for person identity + BOTH co-presence."""

    def __init__(self, path: str):
        self.path = path
        self.lock = threading.Lock()
        self.people: list[str] = ["Ahmed", "Mohamed"]
        self.ids: list[str] | None = None
        # items: list of {"label": str, "kind": "EMPTY"|"STATIC"|"MOVING"|"BOTH",
        #                 "pid": str, "round": int, "links": dict[link_key, np.ndarray(T, 52)]}
        self.items: list[dict] = []
        self.rec: dict | None = None
        self.model: dict | None = None
        self.filters: dict[str, LiveLinkFilter] = {}
        self.pres_hist: deque = deque(maxlen=5)
        self.pres_cand = CLASS_EMPTY
        self.pres_cnt = 0
        self.pres_cls = CLASS_EMPTY
        self.logic: LogicState | None = None
        self.led = LedAlarmClient()
        self.last_est: dict | None = None
        self.stale = False          # model trained under a different feature timing
        self._last_eval = 0.0
        self._last_seg: dict[str, tuple[float, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._load()

    def _load(self):
        if not os.path.exists(self.path):
            return
        try:
            d = np.load(self.path, allow_pickle=True)
            self.people = json.loads(str(d["people"]))
            ids_arr = [str(x) for x in d["ids"]]
            self.ids = ids_arr if ids_arr else None
            self.items = list(d["items"])
            if self.items and self.ids:
                self._train_locked()
        except Exception as e:
            print(f"identity load error: {e!r}", flush=True)

    def save(self):
        tmp = self.path + ".tmp.npz"
        np.savez(
            tmp,
            people=json.dumps(self.people),
            ids=np.array(self.ids or [], dtype=str),
            items=np.array(self.items, dtype=object),
        )
        os.replace(tmp, self.path)

    def backup(self, keep: int = 30) -> str | None:
        """Snapshot the dataset next to it, keeping the newest `keep` copies.

        Recording sessions are expensive to reproduce, and the user asked for a copy after every
        recording plus a manual one - so this runs on every finalise as well as on demand.
        """
        if not os.path.exists(self.path):
            return None
        folder = os.path.join(os.path.dirname(self.path) or ".", "backups")
        os.makedirs(folder, exist_ok=True)
        # Millisecond suffix: recordings can finish within the same second, and a name collision
        # would silently overwrite the previous backup.
        stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
        dst = os.path.join(folder, f"identity-{stamp}.npz")
        shutil.copy2(self.path, dst)
        copies = sorted(f for f in os.listdir(folder) if f.startswith("identity-") and f.endswith(".npz"))
        for name in copies[:-keep]:
            try:
                os.remove(os.path.join(folder, name))
            except OSError:
                pass
        return dst

    def backups(self) -> list[dict]:
        folder = os.path.join(os.path.dirname(self.path) or ".", "backups")
        if not os.path.isdir(folder):
            return []
        out = []
        for name in sorted(os.listdir(folder), reverse=True):
            if name.startswith("identity-") and name.endswith(".npz"):
                full = os.path.join(folder, name)
                try:
                    out.append({"name": name, "bytes": os.path.getsize(full),
                                "mtime": os.path.getmtime(full)})
                except OSError:
                    pass
        return out

    def set_people(self, people: list[str]) -> str | None:
        cleaned = []
        for p in people:
            name = str(p).strip()
            if name and name.upper() not in ("EMPTY", "STRANGER", "BOTH", "IDENTIFYING") and name not in cleaned:
                cleaned.append(name)
        if len(cleaned) < 2:
            return "need at least 2 distinct person names"
        with self.lock:
            # Renaming or reordering must never destroy recordings: every past session is
            # expensive to redo, and the user explicitly asked for the data to be kept.
            if cleaned != self.people:
                self.people = cleaned
                if self.items and self.ids:
                    try:
                        self._train_locked()
                    except Exception as e:
                        print(f"identity retrain after rename: {e}", flush=True)
                else:
                    self.save()
        return None

    def _max_round(self) -> int:
        return max((int(it.get("round", 0)) for it in self.items), default=0)

    def _max_session(self) -> int:
        return max((int(it.get("session", 0)) for it in self.items), default=0)

    def start_record(self, kind: str, pid: str, seconds: float, rnd: int | None, active_ids: list[str],
                     min_ids: list[str], session: int | None = None) -> str | None:
        kind = kind.upper()
        if kind not in ("EMPTY", "STATIC", "MOVING", "BOTH"):
            return f"unknown kind {kind}"
        with self.lock:
            if self.rec is not None:
                return "a recording is already in progress"
            if not active_ids:
                return "no links are streaming yet"
            if self.ids and not set(self.ids) <= set(min_ids):
                missing = sorted(set(self.ids) - set(min_ids))
                return (f"links used for calibration are not streaming ({', '.join(missing)}); "
                        "power those boards before adding more recordings")
            self.ids = self.ids or sorted(active_ids)
            now = time.time()
            # A new round is a new evaluation block; never reuse an existing number, otherwise a
            # later session would contaminate the train/validation split of the earlier one.
            rnd = int(rnd) if rnd else (self._max_round() + 1)
            sess = int(session) if session else (self._max_session() + 1)
            self.rec = {
                "kind": kind,
                "pid": pid,
                "round": rnd,
                "session": sess,
                "start": now,
                "until": now + float(seconds),
                "seconds": float(seconds),
                "buffers": {k: ([], []) for k in self.ids},
            }
        return None

    def feed_frame(self, link_key: str, amp: np.ndarray, now: float):
        with self.lock:
            if self.rec and link_key in self.rec["buffers"]:
                ts, amps = self.rec["buffers"][link_key]
                ts.append(now)
                amps.append(amp)

    def cancel_record(self):
        with self.lock:
            self.rec = None

    def reset_counters(self):
        with self.lock:
            if self.logic:
                self.logic.entry_count = 0
                self.logic.stranger_count = 0
                self.logic.events.clear()
                self.logic._log("COUNTERS RESET", time.time())

    def undo_last(self):
        with self.lock:
            self.rec = None
            if self.items:
                self.items.pop()
                self.save()
                try:
                    self._train_locked()
                except Exception:
                    self.model = None

    def clear(self, round_num: int | None = None):
        with self.lock:
            self.rec = None
            if round_num is not None:
                self.items = [it for it in self.items if it["round"] != int(round_num)]
            else:
                self.items = []
                self.ids = None
            self.model = None
            self.logic = None
            self.last_est = None
            self.save()
            if self.items and self.ids:
                try:
                    self._train_locked()
                except Exception:
                    pass

    def _finalize_record_locked(self, now: float):
        rec = self.rec
        self.rec = None
        if not rec or not self.ids:
            return
        # Trim a settling margin from both ends (long recordings only, so short phases survive).
        t0 = rec["start"] + (SETTLE_START if rec["seconds"] >= 6.0 else 0.0)
        t1 = min(now, rec["until"]) - (SETTLE_END if rec["seconds"] >= 6.0 else 0.0)
        if t1 <= t0 + 1.5:
            t0, t1 = rec["start"], min(now, rec["until"])
        n_steps = max(N_GRID + WARMUP_STEPS + 4, int(round((t1 - t0) * (N_GRID / WIN_SEC))))
        link_seqs: dict[str, np.ndarray] = {}
        for k in self.ids:
            ts, amps = rec["buffers"][k]
            if len(ts) < MIN_FRAMES:
                return
            seq = resample_frames(np.array(ts, dtype=np.float64), np.array(amps, dtype=np.float32), t0, t1, n_steps)
            if seq is None or seq.shape[0] < N_GRID + WARMUP_STEPS:
                return
            link_seqs[k] = seq
        self.items.append({
            "kind": rec["kind"],
            "pid": rec["pid"],
            "round": rec["round"],
            "session": rec.get("session", rec["round"]),
            "ts": float(rec["start"]),
            "links": link_seqs,
        })
        self.save()
        try:
            self.backup()
        except Exception as e:
            print(f"identity backup failed: {e}", flush=True)
        try:
            self._train_locked()
        except Exception as e:
            print(f"identity train pending: {e}", flush=True)

    def _build_filters_ref(self, empty_items: list[dict]) -> dict[str, dict]:
        ref = {}
        for k in self.ids:
            all_e = np.concatenate([it["links"][k] for it in empty_items], axis=0)
            sh = all_e.mean(axis=0)
            ref_shape = (sh / (sh.mean() + 1e-6)).astype(np.float32)
            ms_list = []
            dev_list = []
            for it in empty_items:
                seq = it["links"][k]
                _, ms = prepare_stream(seq)
                if len(ms) > WARMUP_STEPS:
                    ms_list.append(ms[WARMUP_STEPS:])
                for w in range(WARMUP_STEPS, len(seq) - N_GRID + 1, 4):
                    dev_list.append(shape_dev(seq[w:w + N_GRID], ref_shape))
            ms_all = np.concatenate(ms_list) if ms_list else np.array([0.1])
            mu_m = float(ms_all.mean())
            sd_m = float(ms_all.std())
            thr = max(MIN_THR, mu_m + THR_K * sd_m)
            ref_dev0 = max(float(np.median(dev_list)) if dev_list else 0.05, 1e-4)
            ref[k] = {"ref_shape": ref_shape, "ref_dev0": ref_dev0, "thr": thr, "mu_m": mu_m, "sd_m": sd_m}
        return ref

    def _build_dataset(self, items: list[dict], ref: dict[str, dict], step: int = 4):
        xp_list, xi_list, y_pres, y_id, rounds = [], [], [], [], []
        per_node_x: dict[str, list[np.ndarray]] = {}
        per_node_y: dict[str, list[str]] = {}
        per_node_r: dict[str, list[int]] = {}
        nodes = sorted({k.split(">")[1] for k in self.ids if ">" in k})

        for it in items:
            # Align window count to shortest link sequence in this item
            min_len = min(len(it["links"][k]) for k in self.ids)
            if min_len < WARMUP_STEPS + N_GRID:
                continue
            streams = {k: prepare_stream(it["links"][k][:min_len]) for k in self.ids}
            cls_pres = CLASS_EMPTY if it["kind"] == "EMPTY" else (CLASS_STATIC if it["kind"] == "STATIC" else CLASS_MOVING)
            for w in range(WARMUP_STEPS, min_len - N_GRID + 1, step):
                e = w + N_GRID
                p_parts, i_parts = [], []
                node_parts: dict[str, list[np.ndarray]] = {n: [] for n in nodes}
                for k in self.ids:
                    seg = it["links"][k][w:e]
                    dw, mw = streams[k][0][w:e], streams[k][1][w:e]
                    rk = ref[k]
                    p_parts.append(extract_link_presence(seg, dw, mw, rk["ref_shape"], rk["ref_dev0"], rk["thr"]))
                    id_vec = extract_link_id(seg, dw, mw, rk["ref_shape"], rk["ref_dev0"], rk["thr"])
                    i_parts.append(id_vec)
                    rx = k.split(">")[1] if ">" in k else ""
                    if rx in node_parts:
                        node_parts[rx].append(id_vec)
                xp_list.append(np.concatenate(p_parts))
                xi_list.append(np.concatenate(i_parts))
                y_pres.append(cls_pres)
                y_id.append(it["pid"])
                rounds.append(it["round"])
                if it["kind"] != "EMPTY" and it["pid"] in self.people:
                    for n in nodes:
                        if node_parts[n]:
                            per_node_x.setdefault(n, []).append(np.concatenate(node_parts[n]))
                            per_node_y.setdefault(n, []).append(it["pid"])
                            per_node_r.setdefault(n, []).append(it["round"])

        return (
            np.array(xp_list, dtype=np.float32),
            np.array(xi_list, dtype=np.float32),
            np.array(y_pres, dtype=np.int32),
            np.array(y_id, dtype=object),
            np.array(rounds, dtype=np.int32),
            {n: (np.array(per_node_x[n], dtype=np.float32), np.array(per_node_y[n], dtype=object))
             for n in per_node_x if len(set(per_node_y[n])) >= 2},
        )

    def train(self) -> str | None:
        with self.lock:
            try:
                self._train_locked()
                return None
            except Exception as e:
                return str(e)

    def _train_locked(self):
        if not self.ids or not self.items:
            self.model = None
            return
        empty_items = [it for it in self.items if it["kind"] == "EMPTY"]
        occ_items = [it for it in self.items if it["kind"] != "EMPTY"]
        if not empty_items:
            raise ValueError("need at least one EMPTY recording")
        occ_pids = sorted({it["pid"] for it in occ_items})
        if len(occ_pids) < 2:
            raise ValueError("need recordings for at least 2 people (or 1 person + BOTH)")

        rounds_all = sorted({it["round"] for it in self.items})
        ref = self._build_filters_ref(empty_items)
        XP, XI, YP, YI, R, per_node = self._build_dataset(self.items, ref)
        if len(XP) < 12:
            raise ValueError("not enough windows recorded yet")

        # Presence evaluation
        pres_acc = None
        pres_kind = "same_session"
        if len(rounds_all) >= 2:
            te_r = rounds_all[-1]
            tr_m, te_m = R != te_r, R == te_r
            if len(set(YP[tr_m])) >= 2 and te_m.any():
                # Build reference without test round for honest presence evaluation
                empty_tr = [it for it in empty_items if it["round"] != te_r] or empty_items
                ref_e = self._build_filters_ref(empty_tr)
                XPe, _, YPe, _, Re, _ = self._build_dataset(self.items, ref_e)
                tr_e, te_e = Re != te_r, Re == te_r
                f_p = fisher_score(XPe[tr_e], YPe[tr_e])
                p_sel_e = np.argsort(f_p)[::-1][:min(N_PRES_SEL, XPe.shape[1])]
                rf_pe = RandomForestClassifier(n_estimators=N_TREES, min_samples_leaf=MIN_LEAF, random_state=42, n_jobs=-1)
                rf_pe.fit(XPe[tr_e][:, p_sel_e], YPe[tr_e])
                pres_acc = float((rf_pe.predict(XPe[te_e][:, p_sel_e]) == YPe[te_e]).mean() * 100.0)
                pres_kind = "across_rounds"

        f_p_all = fisher_score(XP, YP)
        p_sel = np.argsort(f_p_all)[::-1][:min(N_PRES_SEL, XP.shape[1])]
        pres_model = RandomForestClassifier(n_estimators=N_TREES, min_samples_leaf=MIN_LEAF, random_state=42, n_jobs=-1)
        pres_model.fit(XP[:, p_sel], YP)

        # Identity splits (round-wise when >= 3 rounds, 2-round split, or time split)
        occ_mask = YP != CLASS_EMPTY
        occ_rounds = sorted({int(r) for r in R[occ_mask]})
        id_classes = [p for p in self.people if p in occ_pids]
        if "BOTH" in occ_pids:
            id_classes.append("BOTH")

        if len(occ_rounds) >= 3:
            va_r, te_r = occ_rounds[-2], occ_rounds[-1]
            tr_i = occ_mask & (R < va_r)
            va_i = occ_mask & (R == va_r)
            te_i = occ_mask & (R == te_r)
            id_kind = "across_rounds"
        elif len(occ_rounds) == 2:
            tr_i = occ_mask & (R == occ_rounds[0])
            va_i = occ_mask & (R == occ_rounds[1])
            te_i = va_i
            id_kind = "two_rounds"
        else:
            tr_i = np.zeros(len(YI), dtype=bool)
            va_i = np.zeros(len(YI), dtype=bool)
            te_i = np.zeros(len(YI), dtype=bool)
            for c in id_classes:
                idx = np.where(occ_mask & (YI == c))[0]
                n = len(idx)
                if n <= 2:
                    tr_i[idx[0]] = True
                    va_i[idx[-1]] = True
                    te_i[idx[-1]] = True
                else:
                    k1 = max(1, int(n * 0.6))
                    k2 = max(k1 + 1, min(n - 1, int(n * 0.8)))
                    tr_i[idx[:k1]] = True
                    va_i[idx[k1:k2]] = True
                    te_i[idx[k2:]] = True
            if not va_i.any():
                va_i = tr_i.copy()
            if not te_i.any():
                te_i = va_i.copy()
            id_kind = "same_session"

        # Feature selection on training split only
        f_id = fisher_score(XI[tr_i], YI[tr_i])
        id_sel = np.argsort(f_id)[::-1][:min(N_ID_SEL, XI.shape[1])]
        XS = XI[:, id_sel]

        eval_rf = RandomForestClassifier(n_estimators=N_TREES, min_samples_leaf=MIN_LEAF, random_state=42, n_jobs=-1)
        eval_rf.fit(XS[tr_i], YI[tr_i])

        cent = np.zeros((len(id_classes), len(id_sel)), dtype=np.float64)
        for k, cname in enumerate(id_classes):
            rows = XS[tr_i & (YI == cname)]
            cent[k] = rows.mean(axis=0) if len(rows) else XS[occ_mask & (YI == cname)].mean(axis=0)
        cls_to_idx = {c: i for i, c in enumerate(id_classes)}
        tr_idx = np.array([cls_to_idx[c] for c in YI[tr_i]], dtype=np.int32)
        res = XS[tr_i] - cent[tr_idx]
        sdw = np.sqrt((res ** 2).mean(axis=0)) + 1e-6

        thr_p = np.zeros(len(id_classes), dtype=np.float64)
        for k, cname in enumerate(id_classes):
            vrows = XS[va_i & (YI == cname)]
            if len(vrows) == 0:
                vrows = XS[tr_i & (YI == cname)]
            if len(vrows) == 0:
                # The class only exists in the held-out round - exactly what happens when a new
                # person is added later. Fall back to every row of that class so the gate still
                # has a threshold instead of crashing on an empty percentile.
                vrows = XS[occ_mask & (YI == cname)]
            if len(vrows) == 0:
                thr_p[k] = 1.0
                continue
            dv = np.sqrt((((vrows - cent[k]) / sdw) ** 2).mean(axis=1))
            thr_p[k] = np.percentile(dv, THR_PCT) * DIST_MARGIN

        va_probs = self._rf_scores(eval_rf, XS[va_i], id_classes)
        mx_v = va_probs.max(axis=1)
        pr_v = np.array([id_classes[i] for i in va_probs.argmax(axis=1)], dtype=object)
        ok_v = pr_v == YI[va_i]
        thr_conf = float(np.clip(np.percentile(mx_v[ok_v], 10), 0.45, 0.65)) if ok_v.any() else 0.50

        # Evaluate on test split
        te_probs = self._rf_scores(eval_rf, XS[te_i], id_classes)
        te_pred = np.array([id_classes[i] for i in te_probs.argmax(axis=1)], dtype=object)
        te_true = YI[te_i]
        id_acc = float((te_pred == te_true).mean() * 100.0) if len(te_true) else 0.0
        per_class = {
            c: float((te_pred[te_true == c] == c).mean() * 100.0) if (te_true == c).any() else None
            for c in id_classes
        }
        confusion = {
            c: {q: int(((te_true == c) & (te_pred == q)).sum()) for q in id_classes}
            for c in id_classes
        }
        te_rat = np.array([self._nearest_ratio(x, cent, sdw, thr_p) for x in XS[te_i]])
        known_t = (te_rat <= 1.0) & (te_probs.max(axis=1) >= thr_conf)
        false_reject = float((~known_t).mean() * 100.0) if len(known_t) else 0.0
        n_eff = max(1.0, len(te_true) * 4.0 / N_GRID)
        ci_lo, ci_hi = wilson_ci(int(round((id_acc / 100.0) * n_eff)), n_eff)

        # Final identity model on ALL occupied rounds
        full_rf = RandomForestClassifier(n_estimators=N_TREES, min_samples_leaf=MIN_LEAF, random_state=42, n_jobs=-1)
        full_rf.fit(XS[occ_mask], YI[occ_mask])
        for k, cname in enumerate(id_classes):
            rows = XS[occ_mask & (YI == cname)]
            if len(rows):
                cent[k] = rows.mean(axis=0)

        # Lightweight per-node single-person models for spatial zone attribution
        node_models = {}
        single_people = [p for p in self.people if p in occ_pids]
        if len(single_people) >= 2:
            for nid, (nx, ny) in per_node.items():
                nf = fisher_score(nx, ny)
                nsel = np.argsort(nf)[::-1][:min(30, nx.shape[1])]
                nrf = RandomForestClassifier(n_estimators=80, min_samples_leaf=3, random_state=42, n_jobs=-1)
                nrf.fit(nx[:, nsel], ny)
                node_models[nid] = {"rf": nrf, "sel": nsel, "classes": single_people}

        self.model = {
            "ref": ref,
            "p_sel": p_sel,
            "pres_model": pres_model,
            "id_sel": id_sel,
            "id_model": full_rf,
            "id_classes": id_classes,
            "cent": cent,
            "sdw": sdw,
            "thr_p": thr_p,
            "thr_conf": thr_conf,
            "node_models": node_models,
            "metrics": {
                "pres_acc": pres_acc,
                "pres_kind": pres_kind,
                "id_acc": id_acc,
                "id_kind": id_kind,
                "id_ci": [ci_lo, ci_hi],
                "per_class": per_class,
                "confusion": confusion,
                "false_reject_pct": false_reject,
                "rounds": len(rounds_all),
                "has_both": "BOTH" in id_classes,
            },
            "sig": feature_signature(),
        }
        self.stale = False
        self.logic = LogicState(id_classes)
        self.filters = {k: LiveLinkFilter() for k in self.ids}
        self.pres_hist.clear()

    @staticmethod
    def _rf_scores(rf: RandomForestClassifier, X: np.ndarray, class_order: list[str]) -> np.ndarray:
        raw = rf.predict_proba(X)
        out = np.zeros((len(X), len(class_order)), dtype=np.float64)
        cls_list = list(rf.classes_)
        for j, cname in enumerate(class_order):
            if cname in cls_list:
                out[:, j] = raw[:, cls_list.index(cname)]
        return out

    @staticmethod
    def _nearest_ratio(x: np.ndarray, cent: np.ndarray, sdw: np.ndarray, thr_p: np.ndarray) -> float:
        diff = (cent - x[None, :]) / sdw[None, :]
        d = np.sqrt((diff ** 2).mean(axis=1))
        return float(np.min(d / (thr_p + 1e-9)))

    def tick(self, now: float, links: dict, nodes: dict):
        """Called every 0.5 s by server.py: advance active recording and live inference."""
        with self.lock:
            if self.rec and now >= self.rec["until"]:
                self._finalize_record_locked(now)
            elif self.rec is not None:
                self.led.sync(False, [n.ip for n in nodes.values() if n.ip], now)
                return

            if not self.model or not self.ids:
                self.led.sync(False, [n.ip for n in nodes.values() if n.ip], now)
                return

            # The model's features were built with different timing (window/grid/EMA). Refuse to
            # name anyone rather than answer from a model that no longer means the same thing -
            # and never touch the recordings: they are still valid for the next training run.
            if self.model.get("sig") and self.model["sig"] != feature_signature():
                self.stale = True
                self.led.sync(False, [n.ip for n in nodes.values() if n.ip], now)
                self.last_est = {
                    "zone_status": "RECALIBRATE",
                    "activity": "UNKNOWN",
                    "pres_conf": 0.0,
                    "who": "-",
                    "announced": "",
                    "id_conf": 0.0,
                    "scores": {},
                    "known_gate": False,
                    "dist_ratio": None,
                    "motion_ratio": 0.0,
                    "alarm": False,
                    "entry_count": 0,
                    "stranger_count": 0,
                    "duration_sec": 0,
                    "last_event": "TIMING CHANGED - RETRAIN REQUIRED",
                    "events": list(self.logic.events) if self.logic else [],
                    "zones": {},
                    "stale": True,
                }
                return
            self.stale = False

            m = self.model
            ref = m["ref"]
            p_parts, i_parts = [], []
            node_parts: dict[str, list[np.ndarray]] = {}
            node_motion: dict[str, list[float]] = {}
            motion_vals = []

            for k in self.ids:
                l = links.get(k)
                seg = dw = mw = None
                if l is not None:
                    with l.lock:
                        t_arr = np.array(l.t, dtype=np.float64)
                        a_arr = np.array(l.amp, dtype=np.float32) if l.amp else np.zeros((0, 52), dtype=np.float32)
                    # Resample the warm-up tail too, then keep only the part that has a settled EMA
                    # baseline — exactly how recorded windows are sliced in _build_dataset().
                    seg_all = resample_frames(t_arr, a_arr, now - WIN_SEC - WARM_SEC, now, N_GRID + WARMUP_STEPS)
                    if seg_all is not None:
                        dw_all, mw_all = prepare_stream(seg_all)
                        seg, dw, mw = seg_all[WARMUP_STEPS:], dw_all[WARMUP_STEPS:], mw_all[WARMUP_STEPS:]
                        self._last_seg[k] = (now, seg, dw, mw)
                        flt = self.filters.setdefault(k, LiveLinkFilter())
                        if len(t_arr) and t_arr[-1] > flt.last_t:
                            flt.step(a_arr[-1], float(t_arr[-1]))
                if seg is None:
                    cached = self._last_seg.get(k)
                    if cached and (now - cached[0]) < MAX_STALE_SEC:
                        _, seg, dw, mw = cached
                    else:
                        return
                rk = ref[k]
                p_parts.append(extract_link_presence(seg, dw, mw, rk["ref_shape"], rk["ref_dev0"], rk["thr"]))
                id_vec = extract_link_id(seg, dw, mw, rk["ref_shape"], rk["ref_dev0"], rk["thr"])
                i_parts.append(id_vec)
                m_ratio = float(mw.mean()) / (rk["thr"] + 1e-6)
                s_ratio = shape_dev(seg, rk["ref_shape"]) / (rk["ref_dev0"] + 1e-6)
                motion_vals.append(m_ratio)
                rx = k.split(">")[1] if ">" in k else ""
                if rx:
                    node_parts.setdefault(rx, []).append(id_vec)
                    node_motion.setdefault(rx, []).append(max(m_ratio, 0.5 * s_ratio))

            xp = np.concatenate(p_parts)[m["p_sel"]][None, :]
            p_raw = m["pres_model"].predict_proba(xp)[0]
            p_classes = list(m["pres_model"].classes_)
            p_vec = np.array([p_raw[p_classes.index(c)] if c in p_classes else 0.0 for c in (CLASS_EMPTY, CLASS_STATIC, CLASS_MOVING)])
            self.pres_hist.append(p_vec)
            p_mean = np.mean(self.pres_hist, axis=0)
            pred_cls = int([CLASS_EMPTY, CLASS_STATIC, CLASS_MOVING][int(np.argmax(p_mean))])
            pres_conf = float(np.max(p_mean))
            if pred_cls == self.pres_cand:
                self.pres_cnt += 1
            else:
                self.pres_cand = pred_cls
                self.pres_cnt = 1
            if self.pres_cnt >= 2:
                self.pres_cls = self.pres_cand

            xi = np.concatenate(i_parts)[m["id_sel"]]
            id_classes = m["id_classes"]
            sc = np.zeros(len(id_classes), dtype=np.float64)
            known = False
            ratio = float("inf")
            if self.pres_cls != CLASS_EMPTY:
                sc = self._rf_scores(m["id_model"], xi[None, :], id_classes)[0]
                ratio = self._nearest_ratio(xi, m["cent"], m["sdw"], m["thr_p"])
                known = (ratio <= 1.0) and (float(sc.max()) >= m["thr_conf"])

            self.logic.step(self.pres_cls, sc, known, now)

            # Zone attribution when BOTH (or co-present) is detected
            zones: dict[str, dict] = {}
            for nid, nm in m["node_models"].items():
                if nid in node_parts:
                    nx = np.concatenate(node_parts[nid])[nm["sel"]][None, :]
                    nsc = self._rf_scores(nm["rf"], nx, nm["classes"])[0]
                    best_i = int(np.argmax(nsc))
                    zones[nid] = {
                        "person": nm["classes"][best_i],
                        "score": float(nsc[best_i]),
                        "activity": float(np.mean(node_motion.get(nid, [0.0]))),
                    }

            st = self.logic
            is_known = st.occ and bool(st.announced) and st.announced != "STRANGER"
            if not st.occ:
                zone_status = "NORMAL"
            elif st.alarm:
                zone_status = "INTRUSION"
            elif st.announced == "BOTH":
                zone_status = "CO-PRESENT"
            elif is_known:
                zone_status = "AUTHORIZED"
            else:
                zone_status = "IDENTIFYING"

            # Mean buffered scores for bar display
            if st.occ and st.id_hist:
                bar_scores = np.mean([s for s, _ in st.id_hist], axis=0).tolist()
            else:
                bar_scores = [0.0] * len(id_classes)

            who_display = st.announced or ("..." if st.occ else "-")
            if st.announced == "BOTH":
                who_display = " + ".join(self.people)

            dur = int(max(0.0, now - st.entry_time)) if (st.occ and st.entry_time) else 0
            self.last_est = {
                "zone_status": zone_status,
                "activity": CLASS_NAMES[self.pres_cls],
                "pres_conf": pres_conf,
                "who": who_display,
                "announced": st.announced,
                "id_conf": st.id_conf,
                "scores": dict(zip(id_classes, bar_scores)),
                "known_gate": known,
                "dist_ratio": None if not np.isfinite(ratio) else round(ratio, 3),
                "motion_ratio": float(np.mean(motion_vals)) if motion_vals else 0.0,
                "alarm": st.alarm,
                "entry_count": st.entry_count,
                "stranger_count": st.stranger_count,
                "duration_sec": dur,
                "last_event": st.last_event,
                "events": list(st.events),
                "zones": zones,
            }
            ips = [n.ip for n in nodes.values() if n.ip]
            self.led.sync(st.alarm, ips, now)

    def summary(self) -> dict:
        with self.lock:
            counts: dict[int, dict[str, int]] = {}
            for it in self.items:
                r = it["round"]
                key = f"{it['pid']}:{it['kind']}" if it["kind"] != "EMPTY" else "EMPTY"
                counts.setdefault(r, {})
                counts[r][key] = counts[r].get(key, 0) + 1
            rec_info = None
            if self.rec:
                rec_info = {
                    "kind": self.rec["kind"],
                    "pid": self.rec["pid"],
                    "round": self.rec["round"],
                    "left": max(0.0, self.rec["until"] - time.time()),
                    "frames": min((len(v[0]) for v in self.rec["buffers"].values()), default=0),
                }
            sessions: dict[int, dict] = {}
            for it in self.items:
                sid = int(it.get("session", it.get("round", 0)))
                entry = sessions.setdefault(sid, {"session": sid, "items": 0, "rounds": [], "kinds": {},
                                                  "people": [], "first_ts": it.get("ts")})
                entry["items"] += 1
                if it["round"] not in entry["rounds"]:
                    entry["rounds"].append(it["round"])
                entry["kinds"][it["kind"]] = entry["kinds"].get(it["kind"], 0) + 1
                if it["pid"] not in entry["people"]:
                    entry["people"].append(it["pid"])
            session_list = []
            for sid in sorted(sessions):
                e = sessions[sid]
                e["rounds"].sort()
                session_list.append(e)
            backups = self.backups()
            return {
                "people": self.people,
                "ids": self.ids,
                "counts": counts,
                "n_items": len(self.items),
                "recording": rec_info,
                "trained": self.model is not None,
                "stale": self.stale,
                "sig": feature_signature(),
                "metrics": self.model["metrics"] if self.model else None,
                "est": self.last_est,
                "sessions": session_list,
                "next_round": self._max_round() + 1,
                "next_session": self._max_session() + 1,
                "backups": {"count": len(backups), "latest": backups[0]["name"] if backups else None},
            }
