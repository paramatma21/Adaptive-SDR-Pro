#!/usr/bin/env python3
"""AI modulation controller for the ASDR link (Laptop 1).   PART 6 corrected version.

Model     : Decision Tree / Random Forest from asdr_ai_model.json (UNCHANGED, trained on a Python AWGN
            simulation only, NOT validated on RF hardware).  Per modulation it predicts
            P(>= target_psr = 90 % of the packets of a frame pass CRC) from what Laptop 2 measured BEFORE the
            decision.  It runs here in pure NumPy.  It predicts PACKET reliability of one frame - not
            complete-file success and not transfer time.  File integrity never depends on it: Laptop 2 writes a
            file only when every packet CRC and the SHA-256 match.
Decision  : among the ENABLED modulations, choose the highest-throughput one that is *reliable*:
              model P >= P_MIN   AND   its OWN sounding packets support it (n, pass rate, BER)
              AND every lower modulation's sounding passes AND no receiver clipping (16/64-QAM)
              AND 64-QAM only with a valid pilot Es/N0 AND the modulation is not in cool-down.
            Pilot SNR alone never makes a modulation reliable.  Ranking by bits/symbol is identical to ranking by
            bits/symbol x P among reliable modulations (P >= 0.8 and adjacent bits/symbol ratios >= 1.33).
Policy    : only BPSK and QPSK are selected automatically until 16-QAM / 64-QAM have passed their fixed-modulation
            hardware tests.  Enable them explicitly (enabled_mods=... or env ASDR_AI_ENABLE_MODS="BPSK,QPSK,16QAM").
Statuses  : OK | NO_RELIABLE_MODULATION (measurements fine, nothing qualifies; BPSK is sent as an UNVERIFIED
            fallback) | MEASUREMENT_MISSING | MEASUREMENT_INVALID | MEASUREMENT_STALE | NO_FEEDBACK |
            MODEL_NOT_LOADED.  Only OK and NO_RELIABLE_MODULATION are decisions made by the AI model.
Stability : step up at most `max_step_up` per round, only on a FRESH report, with a dB margin on the model inputs
            (hysteresis), two consecutive qualifying reports before entering 16/64-QAM, and an exponential
            cool-down (3, 6, 12 rounds) on a modulation and everything above it after packet loss.  A frame with
            < 50 % packets passing steps down at once.
Learning  : observe() nudges a per-modulation logit bias using the SAME event the model predicts
            (ok/total >= target_psr).  State is NOT carried over between processes unless explicitly resumed
            (resume_state=True / env ASDR_AI_RESUME_STATE=1); reset_state(), env ASDR_AI_RESET=1 or
            `python asdr_mm_ai.py --reset-state` clear it.
Logging   : <state dir>/ai_decision_log.jsonl: one "decision" record per round (measurements used, P per
            modulation, proposed and selected modulation, status, reason) and one "result" record when the packet
            success of that round arrives.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

import asdr_ai_model as M
import asdr_mm_protocol as P

HERE = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------- documented thresholds
P_MIN = 0.80                    # model probability needed to HOLD a modulation (target packet success is 0.90)
MAX_STEP_UP = 1                 # modulation steps up per round
NO_RELIABLE = "NO_RELIABLE_MODULATION"
DEFAULT_ENABLED = ("BPSK", "QPSK")            # 16-QAM / 64-QAM stay OFF until their hardware tests pass
MODEL_P_CLIP = (0.02, 0.98)     # a 902-sample depth-3 tree cannot justify more confidence than this
UP_MARGIN_DB = 1.5              # a step UP is evaluated with pilot/EVM inputs this many dB lower (hysteresis)
MIN_SOUND_N = 2                 # sounding packets needed before a modulation can be called supported
MIN_SOUND_PASS = {"BPSK": 0.5, "QPSK": 0.75, "16QAM": 1.0, "64QAM": 1.0}
MAX_SOUND_BER = 1e-2            # passing sounding packets imply BER ~ 0; this only catches contradictory reports
CLIP_FRAC_MAX = 1e-3            # fraction of clipped RX samples tolerated before 16/64-QAM is blocked
SNR_SPREAD_MAX_DB = 6.0         # pilot Es/N0 spread between frame repetitions above which no step up is made
MIN_OBS = 5                     # data slots needed before a result changes cool-down or bias
SERIOUS_LOSS = 0.5              # packet success below this: immediate failure
COOLDOWN_BASE, COOLDOWN_MAX = 3, 12
UP_CONFIRM = {"QPSK": 1, "16QAM": 2, "64QAM": 2}   # consecutive fresh qualifying reports before stepping up
MAX_REPORT_AGE = 2              # select() calls a report may be re-used (hold / step down only) before it is discarded
BIAS_MIN, BIAS_MAX, STEP_MAX, FAIL_GAIN = -8.0, 2.0, 1.5, 3.0
STATE_VERSION = 2
STATE_NAME, LOG_NAME = "ai_state.json", "ai_decision_log.jsonl"
ENV_ENABLE, ENV_RESET, ENV_RESUME = "ASDR_AI_ENABLE_MODS", "ASDR_AI_RESET", "ASDR_AI_RESUME_STATE"

OK, ST_NO_RELIABLE = "OK", NO_RELIABLE
ST_MISSING, ST_INVALID, ST_STALE = "MEASUREMENT_MISSING", "MEASUREMENT_INVALID", "MEASUREMENT_STALE"
ST_NOFB, ST_NOMODEL = "NO_FEEDBACK", "MODEL_NOT_LOADED"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _logit(p):
    return math.log(p / (1.0 - p))


def _resolve_enabled(arg):
    """Enabled modulations are always a prefix of BPSK<QPSK<16QAM<64QAM (no skipping a level)."""
    src = arg if arg is not None else os.environ.get(ENV_ENABLE)
    note, names = "", list(DEFAULT_ENABLED)
    if src is not None:
        parts = [s.strip() for s in src.split(",") if s.strip()] if isinstance(src, str) else list(src)
        try:
            names = [P.normalize_mod(x) for x in parts]
        except ValueError as exc:
            names, note = list(DEFAULT_ENABLED), f"invalid enabled-modulation list ignored ({exc})"
    enabled = ["BPSK"]
    for m in P.MODS[1:]:
        if m not in names:
            break
        enabled.append(m)
    extra = [m for m in names if m not in enabled]
    if extra:
        note = (note + " " if note else "") + f"{extra} ignored: every lower modulation must be enabled first"
    return tuple(enabled), note


class ModController:
    def __init__(self, weights: Path | None = None, state_path: Path | None = None, online_lr: float = 0.5,
                 p_min: float = P_MIN, max_step_up: int = MAX_STEP_UP, enabled_mods=None,
                 log_path: Path | None = None, resume_state: bool | None = None, reset_state: bool = False,
                 up_confirm: dict | None = None):
        self.model = None
        self.load_error = None
        try:
            self.model = M.ReliabilityModel.load(Path(weights) if weights else M.MODEL_FILE)
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            self.load_error = f"{type(exc).__name__}: {exc}"
        self.p_min, self.max_step_up = float(p_min), max(1, int(max_step_up))
        self.lr = float(online_lr)
        self.up_confirm = {**UP_CONFIRM, **(up_confirm or {})}
        self.enabled, self.policy_note = _resolve_enabled(enabled_mods)
        self.state_path = Path(state_path) if state_path else None
        self.log_path = Path(log_path) if log_path else (
            self.state_path.with_name(LOG_NAME) if self.state_path else None)
        self.history: list = []
        self.records: list = []
        self.log_error = None
        self._clear_adaptive()
        if reset_state or os.environ.get(ENV_RESET) == "1":
            self.reset_state(delete_log=False)
        elif resume_state or (resume_state is None and os.environ.get(ENV_RESUME) == "1"):
            self._load_state()

    # ------------------------------------------------------------------------------------- state
    def _clear_adaptive(self):
        self.bias = np.zeros(len(P.MODS))
        self.cooldown = {m: 0 for m in P.MODS}
        self.fail_count = {m: 0 for m in P.MODS}
        self.degraded = {m: 0 for m in P.MODS}
        self.up_streak = {m: 0 for m in P.MODS}
        self._last_obs = None            # {"mod","ok","total","frac","success","call"}
        self._bpsk_obs = None            # {"success","call"}
        self._last_p: dict = {}
        self._call = 0
        self._seen_seq = None
        self._seq_age = 0
        self._sess = None
        self._pending = None             # the last decision record (for joining the result)
        self._last_reason = None
        self._last_selected = None
        self._link_override = False

    def reset_state(self, delete_log: bool = False):
        """Forget all adaptive state (bias, cool-downs, failure counts, streaks, observations) and delete the
        state file.  The trained model is never touched."""
        self._clear_adaptive()
        for path, flag in ((self.state_path, True), (self.log_path, delete_log)):
            if path and flag:
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    self._note_io_error(exc)
        self._log({"type": "reset", "delete_log": bool(delete_log)})

    def _save_state(self):
        if not self.state_path:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"version": STATE_VERSION, "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
                                       "sess": self._sess, "bias": [float(b) for b in self.bias],
                                       "cooldown": self.cooldown, "fail_count": self.fail_count}),
                           encoding="utf-8")
            tmp.replace(self.state_path)
        except OSError as exc:
            self._note_io_error(exc)

    def _load_state(self):
        """Only used when resuming explicitly; a state file of another version is ignored."""
        if not (self.state_path and self.state_path.is_file()):
            return
        try:
            s = json.loads(self.state_path.read_text(encoding="utf-8"))
            b = np.array(s["bias"], float)
            if s.get("version") != STATE_VERSION or len(b) != len(P.MODS) or not np.all(np.isfinite(b)):
                return
            self.bias = np.clip(b, BIAS_MIN, BIAS_MAX)
            self._sess = s.get("sess")
            for key in ("cooldown", "fail_count"):
                d = s.get(key, {})
                if isinstance(d, dict):
                    getattr(self, key).update({m: max(0, int(d[m])) for m in P.MODS if m in d})
        except (ValueError, KeyError, TypeError, OSError):
            self._clear_adaptive()

    def _note_io_error(self, exc):
        if self.log_error is None:
            print(f"WARNING: AI log/state not written ({exc}); the controller keeps running.", file=sys.stderr)
        self.log_error = str(exc)

    def _log(self, rec: dict):
        rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **_jsonable(rec)}
        self.records.append(rec)
        del self.records[:-2000]
        if self.log_path:
            try:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, sort_keys=True) + "\n")
            except OSError as exc:
                self._note_io_error(exc)

    # -------------------------------------------------------------------------------- information
    @property
    def loaded(self) -> bool:
        return self.model is not None

    @property
    def target_psr(self) -> float:
        return float(self.model.target_psr) if self.loaded else 0.9

    def describe(self) -> str:
        if not self.loaded:
            return f"AI MODEL NOT LOADED ({self.load_error}) -> safe BPSK fallback, NOT an AI decision"
        m = self.model.spec.get("meta", {})
        return (f"AI model: {self.model.kind}, target packet success {self.model.target_psr:.0%}, "
                f"p_min {self.p_min}, trained on simulation only ({m.get('train_samples', '?')} samples); "
                f"NOT yet validated on RF hardware | automatic selection limited to {'/'.join(self.enabled)}"
                + (f" ({self.policy_note})" if self.policy_note else ""))

    # --------------------------------------------------------------------------------- prediction
    def _probabilities(self, report, meas):
        """(p, p_up): P(modulation meets the packet-success target) per modulation, nominal and with
        UP_MARGIN_DB less pilot/EVM margin (used only to decide a step UP).  Includes the online bias."""
        x = M.feature_vector(report)
        xu = x.copy()
        if meas["pilot"]["valid"]:
            xu[0] -= UP_MARGIN_DB
        for i, m in enumerate(P.MODS):
            e = meas["mods"][m]
            if e["valid"] and e["avail"] and e["evm_db"] is not None:
                xu[1 + i] -= UP_MARGIN_DB
        raw = self.model.predict(np.vstack([x, xu]))
        lo, hi = MODEL_P_CLIP
        out = []
        for row in raw:
            z = np.array([_logit(float(np.clip(v, lo, hi))) for v in row]) + self.bias
            out.append({m: float(1.0 / (1.0 + math.exp(-z[i]))) for i, m in enumerate(P.MODS)})
        return out[0], out[1]

    def predict(self, report: dict | None) -> dict:
        """P(modulation meets the packet-success target) per modulation, incl. the online bias ({} if no model)."""
        if not self.loaded:
            return {}
        return self._probabilities(report, M.extract_measurements(report))[0]

    # ------------------------------------------------------------------------------------ select
    def _result(self, mod, status, reason, ai, reliable, did, extra=None):
        d = {"reason": reason, "p": {}, "ai": bool(ai), "status": status, "reliable": bool(reliable),
             "no_reliable": status == ST_NO_RELIABLE, "decision": NO_RELIABLE if status == ST_NO_RELIABLE else mod,
             "decision_id": did, "enabled": list(self.enabled), "cooldown": dict(self.cooldown),
             "bias": [round(float(b), 4) for b in self.bias]}
        d.update(extra or {})
        self._last_reason, self._last_selected = reason, mod
        self.history.append((mod, d))
        return mod, d

    def _step_down(self, last_mod):
        li = P.MODS.index(last_mod) if last_mod in P.MODS else 0
        return P.MODS[max(0, li - 1)]

    def select(self, report: dict | None, last_mod: str | None = None, last_ok_frac: float | None = None):
        """Returns (modulation, details).  Interface unchanged; details gained status, reliable, proposed,
        p_up, eligible, decision_id, ... (all additive)."""
        self._call += 1
        did = f"d{self._call}"
        last_mod = last_mod if last_mod in P.MODS else None
        li = P.MODS.index(last_mod) if last_mod else 0
        try:
            return self._select(report, last_mod, li, last_ok_frac, did)
        finally:
            for m in P.MODS:                       # cool-down counts rounds in which the modulation was blocked
                if self.cooldown[m] > 0:
                    self.cooldown[m] -= 1
            self._save_state()

    def _select(self, report, last_mod, li, last_ok_frac, did):
        base = {"last_mod": last_mod, "media": (report or {}).get("kind") if isinstance(report, dict) else None}
        if not self.loaded:
            mod, d = self._result("BPSK", ST_NOMODEL, "AI MODEL NOT LOADED: safe BPSK fallback (not an AI decision)",
                                  False, False, did)
            self._log({"type": "decision", "decision_id": did, "selected": mod, "status": ST_NOMODEL,
                       "reason": d["reason"], **base})
            return mod, d
        # an external caller that never used observe(): honour a serious loss it reports
        if self._last_obs is None and last_ok_frac is not None and last_mod:
            self._apply_outcome(last_mod, float(last_ok_frac), MIN_OBS)
        meas = M.extract_measurements(report)
        # ---- freshness of this report object (the link re-passes the same report if no new one arrived)
        age = 0
        if meas["report_ok"]:
            if meas["seq"] is not None and meas["seq"] == self._seen_seq:
                self._seq_age += 1
            else:
                self._seen_seq, self._seq_age = meas["seq"], 0
            age = self._seq_age
            if meas["sess"] and self._sess and meas["sess"] != self._sess:
                self._clear_adaptive_for_new_session()
            if meas["sess"]:
                self._sess = meas["sess"]
        summary = self._summary(meas, age)

        def finish(mod, status, reason, ai, reliable, extra=None, reset_streak=True):
            if reset_streak:
                self.up_streak = {m: 0 for m in P.MODS}
            mod, d = self._result(mod, status, reason, ai, reliable, did, {"report_age": age, "issues": meas["issues"],
                                                                         **(extra or {})})
            self._pending = {"decision_id": did, "selected": mod, "status": status, "reason": reason, "last_mod": last_mod}
            self._log({"type": "decision", "decision_id": did, "call": self._call, "last_mod": last_mod,
                       "selected": mod, "proposed": d.get("proposed"), "status": status, "reason": reason,
                       "ai_decision": bool(ai), "reliable": bool(reliable), "p": d.get("p"), "p_up": d.get("p_up"),
                       "eligible": d.get("eligible"), "measurements": summary, "cooldown": dict(self.cooldown),
                       "bias": d["bias"], "enabled": list(self.enabled), "report_age": age})
            return mod, d

        # ---- no usable report at all
        if not meas["report_ok"]:
            if last_mod is None:
                return finish("BPSK", ST_NOFB, "no feedback yet: safe BPSK (unverified - nothing measured)", False, False)
            return finish(self._step_down(last_mod), ST_NOFB, "no usable feedback report: step down one level",
                          False, False)
        if age > MAX_REPORT_AGE:
            return finish(self._step_down(last_mod) if last_mod else "BPSK", ST_STALE,
                          f"report re-used for {age} rounds: discarded, step down", False, False)
        if meas["n_measured"] == 0:
            st = ST_INVALID if meas["invalid_count"] else ST_MISSING
            why = ("measurements invalid (" + "; ".join(meas["issues"][:3]) + ")" if st == ST_INVALID
                   else "no sounding measurement available for any modulation")
            return finish("BPSK", st, f"{why}: BPSK fallback (unverified, not an AI decision)", False, False)

        # ---- normal evaluation
        p, p_up = self._probabilities(report, meas)
        last = self._fresh_obs(last_mod)
        degraded_hold = bool(last and last["total"] >= MIN_OBS and last["frac"] < self.target_psr)
        h = meas["health"]
        clipped = (h["clip_frac"] > CLIP_FRAC_MAX) if h["clip_frac"] is not None else bool(h["clip"])
        no_up = []
        if age >= 1:
            no_up.append("stale report (re-used): no step up")
        if meas["invalid_count"]:
            no_up.append("invalid fields in report: no step up")
        if meas["legacy"]:
            no_up.append("old-format report (no snr_valid/avail): no step up")
        if h["snr_spread_db"] is not None and h["snr_spread_db"] > SNR_SPREAD_MAX_DB:
            no_up.append(f"pilot Es/N0 unstable ({h['snr_spread_db']:.1f} dB spread): no step up")
        if degraded_hold:
            no_up.append("last round below the packet-success target: no step up")
        bpsk_ok_obs = bool(self._bpsk_obs and self._bpsk_obs["success"] and self._call - self._bpsk_obs["call"] <= 3)
        el = self._assess(meas, p, p_up, clipped, no_up, bpsk_ok_obs)

        hold = [m for m in P.MODS if el[m]["hold"]]
        proposed = hold[-1] if hold else None
        model_only = [m for m in P.MODS if p[m] >= self.p_min]
        unres = [m for m in P.MODS if el[m]["hold_ignoring_policy"]]
        extra = {"p": p, "p_up": p_up, "goodput": {m: P.BPS[m] * p[m] for m in P.MODS}, "eligible": el,
                 "proposed": proposed, "model_only_best": model_only[-1] if model_only else None,
                 "policy_capped": bool(unres) and unres[-1] not in self.enabled}
        # up-streaks count only FRESH reports
        if age == 0:
            for m in P.MODS[1:]:
                self.up_streak[m] = self.up_streak[m] + 1 if el[m]["up"] else 0
        below = [m for m in hold if P.MODS.index(m) <= li]
        ups = [m for m in P.MODS if P.MODS.index(m) > li and P.MODS.index(m) <= li + self.max_step_up and el[m]["up"]]
        final, why = None, ""
        if ups:
            best_up = ups[-1]
            need = self.up_confirm.get(best_up, 1)
            if self.up_streak[best_up] >= need:
                final, why = best_up, f"AI: step up to {best_up} (reliable on {self.up_streak[best_up]} fresh report(s))"
            else:
                why = f"{best_up} qualifies ({self.up_streak[best_up]}/{need} confirming reports): not yet"
        if final is None and below:
            final = below[-1]
            if final == last_mod or last_mod is None:
                why = (why + "; " if why else "") + f"AI: hold {final}, highest reliable modulation"
            else:
                why = f"AI: step down to {final} (highest reliable modulation now)"
        nxt = next((m for m in self.enabled if P.MODS.index(m) > P.MODS.index(final) and not el[m]["up"]), None) if final else None
        if final is not None:
            if nxt and el[nxt]["why"]:
                why += f" | {nxt}: {el[nxt]['why'][0]}"
            return finish(final, OK, why, True, True, extra, reset_streak=False)
        if meas["invalid_count"]:
            return finish("BPSK", ST_INVALID, "no modulation qualifies and the report contains invalid fields ("
                          + "; ".join(meas["issues"][:3]) + "): BPSK fallback (unverified, not an AI decision)",
                          False, False, extra, reset_streak=False)
        # nothing reliable: BPSK is sent, but it is NOT called reliable
        why = ("NO_RELIABLE_MODULATION: no modulation is supported by the model and its own sounding; "
               "BPSK sent as UNVERIFIED fallback | BPSK: " + "; ".join(el["BPSK"]["why"][:2]))
        return finish("BPSK", ST_NO_RELIABLE, why, True, False, extra, reset_streak=False)

    def _assess(self, meas, p, p_up, clipped, no_up, bpsk_ok_obs):
        pilot_ok = meas["pilot"]["valid"]
        sound_ok, sound_why = {}, {}
        for m in P.MODS:
            e, why = meas["mods"][m], None
            if not e["valid"]:
                why = "sounding entry invalid"
            elif not e["avail"]:
                why = "no sounding measurement (not detected / not reported)"
            elif e["n"] < MIN_SOUND_N:
                why = f"only {e['n']} sounding packet(s)"
            elif e["pass_rate"] < MIN_SOUND_PASS[m]:
                why = f"own sounding {e['ok']}/{e['n']} below {MIN_SOUND_PASS[m]:.2f}"
            elif e["ber"] is not None and e["ber"] > MAX_SOUND_BER:
                why = f"own sounding BER {e['ber']:.2g} above {MAX_SOUND_BER:g}"
            sound_ok[m], sound_why[m] = why is None, why
        out = {}
        for i, m in enumerate(P.MODS):
            r = []                                   # reasons that are NOT policy
            if not sound_ok[m]:
                r.append(sound_why[m])
            if i >= 2:
                bad_lower = next((lm for lm in P.MODS[:i] if not sound_ok[lm]), None)
                if bad_lower:
                    r.append(f"lower modulation {bad_lower} not supported by its sounding")
                if clipped:
                    r.append("receiver clipping: no 16/64-QAM")
            if m == "64QAM" and not pilot_ok:
                r.append("pilot Es/N0 invalid (64-QAM model needs it)")
            if i == 0:
                if p[m] < self.p_min and not bpsk_ok_obs:
                    r.append(f"model P {p[m]:.2f} < {self.p_min} and no recent BPSK packet success observed")
            else:
                if p[m] < self.p_min:
                    r.append(f"model P {p[m]:.2f} < p_min {self.p_min}")
                if self.cooldown[m] > 0:
                    r.append(f"cool-down {self.cooldown[m]} round(s) after packet loss")
            policy = [] if m in self.enabled else ["not enabled: hardware validation pending"]
            hold = not r and not policy
            up_extra = []
            if hold and i > 0 and p_up[m] < self.p_min:
                up_extra.append(f"model P {p_up[m]:.2f} < p_min with {UP_MARGIN_DB} dB less margin")
            up = hold and i > 0 and not up_extra and not no_up
            why = policy + r
            if hold and i > 0 and not up:
                why = up_extra + list(no_up)
            out[m] = {"hold": hold, "up": up, "hold_ignoring_policy": not r, "why": why}
        return out

    def _clear_adaptive_for_new_session(self):
        """A report of another file session: bias, cool-downs, streaks and observations belong to the old link run."""
        sess = self._sess
        self._clear_adaptive()
        self._sess = sess
        self._log({"type": "reset", "why": "new file session"})

    def _fresh_obs(self, last_mod):
        o = self._last_obs
        if o and last_mod and o["mod"] == last_mod and self._call - o["call"] <= 1:
            return o
        return None

    def _summary(self, meas, age):
        mods = {}
        for m in P.MODS:
            e = meas["mods"][m]
            mods[m] = {k: e[k] for k in ("present", "valid", "avail", "n", "ok", "det", "pass_rate", "ber", "evm_db",
                                         "evm_src")}
        return {"pilot_snr_db": meas["pilot"]["snr_db"], "pilot_valid": meas["pilot"]["valid"],
                "pilot_why": meas["pilot"]["why"], "mods": mods, "health": meas["health"], "sess": meas["sess"],
                "seq": meas["seq"], "frame_seq": meas["frame_seq"], "kind": meas["kind"], "legacy": meas["legacy"],
                "invalid_count": meas["invalid_count"], "issues": meas["issues"], "report_age": age}

    # ------------------------------------------------------------------------------------ outcome
    def remember_prediction(self, details: dict):
        """Called by the link right after choose_modulation(): keeps the probabilities of the frame being sent."""
        self._last_p = dict((details or {}).get("p") or {})
        self._link_override = bool(self._pending and (details or {}).get("reason") != self._last_reason)

    def _apply_outcome(self, mod, frac, total):
        success = frac >= self.target_psr
        if mod == "BPSK":
            self._bpsk_obs = {"success": success, "call": self._call}
        if total < MIN_OBS:
            return success
        if success:
            self.fail_count[mod] = self.degraded[mod] = 0
        elif frac < SERIOUS_LOSS:
            self._fail(mod)
        else:
            self.degraded[mod] += 1
            if self.degraded[mod] >= 2:
                self._fail(mod)
        return success

    def _fail(self, mod):
        i = P.MODS.index(mod)
        self.fail_count[mod] += 1
        self.degraded[mod] = 0
        if i > 0:                     # BPSK cannot step lower: it is only ever labelled unverified
            n = min(COOLDOWN_BASE * 2 ** (self.fail_count[mod] - 1), COOLDOWN_MAX)
            for m in P.MODS[i:]:
                self.cooldown[m] = max(self.cooldown[m], n)

    def observe(self, mod: str, ok: int, total: int):
        """Result of the frame that was just sent: `ok` of `total` packet slots passed CRC.  Updates cool-down /
        failure counters and the logit bias for the event the model predicts (packet success >= target_psr)."""
        try:
            ok, total = int(ok), int(total)
        except (TypeError, ValueError):
            return
        if mod not in P.MODS or total <= 0 or ok < 0 or ok > total:
            return
        i = P.MODS.index(mod)
        frac = ok / total
        success = frac >= self.target_psr
        self._last_obs = {"mod": mod, "ok": ok, "total": total, "frac": frac, "success": success, "call": self._call}
        self._apply_outcome(mod, frac, total)
        p_pred = self._last_p.get(mod)
        if p_pred is not None and total >= MIN_OBS and math.isfinite(p_pred):
            y = 1.0 if success else 0.0
            w = min(total, 20) / 20.0
            step = self.lr * w * (y - p_pred) * (FAIL_GAIN if y == 0.0 else 1.0)
            step = float(np.clip(step, -STEP_MAX, STEP_MAX))
            self.bias[i] = float(np.clip(self.bias[i] + step, BIAS_MIN, BIAS_MAX))
        pend = self._pending or {}
        self._log({"type": "result", "decision_id": pend.get("decision_id"), "transmitted_mod": mod, "ok": ok,
                   "total": total, "packet_success": frac, "met_target": success,
                   "ai_selected": pend.get("selected"), "link_override": (pend.get("selected") not in (None, mod)
                                                                           or self._link_override),
                   "p_predicted": p_pred, "cooldown": dict(self.cooldown), "fail_count": dict(self.fail_count),
                   "bias": [float(b) for b in self.bias]})
        self._save_state()


# ===================================================================================== command line
def main(argv=None):
    ap = argparse.ArgumentParser(description="ASDR AI modulation controller: inspect / reset")
    ap.add_argument("--info", action="store_true", help="print which model is loaded")
    ap.add_argument("--table", action="store_true", help="print decisions for simulated channels 0..40 dB (needs asdr_mm_sim)")
    ap.add_argument("--enable-all", action="store_true", help="with --table: allow BPSK / QPSK / 16-QAM")
    ap.add_argument("--reset-state", action="store_true", help="delete the saved AI state (bias, cool-downs)")
    ap.add_argument("--clear-log", action="store_true", help="with --reset-state: also delete the decision log")
    ap.add_argument("--state-file", type=Path, default=HERE / "tx_work" / STATE_NAME,
                    help="state file used by asdr_mm_tx.py (default tx_work/ai_state.json)")
    a = ap.parse_args(argv)
    if a.reset_state:
        c = ModController(state_path=a.state_file, reset_state=True)
        if a.clear_log and c.log_path:
            try:
                c.log_path.unlink()
            except FileNotFoundError:
                pass
        print(f"AI state reset: {a.state_file}" + (" (decision log cleared)" if a.clear_log else ""))
        return 0
    c = ModController(enabled_mods="BPSK,QPSK,16QAM" if a.enable_all else None)
    print(c.describe())
    if a.table and c.loaded:
        try:
            import asdr_mm_sim as S
        except ImportError:
            print("--table needs asdr_mm_sim.py (not part of this delivery)")
            return 1
        rng = np.random.default_rng(1)
        for s in range(0, 41, 2):
            rep = S.synth_report(float(s), rng)
            m, d = c.select(rep)
            pr = " ".join(f"{k} {v:.2f}" for k, v in d["p"].items())
            print(f"SNR {s:2d} dB -> {m:5s} | {d['status']} | {d['reason'][:70]} | P: {pr}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
