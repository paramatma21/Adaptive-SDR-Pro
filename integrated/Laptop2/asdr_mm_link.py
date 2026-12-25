#!/usr/bin/env python3
"""Hardware-independent link logic shared by both laptops (and by the offline tests).

TxSession (Laptop 1): plans each transmit round (which packets, which modulation) from the
                      explicit feedback report and the AI controller.
RxSession (Laptop 2): decodes captures, keeps CRC-verified packets (persistent cache), measures
                      channel quality and builds the feedback report; verifies SHA-256.
Nothing here touches RF; asdr_mm_tx.py / asdr_mm_rx.py add the UHD capture/transmit calls.

PART 5 additions (all additive; every pre-existing report key keeps its name and meaning):
  * report: snr_valid, snr_n, snr_spread_db, cfo_n, cfo_spread_hz, exact capture peak, rms_dbfs,
    clip_frac, rx_gain_db, and per modulation det / evm_known_snr_db / avail.  "snr_db" is ALWAYS the
    pilot Es/N0 in dB; it stays numeric (0.0 placeholder) when unmeasured but snr_valid is False then.
    Derivable quantities are not sent: BER sample size = det * 8*PACKET_BYTES bits; use wilson_lower()
    for a confidence bound on ok/n.
  * the report is always sized to fit one 1024-byte packet (optional fields are dropped before the
    missing-packet list is shortened; a shortened list is flagged by trunc=True as before).
  * report "seq" starts from the wall clock so it is still increasing after Laptop 2 restarts.
  * TxSession.on_report: freshness check (frame_seq must equal the frame just sent) before the report
    reaches the AI; no state change when the missing list cannot be decoded; trunc with an empty list
    can no longer erase the missing set.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path

import numpy as np

import asdr_mm_modem as D
import asdr_mm_protocol as P
import asdr_phy2 as phy2
import asdr_secure as secure
import asdr_identity as ident

TX_RMS_TARGET_PEAK = 0.8
MAX_REPORT_AGE_ROUNDS = 3       # AI sees no measurement if no fresh report arrived for this many rounds
MIN_MISSING_ROOM = 200          # characters kept for the missing-packet list before optional fields are dropped
# Optional top-level report fields, dropped (in this order) only if the report would not fit one packet.
_OPT_TOP_KEYS = ("cfo_spread_hz", "snr_spread_db", "rx_gain_db", "snr_n", "cfo_n", "rms_dbfs", "clip_frac")


def wilson_lower(ok: int, n: int, z: float = 1.96) -> float:
    """Lower bound of the Wilson score interval for ok/n (0.0 when n == 0)."""
    if n <= 0:
        return 0.0
    p = ok / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - r) / d)


def _blob_len(rep: dict) -> int:
    return len(json.dumps(rep, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii"))


def fit_report(rep: dict, missing_ids) -> dict:
    """Return rep with "missing"/"trunc" filled in so that P.pack_blob(rep) succeeds.
    Order of sacrifice: optional measurement fields first (see _OPT_TOP_KEYS), then the tail of the
    missing list (trunc -> True).  Essential fields are never removed."""
    rep = json.loads(json.dumps(rep))
    rep["missing"], rep["trunc"] = "", False
    limit_total = P.MAX_PAYLOAD - 2

    def room():
        return limit_total - _blob_len(rep)

    # keep as much of the missing list as the original design allowed (600 chars) before sacrificing it
    want = len(P.ranges_encode(missing_ids, 600)[0]) + 1
    target = max(MIN_MISSING_ROOM, want)
    for key in _OPT_TOP_KEYS:
        if room() >= target:
            break
        rep.pop(key, None)
    text, trunc = P.ranges_encode(missing_ids, max(0, min(600, room() - 1)))
    rep["missing"], rep["trunc"] = text, bool(trunc)
    P.pack_blob(rep)            # raises only if even the essential fields do not fit (cannot happen)
    return rep


def capture_peak(rx, step: int = 1 << 21) -> float:
    """Exact maximum |sample| of the whole capture (chunked, no sub-sampling)."""
    peak = 0.0
    for a in range(0, len(rx), step):
        seg = np.asarray(rx[a:a + step], np.complex64)
        if len(seg):
            peak = max(peak, float(np.max(np.abs(seg))))
    return peak


# ======================================================================= transmitter side
class TxSession:
    dev = peer = None
    def __init__(self, name: str, data: bytes, mode: str = "auto", ai=None, frame_seconds: float = 10.0):
        P.kind_for_name(name)
        data = secure.encrypt(data)      # no-op unless a key file is configured
        P.make_info(name, data, "BPSK", [0])  # Validate on-air metadata before any RF.
        self.name, self.data = name, data
        self.n = P.total_packets(len(data))
        self.sha = hashlib.sha256(data).hexdigest()
        self.sess = self.sha[:16]
        self.mode = "auto" if str(mode).lower() == "auto" else P.normalize_mod(mode)
        self.ai = ai
        if self.mode == "auto" and ai is None:
            raise ValueError("mode 'auto' needs an AI controller")
        self.frame_seconds = frame_seconds
        self.missing = set(range(self.n))
        # Unique across application runs: a receiver still repeating an old report must not match.
        self.seq = self.first_seq = int(time.time())
        self.round = 0
        self.sent_seq = -1
        self.last_fb_seq = -1
        self.last_report = None
        self.last_report_fresh = False
        self.report_round = -10**6
        self.stale_reports = 0
        self.last_mod = None
        self.last_ok_frac = None
        self.last_details = {}
        self.timeouts = 0
        self.done = False
        self.log: list = []
        self.first_ai_decision = None  # chosen from real sounding feedback, before file data

    # ---- planning
    def _slots_for(self, mod: str) -> int:
        overhead = (P.PILOT_SYMBOLS + P.META_REPEATS * P.PACKET_BYTES * 8 + P.PAD_SYMBOLS
                    + P.SOUND_PER_MOD * sum(P.symbols_per_bytes(P.PACKET_BYTES, m) for m in P.MODS))
        budget = self.frame_seconds * min(P.RATE, 1_000_000) / P.SPS - overhead
        return max(1, int(budget // P.symbols_per_bytes(P.PACKET_BYTES, mod)) // phy2.slot_divisor())

    def choose_modulation(self):
        if self.mode != "auto":
            return self.mode, {"reason": "fixed by user", "p": {}}
        report = self.last_report if (self.round - self.report_round) <= MAX_REPORT_AGE_ROUNDS else None
        mod, det = self.ai.select(report, self.last_mod, self.last_ok_frac)
        if self.timeouts and self.last_mod in P.MODS:
            li = P.MODS.index(self.last_mod)
            mod = "BPSK" if self.timeouts >= 2 else P.MODS[max(0, li - 1)]
            det = {**det, "ai": False, "status": "TIMEOUT_RULE", "reliable": False,
                   "reason": f"{self.timeouts} round(s) without feedback: step down"}
        return mod, det

    def sounding_frame(self):
        """Measurement-only frame: pilot, metadata and known test symbols.

        It NEVER sends a byte of the selected image/audio/video payload.  It
        reserves its own TX sequence so the receiver's RF feedback can be
        matched exactly before the first data-modulation decision is made.
        """
        if self.round or self.done:
            raise RuntimeError("channel sounding must precede file-data transmission")
        info = P.make_probe_info(self.name, self.data, tx_seq=self.seq)
        if self.dev:
            info["dev"] = self.dev
        secure.sign(info, "frame")
        symbols = P.build_frame(info, [], self.data)
        self.sent_seq = self.seq
        self.seq += 1
        return {"info": info, "symbols": symbols, "seq": self.sent_seq}

    def next_frame(self):
        """Returns dict(info, ids, symbols, mod, details) for the next transmit round."""
        if self.done:
            raise RuntimeError("transfer already complete")
        if self.mode == "auto" and self.first_ai_decision is not None:
            # Consume the one-time AI decision produced by FRESH probe feedback.
            mod, det = self.first_ai_decision
            self.first_ai_decision = None
        else:
            mod, det = self.choose_modulation()
        if self.ai is not None:
            self.ai.remember_prediction(det)
        ids = sorted(self.missing)[: self._slots_for(mod)]
        info = P.make_info(self.name, self.data, mod, ids, rnd=self.round, tx_seq=self.seq)
        if self.dev: info["dev"] = self.dev
        if self.peer: info["peer_ack"] = self.peer["serial"]
        secure.sign(info, "frame")
        symbols = P.build_frame(info, ids, self.data)
        self.sent_seq = self.seq
        self.seq += 1
        self.round += 1
        self.last_mod = mod
        self.last_details = det
        self.log.append({"round": self.round, "mod": mod, "slots": len(ids),
                         "missing_before": len(self.missing), "why": det.get("reason")})
        return {"info": info, "ids": ids, "symbols": symbols, "mod": mod, "details": det}

    # ---- feedback
    def on_report(self, rep) -> bool:
        """Accept one decoded feedback report.  Returns True if it was new, for this file session and
        well-formed.  Measurements reach the AI only if the report describes the frame just sent
        (frame_seq == sent_seq); the cumulative missing/done information is always applied."""
        rep = P.validate_report(rep)
        if rep is None or not secure.verify(rep, "report") or rep.get("sess") != self.sess or rep["seq"] <= self.last_fb_seq:
            return False
        try:
            listed = P.ranges_decode(rep.get("missing", ""), self.n)
        except (ValueError, TypeError):
            return False                       # nothing is modified for a malformed report
        frame_seq = rep.get("frame_seq")
        if type(frame_seq) is not int or not (self.first_seq <= frame_seq <= self.sent_seq):
            self.stale_reports += 1            # left over from an earlier run of the same file
            return False
        self.last_fb_seq = rep["seq"]
        self.timeouts = 0
        fresh = rep.get("frame_seq") == self.sent_seq
        self.last_report_fresh = fresh
        ident.say("feedback")
        self.peer = ident.valid(rep.get("dev"))
        if self.peer: ident.say("remote", self.peer["model"], self.peer["serial"])
        if fresh:
            self.last_report = rep
            self.report_round = self.round
        else:
            self.stale_reports += 1
        if rep.get("trunc"):
            if listed:
                top = max(listed)
                self.missing = set(listed) | {x for x in self.missing if x > top}
            # trunc with an empty list carries no usable information: keep what we know
        else:
            self.missing = set(listed)
        d = rep.get("data") or {}
        if fresh and d.get("slots") and d.get("mod") == self.last_mod:
            self.last_ok_frac = d["ok"] / d["slots"]
            if self.ai is not None:
                self.ai.observe(d["mod"], int(d["ok"]), int(d["slots"]))
        if rep.get("done") and rep.get("sha_ok") and not rep.get("probe"):
            self.done = True
            self.missing = set()
        return True

    def on_timeout(self):
        self.timeouts += 1


# ======================================================================== receiver side
class RxSession:
    dev = None
    def __init__(self, out_dir: Path, cache_dir: Path | None = None, rx_gain_db: float | None = None,
                 seq_base="time", fresh: bool = False):
        """seq_base="time": report numbers start at the current UNIX time so they keep increasing across
        restarts of Laptop 2.  Pass an int (e.g. 0) for the old numbering."""
        self.rx_gain_db = rx_gain_db
        self.out_dir = Path(out_dir)
        self.cache_dir = Path(cache_dir) if cache_dir else self.out_dir
        self.sess = None
        self.info = None
        self.packets: dict = {}
        self.report_seq = int(time.time()) if seq_base == "time" else int(seq_base)
        self.fresh = bool(fresh)
        self.air: set = set()  # Packet ids seen over RF during this receiver run.
        self.frame_seq = -1
        self.done = False
        self.saved: Path | None = None

    # ---- cache
    def _cache_file(self):
        # isolated by protocol version AND file identity (SHA-256 prefix)
        return self.cache_dir / f"mm_cache_v{P.PROTO_VERSION}_{self.sess}.json"

    def _load_cache(self, info):
        self.packets = {}
        if self.fresh:
            return
        f = self._cache_file()
        if not f.is_file():
            return
        try:
            c = json.loads(f.read_text(encoding="utf-8"))
            if c.get("sha256") != info["sha256"] or c.get("proto") != P.PROTO_VERSION:
                return
            for k, h in c["packets"].items():
                k = int(k)
                b = bytes.fromhex(h)
                want = P.last_payload_size(info) if k == info["packets"] - 1 else P.MAX_PAYLOAD
                if 0 <= k < info["packets"] and len(b) == want:
                    self.packets[k] = b
        except (ValueError, KeyError, OSError):
            self.packets = {}

    def _save_cache(self):
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = self._cache_file().with_suffix(".tmp")
        tmp.write_text(json.dumps({"proto": P.PROTO_VERSION, "sha256": self.info["sha256"],
                                   "packets": {str(k): v.hex() for k, v in sorted(self.packets.items())}}),
                       encoding="utf-8")
        tmp.replace(self._cache_file())

    # ---- replay protection (only meaningful with a key): completed sessions are not accepted again
    def _replayed(self, sess):
        if secure.key() is None or sess == self.sess:
            return False
        path = self.out_dir / ".completed_sessions"
        return path.is_file() and sess in path.read_text().split()

    def _remember_session(self, sess):
        if secure.key() is not None:
            with open(self.out_dir / ".completed_sessions", "a") as f:
                f.write(sess + "\n")

    # ---- main entry
    def process_capture(self, rx, log=None):
        """Decode one capture; returns the feedback report dict (or None if no frame was found)."""
        res = D.decode_capture(rx, log=log) if phy2.is_legacy() else phy2.decode_capture(rx)
        cycles = [c for c in res["cycles"] if secure.verify(c["info"], "frame")
                  and not self._replayed(c["info"]["sess"])]
        if not cycles:
            return None
        newest = max(cycles, key=lambda c: c["info"]["tx_seq"])
        info = newest["info"]
        probe = info.get("probe") is True
        # A sounding probe after completion means Laptop 1 started a new run of the same file.
        if info["sess"] != self.sess or (probe and self.done):
            self.sess, self.info, self.done, self.saved = info["sess"], info, False, None
            if not probe:
                self._load_cache(info)
            else:
                self.packets = {}  # channel sounding must never reuse cached media
            self.air = set()
            self.frame_seq = -1
        self.info = info
        ident.say("probe" if probe else "data")
        other = ident.valid(info.get("dev"))
        if other: ident.say("remote", other["model"], other["serial"])
        if self.dev and info.get("peer_ack") == self.dev["serial"]: ident.say("ack")
        cycles = [c for c in cycles if c["info"]["sess"] == self.sess]
        if not probe:
            for c in cycles:
                self.packets.update(c["packets"])
                self.air.update(c["packets"])
        # Report the frame actually heard now. A running maximum never matched a restarted transmitter.
        self.frame_seq = max(c["info"]["tx_seq"] for c in cycles)
        snrs = [c["snr_db"] for c in cycles if "snr_db" in c]
        cfos = [c["cfo"] for c in cycles]
        quality = {}
        for m in P.MODS:
            n = sum(c["sound"][m]["n"] for c in cycles)
            if n:
                ok = sum(c["sound"][m]["ok"] for c in cycles)
                ns = sum(c["sound"][m]["nsym"] for c in cycles)
                ev = sum(c["sound"][m]["evm2"] for c in cycles) / max(ns, 1)
                be = sum(c["sound"][m]["bit_err"] for c in cycles)
                nb = max(sum(c["sound"][m]["bits"] for c in cycles), 1)
                det = sum(c["sound"][m].get("det", 0) for c in cycles)
                kn = sum(c["sound"][m].get("evm_known_n", 0) for c in cycles)
                kev = sum(c["sound"][m].get("evm_known", 0.0) for c in cycles) / max(kn, 1)
                nbits_all = sum(c["sound"][m]["bits"] for c in cycles)
                # ber is None (unavailable) when no complete packet of this modulation was measured; the old
                # code reported an invented 0.0 here.  Sample size = det * 8 * P.PACKET_BYTES bits.
                quality[m] = {"n": n, "ok": ok, "ber": round(be / nb, 6) if nbits_all else None,
                              "evm_snr_db": round(float(-10 * np.log10(max(ev, 1e-6))), 2) if ns else None,
                              "det": det,
                              "evm_known_snr_db": round(float(-10 * np.log10(max(kev, 1e-6))), 2) if kn else None,
                              "avail": bool(det > 0)}
        last = [c for c in cycles if c["info"]["tx_seq"] == newest["info"]["tx_seq"]]
        data = {"mod": info["mod"], "slots": sum(c["data_slots"] for c in last),
                "ok": sum(c["data_ok"] for c in last)}
        levels = [c["level"] for c in cycles if c.get("level")]
        peak = capture_peak(rx)
        clip_frac = (sum(l["clip_frac"] * l["n"] for l in levels) / max(sum(l["n"] for l in levels), 1)
                     if levels else None)
        rms_dbfs = (round(float(10 * np.log10(max(np.mean([l["rms"] ** 2 for l in levels]), 1e-24))), 2)
                    if levels else None)
        if not probe:
            self._save_cache()
        n = info["packets"]
        missing = [i for i in range(n) if i not in self.packets]
        sha_ok = False
        if not missing and not probe:
            blob = b"".join(self.packets[i] for i in range(n))
            sha_ok = len(blob) == info["size"] and hashlib.sha256(blob).hexdigest() == info["sha256"]
            if sha_ok:
                try:
                    plain = secure.decrypt(blob)
                except Exception as exc:          # wrong key or altered data: never report success
                    print(f"[SECURE] rejected: {type(exc).__name__}", flush=True)
                    sha_ok = False
            if sha_ok:
                self.out_dir.mkdir(parents=True, exist_ok=True)
                safe = re.sub(r"[^a-zA-Z0-9_.-]", "_", info["name"])
                self.saved = self.out_dir / f"received_{info['sha256'][:12]}_{safe}"
                self.saved.write_bytes(plain)
                self._remember_session(info["sess"])
                self.done = True
            else:
                self.packets = {}
                self.air = set()
                missing = list(range(n))
                self._save_cache()
        self.report_seq += 1
        rep = {"magic": P.FB_MAGIC, "version": P.PROTO_VERSION, "sess": self.sess, "seq": self.report_seq,
               **({"probe": True} if probe else {}), **({"dev": self.dev} if self.dev else {}),
               "frame_seq": self.frame_seq,
               # snr_db is the pilot Es/N0 in dB.  It is 0.0 ONLY as a placeholder when snr_valid is False.
               "snr_db": round(float(np.median(snrs)), 2) if snrs else 0.0,
               "snr_valid": bool(snrs), "snr_n": len(snrs),
               "cfo_hz": round(float(np.median(cfos)), 1), "cfo_n": len(cfos),
               "cfo_spread_hz": round(float(max(cfos) - min(cfos)), 1),
               "peak": round(peak, 3), "clip": peak > 0.9,
               "quality": quality, "data": data, "have": len(self.packets), "total": n,
               "done": self.done and sha_ok, "sha_ok": sha_ok, "kind": info["kind"]}
        if snrs:
            rep["snr_spread_db"] = round(float(max(snrs) - min(snrs)), 2)
        if clip_frac is not None:
            rep["clip_frac"] = round(float(clip_frac), 6)
            rep["rms_dbfs"] = rms_dbfs
        if self.rx_gain_db is not None:
            rep["rx_gain_db"] = float(self.rx_gain_db)
        self._log_provenance(log)
        if secure.key() is not None:
            rep["mac"] = "0" * 32                      # reserve room before trimming
        return secure.sign(fit_report(rep, missing), "report")

    def provenance(self) -> dict:
        """Distinguish a fresh radio transfer from completion using old cached packets."""
        n = self.info["packets"] if self.info else 0
        air = len(self.air & set(self.packets))
        return {"total": n, "air": air, "cached": len(self.packets) - air,
                "wireless_complete": bool(self.done and n and air == n)}

    def _log_provenance(self, log):
        pv = self.provenance()
        msg = (f"  provenance: {pv['air']}/{pv['total']} packets received over RF in this receiver run, "
               f"{pv['cached']} from previous cache")
        if self.done and not pv["wireless_complete"]:
            msg += ("\n  NOT A FRESH WIRELESS TRANSFER: some packets came from a prior cache. "
                    "Use --fresh for a verification run.")
        (log or (lambda *_: None))(msg)


# ======================================================================== shared helpers
def frame_waveform(info, ids, data, symbols=None, scale: float = 1.0):
    """Waveform for the selected PHY. The original path is used unless OFDM or FEC is selected."""
    if phy2.is_legacy():
        return tx_waveform(P.build_frame(info, ids, data) if symbols is None else symbols, scale)
    w = phy2.build(info, ids, data) * np.float32(D.original_bpsk_level_scale() * scale)
    peak = float(np.max(np.abs(w)))
    if peak > TX_RMS_TARGET_PEAK:
        w = w * np.float32(TX_RMS_TARGET_PEAK / peak)
        peak = TX_RMS_TARGET_PEAK
    return w.astype(np.complex64), peak, float(np.sqrt(np.mean(np.abs(w) ** 2)))


def tx_waveform(symbols, scale: float = 1.0):
    """Pulse-shape a frame and set the output level (same level as the original BPSK chain at
    scale 1.0, reduced automatically if the peak would exceed 0.8 of full scale)."""
    w = D.tx_shape(symbols) * np.float32(D.original_bpsk_level_scale() * scale)
    peak = float(np.max(np.abs(w)))
    if peak > TX_RMS_TARGET_PEAK:
        w = (w * np.float32(TX_RMS_TARGET_PEAK / peak)).astype(np.complex64)
        peak = TX_RMS_TARGET_PEAK
    return w.astype(np.complex64), peak, float(np.sqrt(np.mean(np.abs(w) ** 2)))
