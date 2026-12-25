"""Laptop 1 software-only verification (NO RF, NO USRP, no model training).

    python verify_laptop1_tx.py                 # full offline suite, in a temp folder
    python verify_laptop1_tx.py --check-project # verify YOUR real prepared stream
    python verify_laptop1_tx.py --skip-gnuradio # numpy-only part

Run with radioconda python so the GNU Radio tests can execute.  Tests that
need something absent (GNU Radio, trained model) are reported NOT RUN - never
silently passed.  Categories: STATIC, UNIT, GNURADIO, AI, HARDWARE.
The suite writes only to a temporary folder (except --check-project, which
only READS your project files, plus nothing else).
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "transmitter"))   # appended: transmitter/adaptive_sdr_transmitter.py is a shim with the same name as the root builder

import pilot_spec as spec                                          # noqa: E402
import adaptive_sdr_transmitter as T                               # noqa: E402
import transmitter_packet as PK                                    # noqa: E402
from transmitter_modulation import MODS, bytes_to_symbols, symbols_to_bytes, points_for  # noqa: E402

MOD_LIST = list(MODS)
ROWS = []


class Skip(Exception):
    pass


def check(cat, mod, name, fn):
    try:
        detail = fn()
        ROWS.append((cat, mod, name, "PASS", detail or ""))
    except Skip as s:
        ROWS.append((cat, mod, name, "NOT RUN", str(s)))
    except Exception as e:  # noqa: BLE001
        ROWS.append((cat, mod, name, "FAIL", f"{type(e).__name__}: {e}"))


def expect_fail(fn, text=None, exc=Exception):
    try:
        fn()
    except exc as e:
        if text and text.lower() not in str(e).lower():
            raise AssertionError(f"wrong diagnostic: {e}")
        return str(e).splitlines()[0][:90]
    raise AssertionError("expected an error but none was raised")


def load_path(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def find(name):
    for c in [ROOT / name, ROOT / "b210_transmitter_package" / "b210_transmitter_package" / name,
              ROOT / "b210_transmitter_package" / name]:
        if c.is_file():
            return c
    return None


# ------------------------------------------------------------------ helpers
def have_gnuradio():
    try:
        from gnuradio import gr, blocks, filter  # noqa: F401
        from gnuradio.filter import firdes       # noqa: F401
        return True
    except Exception:
        return False


class Stub:
    """Plumbing stand-in for the AI selector (tests only; never used by the CLI)."""
    def __init__(self, mod):
        self.mod = mod

    def select(self, snr, noise):
        return self.mod


def payload_kind(kind, size, seed=1):
    rng = np.random.default_rng(seed)
    body = rng.integers(0, 256, size, dtype=np.uint8).tobytes()
    head = {"image": b"\xff\xd8\xff\xe0\x00\x10JFIF\x00", "audio": b"RIFF\x24\x08\x00\x00WAVEfmt ",
            "video": b"\x00\x00\x00\x20ftypisom", "raw": b""}[kind]
    return (head + body)[:size] if size >= len(head) else body[:size]


def ref_packet(i, payload):
    """Independent re-statement of Format A (from the spec text, not from code)."""
    return (b"\xA5" * 32 + bytes.fromhex("D391C57A2E6B84F04DA732E956B1C80F")
            + i.to_bytes(4, "big") + len(payload).to_bytes(2, "big")
            + (zlib.crc32(payload) & 0xFFFFFFFF).to_bytes(4, "big") + payload + b"\xA5" * 32)


def ref_constellation(k):
    """Independent natural-binary constellation from first principles."""
    n = 2 ** k
    if k <= 3:
        return [complex(np.cos(2 * np.pi * i / n), np.sin(2 * np.pi * i / n)) for i in range(n)]
    side = int(round(n ** 0.5))
    lv = [-(side - 1) + 2 * j for j in range(side)]
    norm = (2 * (n - 1) / 3) ** 0.5
    return [complex(lv[i % side], lv[i // side]) / norm for i in range(n)]


def ref_map(data, k):
    bits = "".join(f"{b:08b}" for b in data)
    bits += "0" * ((-len(bits)) % k)
    c = ref_constellation(k)
    return np.array([c[int(bits[i:i + k], 2)] for i in range(0, len(bits), k)], dtype=np.complex64)


def decode_stream(stream, manifest):
    """Ideal (noise-free) hard-decision decode of a prepared stream -> file bytes."""
    mod = manifest["modulation"]
    pf = manifest["packet_format"]
    if int(manifest["pilot"]["end_symbol_exclusive"]) != manifest["data"]["start_symbol"]:
        raise AssertionError("pilot end != data start")
    st = np.fromfile(stream, dtype=np.complex64)
    if not np.array_equal(st[:spec.PILOT_SYMBOLS], spec.pilot_symbols()):
        raise AssertionError("pilot differs from pilot_spec")
    pos = manifest["data"]["start_symbol"]
    out = bytearray()
    for i in range(pf["packets"]):
        last = i == pf["packets"] - 1
        ns = pf["last_packet_symbols"] if last else pf["full_packet_symbols"]
        nb = pf["last_packet_bytes"] if last else pf["full_packet_bytes"]
        raw = symbols_to_bytes(st[pos:pos + ns], mod, nb)
        pos += ns
        out += T._parse_packet(raw, i)            # raises on guard/preamble/CRC problem
    if pos != len(st):
        raise AssertionError(f"{len(st) - pos} unread symbols after the last packet")
    return bytes(out)


def build_case(tmp, mod, data, name="f.bin"):
    d = Path(tempfile.mkdtemp(dir=tmp))
    (d / name).write_bytes(data)
    PK.prepare(d / name, d / "prepared_packets")
    ch = T.simulated_channel(snr_db=22.0, noise_power=0.01)
    _, info = T.prepare_transmission(ch, d, d / "prepared_packets", Stub(mod))
    return d, info


# ------------------------------------------------------------------ STATIC
def static_checks():
    files = ["pilot_spec.py", "adaptive_sdr_transmitter.py", "estimate_gnuradio_snr.py",
             "verify_laptop1_tx.py", "transmitter/transmitter_packet.py",
             "transmitter/transmitter_modulation.py", "transmitter/adaptive_sdr_transmitter.py",
             "gnuradio/automatic_snr_test.py"]
    live = find("adaptive_sdr_transmitter_live.py")
    if live:
        files.append(str(live.relative_to(ROOT)))
    for f in files:
        p = ROOT / f
        if p.is_file():
            check("STATIC", "-", f"syntax: {f}", lambda p=p: ast.parse(p.read_text(encoding="utf-8-sig")) and "ok")

    def no_uhd_outside_rf():
        if not live:
            raise Skip("live script not found")
        tree = ast.parse(live.read_text(encoding="utf-8-sig"))
        hits = []
        for fn in ast.walk(tree):
            for node in ast.walk(fn):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
                    if any("uhd" in n for n in names):
                        hits.append((fn, node))
        top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
               and any("uhd" in (a.name or "") for a in n.names) or
               (isinstance(n, ast.ImportFrom) and n.module and "uhd" in n.module)]
        if top:
            raise AssertionError("uhd imported at module level")
        funcs = {f.name for f in tree.body if isinstance(f, ast.FunctionDef)
                 if any(isinstance(n, (ast.Import, ast.ImportFrom)) and
                        any("uhd" in (a.name or "") for a in getattr(n, "names", [])) for n in ast.walk(f))}
        if funcs - {"run_rf"}:
            raise AssertionError(f"uhd imported in {funcs}")
        return "uhd is imported only inside run_rf()"
    check("STATIC", "-", "UHD imported only on the explicit RF path", no_uhd_outside_rf)

    def no_hardcoded():
        bad = []
        for f in ["adaptive_sdr_transmitter.py", "pilot_spec.py", "estimate_gnuradio_snr.py",
                  "transmitter/adaptive_sdr_transmitter.py", "gnuradio/automatic_snr_test.py"] + \
                 ([str(live.relative_to(ROOT))] if live else []):
            p = ROOT / f
            if p.is_file() and ("C:\\\\Users" in p.read_text(encoding="utf-8-sig") or "C:\\Users" in p.read_text(encoding="utf-8-sig")):
                bad.append(f)
        if bad:
            raise AssertionError(f"hard-coded C:\\Users path in {bad}")
        return "no hard-coded user paths in final-flow scripts"
    check("STATIC", "-", "no hard-coded absolute paths", no_hardcoded)

    def const_consistency():
        if not live:
            raise Skip("live script not found")
        L = load_path(live, "live_cfg")
        pairs = [(L.SPS, spec.SPS), (L.SAMPLE_RATE, spec.SAMPLE_RATE), (L.RRC_ALPHA, spec.RRC_ALPHA),
                 (L.RRC_SPAN_SYMBOLS, spec.RRC_SPAN_SYMBOLS), (L.DEFAULT_FREQ, spec.CENTER_FREQ_HZ)]
        if any(a != b for a, b in pairs):
            raise AssertionError(f"live script constants differ from pilot_spec: {pairs}")
        if L.DEFAULT_GAIN > L.SAFE_GAIN_LIMIT:
            raise AssertionError("default gain above safe limit")
        return f"sps {spec.SPS}, {spec.SAMPLE_RATE} S/s, RRC {spec.RRC_ALPHA}/{spec.RRC_SPAN_SYMBOLS}, " \
               f"{spec.CENTER_FREQ_HZ/1e9} GHz, default gain {L.DEFAULT_GAIN} dB"
    check("STATIC", "-", "live script constants == pilot_spec", const_consistency)

    def runner_mapping_same():
        p = ROOT / "adaptive_gnuradio_runner.py"
        if not p.is_file():
            raise Skip("adaptive_gnuradio_runner.py not in this folder")
        tree = ast.parse(p.read_text(encoding="utf-8-sig"))
        fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "points_for"][0]
        ns = {"np": np}
        exec(compile(ast.Module([fn], []), str(p), "exec"), ns)
        for m, k in MODS.items():
            if not np.allclose(np.array(ns["points_for"](k)), points_for(k), atol=1e-6):
                raise AssertionError(f"{m}: mapping differs from adaptive_gnuradio_runner.points_for")
        return "all 5 constellations identical to adaptive_gnuradio_runner.points_for"
    check("STATIC", "-", "mapping == GNU Radio runner mapping", runner_mapping_same)


# ------------------------------------------------------------------ UNIT
def unit_checks(tmp):
    check("UNIT", "-", "pilot: reproducible, 10000 BPSK, PRBS15 sidelobe < 0.3", pilot_unit)
    for mod in MOD_LIST:
        k = MODS[mod]

        def mapping(mod=mod, k=k):
            data = payload_kind("raw", 1114, seed=k)
            a, b = bytes_to_symbols(data, mod), ref_map(data, k)
            if not np.allclose(a, b, atol=1e-6):
                raise AssertionError("differs from independent reference mapping")
            pts = points_for(k)
            if abs(np.mean(np.abs(pts) ** 2) - 1) > 1e-5:
                raise AssertionError("constellation not unit power")
            if len(set(np.round(pts, 6))) != 2 ** k:
                raise AssertionError("duplicate constellation points")
            return f"{2**k} points, unit power, equals independent reference"
        check("UNIT", mod, "natural-binary mapping", mapping)

        def format_a(mod=mod):
            data = payload_kind("raw", 2500, seed=7)
            d = Path(tempfile.mkdtemp(dir=tmp))
            (d / "x.bin").write_bytes(data)
            PK.prepare(d / "x.bin", d / "pp")
            for i in range(3):
                got = (d / "pp" / f"packet_{i:06d}.bin").read_bytes()
                if got != ref_packet(i, data[i * 1024:(i + 1) * 1024]):
                    raise AssertionError(f"packet {i} bytes differ from Format A reference")
            return "packet bytes identical to Format A reference"
        check("UNIT", mod, "Format A packet bytes", format_a)

        for kind, size in [("image", 2500), ("audio", 4000), ("video", 5000),
                           ("raw", 1), ("raw", 1023), ("raw", 1024), ("raw", 1025)]:
            def roundtrip(mod=mod, kind=kind, size=size):
                data = payload_kind(kind, size, seed=size)
                d, info = build_case(tmp, mod, data)
                got = decode_stream(d / T.STREAM_NAME, info)
                if hashlib.sha256(got).digest() != hashlib.sha256(data).digest():
                    raise AssertionError("SHA-256 mismatch after loopback")
                pf = info["packet_format"]
                return (f"{size} B -> {pf['packets']} pkts, {info['stream_symbols']} symbols "
                        f"(pad bits full/last {pf['padding_bits_full_packet']}/{pf['padding_bits_last_packet']}), "
                        f"CRC+SHA ok")
            check("UNIT", mod, f"{kind} {size} B: packetize->modulate->pilot->loopback", roundtrip)

        def crc_catches(mod=mod):
            data = payload_kind("raw", 1500, seed=9)
            d, info = build_case(tmp, mod, data)
            st = np.fromfile(d / T.STREAM_NAME, dtype=np.complex64)
            pos = info["data"]["start_symbol"] + 200      # inside packet 0 payload
            st[pos] = points_for(MODS[mod])[0] if st[pos] != points_for(MODS[mod])[0] else points_for(MODS[mod])[-1]
            bad = d / "bad.c64"
            st.tofile(bad)
            expect_fail(lambda: decode_stream(bad, info), exc=Exception)
            return "corrupted symbol is detected (CRC/guard check raises)"
        check("UNIT", mod, "corruption detected by CRC", crc_catches)

        def stream_fields(mod=mod):
            d, info = build_case(tmp, mod, payload_kind("raw", 3000, seed=2))
            n = info["stream_symbols"]
            if info["expected_pulse_shaped_samples"] != n * spec.SPS or info["stream_bytes"] != 8 * n:
                raise AssertionError("size fields inconsistent")
            if info["pilot"]["symbols"] != 10000 or info["data"]["start_symbol"] != 10000:
                raise AssertionError("pilot/data boundary wrong")
            if info["modulation"] != mod or info["bits_per_symbol"] != MODS[mod]:
                raise AssertionError("modulation metadata mismatch")
            if info["rf_transmission_enabled"] is not False:
                raise AssertionError("manifest must say RF disabled")
            if info["channel_estimate"]["provenance"] != "SIMULATED_OFFLINE" or info["adaptive_live_channel_estimation"]:
                raise AssertionError("simulated channel must not be labelled real")
            return f"{n} symbols -> {n*spec.SPS} samples after 4x RRC interpolation"
        check("UNIT", mod, "manifest matches stream", stream_fields)

    # ---- error conditions
    errors(tmp)


def pilot_unit():
    a, b = spec.pilot_symbols(), spec.pilot_symbols()
    if not np.array_equal(a, b) or len(a) != 10000 or not np.allclose(np.abs(a), 1) or np.any(a.imag):
        raise AssertionError("pilot not reproducible BPSK")
    x = a.real[32:32 + 1024]
    c = np.correlate(a.real, x, "valid") / 1024
    pk = int(np.argmax(np.abs(c)))
    side = float(np.sort(np.abs(np.delete(c, range(max(pk - 1, 0), pk + 2))))[-1])
    if pk != 32 or side > 0.3:
        raise AssertionError(f"poor acquisition properties peak@{pk} sidelobe {side:.2f}")
    return f"PRBS15, 10000 symbols, detector-window sidelobe {side:.2f}"


def errors(tmp):
    now = datetime.now(timezone.utc)

    def fbfile(**kw):
        base = {"estimated_snr_db": 20.0, "estimated_noise_power": 0.01,
                "measurement_time_utc": now.isoformat(), "measurement_source": T.RECEIVER_SOURCE_LABEL,
                "pilot_id": spec.PILOT_ID}
        base.update(kw)
        d = Path(tempfile.mkdtemp(dir=tmp))
        p = d / "fb.json"
        p.write_text(json.dumps({k: v for k, v in base.items() if v is not None}), encoding="utf-8")
        return p

    E = T.TxError
    check("UNIT", "-", "feedback: valid receiver feedback accepted",
          lambda: f"snr {T.load_receiver_feedback(fbfile())['snr_db']}")
    cases = [
        ("missing file", lambda: T.load_receiver_feedback(Path(tmp) / "nope.json"), "No receiver feedback"),
        ("stale (1 h old)", lambda: T.load_receiver_feedback(fbfile(measurement_time_utc=(now - timedelta(hours=1)).isoformat())), "stale"),
        ("timestamp in future", lambda: T.load_receiver_feedback(fbfile(measurement_time_utc=(now + timedelta(hours=1)).isoformat())), "future"),
        ("timestamp without timezone", lambda: T.load_receiver_feedback(fbfile(measurement_time_utc="2026-01-01T00:00:00")), "timezone"),
        ("legacy label received_bpsk_pilots", lambda: T.load_receiver_feedback(fbfile(measurement_source="received_bpsk_pilots")), "legacy"),
        ("label simulated_awgn_pilots", lambda: T.load_receiver_feedback(fbfile(measurement_source="simulated_awgn_pilots")), "SIMULATED"),
        ("unknown label", lambda: T.load_receiver_feedback(fbfile(measurement_source="magic")), "Unknown"),
        ("wrong pilot id", lambda: T.load_receiver_feedback(fbfile(pilot_id="other")), "pilot"),
        ("missing pilot id", lambda: T.load_receiver_feedback(fbfile(pilot_id=None)), "pilot"),
        ("NaN SNR", lambda: T.load_receiver_feedback(fbfile(estimated_snr_db=float("nan"))), "SNR"),
        ("noise power 0", lambda: T.load_receiver_feedback(fbfile(estimated_noise_power=0)), "noise"),
        ("missing field", lambda: T.load_receiver_feedback(fbfile(estimated_snr_db=None)), "missing"),
    ]
    for name, fn, text in cases:
        check("UNIT", "-", f"feedback rejected: {name}", lambda fn=fn, text=text: expect_fail(fn, text, E))

    def malformed():
        d = Path(tempfile.mkdtemp(dir=tmp))
        (d / "fb.json").write_text("{not json", encoding="utf-8")
        return expect_fail(lambda: T.load_receiver_feedback(d / "fb.json"), "JSON", E)
    check("UNIT", "-", "feedback rejected: malformed JSON", malformed)

    check("UNIT", "-", "simulated: needs inputs", lambda: expect_fail(lambda: T.simulated_channel(), "Simulated mode", E))
    check("UNIT", "-", "simulated: bad noise voltage", lambda: expect_fail(lambda: T.simulated_channel(noise_voltage=3.0), "0..0.5", E))
    check("UNIT", "-", "simulated: non-finite SNR", lambda: expect_fail(lambda: T.simulated_channel(snr_db=float("inf"), noise_power=0.1), "SNR", E))

    def sim_label():
        c = T.simulated_channel(snr_db=15, noise_power=0.03)
        if c["real_receiver_feedback"] or c["provenance"] != "SIMULATED_OFFLINE":
            raise AssertionError("simulated channel mislabelled")
        return "labelled SIMULATED_OFFLINE, real_receiver_feedback=False"
    check("UNIT", "-", "simulated channel never labelled real", sim_label)

    # packet-side errors
    def pk_err(name, setup, text, exc=Exception):
        def run():
            d = Path(tempfile.mkdtemp(dir=tmp))
            return expect_fail(lambda: setup(d), text, exc)
        check("UNIT", "-", f"packets: {name}", run)

    pk_err("missing input file", lambda d: PK.prepare(d / "none.bin", d / "p"), "not found", FileNotFoundError)

    def empty(d):
        (d / "e.bin").write_bytes(b"")
        PK.prepare(d / "e.bin", d / "p")
    pk_err("empty input file", empty, "empty", ValueError)
    pk_err("input is a directory", lambda d: PK.prepare(d, d / "p"), "not found", FileNotFoundError)

    def stale_extra(d):
        (d / "a.bin").write_bytes(b"x" * 3000)
        PK.prepare(d / "a.bin", d / "p")
        (d / "p" / "packet_000009.bin").write_bytes(b"junk")
        T.load_packet_metadata(d / "p")
    pk_err("stale extra packet file", stale_extra, "stale", T.TxError)

    def missing_packet(d):
        (d / "a.bin").write_bytes(b"x" * 3000)
        PK.prepare(d / "a.bin", d / "p")
        (d / "p" / "packet_000001.bin").unlink()
        T.load_packet_metadata(d / "p")
    pk_err("missing packet file", missing_packet, "match metadata", T.TxError)

    def no_meta(d):
        (d / "p").mkdir()
        T.load_packet_metadata(d / "p")
    pk_err("metadata.json missing", no_meta, "metadata.json", T.TxError)

    def bad_meta(d):
        (d / "a.bin").write_bytes(b"x" * 3000)
        PK.prepare(d / "a.bin", d / "p")
        m = json.loads((d / "p" / "metadata.json").read_text())
        m["total_packets"] = 99
        (d / "p" / "metadata.json").write_text(json.dumps(m))
        T.load_packet_metadata(d / "p")
    pk_err("malformed metadata (count inconsistent)", bad_meta, "inconsistent", T.TxError)

    def bad_sha(d):
        (d / "a.bin").write_bytes(b"x" * 3000)
        PK.prepare(d / "a.bin", d / "p")
        m = json.loads((d / "p" / "metadata.json").read_text())
        m["sha256"] = "0" * 64
        (d / "p" / "metadata.json").write_text(json.dumps(m))
        T.build_stream(d / "p", "QPSK", d)
    pk_err("payload SHA differs from metadata", bad_sha, "SHA-256", T.TxError)

    def bad_crc(d):
        (d / "a.bin").write_bytes(b"x" * 3000)
        PK.prepare(d / "a.bin", d / "p")
        f = d / "p" / "packet_000001.bin"
        raw = bytearray(f.read_bytes())
        raw[80] ^= 0xFF
        f.write_bytes(bytes(raw))
        T.build_stream(d / "p", "QPSK", d)
    pk_err("corrupted prepared packet (CRC)", bad_crc, "CRC", T.TxError)

    def unsupported(d):
        (d / "a.bin").write_bytes(b"x" * 100)
        PK.prepare(d / "a.bin", d / "p")
        T.prepare_transmission(T.simulated_channel(snr_db=20, noise_power=0.01), d, d / "p", Stub("256QAM"))
    pk_err("unsupported modulation from AI", unsupported, "unsupported", T.TxError)

    def no_reliable(d):
        (d / "a.bin").write_bytes(b"x" * 100)
        PK.prepare(d / "a.bin", d / "p")
        (d / T.STREAM_NAME).write_bytes(b"OLD")
        (d / T.INFO_NAME).write_text("{}")
        try:
            T.prepare_transmission(T.simulated_channel(snr_db=0, noise_power=0.9), d, d / "p", Stub(T.NO_RELIABLE))
        finally:
            if (d / T.STREAM_NAME).exists() or (d / T.INFO_NAME).exists():
                raise AssertionError("old stream/manifest survived a rejected preparation")
    pk_err("NO_RELIABLE_MODULATION leaves no stale stream", no_reliable, "NO_RELIABLE", T.TxError)

    # live-script validation (no GNU Radio needed)
    live = find("adaptive_sdr_transmitter_live.py")

    def live_checks():
        if not live:
            raise Skip("live script not found")
        L = load_path(live, "live_mod")
        d, info = build_case(tmp, "QPSK", payload_kind("raw", 3000, seed=4))
        mp = d / T.INFO_NAME
        m = L.load_manifest(mp)
        L.validate_stream(m, mp)
        s = d / T.STREAM_NAME
        raw = s.read_bytes()
        s.write_bytes(raw[:-8])
        expect_fail(lambda: L.validate_stream(m, mp), "stale or truncated", L.LiveError)
        b = bytearray(raw)
        b[1000] ^= 1
        s.write_bytes(bytes(b))
        expect_fail(lambda: L.validate_stream(m, mp), "sha-256", L.LiveError)
        s.write_bytes(raw)
        expect_fail(lambda: L.validate_stream(m, mp, samp_rate=2_000_000), "sample rate", L.LiveError)
        expect_fail(lambda: L.validate_stream(m, mp, d / "missing.c64"), "not found", L.LiveError)
        m2 = dict(m)
        m2["samples_per_symbol"] = 8
        expect_fail(lambda: L.validate_stream(m2, mp), "sps", L.LiveError)
        (d / "bad.json").write_text("{oops")
        expect_fail(lambda: L.load_manifest(d / "bad.json"), "JSON", L.LiveError)
        (d / "partial.json").write_text(json.dumps({"modulation": "QPSK"}))
        expect_fail(lambda: L.load_manifest(d / "partial.json"), "missing", L.LiveError)
        expect_fail(lambda: L.find_manifest(d / "none.json"), "not found", L.LiveError)
        return "truncated / bit-flipped / foreign-rate / wrong-sps / bad manifest all rejected"
    check("UNIT", "-", "live script rejects stale or inconsistent streams", live_checks)

    def rf_args():
        if not live:
            raise Skip("live script not found")
        L = load_path(live, "live_mod2")
        ns = argparse.Namespace(serial=None, freq=2.45e9, gain=0.0, allow_high_gain=False)
        expect_fail(lambda: L.validate_rf_args(ns), "serial", L.LiveError)
        ns.serial = "36C3FE5"
        L.validate_rf_args(ns)
        ns.gain = 50
        expect_fail(lambda: L.validate_rf_args(ns), "gain", L.LiveError)
        ns.allow_high_gain = True
        L.validate_rf_args(ns)
        ns.gain = 200
        expect_fail(lambda: L.validate_rf_args(ns), "gain", L.LiveError)
        ns.gain, ns.freq = 0, 9e9
        expect_fail(lambda: L.validate_rf_args(ns), "frequency", L.LiveError)
        ns.freq, ns.serial = 2.45e9, "bad serial!"
        expect_fail(lambda: L.validate_rf_args(ns), "serial", L.LiveError)
        return "serial required, gain cap 20 dB without override, freq range enforced"
    check("UNIT", "-", "RF arguments validated (no hardware touched)", rf_args)

    def dry_default_no_rf():
        if not live:
            raise Skip("live script not found")
        src = live.read_text(encoding="utf-8-sig")
        if 'if a.transmit_rf:' not in src or "action=\"store_true\", help=\"ENABLE real B210" not in src:
            raise AssertionError("RF is not gated behind --transmit-rf")
        return "RF path only entered when --transmit-rf is passed"
    check("STATIC", "-", "software-only is the default", dry_default_no_rf)

    # estimator
    def estimator():
        E_ = load_path(ROOT / "estimate_gnuradio_snr.py", "est")
        rng = np.random.default_rng(11)
        tx = spec.pilot_symbols()
        nv = 0.2
        rx = (0.9 * tx * np.exp(0.7j) + (rng.normal(size=10000) + 1j * rng.normal(size=10000)) * nv / 2 ** .5).astype(np.complex64)
        snr = E_.estimate(rx)[0]
        true = 10 * np.log10(0.81 / nv ** 2)
        if abs(snr - true) > 0.5:
            raise AssertionError(f"estimate {snr:.2f} vs true {true:.2f}")
        alt = np.resize(np.array([1, -1], np.complex64), 10000)
        expect_fail(lambda: E_.estimate((alt + 0.1 * rng.normal(size=10000)).astype(np.complex64)), "correlate", ValueError)
        d = Path(tempfile.mkdtemp(dir=tmp))
        rx.tofile(d / "rx.bin")
        E_.estimate_snr(d / "rx.bin", d / "fb.json", "usrp")
        fb = json.loads((d / "fb.json").read_text())
        if fb["measurement_source"] != "usrp_receiver_pilots":
            raise AssertionError("label")
        E_.estimate_snr(d / "rx.bin", d / "fb_sim.json", "simulated")
        sim = d / "fb_sim.json"
        expect_fail(lambda: T.load_receiver_feedback(sim), "SIMULATED", T.TxError)
        T.load_receiver_feedback(d / "fb.json")
        return f"estimate {snr:.2f} dB vs true {true:.2f} dB; alternating pilot rejected; simulated label refused by transmitter"
    check("UNIT", "-", "SNR estimator uses shared pilot + provenance labels", estimator)


# ------------------------------------------------------------------ GNU RADIO
def gnuradio_checks(tmp):
    live = find("adaptive_sdr_transmitter_live.py")
    if not have_gnuradio():
        for mod in MOD_LIST:
            ROWS.append(("GNURADIO", mod, "RRC pulse shaping dry run + reference check", "NOT RUN", "GNU Radio not importable (use radioconda python)"))
            ROWS.append(("GNURADIO", mod, "GNU Radio chunks_to_symbols == our mapping", "NOT RUN", "GNU Radio not importable"))
        ROWS.append(("GNURADIO", "-", "pilot found at +3400 Hz CFO in shaped stream", "NOT RUN", "GNU Radio not importable"))
        return
    L = load_path(live, "live_gr") if live else None
    for mod in MOD_LIST:
        k = MODS[mod]

        def dry(mod=mod):
            if not L:
                raise Skip("live script not found")
            d, info = build_case(tmp, mod, payload_kind("video", 6000, seed=k))
            mp = d / T.INFO_NAME
            m = L.load_manifest(mp)
            stream = L.validate_stream(m, mp)
            r = L.dry_run(stream, m, d / "adaptive_pulse_shaped.c64", 1.0)
            if "gnuradio.uhd" in sys.modules:
                raise AssertionError("UHD was imported during a dry run")
            return (f"{r['samples']} samples (= {info['stream_symbols']} x {spec.SPS}); RRC vs numpy "
                    f"{max(r['err_head'], r['err_tail']):.1e}; RMS {r['rms']:.3f} peak {r['peak']:.3f}")
        check("GNURADIO", mod, "RRC pulse shaping dry run + reference check", dry)

        def gr_map(mod=mod, k=k):
            from gnuradio import gr, blocks, digital
            data = payload_kind("raw", 1114, seed=100 + k)
            bits = np.unpackbits(np.frombuffer(data, np.uint8))
            bits = np.pad(bits, (0, (-len(bits)) % k))
            tb = gr.top_block()
            src = blocks.vector_source_b(bits.tolist(), False)
            pack = blocks.pack_k_bits_bb(k)
            mapper = digital.chunks_to_symbols_bc(points_for(k).tolist(), 1)
            sink = blocks.vector_sink_c()
            tb.connect(src, pack, mapper, sink)
            tb.run()
            got = np.asarray(sink.data(), dtype=np.complex64)
            if not np.allclose(got, bytes_to_symbols(data, mod), atol=1e-6):
                raise AssertionError("GNU Radio mapper output differs")
            return f"{len(got)} symbols identical"
        check("GNURADIO", mod, "GNU Radio chunks_to_symbols == our mapping", gr_map)

    def pilot_cfo():
        det = find("detect_sdr_pilot_cfo.py")
        if not det or not L:
            raise Skip("detect_sdr_pilot_cfo.py not found")
        D = load_path(det, "detcfo")
        d, info = build_case(tmp, "QPSK", payload_kind("image", 4000, seed=5))
        mp = d / T.INFO_NAME
        m = L.load_manifest(mp)
        L.dry_run(L.validate_stream(m, mp), m, d / "adaptive_pulse_shaped.c64", 1.0)
        tx = np.fromfile(d / "adaptive_pulse_shaped.c64", dtype=np.complex64)[:60000]
        rng = np.random.default_rng(3)
        offset, cfo = 9000, 3400.0
        rx = (rng.normal(size=offset + len(tx) + 5000) + 1j * rng.normal(size=offset + len(tx) + 5000)) * (0.03 * np.sqrt(np.mean(np.abs(tx) ** 2)))
        rx[offset:offset + len(tx)] += tx * np.exp(2j * np.pi * cfo * np.arange(len(tx)) / spec.SAMPLE_RATE)
        res = D.detect(tx, rx.astype(np.complex64))
        coh, _, pos, est = res[0]
        want = offset + D.REF_SKIP
        if abs(pos - want) > 2 or abs(est - cfo) > 100 or coh < 0.8:
            raise AssertionError(f"pos {pos} (want {want}), CFO {est:.0f}, coherence {coh:.3f}")
        return f"pilot at {pos} (true {want}), CFO {est:.1f} Hz (true {cfo:.0f}), coherence {coh:.4f}  [synthetic channel]"
    check("GNURADIO", "QPSK", "pilot found at +3400 Hz CFO in the REAL shaped stream", pilot_cfo)


# ------------------------------------------------------------------ AI
def ai_checks(tmp):
    import ai_reliability_guard as guard
    have = guard.MODEL_PATH.is_file() and guard.DATA_PATH.is_file()
    if not have:
        ROWS.append(("AI", "-", "real Random-Forest + guard selection", "NOT RUN",
                     "model .pkl / 50,000-row CSV not present in this folder (excluded from ZIP). "
                     "Stub selector used only for plumbing tests."))

        def no_model():
            d = Path(tempfile.mkdtemp(dir=tmp))
            (d / "a.bin").write_bytes(b"x" * 100)
            PK.prepare(d / "a.bin", d / "p")
            T.prepare_transmission(T.simulated_channel(snr_db=20, noise_power=0.01), d, d / "p")
        check("AI", "-", "missing model gives a clear error, no fallback modulation",
              lambda: expect_fail(no_model, "model or dataset unavailable", T.TxError))
        return
    pairs = [(8.0, 0.16), (14.0, 0.04), (20.0, 0.01), (28.0, 0.002)]
    for snr, noise in pairs:
        def real(snr=snr, noise=noise):
            d = Path(tempfile.mkdtemp(dir=tmp))
            (d / "a.bin").write_bytes(payload_kind("image", 3000, seed=8))
            PK.prepare(d / "a.bin", d / "p")
            ch = T.simulated_channel(snr_db=snr, noise_power=noise)
            try:
                mod, info = T.prepare_transmission(ch, d, d / "p")
            except T.TxError as e:
                if "NO_RELIABLE" in str(e):
                    return f"SNR {snr} dB: AI/guard refused (valid outcome)"
                raise
            got = decode_stream(d / T.STREAM_NAME, info)
            ok = hashlib.sha256(got).hexdigest() == info["source_file"]["sha256"]
            if not ok:
                raise AssertionError("loopback SHA mismatch")
            return f"SNR {snr} dB -> AI selected {mod}; stream loopback SHA ok"
        check("AI", "-", f"real AI selector, simulated SNR {snr} dB", real)


# ------------------------------------------------------------------ project
def check_project(tx_dir):
    tx_dir = Path(tx_dir)
    mp = tx_dir / T.INFO_NAME
    live = find("adaptive_sdr_transmitter_live.py")

    def manifest():
        if not mp.is_file():
            raise AssertionError(f"{mp} missing - run adaptive_sdr_transmitter.py first")
        m = json.loads(mp.read_text(encoding="utf-8-sig"))
        if m.get("manifest_version") != T.MANIFEST_VERSION:
            raise AssertionError("old-format manifest; re-run adaptive_sdr_transmitter.py")
        return (f"{m['modulation']}, {m['packets']} packets, {m['stream_symbols']} symbols, "
                f"channel {m['channel_estimate']['provenance']}, "
                f"live-adaptive={m['adaptive_live_channel_estimation']}")
    check("PROJECT", "-", "manifest present and current", manifest)
    if not mp.is_file():
        return
    m = json.loads(mp.read_text(encoding="utf-8-sig"))
    stream = tx_dir / m["stream_file"]

    def sha():
        if sha256_file(stream) != m["stream_sha256"]:
            raise AssertionError("stream SHA-256 != manifest")
        return "stream SHA-256 matches manifest"
    check("PROJECT", m["modulation"], "stream == manifest", sha)

    def loop():
        got = decode_stream(stream, m)
        if hashlib.sha256(got).hexdigest() != m["source_file"]["sha256"]:
            raise AssertionError("decoded file SHA-256 != source SHA-256")
        return f"pilot ok; {m['packets']} packets CRC ok; recovered SHA-256 == source ({m['source_file']['name']})"
    check("PROJECT", m["modulation"], "ideal loopback of the REAL stream", loop)

    def shaped():
        f = tx_dir / "adaptive_pulse_shaped.c64"
        if not f.is_file():
            raise Skip("run the dry run first (adaptive_sdr_transmitter_live.py)")
        n = f.stat().st_size // 8
        if n != m["expected_pulse_shaped_samples"]:
            raise AssertionError(f"{n} samples, expected {m['expected_pulse_shaped_samples']}")
        if f.stat().st_mtime + 1 < stream.stat().st_mtime:
            raise AssertionError("shaped file is older than the stream (stale)")
        return f"{n} samples = symbols x {spec.SPS}, newer than stream"
    check("PROJECT", m["modulation"], "dry-run output matches stream", shaped)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ report
def report(as_json=None):
    for mod in MOD_LIST:
        pass
    ROWS.append(("HARDWARE", "-", "UHD device detection (uhd_find_devices)", "NOT RUN", "no USRP connected"))
    ROWS.append(("HARDWARE", "-", "RF transmission / spectrum check", "NOT RUN", "no USRP connected; not attempted"))
    ROWS.append(("HARDWARE", "-", "receiver synchronisation & over-the-air file recovery", "NOT RUN", "hardware stage"))
    ROWS.append(("HARDWARE", "-", "real receiver-measured SNR feedback", "NOT RUN", "needs Laptop 2 + USRP evidence"))
    w = max(len(r[2]) for r in ROWS)
    print("\n" + "=" * 100)
    for cat, mod, name, status, detail in ROWS:
        if status == "PASS" and not VERBOSE and cat == "UNIT" and "roundtrip" not in name and "loopback" not in name:
            pass
        print(f"[{status:7s}] {cat:8s} {mod:6s} {name:{min(w, 70)}s} {detail if (status != 'PASS' or VERBOSE) else ''}")
    print("=" * 100)
    print("\nSUMMARY BY MODULATION (UNIT + GNU Radio + Project rows)")
    print(f"{'mod':6s} {'PASS':>5s} {'FAIL':>5s} {'NOT RUN':>8s}")
    for mod in MOD_LIST:
        rs = [r for r in ROWS if r[1] == mod]
        print(f"{mod:6s} {sum(r[3]=='PASS' for r in rs):5d} {sum(r[3]=='FAIL' for r in rs):5d} {sum(r[3]=='NOT RUN' for r in rs):8d}")
    tot = {s: sum(r[3] == s for r in ROWS) for s in ("PASS", "FAIL", "NOT RUN")}
    print(f"\nTOTAL: {tot['PASS']} PASS, {tot['FAIL']} FAIL, {tot['NOT RUN']} NOT RUN")
    print("NOT RUN items are NOT verified. Hardware rows can only be verified with the USRP.")
    if as_json:
        Path(as_json).write_text(json.dumps([dict(zip(("category", "modulation", "test", "status", "detail"), r)) for r in ROWS], indent=2))
    return 1 if tot["FAIL"] else 0


VERBOSE = False


def main(argv=None):
    global VERBOSE
    p = argparse.ArgumentParser()
    p.add_argument("--check-project", action="store_true", help="verify the real prepared stream in transmitter/")
    p.add_argument("--tx-dir", type=Path, default=ROOT / "transmitter")
    p.add_argument("--skip-gnuradio", action="store_true")
    p.add_argument("--verbose", "-v", action="store_true")
    p.add_argument("--json", type=Path)
    a = p.parse_args(argv)
    VERBOSE = a.verbose
    if a.check_project:
        check_project(a.tx_dir)
        return report(a.json)
    tmp = tempfile.mkdtemp(prefix="asdr_verify_")
    try:
        static_checks()
        unit_checks(tmp)
        if a.skip_gnuradio:
            ROWS.append(("GNURADIO", "-", "all GNU Radio tests", "NOT RUN", "--skip-gnuradio"))
        else:
            gnuradio_checks(tmp)
        ai_checks(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return report(a.json)


if __name__ == "__main__":
    sys.exit(main())
