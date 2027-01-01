"""Live USRP spectrum acquisition and analysis for the desktop monitor."""

from __future__ import annotations

import math
import time

import numpy as np

from adaptive_sdr.spectrum import SpectrumMonitor, SpectrumScanService, detect_interference, energy_detect


def analyze_iq_window(
    samples,
    *,
    center_frequency_hz: float,
    sample_rate: float,
    noise_power: float,
    timestamp_s: float | None = None,
    monitor: SpectrumMonitor | None = None,
):
    """Analyze one real RX IQ window and publish its occupancy telemetry."""
    x = np.asarray(samples, dtype=np.complex128)
    if x.ndim != 1 or x.size < 8 or not np.isfinite(x).all():
        raise ValueError("samples must be a finite 1-D IQ window with at least 8 samples")
    center = float(center_frequency_hz)
    rate = float(sample_rate)
    noise = float(noise_power)
    if not math.isfinite(center) or center <= 0:
        raise ValueError("center_frequency_hz must be positive and finite")
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("sample_rate must be positive and finite")
    if not math.isfinite(noise) or noise <= 0:
        raise ValueError("noise_power must be positive and finite")

    occupancy = energy_detect(x, noise)
    interference = detect_interference(x, noise)
    window = np.hanning(x.size)
    spectrum = np.fft.fftshift(np.fft.fft(x * window))
    power = np.abs(spectrum) ** 2 / max(float(np.sum(window ** 2)), np.finfo(float).tiny)
    power_db = 10.0 * np.log10(np.maximum(power, np.finfo(float).tiny))
    frequencies = center + np.fft.fftshift(np.fft.fftfreq(x.size, d=1.0 / rate))
    timestamp = time.time() if timestamp_s is None else float(timestamp_s)

    if monitor is None:
        monitor = SpectrumMonitor()
    snapshot = monitor.update(
        center,
        occupied=occupancy.occupied,
        interference_type=interference.interference_type,
        snr_db=occupancy.snr_db,
        timestamp_s=timestamp,
    )
    return {
        "frequencies_hz": frequencies,
        "power_db": power_db,
        "occupancy": occupancy,
        "interference": interference,
        "snapshot": snapshot,
        "monitor": monitor,
    }


def parse_scan_frequencies(scan_text: str, fallback_mhz: float) -> tuple[float, ...]:
    """Parse a comma-separated MHz allow-list, falling back to the center field."""
    if not isinstance(scan_text, str):
        raise ValueError("scan frequencies must be text")
    try:
        fallback = float(fallback_mhz)
        values = tuple(float(part.strip()) for part in scan_text.split(",") if part.strip())
        if not values:
            values = (fallback,)
    except (TypeError, ValueError) as exc:
        raise ValueError("enter valid positive MHz frequencies") from exc
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("scan frequencies must be positive finite MHz values")
    if len(set(values)) != len(values):
        raise ValueError("scan frequencies must be unique")
    return tuple(value * 1e6 for value in values)


def run():
    """Launch the Tkinter desktop spectrum monitor."""
    import queue
    import re
    import threading
    import tkinter as tk
    from tkinter import messagebox, ttk

    from adaptive_sdr.hardware import RadioConfig, RadioSession
    from adaptive_sdr.hardware.uhd_backend import UHDBackend, discover

    class SpectrumMonitorApp:
        def __init__(self, root):
            self.root = root
            root.title("Adaptive SDR Pro — Real-Time Spectrum Monitor")
            root.geometry("1080x720")
            self.updates = queue.Queue(maxsize=1)
            self.stop_event = threading.Event()
            self.thread = None
            self.session = None
            self.latest = None

            controls = ttk.LabelFrame(root, text="USRP B210 receive settings", padding=10)
            controls.pack(fill="x", padx=12, pady=10)
            self.serial = tk.StringVar()
            self.frequency = tk.StringVar(value="2450")
            self.scan_frequencies = tk.StringVar(value="")
            self.rate = tk.StringVar(value="1")
            self.gain = tk.StringVar(value="35")
            self.noise = tk.StringVar(value="")
            self.status = tk.StringVar(value="Stopped — no RF samples acquired")

            ttk.Label(controls, text="Device serial").grid(row=0, column=0, sticky="w")
            self.devices = ttk.Combobox(controls, textvariable=self.serial, width=22)
            self.devices.grid(row=0, column=1, padx=5, pady=4)
            ttk.Button(controls, text="Detect B210", command=self.refresh_devices).grid(row=0, column=2, padx=5)
            ttk.Label(controls, text="Center frequency (MHz)").grid(row=0, column=3, sticky="w")
            ttk.Entry(controls, textvariable=self.frequency, width=12).grid(row=0, column=4, padx=5)
            ttk.Label(controls, text="Sample rate (MS/s)").grid(row=0, column=5, sticky="w")
            ttk.Entry(controls, textvariable=self.rate, width=10).grid(row=0, column=6, padx=5)
            ttk.Label(controls, text="Scan frequencies (MHz, comma-separated)").grid(row=2, column=0, sticky="w")
            ttk.Entry(controls, textvariable=self.scan_frequencies, width=48).grid(row=2, column=1, columnspan=4, sticky="w", padx=5)
            ttk.Label(controls, text="RX gain (dB)").grid(row=1, column=0, sticky="w")
            ttk.Entry(controls, textvariable=self.gain, width=10).grid(row=1, column=1, padx=5)
            ttk.Label(controls, text="Calibrated noise power").grid(row=1, column=3, sticky="w")
            ttk.Entry(controls, textvariable=self.noise, width=12).grid(row=1, column=4, padx=5)
            ttk.Button(controls, text="Start monitoring", command=self.start).grid(row=1, column=5, padx=5)
            ttk.Button(controls, text="Stop", command=self.stop).grid(row=1, column=6, padx=5)

            self.canvas = tk.Canvas(root, background="#101820", height=430, highlightthickness=0)
            self.canvas.pack(fill="both", expand=True, padx=12, pady=8)
            self.metrics = ttk.Label(root, textvariable=self.status, padding=8)
            self.metrics.pack(fill="x", padx=12, pady=(0, 8))
            self.refresh_devices()
            root.protocol("WM_DELETE_WINDOW", self.close)
            root.after(100, self.refresh_view)

        def refresh_devices(self):
            try:
                found = discover()
                devices = []
                for address in found:
                    match = re.search(r"(?:^|[, ])serial=([^, ]+)", address)
                    devices.append(match.group(1) if match else address)
                self.devices["values"] = devices
                if len(devices) == 1 and self.serial.get() not in devices:
                    self.serial.set(devices[0])
                self.status.set(f"Detected {len(devices)} UHD device(s)")
            except Exception as exc:
                self.status.set(f"Device discovery unavailable: {exc}")

        def start(self):
            if self.thread and self.thread.is_alive():
                return
            try:
                serial = self.serial.get().strip()
                frequency = float(self.frequency.get()) * 1e6
                frequencies = parse_scan_frequencies(self.scan_frequencies.get(), frequency / 1e6)
                rate = float(self.rate.get()) * 1e6
                gain = float(self.gain.get())
                noise = float(self.noise.get())
                if min(frequency, rate, noise) <= 0:
                    raise ValueError("Enter positive frequency, rate and calibrated noise power. If only one UHD device is connected, serial may be left blank.")
                if not all(math.isfinite(v) for v in (frequency, rate, gain, noise)):
                    raise ValueError("All radio settings must be finite")
            except ValueError as exc:
                messagebox.showerror("Invalid settings", str(exc))
                return
            self.stop_event.clear()
            self.thread = threading.Thread(
                target=self.acquire,
                args=(serial, frequencies, rate, gain, noise),
                daemon=True,
                name="asdr-spectrum-rx",
            )
            self.thread.start()
            self.status.set("Opening USRP and starting receive stream…")

        def acquire(self, serial, frequencies, rate, gain, noise):
            session_holder = {"session": None}

            def capture(frequency_hz):
                if self.stop_event.is_set():
                    raise RuntimeError("spectrum scan stopped")
                config = RadioConfig(
                    frequency_hz=frequency_hz,
                    sample_rate=rate,
                    gain_db=gain,
                    channels=(0,),
                    serial=serial,
                )
                session = RadioSession(UHDBackend(), config)
                session_holder["session"] = session
                try:
                    session.open()
                    session.start_rx()
                    block = session.receive(4096, timeout=0.5)
                    if block.shape[1] < 256:
                        raise RuntimeError("insufficient IQ samples for spectrum scan")
                    return block[0]
                finally:
                    try:
                        session.close()
                    finally:
                        session_holder["session"] = None

            try:
                scanner = SpectrumScanService(
                    frequencies,
                    sample_rate_hz=rate,
                    noise_power=noise,
                    capture=capture,
                    fft_size=256,
                    waterfall_depth=120,
                )
                self.publish({"status": f"Scanning {len(frequencies)} frequency channel(s) on UHD device {serial}"})
                while not self.stop_event.is_set():
                    snapshot = scanner.scan_once()
                    selected = scanner.select_channel()
                    snapshot = scanner.snapshot()
                    latest = snapshot.rows[-1]
                    self.publish({
                        "status": (
                            f"RF scan complete | {len(frequencies)} frequencies"
                            f" | selected: {'none' if selected is None else f'{selected / 1e6:.3f} MHz'}"
                            f" | latest: {latest.frequency_hz / 1e6:.3f} MHz"
                            f" | SNR: {latest.snr_db:.1f} dB"
                            f" | interference: {latest.interference_type}"
                        ),
                        "scan": snapshot,
                    })
            except Exception as exc:
                if not self.stop_event.is_set():
                    self.publish({"status": f"RX scan stopped: {type(exc).__name__}: {exc}"})
            finally:
                session = session_holder["session"]
                if session is not None:
                    try:
                        session.close()
                    except Exception:
                        pass
                session_holder["session"] = None

        def publish(self, value):
            try:
                self.updates.put_nowait(value)
            except queue.Full:
                try:
                    self.updates.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.updates.put_nowait(value)
                except queue.Full:
                    pass

        def refresh_view(self):
            try:
                while True:
                    self.latest = self.updates.get_nowait()
            except queue.Empty:
                pass
            if self.latest:
                if "status" in self.latest:
                    self.status.set(self.latest["status"])
                    if "scan" in self.latest:
                        self.draw_waterfall(self.latest["scan"])
                else:
                    result = self.latest
                    occ = result["occupancy"]
                    interference = result["interference"]
                    self.status.set(
                        f"RF live | Occupancy: {'OCCUPIED' if occ.occupied else 'AVAILABLE'}"
                        f" | SNR: {occ.snr_db:.1f} dB"
                        f" | Interference: {interference.interference_type}"
                        f" | Peak: {interference.peak_to_median_db:.1f} dB"
                        f" | Updated: {time.strftime('%H:%M:%S')}"
                    )
                    self.draw_spectrum(result["frequencies_hz"], result["power_db"])
            self.root.after(100, self.refresh_view)

        def draw_spectrum(self, frequencies, power_db):
            canvas = self.canvas
            canvas.delete("all")
            width = max(canvas.winfo_width(), 100)
            height = max(canvas.winfo_height(), 100)
            left, right, top, bottom = 58, width - 20, 24, height - 42
            canvas.create_text(12, 12, anchor="nw", fill="#e8edf2",
                               text="LIVE RX POWER SPECTRUM (dB, relative IQ units)")
            low, high = float(np.percentile(power_db, 5)), float(np.percentile(power_db, 99.5))
            if not math.isfinite(low + high) or high <= low:
                return
            high += 3.0
            low -= 3.0
            for index in range(5):
                y = top + (bottom - top) * index / 4
                value = high - (high - low) * index / 4
                canvas.create_line(left, y, right, y, fill="#344451")
                canvas.create_text(left - 8, y, anchor="e", fill="#c5d0d9", text=f"{value:.1f}")
            stride = max(1, len(frequencies) // max(1, right - left))
            points = []
            f0, f1 = float(frequencies[0]), float(frequencies[-1])
            for index in range(0, len(frequencies), stride):
                x = left + (right - left) * (float(frequencies[index]) - f0) / max(f1 - f0, 1.0)
                y = bottom - (bottom - top) * (float(power_db[index]) - low) / (high - low)
                points.extend((x, y))
            if len(points) >= 4:
                canvas.create_line(*points, fill="#42d6a4", width=1.5)
            canvas.create_line(left, bottom, right, bottom, fill="#c5d0d9")
            canvas.create_text(left, bottom + 18, anchor="w", fill="#c5d0d9", text=f"{f0 / 1e6:.3f} MHz")
            canvas.create_text(right, bottom + 18, anchor="e", fill="#c5d0d9", text=f"{f1 / 1e6:.3f} MHz")
            canvas.create_text((left + right) / 2, bottom + 18, fill="#c5d0d9", text="Frequency")

        def draw_waterfall(self, snapshot):
            canvas = self.canvas
            canvas.delete("all")
            width = max(canvas.winfo_width(), 100)
            height = max(canvas.winfo_height(), 100)
            rows = snapshot.waterfall_rows[-120:]
            if not rows:
                return
            matrix = np.asarray(rows, dtype=float)
            low = float(np.percentile(matrix, 5))
            high = float(np.percentile(matrix, 99))
            if not math.isfinite(low + high) or high <= low:
                return
            left, right, top, bottom = 64, width - 20, 28, height - 42
            canvas.create_text(12, 10, anchor="nw", fill="#e8edf2",
                               text="MULTI-FREQUENCY WATERFALL — newer scans at bottom")
            for row_index, row in enumerate(matrix):
                y0 = top + (bottom - top) * row_index / max(1, len(matrix))
                y1 = top + (bottom - top) * (row_index + 1) / max(1, len(matrix))
                stride = max(1, len(row) // max(1, right - left))
                for col in range(0, len(row), stride):
                    value = min(1.0, max(0.0, (float(row[col]) - low) / (high - low)))
                    # Monochrome intensity avoids implying calibrated absolute power.
                    shade = int(24 + value * 190)
                    color = f"#{shade:02x}{shade:02x}{shade:02x}"
                    x0 = left + (right - left) * col / len(row)
                    x1 = left + (right - left) * min(len(row), col + stride) / len(row)
                    canvas.create_rectangle(x0, y0, x1 + 1, y1 + 1, fill=color, outline="")
            canvas.create_text(left, bottom + 18, anchor="w", fill="#c5d0d9",
                               text=f"{snapshot.waterfall_frequencies_hz[0] / 1e6:.3f} MHz scan start")
            canvas.create_text(right, bottom + 18, anchor="e", fill="#c5d0d9",
                               text=f"{snapshot.waterfall_frequencies_hz[-1] / 1e6:.3f} MHz scan end")
            if snapshot.selected_frequency_hz is not None:
                canvas.create_text((left + right) / 2, 10, fill="#42d6a4",
                                   text=f"Advisory selected channel: {snapshot.selected_frequency_hz / 1e6:.3f} MHz")

        def stop(self):
            self.stop_event.set()
            self.status.set("Stopping receive stream…")

        def close(self):
            self.stop_event.set()
            self.root.destroy()

    root = tk.Tk()
    SpectrumMonitorApp(root)
    root.mainloop()
