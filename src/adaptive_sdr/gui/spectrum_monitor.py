"""Live USRP spectrum acquisition and analysis for the desktop monitor."""

from __future__ import annotations

import math
import time

import numpy as np

from adaptive_sdr.spectrum import SpectrumMonitor, detect_interference, energy_detect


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
                serials = []
                for address in found:
                    match = re.search(r"(?:^|[, ])serial=([^, ]+)", address)
                    if match:
                        serials.append(match.group(1))
                self.devices["values"] = serials
                if serials and self.serial.get() not in serials:
                    self.serial.set(serials[0])
                self.status.set(f"Detected {len(serials)} UHD device(s)")
            except Exception as exc:
                self.status.set(f"Device discovery unavailable: {exc}")

        def start(self):
            if self.thread and self.thread.is_alive():
                return
            try:
                serial = self.serial.get().strip()
                frequency = float(self.frequency.get()) * 1e6
                rate = float(self.rate.get()) * 1e6
                gain = float(self.gain.get())
                noise = float(self.noise.get())
                if not serial or min(frequency, rate, noise) <= 0:
                    raise ValueError("Select a device and enter positive frequency, rate and calibrated noise power")
                if not all(math.isfinite(v) for v in (frequency, rate, gain, noise)):
                    raise ValueError("All radio settings must be finite")
            except ValueError as exc:
                messagebox.showerror("Invalid settings", str(exc))
                return
            self.stop_event.clear()
            self.thread = threading.Thread(
                target=self.acquire,
                args=(serial, frequency, rate, gain, noise),
                daemon=True,
                name="asdr-spectrum-rx",
            )
            self.thread.start()
            self.status.set("Opening USRP and starting receive stream…")

        def acquire(self, serial, frequency, rate, gain, noise):
            session = None
            try:
                config = RadioConfig(
                    frequency_hz=frequency,
                    sample_rate=rate,
                    gain_db=gain,
                    channels=(0,),
                    serial=serial,
                )
                session = RadioSession(UHDBackend(), config)
                self.session = session
                session.open()
                session.start_rx()
                self.publish({"status": f"Receiving live IQ from B210 {serial}"})
                while not self.stop_event.is_set():
                    block = session.receive(4096, timeout=0.25)
                    if block.shape[1] < 8:
                        continue
                    result = analyze_iq_window(
                        block[0],
                        center_frequency_hz=frequency,
                        sample_rate=rate,
                        noise_power=noise,
                    )
                    self.publish(result)
            except Exception as exc:
                self.publish({"status": f"RX stopped: {type(exc).__name__}: {exc}"})
            finally:
                if session is not None:
                    try:
                        session.close()
                    except Exception as exc:
                        self.publish({"status": f"Radio close error: {exc}"})
                self.session = None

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
                else:
                    result = self.latest
                    occ = result["occupancy"]
                    interference = result["interference"]
                    state = result["snapshot"]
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

        def stop(self):
            self.stop_event.set()
            self.status.set("Stopping receive stream…")

        def close(self):
            self.stop_event.set()
            self.root.destroy()

    root = tk.Tk()
    SpectrumMonitorApp(root)
    root.mainloop()
