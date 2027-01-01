"""Initial persistent UHD adapter. Hardware validation required."""
import numpy as np
import time


def discover():
    import uhd
    return [str(addr) for addr in uhd.find_devices("")]


class UHDBackend:
    def __init__(self, *, allow_tx=False):
        self.allow_tx = allow_tx
        self.device = None
        self.tx = None
        self.rx = None
        self.config = None
        self.tx_events = {}
        self.tx_short_writes = 0
        self.rx_errors = 0
        self.rx_overflows = 0
        self.rx_timeouts = 0
        self._rx_active = False
        self._tx_active = False
        self._tx_started = False
        self._tx_end_time_s = None

    def open(self, config):
        import uhd
        if self.device is not None:
            raise RuntimeError("already open")
        self.config = config
        try:
            if config.serial:
                device_args = config.serial if "=" in config.serial else "serial=" + config.serial
            else:
                found = [str(address) for address in uhd.find_devices("")]
                if not found:
                    raise RuntimeError("no compatible UHD device found")
                if len(found) != 1:
                    raise ValueError("multiple UHD devices found; select a device or provide its serial")
                device_args = found[0]
            self.device = uhd.usrp.MultiUSRP(device_args)
            tx_config = config.tx_settings()
            for c in config.channels:
                self.device.set_rx_rate(config.sample_rate, c)
                self.device.set_rx_freq(uhd.types.TuneRequest(config.frequency_hz), c)
                self.device.set_rx_gain(config.gain_db, c)
                if config.bandwidth_hz is not None:
                    self.device.set_rx_bandwidth(config.bandwidth_hz, c)
                if config.antenna:
                    self.device.set_rx_antenna(config.antenna, c)
                if self.allow_tx:
                    self.device.set_tx_rate(tx_config.sample_rate, c)
                    self.device.set_tx_freq(uhd.types.TuneRequest(tx_config.frequency_hz), c)
                    self.device.set_tx_gain(tx_config.gain_db, c)
                    if tx_config.bandwidth_hz is not None:
                        self.device.set_tx_bandwidth(tx_config.bandwidth_hz, c)
                    if tx_config.antenna:
                        self.device.set_tx_antenna(tx_config.antenna, c)
            args = uhd.usrp.StreamArgs("fc32", "sc16")
            args.channels = list(config.channels)
            self.rx = self.device.get_rx_stream(args)
            if self.allow_tx:
                self.tx = self.device.get_tx_stream(args)
        except Exception:
            self.close()
            raise

    def retune(self, frequency_hz, *, tx_frequency_hz=None):
        """Safely retune RX and enabled TX while no stream is active."""
        from dataclasses import replace

        value = float(frequency_hz)
        if not np.isfinite(value) or value <= 0:
            raise ValueError("frequency_hz must be positive and finite")
        tx_value = value if tx_frequency_hz is None else float(tx_frequency_hz)
        if not np.isfinite(tx_value) or tx_value <= 0:
            raise ValueError("tx_frequency_hz must be positive and finite")
        if self.device is None or self.config is None:
            raise RuntimeError("device not open")
        if self._rx_active or self._tx_active:
            raise RuntimeError("cannot retune while an RX or TX stream is active")
        previous_rx = self.config.frequency_hz
        previous_tx = self.config.tx_settings().frequency_hz
        try:
            for channel in self.config.channels:
                self.device.set_rx_freq(value, channel)
                if self.tx is not None:
                    self.device.set_tx_freq(tx_value, channel)
        except Exception:
            # Roll back every configured direction before propagating failure.
            for channel in self.config.channels:
                try:
                    self.device.set_rx_freq(previous_rx, channel)
                except Exception:
                    pass
                if self.tx is not None:
                    try:
                        self.device.set_tx_freq(previous_tx, channel)
                    except Exception:
                        pass
            raise
        self.config = replace(
            self.config, frequency_hz=value, tx_frequency_hz=tx_value
        )
        return value

    def send(self, samples, timeout=0.1):
        import uhd
        if not self.allow_tx or self.tx is None:
            raise PermissionError("RF transmission not enabled")
        if self._rx_active:
            raise RuntimeError("stop continuous RX before TX")
        md = uhd.types.TXMetadata()
        md.start_of_burst = not self._tx_started
        md.end_of_burst = not self._tx_active
        n = self.tx.send(samples, md, timeout)
        if n < samples.shape[1]:
            self.tx_short_writes += 1
        self.poll_tx_events()
        if self._tx_active and n:
            self._tx_started = True
        return n

    def get_time_now(self):
        """Return the USRP hardware time in seconds."""
        if self.device is None:
            raise RuntimeError("device not open")
        return float(self.device.get_time_now().get_real_secs())

    def get_time_now_ns(self):
        """Return USRP hardware time in integer nanoseconds."""
        return int(round(self.get_time_now() * 1_000_000_000))

    def set_time_next_pps(self, seconds=0.0):
        """Schedule the USRP hardware time reset at the next external PPS edge."""
        if self.device is None:
            raise RuntimeError("device not open")
        value = float(seconds)
        if not np.isfinite(value) or value < 0:
            raise ValueError("hardware time must be finite and non-negative")
        import uhd
        self.device.set_time_next_pps(uhd.types.TimeSpec(value))

    def wait_for_external_reference(self, timeout=5.0):
        """Wait for the motherboard ref_locked sensor; false means no lock."""
        if self.device is None:
            raise RuntimeError("device not open")
        value = float(timeout)
        if not np.isfinite(value) or not 0 < value <= 60:
            raise ValueError("timeout must be in (0, 60]")
        deadline = time.monotonic() + value
        while time.monotonic() < deadline:
            try:
                locked = self.device.get_mboard_sensor("ref_locked").to_bool()
            except Exception:
                return False
            if locked:
                return True
            time.sleep(0.05)
        return False

    def configure_external_timebase(self):
        """Select external 10 MHz/PPS references; caller must provide and verify them."""
        if self.device is None:
            raise RuntimeError("device not open")
        self.device.set_clock_source("external")
        self.device.set_time_source("external")

    def send_at(self, samples, device_time_s, timeout=0.1):
        """Submit a TX block with UHD hardware-time metadata."""
        import uhd
        if not self.allow_tx or self.tx is None or not self._tx_active or self._rx_active:
            raise PermissionError("timed TX requires an active TX-enabled stream")
        when = float(device_time_s)
        if not np.isfinite(when) or when < 0:
            raise ValueError("device_time_s must be finite and non-negative")
        md = uhd.types.TXMetadata()
        md.start_of_burst = not self._tx_started
        md.end_of_burst = False
        md.has_time_spec = True
        md.time_spec = uhd.types.TimeSpec(when)
        n = self.tx.send(samples, md, timeout)
        if n < samples.shape[1]:
            self.tx_short_writes += 1
        self.poll_tx_events()
        if n:
            self._tx_started = True
            tx_rate = float(self.config.tx_settings().sample_rate)
            self._tx_end_time_s = when + n / tx_rate
        return n

    def receive_at(self, count, device_time_s, timeout=0.1):
        """Schedule a finite RX capture using the USRP hardware time register."""
        import uhd
        if self.rx is None or self._rx_active or self._tx_active:
            raise RuntimeError("timed RX unavailable while another stream is active")
        if type(count) is not int or count <= 0:
            raise ValueError("count must be a positive integer")
        when = float(device_time_s)
        if not np.isfinite(when) or when < 0:
            raise ValueError("device_time_s must be finite and non-negative")
        cmd = uhd.types.StreamCMD(uhd.types.StreamMode.num_done)
        cmd.num_samps = count
        cmd.stream_now = False
        cmd.time_spec = uhd.types.TimeSpec(when)
        self.rx.issue_stream_cmd(cmd)
        out = np.empty((len(self.config.channels), count), dtype=np.complex64)
        md = uhd.types.RXMetadata()
        n = self.rx.recv(out, md, timeout)
        if md.error_code != uhd.types.RXMetadataErrorCode.none:
            self.rx_errors += 1
            if md.error_code == uhd.types.RXMetadataErrorCode.overflow:
                self.rx_overflows += 1
            if md.error_code == uhd.types.RXMetadataErrorCode.timeout:
                self.rx_timeouts += 1
            raise RuntimeError(str(md.strerror()))
        return out[:, :n].copy()

    def poll_tx_events(self, limit=64):
        """Drain available asynchronous UHD events without waiting."""
        if limit < 1:
            raise ValueError("limit must be positive")
        if self.tx is None:
            return {}
        import uhd
        md = uhd.types.TXAsyncMetadata()
        events = {}
        for _ in range(limit):
            if not self.tx.recv_async_msg(md, 0.0):
                break
            name = str(md.event_code)
            events[name] = events.get(name, 0) + 1
            self.tx_events[name] = self.tx_events.get(name, 0) + 1
        return events

    def readback(self):
        """Read actual device settings without enabling RF transmission."""
        if self.device is None:
            raise RuntimeError("device not open")
        result = {}
        for direction in ("rx", "tx"):
            if direction == "tx" and self.tx is None:
                continue
            result[direction] = {}
            for channel in self.config.channels:
                values = {}
                for key, suffix in (("frequency_hz", "freq"),
                                    ("sample_rate", "rate"),
                                    ("gain_db", "gain"),
                                    ("bandwidth_hz", "bandwidth"),
                                    ("antenna", "antenna")):
                    values[key] = getattr(self.device, "get_" + direction + "_" + suffix)(channel)
                result[direction][channel] = values
        return result

    def diagnostics(self):
        return {"rx_errors": self.rx_errors,
                "rx_overflows": self.rx_overflows,
                "rx_timeouts": self.rx_timeouts,
                "tx_short_writes": self.tx_short_writes,
                "tx_events": dict(self.tx_events)}

    def start_tx(self):
        if not self.allow_tx or self.tx is None:
            raise PermissionError("RF transmission not enabled")
        if self._rx_active or self._tx_active:
            raise RuntimeError("stream already active")
        self._tx_active = True
        self._tx_started = False
        self._tx_end_time_s = None

    def stop_tx(self):
        import uhd
        if self._tx_active:
            if self._tx_started:
                md = uhd.types.TXMetadata()
                md.end_of_burst = True
                if self._tx_end_time_s is not None:
                    md.has_time_spec = True
                    md.time_spec = uhd.types.TimeSpec(self._tx_end_time_s)
                self.tx.send(np.empty((len(self.config.channels), 0), dtype=np.complex64), md, 0.1)
            self._tx_active = False
            self._tx_started = False

    def start_rx(self):
        import uhd
        if self.rx is None or self._rx_active or self._tx_active:
            raise RuntimeError("RX unavailable or stream already active")
        cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
        cmd.stream_now = True
        self.rx.issue_stream_cmd(cmd)
        self._rx_active = True

    def stop_rx(self):
        import uhd
        if self._rx_active:
            cmd = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
            self.rx.issue_stream_cmd(cmd)
            self._rx_active = False

    def receive(self, count, timeout=0.1):
        import uhd
        if self.rx is None:
            raise RuntimeError("not open")
        if self._tx_active:
            raise RuntimeError("stop TX before RX")
        if not self._rx_active:
            cmd = uhd.types.StreamCMD(uhd.types.StreamMode.num_done)
            cmd.num_samps = count
            cmd.stream_now = True
            self.rx.issue_stream_cmd(cmd)
        out = np.empty((len(self.config.channels), count), dtype=np.complex64)
        md = uhd.types.RXMetadata()
        n = self.rx.recv(out, md, timeout)
        if md.error_code != uhd.types.RXMetadataErrorCode.none:
            self.rx_errors += 1
            if md.error_code == uhd.types.RXMetadataErrorCode.overflow:
                self.rx_overflows += 1
            if md.error_code == uhd.types.RXMetadataErrorCode.timeout:
                self.rx_timeouts += 1
            raise RuntimeError(str(md.strerror()))
        return out[:, :n].copy()

    def close(self):
        try:
            try:
                if self._tx_active:
                    self.stop_tx()
            finally:
                if self._rx_active:
                    self.stop_rx()
        finally:
            self._tx_active = self._tx_started = self._rx_active = False
            self._tx_end_time_s = None
            self.tx = None
            self.rx = None
            self.device = None
            self.config = None
