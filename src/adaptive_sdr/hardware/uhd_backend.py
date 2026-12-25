"""Initial persistent UHD adapter. Hardware validation required."""
import numpy as np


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
        self.rx_errors = 0

    def open(self, config):
        import uhd
        if self.device is not None:
            raise RuntimeError("already open")
        if not config.serial:
            raise ValueError("explicit device serial required")
        self.config = config
        try:
            self.device = uhd.usrp.MultiUSRP("serial=" + config.serial)
            for c in config.channels:
                self.device.set_rx_rate(config.sample_rate, c)
                self.device.set_rx_freq(uhd.types.TuneRequest(config.frequency_hz), c)
                self.device.set_rx_gain(config.gain_db, c)
                if config.bandwidth_hz is not None:
                    self.device.set_rx_bandwidth(config.bandwidth_hz, c)
                if config.antenna:
                    self.device.set_rx_antenna(config.antenna, c)
                if self.allow_tx:
                    self.device.set_tx_rate(config.sample_rate, c)
                    self.device.set_tx_freq(uhd.types.TuneRequest(config.frequency_hz), c)
                    self.device.set_tx_gain(config.gain_db, c)
                    if config.bandwidth_hz is not None:
                        self.device.set_tx_bandwidth(config.bandwidth_hz, c)
            args = uhd.usrp.StreamArgs("fc32", "sc16")
            args.channels = list(config.channels)
            self.rx = self.device.get_rx_stream(args)
            if self.allow_tx:
                self.tx = self.device.get_tx_stream(args)
        except Exception:
            self.close()
            raise

    def send(self, samples, timeout=0.1):
        import uhd
        if not self.allow_tx or self.tx is None:
            raise PermissionError("RF transmission not enabled")
        md = uhd.types.TXMetadata()
        md.start_of_burst = True
        md.end_of_burst = True
        return self.tx.send(samples, md, timeout)

    def receive(self, count, timeout=0.1):
        import uhd
        if self.rx is None:
            raise RuntimeError("not open")
        cmd = uhd.types.StreamCMD(uhd.types.StreamMode.num_done)
        cmd.num_samps = count
        cmd.stream_now = True
        self.rx.issue_stream_cmd(cmd)
        out = np.empty((len(self.config.channels), count), dtype=np.complex64)
        md = uhd.types.RXMetadata()
        n = self.rx.recv(out, md, timeout)
        if md.error_code != uhd.types.RXMetadataErrorCode.none:
            self.rx_errors += 1
            raise RuntimeError(str(md.strerror()))
        return out[:, :n].copy()

    def close(self):
        self.tx = None
        self.rx = None
        self.device = None
        self.config = None
