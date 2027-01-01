"""PTT/Opus/jitter integration over the live shared MAC runtime."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from threading import RLock

from adaptive_sdr.desktop.services.audio import AudioCommunicationService
from adaptive_sdr.desktop.services.mac import MacCommunicationService
from adaptive_sdr.mac.architecture import UINT64_MAX
from adaptive_sdr.multimedia.architecture import AudioConfig, MediaRoute
from adaptive_sdr.multimedia.audio_io import AudioCapture, AudioPlayback
from adaptive_sdr.multimedia.audio_jitter import AudioJitterBuffer
from adaptive_sdr.multimedia.opus_codec import OpusDecoder, OpusEncoder
from adaptive_sdr.multimedia.ptt import PttController, PttVoiceCodec
from adaptive_sdr.multimedia.voice_transport import VoiceReceiver, VoiceTransmitter


@dataclass(frozen=True, slots=True)
class MacVoiceSnapshot:
    active: bool
    ptt: object
    transmitter: object
    jitter: object
    audio: object


class MacVoiceService:
    """Attach the Phase 10 voice pipeline to the shared bidirectional MAC.

    The service uses the radio hardware clock for PTT, capture timestamps,
    receive age and jitter playout. Audio devices are only opened by the
    AudioCommunicationService's explicit start operation.
    """

    def __init__(
        self,
        mac: MacCommunicationService,
        *,
        audio_config: AudioConfig | None = None,
        input_device=None,
        output_device=None,
        encoder=None,
        decoder=None,
        capture=None,
        playback=None,
    ) -> None:
        if not isinstance(mac, MacCommunicationService):
            raise ValueError("expected a MacCommunicationService")
        self.mac = mac
        self.runtime = mac.runtime
        self.node = self.runtime.node
        self.audio_config = AudioConfig() if audio_config is None else audio_config
        if not isinstance(self.audio_config, AudioConfig):
            raise ValueError("expected AudioConfig")
        self._clock = self.runtime.radio_endpoint.session.hardware_time_ns
        now_ns = self._clock()
        self.controller = PttController(
            self.node.connection.session,
            self.node.connection.local_address,
            now_ns,
            audio=self.audio_config,
        )
        self.encoder = encoder if encoder is not None else OpusEncoder(self.audio_config)
        self.decoder = decoder if decoder is not None else OpusDecoder(self.audio_config)
        self.codec = PttVoiceCodec(self.controller, self.encoder, self.decoder)
        self.transmitter = VoiceTransmitter(self.controller, self.node.flow)
        self.node.attach_voice_transmitter(self.transmitter)
        self.receiver = VoiceReceiver(self.controller, self.transmitter.budget)
        self.jitter = AudioJitterBuffer(self.receiver, self.decoder)
        self.capture = capture if capture is not None else AudioCapture(
            self.audio_config, device=input_device, clock=self._clock
        )
        self.playback = playback if playback is not None else AudioPlayback(
            self.audio_config, device=output_device, clock=self._clock
        )
        self.audio_service = AudioCommunicationService(
            self.capture,
            self.playback,
            transmit_frame=self._transmit_frame,
            receive_frames=self._receive_frames,
        )
        self._request_id = 1
        self._lock = RLock()
        self._closed = False
        self.mac.add_delivery_handler(self._on_delivery)

    def _next_id(self):
        if self._request_id > UINT64_MAX:
            raise OverflowError("voice/control request ID space exhausted")
        value = self._request_id
        self._request_id += 1
        return value

    def _submit_controls(self, controls, now_ns):
        for control in controls:
            request = control.request(
                self.transmitter.budget, self._next_id(), now_ns
            )
            result = self.mac.submit_request(request)
            if not result.accepted:
                raise BufferError("MAC did not admit PTT control message")

    def _maintain(self, now_ns):
        controls = self.controller.poll(now_ns)
        self._submit_controls(controls, now_ns)
        self.transmitter.maintain(now_ns)

    def press(self):
        """Request the half-duplex talk floor; no audio is sent before grant."""
        try:
            guard = self.mac.suspend_transport()
        except RuntimeError:
            guard = nullcontext()
        with guard, self._lock:
            if self._closed:
                raise RuntimeError("voice service is closed")
            now_ns = self._clock()
            controls = self.controller.press(now_ns)
            self._submit_controls(controls, now_ns)
            return self.controller.snapshot(now_ns)

    def release(self):
        """Release the talk floor and send the required PTT control exchange."""
        with self.mac.suspend_transport(), self._lock:
            if self._closed:
                return None
            now_ns = self._clock()
            controls = self.controller.release(now_ns)
            self._submit_controls(controls, now_ns)
            return self.controller.snapshot(now_ns)

    def _transmit_frame(self, frame):
        with self.mac.suspend_transport(), self._lock:
            if self._closed:
                return None
            now_ns = self._clock()
            self._maintain(now_ns)
            unit = self.codec.encode(frame, now_ns)
            if unit is None:
                return None
            return self.transmitter.submit(unit, self._next_id(), now_ns)

    def _receive_frames(self):
        with self.mac.suspend_transport(), self._lock:
            if self._closed:
                return ()
            now_ns = self._clock()
            self._maintain(now_ns)
            frames = []
            while True:
                playout = self.jitter.poll(now_ns)
                if playout is None:
                    break
                frames.append(playout.frame)
            return tuple(frames)

    def _on_delivery(self, indication):
        with self.mac.suspend_transport(), self._lock:
            if self._closed:
                return
            now_ns = self._clock()
            if indication.stream_id == MediaRoute.CONTROL.stream_id:
                if getattr(indication, "payload", b"").startswith(b"AVKR\\x01"):
                    return
                controls = self.controller.on_indication(indication, now_ns)
                self._submit_controls(controls, now_ns)
            elif indication.stream_id == MediaRoute.AUDIO.stream_id:
                received = self.receiver.receive(indication, now_ns)
                if received.accepted:
                    self.jitter.push(received.unit, now_ns)

    def snapshot(self) -> MacVoiceSnapshot:
        with self.mac.suspend_transport(), self._lock:
            now_ns = self._clock()
            return MacVoiceSnapshot(
                not self._closed,
                self.controller.snapshot(now_ns),
                self.transmitter.snapshot(),
                self.jitter.snapshot(now_ns),
                self.audio_service.snapshot(),
            )

    def close(self):
        with self._lock:
            if self._closed:
                return
        try:
            self.release()
        except Exception:
            # Link teardown still releases local devices and codec state.
            pass
        with self.mac.suspend_transport(), self._lock:
            if self._closed:
                return
            self._closed = True
            self.mac.remove_delivery_handler(self._on_delivery)
            self.node.detach_voice_transmitter(self.transmitter)
            errors = []
            for action in (
                self.audio_service.close,
                lambda: self.jitter.close(self._clock()),
                lambda: self.controller.close(self._clock()),
                self.encoder.close,
                self.decoder.close,
            ):
                try:
                    action()
                except Exception as exc:
                    errors.append(f"{type(exc).__name__}: {exc}")
            if errors:
                raise RuntimeError("; ".join(errors))
