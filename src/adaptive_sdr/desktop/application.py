"""Unified desktop application for Adaptive SDR Pro.

The window owns the desktop service composition and presents live service state.
Hardware is never opened on launch; device discovery, connection, and RX start
are explicit user actions. Media and AI services are injected only when their
existing PHY/MAC runtime adapters are available.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Callable

from adaptive_sdr.desktop.services import (
    AIControllerService,
    ApplicationLoggingService,
    AudioCommunicationService,
    ChannelQualityDashboardService,
    CognitiveRadioService,
    DesktopSessionService,
    FileDataTransferService,
    ModulationConfigService,
    MacCommunicationService,
    PacketStatisticsService,
    RadioConnectionService,
    SpectrumDashboardService,
    VideoCommunicationService,
)
from adaptive_sdr.hardware.config import RadioConfig
from adaptive_sdr.desktop.services.devices import DeviceDiscoveryService
from adaptive_sdr.security import DeviceCredentialStore
from adaptive_sdr.desktop.services.mac_transfer import MacFileDataTransferService
from adaptive_sdr.desktop.services.ai import MacAdaptiveProfileService
from adaptive_sdr.desktop.runtime import DesktopRuntimeBundle


@dataclass(frozen=True, slots=True)
class DesktopPage:
    key: str
    title: str
    subtitle: str
    sections: tuple[tuple[str, str], ...]


PAGE_DEFINITIONS = (
    DesktopPage("overview", "Overview",
                "Unified control room for the Adaptive SDR Pro communication system.",
                (("Radio", "Not connected — connect a discovered UHD device from Radio configuration."),
                 ("Communication", "AI modulation is applied only after fresh receiver feedback is accepted."),
                 ("Media", "Audio and video are available when their existing MAC/PHY adapters are supplied."),
                 ("System", "Live service health, session state, and application events are shown here."))),
    DesktopPage("radio", "Radio configuration",
                "Discover and explicitly connect a compatible UHD USRP.",
                (("Device discovery", "Scan for available UHD devices. Discovery does not open or transmit."),
                 ("Radio parameters", "Configure center frequency, sample rate, gain, and channel."),
                 ("Radio session", "Connect, start RX, stop the stream, and disconnect explicitly."))),
    DesktopPage("communication", "Communication",
                "Modulation, feedback-gated AI, live media, and file/data transfer.",
                (("Modulation", "Choose BPSK, QPSK, or 16QAM manually, or enable feedback-adaptive selection."),
                 ("AI controller", "The controller reports its actual state; no synthetic receiver feedback is generated."),
                 ("Multimedia", "Audio/video controls activate only when valid pipeline adapters are attached."),
                 ("File/data", "Transfers use the MAC fragmentation endpoint and require a MAC packet submitter."))),
    DesktopPage("monitoring", "Spectrum and link",
                "Live spectrum, accepted receiver-quality reports, and MAC packet statistics.",
                (("Spectrum", "Displays observations published by the spectrum sensing pipeline."),
                 ("Channel quality", "Displays fresh accepted receiver feedback only."),
                 ("Packet statistics", "Displays counters from MAC feedback, reassembly, and health snapshots."))),
    DesktopPage("logs", "Logs and sessions",
                "Session lifecycle, subsystem events, warnings, and errors.",
                (("Session", "Connection and stream state are managed by the desktop session service."),
                 ("Application log", "Structured bounded logs are available in this page."),
                 ("Shutdown", "Active streams and registered resources are closed on application exit."))),
)


@dataclass
class DesktopServices:
    """Single composition root for desktop adapters.

    AI/audio/video/transfer are optional because they require live MAC/PHY
    objects and device adapters owned by the communication runtime.
    """
    devices: DeviceDiscoveryService
    radio: RadioConnectionService
    sessions: DesktopSessionService
    modulation: ModulationConfigService
    spectrum: SpectrumDashboardService
    channel_quality: ChannelQualityDashboardService
    packet_statistics: PacketStatisticsService
    logging: ApplicationLoggingService
    ai: object | None = None
    audio: AudioCommunicationService | None = None
    video: VideoCommunicationService | None = None
    transfer: FileDataTransferService | None = None
    submit_transfer_packets: Callable | None = None
    cognitive_radio: CognitiveRadioService | None = None
    mac: MacCommunicationService | None = None
    voice: object | None = None
    video_transport: object | None = None

    @classmethod
    def create(cls, *, radio_service=None, ai_runtime=None, ai_feedback_provider=None, audio=None, video=None, transfer=None,
               submit_transfer_packets=None, cognitive_radio=None, mac=None, voice=None,
               video_transport=None) -> "DesktopServices":
        # The unified application permits TX only through its MAC/PHY runtime;
        # no raw transmitter control is exposed in the GUI.
        radio = radio_service or RadioConnectionService(allow_tx=True)
        return cls(
            devices=DeviceDiscoveryService(),
            radio=radio,
            sessions=DesktopSessionService(radio),
            modulation=ModulationConfigService(),
            spectrum=SpectrumDashboardService(),
            channel_quality=ChannelQualityDashboardService(),
            packet_statistics=PacketStatisticsService(),
            logging=ApplicationLoggingService(),
            ai=None if ai_runtime is None else AIControllerService(
                ai_runtime, receiver_feedback_provider=ai_feedback_provider),
            audio=audio,
            video=video,
            transfer=transfer,
            submit_transfer_packets=submit_transfer_packets,
            cognitive_radio=cognitive_radio,
            mac=mac,
            voice=voice,
            video_transport=video_transport,
        )

    def close(self) -> None:
        errors = []
        if self.voice is not None:
            try:
                self.voice.close()
            except Exception as exc:
                errors.append(exc)
        if self.video is not None:
            try:
                self.video.close()
            except Exception as exc:
                errors.append(exc)
        if self.video_transport is not None:
            try:
                self.video_transport.close()
            except Exception as exc:
                errors.append(exc)
        for service in (self.transfer, self.mac):
            if service is None:
                continue
            try:
                service.close()
            except Exception as exc:
                errors.append(exc)
        try:
            self.sessions.close()
        except Exception as exc:
            errors.append(exc)
        for service in (self.ai, self.audio, self.cognitive_radio, self.spectrum,
                        self.channel_quality, self.packet_statistics, self.logging):
            if service is None:
                continue
            try:
                service.close()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise RuntimeError("desktop shutdown errors: " + "; ".join(map(str, errors)))


class UnifiedDesktopApplication:
    """Functional single-window desktop controller over existing services."""

    def __init__(self, root: tk.Tk, services: DesktopServices | None = None) -> None:
        self.root = root
        self.services = services or DesktopServices.create()
        self._pages = {page.key: page for page in PAGE_DEFINITIONS}
        self._nav_buttons: dict[str, ttk.Button] = {}
        self._device_updates: queue.Queue[tuple[bool, object]] = queue.Queue(maxsize=1)
        self._device_thread: threading.Thread | None = None
        self._mac_build_updates: queue.Queue[tuple[bool, object]] = queue.Queue(maxsize=1)
        self._mac_build_thread: threading.Thread | None = None
        self._spectrum_updates: queue.Queue[tuple[bool, object]] = queue.Queue(maxsize=1)
        self._spectrum_thread: threading.Thread | None = None
        self._spectrum_scanner = None
        self._waterfall_canvas = None
        self._devices = {}
        self._audio_active = False
        self._video_active = False
        self._video_photo = None
        self._video_preview_label = None
        self._closed = False
        self._device_status = tk.StringVar(value="Not scanned")
        self._session_status = tk.StringVar(value="Disconnected")
        self._modulation_status = tk.StringVar(value="QPSK · manual")
        self._monitor_text = tk.StringVar(value="No receiver or spectrum observations yet.")
        self._ai_text = tk.StringVar(value="AI runtime not attached")
        self._mac_text = tk.StringVar(value="MAC runtime not attached")
        self._log_text = None

        root.title("Adaptive SDR Pro — Unified Desktop Application")
        root.geometry("1240x820")
        root.minsize(980, 680)
        self._configure_style()
        self._build_shell()
        self.show_page("overview")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self._poll)

    def _configure_style(self) -> None:
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("App.TFrame", background="#eef2f6")
        style.configure("Sidebar.TFrame", background="#142235")
        style.configure("SidebarTitle.TLabel", background="#142235", foreground="#ffffff",
                        font=("Segoe UI", 15, "bold"))
        style.configure("SidebarHint.TLabel", background="#142235", foreground="#aebdce",
                        font=("Segoe UI", 9))
        style.configure("Nav.TButton", font=("Segoe UI", 10), padding=(12, 10),
                        anchor="w", background="#20334a", foreground="#e8eef5")
        style.map("Nav.TButton", background=[("active", "#2b4562")])
        style.configure("ActiveNav.TButton", font=("Segoe UI", 10, "bold"),
                        padding=(12, 10), anchor="w", background="#315b82",
                        foreground="#ffffff")
        style.configure("PageTitle.TLabel", background="#eef2f6", foreground="#17283b",
                        font=("Segoe UI", 23, "bold"))
        style.configure("Subtitle.TLabel", background="#eef2f6", foreground="#5d6c7d",
                        font=("Segoe UI", 10))
        style.configure("Card.TLabelframe", background="#ffffff", padding=12)
        style.configure("Card.TLabelframe.Label", background="#ffffff",
                        foreground="#1c3045", font=("Segoe UI", 10, "bold"))
        style.configure("Status.TLabel", background="#e3eaf1", foreground="#43566b",
                        padding=(12, 7), font=("Segoe UI", 9))

    def _build_shell(self) -> None:
        shell = ttk.Frame(self.root, style="App.TFrame")
        shell.pack(fill="both", expand=True)
        sidebar = ttk.Frame(shell, style="Sidebar.TFrame", width=220, padding=(16, 20))
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        ttk.Label(sidebar, text="ADAPTIVE SDR", style="SidebarTitle.TLabel").pack(anchor="w")
        ttk.Label(sidebar, text="PRO  |  UNIFIED CONTROL", style="SidebarHint.TLabel").pack(
            anchor="w", pady=(4, 24))
        ttk.Separator(sidebar).pack(fill="x", pady=(0, 14))
        for page in PAGE_DEFINITIONS:
            button = ttk.Button(sidebar, text=page.title, style="Nav.TButton",
                                command=lambda key=page.key: self.show_page(key))
            button.pack(fill="x", pady=3)
            self._nav_buttons[page.key] = button
        ttk.Frame(sidebar, style="Sidebar.TFrame").pack(fill="both", expand=True)
        ttk.Label(sidebar, text="SERVICE-INTEGRATED UI", style="SidebarHint.TLabel").pack(anchor="w")
        main = ttk.Frame(shell, style="App.TFrame", padding=(26, 22, 26, 14))
        main.pack(side="left", fill="both", expand=True)
        self.page_title = ttk.Label(main, style="PageTitle.TLabel")
        self.page_title.pack(anchor="w")
        self.page_subtitle = ttk.Label(main, style="Subtitle.TLabel")
        self.page_subtitle.pack(anchor="w", pady=(6, 18))
        self.content = ttk.Frame(main, style="App.TFrame")
        self.content.pack(fill="both", expand=True, anchor="nw")
        ttk.Label(main, textvariable=self._session_status, style="Status.TLabel").pack(
            fill="x", side="bottom", pady=(14, 0))

    def _card(self, parent, title: str):
        return ttk.LabelFrame(parent, text=title, style="Card.TLabelframe")

    def show_page(self, key: str) -> None:
        if key not in self._pages:
            raise ValueError(f"unknown desktop page: {key}")
        page = self._pages[key]
        self.page_title.configure(text=page.title)
        self.page_subtitle.configure(text=page.subtitle)
        for page_key, button in self._nav_buttons.items():
            button.configure(style="ActiveNav.TButton" if page_key == key else "Nav.TButton")
        for child in self.content.winfo_children():
            child.destroy()
        self._log_text = None
        self._video_preview_label = None
        {"overview": self._build_overview, "radio": self._build_radio,
         "communication": self._build_communication, "monitoring": self._build_monitoring,
         "logs": self._build_logs}[key]()

    def _build_overview(self) -> None:
        for i, (title, body) in enumerate(self._pages["overview"].sections):
            card = self._card(self.content, title)
            card.grid(row=i // 2, column=i % 2, sticky="nsew", padx=6, pady=6)
            ttk.Label(card, text=body, wraplength=390).pack(anchor="w")
        self.content.columnconfigure(0, weight=1)
        self.content.columnconfigure(1, weight=1)
        ttk.Label(self.content, textvariable=self._session_status).grid(
            row=2, column=0, sticky="w", padx=8, pady=10)
        ttk.Label(self.content, textvariable=self._ai_text, wraplength=700).grid(
            row=2, column=1, sticky="w", padx=8, pady=10)

    def _build_radio(self) -> None:
        card = self._card(self.content, "USRP device")
        card.grid(row=0, column=0, sticky="ew", padx=6, pady=6)
        self.device_combo = ttk.Combobox(card, state="readonly", width=54)
        self.device_combo.pack(side="left", padx=(0, 8))
        known_devices = list(self._devices)
        self.device_combo.configure(values=known_devices)
        if known_devices:
            self.device_combo.set(known_devices[0])
        ttk.Button(card, text="Detect devices", command=self._detect).pack(side="left")
        ttk.Label(self.content, textvariable=self._device_status, wraplength=850).grid(
            row=1, column=0, sticky="w", padx=8, pady=4)
        config = self._card(self.content, "Radio configuration")
        config.grid(row=2, column=0, sticky="ew", padx=6, pady=10)
        current = self.services.radio.snapshot.config
        frequency_default = "2450" if current is None else f"{current.frequency_hz / 1e6:.6f}"
        sample_rate_default = "4" if current is None else f"{current.sample_rate / 1e6:g}"
        gain_default = "30" if current is None else f"{current.gain_db:g}"
        bandwidth_default = "" if current is None or current.bandwidth_hz is None else f"{current.bandwidth_hz / 1e6:g}"
        self.frequency = self._entry(config, "Center frequency (MHz)", frequency_default)
        self.sample_rate = self._entry(config, "Sample rate (MS/s)", sample_rate_default)
        self.gain = self._entry(config, "RX gain (dB)", gain_default)
        self.bandwidth = self._entry(config, "Bandwidth (MHz, optional)", bandwidth_default)
        controls = ttk.Frame(config)
        controls.pack(fill="x", pady=(10, 0))
        ttk.Button(controls, text="Connect", command=self._connect).pack(side="left", padx=3)
        ttk.Button(controls, text="Start RX", command=self._start_rx).pack(side="left", padx=3)
        ttk.Button(controls, text="Stop stream", command=self._stop_stream).pack(side="left", padx=3)
        ttk.Button(controls, text="Disconnect", command=self._disconnect).pack(side="left", padx=3)
        ttk.Label(self.content, text="TX is not exposed as a raw GUI action; it must be admitted by the existing MAC/PHY transmit pipeline.",
                  wraplength=850).grid(row=3, column=0, sticky="w", padx=8, pady=8)
        peer = self._card(self.content, "Bidirectional peer session")
        peer.grid(row=4, column=0, sticky="ew", padx=6, pady=8)
        self.local_mac_address = self._entry(peer, "Local MAC address", "11")
        self.peer_mac_address = self._entry(peer, "Peer MAC address", "22")
        role_frame = ttk.Frame(peer)
        role_frame.pack(side="left", padx=5, pady=4)
        ttk.Label(role_frame, text="Endpoint role").pack(anchor="w")
        self.peer_role = ttk.Combobox(
            role_frame, state="readonly", values=("initiator", "responder"), width=14
        )
        self.peer_role.set("initiator")
        self.peer_role.pack(anchor="w")
        self.external_timebase = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            peer, text="Both radios share external 10 MHz/PPS",
            variable=self.external_timebase,
        ).pack(side="left", padx=8)
        self.require_secure = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            peer, text="Require authenticated encryption",
            variable=self.require_secure,
        ).pack(side="left", padx=6)
        ttk.Button(
            peer, text="Establish peer link", command=self._establish_peer_link
        ).pack(side="left", padx=6)
        security = self._card(self.content, "Device identity and peer trust")
        security.grid(row=5, column=0, sticky="ew", padx=6, pady=6)
        self.identity_id = self._entry(security, "Local device identity ID", "sdr-node-11")
        self.peer_identity_id = self._entry(security, "Expected peer identity ID", "sdr-node-22")
        self.identity_password = self._entry(security, "Identity password (12+ characters)", "")
        self.identity_password.configure(show="*")
        self.peer_identity_path = self._entry(security, "Peer public identity file", "")
        ttk.Button(
            security, text="Browse…", command=self._browse_peer_identity
        ).pack(side="left", padx=4)
        ttk.Button(
            security, text="Export my public identity…",
            command=self._export_public_identity,
        ).pack(side="left", padx=4)
        ttk.Label(
            self.content,
            text="Exchange public identity files between peers and import the expected peer. The private key is stored encrypted locally; the password is never saved. Both radios must share a physical 10 MHz/PPS reference.",
            wraplength=850,
        ).grid(row=6, column=0, sticky="w", padx=8, pady=6)

    def _entry(self, parent, label, default):
        frame = ttk.Frame(parent)
        frame.pack(side="left", padx=5, pady=4)
        ttk.Label(frame, text=label).pack(anchor="w")
        entry = ttk.Entry(frame, width=18)
        entry.insert(0, default)
        entry.pack(anchor="w")
        return entry

    def _build_communication(self) -> None:
        card = self._card(self.content, "Modulation configuration")
        card.grid(row=0, column=0, sticky="ew", padx=6, pady=6)
        live_adaptive = self.services.mac is not None
        self.modulation_choice = ttk.Combobox(
            card, state="disabled" if live_adaptive else "readonly",
            values=("BPSK", "QPSK", "16QAM"), width=14,
        )
        self.modulation_choice.set(self.services.modulation.snapshot.modulation)
        self.modulation_choice.pack(side="left", padx=5)
        self.mode_choice = ttk.Combobox(
            card, state="disabled" if live_adaptive else "readonly",
            values=("feedback_adaptive",) if live_adaptive else ("manual", "feedback_adaptive"),
            width=22,
        )
        self.mode_choice.set(
            "feedback_adaptive" if live_adaptive
            else self.services.modulation.snapshot.selection_mode
        )
        self.mode_choice.pack(side="left", padx=5)
        ttk.Button(
            card, text="Apply", command=self._apply_modulation,
            state="disabled" if live_adaptive else "normal",
        ).pack(side="left", padx=5)
        if live_adaptive:
            ttk.Label(
                card,
                text="Live MAC selects modulation from fresh peer feedback; BPSK is the safe fallback.",
                wraplength=650,
            ).pack(side="left", padx=8)
        ttk.Label(self.content, textvariable=self._modulation_status).grid(
            row=1, column=0, sticky="w", padx=8, pady=5)
        ai = self._card(self.content, "Feedback-gated adaptive modulation (compact ACM)")
        ai.grid(row=2, column=0, sticky="ew", padx=6, pady=6)
        ttk.Label(ai, textvariable=self._ai_text, wraplength=850).pack(anchor="w")
        mac = self._card(self.content, "Bidirectional MAC link")
        mac.grid(row=3, column=0, sticky="ew", padx=6, pady=6)
        if self.services.mac is None:
            ttk.Label(mac, text="Live MAC runtime not attached").pack(side="left")
        else:
            ttk.Button(mac, text="Start link", command=self._start_mac).pack(side="left", padx=4)
            ttk.Button(mac, text="Stop link", command=self._stop_mac).pack(side="left", padx=4)
            ttk.Label(mac, textvariable=self._mac_text, wraplength=650).pack(side="left", padx=8)
        media = self._card(self.content, "Live multimedia adapters")
        media.grid(row=4, column=0, sticky="ew", padx=6, pady=6)
        if self.services.mac is not None and self.services.voice is None:
            ttk.Button(
                media, text="Enable PTT voice", command=self._enable_voice
            ).pack(side="left", padx=5)
        self._media_controls(media, "Audio", self.services.audio)
        self._media_controls(media, "Video", self.services.video)
        if self.services.mac is not None and self.services.video is None:
            ttk.Button(
                media, text="Choose video file…", command=self._enable_video
            ).pack(side="left", padx=5)
        if self.services.video is not None:
            self._video_preview_label = ttk.Label(media, text="Video preview will appear here")
            self._video_preview_label.pack(side="bottom", anchor="w", pady=(8, 0))
        if self.services.voice is not None:
            ptt = ttk.Button(media, text="Hold to talk")
            ptt.pack(side="left", padx=6)
            ptt.bind("<ButtonPress-1>", lambda _event: self._ptt_press())
            ptt.bind("<ButtonRelease-1>", lambda _event: self._ptt_release())
        transfer = self._card(self.content, "File/data transfer")
        transfer.grid(row=5, column=0, sticky="ew", padx=6, pady=6)
        mac_transfer = bool(getattr(self.services.transfer, "submits_via_mac", False))
        enabled = self.services.transfer is not None and (
            mac_transfer or self.services.submit_transfer_packets is not None
        )
        ttk.Button(transfer, text="Send file…", command=self._send_file,
                   state="normal" if enabled else "disabled").pack(side="left")
        if mac_transfer:
            ttk.Button(
                transfer, text="Save received files…",
                command=self._save_received_files,
            ).pack(side="left", padx=5)
        transfer_label = (
            "File transfer submits through the live MAC queue."
            if mac_transfer else
            "MAC transfer submitter attached."
            if enabled else
            "Unavailable until a live MAC transfer endpoint and packet submitter are attached."
        )
        ttk.Label(transfer, text=transfer_label, wraplength=650).pack(side="left", padx=10)

    def _enable_voice(self):
        if self.services.mac is None:
            messagebox.showerror("PTT voice", "Establish the MAC peer link first.", parent=self.root)
            return
        try:
            voice = DesktopRuntimeBundle.create_voice_service(self.services.mac)
            self.services.voice = voice
            self.services.audio = voice.audio_service
            self.services.sessions.register_resource(voice)
            self._record("PTT/Opus/jitter voice service attached to the MAC session", subsystem="audio")
            self.show_page("communication")
        except Exception as exc:
            self._record("PTT voice setup failed", "ERROR", "audio", exc)
            messagebox.showerror("PTT voice", str(exc), parent=self.root)

    def _enable_video(self):
        if self.services.mac is None:
            messagebox.showerror("Video", "Establish the MAC peer link first.", parent=self.root)
            return
        selected = filedialog.askopenfilename(
            parent=self.root,
            title="Select a local video file to transmit",
            filetypes=(("Video files", "*.mp4 *.m4v *.mov *.avi *.mkv *.webm *.mpg *.mpeg *.ts *.y4m"),
                       ("All files", "*.*")),
        )
        if not selected:
            return
        source = encoder = worker = pipeline = sink = None
        transport = None
        try:
            from adaptive_sdr.multimedia.architecture import VideoConfig
            from adaptive_sdr.multimedia.h264_codec import H264Encoder
            from adaptive_sdr.multimedia.video_sources import PrerecordedVideoSource
            from adaptive_sdr.multimedia.video_receive import VideoReceivePipeline
            from adaptive_sdr.multimedia.video_playback import LatestFrameVideoSink, VideoPlaybackWorker

            config = VideoConfig(width=320, height=240, fps_num=15, fps_den=1,
                                 bitrate_bps=200_000)
            radio_clock = self.services.mac.runtime.radio_endpoint.session.hardware_time_ns
            source = PrerecordedVideoSource(selected, config, clock=radio_clock)
            encoder = H264Encoder(config)
            session_id = bytes.fromhex(
                self.services.mac.runtime.node.connection.session.session_id
            )
            pipeline = VideoReceivePipeline(session_id, config)
            sink = LatestFrameVideoSink()
            worker = VideoPlaybackWorker(pipeline, sink, clock=radio_clock)
            service, transport = DesktopRuntimeBundle.create_video_service(
                self.services.mac,
                source=source,
                encoder=encoder,
                playback_worker=worker,
                max_sdu_bytes=4096,
                max_chunks_per_frame=128,
            )
            self.services.video = service
            self.services.video_transport = transport
            self.services.sessions.register_resource(transport)
            self.services.sessions.register_resource(service)
            self._record(
                f"H.264 video source attached: {Path(selected).name}",
                subsystem="video",
            )
            self.show_page("communication")
        except Exception as exc:
            for resource in (transport, worker, source, encoder):
                try:
                    if resource is not None:
                        resource.close()
                except Exception:
                    pass
            self._record("Video pipeline setup failed", "ERROR", "video", exc)
            messagebox.showerror("Video setup failed", str(exc), parent=self.root)

    def _ptt_press(self):
        if self.services.voice is None:
            return
        if not self._audio_active:
            self._record("PTT press ignored: start audio devices first", "WARNING", "audio")
            return
        try:
            self.services.voice.press()
        except Exception as exc:
            self._record("PTT floor request failed", "ERROR", "audio", exc)

    def _ptt_release(self):
        if self.services.voice is None:
            return
        try:
            self.services.voice.release()
        except Exception as exc:
            self._record("PTT floor release failed", "ERROR", "audio", exc)

    def _start_mac(self):
        if self.services.mac is None:
            return
        try:
            snapshot = self.services.mac.start()
            self._mac_text.set(
                f"Running: {snapshot.worker_alive} | queued deliveries: {snapshot.queued_deliveries}"
            )
            self._record("Bidirectional MAC packet pump started", subsystem="mac")
        except Exception as exc:
            self._record("MAC runtime startup failed", "ERROR", "mac", exc)
            messagebox.showerror("MAC runtime", str(exc), parent=self.root)

    def _stop_mac(self):
        if self.services.mac is None:
            return
        try:
            # All attached services were registered with the session. Close
            # them in reverse dependency order, retaining the connected radio.
            try:
                self.services.sessions.close_resources()
            finally:
                self.services.mac = None
                self.services.voice = None
                self.services.audio = None
                self.services.video = None
                self.services.video_transport = None
                self.services.cognitive_radio = None
                self._audio_active = False
                self._video_active = False
                self._video_preview_label = None
                self._video_photo = None
                self.services.ai = None
                self.services.transfer = None
                self.services.modulation.configure(selection_mode="manual")
                self.show_page("communication")
            self._mac_text.set("Stopped; re-establish the peer link to reconnect")
            self._record("Bidirectional MAC packet pump stopped", subsystem="mac")
        except Exception as exc:
            self._record("MAC runtime shutdown failed", "ERROR", "mac", exc)
            messagebox.showerror("MAC runtime", str(exc), parent=self.root)

    def _media_controls(self, parent, label, service):
        ttk.Label(parent, text=f"{label}: ").pack(side="left", padx=(4, 0))
        if service is None:
            ttk.Label(parent, text="pipeline adapter not attached").pack(side="left", padx=(0, 18))
            return
        ttk.Button(parent, text=f"Start {label}", command=lambda s=service, n=label: self._start_media(s, n)).pack(side="left", padx=3)
        ttk.Button(parent, text=f"Stop {label}", command=lambda s=service, n=label: self._stop_media(s, n)).pack(side="left", padx=(0, 18))

    def _build_monitoring(self) -> None:
        card = self._card(self.content, "Live telemetry")
        card.pack(fill="both", expand=True, padx=6, pady=6)
        controls = ttk.Frame(card)
        controls.pack(anchor="w")
        ttk.Button(controls, text="Refresh telemetry", command=self._refresh_telemetry).pack(side="left")
        ttk.Button(controls, text="Scan, select and switch channel",
                   command=self._scan_cognitive,
                   state="normal" if self.services.cognitive_radio is not None else "disabled").pack(side="left", padx=8)
        if self.services.cognitive_radio is None:
            ttk.Label(card, text="Automatic channel switching remains disabled until genuine primary-user observations and receiver feedback are connected.").pack(anchor="w", pady=(8, 0))
        scan = ttk.Frame(card)
        scan.pack(fill="x", pady=(12, 4))
        ttk.Label(scan, text="Frequencies (MHz, comma-separated)").pack(side="left")
        self.spectrum_frequencies = ttk.Entry(scan, width=34)
        frequencies_default = (
            ", ".join(f"{value / 1e6:g}" for value in self._spectrum_scanner.frequencies_hz)
            if self._spectrum_scanner is not None else "2440, 2450, 2460"
        )
        self.spectrum_frequencies.insert(0, frequencies_default)
        self.spectrum_frequencies.pack(side="left", padx=6)
        ttk.Label(scan, text="Calibrated noise power").pack(side="left", padx=(10, 0))
        self.spectrum_noise = ttk.Entry(scan, width=10)
        noise_default = (
            f"{self._spectrum_scanner.noise_power:g}"
            if self._spectrum_scanner is not None else "0.001"
        )
        self.spectrum_noise.insert(0, noise_default)
        self.spectrum_noise.pack(side="left", padx=6)
        ttk.Button(scan, text="Run multi-frequency scan",
                   command=self._scan_spectrum).pack(side="left", padx=6)
        cognitive = ttk.LabelFrame(card, text="Cognitive policy inputs")
        cognitive.pack(fill="x", pady=(6, 4))
        self.cognitive_current_power = self._entry(
            cognitive, "Current TX power (dBm)", ""
        )
        self.cognitive_min_power = self._entry(
            cognitive, "Minimum allowed power (dBm)", ""
        )
        self.cognitive_max_power = self._entry(
            cognitive, "Maximum allowed power (dBm)", ""
        )
        self.cognitive_min_rate = self._entry(
            cognitive, "Minimum data rate (bps)", ""
        )
        self.cognitive_max_rate = self._entry(
            cognitive, "Maximum data rate (bps)", ""
        )
        self.cognitive_min_snr = self._entry(
            cognitive, "Minimum SNR (dB)", ""
        )
        ttk.Button(
            cognitive, text="Enable safe cognitive switching…",
            command=self._enable_cognitive_radio,
            state="normal" if self.services.mac is not None else "disabled",
        ).pack(side="left", padx=6, pady=4)
        ttk.Label(
            cognitive,
            text="Requires a fresh external primary-user JSON source and live peer ACK/NACK feedback. Power/rate values are policy inputs only; this does not change UHD gain.",
            wraplength=650,
        ).pack(side="left", padx=8)
        ttk.Label(card, textvariable=self._monitor_text, justify="left",
                  wraplength=900).pack(anchor="w", pady=8)
        self._waterfall_canvas = tk.Canvas(
            card, background="#101820", height=260, highlightthickness=0
        )
        self._waterfall_canvas.pack(fill="both", expand=True, pady=(4, 0))
        self._waterfall_canvas.bind(
            "<Configure>",
            lambda _event: (
                self._draw_waterfall(self._spectrum_scanner.snapshot())
                if self._spectrum_scanner is not None else None
            ),
        )
        if self._spectrum_scanner is not None:
            self._draw_waterfall(self._spectrum_scanner.snapshot())

    def _draw_waterfall(self, snapshot):
        canvas = self._waterfall_canvas
        if canvas is None or not canvas.winfo_exists():
            return
        canvas.delete("all")
        width = max(canvas.winfo_width(), 100)
        height = max(canvas.winfo_height(), 100)
        rows = snapshot.waterfall_rows[-60:]
        history = snapshot.rows[-60:]
        if not rows:
            canvas.create_text(
                12, 12, anchor="nw", fill="#e8edf2",
                text="MULTI-FREQUENCY WATERFALL — run a scan to populate history",
            )
            return
        matrix = np.asarray(rows, dtype=float)
        low = float(np.percentile(matrix, 5))
        high = float(np.percentile(matrix, 99))
        if not np.isfinite(low + high) or high <= low:
            return
        left, right, top, bottom = 64, width - 20, 28, height - 42
        canvas.create_text(
            12, 10, anchor="nw", fill="#e8edf2",
            text="MULTI-FREQUENCY WATERFALL — newer scans at bottom",
        )
        for row_index, row in enumerate(matrix):
            y0 = top + (bottom - top) * row_index / max(1, len(matrix))
            y1 = top + (bottom - top) * (row_index + 1) / max(1, len(matrix))
            stride = max(1, len(row) // max(1, right - left))
            for col in range(0, len(row), stride):
                value = min(1.0, max(0.0, (float(row[col]) - low) / (high - low)))
                shade = int(24 + value * 190)
                color = f"#{shade:02x}{shade:02x}{shade:02x}"
                x0 = left + (right - left) * col / len(row)
                x1 = left + (right - left) * min(len(row), col + stride) / len(row)
                canvas.create_rectangle(
                    x0, y0, x1 + 1, y1 + 1, fill=color, outline=""
                )
        label_stride = max(1, len(matrix) // 4)
        for row_index in range(0, len(matrix), label_stride):
            if row_index < len(history):
                y = top + (bottom - top) * (row_index + 0.5) / len(matrix)
                canvas.create_text(
                    left - 6, y, anchor="e", fill="#c5d0d9",
                    text=f"{history[row_index].frequency_hz / 1e6:.1f}",
                )
        sample_rate_hz = (
            self._spectrum_scanner.sample_rate_hz
            if self._spectrum_scanner is not None else 0.0
        )
        canvas.create_text(
            left, bottom + 18, anchor="w", fill="#c5d0d9",
            text=f"−{sample_rate_hz / 2e6:.3f} MHz offset",
        )
        canvas.create_text(
            right, bottom + 18, anchor="e", fill="#c5d0d9",
            text=f"+{sample_rate_hz / 2e6:.3f} MHz offset",
        )
        canvas.create_text(
            (left + right) / 2, bottom + 18, fill="#c5d0d9",
            text="Baseband frequency offset · row center labels at left (MHz)",
        )
        if snapshot.selected_frequency_hz is not None:
            canvas.create_text(
                (left + right) / 2, 10, fill="#42d6a4",
                text=f"Advisory selected: {snapshot.selected_frequency_hz / 1e6:.3f} MHz",
            )

    def _scan_spectrum(self):
        if self._spectrum_thread is not None and self._spectrum_thread.is_alive():
            return
        try:
            radio = self.services.radio
            state = radio.snapshot
            if not state.connected or state.config is None:
                raise RuntimeError("Connect a UHD device before scanning the spectrum.")
            frequencies = tuple(
                float(value.strip()) * 1e6
                for value in self.spectrum_frequencies.get().split(",")
                if value.strip()
            )
            if not frequencies:
                raise ValueError("Enter at least one scan frequency in MHz.")
            noise_power = float(self.spectrum_noise.get())
            from adaptive_sdr.spectrum.scanning import SpectrumScanService

            sample_rate = float(state.config.sample_rate)
            scanner = self._spectrum_scanner
            if (
                scanner is None
                or scanner.frequencies_hz != frequencies
                or scanner.sample_rate_hz != sample_rate
                or scanner.noise_power != noise_power
            ):
                scanner = SpectrumScanService(
                    frequencies,
                    sample_rate_hz=sample_rate,
                    noise_power=noise_power,
                    capture=radio.capture_spectrum,
                    monitor=self.services.spectrum.monitor,
                    waterfall_depth=60,
                    fft_size=256,
                )
                self._spectrum_scanner = scanner
            self._monitor_text.set(
                f"Scanning {len(frequencies)} frequencies. MAC transport will be paused during acquisition."
            )
            self._spectrum_thread = threading.Thread(
                target=self._spectrum_worker, args=(scanner,), daemon=True
            )
            self._spectrum_thread.start()
        except Exception as exc:
            self._record("Spectrum scan setup failed", "ERROR", "spectrum", exc)
            messagebox.showerror("Spectrum scan", str(exc), parent=self.root)

    def _spectrum_worker(self, scanner):
        try:
            mac = self.services.mac
            guard = mac.suspend_transport() if mac is not None else None
            if guard is None:
                snapshot = scanner.scan_once()
            else:
                with guard:
                    snapshot = scanner.scan_once()
            selected = scanner.select_channel()
            snapshot = scanner.snapshot()
            self._spectrum_updates.put((True, (scanner, snapshot, selected)))
        except Exception as exc:
            self._spectrum_updates.put((False, f"{type(exc).__name__}: {exc}"))

    def _build_logs(self) -> None:
        card = self._card(self.content, "Application events")
        card.pack(fill="both", expand=True, padx=6, pady=6)
        self._log_text = tk.Text(card, height=24, wrap="word", state="disabled")
        self._log_text.pack(fill="both", expand=True)
        ttk.Button(card, text="Refresh log", command=self._refresh_logs).pack(anchor="e", pady=(8, 0))
        self._refresh_logs()

    def _record(self, message: str, level="INFO", subsystem="desktop", error=None):
        try:
            self.services.logging.log(level, message, subsystem=subsystem, error=error,
                                      session_id=self.services.sessions.snapshot.session_id)
        except Exception:
            pass

    def _detect(self) -> None:
        if self._device_thread and self._device_thread.is_alive():
            return
        self._device_status.set("Searching for UHD devices…")
        self._device_thread = threading.Thread(target=self._discover_worker, daemon=True)
        self._device_thread.start()

    def _discover_worker(self):
        try:
            self._device_updates.put((True, self.services.devices.discover()))
        except Exception as exc:
            self._device_updates.put((False, f"{type(exc).__name__}: {exc}"))

    def _connect(self) -> None:
        try:
            label = self.device_combo.get()
            device = self._devices.get(label)
            if device is None:
                raise ValueError("Detect and select a UHD device first")
            freq = float(self.frequency.get()) * 1e6
            rate = float(self.sample_rate.get()) * 1e6
            gain = float(self.gain.get())
            bw_text = self.bandwidth.get().strip()
            bandwidth = None if not bw_text else float(bw_text) * 1e6
            state = self.services.sessions.connect(
                device, RadioConfig(frequency_hz=freq, sample_rate=rate,
                                    gain_db=gain, bandwidth_hz=bandwidth))
            self._record(f"Radio connected: {state.device_serial}", subsystem="radio")
            self._refresh_status()
        except Exception as exc:
            self._record("Radio connection failed", "ERROR", "radio", exc)
            messagebox.showerror("Radio connection failed", str(exc), parent=self.root)

    def _browse_peer_identity(self):
        selected = filedialog.askopenfilename(
            parent=self.root,
            title="Select peer public identity",
            filetypes=(("SDR public identity", "*.json"), ("All files", "*.*")),
        )
        if selected:
            self.peer_identity_path.delete(0, "end")
            self.peer_identity_path.insert(0, selected)

    def _export_public_identity(self):
        try:
            device_id = self.identity_id.get().strip()
            password = self.identity_password.get().encode("utf-8")
            store_path = Path.home() / ".adaptive_sdr" / "identity.json"
            store = DeviceCredentialStore.open(
                store_path, device_id=device_id, password=password
            )
            destination = filedialog.asksaveasfilename(
                parent=self.root,
                title="Export public device identity",
                defaultextension=".json",
                filetypes=(("SDR public identity", "*.json"),),
            )
            if not destination:
                return
            Path(destination).write_bytes(store.export_public_identity())
            self._record(f"Public identity exported: {destination}", subsystem="security")
            messagebox.showinfo(
                "Device identity", "Public identity exported. Transfer this file to the peer securely.",
                parent=self.root,
            )
        except Exception as exc:
            self._record("Public identity export failed", "ERROR", "security", exc)
            messagebox.showerror("Device identity", str(exc), parent=self.root)

    def _establish_peer_link(self):
        if self._mac_build_thread is not None and self._mac_build_thread.is_alive():
            return
        try:
            if not self.services.sessions.snapshot.connected:
                raise RuntimeError("Connect the selected UHD device first")
            if self.services.mac is not None:
                raise RuntimeError(
                    "A peer runtime is already attached. Stop the existing MAC link "
                    "before establishing another peer session."
                )
            local_address = int(self.local_mac_address.get())
            peer_address = int(self.peer_mac_address.get())
            if local_address == peer_address:
                raise ValueError("Local and peer MAC addresses must differ")
            if not self.external_timebase.get():
                raise RuntimeError(
                    "A shared external 10 MHz/PPS reference is required for two-radio TDD"
                )
            secure = bool(self.require_secure.get())
            identity_id = self.identity_id.get().strip()
            peer_identity_id = self.peer_identity_id.get().strip()
            password = self.identity_password.get().encode("utf-8")
            peer_identity_path = self.peer_identity_path.get().strip()
            if secure:
                if not identity_id or not peer_identity_id or not peer_identity_path:
                    raise ValueError("secure mode requires local/peer identity IDs and a peer public identity file")
                if len(password) < 12:
                    raise ValueError("identity password must contain at least 12 characters")
            role = self.peer_role.get()
            self._mac_text.set("Synchronizing timebase and establishing peer session…")
            self._mac_build_thread = threading.Thread(
                target=self._mac_build_worker,
                args=(local_address, peer_address, role, secure, identity_id,
                      peer_identity_id, password, peer_identity_path),
                daemon=True,
            )
            self._mac_build_thread.start()
        except Exception as exc:
            self._record("Peer link setup rejected", "ERROR", "mac", exc)
            messagebox.showerror("Peer link", str(exc), parent=self.root)

    def _mac_build_worker(self, local_address, peer_address, role, secure,
                          identity_id, peer_identity_id, password, peer_identity_path):
        try:
            credential_store = None
            identity = trust_store = None
            if secure:
                credential_store = DeviceCredentialStore.open(
                    Path.home() / ".adaptive_sdr" / "identity.json",
                    device_id=identity_id, password=password,
                )
                peer_document = Path(peer_identity_path).read_bytes()
                peer_data = json.loads(peer_document)
                if peer_data.get("device_id") != peer_identity_id:
                    raise ValueError("selected peer identity file does not match the expected peer ID")
                credential_store.import_peer_identity(peer_document, password=password)
                identity = credential_store.identity
                trust_store = credential_store.trust_store
            service = DesktopRuntimeBundle.create_uhd_mac_service(
                self.services.radio,
                local_address=local_address,
                peer_address=peer_address,
                role=role,
                use_external_timebase=True,
                identity=identity,
                trust_store=trust_store,
                require_secure=secure,
                expected_peer_device_id=peer_identity_id if secure else None,
            )
            self._mac_build_updates.put((True, (service, credential_store)))
        except Exception as exc:
            self._mac_build_updates.put((False, f"{type(exc).__name__}: {exc}"))

    def _start_rx(self):
        try:
            if self.services.mac is not None:
                raise RuntimeError(
                    "The active bidirectional MAC owns timed RX/TX slots; "
                    "stop the MAC link before starting standalone RX."
                )
            self.services.sessions.start_rx()
            self._record("RX stream started", subsystem="radio")
            self._refresh_status()
        except Exception as exc:
            self._record("RX start failed", "ERROR", "radio", exc)
            messagebox.showerror("RX start failed", str(exc), parent=self.root)

    def _stop_stream(self):
        try:
            if self.services.mac is not None:
                raise RuntimeError(
                    "The active bidirectional MAC owns timed RX/TX slots; "
                    "stop the MAC link before stopping standalone streams."
                )
            self.services.sessions.stop_stream()
            self._record("Radio stream stopped", subsystem="radio")
            self._refresh_status()
        except Exception as exc:
            self._record("Stream stop failed", "ERROR", "radio", exc)
            messagebox.showerror("Stream stop failed", str(exc), parent=self.root)

    def _disconnect(self):
        try:
            # DesktopSessionService owns the dependency-ordered resource
            # teardown. Do not close media adapters before their callbacks or
            # close the MAC before voice/transfer handlers have detached.
            try:
                self.services.sessions.disconnect()
            finally:
                # The coordinator attempts every resource close and radio
                # disconnect; clear GUI references even if a close reports error.
                self.services.mac = None
                self.services.ai = None
                self.services.transfer = None
                self.services.voice = None
                self.services.audio = None
                self.services.video = None
                self.services.video_transport = None
                self.services.cognitive_radio = None
                self.services.modulation.configure(selection_mode="manual")
                self._audio_active = False
                self._video_active = False
                self._video_preview_label = None
                self._video_photo = None
                self.show_page("communication")
            self._mac_text.set("Disconnected")
            self._record("Radio disconnected", subsystem="session")
            self._refresh_status()
        except Exception as exc:
            self._record("Disconnect failed", "ERROR", "session", exc)
            messagebox.showerror("Disconnect failed", str(exc), parent=self.root)

    def _apply_modulation(self):
        try:
            if self.services.mac is not None:
                raise RuntimeError(
                    "The active MAC already owns feedback-gated modulation selection; "
                    "manual profile changes are disabled while the peer link is active."
                )
            if self.mode_choice.get() == "feedback_adaptive" and self.services.ai is None:
                raise RuntimeError("feedback-adaptive mode requires an active receiver-feedback service")
            state = self.services.modulation.configure(
                modulation=self.modulation_choice.get(),
                selection_mode=self.mode_choice.get())
            self._modulation_status.set(f"{state.modulation} · {state.selection_mode}")
            self._record(f"Modulation configured: {state.modulation} ({state.selection_mode})",
                         subsystem="modulation")
        except Exception as exc:
            self._record("Modulation configuration failed", "ERROR", "modulation", exc)
            messagebox.showerror("Modulation configuration failed", str(exc), parent=self.root)

    def _start_media(self, service, label):
        try:
            if self.services.mac is None or not self.services.mac.snapshot().active:
                raise RuntimeError(
                    f"Start the bidirectional MAC link before starting {label.lower()}."
                )
            if label == "Audio":
                service.start(background=True)
                self._audio_active = True
            else:
                service.start(
                    source_background=True, playback_background=False,
                    transmit_background=True,
                )
                self._video_active = True
            self._record(f"{label} service started", subsystem=label.lower())
        except Exception as exc:
            self._record(f"{label} start failed", "ERROR", label.lower(), exc)
            messagebox.showerror(f"{label} start failed", str(exc), parent=self.root)

    def _stop_media(self, service, label):
        try:
            if label == "Audio":
                voice = self.services.voice
                if voice is not None:
                    # The voice owner closes its audio devices, codec and
                    # delivery callback together. A fresh voice adapter can
                    # then be created when the user enables PTT again.
                    voice.close()
                else:
                    service.close()
                self.services.voice = None
                self.services.audio = None
                self._audio_active = False
            else:
                # Stop source/encoder/playout while its MAC callback remains
                # attached, then detach the transport delivery handler.
                try:
                    service.close()
                finally:
                    if self.services.video_transport is not None:
                        self.services.video_transport.close()
                self.services.video = None
                self.services.video_transport = None
                self._video_active = False
                self._video_preview_label = None
                self._video_photo = None
            self._record(f"{label} service stopped", subsystem=label.lower())
        except Exception as exc:
            self._record(f"{label} stop failed", "ERROR", label.lower(), exc)
            messagebox.showerror(f"{label} stop failed", str(exc), parent=self.root)
        finally:
            # Rebuild controls so Enable PTT / Choose video is available again.
            self.show_page("communication")

    def _save_received_files(self):
        transfer = self.services.transfer
        if transfer is None or not callable(getattr(transfer, "receive_completed", None)):
            return
        completed = transfer.receive_completed()
        if not completed:
            messagebox.showinfo("File transfer", "No completed incoming transfers.", parent=self.root)
            return
        saved = 0
        for item in completed:
            if item.kind != "file" or not item.name:
                self._record(
                    f"Received data SDU ({len(item.payload)} bytes, SHA-256 verified)",
                    subsystem="transfer",
                )
                continue
            destination = filedialog.asksaveasfilename(
                parent=self.root,
                title="Save received file",
                initialfile=Path(item.name).name,
            )
            if not destination:
                continue
            Path(destination).write_bytes(item.payload)
            saved += 1
            self._record(
                f"Received file saved: {destination} ({len(item.payload)} bytes, SHA-256 verified)",
                subsystem="transfer",
            )
        if saved:
            messagebox.showinfo("File transfer", f"Saved {saved} received file(s).", parent=self.root)

    def _send_file(self):
        path = filedialog.askopenfilename(parent=self.root)
        if not path:
            return
        try:
            from pathlib import Path
            source = Path(path)
            if getattr(self.services.transfer, "submits_via_mac", False):
                batch = self.services.transfer.send_file(
                    source.name, source.read_bytes(), now_ns=time.monotonic_ns())
            else:
                batch = self.services.transfer.send_file(
                    source.name, source.read_bytes(), stream_id=1,
                    now_ns=time.monotonic_ns())
                self.services.submit_transfer_packets(batch.packets)
            self._record(f"File queued to MAC: {source.name} ({batch.size_bytes} bytes)",
                         subsystem="transfer")
        except Exception as exc:
            self._record("File transfer submission failed", "ERROR", "transfer", exc)
            messagebox.showerror("File transfer failed", str(exc), parent=self.root)

    def _refresh_status(self):
        snap = self.services.sessions.snapshot
        self._session_status.set(
            f"Session: {snap.state.value} | ID: {snap.session_id or '—'} | "
            f"Device: {snap.device_serial or '—'} | Stream: {snap.active_stream or 'idle'}"
        )

    def _enable_cognitive_radio(self):
        mac = self.services.mac
        if mac is None or not mac.snapshot().active:
            messagebox.showerror(
                "Cognitive radio",
                "Connect the radio and start the bidirectional MAC link first.",
                parent=self.root,
            )
            return
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Select live primary-user observation JSON",
            filetypes=(("JSON files", "*.json"), ("All files", "*.*")),
        )
        if not path:
            return
        try:
            from adaptive_sdr.spectrum.policy import (
                AllocationRequest, PrimaryUserProtectionPolicy, TransmissionLimits,
            )
            frequencies = tuple(
                float(value.strip()) * 1e6
                for value in self.spectrum_frequencies.get().split(",")
                if value.strip()
            )
            noise_power = float(self.spectrum_noise.get())
            current_power = float(self.cognitive_current_power.get())
            min_power = float(self.cognitive_min_power.get())
            max_power = float(self.cognitive_max_power.get())
            min_rate = int(self.cognitive_min_rate.get())
            max_rate = int(self.cognitive_max_rate.get())
            min_snr = float(self.cognitive_min_snr.get())
            if not frequencies:
                raise ValueError("Enter at least one scan frequency in MHz.")
            service = DesktopRuntimeBundle.create_cognitive_radio_service(
                self.services.radio,
                mac,
                frequencies_hz=frequencies,
                noise_power=noise_power,
                observations_provider=path,
                receiver_feedback_provider=None,
                protection_policy=PrimaryUserProtectionPolicy(
                    max_observation_age_s=1.0,
                    minimum_confidence=0.9,
                ),
                requests=(AllocationRequest("adaptive-sdr-link", minimum_snr_db=min_snr),),
                current_power_dbm=current_power,
                transmission_limits=TransmissionLimits(
                    min_power_dbm=min_power,
                    max_power_dbm=max_power,
                    min_data_rate_bps=min_rate,
                    max_data_rate_bps=max_rate,
                ),
                monitor=self.services.spectrum.monitor,
            )
            self.services.cognitive_radio = service
            self.services.sessions.register_resource(service)
            self._record(
                "Cognitive switching enabled with external primary-user and live MAC feedback providers",
                subsystem="spectrum",
            )
            self.show_page("monitoring")
        except Exception as exc:
            self._record("Cognitive-radio setup failed", "ERROR", "spectrum", exc)
            messagebox.showerror("Cognitive-radio setup failed", str(exc), parent=self.root)

    def _scan_cognitive(self):
        service = self.services.cognitive_radio
        if service is None:
            return
        try:
            result = service.scan_decide_and_switch()
            self._spectrum_scanner = service.scanner
            self._draw_waterfall(service.scanner.snapshot())
            if result.decision is None:
                self._monitor_text.set(
                    "No channel switch: a fresh complete primary-user observation set or "
                    "genuine receiver SNR/PER feedback was unavailable."
                )
            elif result.retuned_frequency_hz is None:
                self._monitor_text.set(
                    "Spectrum scan completed. Cognitive policy blocked all candidate channels. No frequency switch performed. "
                    + result.decision.decision.reason
                )
            else:
                self._monitor_text.set(
                    f"Spectrum scan complete: {len(result.scan.rows)} measurements\n"
                    f"Decision: {result.decision.decision.reason}\n"
                    f"Selected and switched to: {result.retuned_frequency_hz / 1e6:.6f} MHz"
                )
                self._record(
                    f"Cognitive radio switched to {result.retuned_frequency_hz / 1e6:.6f} MHz",
                    subsystem="spectrum",
                )
        except Exception as exc:
            self._record("Cognitive spectrum scan/switch failed", "ERROR", "spectrum", exc)
            messagebox.showerror("Cognitive radio", str(exc), parent=self.root)

    def _refresh_telemetry(self):
        spectrum = self.services.spectrum.snapshot()
        quality = self.services.channel_quality.snapshot(time.monotonic_ns())
        packets = self.services.packet_statistics.snapshot()
        latest = quality.latest
        self._monitor_text.set(
            f"Spectrum channels observed: {len(spectrum.channels)}\n"
            f"Receiver feedback: {'fresh' if quality.fresh else 'unavailable/stale'}\n"
            f"Accepted quality reports: {quality.accepted_reports} | Rejected stale: {quality.rejected_stale}\n"
            f"Latest SINR: {('—' if latest is None else f'{latest.sinr_db:.2f} dB')}\n"
            f"Latest SNR: {('—' if latest is None or latest.snr_db is None else f'{latest.snr_db:.2f} dB')}\n"
            f"Mean CFO: {('—' if quality.mean_cfo_hz is None else f'{quality.mean_cfo_hz:.1f} Hz')}\n"
            f"Completed messages: {packets.completed_messages} | Expired: {packets.expired_messages}\n"
            f"Checksum failures: {packets.checksum_failures} | Duplicate packets: {packets.duplicate_packets}\n"
            f"Reliable ACK success: {('—' if packets.reliable_ack_success_rate is None else f'{packets.reliable_ack_success_rate:.1%}')}"
        )

    def _refresh_logs(self):
        if self._log_text is None or not self._log_text.winfo_exists():
            return
        snapshot = self.services.logging.snapshot(limit=250)
        lines = [f"{r.timestamp.isoformat()}  {r.level.value:<8} [{r.subsystem}] {r.message}"
                 for r in snapshot.records]
        self._log_text.configure(state="normal")
        self._log_text.delete("1.0", "end")
        self._log_text.insert("end", "\n".join(lines) or "No application events yet.")
        self._log_text.configure(state="disabled")

    def _refresh_ai(self):
        if self.services.ai is None:
            self._ai_text.set("AI runtime not attached — adaptive selection remains unavailable until the live receiver-feedback runtime is supplied.")
            return
        try:
            snapshot = self.services.ai.snapshot()
            self._ai_text.set(str(snapshot))
            if hasattr(snapshot, "selected_modulation"):
                if snapshot.selected_modulation is None:
                    status = (
                        "Feedback accepted; waiting for a DATA transmission · robust BPSK fallback"
                        if snapshot.feedback_fresh else
                        "Awaiting fresh receiver feedback · robust BPSK fallback"
                    )
                    self._modulation_status.set(f"Adaptive ACM: {status}")
                    if hasattr(self, "modulation_choice"):
                        self.modulation_choice.set("BPSK")
                else:
                    self._modulation_status.set(
                        f"AI selected: {snapshot.selected_modulation}/{snapshot.selected_coding}"
                    )
                    if hasattr(self, "modulation_choice"):
                        self.modulation_choice.set(snapshot.selected_modulation)
        except Exception as exc:
            self._ai_text.set(f"AI status unavailable: {type(exc).__name__}: {exc}")

    def _poll(self):
        if self._closed:
            return
        try:
            success, payload = self._device_updates.get_nowait()
        except queue.Empty:
            pass
        else:
            if success:
                self._devices = {device.display_name: device for device in payload}
                labels = list(self._devices)
                if hasattr(self, "device_combo") and self.device_combo.winfo_exists():
                    self.device_combo.configure(values=labels)
                    if labels:
                        self.device_combo.set(labels[0])
                    self._device_status.set(f"Detected {len(labels)} UHD device(s). No device is open.")
                else:
                    self._device_status.set("No UHD devices detected.")
            else:
                self._device_status.set(f"Discovery failed: {payload}")
                self._record(f"Device discovery failed: {payload}", "ERROR", "devices")
        try:
            scan_ok, scan_payload = self._spectrum_updates.get_nowait()
        except queue.Empty:
            pass
        else:
            if scan_ok:
                scanner, snapshot, selected = scan_payload
                self._spectrum_scanner = scanner
                rows = snapshot.rows[-len(scanner.frequencies_hz):]
                lines = [
                    "Frequency MHz | Occupancy | Interference | SNR dB | Power",
                ]
                for row in rows:
                    lines.append(
                        f"{row.frequency_hz / 1e6:.3f} | "
                        f"{'OCCUPIED' if row.occupied else 'available'} | "
                        f"{row.interference_type} | {row.snr_db:.2f} | "
                        f"{row.measured_power:.6g}"
                    )
                lines.append(
                    f"Waterfall history: {len(snapshot.waterfall_rows)} rows × "
                    f"{len(snapshot.waterfall_frequencies_hz)} frequencies; "
                    f"advisory selection: "
                    f"{'none' if selected is None else f'{selected / 1e6:.3f} MHz'}."
                )
                lines.append("No frequency switch was performed by this scan.")
                self._monitor_text.set("\n".join(lines))
                self._draw_waterfall(snapshot)
                self._record("Multi-frequency spectrum scan completed", subsystem="spectrum")
            else:
                self._monitor_text.set(f"Spectrum scan failed: {scan_payload}")
                self._record(f"Spectrum scan failed: {scan_payload}", "ERROR", "spectrum")
        try:
            mac_ok, mac_payload = self._mac_build_updates.get_nowait()
        except queue.Empty:
            pass
        else:
            if mac_ok:
                try:
                    mac_service, credential_store = mac_payload
                    if self.services.voice is not None:
                        self.services.voice.close()
                    if self.services.mac is not None:
                        self.services.mac.close()
                    if self.services.transfer is not None and getattr(
                        self.services.transfer, "submits_via_mac", False
                    ):
                        self.services.transfer.close()
                    self.services.mac = mac_service
                    self.services.ai = MacAdaptiveProfileService(mac_service)
                    self.services.modulation.configure(selection_mode="feedback_adaptive")
                    self.services.voice = None
                    self.services.audio = None
                    self.services.transfer = MacFileDataTransferService(mac_service)
                    self._credential_store = credential_store
                    # Register the MAC first so dependent transfer handlers
                    # close before the packet pump during session teardown.
                    self.services.sessions.register_resource(mac_service)
                    self.services.sessions.register_resource(self.services.transfer)
                    self._mac_text.set(
                        "Secure peer session established. Start the bidirectional link."
                        if credential_store is not None else
                        "Peer session established without encryption. Start the link."
                    )
                    self._record("MAC peer association and security setup completed", subsystem="mac")
                    # Rebuild the communication page now that MAC, AI and
                    # transfer adapters exist; otherwise the first-render
                    # placeholders hide the live Start/Stop, PTT and transfer
                    # controls until the user manually navigates away and back.
                    self.show_page("communication")
                except Exception as exc:
                    try:
                        failed_service = mac_payload[0] if isinstance(mac_payload, tuple) else mac_payload
                        failed_service.close()
                    except Exception:
                        pass
                    self._record("Peer runtime composition failed", "ERROR", "mac", exc)
                    self._mac_text.set(f"Peer setup failed: {exc}")
            else:
                self._mac_text.set(f"Peer setup failed: {mac_payload}")
                self._record(f"Peer link setup failed: {mac_payload}", "ERROR", "mac")
        self._refresh_status()
        if self.services.ai is not None:
            try:
                self.services.ai.update_from_latest_feedback()
            except Exception as exc:
                self._record("AI receiver-feedback update failed", "WARNING", "ai", exc)
        self._refresh_ai()
        if self.services.mac is not None:
            snapshot = self.services.mac.snapshot()
            self._mac_text.set(
                f"{'Running' if snapshot.active else 'Stopped'} | "
                f"TX SDUs: {snapshot.submitted_sdus} | RX SDUs: {snapshot.delivered_sdus} | "
                f"Errors: {snapshot.errors}"
            )
        if self._audio_active and self.services.audio is not None:
            try:
                if not getattr(self.services.audio, "background_active", False):
                    if not self.services.audio.snapshot().active:
                        self._audio_active = False
                    else:
                        self.services.audio.capture_once()
                        self.services.audio.receive_once()
            except Exception as exc:
                self._audio_active = False
                self._record("Audio processing failed", "ERROR", "audio", exc)
        if self._video_active and self.services.video is not None:
            try:
                if not getattr(self.services.video, "background_transmit_active", False):
                    self.services.video.transmit_once()
                self.services.video.service_playout()
                frame = self.services.video.read_display_frame()
                if frame is not None and self._video_preview_label is not None:
                    try:
                        from PIL import Image, ImageTk
                        image = Image.frombytes(
                            "RGB", (frame.config.width, frame.config.height), frame.rgb
                        )
                        self._video_photo = ImageTk.PhotoImage(image=image)
                        self._video_preview_label.configure(image=self._video_photo, text="")
                    except Exception as exc:
                        self._record("Video preview rendering failed", "WARNING", "video", exc)
            except Exception as exc:
                self._video_active = False
                self._record("Video processing failed", "ERROR", "video", exc)
        if self._log_text is not None:
            self._refresh_logs()
        self.root.after(100, self._poll)

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.services.close()
        except Exception as exc:
            messagebox.showerror("Shutdown warning", str(exc), parent=self.root)
        self.root.destroy()


def run(services: DesktopServices | object | None = None) -> None:
    """Launch the unified GUI with a DesktopServices object or runtime bundle."""
    if services is not None and not isinstance(services, DesktopServices):
        build = getattr(services, "build_services", None)
        if not callable(build):
            raise TypeError("services must be DesktopServices or expose build_services()")
        services = build()
    root = tk.Tk()
    UnifiedDesktopApplication(root, services)
    root.mainloop()


if __name__ == "__main__":
    run()
