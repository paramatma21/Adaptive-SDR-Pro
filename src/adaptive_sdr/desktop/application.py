"""Unified Tkinter application shell for Adaptive SDR Pro.

Milestone 16.2 supplies the desktop window, navigation, page layout, and
honest not-yet-connected status presentation. Domain operations are deliberately
left to their later Phase 16 milestones; this shell does not open a radio,
start a stream, or claim that a peer is connected.
"""

from __future__ import annotations

from dataclasses import dataclass
import queue
import threading
import tkinter as tk
from tkinter import ttk

from adaptive_sdr.desktop.services.devices import DeviceDiscoveryService


@dataclass(frozen=True, slots=True)
class DesktopPage:
    """Static description of one page in the unified application shell."""

    key: str
    title: str
    subtitle: str
    sections: tuple[tuple[str, str], ...]


PAGE_DEFINITIONS = (
    DesktopPage(
        "overview",
        "Overview",
        "Unified control room for the Adaptive SDR Pro communication system.",
        (
            ("Radio devices", "Radio is not connected; device discovery and connection controls are introduced in milestone 16.3."),
            ("Communication session", "No peer is connected; transmit and receive session controls are introduced in milestone 16.5."),
            ("Adaptive controller", "AI decisions will be displayed only after fresh receiver feedback is accepted."),
            ("System activity", "Application events and subsystem health will appear here as services are integrated."),
        ),
    ),
    DesktopPage(
        "radio",
        "Radio configuration",
        "USRP device selection and radio configuration.",
        (
            ("Device selection", "Use Detect USRP devices below to scan for UHD devices without opening or transmitting."),
            ("Radio parameters", "Frequency, sample rate, gain, bandwidth, and channel configuration are planned for milestone 16.4."),
            ("Radio state", "No radio session has been opened by this interface."),
        ),
    ),
    DesktopPage(
        "communication",
        "Communication",
        "Transmit, receive, modulation, and multimedia controls.",
        (
            ("Transmit and receive", "TX/RX service integration is planned for milestone 16.5."),
            ("Modulation", "Modulation configuration is planned for milestone 16.6."),
            ("AI adaptation", "Feedback-gated AI controller integration is planned for milestone 16.7."),
            ("Live media and transfer", "Audio, video, and file/data transfer are planned for milestones 16.8–16.10."),
        ),
    ),
    DesktopPage(
        "monitoring",
        "Spectrum and link",
        "Spectrum visibility and live communication-quality telemetry.",
        (
            ("Spectrum monitor", "The existing spectrum monitor will be integrated in milestone 16.11."),
            ("Channel quality", "Receiver feedback and link-quality metrics are planned for milestone 16.12."),
            ("Packet statistics", "Packet delivery, loss, retry, and error metrics are planned for milestone 16.13."),
        ),
    ),
    DesktopPage(
        "logs",
        "Logs and sessions",
        "Application events, session lifecycle, and error visibility.",
        (
            ("Connection and session", "Centralized connection/session management is planned for milestone 16.14."),
            ("Application log", "Structured application logging and error handling are planned for milestone 16.15."),
            ("Validation", "Integrated software validation is planned for milestone 16.16."),
        ),
    ),
)


class UnifiedDesktopApplication:
    """Single-window application shell with a left navigation rail."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self._pages = {page.key: page for page in PAGE_DEFINITIONS}
        self._nav_buttons: dict[str, ttk.Button] = {}
        self._current_page = "overview"
        self._device_discovery = DeviceDiscoveryService()
        self._device_updates: queue.Queue[tuple[bool, object]] = queue.Queue(maxsize=1)
        self._device_thread: threading.Thread | None = None
        self._device_status_text = "Not scanned yet — detection does not connect or transmit."

        root.title("Adaptive SDR Pro — Unified Desktop Application")
        root.geometry("1180x760")
        root.minsize(900, 620)
        root.configure(background="#eef2f6")
        self._configure_style()
        self._build_shell()
        self.show_page("overview")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self._poll_device_updates)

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
        style.map("Nav.TButton", background=[("active", "#2b4562")],
                  foreground=[("active", "#ffffff")])
        style.configure("ActiveNav.TButton", font=("Segoe UI", 10, "bold"),
                        padding=(12, 10), anchor="w", background="#315b82",
                        foreground="#ffffff")
        style.configure("PageTitle.TLabel", background="#eef2f6", foreground="#17283b",
                        font=("Segoe UI", 23, "bold"))
        style.configure("Subtitle.TLabel", background="#eef2f6", foreground="#5d6c7d",
                        font=("Segoe UI", 10))
        style.configure("Section.TLabelframe.Label", background="#ffffff",
                        foreground="#1c3045", font=("Segoe UI", 10, "bold"))
        style.configure("Card.TFrame", background="#ffffff", relief="solid", borderwidth=1)
        style.configure("CardTitle.TLabel", background="#ffffff", foreground="#20364c",
                        font=("Segoe UI", 11, "bold"))
        style.configure("CardBody.TLabel", background="#ffffff", foreground="#657487",
                        font=("Segoe UI", 9), wraplength=330)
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
            anchor="w", pady=(4, 24)
        )
        ttk.Separator(sidebar).pack(fill="x", pady=(0, 14))

        for page in PAGE_DEFINITIONS:
            button = ttk.Button(
                sidebar,
                text=page.title,
                style="Nav.TButton",
                command=lambda key=page.key: self.show_page(key),
            )
            button.pack(fill="x", pady=3)
            self._nav_buttons[page.key] = button

        ttk.Frame(sidebar, style="Sidebar.TFrame").pack(fill="both", expand=True)
        ttk.Label(sidebar, text="SOFTWARE INTERFACE", style="SidebarHint.TLabel").pack(anchor="w")
        ttk.Label(sidebar, text="Milestone 16.2", style="SidebarHint.TLabel").pack(
            anchor="w", pady=(4, 0)
        )

        main = ttk.Frame(shell, style="App.TFrame", padding=(26, 22, 26, 14))
        main.pack(side="left", fill="both", expand=True)
        self.page_title = ttk.Label(main, style="PageTitle.TLabel")
        self.page_title.pack(anchor="w")
        self.page_subtitle = ttk.Label(main, style="Subtitle.TLabel")
        self.page_subtitle.pack(anchor="w", pady=(6, 18))

        self.content = ttk.Frame(main, style="App.TFrame")
        self.content.pack(fill="both", expand=True, anchor="nw")

        self.status = tk.StringVar(value="Application shell ready | No radio session opened")
        ttk.Label(main, textvariable=self.status, style="Status.TLabel").pack(
            fill="x", side="bottom", pady=(14, 0)
        )

    def show_page(self, key: str) -> None:
        """Render a known page and update navigation selection."""
        if key not in self._pages:
            raise ValueError(f"unknown desktop page: {key}")
        page = self._pages[key]
        self._current_page = key
        self.page_title.configure(text=page.title)
        self.page_subtitle.configure(text=page.subtitle)

        for page_key, button in self._nav_buttons.items():
            button.configure(style="ActiveNav.TButton" if page_key == key else "Nav.TButton")

        for child in self.content.winfo_children():
            child.destroy()

        columns = 2 if len(page.sections) > 2 else 1
        for index, (heading, description) in enumerate(page.sections):
            card = ttk.Frame(self.content, style="Card.TFrame", padding=(18, 16))
            row, column = divmod(index, columns)
            card.grid(row=row, column=column, sticky="nsew", padx=6, pady=6)
            self.content.grid_columnconfigure(column, weight=1, uniform="desktop-cards")
            self.content.grid_rowconfigure(row, weight=1)
            ttk.Label(card, text=heading, style="CardTitle.TLabel").pack(anchor="w")
            ttk.Label(card, text=description, style="CardBody.TLabel").pack(
                anchor="w", fill="x", pady=(9, 0)
            )

        if key == "radio":
            ttk.Button(
                self.content,
                text="Detect USRP devices",
                command=self._start_device_discovery,
            ).grid(row=2, column=0, sticky="w", padx=6, pady=(12, 4))
            self.device_status = tk.StringVar(
                value=self._device_status_text
            )
            ttk.Label(
                self.content,
                textvariable=self.device_status,
                style="CardBody.TLabel",
                wraplength=700,
            ).grid(row=3, column=0, columnspan=2, sticky="w", padx=6, pady=4)

    def _start_device_discovery(self) -> None:
        """Run potentially blocking UHD discovery away from the UI thread."""
        if self._device_thread is not None and self._device_thread.is_alive():
            return
        if hasattr(self, "device_status"):
            self._device_status_text = "Searching for UHD devices…"\n            self.device_status.set(self._device_status_text)
        self._device_thread = threading.Thread(
            target=self._discover_devices_worker,
            daemon=True,
            name="asdr-device-discovery",
        )
        self._device_thread.start()

    def _discover_devices_worker(self) -> None:
        try:
            devices = self._device_discovery.discover()
            result: tuple[bool, object] = (True, devices)
        except Exception as exc:
            result = (False, f"{type(exc).__name__}: {exc}")
        try:
            self._device_updates.put_nowait(result)
        except queue.Full:
            pass

    def _poll_device_updates(self) -> None:
        try:
            success, payload = self._device_updates.get_nowait()
        except queue.Empty:
            pass
        else:
            if hasattr(self, "device_status"):
                if success:
                    devices = payload
                    if devices:
                        lines = [device.display_name for device in devices]
                        self.device_status.set(
                            f"Detected {len(devices)} UHD device(s):\\n" + "\\n".join(lines)
                            + "\\nDiscovery only — no device has been opened."
                        )
                    else:
                        self._device_status_text = "No UHD devices detected. Check USB, UHD driver, and power."\n                        self.device_status.set(self._device_status_text)
                else:
                    self._device_status_text = f"Device discovery failed: {payload}"\n                    self.device_status.set(self._device_status_text)
        if self.root.winfo_exists():
            self.root.after(100, self._poll_device_updates)

    def close(self) -> None:
        """Close the shell; later milestones will add coordinated service shutdown."""
        self.root.destroy()


def run() -> None:
    """Launch the unified desktop application shell."""
    root = tk.Tk()
    UnifiedDesktopApplication(root)
    root.mainloop()


if __name__ == "__main__":
    run()
