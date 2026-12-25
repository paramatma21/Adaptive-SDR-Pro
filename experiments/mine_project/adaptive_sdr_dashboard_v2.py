"""Tkinter demonstration dashboard for the existing Adaptive SDR AWGN project.

Save beside adaptive_packet_recovery.py. Existing source files are not modified.
The dashboard runs the same GNU Radio worker, AI guard, and packet recovery
functions as adaptive_packet_recovery.py, without opening its file picker.
Software-only simulated ARQ; not an over-the-air ACK link.
"""
from __future__ import annotations

import csv
import contextlib
from datetime import datetime
import hashlib
import importlib
from pathlib import Path
import queue
import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

ROOT = Path(__file__).resolve().parent
NOISES = [0.05, 0.10, 0.20, 0.30, 0.40]


class QueueWriter:
    """Capture packet recovery print messages without touching other scripts."""
    def __init__(self, events):
        self.events = events
        self.pending = ''

    def write(self, value):
        self.pending += str(value)
        while '\n' in self.pending:
            line, self.pending = self.pending.split('\n', 1)
            if line.strip():
                self.events.put(('log', line))

    def flush(self):
        if self.pending.strip():
            self.events.put(('log', self.pending))
        self.pending = ''


class Dashboard(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Adaptive SDR | Multimedia Demonstration Dashboard')
        self.geometry('1050x760')
        self.minsize(830, 600)
        self.configure(bg='#101a2b')
        self.events = queue.Queue()
        self.busy = False
        self.recovered_files = {}
        self.path = tk.StringVar(value='No file selected')
        self.noise_choice = tk.StringVar(value='All five noise levels')
        self.packet_size = tk.StringVar(value='1024')
        self.max_retries = tk.StringVar(value='5')
        self.min_packet_size = tk.StringVar(value='256')
        self.snr = tk.StringVar(value='—')
        self.ai = tk.StringVar(value='—')
        self.mod = tk.StringVar(value='—')
        self.result = tk.StringVar(value='Not started')
        self.output_path = tk.StringVar(value='—')
        self._build()
        self.after(100, self._drain)

    def _build(self):
        style = ttk.Style(self)
        if 'clam' in style.theme_names():
            style.theme_use('clam')
        style.configure('Panel.TFrame', background='#17253b')
        style.configure('Panel.TLabel', background='#17253b', foreground='#e9f1ff', font=('Segoe UI', 10))
        style.configure('Title.TLabel', background='#101a2b', foreground='#f3f7ff', font=('Segoe UI', 20, 'bold'))
        style.configure('Sub.TLabel', background='#101a2b', foreground='#a7b9d0', font=('Segoe UI', 10))
        style.configure('Run.TButton', font=('Segoe UI', 11, 'bold'), padding=9)
        style.configure('Treeview', rowheight=27, font=('Segoe UI', 10))
        style.configure('Treeview.Heading', font=('Segoe UI', 10, 'bold'))

        wrapper = tk.Frame(self, bg='#101a2b', padx=22, pady=18)
        wrapper.pack(fill='both', expand=True)
        ttk.Label(wrapper, text='ADAPTIVE SDR  /  MULTIMEDIA DEMO', style='Title.TLabel').pack(anchor='w')
        ttk.Label(wrapper, text='GNU Radio AWGN simulation  •  Random Forest AI  •  CRC-32  •  Adaptive packet recovery', style='Sub.TLabel').pack(anchor='w', pady=(2, 14))

        setup = ttk.Frame(wrapper, style='Panel.TFrame', padding=14)
        setup.pack(fill='x')
        ttk.Label(setup, text='INPUT FILE', style='Panel.TLabel').grid(row=0, column=0, sticky='w')
        self.path_label = ttk.Label(setup, textvariable=self.path, style='Panel.TLabel', wraplength=690)
        self.path_label.grid(row=1, column=0, columnspan=4, sticky='w', pady=(3, 10))
        self.browse = ttk.Button(setup, text='Choose image / audio / video', command=self._choose)
        self.browse.grid(row=0, column=4, rowspan=2, sticky='e', padx=(10, 0))
        ttk.Label(setup, text='NOISE TEST', style='Panel.TLabel').grid(row=2, column=0, sticky='w')
        self.noise_box = ttk.Combobox(setup, textvariable=self.noise_choice, state='readonly', width=25,
                                      values=['All five noise levels'] + [f'{v:.2f}' for v in NOISES])
        self.noise_box.grid(row=3, column=0, sticky='w', pady=(4, 0))
        for col, (label, var, width) in enumerate([('PACKET SIZE', self.packet_size, 10),
                                                   ('MAX RETRIES', self.max_retries, 10),
                                                   ('MIN PACKET SIZE', self.min_packet_size, 12)], start=1):
            ttk.Label(setup, text=label, style='Panel.TLabel').grid(row=2, column=col, sticky='w', padx=10)
            ttk.Entry(setup, textvariable=var, width=width).grid(row=3, column=col, sticky='w', padx=10, pady=(4, 0))
        setup.columnconfigure(0, weight=1)

        toolbar = tk.Frame(wrapper, bg='#101a2b')
        toolbar.pack(fill='x', pady=12)
        self.run_button = ttk.Button(toolbar, text='▶  START SIMULATION', style='Run.TButton', command=self._start)
        self.run_button.pack(side='left')
        ttk.Label(toolbar, textvariable=self.result, style='Sub.TLabel').pack(side='left', padx=16)
        self.progress = ttk.Progressbar(toolbar, length=200, mode='determinate', maximum=5)
        self.progress.pack(side='right')

        previews = tk.Frame(wrapper, bg='#101a2b')
        previews.pack(fill='x', pady=(0, 10))
        self.original_button = ttk.Button(previews, text='View Original', command=self._view_original, state='disabled')
        self.original_button.pack(side='left', padx=(0, 8))
        self.recovered_button = ttk.Button(previews, text='View Recovered', command=self._view_recovered, state='disabled')
        self.recovered_button.pack(side='left')
        ttk.Label(previews, text='Select a successful result row to view its recovered file.', style='Sub.TLabel').pack(side='left', padx=12)

        stats = ttk.Frame(wrapper, style='Panel.TFrame', padding=12)
        stats.pack(fill='x')
        for i, (label, var) in enumerate([('MEASURED PILOT SNR', self.snr), ('AI PREDICTION', self.ai),
                                          ('GUARDED MODULATION', self.mod)]):
            block = tk.Frame(stats, bg='#17253b')
            block.grid(row=0, column=i, sticky='ew', padx=12)
            tk.Label(block, text=label, bg='#17253b', fg='#a7b9d0', font=('Segoe UI', 9)).pack(anchor='w')
            tk.Label(block, textvariable=var, bg='#17253b', fg='#69dbd3', font=('Segoe UI', 18, 'bold')).pack(anchor='w')
            stats.columnconfigure(i, weight=1)

        ttk.Label(wrapper, text='LIVE RESULTS', style='Sub.TLabel').pack(anchor='w', pady=(14, 6))
        columns = ('noise', 'snr', 'ai', 'guard', 'status', 'attempts', 'retries', 'splits', 'sha')
        self.table = ttk.Treeview(wrapper, columns=columns, show='headings', height=6)
        labels = ['Noise', 'SNR (dB)', 'AI', 'Guard', 'Status', 'Attempts', 'Retries', 'Splits', 'SHA-256']
        widths = [65, 90, 85, 95, 145, 80, 75, 65, 75]
        for key, label, width in zip(columns, labels, widths):
            self.table.heading(key, text=label)
            self.table.column(key, width=width, anchor='center', stretch=True)
        self.table.pack(fill='x')
        self.table.bind('<<TreeviewSelect>>', self._refresh_preview)

        ttk.Label(wrapper, text='ACTIVITY LOG', style='Sub.TLabel').pack(anchor='w', pady=(14, 5))
        log_frame = tk.Frame(wrapper, bg='#17253b')
        log_frame.pack(fill='both', expand=True)
        self.log = tk.Text(log_frame, height=9, bg='#17253b', fg='#d9e6f6', insertbackground='white',
                           font=('Consolas', 9), borderwidth=0, padx=10, pady=8, wrap='word', state='disabled')
        scrollbar = ttk.Scrollbar(log_frame, orient='vertical', command=self.log.yview)
        self.log.configure(yscrollcommand=scrollbar.set)
        self.log.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        ttk.Label(wrapper, textvariable=self.output_path, style='Sub.TLabel', wraplength=980).pack(anchor='w', pady=(8, 2))
        ttk.Label(wrapper, text='SIMULATION ONLY: software-controlled retries; no USRP hardware or over-the-air ACK channel.', style='Sub.TLabel').pack(anchor='w')

    def _choose(self):
        chosen = filedialog.askopenfilename(title='Choose image, audio or video')
        if chosen:
            self.path.set(chosen)
            self.original_button.configure(state='normal')
            self.recovered_files.clear()
            self._refresh_preview()

    def _refresh_preview(self, event=None):
        selected = self.table.selection()
        path = self.recovered_files.get(selected[0]) if selected else None
        self.recovered_button.configure(state='normal' if path and Path(path).is_file() and not self.busy else 'disabled')

    def _open_media(self, path):
        try:
            if not Path(path).is_file():
                raise FileNotFoundError(str(path))
            os.startfile(str(path))
        except OSError as exc:
            messagebox.showerror('Cannot open media', str(exc))

    def _view_original(self):
        self._open_media(self.path.get())

    def _view_recovered(self):
        selected = self.table.selection()
        if selected and selected[0] in self.recovered_files:
            self._open_media(self.recovered_files[selected[0]])

    @staticmethod
    def _find_verified_media(folder, source, payload):
        # The recovery module's output filename is not assumed. Search only
        # the current condition folder, and verify the actual saved bytes.
        expected = hashlib.sha256(payload).digest()
        candidates = [p for p in folder.rglob('*') if p.is_file()
                      and p.suffix.lower() == source.suffix.lower()]
        candidates.sort(key=lambda p: (not any(w in p.name.lower() for w in ('recover', 'reconstruct', 'received')), str(p)))
        for candidate in candidates:
            try:
                if candidate.stat().st_size != len(payload):
                    continue
                if hashlib.sha256(candidate.read_bytes()).digest() == expected:
                    return str(candidate.resolve())
            except OSError:
                continue
        return None

    def _start(self):
        source = Path(self.path.get())
        if not source.is_file():
            messagebox.showerror('Choose a file', 'Please select an existing image, audio or video file.')
            return
        try:
            packet_size = int(self.packet_size.get())
            min_size = int(self.min_packet_size.get())
            retries = int(self.max_retries.get())
            if not (1 <= min_size <= packet_size <= 60000 and 0 <= retries <= 100):
                raise ValueError('Require 1 ≤ minimum packet size ≤ packet size ≤ 60000; retries 0–100')
            if source.stat().st_size == 0:
                raise ValueError('The selected file is empty')
        except ValueError as exc:
            messagebox.showerror('Invalid settings', str(exc))
            return
        levels = NOISES if self.noise_choice.get().startswith('All') else [float(self.noise_choice.get())]
        self.recovered_files.clear()
        self.recovered_button.configure(state='disabled')
        self.progress.configure(maximum=len(levels), value=0)
        self.result.set('Running…')
        self.snr.set('—'); self.ai.set('—'); self.mod.set('—')
        self.output_path.set('—')
        for row in self.table.get_children():
            self.table.delete(row)
        self.log.configure(state='normal'); self.log.delete('1.0', 'end'); self.log.configure(state='disabled')
        self.busy = True
        self.run_button.configure(state='disabled')
        self.browse.configure(state='disabled')
        self.noise_box.configure(state='disabled')
        thread = threading.Thread(target=self._execute, args=(source, levels, packet_size, retries, min_size), daemon=True)
        thread.start()

    def _execute(self, source, levels, packet_size, retries, min_size):
        """Background worker; never calls Tk widgets directly."""
        try:
            # Import existing modules only after Start, so the dashboard can open
            # and report missing dependencies clearly.
            joblib = importlib.import_module('joblib')
            pd = importlib.import_module('pandas')
            guard = importlib.import_module('ai_reliability_guard')
            arq = importlib.import_module('adaptive_packet_recovery')
            if not arq.RADIO.is_file() or not arq.WORKER.is_file():
                raise FileNotFoundError('radioconda/python.exe or adaptive_gnuradio_runner.py not found')
            bundle = joblib.load(guard.MODEL_PATH)  # Only the user's trusted local model.
            data = pd.read_csv(guard.DATA_PATH)
            if len(data) != 50000 or not guard.REQUIRED <= set(data.columns):
                raise ValueError('Missing/incomplete 50,000-row AI training dataset')
            thresholds = guard.build_thresholds(data, float(bundle['ber_threshold']), 0.5)
            payload = source.read_bytes()
            parent = ROOT / 'adaptive_runs' / ('dashboard_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            parent.mkdir(parents=True, exist_ok=False)
            self.events.put(('log', f'Input: {source.name} ({len(payload):,} bytes)'))
            self.events.put(('log', f'Output folder: {parent}'))
            rows = []
            for noise in levels:
                recovered = None
                row = dict.fromkeys(arq.FIELDS, '')
                row['noise_voltage'] = noise
                self.events.put(('log', f'\nNoise {noise:.3f}: measuring pilot SNR…'))
                try:
                    measurement = arq.run_worker('--noise', noise, '--measure')
                    snr = float(measurement['snr_db'])
                    power = float(measurement['noise_power'])
                    decision = guard.predict(bundle, snr, power, thresholds, 0.65)
                    mod = decision['selected']
                    row.update(snr_db=round(snr, 4), ai_prediction=decision['ai_prediction'], modulation=mod)
                    self.events.put(('decision', f'{snr:.2f} dB', decision['ai_prediction'], mod))
                    self.events.put(('log', f'  SNR {snr:.2f} dB | AI {decision["ai_prediction"]} | Guard {mod}'))
                    if mod == guard.NONE:
                        row['status'] = 'SKIPPED_NO_RELIABLE_MODULATION'
                    else:
                        folder = parent / f'noise_{noise:.3f}_{mod}'
                        row['run_folder'] = str(folder)
                        # Forward packet splitting/progress lines to the activity log.
                        # Only the worker calls the existing recovery function here.
                        import sys
                        with contextlib.redirect_stdout(QueueWriter(self.events)) as capture:
                            result = arq.run_condition(source, payload, mod, noise, folder, packet_size, retries, min_size)
                            capture.flush()
                        row.update(result)
                        if row['status'] == 'PASS' and str(row['sha256_match']).lower() == 'true':
                            recovered = self._find_verified_media(folder, source, payload)
                            if recovered:
                                self.events.put(('log', f'  Verified media: {recovered}'))
                            else:
                                self.events.put(('log', '  No matching saved media file found for preview.'))
                    self.events.put(('log', f'  {row["status"]} | attempts {row["attempts"]} | retransmissions {row["retransmissions"]}'))
                except Exception as exc:
                    row['status'] = 'ERROR'
                    row['error'] = str(exc)
                    self.events.put(('log', f'  ERROR: {exc}'))
                rows.append(row)
                csv_path = parent / 'packet_arq_results.csv'
                with csv_path.open('w', newline='', encoding='utf-8-sig') as handle:
                    writer = csv.DictWriter(handle, fieldnames=arq.FIELDS)
                    writer.writeheader()
                    writer.writerows(rows)
                self.events.put(('row', row, recovered))
            self.events.put(('done', str(parent / 'packet_arq_results.csv'), sum(r['status'] == 'PASS' for r in rows), len(rows)))
        except Exception as exc:
            self.events.put(('fatal', str(exc)))

    def _drain(self):
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind == 'log':
                    self.log.configure(state='normal')
                    self.log.insert('end', event[1] + '\n')
                    self.log.see('end')
                    self.log.configure(state='disabled')
                elif kind == 'decision':
                    self.snr.set(event[1]); self.ai.set(event[2]); self.mod.set(event[3])
                elif kind == 'row':
                    r = event[1]
                    item = self.table.insert('', 'end', values=(f'{r["noise_voltage"]:.2f}', r['snr_db'],
                        r['ai_prediction'], r['modulation'], r['status'], r['attempts'],
                        r['retransmissions'], r['split_events'], str(r['sha256_match'])))
                    if event[2]:
                        self.recovered_files[item] = event[2]
                        self.table.selection_set(item)
                        self.table.see(item)
                    self._refresh_preview()
                    self.progress.configure(value=float(self.progress['value']) + 1)
                elif kind in ('done', 'fatal'):
                    self.busy = False
                    self.run_button.configure(state='normal')
                    self.browse.configure(state='normal')
                    self.noise_box.configure(state='readonly')
                    self._refresh_preview()
                    if kind == 'done':
                        self.result.set(f'Completed: {event[2]}/{event[3]} PASS')
                        self.output_path.set('Results CSV: ' + event[1])
                    else:
                        self.result.set('Unable to run')
                        self.output_path.set(event[1])
                        messagebox.showerror('Simulation setup error', event[1])
        except queue.Empty:
            pass
        self.after(100, self._drain)


if __name__ == '__main__':
    Dashboard().mainloop()
