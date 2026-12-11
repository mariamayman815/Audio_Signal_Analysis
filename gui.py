"""
Audio Signal Analysis — Dark Desktop GUI
Run from the project root:
    python gui.py

The interface uses Tkinter + Matplotlib and the project's existing MFCC
extractor when available. Audio I/O and common DSP actions have safe,
self-contained fallbacks so the GUI does not depend on undocumented APIs.
"""

from __future__ import annotations

import csv
import os
import threading
import traceback
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import soundfile as sf
from scipy import signal
from scipy.fft import rfft, rfftfreq

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


APP_TITLE = "AUDIO LAB  |  Speech & Signal Analysis"
ROOT = Path(__file__).resolve().parent
AUDIO_DIR = ROOT / "audio"
ORIGINAL_DIR = AUDIO_DIR / "original"
PROCESSED_DIR = AUDIO_DIR / "processed"
DATASET_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "outputs"

BG = "#0b1020"
PANEL = "#121a2b"
PANEL_2 = "#182338"
BORDER = "#26344d"
TEXT = "#e8eef9"
MUTED = "#91a0b8"
ACCENT = "#7c8cff"
CYAN = "#42d6c8"
GREEN = "#55d69e"
ORANGE = "#f0b45b"
RED = "#f07886"
PLOT_BG = "#10192a"


def mono(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        # soundfile returns (samples, channels)
        audio = np.mean(audio, axis=1)
    return audio.reshape(-1)


def load_audio(path: str):
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    return data, int(sr)


def save_audio(path: str, data: np.ndarray, sr: int):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, data, sr)


def duration_of(audio, sr):
    return len(audio) / float(sr) if sr else 0.0


def safe_normalize(audio):
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    return audio / peak if peak > 1e-12 else audio.copy()


def calculate_wer(reference: str, hypothesis: str) -> float:
    ref = reference.lower().strip().split()
    hyp = hypothesis.lower().strip().split()
    if not ref:
        return 0.0 if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for i, word in enumerate(ref, 1):
        current = [i]
        for j, other in enumerate(hyp, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (word != other)
            ))
        previous = current
    return previous[-1] / len(ref)


class AudioLabApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1450x900")
        self.root.minsize(1120, 720)
        self.root.configure(bg=BG)

        self.audio = None
        self.sr = None
        self.audio_path = None
        self.processed = None
        self.processed_sr = None
        self.last_transcript = ""
        self.whisper_model = None
        self.busy = False

        self._configure_style()
        self._build_shell()
        self._refresh_dashboard()
        self._show_page("Dashboard")

    # ---------------------------- styling/layout ----------------------------
    def _configure_style(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 10))
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("Muted.TLabel", background=BG, foreground=MUTED)
        style.configure("Panel.TLabel", background=PANEL, foreground=TEXT)
        style.configure("Title.TLabel", background=BG, foreground=TEXT,
                        font=("Segoe UI Semibold", 22))
        style.configure("Sub.TLabel", background=BG, foreground=MUTED,
                        font=("Segoe UI", 10))
        style.configure("TButton", background=PANEL_2, foreground=TEXT,
                        bordercolor=BORDER, padding=(12, 8), relief="flat")
        style.map("TButton", background=[("active", "#263858")],
                  foreground=[("disabled", MUTED)])
        style.configure("Accent.TButton", background=ACCENT, foreground="#ffffff",
                        padding=(13, 9), borderwidth=0)
        style.map("Accent.TButton", background=[("active", "#6878ed")])
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=PANEL_2, foreground=MUTED,
                        padding=(15, 9), borderwidth=0)
        style.map("TNotebook.Tab", background=[("selected", ACCENT)],
                  foreground=[("selected", "#ffffff")])
        style.configure("TEntry", fieldbackground=PANEL_2, foreground=TEXT,
                        insertcolor=TEXT, bordercolor=BORDER, padding=7)
        style.configure("TCombobox", fieldbackground=PANEL_2, foreground=TEXT,
                        background=PANEL_2, arrowcolor=TEXT, padding=6)
        style.map("TCombobox", fieldbackground=[("readonly", PANEL_2)],
                  foreground=[("readonly", TEXT)])
        style.configure("Treeview", background=PANEL, fieldbackground=PANEL,
                        foreground=TEXT, rowheight=28, bordercolor=BORDER)
        style.configure("Treeview.Heading", background=PANEL_2,
                        foreground=TEXT, relief="flat")
        style.map("Treeview", background=[("selected", "#34466d")])
        style.configure("Horizontal.TProgressbar", troughcolor=PANEL_2,
                        background=ACCENT, bordercolor=PANEL_2)

    def _build_shell(self):
        shell = tk.Frame(self.root, bg=BG)
        shell.pack(fill="both", expand=True)

        sidebar = tk.Frame(shell, bg="#0e1627", width=235)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        brand = tk.Frame(sidebar, bg="#0e1627")
        brand.pack(fill="x", padx=20, pady=(25, 28))
        tk.Label(brand, text="◈  AUDIO LAB", bg="#0e1627", fg=TEXT,
                 font=("Segoe UI Semibold", 17)).pack(anchor="w")
        tk.Label(brand, text="DIGITAL SIGNAL PROCESSING", bg="#0e1627",
                 fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", pady=(5, 0))

        tk.Label(sidebar, text="WORKSPACE", bg="#0e1627", fg="#667894",
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=20, pady=(0, 9))

        self.nav_buttons = {}
        pages = [
            ("Dashboard", "⌂"),
            ("Audio Analysis", "◉"),
            ("DSP Processing", "⌁"),
            ("Feature Extraction", "▦"),
            ("Speech Recognition", "✦"),
            ("Dataset", "▤"),
            ("Evaluation", "⌗"),
        ]
        for name, symbol in pages:
            btn = tk.Button(
                sidebar, text=f"   {symbol}    {name}", anchor="w",
                command=lambda n=name: self._show_page(n),
                bg="#0e1627", fg=MUTED, activebackground="#1d2a43",
                activeforeground=TEXT, relief="flat", bd=0,
                font=("Segoe UI", 10), padx=10, pady=12, cursor="hand2"
            )
            btn.pack(fill="x", padx=10, pady=2)
            self.nav_buttons[name] = btn

        bottom = tk.Frame(sidebar, bg="#0e1627")
        bottom.pack(side="bottom", fill="x", padx=18, pady=20)
        tk.Frame(bottom, bg=BORDER, height=1).pack(fill="x", pady=(0, 12))
        tk.Label(bottom, text="PROJECT STATUS", bg="#0e1627", fg="#667894",
                 font=("Segoe UI", 8, "bold")).pack(anchor="w")
        self.sidebar_status = tk.Label(bottom, text="●  No audio loaded",
                                        bg="#0e1627", fg=ORANGE,
                                        font=("Segoe UI", 9))
        self.sidebar_status.pack(anchor="w", pady=(8, 0))

        main = tk.Frame(shell, bg=BG)
        main.pack(side="left", fill="both", expand=True)
        self.header = tk.Frame(main, bg=BG)
        self.header.pack(fill="x", padx=30, pady=(24, 12))
        self.page_title = ttk.Label(self.header, text="Dashboard", style="Title.TLabel")
        self.page_title.pack(anchor="w")
        self.page_subtitle = ttk.Label(self.header, text="Your speech analysis workspace",
                                       style="Sub.TLabel")
        self.page_subtitle.pack(anchor="w", pady=(4, 0))

        self.content = tk.Frame(main, bg=BG)
        self.content.pack(fill="both", expand=True, padx=30, pady=(5, 22))

        statusbar = tk.Frame(main, bg="#0e1627", height=30)
        statusbar.pack(fill="x", side="bottom")
        self.status_var = tk.StringVar(value="Ready")
        tk.Label(statusbar, textvariable=self.status_var, bg="#0e1627",
                 fg=MUTED, anchor="w", padx=15, font=("Segoe UI", 9)).pack(fill="x")

    def _clear_content(self):
        for child in self.content.winfo_children():
            child.destroy()

    def _show_page(self, name):
        for page, btn in self.nav_buttons.items():
            btn.configure(bg="#1b2942" if page == name else "#0e1627",
                          fg=TEXT if page == name else MUTED)
        self._clear_content()
        self.page_title.configure(text=name)
        subtitles = {
            "Dashboard": "Your speech analysis workspace",
            "Audio Analysis": "Inspect the signal in time and frequency domains",
            "DSP Processing": "Apply practical operations to your audio",
            "Feature Extraction": "Explore Mel spectrogram and MFCC features",
            "Speech Recognition": "Convert speech recordings into text with Whisper",
            "Dataset": "Browse the project's audio dataset and metadata",
            "Evaluation": "Compare reference transcripts with recognition output",
        }
        self.page_subtitle.configure(text=subtitles.get(name, ""))
        getattr(self, f"_page_{name.lower().replace(' ', '_')}")()

    # -------------------------------- helpers --------------------------------
    def _card(self, parent, title, value, note="", color=ACCENT):
        card = tk.Frame(parent, bg=PANEL, highlightbackground=BORDER,
                        highlightthickness=1, padx=18, pady=15)
        tk.Label(card, text=title.upper(), bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w")
        tk.Label(card, text=value, bg=PANEL, fg=color,
                 font=("Segoe UI Semibold", 23)).pack(anchor="w", pady=(8, 2))
        if note:
            tk.Label(card, text=note, bg=PANEL, fg=MUTED,
                     font=("Segoe UI", 9)).pack(anchor="w")
        return card

    def _panel(self, parent, title, subtitle=None):
        frame = tk.Frame(parent, bg=PANEL, highlightbackground=BORDER,
                         highlightthickness=1, padx=16, pady=14)
        top = tk.Frame(frame, bg=PANEL)
        top.pack(fill="x", pady=(0, 10))
        tk.Label(top, text=title, bg=PANEL, fg=TEXT,
                 font=("Segoe UI Semibold", 11)).pack(anchor="w")
        if subtitle:
            tk.Label(top, text=subtitle, bg=PANEL, fg=MUTED,
                     font=("Segoe UI", 9)).pack(anchor="w", pady=(3, 0))
        return frame

    def _button(self, parent, text, command, accent=False):
        return ttk.Button(parent, text=text, command=command,
                          style="Accent.TButton" if accent else "TButton")

    def _entry(self, parent, label, default="", width=13):
        wrap = tk.Frame(parent, bg=PANEL)
        tk.Label(wrap, text=label, bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9)).pack(anchor="w", pady=(0, 5))
        var = tk.StringVar(value=str(default))
        ent = ttk.Entry(wrap, textvariable=var, width=width)
        ent.pack(anchor="w")
        return wrap, var

    def _plot(self, parent, count=1, height=3.0):
        fig = Figure(figsize=(8, height * count), dpi=100, facecolor=PLOT_BG)
        axes = [fig.add_subplot(count, 1, i + 1) for i in range(count)]
        if count == 1:
            axes = [axes[0]]
        for ax in axes:
            ax.set_facecolor(PLOT_BG)
            ax.tick_params(colors=MUTED, labelsize=8)
            for spine in ax.spines.values():
                spine.set_color(BORDER)
            ax.grid(True, color="#26344d", alpha=0.5, linewidth=0.6)
            ax.xaxis.label.set_color(MUTED)
            ax.yaxis.label.set_color(MUTED)
            ax.title.set_color(TEXT)
        fig.tight_layout(pad=2.0)
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        return fig, axes, canvas

    def _require_audio(self):
        if self.audio is None:
            messagebox.showinfo("Load audio", "Load an audio file first.")
            return False
        return True

    def _set_status(self, message):
        self.status_var.set(message)

    def _load_dialog(self):
        path = filedialog.askopenfilename(
            title="Choose audio file",
            filetypes=[("Audio files", "*.wav *.flac *.ogg *.aiff"), ("All files", "*.*")]
        )
        if not path:
            return
        try:
            data, sr = load_audio(path)
            if len(data) == 0:
                raise ValueError("The selected audio file is empty.")
            self.audio = data
            self.sr = sr
            self.audio_path = Path(path)
            self.processed = None
            self.processed_sr = None
            self.sidebar_status.configure(text=f"●  {self.audio_path.name}", fg=GREEN)
            self._set_status(f"Loaded {self.audio_path.name}")
            self._refresh_dashboard()
            messagebox.showinfo("Audio loaded",
                                f"File: {self.audio_path.name}\nSample rate: {sr:,} Hz\n"
                                f"Duration: {duration_of(data, sr):.2f} s")
        except Exception as exc:
            messagebox.showerror("Could not load audio", str(exc))

    def _active_audio(self):
        if self.processed is not None:
            return self.processed, self.processed_sr
        return self.audio, self.sr

    # -------------------------------- dashboard ------------------------------
    def _refresh_dashboard(self):
        if not hasattr(self, "dashboard_cards"):
            return
        for w in self.dashboard_cards.winfo_children():
            w.destroy()
        if self.audio is None:
            values = [("ACTIVE AUDIO", "None", "Load a recording to begin", ORANGE),
                      ("SAMPLE RATE", "—", "Samples per second", ACCENT),
                      ("DURATION", "—", "Recording length", CYAN),
                      ("CHANNELS", "—", "Mono or stereo", GREEN)]
        else:
            channels = self.audio.shape[1] if self.audio.ndim == 2 else 1
            values = [
                ("ACTIVE AUDIO", self.audio_path.name if self.audio_path else "Audio",
                 "Original recording", GREEN),
                ("SAMPLE RATE", f"{self.sr:,} Hz", "Sampling frequency", ACCENT),
                ("DURATION", f"{duration_of(self.audio, self.sr):.2f} s",
                 f"{len(self.audio):,} samples", CYAN),
                ("CHANNELS", str(channels), "Audio channels", GREEN),
            ]
        for i, (title, value, note, color) in enumerate(values):
            self._card(self.dashboard_cards, title, value, note, color).grid(
                row=0, column=i, sticky="nsew", padx=6)
        for i in range(4):
            self.dashboard_cards.columnconfigure(i, weight=1)

    def _page_dashboard(self):
        top = tk.Frame(self.content, bg=BG)
        top.pack(fill="x", pady=(0, 16))
        self.dashboard_cards = tk.Frame(top, bg=BG)
        self.dashboard_cards.pack(fill="x")
        self._refresh_dashboard()

        row = tk.Frame(self.content, bg=BG)
        row.pack(fill="both", expand=True)
        left = self._panel(row, "Quick start", "Load a recording and jump into an analysis workflow")
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))
        self._button(left, "＋  Load audio file", self._load_dialog, True).pack(
            anchor="w", pady=(5, 14))
        for label, desc, page in [
            ("Audio analysis", "Waveform, spectrum and spectrogram", "Audio Analysis"),
            ("DSP processing", "Filtering, normalization and resampling", "DSP Processing"),
            ("Feature extraction", "Mel spectrogram and MFCC", "Feature Extraction"),
            ("Speech recognition", "Transcribe speech using Whisper", "Speech Recognition"),
        ]:
            line = tk.Frame(left, bg=PANEL)
            line.pack(fill="x", pady=7)
            tk.Label(line, text="›", bg=PANEL, fg=ACCENT,
                     font=("Segoe UI Semibold", 17)).pack(side="left", padx=(0, 10))
            info = tk.Frame(line, bg=PANEL)
            info.pack(side="left", fill="x", expand=True)
            tk.Label(info, text=label, bg=PANEL, fg=TEXT,
                     font=("Segoe UI Semibold", 10)).pack(anchor="w")
            tk.Label(info, text=desc, bg=PANEL, fg=MUTED,
                     font=("Segoe UI", 9)).pack(anchor="w")
            self._button(line, "Open", lambda p=page: self._show_page(p)).pack(side="right")

        right = self._panel(row, "Project workspace", "Folders used by this application")
        right.pack(side="left", fill="both", expand=True, padx=(8, 0))
        for name, path in [
            ("Original audio", ORIGINAL_DIR),
            ("Processed audio", PROCESSED_DIR),
            ("Dataset", DATASET_DIR),
            ("Outputs", OUTPUT_DIR),
        ]:
            item = tk.Frame(right, bg=PANEL)
            item.pack(fill="x", pady=9)
            tk.Label(item, text="▣", bg=PANEL, fg=CYAN).pack(side="left", padx=(0, 10))
            tk.Label(item, text=name, bg=PANEL, fg=TEXT).pack(side="left")
            tk.Label(item, text=str(path.relative_to(ROOT)), bg=PANEL,
                     fg=MUTED, font=("Consolas", 8)).pack(side="right")

        if self.audio is not None:
            preview = self._panel(self.content, "Signal preview", self.audio_path.name)
            preview.pack(fill="both", expand=True, pady=(16, 0))
            fig, axes, canvas = self._plot(preview, 1, 2.2)
            x = np.arange(len(mono(self.audio))) / self.sr
            axes[0].plot(x, mono(self.audio), color=ACCENT, linewidth=0.65)
            axes[0].set_xlabel("Time (s)")
            axes[0].set_ylabel("Amplitude")
            axes[0].set_title("Waveform")
            canvas.draw()

    # ------------------------------- audio analysis --------------------------
    def _page_audio_analysis(self):
        toolbar = tk.Frame(self.content, bg=BG)
        toolbar.pack(fill="x", pady=(0, 12))
        self._button(toolbar, "＋ Load audio", self._load_dialog, True).pack(side="left")
        self._button(toolbar, "↻ Refresh plots", self._render_audio_analysis).pack(
            side="left", padx=8)
        self.analysis_info = tk.Label(toolbar, text=self._audio_info(),
                                      bg=BG, fg=MUTED, font=("Segoe UI", 9))
        self.analysis_info.pack(side="right")
        self.analysis_plot_host = tk.Frame(self.content, bg=BG)
        self.analysis_plot_host.pack(fill="both", expand=True)
        self._render_audio_analysis()

    def _audio_info(self):
        if self.audio is None:
            return "No audio loaded"
        return f"{self.audio_path.name}  •  {self.sr:,} Hz  •  {duration_of(self.audio, self.sr):.2f} sec"

    def _render_audio_analysis(self):
        for w in self.analysis_plot_host.winfo_children():
            w.destroy()
        if self.audio is None:
            tk.Label(self.analysis_plot_host, text="Load an audio file to view its analysis.",
                     bg=BG, fg=MUTED, font=("Segoe UI", 13)).pack(expand=True)
            return
        data = mono(self.audio)
        t = np.arange(len(data)) / self.sr
        host = self._panel(self.analysis_plot_host, "Signal diagnostics",
                           "Time-domain and frequency-domain views")
        host.pack(fill="both", expand=True)
        fig, axes, canvas = self._plot(host, 3, 2.05)
        axes[0].plot(t, data, color=ACCENT, linewidth=0.7)
        axes[0].set_title("Waveform")
        axes[0].set_xlabel("Time (s)")
        axes[0].set_ylabel("Amplitude")

        n = len(data)
        spectrum = np.abs(rfft(data))
        freqs = rfftfreq(n, 1 / self.sr)
        axes[1].plot(freqs, spectrum, color=CYAN, linewidth=0.7)
        axes[1].set_title("Magnitude spectrum")
        axes[1].set_xlabel("Frequency (Hz)")
        axes[1].set_ylabel("Magnitude")
        axes[1].set_xlim(0, self.sr / 2)

        if len(data) >= 256:
            f, tt, z = signal.stft(data, fs=self.sr, nperseg=min(1024, len(data)),
                                   noverlap=min(768, max(0, min(1024, len(data)) - 1)))
            axes[2].pcolormesh(tt, f, 20 * np.log10(np.maximum(np.abs(z), 1e-8)),
                               shading="auto", cmap="magma", vmin=-90, vmax=0)
            axes[2].set_ylim(0, min(self.sr / 2, 8000))
        axes[2].set_title("STFT spectrogram")
        axes[2].set_xlabel("Time (s)")
        axes[2].set_ylabel("Frequency (Hz)")
        canvas.draw()
        self.analysis_info.configure(text=self._audio_info())

    # -------------------------------- processing ------------------------------
    def _page_dsp_processing(self):
        if self.audio is None:
            self._empty_page("Load an audio file first, then return here to process it.")
            return
        outer = tk.Frame(self.content, bg=BG)
        outer.pack(fill="both", expand=True)
        controls = self._panel(outer, "Processing controls",
                               "Actions create a processed copy; the original recording stays unchanged")
        controls.pack(fill="x", pady=(0, 12))

        row = tk.Frame(controls, bg=PANEL)
        row.pack(fill="x")
        self.filter_type = tk.StringVar(value="Low-pass")
        self.cutoff_var = tk.StringVar(value="3000")
        self.order_var = tk.StringVar(value="5")
        self.target_rate_var = tk.StringVar(value="16000")
        self.gain_var = tk.StringVar(value="1.0")
        self._control_combo(row, "Filter", self.filter_type,
                            ["Low-pass", "High-pass", "Band-pass", "Band-stop"])
        self._control_entry(row, "Cutoff (Hz)", self.cutoff_var)
        self._control_entry(row, "Order", self.order_var)
        self._control_entry(row, "Target sample rate", self.target_rate_var)
        self._control_entry(row, "Gain", self.gain_var)

        actions = tk.Frame(controls, bg=PANEL)
        actions.pack(fill="x", pady=(15, 0))
        self._button(actions, "Apply filter", self._apply_filter, True).pack(side="left", padx=(0, 7))
        self._button(actions, "Normalize", self._normalize_audio).pack(side="left", padx=7)
        self._button(actions, "Resample", self._resample_audio).pack(side="left", padx=7)
        self._button(actions, "Apply gain", self._apply_gain).pack(side="left", padx=7)
        self._button(actions, "Save processed audio", self._save_processed).pack(side="left", padx=7)
        self._button(actions, "Reset to original", self._reset_processed).pack(side="right")

        self.processing_summary = tk.Label(outer, text="No processing applied yet.",
                                           bg=BG, fg=MUTED, font=("Segoe UI", 9))
        self.processing_summary.pack(anchor="w", pady=(0, 8))
        self.processing_plot_host = tk.Frame(outer, bg=BG)
        self.processing_plot_host.pack(fill="both", expand=True)
        self._render_processing()

    def _control_entry(self, parent, label, var):
        box = tk.Frame(parent, bg=PANEL)
        box.pack(side="left", padx=(0, 18), anchor="n")
        tk.Label(box, text=label, bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9)).pack(anchor="w", pady=(0, 5))
        ttk.Entry(box, textvariable=var, width=13).pack(anchor="w")

    def _control_combo(self, parent, label, var, values):
        box = tk.Frame(parent, bg=PANEL)
        box.pack(side="left", padx=(0, 18), anchor="n")
        tk.Label(box, text=label, bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9)).pack(anchor="w", pady=(0, 5))
        ttk.Combobox(box, textvariable=var, values=values, width=13,
                     state="readonly").pack(anchor="w")

    def _processing_base(self):
        return (mono(self.audio).copy(), self.sr) if self.processed is None else (
            mono(self.processed).copy(), self.processed_sr)

    def _set_processed(self, data, sr, message):
        self.processed = np.asarray(data, dtype=np.float32)
        self.processed_sr = int(sr)
        self.processing_summary.configure(text=message, fg=GREEN)
        self._render_processing()
        self._set_status(message)

    def _apply_filter(self):
        try:
            data, sr = self._processing_base()
            kind = self.filter_type.get()
            cutoff = [float(x.strip()) for x in self.cutoff_var.get().split(",")]
            order = int(self.order_var.get())
            if order < 1 or order > 12:
                raise ValueError("Filter order must be between 1 and 12.")
            nyq = sr / 2
            if kind in ("Band-pass", "Band-stop"):
                if len(cutoff) != 2 or not (0 < cutoff[0] < cutoff[1] < nyq):
                    raise ValueError(f"Enter two cutoffs between 0 and {nyq:.0f} Hz, e.g. 300, 3000.")
                wn = [cutoff[0] / nyq, cutoff[1] / nyq]
                btype = "bandpass" if kind == "Band-pass" else "bandstop"
            else:
                if len(cutoff) != 1 or not 0 < cutoff[0] < nyq:
                    raise ValueError(f"Cutoff must be between 0 and {nyq:.0f} Hz.")
                wn = cutoff[0] / nyq
                btype = "lowpass" if kind == "Low-pass" else "highpass"
            sos = signal.butter(order, wn, btype=btype, output="sos")
            filtered = signal.sosfiltfilt(sos, data) if len(data) > 3 * (2 * len(sos) + 1) else signal.sosfilt(sos, data)
            self._set_processed(filtered, sr, f"{kind} filter applied • order {order}")
        except Exception as exc:
            messagebox.showerror("Filter error", str(exc))

    def _normalize_audio(self):
        data, sr = self._processing_base()
        self._set_processed(safe_normalize(data), sr, "Peak normalization applied")

    def _resample_audio(self):
        try:
            data, sr = self._processing_base()
            target = int(self.target_rate_var.get())
            if target < 1000 or target > 192000:
                raise ValueError("Target sample rate must be between 1,000 and 192,000 Hz.")
            if target == sr:
                messagebox.showinfo("Resampling", "The audio already has this sample rate.")
                return
            g = np.gcd(sr, target)
            converted = signal.resample_poly(data, target // g, sr // g)
            self._set_processed(converted, target, f"Resampled from {sr:,} Hz to {target:,} Hz")
        except Exception as exc:
            messagebox.showerror("Resampling error", str(exc))

    def _apply_gain(self):
        try:
            data, sr = self._processing_base()
            gain = float(self.gain_var.get())
            if not 0 <= gain <= 10:
                raise ValueError("Gain must be between 0 and 10.")
            self._set_processed(data * gain, sr, f"Gain applied • ×{gain:g}")
        except Exception as exc:
            messagebox.showerror("Gain error", str(exc))

    def _reset_processed(self):
        self.processed = None
        self.processed_sr = None
        self.processing_summary.configure(text="Reset: using original audio.", fg=MUTED)
        self._render_processing()

    def _save_processed(self):
        if self.processed is None:
            messagebox.showinfo("Nothing to save", "Apply a processing operation first.")
            return
        default = PROCESSED_DIR / f"{self.audio_path.stem}_processed.wav"
        path = filedialog.asksaveasfilename(
            initialdir=str(PROCESSED_DIR), initialfile=default.name,
            defaultextension=".wav", filetypes=[("WAV audio", "*.wav")])
        if path:
            try:
                save_audio(path, self.processed, self.processed_sr)
                self._set_status(f"Saved {Path(path).name}")
                messagebox.showinfo("Saved", f"Processed audio saved to:\n{path}")
            except Exception as exc:
                messagebox.showerror("Save error", str(exc))

    def _render_processing(self):
        if not hasattr(self, "processing_plot_host"):
            return
        for w in self.processing_plot_host.winfo_children():
            w.destroy()
        if self.audio is None:
            return
        original = mono(self.audio)
        current, sr = self._active_audio()
        host = self._panel(self.processing_plot_host, "Before / after",
                           "Waveform comparison")
        host.pack(fill="both", expand=True)
        fig, axes, canvas = self._plot(host, 2, 2.0)
        axes[0].plot(np.arange(len(original)) / self.sr, original,
                     color=ACCENT, linewidth=0.65)
        axes[0].set_title("Original signal")
        axes[0].set_xlabel("Time (s)")
        axes[1].plot(np.arange(len(current)) / sr, current,
                     color=CYAN, linewidth=0.65)
        axes[1].set_title("Current processed signal" if self.processed is not None else "Current signal")
        axes[1].set_xlabel("Time (s)")
        for ax in axes:
            ax.set_ylabel("Amplitude")
        canvas.draw()

    # ------------------------------ feature extraction -----------------------
    def _page_feature_extraction(self):
        if self.audio is None:
            self._empty_page("Load an audio file first to extract audio features.")
            return
        bar = tk.Frame(self.content, bg=BG)
        bar.pack(fill="x", pady=(0, 12))
        self._button(bar, "Extract features", self._extract_features, True).pack(side="left")
        self.feature_status = tk.Label(bar, text="MFCC and Mel features are ready to calculate.",
                                       bg=BG, fg=MUTED)
        self.feature_status.pack(side="left", padx=14)
        self.feature_host = tk.Frame(self.content, bg=BG)
        self.feature_host.pack(fill="both", expand=True)
        self._feature_placeholder()

    def _feature_placeholder(self):
        for w in self.feature_host.winfo_children():
            w.destroy()
        box = self._panel(self.feature_host, "Feature extraction",
                          "MFCC uses the project's src.feature_extraction implementation when available")
        box.pack(fill="both", expand=True)
        tk.Label(box, text="Click “Extract features” to calculate and visualize the Mel spectrogram and MFCC.",
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 11)).pack(expand=True, pady=45)

    def _extract_features(self):
        try:
            data, sr = self._active_audio()
            x = mono(data)
            # STFT-based Mel features; librosa is already part of the project setup.
            import librosa
            mel = librosa.feature.melspectrogram(y=x, sr=sr, n_fft=1024,
                                                 hop_length=256, n_mels=26,
                                                 power=2.0)
            log_mel = librosa.power_to_db(mel, ref=np.max)
            mfcc = None
            source_note = "Librosa"
            try:
                from src.feature_extraction import extract_mfcc_features
                mfcc = extract_mfcc_features(x, sr)
                source_note = "Project MFCC extractor"
            except Exception:
                mfcc = librosa.feature.mfcc(S=log_mel, n_mfcc=13)
                source_note = "Librosa fallback (project extractor unavailable)"
            for w in self.feature_host.winfo_children():
                w.destroy()
            panel = self._panel(self.feature_host, "Extracted features",
                                f"Mel spectrogram: {mel.shape[0]} bands • MFCC: {mfcc.shape[0]} coefficients • {source_note}")
            panel.pack(fill="both", expand=True)
            fig = Figure(figsize=(9, 6), dpi=100, facecolor=PLOT_BG)
            ax1 = fig.add_subplot(211)
            ax2 = fig.add_subplot(212)
            for ax in (ax1, ax2):
                ax.set_facecolor(PLOT_BG)
                ax.tick_params(colors=MUTED, labelsize=8)
                for sp in ax.spines.values():
                    sp.set_color(BORDER)
            im1 = ax1.imshow(log_mel, origin="lower", aspect="auto", cmap="magma",
                             extent=[0, len(x) / sr, 0, mel.shape[0]])
            ax1.set_title("Log Mel spectrogram", color=TEXT)
            ax1.set_ylabel("Mel band", color=MUTED)
            ax1.set_xlabel("Time (s)", color=MUTED)
            fig.colorbar(im1, ax=ax1, fraction=0.025, pad=0.02)
            im2 = ax2.imshow(mfcc, origin="lower", aspect="auto", cmap="viridis")
            ax2.set_title("MFCC coefficients", color=TEXT)
            ax2.set_ylabel("Coefficient", color=MUTED)
            ax2.set_xlabel("Frame", color=MUTED)
            fig.colorbar(im2, ax=ax2, fraction=0.025, pad=0.02)
            fig.tight_layout(pad=2)
            canvas = FigureCanvasTkAgg(fig, master=panel)
            canvas.get_tk_widget().pack(fill="both", expand=True)
            canvas.draw()
            self.feature_status.configure(text="Feature extraction completed.", fg=GREEN)
        except Exception as exc:
            messagebox.showerror("Feature extraction error", str(exc))
            self.feature_status.configure(text=f"Error: {exc}", fg=RED)

    # ------------------------------- speech recognition ----------------------
    def _page_speech_recognition(self):
        if self.audio is None:
            self._empty_page("Load an audio file first to run speech recognition.")
            return
        panel = self._panel(self.content, "Whisper transcription",
                            "Uses the open-source Whisper package if installed")
        panel.pack(fill="x", pady=(0, 12))
        row = tk.Frame(panel, bg=PANEL)
        row.pack(fill="x")
        tk.Label(row, text="Model size", bg=PANEL, fg=MUTED).pack(side="left")
        self.whisper_size = tk.StringVar(value="tiny")
        ttk.Combobox(row, textvariable=self.whisper_size,
                     values=["tiny", "base", "small", "medium"], width=12,
                     state="readonly").pack(side="left", padx=10)
        self._button(row, "▶  Transcribe audio", self._start_transcription, True).pack(
            side="left", padx=10)
        self.asr_progress = ttk.Progressbar(row, mode="indeterminate", length=170)
        self.asr_progress.pack(side="left", padx=12)
        self.asr_status = tk.Label(row, text="Ready", bg=PANEL, fg=MUTED)
        self.asr_status.pack(side="left", padx=5)

        result = self._panel(self.content, "Transcript", "Recognition result")
        result.pack(fill="both", expand=True)
        self.transcript_box = tk.Text(result, height=10, bg=PANEL_2, fg=TEXT,
                                      insertbackground=TEXT, relief="flat",
                                      wrap="word", padx=12, pady=12,
                                      font=("Segoe UI", 11))
        self.transcript_box.pack(fill="both", expand=True)
        bottom = tk.Frame(result, bg=PANEL)
        bottom.pack(fill="x", pady=(10, 0))
        self._button(bottom, "Copy transcript", self._copy_transcript).pack(side="left")
        self._button(bottom, "Save transcript", self._save_transcript).pack(side="left", padx=8)

    def _start_transcription(self):
        if self.busy:
            return
        data, sr = self._active_audio()
        self.busy = True
        self.asr_progress.start(10)
        self.asr_status.configure(text="Loading model / transcribing…", fg=ORANGE)
        threading.Thread(target=self._transcription_worker,
                         args=(mono(data).copy(), sr, self.whisper_size.get()),
                         daemon=True).start()

    def _transcription_worker(self, data, sr, model_size):
        try:
            import whisper
            if self.whisper_model is None or getattr(self, "_model_size", None) != model_size:
                model = whisper.load_model(model_size, device="cpu")
                self.whisper_model = model
                self._model_size = model_size
            # Whisper expects 16 kHz mono audio.
            if sr != 16000:
                data = signal.resample_poly(data, 16000 // np.gcd(sr, 16000),
                                            sr // np.gcd(sr, 16000))
            result = self.whisper_model.transcribe(data.astype(np.float32), fp16=False)
            transcript = result.get("text", "").strip()
            self.root.after(0, lambda: self._transcription_done(transcript, None))
        except Exception as exc:
            self.root.after(0, lambda e=str(exc): self._transcription_done("", e))

    def _transcription_done(self, transcript, error):
        self.busy = False
        self.asr_progress.stop()
        if error:
            self.asr_status.configure(text="Transcription failed", fg=RED)
            messagebox.showerror("ASR error", error)
            return
        self.last_transcript = transcript
        self.transcript_box.delete("1.0", "end")
        self.transcript_box.insert("1.0", transcript)
        self.asr_status.configure(text="Completed", fg=GREEN)
        self._set_status("Speech recognition completed")

    def _copy_transcript(self):
        text = self.transcript_box.get("1.0", "end").strip()
        if text:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.asr_status.configure(text="Copied to clipboard", fg=GREEN)

    def _save_transcript(self):
        text = self.transcript_box.get("1.0", "end").strip()
        if not text:
            return
        path = filedialog.asksaveasfilename(defaultextension=".txt",
                                            filetypes=[("Text file", "*.txt")])
        if path:
            Path(path).write_text(text, encoding="utf-8")
            self._set_status(f"Transcript saved: {Path(path).name}")

    # -------------------------------- dataset ---------------------------------
    def _page_dataset(self):
        top = tk.Frame(self.content, bg=BG)
        top.pack(fill="x", pady=(0, 12))
        self._button(top, "↻ Scan dataset folder", self._scan_dataset, True).pack(side="left")
        self._button(top, "Open dataset folder", lambda: self._open_folder(DATASET_DIR)).pack(
            side="left", padx=8)
        self.dataset_count = tk.Label(top, text="", bg=BG, fg=MUTED)
        self.dataset_count.pack(side="right")
        panel = self._panel(self.content, "Dataset browser",
                            "Audio files found under dataset/ and metadata.csv when present")
        panel.pack(fill="both", expand=True)
        columns = ("file", "format", "size", "duration", "sample_rate")
        self.dataset_tree = ttk.Treeview(panel, columns=columns, show="headings")
        headings = {"file": "FILE", "format": "FORMAT", "size": "SIZE",
                    "duration": "DURATION", "sample_rate": "SAMPLE RATE"}
        widths = {"file": 360, "format": 90, "size": 100, "duration": 120, "sample_rate": 140}
        for col in columns:
            self.dataset_tree.heading(col, text=headings[col])
            self.dataset_tree.column(col, width=widths[col], anchor="w")
        self.dataset_tree.pack(fill="both", expand=True)
        self.dataset_tree.bind("<Double-1>", self._open_dataset_audio)
        self._scan_dataset()

    def _scan_dataset(self):
        if not hasattr(self, "dataset_tree"):
            return
        for item in self.dataset_tree.get_children():
            self.dataset_tree.delete(item)
        exts = {".wav", ".flac", ".ogg", ".aiff"}
        files = [p for p in DATASET_DIR.rglob("*") if p.is_file() and p.suffix.lower() in exts] if DATASET_DIR.exists() else []
        for path in sorted(files):
            try:
                info = sf.info(str(path))
                size = f"{path.stat().st_size / 1024:.1f} KB"
                self.dataset_tree.insert("", "end", values=(
                    str(path.relative_to(DATASET_DIR)), path.suffix.upper(),
                    size, f"{info.duration:.2f} s", f"{info.samplerate:,} Hz"))
            except Exception:
                self.dataset_tree.insert("", "end", values=(str(path), path.suffix, "—", "—", "—"))
        self.dataset_count.configure(text=f"{len(files)} audio file(s)")

    def _open_dataset_audio(self, _event=None):
        selected = self.dataset_tree.selection()
        if not selected:
            return
        rel = self.dataset_tree.item(selected[0], "values")[0]
        path = DATASET_DIR / rel
        try:
            self.audio, self.sr = load_audio(str(path))
            self.audio_path = path
            self.processed = None
            self.processed_sr = None
            self.sidebar_status.configure(text=f"●  {path.name}", fg=GREEN)
            self._set_status(f"Loaded dataset audio: {path.name}")
            self._show_page("Audio Analysis")
        except Exception as exc:
            messagebox.showerror("Dataset audio error", str(exc))

    # -------------------------------- evaluation ------------------------------
    def _page_evaluation(self):
        panel = self._panel(self.content, "Word Error Rate (WER)",
                            "Compare a reference transcript with a hypothesis transcript")
        panel.pack(fill="both", expand=True)
        tk.Label(panel, text="Reference transcript", bg=PANEL, fg=MUTED).pack(anchor="w")
        self.reference_text = tk.Text(panel, height=5, bg=PANEL_2, fg=TEXT,
                                       insertbackground=TEXT, relief="flat",
                                       wrap="word", padx=10, pady=9)
        self.reference_text.pack(fill="x", pady=(5, 14))
        tk.Label(panel, text="Hypothesis / recognized transcript", bg=PANEL,
                 fg=MUTED).pack(anchor="w")
        self.hypothesis_text = tk.Text(panel, height=5, bg=PANEL_2, fg=TEXT,
                                       insertbackground=TEXT, relief="flat",
                                       wrap="word", padx=10, pady=9)
        self.hypothesis_text.pack(fill="x", pady=(5, 14))
        if self.last_transcript:
            self.hypothesis_text.insert("1.0", self.last_transcript)
        actions = tk.Frame(panel, bg=PANEL)
        actions.pack(fill="x")
        self._button(actions, "Use latest ASR transcript", self._insert_latest_transcript).pack(side="left")
        self._button(actions, "Calculate WER", self._calculate_wer, True).pack(side="left", padx=8)
        self.wer_result = tk.Label(panel, text="WER  —", bg=PANEL, fg=ACCENT,
                                   font=("Segoe UI Semibold", 24))
        self.wer_result.pack(anchor="w", pady=(22, 4))
        self.wer_detail = tk.Label(panel, text="Enter both transcripts to calculate the error rate.",
                                   bg=PANEL, fg=MUTED)
        self.wer_detail.pack(anchor="w")

    def _insert_latest_transcript(self):
        self.hypothesis_text.delete("1.0", "end")
        self.hypothesis_text.insert("1.0", self.last_transcript)

    def _calculate_wer(self):
        ref = self.reference_text.get("1.0", "end").strip()
        hyp = self.hypothesis_text.get("1.0", "end").strip()
        if not ref or not hyp:
            messagebox.showwarning("Missing text", "Enter both reference and hypothesis transcripts.")
            return
        wer = calculate_wer(ref, hyp)
        self.wer_result.configure(text=f"WER  {wer * 100:.2f}%",
                                   fg=GREEN if wer < 0.2 else ORANGE if wer < 0.5 else RED)
        self.wer_detail.configure(
            text=f"Reference words: {len(ref.split())}   •   Hypothesis words: {len(hyp.split())}   •   Lower is better."
        )
        self._set_status("WER calculated")

    # -------------------------------- general ---------------------------------
    def _empty_page(self, message):
        panel = self._panel(self.content, "No audio loaded", message)
        panel.pack(fill="both", expand=True)
        self._button(panel, "＋  Choose audio file", self._load_dialog, True).pack(
            anchor="center", pady=35)

    def _open_folder(self, path):
        path.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(path))
        except Exception as exc:
            messagebox.showerror("Folder error", str(exc))


def main():
    for folder in (ORIGINAL_DIR, PROCESSED_DIR, DATASET_DIR, OUTPUT_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    root = tk.Tk()
    app = AudioLabApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
