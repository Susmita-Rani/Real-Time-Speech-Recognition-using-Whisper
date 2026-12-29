"""Local microphone captions. Run with the project's Python environment."""
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, scrolledtext
from collections import deque
import numpy as np
from scipy.signal import resample_poly

MODEL = "tiny"  # Change to "base" for a separate comparison.
THRESHOLD = 0.001  # Increase if room noise keeps triggering captions.
MAX_SECONDS = 8
events = queue.SimpleQueue()
stop = threading.Event()
model = None


class Segmenter:
    """50 ms mono frames. Retain 200 ms of context and end on 600 ms of quiet."""
    def __init__(self):
        self.history = deque(maxlen=4)
        self.frames = []
        self.quiet = self.active = 0
        self.last_voice = 0

    def push(self, data, now):
        voiced = np.mean(data * data) >= THRESHOLD ** 2
        if not self.frames:
            if not voiced:
                self.history.append(data)
                return
            self.frames.extend(self.history)
            self.history.clear()
        self.frames.append(data)
        if voiced:
            self.last_voice = now
            self.active += 1
            self.quiet = 0
        else:
            self.quiet += 1
        if self.quiet >= 12 or len(self.frames) >= MAX_SECONDS * 20:
            return self.flush()

    def flush(self):
        chunk = None
        if self.active >= 4:
            end = len(self.frames) - max(0, self.quiet - 4)
            chunk = np.concatenate(self.frames[:end]), self.last_voice
        self.frames = []
        self.active = self.quiet = 0
        return chunk


def capture(jobs, finished):
    vad = Segmenter()
    try:
        import sounddevice as sd
        mic = sd.query_devices(kind="input")
        sr = int(mic["default_samplerate"])
        block = round(sr * 0.05)
        with sd.InputStream(samplerate=sr, channels=1, dtype="float32",
                            blocksize=block) as stream:
            events.put(("state", "Listening  •  " + mic["name"]))
            while not stop.is_set():
                samples, overflow = stream.read(block)
                if overflow:
                    events.put(("line", "[Microphone overflow • some audio may be missing]"))
                item = vad.push(samples[:, 0].copy(), time.monotonic())
                if item is not None:
                    jobs.put_nowait((*item, sr))
        item = vad.flush()
        if item is not None:
            jobs.put_nowait((*item, sr))
    except queue.Full:
        events.put(("line", "[Backlog full • capture stopped. The last segment was omitted.]"))
    except Exception as exc:
        events.put(("line", f"[Microphone error: {exc}]"))
    finally:
        events.put(("state", "Microphone off  •  finishing queued speech"))
        finished.set()


def run():
    global model
    jobs = queue.Queue(maxsize=6)
    finished = threading.Event()
    reader = None
    try:
        import sounddevice
        from faster_whisper import WhisperModel
        if model is None:
            model = WhisperModel(MODEL, device="cpu", compute_type="int8",
                                 cpu_threads=4, num_workers=1)
        if stop.is_set():
            return
        reader = threading.Thread(target=capture, args=(jobs, finished), daemon=True)
        reader.start()
        while not finished.is_set() or not jobs.empty():
            try:
                samples, last_voice, sr = jobs.get(timeout=0.15)
            except queue.Empty:
                continue
            start = time.monotonic()
            audio = resample_poly(samples, 16000, sr).astype(np.float32)
            parts, info = model.transcribe(audio, language=None, task="transcribe",
                beam_size=1, temperature=0.0, condition_on_previous_text=False,
                vad_filter=False)
            text = "".join(p.text for p in parts).strip()
            end = time.monotonic()
            if text:
                events.put(("line", text))
            events.put(("metrics", f"{info.language}   •   Delay {end-last_voice:.1f}s"
                        f"   •   RTF {(end-start)*sr/len(samples):.2f}   •   Waiting {jobs.qsize()}"))
    except Exception as exc:
        events.put(("line", f"[Error: {exc}]"))
    finally:
        stop.set()
        if reader is not None and reader.is_alive():
            reader.join()
        events.put(("done", "Microphone off"))


def main():
    root = tk.Tk()
    root.title("Live captions")
    root.geometry("780x520")
    root.minsize(520, 330)
    root.configure(bg="#f1f5f9")
    def label(text, size, color):
        widget = tk.Label(root, text=text, font=("Segoe UI", size), bg="#f1f5f9", fg=color)
        widget.pack(anchor="w", padx=20, pady=4)
        return widget
    label("Live captions", 20, "#102940")
    state = label("Microphone off", 11, "#006c62")
    metrics = label("Automatic language detection  •  " + MODEL + " INT8", 10, "#435268")
    controls = ttk.Frame(root)
    controls.pack(side="bottom", fill="x", padx=20, pady=15)
    box = scrolledtext.ScrolledText(root, wrap="word", font=("Segoe UI", 15),
            padx=15, pady=12, borderwidth=0, fg="#132b43", state="disabled")
    box.pack(fill="both", expand=True, padx=20, pady=6)

    def begin():
        stop.clear()
        start_btn.configure(state="disabled")
        stop_btn.configure(state="normal")
        state.configure(text="Preparing model… first launch may download files")
        metrics.configure(text=MODEL + " INT8  •  Wait for Listening before speaking")
        threading.Thread(target=run, daemon=True).start()

    def finish():
        stop.set()
        stop_btn.configure(state="disabled")
        state.configure(text="Stopping… please wait for pending captions")

    def refresh():
        while not events.empty():
            kind, msg = events.get()
            if kind == "line":
                box.configure(state="normal")
                box.insert("end", msg + "\n")
                box.see("end")
                box.configure(state="disabled")
            elif kind == "metrics":
                metrics.configure(text=msg)
            elif kind == "done":
                start_btn.configure(state="normal")
                stop_btn.configure(state="disabled")
                state.configure(text=msg)
            else:
                state.configure(text=msg)
        root.after(80, refresh)

    start_btn = ttk.Button(controls, text="Start", command=begin)
    start_btn.pack(side="left", padx=4)
    stop_btn = ttk.Button(controls, text="Stop", command=finish, state="disabled")
    stop_btn.pack(side="left", padx=4)
    ttk.Label(controls, text="Audio stays in memory").pack(side="right", padx=6)
    root.protocol("WM_DELETE_WINDOW", lambda: (stop.set(), root.destroy()))
    refresh()
    root.mainloop()


if __name__ == "__main__":
    main()
