"""Local multilingual captions. Python 3.10+, faster-whisper 1.2.1.
Use Start for live speech, or Test WAV for a saved 16 kHz mono recording.
No audio or transcript is saved by this app. First use may download model weights.
"""
from pathlib import Path
import gc
import threading
import queue
import time
import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext
import numpy as np
from scipy.signal import resample_poly
from collections import deque

RATE = 16000
GATE = 0.001
events = queue.SimpleQueue()
halt = threading.Event()
model = None
loaded = None

def send(tag, text):
    events.put((tag, text))

class Phrases:
    """50 ms blocks. Hold short phrases longer, prefer a pause near the cap."""
    def __init__(self):
        self.before = deque(maxlen=5)
        self.frames = []
        self.active = self.quiet = 0
        self.last = 0

    def push(self, x, rms, now):
        on = rms >= GATE
        if not self.frames:
            if not on:
                self.before.append(x)
                return
            self.frames.extend(self.before)
            self.before.clear()
        self.frames.append(x)
        if on:
            self.active += 1
            self.quiet = 0
            self.last = now
        else:
            self.quiet += 1
        n = len(self.frames)
        wait = 4 if n >= 200 else (28 if self.active < 50 else 16)
        if self.quiet >= wait or n >= 280:
            return self.flush()

    def flush(self):
        result = None
        if self.active >= 4:
            end = len(self.frames) - max(0, self.quiet - 5)
            result = (np.concatenate(self.frames[:end]), self.last)
        self.frames = []
        self.active = self.quiet = 0
        return result

def capture(jobs, done):
    try:
        import sounddevice as sd
        mic = sd.query_devices(kind="input")
        sr = int(mic["default_samplerate"])
        block = round(sr / 20)
        phrases = Phrases()
        with sd.InputStream(channels=1, samplerate=sr, blocksize=block, dtype="float32") as stream:
            send("state", "Listening  •  " + mic["name"])
            while not halt.is_set():
                samples, overflow = stream.read(block)
                if overflow:
                    send("line", "[Microphone overflow. Some audio may be missing.]")
                x = samples[:, 0].copy()
                rms = float(np.sqrt(np.mean(x*x)))
                send("level", rms)
                item = phrases.push(x, rms, time.monotonic())
                if item:
                    jobs.put_nowait((*item, sr))
        item = phrases.flush()
        if item:
            jobs.put_nowait((*item, sr))
    except queue.Full:
        send("line", "[Queue full. Capture stopped and the last phrase was omitted.]")
    except Exception as exc:
        send("line", f"[Microphone error: {exc}]")
    finally:
        send("level", 0)
        send("state", "Microphone off  •  finishing queued audio")
        done.set()

def decode(audio, history, live):
    from faster_whisper.vad import get_speech_timestamps, VadOptions
    if live:
        spans = get_speech_timestamps(audio, VadOptions(
            threshold=0.45, min_speech_duration_ms=180,
            min_silence_duration_ms=700, speech_pad_ms=250))
        if not spans:
            return "[No speech confirmed by Silero.]", ""
        # Trim edges only. Preserve the timing of pauses inside a phrase.
        audio = audio[spans[0]["start"]:spans[-1]["end"]]
    parts, info = model.transcribe(audio, task="transcribe", language=None,
        temperature=0.0, beam_size=1, vad_filter=False, condition_on_previous_text=False)
    parts = list(parts)
    text = "".join(s.text for s in parts).strip()
    lang, p = info.language, info.language_probability
    flags = []
    if p < .65:
        flags.append("uncertain language")
    if len(history) >= 2 and history[-1] == history[-2] != lang:
        flags.append("language change")
    if p >= .65:
        history.append(lang)
    if any(s.avg_logprob < -1.0 or s.compression_ratio > 2.4 for s in parts):
        flags.append("check text")
    label = "  ·  ".join([f"{lang} {p:.0%}"] + flags)
    return text or "[No text decoded.]", label

def run(name, filename):
    global model, loaded
    done = threading.Event()
    jobs = queue.Queue(maxsize=5)
    reader = None
    history = deque(maxlen=3)
    try:
        from faster_whisper import WhisperModel
        if model is None or loaded != name:
            model = None
            gc.collect()
            model = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=4, num_workers=1)
            loaded = name
        if halt.is_set():
            return
        if filename:
            import soundfile as sf
            send("state", "Testing the entire WAV  •  microphone off")
            audio, sr = sf.read(filename, dtype="float32")
            if sr != RATE or audio.ndim != 1 or not 0 < len(audio) <= RATE*30:
                raise ValueError("Choose a mono 16 kHz WAV up to 30 seconds long.")
            jobs.put((audio, None, sr))
            done.set()
        else:
            reader = threading.Thread(target=capture, args=(jobs,done), daemon=True)
            reader.start()
        while not done.is_set() or not jobs.empty():
            try:
                audio, last, sr = jobs.get(timeout=.15)
            except queue.Empty:
                continue
            started = time.monotonic()
            if sr != RATE:
                audio = resample_poly(audio, RATE, sr).astype("float32")
            send("stats", f"Processing {len(audio)/RATE:.1f} s of audio…")
            text, label = decode(audio, history, last is not None)
            end = time.monotonic()
            elapsed = end-started
            stats = f"{elapsed:.1f}s processing  ·  RTF {elapsed*RATE/len(audio):.2f}"
            if last is not None:
                stats += f"  ·  Delay {end-last:.1f}s  ·  Waiting {jobs.qsize()}"
            send("stats", stats if label else "Waiting for speech")
            if label:
                send("tag", f"{name}  ·  {label}  ·  {stats}")
            send("line", text)
    except Exception as exc:
        send("line", f"[Error: {exc}]")
    finally:
        halt.set()
        if reader and reader.is_alive():
            reader.join()
        send("done", "Microphone off")

def main():
    root = tk.Tk()
    root.title("Live captions • 06")
    root.geometry("880x600")
    root.minsize(700,420)
    root.configure(bg="#eff5f7")
    def label(text, size=11, color="#254359"):
        w=tk.Label(root,text=text,font=("Segoe UI",size),bg="#eff5f7",fg=color)
        w.pack(anchor="w",padx=22,pady=4)
        return w
    label("Live captions",21)
    state=label("Microphone off",12,"#00685e")
    meter=ttk.Progressbar(root,maximum=60)
    meter.pack(fill="x",padx=24,pady=3)
    level=label("Input level   •   idle")
    stats=label("Percentages show language confidence. Check flagged captions by ear.",10)
    controls=ttk.Frame(root,padding=9)
    controls.pack(side="bottom",fill="x",padx=20,pady=12)
    box=scrolledtext.ScrolledText(root,wrap="word",font=("Segoe UI",15),
        padx=16,pady=10,borderwidth=0,fg="#152f45",state="disabled")
    box.pack(fill="both",expand=True,padx=20,pady=5)
    box.tag_config("tag",foreground="#00685e",font=("Segoe UI",10),spacing1=9)
    def append(msg,tag):
        box.configure(state="normal")
        box.insert("end",msg+"\n",tag)
        box.see("end")
        box.configure(state="disabled")
    def clear():
        box.configure(state="normal")
        box.delete("1.0","end")
        box.configure(state="disabled")
    def begin(path=None):
        halt.clear()
        name=choice.get()
        for b in (start, test, choice):
            b.configure(state="disabled")
        stop.configure(state="normal" if not path else "disabled")
        state.configure(text="Preparing model… wait for Listening before speaking")
        stats.configure(text="First use may download model weights.")
        append(("WAV  •  "+Path(path).name if path else "Live microphone")+"  •  "+name,"tag")
        threading.Thread(target=run,args=(name,path),daemon=True).start()
    def pick():
        folder=Path(__file__).resolve().parent/"ASR_Recordings"
        path=filedialog.askopenfilename(initialdir=str(folder if folder.exists() else folder.parent),
            filetypes=[("WAV audio","*.wav")])
        if path:
            begin(path)
    def finish():
        halt.set()
        stop.configure(state="disabled")
        state.configure(text="Stopping… finishing pending captions")
    def button(title, fn):
        b=ttk.Button(controls,text=title,command=fn)
        b.pack(side="left",padx=4)
        return b
    start=button("Start",begin)
    stop=button("Stop",finish)
    stop.configure(state="disabled")
    test=button("Test WAV",pick)
    button("Clear",clear)
    ttk.Label(controls,text="CPU INT8").pack(side="left",padx=8)
    choice=ttk.Combobox(controls,values=["base","tiny"],state="readonly",width=7)
    choice.set("base")
    choice.pack(side="left")
    def refresh():
        while not events.empty():
            kind,msg=events.get()
            if kind in ("tag","line"):
                append(msg,kind)
            elif kind=="level":
                db=20*np.log10(max(msg,1e-7))
                meter["value"]=max(0,min(60,db+70))
                level.configure(text=f"Input {db:.0f} dBFS  •  "+("above threshold" if msg>=GATE else "quiet"))
            elif kind=="done":
                for b in (start,test):
                    b.configure(state="normal")
                stop.configure(state="disabled")
                choice.configure(state="readonly")
                state.configure(text=msg)
                level.configure(text="Input level   •   idle")
                meter["value"]=0
            elif kind=="stats":
                stats.configure(text=msg)
            else:
                state.configure(text=msg)
        root.after(80,refresh)
    root.protocol("WM_DELETE_WINDOW",lambda:(halt.set(),root.destroy()))
    refresh()
    root.mainloop()

if __name__=="__main__":
    main()
