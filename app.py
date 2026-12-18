import asyncio
import collections
import html
import json
import queue
import re
import socket
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import sounddevice as sd
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

# =====================================================================
# 1. KONFIGURASI STREAMING RINGAN & RESPONSIF (LOW LATENCY)
# =====================================================================
SAMPLE_RATE = 16000
FRAME_SAMPLES = 512               # 512 sampel @ 16kHz = 32 ms per blok suara
FRAME_DURATION_S = FRAME_SAMPLES / SAMPLE_RATE

PRE_ROLL_FRAMES = 10              # Simpan ~320 ms audio sebelum mulai bicara agar awal kata utuh
PARTIAL_INTERVAL_S = 0.50         # Update teks sementara setiap 0.50 detik selagi narasumber bicara
MIN_PARTIAL_AUDIO_S = 0.45        # Durasi minimal suara untuk memunculkan teks partial pertama
SILENCE_FINALIZE_S = 0.60         # Jeda napas 0.60 detik untuk mengunci kalimat menjadi kutipan Final
MAX_SEGMENT_S = 10.0              # Potong segmen tiap 10 detik agar inferensi selalu instan
MIN_FINAL_AUDIO_S = 0.40          # Abaikan suara klik kamera atau batuk singkat

# Prompt bilingual khusus untuk mengarahkan decoder mengenali code-switching ID + EN
DEFAULT_BILINGUAL_PROMPT = (
    "Wawancara pers wartawan seusai sidang dalam Bahasa Indonesia dan English: "
    "Kami menghormati due process of law dalam perkara dakwaan gratifikasi, suap, "
    "dan money laundering ini. Tidak ada obstruction of justice, abuse of power, "
    "maupun conflict of interest. Tim kuasa hukum menyiapkan eksepsi, pleidoi, "
    "judicial review, serta official statement terkait freezing asset dan strong evidence."
)

HALLUCINATION_PHRASES = {
    "terima kasih",
    "terima kasih.",
    "terima kasih telah menonton",
    "terima kasih sudah menonton",
    "thank you",
    "thank you.",
    "thanks for watching",
    "thank you for watching",
    "subtitles by",
    "amara.org",
}


def get_local_ip() -> str:
    """Mengambil IP lokal MacBook agar tampilan bisa dibuka dari layar HP wartawan."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip


def list_microphones(refresh_hardware: bool = False) -> List[Dict[str, object]]:
    devices = []
    try:
        if refresh_hardware:
            try:
                sd._terminate()
                sd._initialize()
            except Exception:
                pass
        default_in = None
        try:
            default_in = sd.default.device[0]
        except Exception:
            pass
        for idx, dev in enumerate(sd.query_devices()):
            if dev.get("max_input_channels", 0) > 0:
                devices.append(
                    {
                        "index": idx,
                        "name": dev.get("name", f"Mic {idx}"),
                        "is_default": bool(idx == default_in),
                    }
                )
    except Exception as exc:
        print(f"[Audio] Gagal membaca daftar mikrofon: {exc}")
    return devices


# =====================================================================
# 2. PENYOROT ISTILAH ID-EN, PASAL, NOMINAL RUPIAH/USD & HUKUMAN
# =====================================================================
class BilingualLegalHighlighter:
    def __init__(self, glossary_path: str = "bilingual_legal_glossary.json"):
        self.term_to_category: Dict[str, str] = {}
        path = Path(glossary_path)
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            for category, terms in data.items():
                for term in terms:
                    clean = term.strip().lower()
                    if clean:
                        self.term_to_category[clean] = category

        # Deteksi angka krusial dalam Bahasa Indonesia maupun Inggris
        fact_patterns = [
            r"pasal\s+\d+(?:\s+ayat\s*\(?\d+\)?)?",
            r"article\s+\d+",
            r"(?:rp\.?\s*)?\d+(?:[.,]\d+)?\s*(?:ribu|juta|miliar|milyar|triliun)(?:\s+rupiah)?",
            r"(?:usd\s*|\$\s*)?\d+(?:[.,]\d+)?\s*(?:million|billion|thousand)(?:\s+dollars?)?",
            r"\d+\s+(?:tahun|bulan)\s+(?:penjara|kurungan|tahanan)",
            r"\d+\s+(?:years?|months?)\s+(?:in\s+prison|imprisonment|jail)",
        ]
        fact_group = r"(?P<fact>(?<![A-Za-z0-9_])(?:" + "|".join(fact_patterns) + r")(?![A-Za-z0-9_]))"

        sorted_terms = sorted(self.term_to_category.keys(), key=len, reverse=True)
        if sorted_terms:
            escaped = [re.escape(t) for t in sorted_terms]
            term_group = r"(?P<term>(?<![A-Za-z0-9_])(?:" + "|".join(escaped) + r")(?![A-Za-z0-9_]))"
            combined = f"{fact_group}|{term_group}"
        else:
            combined = fact_group

        self.regex = re.compile(combined, re.IGNORECASE)

    def process(self, text: str) -> Tuple[str, List[Dict[str, str]]]:
        if not text:
            return "", []

        parts: List[str] = []
        detected: List[Dict[str, str]] = []
        last_idx = 0

        for match in self.regex.finditer(text):
            start, end = match.span()
            raw = match.group(0)
            canonical = re.sub(r"\s+", " ", raw.strip().lower())

            parts.append(html.escape(text[last_idx:start]))

            if match.group("fact"):
                category = "Pasal / Angka Fakta"
                css_class = "kw-fact"
                tag_type = "fact"
            else:
                category = self.term_to_category.get(canonical, "Istilah Hukum")
                is_en = "(EN)" in category
                css_class = "kw-en" if is_en else "kw-id"
                tag_type = "en" if is_en else "id"

            parts.append(
                f'<mark class="kw {css_class}" data-term="{html.escape(canonical)}" '
                f'data-kind="{tag_type}" title="{html.escape(category)}">{html.escape(raw)}</mark>'
            )
            detected.append({"term": canonical, "category": category, "kind": tag_type})
            last_idx = end

        parts.append(html.escape(text[last_idx:]))
        return "".join(parts), detected


# =====================================================================
# 3. VOICE ACTIVITY DETECTION (SILERO NEURAL VAD)
# =====================================================================
class LocalVAD:
    def __init__(self, threshold: float = 0.45):
        self.threshold = threshold
        self.use_silero = False
        self.model = None
        self.torch = None

        try:
            import torch
            from silero_vad import load_silero_vad

            torch.set_num_threads(1)
            self.torch = torch
            self.model = load_silero_vad()
            self.use_silero = True
            print("[VAD] Silero Neural VAD aktif (16 kHz, 32 ms frame).")
        except Exception as exc:
            print(f"[VAD] Menggunakan fallback RMS Energy VAD ({exc}).")

    def reset(self):
        if self.use_silero and self.model is not None:
            self.model.reset_states()

    def is_speech(self, frame_np: np.ndarray) -> Tuple[bool, float]:
        rms = float(np.sqrt(np.mean(np.square(frame_np)) + 1e-12))
        if self.use_silero and self.model is not None and len(frame_np) == FRAME_SAMPLES:
            with self.torch.no_grad():
                tensor = self.torch.from_numpy(frame_np)
                prob = float(self.model(tensor, SAMPLE_RATE).item())
            return (prob >= self.threshold and rms > 0.003), rms
        return (rms >= 0.012), rms


# =====================================================================
# 4. MESIN LOCAL ASR RINGAN (MLX APPLE SILICON M5 + CPU FALLBACK)
# =====================================================================
class LightweightASREngine:
    def __init__(self):
        self.lock = threading.Lock()
        self.backend = "mlx"
        self.mlx_repo = "mlx-community/whisper-small-mlx"
        self.fw_model_size = "base"
        self.language: Optional[str] = "id"
        self.use_bilingual_prompt: bool = True

        self._mlx_whisper = None
        self._fw_model = None
        self._init_backend()

    def _init_backend(self):
        try:
            import mlx_whisper

            self._mlx_whisper = mlx_whisper
            self.backend = "mlx"
            print(f"[ASR] GPU Apple Silicon (MLX) aktif. Model ringan: {self.mlx_repo}")
        except ImportError:
            print("[ASR] mlx-whisper tidak ditemukan, beralih ke faster-whisper CPU int8.")
            self._load_faster_whisper(self.fw_model_size)
            self.backend = "faster-whisper"

    def _load_faster_whisper(self, model_size: str):
        from faster_whisper import WhisperModel

        self._fw_model = WhisperModel(model_size, device="cpu", compute_type="int8", cpu_threads=6)
        self.fw_model_size = model_size

    @property
    def active_model_label(self) -> str:
        return self.mlx_repo if self.backend == "mlx" else f"faster-whisper/{self.fw_model_size}-int8"

    def configure(self, backend: str, model_name: str, language_mode: str, use_prompt: bool):
        with self.lock:
            self.language = None if language_mode == "auto" else language_mode
            self.use_bilingual_prompt = use_prompt

            if backend == "mlx":
                import mlx_whisper

                self._mlx_whisper = mlx_whisper
                self.backend = "mlx"
                self.mlx_repo = model_name
            else:
                if self._fw_model is None or self.fw_model_size != model_name:
                    self._load_faster_whisper(model_name)
                self.backend = "faster-whisper"

            self._warmup_locked()

    def warmup(self):
        with self.lock:
            self._warmup_locked()

    def _warmup_locked(self):
        dummy = np.zeros(SAMPLE_RATE, dtype=np.float32)
        t0 = time.perf_counter()
        if self.backend == "mlx" and self._mlx_whisper is not None:
            kwargs = {
                "path_or_hf_repo": self.mlx_repo,
                "condition_on_previous_text": False,
                "temperature": 0.0,
                "fp16": True,
            }
            if self.language:
                kwargs["language"] = self.language
            self._mlx_whisper.transcribe(dummy, **kwargs)
        elif self._fw_model is not None:
            segs, _ = self._fw_model.transcribe(dummy, language=self.language, beam_size=1)
            list(segs)
        ms = (time.perf_counter() - t0) * 1000
        print(f"[ASR] Model siap dipakai ({self.active_model_label}) — Warm-up {ms:.0f} ms.")

    def transcribe(self, audio_np: np.ndarray) -> Tuple[str, float, float, float]:
        audio_duration_s = max(len(audio_np) / SAMPLE_RATE, 1e-3)
        prompt = DEFAULT_BILINGUAL_PROMPT if self.use_bilingual_prompt else None

        with self.lock:
            t_start = time.perf_counter()

            if self.backend == "mlx" and self._mlx_whisper is not None:
                kwargs = {
                    "path_or_hf_repo": self.mlx_repo,
                    "initial_prompt": prompt,
                    "condition_on_previous_text": False,
                    "temperature": 0.0,
                    "no_speech_threshold": 0.6,
                    "word_timestamps": False,
                    "fp16": True,
                }
                if self.language:
                    kwargs["language"] = self.language

                result = self._mlx_whisper.transcribe(audio_np, **kwargs)
                text = (result.get("text") or "").strip()
                segments = result.get("segments") or []
                no_speech_prob = (
                    float(np.mean([s.get("no_speech_prob", 0.0) for s in segments]))
                    if segments
                    else 0.0
                )
            else:
                segments_gen, _ = self._fw_model.transcribe(
                    audio_np,
                    language=self.language,
                    initial_prompt=prompt,
                    beam_size=1,
                    condition_on_previous_text=False,
                    temperature=0.0,
                    vad_filter=False,
                )
                seg_list = list(segments_gen)
                text = " ".join(s.text.strip() for s in seg_list).strip()
                no_speech_prob = (
                    float(np.mean([s.no_speech_prob for s in seg_list])) if seg_list else 0.0
                )

            proc_time_s = time.perf_counter() - t_start

        latency_ms = proc_time_s * 1000.0
        rtf = proc_time_s / audio_duration_s
        return text, no_speech_prob, latency_ms, rtf


# =====================================================================
# 5. WORKER AUDIO STREAMING REAL-TIME & WEBSOCKET
# =====================================================================
class ConnectionManager:
    def __init__(self):
        self.clients: List[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.clients.append(ws)

    def disconnect(self, ws: WebSocket):
        if ws in self.clients:
            self.clients.remove(ws)

    async def broadcast(self, payload: dict):
        stale = []
        for ws in list(self.clients):
            try:
                await ws.send_json(payload)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.disconnect(ws)


class DoorstopBilingualStreamer:
    def __init__(
        self,
        asr: LightweightASREngine,
        vad: LocalVAD,
        highlighter: BilingualLegalHighlighter,
        ws_manager: ConnectionManager,
    ):
        self.asr = asr
        self.vad = vad
        self.highlighter = highlighter
        self.ws_manager = ws_manager

        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.audio_queue: "queue.Queue[Tuple[np.ndarray, float]]" = queue.Queue()
        self.stream: Optional[sd.InputStream] = None
        self.device_index: Optional[int] = None
        self.running = False
        self.worker_thread: Optional[threading.Thread] = None

        self.quotes: List[dict] = []
        self.latencies_ms: List[float] = []
        self.quote_counter = 0

    def _emit(self, payload: dict):
        if self.loop and self.loop.is_running():
            asyncio.run_coroutine_threadsafe(self.ws_manager.broadcast(payload), self.loop)

    def _audio_callback(self, indata, frames, time_info, status):
      if self.running:
          audio_frame = indata[:, 0].copy()
          captured_at = time.perf_counter()

          self.audio_queue.put_nowait((audio_frame, captured_at))

    def set_microphone(self, device_index: Optional[int]):
        was_running = self.running
        if was_running:
            self.stop()
        self.device_index = device_index
        if was_running:
            self.start()

    def start(self):
        if self.running:
            return
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break

        self.vad.reset()
        self.running = True
        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            device=self.device_index,
            channels=1,
            dtype="float32",
            blocksize=FRAME_SAMPLES,
            callback=self._audio_callback,
        )
        self.stream.start()
        self.worker_thread = threading.Thread(target=self._streaming_loop, daemon=True)
        self.worker_thread.start()
        self._emit({"type": "status", "state": "Listening", "model": self.asr.active_model_label})

    def stop(self):
        if not self.running:
            return
        self.running = False
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=2.0)
        self._emit({"type": "status", "state": "Stopped", "model": self.asr.active_model_label})

    def _is_valid_speech(self, text: str, no_speech_prob: float, mean_rms: float) -> bool:
        if not text:
            return False
        lowered = text.strip().lower()
        if no_speech_prob > 0.68 or mean_rms < 0.0035:
            return False
        if lowered in HALLUCINATION_PHRASES:
            return False
        if "Wawancara pers wartawan seusai sidang" in text:
            return False
        return True

    def _streaming_loop(self):
      pre_roll = collections.deque(maxlen=PRE_ROLL_FRAMES)
      active_frames: List[np.ndarray] = []
      active_timestamps: List[float] = []

      is_speaking = False
      silence_frames = 0
      last_partial_ts = 0.0
      last_level_ts = 0.0
      last_partial_text = ""

      silence_limit = int(SILENCE_FINALIZE_S / FRAME_DURATION_S)
      max_segment_limit = int(MAX_SEGMENT_S / FRAME_DURATION_S)

      while self.running:
          try:
              first_frame = self.audio_queue.get(timeout=0.1)
          except queue.Empty:
              continue

          batch = [first_frame]

          while not self.audio_queue.empty():
              try:
                  batch.append(self.audio_queue.get_nowait())
              except queue.Empty:
                  break

          latest_rms = 0.0
          should_finalize = False

          for frame, captured_at in batch:
              speech_detected, rms = self.vad.is_speech(frame)
              latest_rms = max(latest_rms, rms)

              if not is_speaking:
                  pre_roll.append((frame, captured_at))

                  if speech_detected:
                      is_speaking = True
                      silence_frames = 0

                      active_frames = [item[0] for item in pre_roll]
                      active_timestamps = [item[1] for item in pre_roll]

                      pre_roll.clear()
                      last_partial_ts = time.perf_counter()
                      last_partial_text = ""

                      self._emit({
                          "type": "status",
                          "state": "Transcribing",
                          "model": self.asr.active_model_label,
                      })

              else:
                  active_frames.append(frame)
                  active_timestamps.append(captured_at)

                  if speech_detected:
                      silence_frames = 0
                  else:
                      silence_frames += 1

                  if (
                      silence_frames >= silence_limit
                      or len(active_frames) >= max_segment_limit
                  ):
                      should_finalize = True
                      break

          now = time.perf_counter()

          if now - last_level_ts >= 0.09:
              self._emit({
                  "type": "level",
                  "rms": round(min(latest_rms * 8.5, 1.0), 3)
              })
              last_level_ts = now

          # A. FINALISASI KUTIPAN
          if is_speaking and should_finalize:
              trim = max(0, silence_frames - 5)

              if trim and trim < len(active_frames):
                  usable = active_frames[:-trim]
                  usable_timestamps = active_timestamps[:-trim]
              else:
                  usable = active_frames
                  usable_timestamps = active_timestamps

              audio_np = np.concatenate(usable).astype(
                  np.float32, copy=False
              )

              duration_s = len(audio_np) / SAMPLE_RATE
              mean_rms = float(
                  np.sqrt(np.mean(np.square(audio_np)) + 1e-12)
              )

              if duration_s >= MIN_FINAL_AUDIO_S:
                  text, no_speech_prob, latency_ms, rtf = (
                      self.asr.transcribe(audio_np)
                  )

                  if self._is_valid_speech(
                      text, no_speech_prob, mean_rms
                  ):
                      self._record_final_quote(
                          text, duration_s, latency_ms, rtf
                      )
                  else:
                      self._emit({"type": "clear_partial"})
              else:
                  self._emit({"type": "clear_partial"})

              active_frames = []
              active_timestamps = []
              is_speaking = False
              silence_frames = 0
              last_partial_text = ""

              self._emit({
                  "type": "status",
                  "state": "Listening",
                  "model": self.asr.active_model_label,
              })
              continue

          # B. PARTIAL TRANSCRIPTION
          if (
              is_speaking
              and now - last_partial_ts >= PARTIAL_INTERVAL_S
          ):
              current_duration_s = (
                  len(active_frames) * FRAME_DURATION_S
              )

              if current_duration_s >= MIN_PARTIAL_AUDIO_S:
                  audio_np = np.concatenate(active_frames).astype(
                      np.float32, copy=False
                  )

                  mean_rms = float(
                      np.sqrt(np.mean(np.square(audio_np)) + 1e-12)
                  )

                  text, no_speech_prob, latency_ms, rtf = (
                      self.asr.transcribe(audio_np)
                  )

                  processing_delay_ms = (
                      time.perf_counter() - active_timestamps[-1]
                  ) * 1000.0

                  if (
                      self._is_valid_speech(
                          text, no_speech_prob, mean_rms
                      )
                      and text != last_partial_text
                  ):
                      last_partial_text = text

                      self._emit({
                          "type": "partial",
                          "text": text,
                          "latency_ms": round(latency_ms, 1),
                          "processing_delay_ms": round(
                              processing_delay_ms, 1
                          ),
                          "rtf": round(rtf, 3),
                      })

              last_partial_ts = time.perf_counter()

      # C. PROSES SISA AUDIO SAAT STOP
      if (
          active_frames
          and len(active_frames) * FRAME_DURATION_S >= MIN_FINAL_AUDIO_S
      ):
          audio_np = np.concatenate(active_frames).astype(
              np.float32, copy=False
          )

          mean_rms = float(
              np.sqrt(np.mean(np.square(audio_np)) + 1e-12)
          )

          text, no_speech_prob, latency_ms, rtf = (
              self.asr.transcribe(audio_np)
          )

          if self._is_valid_speech(
              text, no_speech_prob, mean_rms
          ):
              self._record_final_quote(
                  text,
                  len(audio_np) / SAMPLE_RATE,
                  latency_ms,
                  rtf,
              )
            
    def _record_final_quote(self, text: str, duration_s: float, latency_ms: float, rtf: float):
        self.quote_counter += 1
        self.latencies_ms.append(latency_ms)
        avg_lat = float(np.mean(self.latencies_ms))
        highlighted_html, entities = self.highlighter.process(text)

        quote = {
            "id": self.quote_counter,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "text": text,
            "html": highlighted_html,
            "entities": entities,
            "hot_quote": False,
            "edited": False,
            "audio_s": round(duration_s, 2),
            "latency_ms": round(latency_ms, 1),
            "avg_latency_ms": round(avg_lat, 1),
            "rtf": round(rtf, 3),
        }
        self.quotes.append(quote)
        self._emit({"type": "final", "quote": quote})

    def toggle_hot_quote(self, quote_id: Optional[int] = None):
        if not self.quotes:
            return
        target = next((q for q in self.quotes if q["id"] == quote_id), None) if quote_id else self.quotes[-1]
        if target:
            target["hot_quote"] = not target["hot_quote"]
            self._emit({"type": "hot_quote_updated", "id": target["id"], "hot_quote": target["hot_quote"]})

    def edit_quote(self, quote_id: int, new_text: str):
        clean_text = (new_text or "").strip()
        if not clean_text:
            return
        target = next((q for q in self.quotes if q["id"] == quote_id), None)
        if target:
            highlighted_html, entities = self.highlighter.process(clean_text)
            target["text"] = clean_text
            target["html"] = highlighted_html
            target["entities"] = entities
            target["edited"] = True
            self._emit({"type": "quote_edited", "quote": target})

    def clear_session(self):
        self.quotes.clear()
        self.latencies_ms.clear()
        self.quote_counter = 0
        self._emit({"type": "cleared"})


# =====================================================================
# 6. SERVER FASTAPI & ANTARMUKA WEB LOKAL TEMA TERANG (LIGHT EDITORIAL)
# =====================================================================
highlighter = BilingualLegalHighlighter("bilingual_legal_glossary.json")
vad_engine = LocalVAD(threshold=0.45)
asr_engine = LightweightASREngine()
ws_manager = ConnectionManager()
streamer = DoorstopBilingualStreamer(asr_engine, vad_engine, highlighter, ws_manager)


@asynccontextmanager
async def lifespan(app: FastAPI):
    streamer.loop = asyncio.get_running_loop()
    ip_addr = get_local_ip()
    print("\n" + "=" * 70)
    print("KUTIP.AI (LIGHT EDITORIAL UI) — LOCAL REAL-TIME ASR")
    print("1. Buka di Browser MacBook : http://127.0.0.1:8000")
    print(f"2. Buka di Layar iPhone    : http://{ip_addr}:8000 (Hotspot/Wi-Fi sama)")
    print("=" * 70 + "\n")
    threading.Thread(target=asr_engine.warmup, daemon=True).start()
    yield
    streamer.stop()


app = FastAPI(title="KUTIP.AI — Bilingual Real-Time ASR", lifespan=lifespan)


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws_manager.connect(ws)
    await ws.send_json(
        {
            "type": "init",
            "running": streamer.running,
            "model": asr_engine.active_model_label,
            "backend": asr_engine.backend,
            "raw_model": asr_engine.mlx_repo if asr_engine.backend == "mlx" else asr_engine.fw_model_size,
            "language": asr_engine.language or "auto",
            "use_bilingual_prompt": asr_engine.use_bilingual_prompt,
            "vad": "Silero Neural VAD" if vad_engine.use_silero else "RMS Energy VAD",
            "mics": list_microphones(),
            "selected_mic": streamer.device_index,
            "local_ip": get_local_ip(),
            "quotes": streamer.quotes,
        }
    )
    try:
        while True:
            msg = await ws.receive_json()
            action = msg.get("action")

            if action == "start":
                streamer.start()
            elif action == "stop":
                streamer.stop()
            elif action == "hot_quote":
                streamer.toggle_hot_quote(msg.get("id"))
            elif action == "edit_quote":
                qid = msg.get("id")
                if qid is not None:
                    streamer.edit_quote(int(qid), str(msg.get("text", "")))
            elif action == "clear":
                streamer.clear_session()
            elif action == "set_mic":
                raw_idx = msg.get("device_index")
                dev_idx = None if raw_idx in (None, "", "default") else int(raw_idx)
                await asyncio.to_thread(streamer.set_microphone, dev_idx)
            elif action == "refresh_mics":
                can_rescan = not streamer.running
                mics = await asyncio.to_thread(list_microphones, can_rescan)
                await ws.send_json(
                    {"type": "mics_list", "mics": mics, "selected_mic": streamer.device_index}
                )
            elif action == "configure":
                was_running = streamer.running
                if was_running:
                    await asyncio.to_thread(streamer.stop)
                await ws_manager.broadcast(
                    {"type": "status", "state": "Loading Model...", "model": msg.get("model")}
                )
                await asyncio.to_thread(
                    asr_engine.configure,
                    msg.get("backend", "mlx"),
                    msg.get("model", "mlx-community/whisper-small-mlx"),
                    msg.get("language", "id"),
                    bool(msg.get("use_bilingual_prompt", True)),
                )
                await ws_manager.broadcast(
                    {"type": "status", "state": "Idle", "model": asr_engine.active_model_label}
                )
                if was_running:
                    streamer.start()
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0" />
  <title>KUTIP.AI — Real-Time Journalist ASR</title>
  <style>
    :root {
      --bg-app: #f4f6fa;
      --bg-surface: #ffffff;
      --bg-subtle: #f8fafc;
      --bg-hover: #f1f5f9;
      --border: #e2e8f0;
      --border-strong: #cbd5e1;
      --text-main: #0f172a;
      --text-secondary: #334155;
      --text-muted: #64748b;

      --primary: #0284c7;
      --primary-soft: #e0f2fe;
      --green: #059669;
      --green-soft: #d1fae5;
      --red: #dc2626;
      --red-soft: #fee2e2;
      --amber: #d97706;
      --amber-soft: #fef3c7;
      --purple: #7c3aed;
      --purple-soft: #f3e8ff;

      --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04);
      --shadow-md: 0 4px 14px rgba(15, 23, 42, 0.06);
      --shadow-lg: 0 12px 32px rgba(15, 23, 42, 0.10);
      --radius-lg: 16px;
      --radius-md: 12px;
      --radius-sm: 8px;
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "Segoe UI", Roboto, sans-serif;
      background: var(--bg-app);
      color: var(--text-main);
      -webkit-font-smoothing: antialiased;
    }

    /* TOP NAVBAR */
    .topbar {
      position: sticky;
      top: 0;
      z-index: 40;
      background: rgba(255, 255, 255, 0.92);
      backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--border);
      padding: 12px 24px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 14px;
      box-shadow: var(--shadow-sm);
    }

    .brand-wrap {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .brand-icon {
      width: 40px;
      height: 40px;
      border-radius: 11px;
      background: linear-gradient(135deg, #0284c7, #2563eb);
      color: #fff;
      display: flex;
      align-items: center;
      justify-content: center;
      font-weight: 800;
      font-size: 1.1rem;
      box-shadow: 0 4px 10px rgba(37, 99, 235, 0.22);
      flex-shrink: 0;
    }
    .brand-text h1 {
      margin: 0;
      font-size: 1.08rem;
      font-weight: 750;
      letter-spacing: -0.01em;
      color: var(--text-main);
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }

    .primary-actions {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }

    /* LANGUAGE SWITCHER PILL */
    .lang-switch {
      display: inline-flex;
      align-items: center;
      background: var(--bg-subtle);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 3px;
      gap: 2px;
      box-shadow: var(--shadow-sm);
    }
    .lang-opt {
      border: none;
      background: transparent;
      color: var(--text-muted);
      font-size: 0.76rem;
      font-weight: 700;
      padding: 5px 10px;
      border-radius: 999px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 4px;
      transition: all 0.16s ease;
    }
    .lang-opt:hover {
      color: var(--text-main);
    }
    .lang-opt.active {
      background: var(--text-main);
      color: #ffffff;
      box-shadow: 0 1px 4px rgba(15, 23, 42, 0.18);
    }

    button, select, input[type="text"] {
      font-family: inherit;
      font-size: 0.84rem;
      border-radius: var(--radius-sm);
      transition: all 0.16s ease;
    }

    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      padding: 9px 14px;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--bg-surface);
      color: var(--text-secondary);
      cursor: pointer;
      box-shadow: var(--shadow-sm);
    }
    .btn:hover {
      background: var(--bg-hover);
      border-color: var(--border-strong);
      transform: translateY(-1px);
    }
    .btn:active { transform: translateY(0); }

    .btn-record-start {
      background: var(--green);
      color: #ffffff;
      border-color: var(--green);
      font-weight: 700;
      padding: 9px 18px;
      box-shadow: 0 4px 12px rgba(5, 150, 105, 0.25);
    }
    .btn-record-start:hover {
      background: #047857;
      border-color: #047857;
    }

    .btn-record-stop {
      background: var(--red);
      color: #ffffff;
      border-color: var(--red);
      font-weight: 700;
      padding: 9px 18px;
      box-shadow: 0 4px 12px rgba(220, 38, 38, 0.25);
    }
    .btn-record-stop:hover {
      background: #b91c1c;
      border-color: #b91c1c;
    }

    .btn-hot {
      background: #fffbeb;
      color: #b45309;
      border-color: #fcd34d;
      font-weight: 700;
    }
    .btn-hot:hover {
      background: var(--amber-soft);
      border-color: #f59e0b;
    }

    .btn-subtle-danger:hover {
      background: var(--red-soft);
      color: var(--red);
      border-color: #fca5a5;
    }

    /* COLLAPSIBLE SETTINGS DRAWER */
    .settings-drawer {
      background: var(--bg-surface);
      border-bottom: 1px solid var(--border);
      padding: 0 24px;
      max-height: 0;
      overflow: hidden;
      transition: max-height 0.25s ease, padding 0.25s ease;
    }
    .settings-drawer.open {
      padding: 14px 24px;
      max-height: 340px;
    }
    .settings-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 12px;
      align-items: end;
    }
    .field-group label {
      display: block;
      font-size: 0.73rem;
      font-weight: 650;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      color: var(--text-muted);
      margin-bottom: 5px;
    }
    .field-group input[type="text"],
    .field-group select {
      width: 100%;
      padding: 8px 10px;
      border: 1px solid var(--border);
      background: var(--bg-subtle);
      color: var(--text-main);
      outline: none;
    }
    .field-group input[type="text"]:focus,
    .field-group select:focus {
      border-color: var(--primary);
      background: var(--bg-surface);
      box-shadow: 0 0 0 3px rgba(2, 132, 199, 0.12);
    }

    .switch-box {
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 8px 12px;
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      background: var(--bg-subtle);
      cursor: pointer;
      font-size: 0.84rem;
      font-weight: 600;
      color: var(--text-secondary);
      height: 36px;
      text-transform: none !important;
      letter-spacing: normal !important;
      margin-bottom: 0 !important;
    }
    .switch-box input { accent-color: var(--primary); width: 16px; height: 16px; cursor: pointer; }

    /* TELEMETRY & WAVEFORM STRIP */
    .telemetry-strip {
      max-width: 1440px;
      margin: 16px auto 0;
      padding: 0 24px;
      display: grid;
      grid-template-columns: 1.25fr 1.35fr repeat(4, 1fr);
      gap: 12px;
    }
    @media (max-width: 1120px) {
      .telemetry-strip { grid-template-columns: repeat(3, 1fr); }
    }
    @media (max-width: 640px) {
      .telemetry-strip { grid-template-columns: repeat(2, 1fr); padding: 0 14px; }
    }

    .metric-card {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 11px 14px;
      box-shadow: var(--shadow-sm);
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }
    .metric-label {
      font-size: 0.71rem;
      font-weight: 650;
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .metric-value {
      font-size: 1.12rem;
      font-weight: 750;
      color: var(--text-main);
      margin-top: 4px;
      font-variant-numeric: tabular-nums;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .metric-sub {
      font-size: 0.72rem;
      color: var(--text-muted);
      margin-top: 2px;
    }

    /* LIVE PULSE DOT */
    .status-dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: #94a3b8;
      display: inline-block;
      position: relative;
    }
    .status-dot.live {
      background: var(--red);
      box-shadow: 0 0 0 0 rgba(220, 38, 38, 0.6);
      animation: pulseRing 1.5s infinite;
    }
    @keyframes pulseRing {
      0% { box-shadow: 0 0 0 0 rgba(220, 38, 38, 0.55); }
      70% { box-shadow: 0 0 0 9px rgba(220, 38, 38, 0); }
      100% { box-shadow: 0 0 0 0 rgba(220, 38, 38, 0); }
    }

    /* 16-BAR INTERACTIVE EQUALIZER */
    .wave-Wrap {
      display: flex;
      align-items: center;
      gap: 10px;
      margin-top: 6px;
    }
    .eq-bars {
      flex: 1;
      height: 24px;
      display: flex;
      align-items: flex-end;
      gap: 3px;
    }
    .eq-bar {
      flex: 1;
      height: 14%;
      min-height: 3px;
      border-radius: 99px;
      background: #cbd5e1;
      transition: height 0.08s ease, background-color 0.12s ease;
    }
    .eq-pct {
      font-size: 0.76rem;
      font-weight: 700;
      color: var(--text-muted);
      width: 38px;
      text-align: right;
      font-variant-numeric: tabular-nums;
    }

    /* MAIN WORKSPACE */
    .workspace {
      max-width: 1440px;
      margin: 16px auto 24px;
      padding: 0 24px;
      display: grid;
      grid-template-columns: 1fr 350px;
      gap: 18px;
      height: calc(100vh - 205px);
      min-height: 520px;
    }
    @media (max-width: 980px) {
      .workspace {
        grid-template-columns: 1fr;
        height: auto;
        padding: 0 14px 80px;
      }
      .topbar { padding: 12px 14px; }
    }

    .panel-card {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-md);
      display: flex;
      flex-direction: column;
      overflow: hidden;
      position: relative;
    }

    /* FILTER & SEARCH TOOLBAR */
    .stream-toolbar {
      padding: 14px 18px;
      border-bottom: 1px solid var(--border);
      background: var(--bg-surface);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
    }
    .filter-pills {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }
    .pill-btn {
      padding: 6px 12px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--bg-subtle);
      color: var(--text-secondary);
      font-size: 0.79rem;
      font-weight: 600;
      cursor: pointer;
    }
    .pill-btn:hover { background: var(--bg-hover); }
    .pill-btn.active {
      background: var(--text-main);
      color: #ffffff;
      border-color: var(--text-main);
    }

    .search-wrap {
      position: relative;
      min-width: 220px;
      flex: 0 1 260px;
    }
    .search-wrap input {
      width: 100%;
      padding: 7px 30px 7px 12px;
      border: 1px solid var(--border);
      border-radius: 999px;
      background: var(--bg-subtle);
      font-size: 0.81rem;
      color: var(--text-main);
      outline: none;
    }
    .search-wrap input:focus {
      background: #fff;
      border-color: var(--primary);
      box-shadow: 0 0 0 3px rgba(2, 132, 199, 0.12);
    }
    .clear-search {
      position: absolute;
      right: 8px;
      top: 50%;
      transform: translateY(-50%);
      border: none;
      background: transparent;
      color: var(--text-muted);
      cursor: pointer;
      font-size: 0.85rem;
      display: none;
    }

    /* ACTIVE TERM FILTER BANNER */
    .active-term-bar {
      display: none;
      padding: 8px 18px;
      background: var(--primary-soft);
      border-bottom: 1px solid #bae6fd;
      color: #0369a1;
      font-size: 0.81rem;
      font-weight: 600;
      justify-content: space-between;
      align-items: center;
    }
    .active-term-bar.show { display: flex; }
    .active-term-bar button {
      border: none;
      background: #ffffff;
      color: #0369a1;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 700;
      cursor: pointer;
    }

    /* QUOTES STREAM LIST */
    .quotes-list {
      flex: 1;
      overflow-y: auto;
      padding: 16px 18px;
      display: flex;
      flex-direction: column;
      gap: 12px;
      background: linear-gradient(180deg, #f8fafc 0%, #ffffff 100%);
      scroll-behavior: smooth;
    }

    .empty-state {
      margin: auto;
      text-align: center;
      max-width: 420px;
      padding: 32px 16px;
      color: var(--text-muted);
    }
    .empty-icon {
      width: 54px;
      height: 54px;
      margin: 0 auto 12px;
      border-radius: 16px;
      background: var(--primary-soft);
      color: var(--primary);
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 1.5rem;
    }
    .empty-state h3 {
      margin: 0 0 6px;
      color: var(--text-main);
      font-size: 1rem;
    }
    .empty-state p {
      margin: 0;
      font-size: 0.84rem;
      line-height: 1.55;
    }

    .quote-card {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 14px 16px;
      box-shadow: var(--shadow-sm);
      transition: transform 0.15s ease, box-shadow 0.15s ease, border-color 0.15s ease;
      animation: slideUp 0.2s ease-out;
    }
    @keyframes slideUp {
      from { opacity: 0; transform: translateY(6px); }
      to { opacity: 1; transform: translateY(0); }
    }
    .quote-card:hover {
      border-color: var(--border-strong);
      box-shadow: var(--shadow-md);
    }
    .quote-card.hot {
      background: linear-gradient(90deg, #fffbeb 0%, #ffffff 55%);
      border-color: #fcd34d;
      border-left: 4px solid #f59e0b;
    }

    .quote-header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 8px;
    }
    .quote-meta {
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 6px;
      font-size: 0.75rem;
      color: var(--text-muted);
      font-variant-numeric: tabular-nums;
    }
    .q-num {
      font-weight: 700;
      color: var(--primary);
      background: var(--primary-soft);
      padding: 2px 7px;
      border-radius: 6px;
    }
    .edited-tag {
      font-size: 0.7rem;
      background: #f1f5f9;
      color: #475569;
      padding: 1px 6px;
      border-radius: 4px;
    }

    .quote-actions {
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .q-btn {
      border: 1px solid var(--border);
      background: var(--bg-subtle);
      color: var(--text-secondary);
      padding: 4px 9px;
      border-radius: 7px;
      font-size: 0.75rem;
      font-weight: 600;
      cursor: pointer;
    }
    .q-btn:hover {
      background: var(--bg-hover);
      border-color: var(--border-strong);
    }
    .q-btn.hot-active {
      background: var(--amber-soft);
      border-color: #f59e0b;
      color: #b45309;
      font-weight: 700;
    }

    .quote-body {
      font-size: 0.98rem;
      line-height: 1.62;
      color: var(--text-main);
    }

    .edit-box {
      margin-top: 8px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .edit-box textarea {
      width: 100%;
      min-height: 68px;
      padding: 10px;
      border-radius: 8px;
      border: 1px solid var(--primary);
      font-family: inherit;
      font-size: 0.93rem;
      line-height: 1.5;
      resize: vertical;
      outline: none;
    }
    .edit-actions {
      display: flex;
      gap: 8px;
      justify-content: flex-end;
    }

    /* HIGHLIGHT TAGS (LIGHT THEME ACCESSIBLE) */
    mark.kw {
      padding: 2px 7px;
      border-radius: 6px;
      font-weight: 650;
      cursor: pointer;
      transition: filter 0.12s;
    }
    mark.kw:hover { filter: brightness(0.95); }
    mark.kw-id {
      background: #e0f2fe;
      color: #0369a1;
      border: 1px solid #bae6fd;
    }
    mark.kw-en {
      background: #f3e8ff;
      color: #6d28d9;
      border: 1px solid #ddd6fe;
    }
    mark.kw-fact {
      background: #ffe4e6;
      color: #be123c;
      border: 1px solid #fecdd3;
    }

    /* FLOATING JUMP-TO-LIVE PILL */
    .jump-live-btn {
      position: absolute;
      bottom: 84px;
      left: 50%;
      transform: translateX(-50%);
      background: var(--text-main);
      color: #fff;
      border: none;
      padding: 7px 16px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 700;
      box-shadow: var(--shadow-lg);
      cursor: pointer;
      display: none;
      z-index: 10;
    }
    .jump-live-btn.show { display: inline-flex; align-items: center; gap: 6px; }

    /* LIVE PARTIAL STREAM BANNER */
    .partial-dock {
      margin: 0 16px 14px;
      padding: 12px 16px;
      border-radius: var(--radius-md);
      border: 1.5px dashed #7dd3fc;
      background: #f0f9ff;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      min-height: 52px;
      transition: all 0.2s ease;
    }
    .partial-dock.active-speech {
      background: #e0f2fe;
      border-style: solid;
      border-color: #0284c7;
      box-shadow: 0 0 0 3px rgba(2, 132, 199, 0.10);
    }
    .partial-content {
      font-size: 0.92rem;
      color: #0c4a6e;
      font-style: italic;
      line-height: 1.45;
    }
    .partial-meta {
      font-size: 0.75rem;
      font-weight: 700;
      color: #0284c7;
      white-space: nowrap;
      font-variant-numeric: tabular-nums;
    }

    /* RIGHT SIDEBAR: FACTS & ENTITIES */
    .sidebar-head {
      padding: 14px 16px;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .sidebar-head h2 {
      margin: 0;
      font-size: 0.92rem;
      font-weight: 750;
    }
    .legend-bar {
      padding: 8px 16px;
      background: var(--bg-subtle);
      border-bottom: 1px solid var(--border);
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      font-size: 0.73rem;
      color: var(--text-secondary);
    }
    .legend-item {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-weight: 600;
    }
    .swatch {
      width: 10px;
      height: 10px;
      border-radius: 3px;
      display: inline-block;
    }

    .fact-list {
      flex: 1;
      overflow-y: auto;
      padding: 12px 14px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .fact-chip {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 9px 12px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--bg-subtle);
      cursor: pointer;
      text-align: left;
      transition: all 0.14s ease;
    }
    .fact-chip:hover {
      background: #ffffff;
      border-color: var(--primary);
      box-shadow: var(--shadow-sm);
    }
    .fact-chip.selected {
      background: var(--primary-soft);
      border-color: var(--primary);
    }
    .fact-term {
      font-weight: 700;
      font-size: 0.85rem;
      color: var(--text-main);
    }
    .fact-cat {
      font-size: 0.72rem;
      color: var(--text-muted);
      margin-top: 2px;
    }
    .count-pill {
      background: #ffffff;
      border: 1px solid var(--border);
      color: var(--text-secondary);
      font-weight: 700;
      font-size: 0.74rem;
      padding: 2px 9px;
      border-radius: 999px;
    }

    .sidebar-footer {
      padding: 12px 16px;
      border-top: 1px solid var(--border);
      background: var(--bg-subtle);
      display: flex;
      gap: 8px;
    }
    .sidebar-footer .btn { flex: 1; font-size: 0.8rem; padding: 8px 10px; }

    /* MODAL IPHONE / PANDUAN */
    .modal-backdrop {
      position: fixed;
      inset: 0;
      background: rgba(15, 23, 42, 0.45);
      backdrop-filter: blur(4px);
      display: none;
      align-items: center;
      justify-content: center;
      z-index: 100;
      padding: 16px;
    }
    .modal-backdrop.open { display: flex; }
    .modal-card {
      background: #ffffff;
      border-radius: 18px;
      max-width: 460px;
      width: 100%;
      padding: 22px 24px;
      box-shadow: var(--shadow-lg);
      border: 1px solid var(--border);
    }
    .modal-card h3 { margin: 0 0 8px; font-size: 1.08rem; }
    .modal-card p { margin: 0 0 14px; font-size: 0.86rem; color: var(--text-secondary); line-height: 1.55; }
    .url-box {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      background: var(--bg-subtle);
      border: 1px solid var(--border-strong);
      padding: 10px 12px;
      border-radius: 10px;
      font-family: ui-monospace, "SF Mono", Menlo, monospace;
      font-size: 0.9rem;
      font-weight: 700;
      color: var(--primary);
      margin-bottom: 14px;
    }

    /* TOAST NOTIFICATION */
    .toast-wrap {
      position: fixed;
      bottom: 20px;
      right: 20px;
      z-index: 120;
      display: flex;
      flex-direction: column;
      gap: 8px;
      pointer-events: none;
    }
    .toast {
      background: #0f172a;
      color: #ffffff;
      padding: 10px 16px;
      border-radius: 10px;
      font-size: 0.83rem;
      font-weight: 600;
      box-shadow: var(--shadow-lg);
      animation: fadeToast 0.22s ease;
    }
    @keyframes fadeToast {
      from { opacity: 0; transform: translateY(8px); }
      to { opacity: 1; transform: translateY(0); }
    }
  </style>
</head>
<body>
  <!-- TOP HEADER -->
  <header class="topbar">
    <div class="brand-wrap">
      <div class="brand-icon">🎙️</div>
      <div class="brand-text">
        <h1>KUTIP.AI</h1>
      </div>
    </div>

    <div class="primary-actions">
      <div class="lang-switch" id="uiLangSwitch" role="group" aria-label="UI Language">
        <button type="button" id="uiLangId" class="lang-opt active" onclick="setUILanguage('id')">🇮🇩 ID</button>
        <button type="button" id="uiLangEn" class="lang-opt" onclick="setUILanguage('en')">🇬🇧 EN</button>
      </div>

      <button id="recordBtn" class="btn btn-record-start" onclick="toggleRecording()">
        ● Mulai Liputan
      </button>
      <button id="hotQuoteTopBtn" class="btn btn-hot" onclick="quickHotQuote()" title="Pintasan Keyboard: Tekan huruf B">
        ★ Tandai Kutipan (B)
      </button>
      <button id="mobileTopBtn" class="btn" onclick="openMobileModal()" title="Buka layar pantau di Safari iPhone">
        📱 Layar iPhone
      </button>
      <button class="btn" id="settingsBtn" onclick="toggleSettings()" title="Buka pengaturan mikrofon, model, dan bahasa">
        ⚙️ Pengaturan &amp; Model
      </button>
      <button id="resetTopBtn" class="btn btn-subtle-danger" onclick="confirmClearSession()" title="Bersihkan sesi wawancara">
        🗑️ Reset
      </button>
    </div>
  </header>

  <!-- COLLAPSIBLE SETTINGS & EXPERIMENT CONTROLS -->
  <section id="settingsDrawer" class="settings-drawer">
    <div class="settings-grid">
      <div class="field-group">
        <label id="lblSpeakerName">Nama Narasumber</label>
        <input id="speakerName" type="text" value="Kuasa Hukum Rizki Wardana" placeholder="Contoh: Kuasa Hukum / JPU" />
      </div>

      <div class="field-group">
        <label style="display:flex;justify-content:space-between;align-items:center;">
          <span id="lblMicSource">Sumber Mikrofon</span>
          <button id="refreshMicBtn" type="button" onclick="refreshMics()" style="border:none;background:none;color:var(--primary);font-size:0.72rem;font-weight:700;cursor:pointer;padding:0;" title="Pindai ulang mikrofon yang baru terhubung">🔄 Refresh</button>
        </label>
        <select id="micSelect">
          <option value="default">Mikrofon Default macOS</option>
        </select>
      </div>

      <div class="field-group">
        <label id="lblModelSelect">Model ASR Lokal</label>
        <select id="modelSelect">
          <option id="optModelSmall" value="mlx|mlx-community/whisper-small-mlx">whisper-small-mlx (~480 MB - Utama)</option>
          <option id="optModelBase" value="mlx|mlx-community/whisper-base-mlx">whisper-base-mlx (~140 MB - Super Cepat)</option>
          <option id="optModelCpu" value="faster-whisper|base">faster-whisper base (~145 MB - Pembanding)</option>
        </select>
      </div>

      <div class="field-group">
        <label id="lblLangSelect">Mode Bahasa Transkripsi</label>
        <select id="langSelect">
          <option id="optLangId" value="id">Indonesia + Istilah English</option>
          <option id="optLangAuto" value="auto">Kalimat Penuh (ID / EN)</option>
          <option id="optLangEn" value="en">Full English</option>
        </select>
      </div>

      <div class="field-group">
        <label id="lblPromptGroup">Injeksi Kosakata Hukum</label>
        <label id="promptSwitchBox" class="switch-box" title="Matikan saat menguji Eksperimen Tanpa Domain Prompt">
          <input type="checkbox" id="promptToggle" checked />
          <span id="lblPromptActive">Prompt Hukum ID+EN Aktif</span>
        </label>
      </div>
    </div>
  </section>

  <!-- TELEMETRY CARDS -->
  <section class="telemetry-strip">
    <div class="metric-card">
      <span id="metricLblStatus" class="metric-label">Status &amp; Durasi Sesi</span>
      <div class="metric-value">
        <span id="statusDot" class="status-dot"></span>
        <span id="statusVal">Idle</span>
      </div>
      <span class="metric-sub"><span id="metricSubDuration">Durasi aktif:</span> <strong id="timerVal">00:00</strong></span>
    </div>

    <div class="metric-card">
      <span id="metricLblVis" class="metric-label">Visualizer Suara Mikrofon</span>
      <div class="wave-Wrap">
        <div id="eqBars" class="eq-bars"></div>
        <span id="eqPct" class="eq-pct">0%</span>
      </div>
      <span class="metric-sub" id="vadLabel">Silero Neural VAD (16 kHz)</span>
    </div>

    <div class="metric-card">
      <span id="metricLblLat" class="metric-label">Latency Update</span>
      <div class="metric-value" id="latVal">0 ms</div>
      <span class="metric-sub"><span id="metricSubAvgLat">Rata-rata:</span> <strong id="avgLatVal">0 ms</strong></span>
    </div>

    <div class="metric-card">
      <span id="metricLblRtf" class="metric-label">Real-Time Factor</span>
      <div class="metric-value" id="rtfVal">0.000</div>
      <span id="metricSubRtf" class="metric-sub">Target real-time: &lt; 1.000</span>
    </div>

    <div class="metric-card">
      <span id="metricLblTotalQuotes" class="metric-label">Total Kutipan &amp; Kata</span>
      <div class="metric-value"><span id="quoteCountVal">0</span> <small id="unitSentences" style="font-size:0.78rem;font-weight:600;color:var(--text-muted)">kalimat</small></div>
      <span class="metric-sub"><strong id="wordCountVal">0</strong> <span id="unitWordsRecorded">kata terekam</span></span>
    </div>

    <div class="metric-card">
      <span id="metricLblHotQuotes" class="metric-label">★ Hot Quotes</span>
      <div class="metric-value" style="color:var(--amber)"><span id="hotCountVal">0</span> <small id="unitHotQuotes" style="font-size:0.78rem;font-weight:600;color:var(--text-muted)">kutipan</small></div>
      <span id="metricSubHotReady" class="metric-sub">Siap muat ke rilis berita</span>
    </div>
  </section>

  <!-- MAIN WORKSPACE -->
  <main class="workspace">
    <!-- LEFT: LIVE TRANSCRIPT STREAM -->
    <section class="panel-card">
      <div class="stream-toolbar">
        <div class="filter-pills">
          <button id="pillAll" class="pill-btn active" data-filter="all" onclick="setCategoryFilter('all')">Semua</button>
          <button id="pillHot" class="pill-btn" data-filter="hot" onclick="setCategoryFilter('hot')">★ Hot Quotes</button>
          <button id="pillFact" class="pill-btn" data-filter="fact" onclick="setCategoryFilter('fact')">🟥 Pasal &amp; Angka</button>
          <button id="pillEn" class="pill-btn" data-filter="en" onclick="setCategoryFilter('en')">🟪 Istilah EN</button>
          <button id="pillId" class="pill-btn" data-filter="id" onclick="setCategoryFilter('id')">🟦 Hukum ID</button>
        </div>

        <div class="search-wrap">
          <input id="searchInput" type="text" placeholder="🔍 Cari kata, pasal, nama..." oninput="onSearchChange()" />
          <button id="clearSearchBtn" class="clear-search" onclick="clearSearch()">✕</button>
        </div>
      </div>

      <div id="activeTermBar" class="active-term-bar">
        <span id="activeTermLabel">Menyaring istilah: -</span>
        <button id="clearTermFilterBtn" onclick="setTermFilter(null)">Tampilkan Semua ✕</button>
      </div>

      <div id="quotesList" class="quotes-list"></div>

      <button id="jumpLiveBtn" class="jump-live-btn" onclick="scrollToBottom(true)">
        ↓ Lompat ke Transkrip Terbaru
      </button>

      <div id="partialDock" class="partial-dock">
        <span id="partialText" class="partial-content">
          Siap menangkap suara narasumber... (transkrip sementara muncul setiap 0,5 detik selagi berbicara)
        </span>
        <span id="partialMeta" class="partial-meta"></span>
      </div>
    </section>

    <!-- RIGHT: DETECTED FACTS & EXPORT -->
    <aside class="panel-card">
      <div class="sidebar-head">
        <h2 id="sidebarTitle">Fakta, Pasal &amp; Istilah Kunci</h2>
        <span id="factCount" class="count-pill">0</span>
      </div>

      <div class="legend-bar">
        <span class="legend-item"><i class="swatch" style="background:#38bdf8"></i> <span id="legId">Hukum ID</span></span>
        <span class="legend-item"><i class="swatch" style="background:#a855f7"></i> <span id="legEn">Legal EN</span></span>
        <span class="legend-item"><i class="swatch" style="background:#fb7185"></i> <span id="legFact">Pasal / Angka</span></span>
      </div>

      <div id="factList" class="fact-list"></div>

      <div class="sidebar-footer">
        <button id="exportMdBtn" class="btn" onclick="exportNewsDraft()" title="Unduh draf berita format Markdown">
          📰 Rilis Berita (.md)
        </button>
        <button id="exportTxtBtn" class="btn" onclick="exportPlainText()" title="Unduh teks murni untuk skrip evaluate_wer.py">
          📊 Uji WER (.txt)
        </button>
      </div>
    </aside>
  </main>

  <!-- IPHONE ACCESS MODAL -->
  <div id="mobileModal" class="modal-backdrop" onclick="closeMobileModal(event)">
    <div class="modal-card" onclick="event.stopPropagation()">
      <h3 id="modalIphoneTitle">📱 Buka Layar Pantau di iPhone</h3>
      <p id="modalIphoneDesc">
        Pastikan MacBook dan iPhone terhubung ke <strong>Wi-Fi rumah</strong> atau <strong>Personal Hotspot iPhone</strong> yang sama, lalu buka alamat berikut di Safari iPhone (tanpa huruf <code>s</code> pada <code>http://</code>):
      </p>
      <div class="url-box">
        <span id="mobileUrlText">http://127.0.0.1:8000</span>
        <button id="copyUrlBtn" class="btn" style="padding:5px 10px;font-size:0.78rem" onclick="copyMobileUrl()">Salin URL</button>
      </div>
      <p id="modalIphoneTip" style="font-size:0.79rem;color:var(--text-muted);margin-bottom:16px">
        Tips lapangan: Simpan MacBook di meja pers atau tas dengan mikrofon wireless/AirPods terhubung, lalu pantau dan tandai <strong>★ Hot Quote</strong> langsung dari genggaman iPhone.
      </p>
      <div style="text-align:right">
        <button id="closeModalBtn" class="btn" onclick="document.getElementById('mobileModal').classList.remove('open')">Tutup</button>
      </div>
    </div>
  </div>

  <!-- TOAST CONTAINER -->
  <div id="toastWrap" class="toast-wrap"></div>

  <script>
    // =====================================================================
    // BILINGUAL UI DICTIONARY (INDONESIAN & ENGLISH)
    // =====================================================================
    const I18N = {
      id: {
        pageTitle: "KUTIP.AI — ASR Jurnalis Real-Time",
        langSwitchTitle: "Ubah bahasa tampilan web (Indonesia / Inggris)",
        startRecord: "● Mulai Liputan",
        stopRecord: "■ Stop Liputan",
        hotQuoteBtn: "★ Tandai Kutipan (B)",
        hotQuoteTitle: "Pintasan Keyboard: Tekan huruf B",
        iphoneBtn: "📱 Layar iPhone",
        iphoneBtnTitle: "Buka layar pantau di Safari iPhone",
        settingsBtn: "⚙️ Pengaturan & Model",
        settingsBtnTitle: "Buka pengaturan mikrofon, model, dan bahasa",
        resetBtn: "🗑️ Reset",
        resetBtnTitle: "Bersihkan sesi wawancara",

        lblSpeakerName: "Nama Narasumber",
        speakerPlaceholder: "Contoh: Kuasa Hukum / JPU",
        defaultSpeakerVal: "Kuasa Hukum Rizki Wardana",
        fallbackSpeaker: "Narasumber",
        lblMicSource: "Sumber Mikrofon",
        refreshMicBtn: "🔄 Refresh",
        refreshMicTitle: "Pindai ulang mikrofon yang baru terhubung",
        defaultMicWithDev: (name) => `Default macOS (${name})`,
        defaultMicGeneric: "Mikrofon Default macOS",

        lblModelSelect: "Model ASR Lokal",
        optModelSmall: "whisper-small-mlx (~480 MB - Utama)",
        optModelBase: "whisper-base-mlx (~140 MB - Super Cepat)",
        optModelCpu: "faster-whisper base (~145 MB - Pembanding)",

        lblLangSelect: "Mode Bahasa Transkripsi",
        optLangId: "Indonesia + Istilah English",
        optLangAuto: "Kalimat Penuh (ID / EN)",
        optLangEn: "Full English",

        lblPromptGroup: "Injeksi Kosakata Hukum",
        promptSwitchTitle: "Matikan saat menguji Eksperimen Tanpa Domain Prompt",
        lblPromptActive: "Prompt Hukum ID+EN Aktif",

        metricLblStatus: "Status & Durasi Sesi",
        metricSubDuration: "Durasi aktif:",
        metricLblVis: "Visualizer Suara Mikrofon",
        metricLblLat: "Latency Update",
        metricSubAvgLat: "Rata-rata:",
        metricLblRtf: "Real-Time Factor",
        metricSubRtf: "Target real-time: < 1.000",
        metricLblTotalQuotes: "Total Kutipan & Kata",
        unitSentences: "kalimat",
        unitWordsRecorded: "kata terekam",
        metricLblHotQuotes: "★ Hot Quotes",
        unitHotQuotes: "kutipan",
        metricSubHotReady: "Siap muat ke rilis berita",

        statusMap: {
          "Idle": "Siaga (Idle)",
          "Listening": "Mendengarkan",
          "Transcribing": "Mentranskripsi",
          "Stopped": "Dihentikan",
          "Loading Model...": "Memuat Model..."
        },

        pillAll: "Semua",
        pillHot: "★ Hot Quotes",
        pillFact: "🟥 Pasal & Angka",
        pillEn: "🟪 Istilah EN",
        pillId: "🟦 Hukum ID",
        searchPlaceholder: "🔍 Cari kata, pasal, nama...",
        activeTermPrefix: (term) => `Menyaring kutipan dengan istilah/angka: "${term}"`,
        clearTermFilterBtn: "Tampilkan Semua ✕",
        jumpLiveBtn: "↓ Lompat ke Transkrip Terbaru",

        partialInitial: "Siap menangkap suara narasumber... (transkrip sementara muncul setiap 0,5 detik selagi berbicara)",
        partialListening: "Mendengarkan pernyataan berikutnya...",
        partialStopped: "Liputan dihentikan sementara. Klik Mulai Liputan untuk melanjutkan.",

        emptyNoMatchTitle: "Tidak Ada Kutipan yang Cocok",
        emptyNoMatchDesc: "Coba ubah filter kategori atau hapus kata kunci pencarian untuk melihat seluruh transkrip.",
        emptyInitialTitle: "Belum Ada Pernyataan Terekam",
        emptyInitialDesc: "Klik tombol hijau <strong>● Mulai Liputan</strong> di kanan atas, lalu mulai berbicara dalam campuran Bahasa Indonesia &amp; Inggris.",

        audioSecSuffix: "d audio",
        editedBadge: "Diedit",
        copyBtn: "📋 Salin",
        copyBtnTitle: "Salin kutipan siap kirim",
        editBtn: "✏️ Edit",
        editBtnTitle: "Koreksi ejaan nama/kutipan",
        hotActiveBtn: "★ HOT QUOTE",
        hotInactiveBtn: "☆ Tandai",
        cancelBtn: "Batal",
        saveChangesBtn: "Simpan Perubahan",

        sidebarTitle: "Fakta, Pasal & Istilah Kunci",
        legId: "Hukum ID",
        legEn: "Legal EN",
        legFact: "Pasal / Angka",
        emptyFactsDesc: "Istilah hukum Indonesia, frasa <em>code-switching</em> Inggris, Pasal, serta nominal Rupiah/USD akan muncul otomatis di sini.",
        factChipTitle: "Klik untuk menyaring kutipan dengan istilah ini",
        categoryMap: {
          "Pasal / Angka Fakta": "Pasal / Angka Fakta",
          "Istilah Sidang (ID)": "Istilah Sidang (ID)",
          "Legal & Press (EN)": "Legal & Press (EN)",
          "Istilah Hukum": "Istilah Hukum"
        },

        exportMdBtn: "📰 Rilis Berita (.md)",
        exportMdTitle: "Unduh draf berita format Markdown",
        exportTxtBtn: "📊 Uji WER (.txt)",
        exportTxtTitle: "Unduh teks murni untuk skrip evaluate_wer.py",

        modalIphoneTitle: "📱 Buka Layar Pantau di iPhone",
        modalIphoneDesc: "Pastikan MacBook dan iPhone terhubung ke <strong>Wi-Fi rumah</strong> atau <strong>Personal Hotspot iPhone</strong> yang sama, lalu buka alamat berikut di Safari iPhone (tanpa huruf <code>s</code> pada <code>http://</code>):",
        copyUrlBtn: "Salin URL",
        modalIphoneTip: "Tips lapangan: Simpan MacBook di meja pers atau tas dengan mikrofon wireless/AirPods terhubung, lalu pantau dan tandai <strong>★ Hot Quote</strong> langsung dari genggaman iPhone.",
        closeModalBtn: "Tutup",

        toastMicsRefreshed: (n) => `🎙️ Daftar mikrofon diperbarui (${n} perangkat ditemukan)`,
        toastHotAdded: (id) => `★ Kutipan #${id} ditandai sebagai Hot Quote`,
        toastHotRemoved: (id) => `Kutipan #${id} dihapus dari Hot Quote`,
        toastQuoteEdited: (id) => `✏️ Kutipan #${id} berhasil diperbarui`,
        toastSessionCleared: "🗑️ Sesi transkripsi telah direset",
        toastUrlCopied: "📋 Alamat URL iPhone disalin!",
        toastConfigUpdating: "⚙️ Memperbarui konfigurasi model ASR lokal...",
        toastMicSwitching: "🎙️ Mengganti perangkat mikrofon...",
        toastNoQuoteToTag: "Belum ada kutipan untuk ditandai.",
        toastQuoteCopied: (id) => `📋 Kutipan #${id} disalin ke clipboard!`,
        toastNoExportMd: "Belum ada transkrip wawancara untuk diekspor.",
        toastExportMdDone: "📰 Draf Rilis Berita (.md) berhasil diunduh!",
        toastNoExportWer: "Belum ada transkrip untuk uji WER.",
        toastExportWerDone: "📊 File Uji WER (.txt) berhasil diunduh!",
        toastLangSwitched: "🇮🇩 Bahasa tampilan diubah ke Bahasa Indonesia",
        confirmClear: "Hapus seluruh transkrip pada sesi wawancara ini?",

        mdHeading: "# KUTIP.AI — DRAF BREAKING NEWS WAWANCARA SEUSAI SIDANG (BILINGUAL)",
        mdSpeaker: "Narasumber",
        mdTime: "Waktu Liputan",
        mdEntities: "Istilah Hukum / Code-Switching / Angka Terdeteksi",
        mdHotHeading: "## ★ Kutipan Utama (Hot Quotes Siap Muat)",
        mdNoHot: "*Belum ada kutipan yang ditandai bintang.*",
        mdFullHeading: "## Transkrip Lengkap Wawancara",
        mdLocale: "id-ID",
        tzSuffix: "WIB"
      },

      en: {
        pageTitle: "KUTIP.AI — Real-Time Journalist ASR",
        langSwitchTitle: "Switch web interface language (Indonesian / English)",
        startRecord: "● Start Recording",
        stopRecord: "■ Stop Recording",
        hotQuoteBtn: "★ Tag Hot Quote (B)",
        hotQuoteTitle: "Keyboard Shortcut: Press B",
        iphoneBtn: "📱 iPhone View",
        iphoneBtnTitle: "Open live monitor on iPhone Safari",
        settingsBtn: "⚙️ Settings & Model",
        settingsBtnTitle: "Open microphone, model, and language settings",
        resetBtn: "🗑️ Reset",
        resetBtnTitle: "Clear interview session",

        lblSpeakerName: "Speaker Name",
        speakerPlaceholder: "e.g., Legal Counsel / Prosecutor",
        defaultSpeakerVal: "Legal Counsel of Rizki Wardana",
        fallbackSpeaker: "Speaker",
        lblMicSource: "Microphone Source",
        refreshMicBtn: "🔄 Refresh",
        refreshMicTitle: "Rescan newly connected microphones",
        defaultMicWithDev: (name) => `macOS Default (${name})`,
        defaultMicGeneric: "macOS Default Microphone",

        lblModelSelect: "Local ASR Model",
        optModelSmall: "whisper-small-mlx (~480 MB - Primary)",
        optModelBase: "whisper-base-mlx (~140 MB - Ultra Fast)",
        optModelCpu: "faster-whisper base (~145 MB - CPU Baseline)",

        lblLangSelect: "Transcription Language Mode",
        optLangId: "Indonesian + English Terms",
        optLangAuto: "Full Sentences (ID / EN)",
        optLangEn: "Full English Only",

        lblPromptGroup: "Legal Vocabulary Prompt",
        promptSwitchTitle: "Turn off when testing No-Domain-Prompt Experiment",
        lblPromptActive: "ID+EN Legal Prompt Active",

        metricLblStatus: "Session Status & Duration",
        metricSubDuration: "Active duration:",
        metricLblVis: "Mic Audio Visualizer",
        metricLblLat: "Update Latency",
        metricSubAvgLat: "Average:",
        metricLblRtf: "Real-Time Factor",
        metricSubRtf: "Real-time target: < 1.000",
        metricLblTotalQuotes: "Total Quotes & Words",
        unitSentences: "segments",
        unitWordsRecorded: "words captured",
        metricLblHotQuotes: "★ Hot Quotes",
        unitHotQuotes: "starred",
        metricSubHotReady: "Ready for news draft",

        statusMap: {
          "Idle": "Idle",
          "Listening": "Listening",
          "Transcribing": "Transcribing",
          "Stopped": "Stopped",
          "Loading Model...": "Loading Model..."
        },

        pillAll: "All",
        pillHot: "★ Hot Quotes",
        pillFact: "🟥 Articles & Figures",
        pillEn: "🟪 EN Terms",
        pillId: "🟦 ID Legal",
        searchPlaceholder: "🔍 Search words, articles, names...",
        activeTermPrefix: (term) => `Filtering quotes by term/figure: "${term}"`,
        clearTermFilterBtn: "Show All ✕",
        jumpLiveBtn: "↓ Jump to Latest Transcript",

        partialInitial: "Ready to capture speaker audio... (live partial transcript updates every 0.5s while speaking)",
        partialListening: "Listening for the next statement...",
        partialStopped: "Recording paused. Click Start Recording to resume.",

        emptyNoMatchTitle: "No Matching Quotes Found",
        emptyNoMatchDesc: "Try changing the category filter or clearing your search query to view all transcripts.",
        emptyInitialTitle: "No Statements Recorded Yet",
        emptyInitialDesc: "Click the green <strong>● Start Recording</strong> button at the top right, then begin speaking in Indonesian, English, or mixed code-switching.",

        audioSecSuffix: "s audio",
        editedBadge: "Edited",
        copyBtn: "📋 Copy",
        copyBtnTitle: "Copy formatted quote",
        editBtn: "✏️ Edit",
        editBtnTitle: "Edit speaker or quote spelling",
        hotActiveBtn: "★ HOT QUOTE",
        hotInactiveBtn: "☆ Tag Quote",
        cancelBtn: "Cancel",
        saveChangesBtn: "Save Changes",

        sidebarTitle: "Key Facts, Articles & Terms",
        legId: "ID Legal",
        legEn: "EN Legal",
        legFact: "Article / Figure",
        emptyFactsDesc: "Indonesian legal terms, English <em>code-switching</em> phrases, legal articles, and IDR/USD figures will appear here automatically.",
        factChipTitle: "Click to filter quotes containing this term",
        categoryMap: {
          "Pasal / Angka Fakta": "Legal Article / Key Figure",
          "Istilah Sidang (ID)": "Courtroom Term (ID)",
          "Legal & Press (EN)": "Legal & Press (EN)",
          "Istilah Hukum": "Legal Term"
        },

        exportMdBtn: "📰 News Draft (.md)",
        exportMdTitle: "Download Markdown news draft",
        exportTxtBtn: "📊 WER Test (.txt)",
        exportTxtTitle: "Download plain text for evaluate_wer.py",

        modalIphoneTitle: "📱 Open Live Monitor on iPhone",
        modalIphoneDesc: "Make sure your MacBook and iPhone are connected to the same <strong>home Wi-Fi</strong> or <strong>iPhone Personal Hotspot</strong>, then open this URL in iPhone Safari (without <code>s</code> in <code>http://</code>):",
        copyUrlBtn: "Copy URL",
        modalIphoneTip: "Field tip: Keep your MacBook on the press desk or inside your bag with a wireless mic/AirPods connected, then monitor and tag <strong>★ Hot Quotes</strong> right from your iPhone.",
        closeModalBtn: "Close",

        toastMicsRefreshed: (n) => `🎙️ Microphone list refreshed (${n} devices found)`,
        toastHotAdded: (id) => `★ Quote #${id} tagged as Hot Quote`,
        toastHotRemoved: (id) => `Quote #${id} removed from Hot Quotes`,
        toastQuoteEdited: (id) => `✏️ Quote #${id} updated`,
        toastSessionCleared: "🗑️ Transcription session reset",
        toastUrlCopied: "📋 iPhone URL copied!",
        toastConfigUpdating: "⚙️ Updating local ASR model configuration...",
        toastMicSwitching: "🎙️ Switching microphone input device...",
        toastNoQuoteToTag: "No quotes available to tag yet.",
        toastQuoteCopied: (id) => `📋 Quote #${id} copied to clipboard!`,
        toastNoExportMd: "No interview transcript available to export yet.",
        toastExportMdDone: "📰 News Draft (.md) downloaded!",
        toastNoExportWer: "No transcript available for WER test yet.",
        toastExportWerDone: "📊 WER Test (.txt) downloaded!",
        toastLangSwitched: "🇬🇧 Interface language switched to English",
        confirmClear: "Clear all transcripts in this interview session?",

        mdHeading: "# KUTIP.AI — POST-HEARING BREAKING NEWS DRAFT (BILINGUAL)",
        mdSpeaker: "Speaker",
        mdTime: "Coverage Time",
        mdEntities: "Detected Legal Terms / Code-Switching / Figures",
        mdHotHeading: "## ★ Key Quotes (Publish-Ready Hot Quotes)",
        mdNoHot: "*No quotes have been starred yet.*",
        mdFullHeading: "## Full Interview Transcript",
        mdLocale: "en-US",
        tzSuffix: "WIB"
      }
    };

    let uiLang = localStorage.getItem("kutip_ui_lang") === "en" ? "en" : "id";
    let ws;
    let isRunning = false;
    let currentServerState = "Idle";
    let partialMode = "initial"; // "initial" | "listening" | "stopped" | "active"
    let lastPartialRawText = "";
    let cachedMics = [];
    let cachedSelectedMic = null;

    let quotes = [];
    let activeCategory = "all";
    let activeTerm = null;
    let searchQuery = "";
    let editingId = null;
    let localIp = "127.0.0.1";
    let userScrolledUp = false;

    // Session timer state
    let timerSeconds = 0;
    let timerInterval = null;

    function t(key) {
      return I18N[uiLang][key];
    }

    function translateCategory(rawCat, kind) {
      const map = I18N[uiLang].categoryMap;
      if (map[rawCat]) return map[rawCat];
      if (kind === "fact") return map["Pasal / Angka Fakta"];
      if (kind === "en") return map["Legal & Press (EN)"];
      if (kind === "id") return map["Istilah Sidang (ID)"];
      return rawCat;
    }

    function localizeQuoteHtml(rawHtml) {
      if (uiLang === "id") return rawHtml;
      return rawHtml
        .replace(/title="Pasal \/ Angka Fakta"/g, 'title="Legal Article / Key Figure"')
        .replace(/title="Istilah Sidang \(ID\)"/g, 'title="Courtroom Term (ID)"')
        .replace(/title="Istilah Hukum"/g, 'title="Legal Term"');
    }

    function applyUILanguage(announce = false) {
      document.documentElement.lang = uiLang;
      document.title = t("pageTitle");

      document.getElementById("uiLangSwitch").title = t("langSwitchTitle");
      document.getElementById("uiLangId").classList.toggle("active", uiLang === "id");
      document.getElementById("uiLangEn").classList.toggle("active", uiLang === "en");

      document.getElementById("hotQuoteTopBtn").textContent = t("hotQuoteBtn");
      document.getElementById("hotQuoteTopBtn").title = t("hotQuoteTitle");
      document.getElementById("mobileTopBtn").textContent = t("iphoneBtn");
      document.getElementById("mobileTopBtn").title = t("iphoneBtnTitle");
      document.getElementById("settingsBtn").textContent = t("settingsBtn");
      document.getElementById("settingsBtn").title = t("settingsBtnTitle");
      document.getElementById("resetTopBtn").textContent = t("resetBtn");
      document.getElementById("resetTopBtn").title = t("resetBtnTitle");

      document.getElementById("lblSpeakerName").textContent = t("lblSpeakerName");
      const speakerEl = document.getElementById("speakerName");
      speakerEl.placeholder = t("speakerPlaceholder");
      if (
        speakerEl.value === I18N.id.defaultSpeakerVal ||
        speakerEl.value === I18N.en.defaultSpeakerVal
      ) {
        speakerEl.value = t("defaultSpeakerVal");
      }

      document.getElementById("lblMicSource").textContent = t("lblMicSource");
      document.getElementById("refreshMicBtn").textContent = t("refreshMicBtn");
      document.getElementById("refreshMicBtn").title = t("refreshMicTitle");
      populateMics(cachedMics, cachedSelectedMic);

      document.getElementById("lblModelSelect").textContent = t("lblModelSelect");
      document.getElementById("optModelSmall").textContent = t("optModelSmall");
      document.getElementById("optModelBase").textContent = t("optModelBase");
      document.getElementById("optModelCpu").textContent = t("optModelCpu");

      document.getElementById("lblLangSelect").textContent = t("lblLangSelect");
      document.getElementById("optLangId").textContent = t("optLangId");
      document.getElementById("optLangAuto").textContent = t("optLangAuto");
      document.getElementById("optLangEn").textContent = t("optLangEn");

      document.getElementById("lblPromptGroup").textContent = t("lblPromptGroup");
      document.getElementById("promptSwitchBox").title = t("promptSwitchTitle");
      document.getElementById("lblPromptActive").textContent = t("lblPromptActive");

      document.getElementById("metricLblStatus").textContent = t("metricLblStatus");
      document.getElementById("metricSubDuration").textContent = t("metricSubDuration");
      document.getElementById("metricLblVis").textContent = t("metricLblVis");
      document.getElementById("metricLblLat").textContent = t("metricLblLat");
      document.getElementById("metricSubAvgLat").textContent = t("metricSubAvgLat");
      document.getElementById("metricLblRtf").textContent = t("metricLblRtf");
      document.getElementById("metricSubRtf").textContent = t("metricSubRtf");
      document.getElementById("metricLblTotalQuotes").textContent = t("metricLblTotalQuotes");
      document.getElementById("unitSentences").textContent = t("unitSentences");
      document.getElementById("unitWordsRecorded").textContent = t("unitWordsRecorded");
      document.getElementById("metricLblHotQuotes").textContent = t("metricLblHotQuotes");
      document.getElementById("unitHotQuotes").textContent = t("unitHotQuotes");
      document.getElementById("metricSubHotReady").textContent = t("metricSubHotReady");

      document.getElementById("pillAll").textContent = t("pillAll");
      document.getElementById("pillHot").textContent = t("pillHot");
      document.getElementById("pillFact").textContent = t("pillFact");
      document.getElementById("pillEn").textContent = t("pillEn");
      document.getElementById("pillId").textContent = t("pillId");
      document.getElementById("searchInput").placeholder = t("searchPlaceholder");
      document.getElementById("clearTermFilterBtn").textContent = t("clearTermFilterBtn");
      if (activeTerm) {
        document.getElementById("activeTermLabel").textContent = t("activeTermPrefix")(activeTerm);
      }
      document.getElementById("jumpLiveBtn").textContent = t("jumpLiveBtn");

      document.getElementById("sidebarTitle").textContent = t("sidebarTitle");
      document.getElementById("legId").textContent = t("legId");
      document.getElementById("legEn").textContent = t("legEn");
      document.getElementById("legFact").textContent = t("legFact");
      document.getElementById("exportMdBtn").textContent = t("exportMdBtn");
      document.getElementById("exportMdBtn").title = t("exportMdTitle");
      document.getElementById("exportTxtBtn").textContent = t("exportTxtBtn");
      document.getElementById("exportTxtBtn").title = t("exportTxtTitle");

      document.getElementById("modalIphoneTitle").textContent = t("modalIphoneTitle");
      document.getElementById("modalIphoneDesc").innerHTML = t("modalIphoneDesc");
      document.getElementById("copyUrlBtn").textContent = t("copyUrlBtn");
      document.getElementById("modalIphoneTip").innerHTML = t("modalIphoneTip");
      document.getElementById("closeModalBtn").textContent = t("closeModalBtn");

      syncRunningState(currentServerState);
      refreshPartialDockText();
      renderAll();

      if (announce) {
        showToast(t("toastLangSwitched"));
      }
    }

    function setUILanguage(lang) {
      if (lang !== "id" && lang !== "en") return;
      if (uiLang === lang) return;
      uiLang = lang;
      localStorage.setItem("kutip_ui_lang", uiLang);
      applyUILanguage(true);
    }

    // Build 16 equalizer bars
    const NUM_BARS = 16;
    const eqContainer = document.getElementById("eqBars");
    const barMultipliers = [0.45, 0.65, 0.85, 1.0, 0.78, 0.95, 1.12, 0.88, 1.05, 0.92, 1.15, 0.82, 0.96, 0.72, 0.58, 0.42];
    for (let i = 0; i < NUM_BARS; i++) {
      const b = document.createElement("div");
      b.className = "eq-bar";
      eqContainer.appendChild(b);
    }

    // Detect manual scroll on quotesList
    const quotesListEl = document.getElementById("quotesList");
    quotesListEl.addEventListener("scroll", () => {
      const distanceFromBottom = quotesListEl.scrollHeight - quotesListEl.scrollTop - quotesListEl.clientHeight;
      userScrolledUp = distanceFromBottom > 90;
      document.getElementById("jumpLiveBtn").classList.toggle("show", userScrolledUp && quotes.length > 0);
    });

    function scrollToBottom(force = false) {
      if (force || !userScrolledUp) {
        quotesListEl.scrollTop = quotesListEl.scrollHeight;
        userScrolledUp = false;
        document.getElementById("jumpLiveBtn").classList.remove("show");
      }
    }

    function showToast(message) {
      const wrap = document.getElementById("toastWrap");
      const el = document.createElement("div");
      el.className = "toast";
      el.textContent = message;
      wrap.appendChild(el);
      setTimeout(() => {
        el.style.opacity = "0";
        el.style.transition = "opacity 0.25s";
        setTimeout(() => el.remove(), 260);
      }, 2300);
    }

    function startTimer() {
      if (timerInterval) return;
      timerInterval = setInterval(() => {
        if (isRunning) {
          timerSeconds++;
          const mins = String(Math.floor(timerSeconds / 60)).padStart(2, "0");
          const secs = String(timerSeconds % 60).padStart(2, "0");
          document.getElementById("timerVal").textContent = `${mins}:${secs}`;
        }
      }, 1000);
    }
    startTimer();

    function connectWS() {
      ws = new WebSocket(`ws://${location.host}/ws`);
      ws.onmessage = (event) => {
        const data = JSON.parse(event.data);

        if (data.type === "init") {
          isRunning = data.running;
          quotes = data.quotes || [];
          localIp = data.local_ip || "127.0.0.1";
          document.getElementById("promptToggle").checked = data.use_bilingual_prompt;
          document.getElementById("vadLabel").textContent = data.vad;
          document.getElementById("mobileUrlText").textContent = `http://${localIp}:8000`;

          if (data.backend && data.raw_model) {
            const modelKey = `${data.backend}|${data.raw_model}`;
            const modelSel = document.getElementById("modelSelect");
            if ([...modelSel.options].some(o => o.value === modelKey)) {
              modelSel.value = modelKey;
            }
          }
          if (data.language) {
            document.getElementById("langSelect").value = data.language;
          }

          cachedMics = data.mics || [];
          cachedSelectedMic = data.selected_mic;
          populateMics(cachedMics, cachedSelectedMic);

          partialMode = isRunning ? "listening" : "initial";
          syncRunningState(isRunning ? "Listening" : "Idle");
          refreshPartialDockText();
          renderAll();
        } else if (data.type === "mics_list") {
          cachedMics = data.mics || [];
          cachedSelectedMic = data.selected_mic;
          populateMics(cachedMics, cachedSelectedMic);
          showToast(t("toastMicsRefreshed")(cachedMics.length));
        } else if (data.type === "status") {
          if (data.state === "Listening" || data.state === "Transcribing") isRunning = true;
          if (data.state === "Stopped" || data.state === "Idle") isRunning = false;
          syncRunningState(data.state);
          if (data.state === "Listening" && partialMode !== "active") {
            partialMode = "listening";
            refreshPartialDockText();
          } else if (data.state === "Stopped") {
            partialMode = "stopped";
            refreshPartialDockText();
          }
          if (!isRunning) updateVisualizer(0);
        } else if (data.type === "level") {
          updateVisualizer(data.rms || 0);
        } else if (data.type === "partial") {
          partialMode = "active";
          lastPartialRawText = data.text;
          const dock = document.getElementById("partialDock");
          dock.classList.add("active-speech");
          document.getElementById("partialText").textContent = "🎙️ " + data.text + " ...";
          document.getElementById("partialMeta").textContent = `${data.latency_ms} ms • RTF ${data.rtf}`;
          document.getElementById("latVal").textContent = `${data.latency_ms} ms`;
          document.getElementById("rtfVal").textContent = data.rtf;
        } else if (data.type === "clear_partial") {
          resetPartialDock();
        } else if (data.type === "final") {
          quotes.push(data.quote);
          resetPartialDock();
          document.getElementById("latVal").textContent = `${data.quote.latency_ms} ms`;
          document.getElementById("avgLatVal").textContent = `${data.quote.avg_latency_ms} ms`;
          document.getElementById("rtfVal").textContent = data.quote.rtf;
          renderAll();
          scrollToBottom(false);
        } else if (data.type === "hot_quote_updated") {
          const q = quotes.find(item => item.id === data.id);
          if (q) {
            q.hot_quote = data.hot_quote;
            showToast(q.hot_quote ? t("toastHotAdded")(q.id) : t("toastHotRemoved")(q.id));
          }
          renderAll();
        } else if (data.type === "quote_edited") {
          const idx = quotes.findIndex(item => item.id === data.quote.id);
          if (idx !== -1) quotes[idx] = data.quote;
          editingId = null;
          showToast(t("toastQuoteEdited")(data.quote.id));
          renderAll();
        } else if (data.type === "cleared") {
          quotes = [];
          timerSeconds = 0;
          activeTerm = null;
          document.getElementById("activeTermBar").classList.remove("show");
          document.getElementById("timerVal").textContent = "00:00";
          document.getElementById("latVal").textContent = "0 ms";
          document.getElementById("avgLatVal").textContent = "0 ms";
          document.getElementById("rtfVal").textContent = "0.000";
          partialMode = isRunning ? "listening" : "initial";
          resetPartialDock();
          renderAll();
          showToast(t("toastSessionCleared"));
        }
      };
      ws.onclose = () => setTimeout(connectWS, 1500);
    }

    function updateVisualizer(rms) {
      const pct = Math.round(Math.min(rms * 100, 100));
      document.getElementById("eqPct").textContent = `${pct}%`;
      const bars = eqContainer.children;
      for (let i = 0; i < bars.length; i++) {
        const jitter = rms > 0.02 ? (0.85 + Math.random() * 0.3) : 1.0;
        const h = Math.min(100, Math.max(12, pct * barMultipliers[i] * jitter));
        bars[i].style.height = `${h}%`;
        if (pct > 65) {
          bars[i].style.backgroundColor = "#059669";
        } else if (pct > 12) {
          bars[i].style.backgroundColor = "#0284c7";
        } else {
          bars[i].style.backgroundColor = "#cbd5e1";
        }
      }
    }

    function syncRunningState(stateLabel) {
      currentServerState = stateLabel || "Idle";
      const mappedStatus = t("statusMap")[currentServerState] || currentServerState;
      document.getElementById("statusVal").textContent = mappedStatus;

      const dot = document.getElementById("statusDot");
      dot.classList.toggle("live", isRunning);

      const btn = document.getElementById("recordBtn");
      if (isRunning) {
        btn.textContent = t("stopRecord");
        btn.className = "btn btn-record-stop";
      } else {
        btn.textContent = t("startRecord");
        btn.className = "btn btn-record-start";
      }
    }

    function refreshPartialDockText() {
      const dock = document.getElementById("partialDock");
      if (partialMode === "active" && lastPartialRawText) {
        dock.classList.add("active-speech");
        document.getElementById("partialText").textContent = "🎙️ " + lastPartialRawText + " ...";
      } else {
        dock.classList.remove("active-speech");
        if (partialMode === "listening") {
          document.getElementById("partialText").textContent = t("partialListening");
        } else if (partialMode === "stopped") {
          document.getElementById("partialText").textContent = t("partialStopped");
        } else {
          document.getElementById("partialText").textContent = t("partialInitial");
        }
        document.getElementById("partialMeta").textContent = "";
      }
    }

    function resetPartialDock() {
      lastPartialRawText = "";
      partialMode = isRunning ? "listening" : (quotes.length ? "stopped" : "initial");
      refreshPartialDockText();
    }

    function populateMics(mics, selected) {
      const sel = document.getElementById("micSelect");
      const defaultMic = (mics || []).find(m => m.is_default);
      const defaultLabel = defaultMic
        ? t("defaultMicWithDev")(defaultMic.name)
        : t("defaultMicGeneric");
      let html = `<option value="default" ${selected === null || selected === undefined ? "selected" : ""}>${defaultLabel}</option>`;
      (mics || []).forEach(m => {
        const isSel = selected === m.index ? "selected" : "";
        html += `<option value="${m.index}" ${isSel}>[${m.index}] ${m.name}</option>`;
      });
      sel.innerHTML = html;
    }

    function refreshMics() {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ action: "refresh_mics" }));
      }
    }

    function toggleSettings() {
      document.getElementById("settingsDrawer").classList.toggle("open");
    }

    function openMobileModal() {
      document.getElementById("mobileModal").classList.add("open");
    }
    function closeMobileModal(e) {
      if (e.target.id === "mobileModal") {
        document.getElementById("mobileModal").classList.remove("open");
      }
    }
    function copyMobileUrl() {
      const url = document.getElementById("mobileUrlText").textContent;
      navigator.clipboard.writeText(url);
      showToast(t("toastUrlCopied"));
    }

    function toggleRecording() {
      ws.send(JSON.stringify({ action: isRunning ? "stop" : "start" }));
    }

    function applyConfig() {
      const [backend, model] = document.getElementById("modelSelect").value.split("|");
      const language = document.getElementById("langSelect").value;
      const use_bilingual_prompt = document.getElementById("promptToggle").checked;
      showToast(t("toastConfigUpdating"));
      ws.send(JSON.stringify({ action: "configure", backend, model, language, use_bilingual_prompt }));
    }

    document.getElementById("modelSelect").addEventListener("change", applyConfig);
    document.getElementById("langSelect").addEventListener("change", applyConfig);
    document.getElementById("promptToggle").addEventListener("change", applyConfig);
    document.getElementById("micSelect").addEventListener("change", (e) => {
      cachedSelectedMic = e.target.value === "default" ? null : Number(e.target.value);
      showToast(t("toastMicSwitching"));
      ws.send(JSON.stringify({ action: "set_mic", device_index: e.target.value }));
    });

    function toggleHotQuoteById(id) {
      ws.send(JSON.stringify({ action: "hot_quote", id }));
    }

    function quickHotQuote() {
      if (!quotes.length) return showToast(t("toastNoQuoteToTag"));
      ws.send(JSON.stringify({ action: "hot_quote" }));
    }

    function confirmClearSession() {
      if (!quotes.length) return;
      if (confirm(t("confirmClear"))) {
        ws.send(JSON.stringify({ action: "clear" }));
      }
    }

    function setCategoryFilter(cat) {
      activeCategory = cat;
      document.querySelectorAll(".pill-btn").forEach(btn => {
        btn.classList.toggle("active", btn.dataset.filter === cat);
      });
      renderQuotes();
    }

    function setTermFilter(term) {
      activeTerm = activeTerm === term ? null : term;
      const bar = document.getElementById("activeTermBar");
      if (activeTerm) {
        document.getElementById("activeTermLabel").textContent = t("activeTermPrefix")(activeTerm);
        bar.classList.add("show");
      } else {
        bar.classList.remove("show");
      }
      renderAll();
    }

    function onSearchChange() {
      searchQuery = document.getElementById("searchInput").value.trim().toLowerCase();
      document.getElementById("clearSearchBtn").style.display = searchQuery ? "block" : "none";
      renderQuotes();
    }

    function clearSearch() {
      document.getElementById("searchInput").value = "";
      searchQuery = "";
      document.getElementById("clearSearchBtn").style.display = "none";
      renderQuotes();
    }

    function startEditQuote(id) {
      editingId = id;
      renderQuotes();
    }

    function cancelEditQuote() {
      editingId = null;
      renderQuotes();
    }

    function saveEditQuote(id) {
      const box = document.getElementById(`editArea-${id}`);
      if (!box) return;
      const updated = box.value.trim();
      if (updated) {
        ws.send(JSON.stringify({ action: "edit_quote", id, text: updated }));
      }
    }

    function copySingleQuote(id) {
      const q = quotes.find(item => item.id === id);
      if (!q) return;
      const speaker = document.getElementById("speakerName").value || t("fallbackSpeaker");
      const formatted = `"${q.text}" — ${speaker} (${q.timestamp} ${t("tzSuffix")})`;
      navigator.clipboard.writeText(formatted);
      showToast(t("toastQuoteCopied")(id));
    }

    // Clickable <mark> inside quotes also filters by that term
    quotesListEl.addEventListener("click", (e) => {
      const markEl = e.target.closest("mark.kw");
      if (markEl && markEl.dataset.term) {
        setTermFilter(markEl.dataset.term);
      }
    });

    document.addEventListener("keydown", (e) => {
      if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) {
        if (e.key === "Escape") document.activeElement.blur();
        return;
      }
      if (e.key === "b" || e.key === "B") {
        e.preventDefault();
        quickHotQuote();
      } else if (e.key === "Escape") {
        if (activeTerm) setTermFilter(null);
        if (searchQuery) clearSearch();
      }
    });

    function updateCounters() {
      const totalWords = quotes.reduce((acc, q) => {
        const w = q.text.trim().split(/\s+/).filter(Boolean).length;
        return acc + w;
      }, 0);
      const hotCount = quotes.filter(q => q.hot_quote).length;
      document.getElementById("quoteCountVal").textContent = quotes.length;
      document.getElementById("wordCountVal").textContent = totalWords;
      document.getElementById("hotCountVal").textContent = hotCount;
    }

    function renderQuotes() {
      const filtered = quotes.filter(q => {
        if (activeCategory === "hot" && !q.hot_quote) return false;
        if (activeCategory === "fact" && !(q.entities || []).some(e => e.kind === "fact" || e.category.includes("Pasal"))) return false;
        if (activeCategory === "en" && !(q.entities || []).some(e => e.kind === "en" || e.category.includes("(EN)"))) return false;
        if (activeCategory === "id" && !(q.entities || []).some(e => e.kind === "id" || e.category.includes("(ID)"))) return false;
        if (activeTerm && !(q.entities || []).some(e => e.term === activeTerm)) return false;
        if (searchQuery && !q.text.toLowerCase().includes(searchQuery)) return false;
        return true;
      });

      if (!filtered.length) {
        quotesListEl.innerHTML = `
          <div class="empty-state">
            <div class="empty-icon">🎙️</div>
            <h3>${quotes.length ? t("emptyNoMatchTitle") : t("emptyInitialTitle")}</h3>
            <p>${quotes.length ? t("emptyNoMatchDesc") : t("emptyInitialDesc")}</p>
          </div>
        `;
        return;
      }

      quotesListEl.innerHTML = filtered.map(q => {
        const isEditing = editingId === q.id;
        return `
          <article class="quote-card ${q.hot_quote ? "hot" : ""}">
            <div class="quote-header">
              <div class="quote-meta">
                <span class="q-num">#${q.id}</span>
                <span>🕒 ${q.timestamp}</span>
                <span>• ${q.audio_s}${t("audioSecSuffix")}</span>
                <span>• ⚡ ${q.latency_ms} ms</span>
                <span>• RTF ${q.rtf}</span>
                ${q.edited ? `<span class="edited-tag">${t("editedBadge")}</span>` : ""}
              </div>
              <div class="quote-actions">
                <button class="q-btn" onclick="copySingleQuote(${q.id})" title="${t("copyBtnTitle")}">${t("copyBtn")}</button>
                <button class="q-btn" onclick="startEditQuote(${q.id})" title="${t("editBtnTitle")}">${t("editBtn")}</button>
                <button class="q-btn ${q.hot_quote ? "hot-active" : ""}" onclick="toggleHotQuoteById(${q.id})">
                  ${q.hot_quote ? t("hotActiveBtn") : t("hotInactiveBtn")}
                </button>
              </div>
            </div>
            ${
              isEditing
                ? `<div class="edit-box">
                     <textarea id="editArea-${q.id}">${q.text}</textarea>
                     <div class="edit-actions">
                       <button class="q-btn" onclick="cancelEditQuote()">${t("cancelBtn")}</button>
                       <button class="q-btn" style="background:var(--primary);color:#fff;border-color:var(--primary)" onclick="saveEditQuote(${q.id})">${t("saveChangesBtn")}</button>
                     </div>
                   </div>`
                : `<div class="quote-body">“${localizeQuoteHtml(q.html)}”</div>`
            }
          </article>
        `;
      }).join("");
    }

    function renderFacts() {
      const counts = {};
      quotes.forEach(q => {
        (q.entities || []).forEach(ent => {
          const key = `${ent.term}|${ent.category}|${ent.kind || ""}`;
          counts[key] = (counts[key] || 0) + 1;
        });
      });
      const sorted = Object.entries(counts).sort((a, b) => b[1] - a[1]);
      document.getElementById("factCount").textContent = sorted.length;

      const container = document.getElementById("factList");
      if (!sorted.length) {
        container.innerHTML = `
          <div style="text-align:center;padding:28px 12px;color:var(--text-muted);font-size:0.82rem;line-height:1.5">
            ${t("emptyFactsDesc")}
          </div>
        `;
        return;
      }

      container.innerHTML = sorted.map(([key, count]) => {
        const [term, rawCat, kind] = key.split("|");
        const displayCat = translateCategory(rawCat, kind);
        const isSelected = activeTerm === term;
        const safeTermJs = term.replace(/'/g, "\\'");
        return `
          <button class="fact-chip ${isSelected ? "selected" : ""}" onclick="setTermFilter('${safeTermJs}')" title="${t("factChipTitle")}">
            <div>
              <div class="fact-term">${term}</div>
              <div class="fact-cat">${displayCat}</div>
            </div>
            <span class="count-pill">${count}x</span>
          </button>
        `;
      }).join("");
    }

    function renderAll() {
      updateCounters();
      renderQuotes();
      renderFacts();
    }

    function downloadFile(filename, content) {
      const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = filename;
      a.click();
    }

    function exportNewsDraft() {
      if (!quotes.length) return showToast(t("toastNoExportMd"));
      const speaker = document.getElementById("speakerName").value || t("fallbackSpeaker");
      const facts = [...new Set(quotes.flatMap(q => (q.entities || []).map(e => e.term)))];
      const hot = quotes.filter(q => q.hot_quote);

      let md = `${t("mdHeading")}\n`;
      md += `- **${t("mdSpeaker")}:** ${speaker}\n`;
      md += `- **${t("mdTime")}:** ${new Date().toLocaleString(t("mdLocale"))}\n`;
      md += `- **${t("mdEntities")}:** ${facts.join(", ") || "-"}\n\n`;

      md += `${t("mdHotHeading")}\n`;
      if (hot.length) {
        hot.forEach(q => { md += `> "${q.text}" — *${speaker} (${q.timestamp} ${t("tzSuffix")})*\n\n`; });
      } else {
        md += `${t("mdNoHot")}\n\n`;
      }

      md += `${t("mdFullHeading")}\n`;
      quotes.forEach(q => {
        md += `- **[${q.timestamp}]** ${q.hot_quote ? "★ " : ""}"${q.text}" *(Latency: ${q.latency_ms} ms, RTF: ${q.rtf})*\n`;
      });
      downloadFile(`kutip-ai-rilis-${Date.now()}.md`, md);
      showToast(t("toastExportMdDone"));
    }

    function exportPlainText() {
      if (!quotes.length) return showToast(t("toastNoExportWer"));
      const txt = quotes.map(q => q.text).join("\n");
      downloadFile(`kutip-ai-wer-${Date.now()}.txt`, txt);
      showToast(t("toastExportWerDone"));
    }

    // Initialize saved UI language immediately before WebSocket connects
    applyUILanguage(false);
    connectWS();
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
