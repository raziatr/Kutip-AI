import json
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import jiwer
import numpy as np

from app import (
    FRAME_DURATION_S,
    FRAME_SAMPLES,
    HALLUCINATION_PHRASES,
    MAX_SEGMENT_S,
    MIN_FINAL_AUDIO_S,
    PRE_ROLL_FRAMES,
    SAMPLE_RATE,
    SILENCE_FINALIZE_S,
    LightweightASREngine,
    LocalVAD,
)


def load_audio_16k(file_path: str) -> np.ndarray:
    """Membaca file audio (.m4a, .wav, .mp3) dan mengubahnya ke 16kHz mono float32 via FFmpeg."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-threads", "0",
        "-i", str(file_path),
        "-f", "s16le",
        "-ac", "1",
        "-acodec", "pcm_s16le",
        "-ar", str(SAMPLE_RATE),
        "-",
    ]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_valid_segment(text: str, no_speech_prob: float, mean_rms: float) -> bool:
    """Filter anti-halusinasi yang konsisten dengan pipeline live di app.py."""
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


def stream_transcribe_audio(
    audio_np: np.ndarray,
    vad: LocalVAD,
    asr: LightweightASREngine,
) -> Tuple[str, List[float], List[float]]:
    """Mensimulasikan aliran mikrofon real-time per blok 32 ms melewati Silero VAD + Local ASR."""
    vad.reset()
    pre_roll: List[np.ndarray] = []
    active_frames: List[np.ndarray] = []
    is_speaking = False
    silence_frames = 0

    silence_limit = int(SILENCE_FINALIZE_S / FRAME_DURATION_S)
    max_segment_limit = int(MAX_SEGMENT_S / FRAME_DURATION_S)

    transcripts: List[str] = []
    latencies_ms: List[float] = []
    rtfs: List[float] = []

    padded = np.concatenate([audio_np, np.zeros(int(SAMPLE_RATE * 0.8), dtype=np.float32)])

    for start in range(0, len(padded) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
        frame = padded[start : start + FRAME_SAMPLES]
        speech_detected, _ = vad.is_speech(frame)

        if not is_speaking:
            pre_roll.append(frame)
            if len(pre_roll) > PRE_ROLL_FRAMES:
                pre_roll.pop(0)
            if speech_detected:
                is_speaking = True
                silence_frames = 0
                active_frames = list(pre_roll)
                pre_roll.clear()
        else:
            active_frames.append(frame)
            if speech_detected:
                silence_frames = 0
            else:
                silence_frames += 1

            if silence_frames >= silence_limit or len(active_frames) >= max_segment_limit:
                trim = max(0, silence_frames - 5)
                usable = active_frames[:-trim] if trim and trim < len(active_frames) else active_frames
                seg_audio = np.concatenate(usable).astype(np.float32, copy=False)

                if (len(seg_audio) / SAMPLE_RATE) >= MIN_FINAL_AUDIO_S:
                    mean_rms = float(np.sqrt(np.mean(np.square(seg_audio)) + 1e-12))
                    text, no_speech_prob, lat_ms, rtf = asr.transcribe(seg_audio)
                    if is_valid_segment(text, no_speech_prob, mean_rms):
                        transcripts.append(text.strip())
                        latencies_ms.append(lat_ms)
                        rtfs.append(rtf)

                active_frames = []
                is_speaking = False
                silence_frames = 0

    if active_frames and (len(active_frames) * FRAME_DURATION_S >= MIN_FINAL_AUDIO_S):
        seg_audio = np.concatenate(active_frames).astype(np.float32, copy=False)
        mean_rms = float(np.sqrt(np.mean(np.square(seg_audio)) + 1e-12))
        text, no_speech_prob, lat_ms, rtf = asr.transcribe(seg_audio)
        if is_valid_segment(text, no_speech_prob, mean_rms):
            transcripts.append(text.strip())
            latencies_ms.append(lat_ms)
            rtfs.append(rtf)

    return " ".join(transcripts), latencies_ms, rtfs


def evaluate_subset(
    exp_code: str,
    condition_label: str,
    samples: List[dict],
    audio_cache: Dict[str, np.ndarray],
    vad: LocalVAD,
    asr: LightweightASREngine,
) -> dict:
    refs_norm: List[str] = []
    hyps_norm: List[str] = []
    all_latencies: List[float] = []
    all_rtfs: List[float] = []
    per_clip: List[dict] = []

    print(
        f"\n>>> [{exp_code}] {condition_label} | Model: {asr.active_model_label} | "
        f"Prompt ID+EN: {'Aktif' if asr.use_bilingual_prompt else 'Mati'}"
    )

    for item in samples:
        audio_np = audio_cache[item["id"]]
        hyp_raw, lats, rtfs = stream_transcribe_audio(audio_np, vad, asr)

        ref_n = normalize_text(item["reference"])
        hyp_n = normalize_text(hyp_raw)
        refs_norm.append(ref_n)
        hyps_norm.append(hyp_n)
        all_latencies.extend(lats)
        all_rtfs.extend(rtfs)

        c_out = jiwer.process_words(ref_n, hyp_n)
        c_cer = jiwer.cer(ref_n, hyp_n) * 100
        c_lat = round(float(np.mean(lats)) if lats else 0.0, 1)
        c_rtf = round(float(np.mean(rtfs)) if rtfs else 0.0, 3)

        per_clip.append(
            {
                "id": item["id"],
                "condition": item.get("condition", "clean"),
                "N": c_out.hits + c_out.substitutions + c_out.deletions,
                "S": c_out.substitutions,
                "D": c_out.deletions,
                "I": c_out.insertions,
                "wer": round(c_out.wer * 100, 2),
                "cer": round(c_cer, 2),
                "lat_ms": c_lat,
                "rtf": c_rtf,
                "hyp_raw": hyp_raw,
            }
        )
        print(f"  - [{item['id']}] WER: {c_out.wer * 100:.2f}% | Latency: {c_lat} ms | Output: {hyp_raw}")

    full_ref = " ".join(refs_norm)
    full_hyp = " ".join(hyps_norm)
    word_out = jiwer.process_words(full_ref, full_hyp)
    char_out = jiwer.process_characters(full_ref, full_hyp)

    S = word_out.substitutions
    D = word_out.deletions
    I = word_out.insertions
    N = word_out.hits + S + D

    return {
        "code": exp_code,
        "condition_label": condition_label,
        "model": asr.active_model_label,
        "prompt": "Aktif" if asr.use_bilingual_prompt else "Mati",
        "N": N,
        "S": S,
        "D": D,
        "I": I,
        "wer": round(word_out.wer * 100, 2),
        "cer": round(char_out.cer * 100, 2),
        "avg_latency_ms": round(float(np.mean(all_latencies)) if all_latencies else 0.0, 1),
        "avg_rtf": round(float(np.mean(all_rtfs)) if all_rtfs else 0.0, 3),
        "alignment": jiwer.visualize_alignment(word_out),
        "per_clip": per_clip,
    }


def main():
    manifest_path = Path("test_audio/dataset.json")
    if not manifest_path.exists():
        print("File test_audio/dataset.json belum ditemukan.")
        return

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_samples = data["samples"]

    # Pisahkan sampel berdasarkan kondisi rekaman nyata:
    # Clip 1-3: Clean speech (dengan sedikit filler alami ee/eumm)
    # Clip 4-5: Noisy crowd / press conference background
    clean_samples = [s for s in all_samples if s.get("condition", "clean") == "clean"]
    noisy_samples = [s for s in all_samples if s.get("condition") == "noisy"]

    if not clean_samples:
        clean_samples = all_samples[:3]
    if not noisy_samples and len(all_samples) > 3:
        noisy_samples = all_samples[3:]

    # Muat semua file audio ke memori sekali di awal
    audio_cache: Dict[str, np.ndarray] = {}
    for item in all_samples:
        audio_path = Path(item["audio"])
        if not audio_path.exists():
            raise FileNotFoundError(
                f"File rekaman belum ditemukan: {audio_path}. "
                f"Pastikan clip1.m4a s.d. clip5.m4a sudah ada di dalam folder test_audio/."
            )
        audio_cache[item["id"]] = load_audio_16k(str(audio_path))

    vad = LocalVAD(threshold=0.45)
    asr = LightweightASREngine()
    results: List[dict] = []

    # 1. KONFIGURASI UTAMA: whisper-small-mlx + Prompt Hukum ID+EN Aktif
    asr.configure("mlx", "mlx-community/whisper-small-mlx", "id", True)
    results.append(
        evaluate_subset("Baseline", "Clean Speech (Clip 1-3)", clean_samples, audio_cache, vad, asr)
    )
    if noisy_samples:
        results.append(
            evaluate_subset("E1", "Press Conference Crowd Noise (Clip 4-5)", noisy_samples, audio_cache, vad, asr)
        )

    # 2. EKSPERIMEN E2: Tanpa Domain Prompt ID+EN (Menguji efek prompt pada code-switching)
    asr.configure("mlx", "mlx-community/whisper-small-mlx", "id", False)
    results.append(
        evaluate_subset("E2a", "Clean Tanpa Prompt (Clip 1-3)", clean_samples, audio_cache, vad, asr)
    )
    if noisy_samples:
        results.append(
            evaluate_subset("E2b", "Crowd Noise Tanpa Prompt (Clip 4-5)", noisy_samples, audio_cache, vad, asr)
        )

    # 3. EKSPERIMEN E3: Model Ekstra Ringan whisper-base-mlx (~140 MB) + Prompt Aktif
    asr.configure("mlx", "mlx-community/whisper-base-mlx", "id", True)
    results.append(
        evaluate_subset("E3a", "Clean + Model Base-MLX (Clip 1-3)", clean_samples, audio_cache, vad, asr)
    )
    if noisy_samples:
        results.append(
            evaluate_subset("E3b", "Crowd Noise + Model Base-MLX (Clip 4-5)", noisy_samples, audio_cache, vad, asr)
        )

    # Susun laporan Markdown siap salin untuk Bab 5 Technical Report
    md = [
        "# Hasil Eksperimen Teknis KUTIP.AI (Bab 5 Technical Report)",
        "",
        "## 1. Tabel Perbandingan Utama Antar-Skenario",
        "",
        "| Kode | Kondisi Audio | Model Lokal | Prompt ID+EN | Kata (N) | S | D | I | WER (%) | CER (%) | Avg Latency | Avg RTF |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        md.append(
            f"| **{r['code']}** | {r['condition_label']} | `{r['model']}` | {r['prompt']} | "
            f"{r['N']} | {r['S']} | {r['D']} | {r['I']} | **{r['wer']:.2f}%** | {r['cer']:.2f}% | "
            f"{r['avg_latency_ms']} ms | {r['avg_rtf']:.3f} |"
        )

    # Rincian per klip pada konfigurasi utama (Baseline Clip 1-3 + E1 Clip 4-5)
    primary_clips = results[0]["per_clip"] + (results[1]["per_clip"] if len(results) > 1 and results[1]["code"] == "E1" else [])
    md.extend(
        [
            "",
            "## 2. Rincian Per Klip Audio pada Konfigurasi Utama (`whisper-small-mlx` + Prompt Aktif)",
            "",
            "| ID Sampel | Kondisi Rekaman | Kata (N) | S | D | I | WER (%) | CER (%) | Avg Latency | Avg RTF |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for c in primary_clips:
        cond_badge = "Clean (+Filler)" if c["condition"] == "clean" else "Real Crowd Noise"
        md.append(
            f"| `{c['id']}` | {cond_badge} | {c['N']} | {c['S']} | {c['D']} | {c['I']} | "
            f"**{c['wer']:.2f}%** | {c['cer']:.2f}% | {c['lat_ms']} ms | {c['rtf']:.3f} |"
        )

    md.append("\n## 3. Transkrip Aktual Per Klip (Konfigurasi Utama)\n")
    for c in primary_clips:
        md.append(f"- **`{c['id']}` ({c['condition']}):** {c['hyp_raw']}")

    md.append("\n## 4. Detail Alignment Kata (Bahan Tabel Error Analysis Bab 5)\n")
    for r in results:
        md.append(f"### [{r['code']}] {r['condition_label']} (`{r['model']}`, Prompt {r['prompt']})\n```text\n{r['alignment']}\n```\n")

    Path("hasil_eksperimen_bab5.md").write_text("\n".join(md), encoding="utf-8")
    print("\n" + "=" * 74)
    print("SELESAI! Buka file 'hasil_eksperimen_bab5.md' di VS Code untuk menyalin tabel Bab 5.")
    print("=" * 74)


if __name__ == "__main__":
    main()
