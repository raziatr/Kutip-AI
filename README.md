# 🎙️ KUTIP.AI — Real-Time Bilingual (ID–EN) Journalist ASR

**KUTIP.AI** adalah aplikasi *Real-Time Speech Recognition* berbasis inferensi lokal yang dirancang untuk membantu wartawan menangkap kutipan pejabat, saksi, atau kuasa hukum seusai sidang pengadilan (*doorstop interview*).

Proyek ini dikembangkan untuk memenuhi Final Project mata kuliah **COMP6822001 — Speech Recognition** di BINUS University, dengan menggunakan (`mlx-whisper`) serta dukungan *fallback* CPU (`faster-whisper int8`).

---

## Fitur Utama

1. **True Real-Time Streaming & Partial Transcription:**
   Menangkap aliran mikrofon secara kontinu (`16 kHz`, blok `32 ms` + *pre-roll buffer* `~320 ms`), memfilter keheningan dengan **Silero Neural VAD**, dan menampilkan *partial transcription* setiap **0,5 detik** selagi narasumber masih berbicara tanpa harus menunggu rekaman berhenti.
2. **Bilingual Code-Switching (Indonesia + English) & Legal Fact Highlighter:**
   Menyorot otomatis 3 kategori penting di layar:
   - **Biru (`Hukum ID`):** Kosakata persidangan Indonesia (*dakwaan, eksepsi, pleidoi, gratifikasi, saksi mahkota*, dll.).
   - **Ungu (`Istilah EN`):** Istilah hukum/pers bahasa Inggris (*due process of law, money laundering, obstruction of justice, strong evidence, freezing asset, no comment*, dll.).
   - **Merah (`Pasal & Angka`):** Deteksi otomatis penyebutan Pasal/Article, nominal uang (Rupiah/USD), dan tuntutan masa hukuman penjara.
3. **Interactive Editorial UI, Bilingual Switcher (`ID` / `EN`) & iPhone View:**
   Antarmuka web bertema terang dengan pemilih bahasa tampilan (`🇮🇩 ID` | `🇬🇧 EN`), penanda **★ Hot Quote** (pintasan tombol `B`), koreksi kutipan langsung (*inline edit*), salin kutipan sekali klik, filter kategori interaktif, pencarian kata *real-time*, pemilih & *refresh* mikrofon, serta akses layar pantau melalui Safari iPhone pada jaringan Wi-Fi/Hotspot lokal yang sama.
4. **Built-in Quantitative Evaluation Telemetry & Automated Experiment Suite:**
   Menampilkan *Inference Latency (ms)* dan *Real-Time Factor (RTF)* secara langsung, dilengkapi ekspor rilis berita (`.md`), ekspor teks uji WER (`.txt`), skrip `evaluate_wer.py`, serta skrip otomatisasi eksperimen multi-kondisi `run_experiment.py`.

---

## Cara Menjalankan Aplikasi

1. Pasang dependensi sistem (cukup satu kali):
   ```bash
   brew install portaudio ffmpeg python@3.11
   ```

2. Buat *virtual environment*, pasang dependensi Python, dan jalankan server lokal:
   ```bash
   /opt/homebrew/bin/python3.11 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ./.venv/bin/python app.py
   ```

3. Buka aplikasi di browser:
   - **Di MacBook:** Buka `http://127.0.0.1:8000`
   - **Di Safari iPhone:** Hubungkan MacBook dan iPhone ke *Personal Hotspot* atau Wi-Fi rumah yang sama, klik tombol **`📱 Layar iPhone`** di aplikasi, lalu buka `http://<IP-Lokal-MacBook>:8000` di Safari iPhone.

4. Pintasan Keyboard:
   - `B` : Tandai kutipan terakhir sebagai **★ Hot Quote**
   - `Esc` : Keluar dari kolom ketik / riset filter istilah & pencarian aktif

---

## Cara Menjalankan Eksperimen Teknis (Bab 5 Technical Report)

### A. Eksperimen Otomatis 4 Skenario (`run_experiment.py`)
Jalankan:
```bash
./.venv/bin/python run_experiment.py
```
Skrip akan menguji *Baseline (Clean Speech)*, *E1 (Tanpa Domain Prompt)*, *E2 (Crowd Noise SNR 8 dB)*, dan *E3 (Model Ringan Base-MLX)*, lalu menyimpan tabel hasil lengkap ke file `hasil_eksperimen_bab5.md`.

### B. Evaluasi Manual Satu Sesi Live (`evaluate_wer.py`)
Untuk menguji satu hasil unduhan tombol **`📊 Uji WER (.txt)`** terhadap `referensi.txt`:
```bash
./.venv/bin/python evaluate_wer.py --ref referensi.txt --hyp kutip-ai-wer-xxxx.txt
```