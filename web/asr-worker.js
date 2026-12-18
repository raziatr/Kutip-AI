import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3";

// Always load ONNX models directly from Hugging Face Hub & browser Cache Storage
env.allowLocalModels = false;
env.useBrowserCache = true;

const SAMPLE_RATE = 16000;

const DEFAULT_BILINGUAL_PROMPT =
  "Wawancara pers wartawan seusai sidang dalam Bahasa Indonesia dan English: " +
  "Kami menghormati due process of law dalam perkara dakwaan gratifikasi, suap, " +
  "dan money laundering ini. Tidak ada obstruction of justice, abuse of power, " +
  "maupun conflict of interest. Tim kuasa hukum menyiapkan eksepsi, pleidoi, " +
  "judicial review, serta official statement terkait freezing asset dan strong evidence.";

const HALLUCINATION_PHRASES = new Set([
  "terima kasih",
  "terima kasih.",
  "terima kasih telah menonton",
  "terima kasih sudah menonton",
  "terima kasih kerana menonton",
  "thank you",
  "thank you.",
  "thanks for watching",
  "thank you for watching",
  "subtitles by",
  "amara.org",
  "you",
  "...",
  "musik",
  "[musik]",
  "[music]",
  "(musik)",
  "(music)",
]);

let transcriber = null;
let loadedModelId = null;
let activeDevice = "wasm";
let isLoading = false;

async function detectWebGPU() {
  try {
    if (!self.navigator || !self.navigator.gpu) return false;
    const adapter = await self.navigator.gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

async function createPipelineWithFallback(modelId, preferWebGPU) {
  const progress_callback = (info) => {
    self.postMessage({
      type: "progress",
      status: info.status || "progress",
      file: info.file || "",
      progress: typeof info.progress === "number" ? info.progress : null,
      loaded: info.loaded || 0,
      total: info.total || 0,
    });
  };

  if (preferWebGPU) {
    try {
      const pipe = await pipeline("automatic-speech-recognition", modelId, {
        device: "webgpu",
        dtype: {
          encoder_model: "fp32",
          decoder_model_merged: "q4",
        },
        progress_callback,
      });
      activeDevice = "webgpu";
      return pipe;
    } catch (webgpuErr) {
      self.postMessage({
        type: "info",
        message: `WebGPU fallback to WASM: ${webgpuErr?.message || webgpuErr}`,
      });
    }
  }

  // Universal fallback: WebAssembly (WASM) quantized q8 — runs on all desktop & mobile browsers
  const pipe = await pipeline("automatic-speech-recognition", modelId, {
    device: "wasm",
    dtype: "q8",
    progress_callback,
  });
  activeDevice = "wasm";
  return pipe;
}

async function loadModel(modelId) {
  if (transcriber && loadedModelId === modelId) {
    self.postMessage({
      type: "ready",
      model: loadedModelId,
      device: activeDevice,
    });
    return;
  }

  if (isLoading) return;
  isLoading = true;

  try {
    if (transcriber && typeof transcriber.dispose === "function") {
      try {
        await transcriber.dispose();
      } catch {
        // ignore dispose errors
      }
      transcriber = null;
      loadedModelId = null;
    }

    const hasWebGPU = await detectWebGPU();
    self.postMessage({
      type: "loading_start",
      model: modelId,
      targetDevice: hasWebGPU ? "webgpu" : "wasm",
    });

    transcriber = await createPipelineWithFallback(modelId, hasWebGPU);
    loadedModelId = modelId;

    // Quick warm-up with 0.5s silence so first real speech is responsive
    try {
      await transcriber(new Float32Array(SAMPLE_RATE / 2), {
        language: "indonesian",
        task: "transcribe",
      });
    } catch {
      // ignore warmup issue
    }

    self.postMessage({
      type: "ready",
      model: loadedModelId,
      device: activeDevice,
    });
  } catch (err) {
    self.postMessage({
      type: "error",
      stage: "load",
      message: err?.message || String(err),
    });
  } finally {
    isLoading = false;
  }
}

function cleanTranscript(raw) {
  let text = (raw || "").trim();
  // Strip common Whisper bracketed sound tags
  text = text.replace(/^\[.*?\]$/g, "").replace(/^\(.*?\)$/g, "").trim();
  if (!text) return "";

  const lower = text.toLowerCase().replace(/\s+/g, " ").trim();
  if (HALLUCINATION_PHRASES.has(lower)) return "";
  if (lower.includes("wawancara pers wartawan seusai sidang")) return "";
  if (/^(?:0+\s*){4,}$/.test(lower)) return "";
  return text;
}

function mapLanguage(langMode) {
  if (langMode === "id") return "indonesian";
  if (langMode === "en") return "english";
  return undefined; // auto bilingual
}

async function runTranscription({ audio, jobId, kind, language, usePrompt }) {
  if (!transcriber) {
    self.postMessage({
      type: "error",
      stage: "transcribe",
      jobId,
      kind,
      message: "Model belum dimuat.",
    });
    return;
  }

  const audioArr = audio instanceof Float32Array ? audio : new Float32Array(audio);
  const audioDurationS = Math.max(audioArr.length / SAMPLE_RATE, 0.001);

  const options = {
    task: "transcribe",
    chunk_length_s: 30,
    stride_length_s: 5,
    return_timestamps: false,
  };

  const mappedLang = mapLanguage(language);
  if (mappedLang) {
    options.language = mappedLang;
  }

  // Optional domain prompt conditioning if supported by tokenizer
  if (usePrompt && transcriber.tokenizer && typeof transcriber.tokenizer.get_prompt_ids === "function") {
    try {
      const promptIds = transcriber.tokenizer.get_prompt_ids(DEFAULT_BILINGUAL_PROMPT, {
        return_tensors: "np",
      });
      if (promptIds) {
        options.prompt_ids = promptIds;
      }
    } catch {
      // Gracefully continue without prompt_ids if version signature differs
    }
  }

  const t0 = performance.now();
  try {
    const out = await transcriber(audioArr, options);
    const procMs = performance.now() - t0;
    const rawText = Array.isArray(out) ? out.map((o) => o.text || "").join(" ") : (out?.text || "");
    const text = cleanTranscript(rawText);
    const rtf = (procMs / 1000) / audioDurationS;

    self.postMessage({
      type: "result",
      jobId,
      kind,
      text,
      audio_s: Number(audioDurationS.toFixed(2)),
      latency_ms: Number(procMs.toFixed(1)),
      rtf: Number(rtf.toFixed(3)),
    });
  } catch (err) {
    // Retry once without prompt_ids if prompt_ids caused tensor mismatch
    if (options.prompt_ids) {
      delete options.prompt_ids;
      try {
        const tRetry = performance.now();
        const out = await transcriber(audioArr, options);
        const procMs = performance.now() - tRetry;
        const rawText = Array.isArray(out) ? out.map((o) => o.text || "").join(" ") : (out?.text || "");
        const text = cleanTranscript(rawText);
        const rtf = (procMs / 1000) / audioDurationS;

        self.postMessage({
          type: "result",
          jobId,
          kind,
          text,
          audio_s: Number(audioDurationS.toFixed(2)),
          latency_ms: Number(procMs.toFixed(1)),
          rtf: Number(rtf.toFixed(3)),
        });
        return;
      } catch (retryErr) {
        self.postMessage({
          type: "error",
          stage: "transcribe",
          jobId,
          kind,
          message: retryErr?.message || String(retryErr),
        });
        return;
      }
    }

    self.postMessage({
      type: "error",
      stage: "transcribe",
      jobId,
      kind,
      message: err?.message || String(err),
    });
  }
}

self.addEventListener("message", async (event) => {
  const msg = event.data || {};
  if (msg.type === "load") {
    await loadModel(msg.model);
  } else if (msg.type === "transcribe") {
    await runTranscription(msg);
  }
});
