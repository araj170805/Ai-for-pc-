# Phase 2 Design — Local Voice Perception Engine (`LISTEN`)

## 1. Objective & Scope

Phase 2 implements the **local-first, privacy-preserving voice perception pipeline** (`LISTEN`) for **SkyPilot AI** on Windows 11. It captures microphone audio only on explicit user activation, buffers bounded audio blocks off the `asyncio` event loop, segments spoken utterances via local Voice Activity Detection (VAD), transcribes speech locally with `faster-whisper` (CPU `int8` default with optional CUDA `float16` fallback), validates transcripts against noise/hallucination/duplicate rules, and updates `SharedState.intent_version` via `IntentManager`.

**Strict Phase 2 Boundaries**:
- **No Cloud Audio / No Gemini API**: All VAD and STT execute locally; zero audio leaves the machine.
- **No Desktop Execution**: Transcripts only update `SharedState` / `TranscriptEvent`; mouse and keyboard executors remain disabled and untouched.
- **Explicit Activation Only**: `AUDIO_ENABLED` defaults to `false`; the microphone never opens silently at startup or during default `pytest` runs.

---

## 2. End-to-End Architecture & Data Flow

```mermaid
flowchart TD
    Mic["Windows Microphone (sounddevice InputStream)"] -->|"Explicit AUDIO_ENABLED=true"| Callback["Non-Blocking Audio Callback"]
    Callback -->|"Bounded AudioFrameBuffer (drop-oldest, max=AUDIO_QUEUE_SIZE)"| Worker["Async Consumer / Audio Processing"]

    Worker -->|"32ms PCM Float32/Int16 blocks"| VAD["VoiceActivityDetector (Silero ONNX / WebRTC VAD)"]
    VAD -->|"Speech probability + hysteresis"| Segmenter["SpeechSegmenter (pre-roll, min-speech, silence, max-segment)"]

    Segmenter -->|"Bounded SpeechSegment (<= VAD_MAX_SEGMENT_DURATION_MS)"| STT["SpeechTranscriber (faster-whisper via worker thread)"]
    STT -->|"CPU int8 default / optional CUDA float16"| Validate["Transcript Validation & Dedup Guard"]

    Validate -->|"Empty / noise / hallucination / duplicate"| Discard["Drop & Increment Reject Counter"]
    Validate -->|"Valid new instruction"| Intent["IntentManager.submit_instruction()"]
    Intent -->|"intent_version++ & intent_changed_event.set()"| State["SharedState & Bounded AsyncEventBus"]
```

---

## 3. Component Design (`app/perception/audio.py`)

| Component | Responsibility |
| :--- | :--- |
| `AudioDeviceInfo` | Metadata for discovered input audio devices (`index`, `name`, `max_input_channels`, `default_samplerate`, `is_default`). |
| `AudioFrame` | Immutable captured audio block (`frame_id`, `samples` mono float32, `sample_rate`, `channels`, `captured_at_ns`, `capture_latency_ms`). |
| `AudioFrameBuffer` | Thread-safe bounded ring/queue (`threading.Lock` + `collections.deque(maxlen=...)`) bridging the PortAudio callback thread to the `asyncio` event loop via `loop.call_soon_threadsafe()`. Tracks `dropped_blocks` and `total_received`. |
| `VoiceActivityDetector` | Local non-amplitude-only VAD supporting `silero` (Silero VAD ONNX via `onnxruntime`, zero PyTorch dependency), `webrtc` (`webrtcvad-wheels`), or `auto` (prefers Silero ONNX, falls back to WebRTC VAD). |
| `SpeechSegment` | Bounded spoken utterance (`segment_id`, `audio` float32, `sample_rate`, `started_at_ns`, `ended_at_ns`, `duration_ms`, `speech_ratio`). |
| `SpeechSegmenter` | Stateful VAD state machine enforcing `pre_roll_ms`, `min_speech_duration_ms`, `silence_duration_ms`, `post_roll_ms`, and `max_segment_duration_ms`. |
| `SpeechTranscriber` | Lazy-loaded `faster-whisper` wrapper running transcription on a single dedicated worker thread (`ThreadPoolExecutor(max_workers=1)`), supporting CPU `int8` default, optional CUDA `float16` with automatic CPU fallback, hallucination/silence filtering, and clean resource release. |
| `AudioObserver` | Coordinates explicit activation, `sounddevice.InputStream` lifecycle, bounded buffering, VAD segmentation, local transcription, transcript deduplication, `IntentManager` + `AsyncEventBus` emission, and `AudioObserverStats`. |
| `VoiceListener` | Retained backward-compatible facade wrapping `AudioObserver` and `resolve_whisper_runtime()` so Phase 1/foundation contracts remain intact. |

---

## 4. Concurrency & Threading Model

```mermaid
sequenceDiagram
    participant PortAudio as "PortAudio Audio Thread"
    participant Buffer as "AudioFrameBuffer (threading.Lock)"
    participant Loop as "Asyncio Event Loop (AudioObserver)"
    participant STTWorker as "Whisper Worker Thread (max_workers=1)"
    participant State as "SharedState (asyncio.Lock)"

    PortAudio->>Buffer: push_threadsafe(AudioFrame)
    Buffer-->>Loop: call_soon_threadsafe(event.set)
    Loop->>Buffer: pop_all() / get(timeout)
    Loop->>Loop: VoiceActivityDetector + SpeechSegmenter
    Loop->>STTWorker: run_in_executor(transcribe, SpeechSegment)
    STTWorker-->>Loop: TranscriptResult (text, language, latency_ms)
    Loop->>Loop: validate_transcript & duplicate check
    Loop->>State: IntentManager.submit_instruction() -> intent_version++
```

### Key Concurrency Guarantees
1. **Audio Callback Minimalism**: The `sounddevice` callback performs zero memory allocation beyond copying the incoming slice, zero disk IO, zero VAD inference, and zero Whisper calls. It pushes an `AudioFrame` into `AudioFrameBuffer` under a short `threading.Lock` and wakes `asyncio` via `loop.call_soon_threadsafe`.
2. **Bounded Memory**:
   - `AudioFrameBuffer` caps queued blocks at `AUDIO_QUEUE_SIZE` (default `128` blocks = `~4.1 s` at `32 ms` blocks), dropping oldest blocks under saturation and incrementing `dropped_blocks`.
   - `SpeechSegmenter` caps in-flight utterance accumulation at `VAD_MAX_SEGMENT_DURATION_MS` (default `15000 ms`), flushing or finalizing bounded segments so raw audio is never retained indefinitely.
   - Completed segments are released immediately after transcription.
3. **Non-Blocking STT**: `faster-whisper` runs inside a single-worker `ThreadPoolExecutor` so CTranslate2 inference never stalls `ScreenObserver` or `asyncio` heartbeats.
4. **Safe Shutdown & Cancellation**: `AudioObserver.close()` stops and closes the `sounddevice` stream first, signals the consumer loop, shields cleanup, and shuts down the STT executor cleanly.

---

## 5. VAD & Segmentation State Machine

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> IN_SPEECH: "VAD speech_prob >= VAD_THRESHOLD (prepend pre_roll buffer)"
    IN_SPEECH --> IN_SPEECH: "speech detected (reset silence counter; flush if >= max_segment_ms)"
    IN_SPEECH --> TRAILING_SILENCE: "non-speech block"
    TRAILING_SILENCE --> IN_SPEECH: "speech resumes before silence_duration_ms"
    TRAILING_SILENCE --> IDLE: "silence >= silence_duration_ms -> emit segment if speech_ms >= min_speech_ms else discard noise"
```

- **Why not raw amplitude thresholding?** Amplitude thresholding triggers on keyboard clicks, fan hum, and desk bumps. Silero VAD ONNX evaluates spectral/temporal speech likelihood with recurrent state, while WebRTC VAD provides a lightweight C GMM fallback.
- **Anti-clipping & Anti-noise**:
  - `VAD_PRE_ROLL_MS` (`300 ms`) retains recent audio preceding speech onset so initial syllables ("Click...", "Open...") are preserved.
  - `VAD_POST_ROLL_MS` (`150 ms`) and `VAD_SILENCE_DURATION_MS` (`600 ms`) bridge natural word pauses.
  - `VAD_MIN_SPEECH_DURATION_MS` (`250 ms`) rejects transient clicks or coughs before Whisper ever runs.

---

## 6. Local STT (`faster-whisper`) & Hallucination Protection

1. **Lazy Initialization**: `WhisperModel` is constructed only on the first speech segment (or explicit `initialize()`), never at import time or during `--check-config`.
2. **CPU Fallback**: `WHISPER_DEVICE=auto` resolves to `("cuda", "float16")` only when `ctranslate2.get_cuda_device_count() > 0` and CUDA initialization succeeds; otherwise it falls back seamlessly to `("cpu", "int8")`.
3. **Model Weights Notice**: Downloading HuggingFace weights (`base` ~145 MB) occurs only when `faster-whisper` initializes a non-cached model online; `WHISPER_LOCAL_FILES_ONLY=true` prevents unexpected network downloads.
4. **Silence / Hallucination Filtering**:
   - Segments with empty text, excessive `no_speech_prob` (`>= 0.85`), low `avg_logprob`, or known Whisper silence hallucinations (e.g., `"thank you."`, `"thanks for watching"`, `"..."` on near-silent segments) are rejected before touching `SharedState`.
   - Duplicate consecutive transcripts within a short window (or matching normalized active intent) do not bump `intent_version`.

---

## 7. Configuration & Dependency Risks

### New / Updated Settings (`AppSettings`)
- `AUDIO_ENABLED=false` (explicit mic activation required)
- `AUDIO_DEVICE_ID=` (optional device index or name substring)
- `AUDIO_SAMPLE_RATE=16000`, `AUDIO_CHANNELS=1` (already present)
- `AUDIO_BLOCK_DURATION_MS=32` (`512` samples at 16 kHz — native Silero VAD window)
- `AUDIO_QUEUE_SIZE=128`
- `VAD_ENABLED=true`, `VAD_BACKEND=auto`, `VAD_THRESHOLD=0.5`
- `VAD_MIN_SPEECH_DURATION_MS=250`, `VAD_SILENCE_DURATION_MS=600`, `VAD_MAX_SEGMENT_DURATION_MS=15000`, `VAD_PRE_ROLL_MS=300`, `VAD_POST_ROLL_MS=150`
- `WHISPER_MODEL=base` (also accepts `WHISPER_MODEL_SIZE` alias), `WHISPER_DEVICE=auto`, `WHISPER_COMPUTE_TYPE=auto`, `WHISPER_LANGUAGE=`, `WHISPER_LOCAL_FILES_ONLY=false`

### Evaluated Dependency Risks
- **`silero-vad` PyPI package**: Requires `torch` and `torchaudio` (~2.5 GB). **Mitigated** by using `faster-whisper`'s bundled Silero VAD ONNX model via `onnxruntime` (already a `faster-whisper` dependency, zero PyTorch required) + `webrtcvad-wheels` (`0.1 MB`, zero runtime dependencies).
- **`sounddevice` on Windows 11**: Bundles PortAudio DLL inside the wheel; requires Windows Microphone privacy permission enabled for desktop apps. Missing/blocked devices raise `AudioDeviceError` / `AudioCaptureError` cleanly.
- **`ctranslate2` CUDA DLLs on Windows**: If `WHISPER_DEVICE=cuda` or `auto` encounters missing cuBLAS/cuDNN DLLs at runtime despite an NVIDIA GPU, `SpeechTranscriber` catches the initialization error and falls back cleanly to CPU `int8` (when `auto`).
