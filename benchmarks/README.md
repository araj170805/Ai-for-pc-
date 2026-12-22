# SkyPilot AI Benchmarks

No benchmark results have been recorded yet because the live perception (`MSS` + `OpenCV`), local voice (`faster-whisper`), Gemini multimodal inference, and PyAutoGUI execution loops are intentionally deferred beyond the project foundation milestone.

## Planned Measurement Methodology

When live loops are implemented, benchmarks in this directory will measure real wall-clock timings via `time.perf_counter()` and `app.monitoring.metrics.MetricsCollector`:

1. **Frame Capture & Change Detection Latency (`OBSERVE`)**:
   - Capture time per frame (ms) at target `SCREEN_CAPTURE_FPS`.
   - OpenCV grayscale downsample + `absdiff` time (ms).
   - Percentage of static frames filtered locally before reaching `INFER`.
2. **Local Voice Transcription Latency (`LISTEN`)**:
   - End-of-speech to final transcript latency (ms) for CPU (`int8`) vs optional CUDA (`float16`).
3. **API Payload Compression (`INFER` Pre-flight)**:
   - Raw frame byte size vs resized/JPEG-compressed byte size from `prepare_image_for_api`.
   - Real provider-reported `usage_metadata` prompt/output token counts (never estimated).
4. **End-to-End Dry-Run Validation (`EXECUTE` Gate)**:
   - Command schema + `ActionValidator` latency (ms) under simulated stale-version and expired-age cases.

> **Engineering Rule**: Never commit synthetic, extrapolated, or fabricated benchmark numbers. Every reported metric must originate from a reproducible script stored in `benchmarks/` against real measured runs.
