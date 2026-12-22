# Notes

- soundfile loads file within 1-5ms except m4a & webm (audio recorded using web UI would be in webm), while ffmpeg can process anything but is slightly slower than soundfile, so combination would be the best fit for latency and coverage.
- Converting low sampling rate audio like call audio, which is typically 8kHz sampled, would not gain quality when resampled to 16kHz mono, which should be a known caveat.
- Chose `silero-vad` over custom DSP heuristics (or WebRTC VAD) for Voice Activity Detection to avoid brittle hand-tuned thresholds while reliably separating real speech from background noise, dial tones, and music within our latency budget.