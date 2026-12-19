# Sample audio

We don't ship audio in the repo. Grab a short clip to test against:

- **Mozilla Common Voice** — https://commonvoice.mozilla.org/en/datasets (has speaker
  age/gender labels, useful for sanity-checking and the bonus eval harness).
- Or record yourself: a few seconds of speech, saved as `samples/sample.wav`.

Quick ways to get a `sample.wav`:

```bash
# from any audio/video file you have (needs ffmpeg):
ffmpeg -i input.mp3 -ac 1 -ar 16000 samples/sample.wav

# or record 5 seconds from your mic (macOS, needs ffmpeg + avfoundation):
ffmpeg -f avfoundation -i ":0" -t 5 -ac 1 -ar 16000 samples/sample.wav
```

The test in `tests/test_analyze.py` expects `samples/sample.wav`.
