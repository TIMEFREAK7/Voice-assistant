# Phase 0: try before building

Exit test from the scope doc: **45 of 50 commands usable** on your voice, and Kokoro's voice and
reply speed acceptable to you. A command is *usable* when every slot in `commands.csv` (the app
name, the time, the file words) appears in Whistle's transcript.

## On your Windows laptop (about 20 minutes)

```powershell
cd phase0
py -m venv .venv
.venv\Scripts\pip install cactus-compute "sherpa-onnx==1.13.8" sounddevice soundfile numpy jiwer
$env:CACTUS_TELEMETRY="0"; $env:DO_NOT_TRACK="1"
.venv\Scripts\python record.py mine          # Enter to start, Enter to stop, 50 times
.venv\Scripts\python score.py mine --out results_mine.csv
.venv\Scripts\python score.py mine --no-bias # how much keyword biasing helps you
```

**Or record on the phone** (the app's real target): open https://timefreak7.github.io/checkin-app/record.html
in Chrome, record all 50, tap **Download zip**, move `voice-test.zip` to the laptop (USB or Google Drive,
not WhatsApp), and unzip it here: it creates `mine/01.wav` … `mine/50.wav`. Then run the two `score.py`
lines above.

The first `score.py` run downloads the engine and Whistle (about 20 MB) from Hugging Face.
Record in your normal room, at your normal distance and speed. Don't re-record a command because
Whistle got it wrong: that would bias the score.

Keep `mine/` on the SSD (it's gitignored: this repo is public and the recordings are your voice).
Commit only `results_mine*.csv`. The recordings become the regression set for every later build
and model pack.

### Second engine: Whisper

`score.py --engine whisper` runs OpenAI's Whisper through faster-whisper (no PyTorch). `--model`
picks the size: `tiny`, `base`, `small` (default), `medium`, `large-v3-turbo`. Same keywords, same
pass mark, so the two engines compare like for like.

```powershell
.venv\Scripts\pip install faster-whisper
$env:HF_HOME="models\hf"   # keep model downloads on the SSD (gitignored)
.venv\Scripts\python score.py mine --engine whisper --model base --out results_mine_whisper_base.csv
```

On the SSD (exFAT), `uv venv` fails linking its own Python. Point it at the interpreter directly:
`uv venv .venv --python <tools>\uv\python\cpython-3.12.*\python.exe`.

## Also part of phase 0, with no code

- Play `synth_af/voice_sample_reply.wav` (Kokoro). Is the voice acceptable?
- Install Google's AI Edge Gallery on the OnePlus 13 and try Gemma 4 E2B and E4B: speed and answers.
- Note your laptop's RAM and GPU (Task Manager → Performance). They decide between E2B and E4B on the PC.

## Smoke test result (synthetic voice, not yours)

Kokoro's American voice through Whistle on a 4-core Linux CPU:

| Biasing | Usable | WER | Median latency |
|---|---|---|---|
| on  | 49/50 | 2.3% | 70 ms |
| off | 45/50 | 4.5% | 79 ms |

This proves the pipeline runs. It says nothing about your accent: a clean synthetic voice is the
easy case. "Aadhaar" failed even with biasing ("odd hard card"), so Indian proper nouns are the
first thing to watch in your own run.

### Cactus vs Whisper (Windows' built-in voice, 01-12-2026)

Microsoft David (SAPI, 16 kHz) speaking all 50 commands, biasing on, laptop CPU:

| Engine | Usable | WER | Median latency |
|---|---|---|---|
| Cactus (Whistle) | 42/50 | 7.1% | 229 ms |
| Whisper `base`, beam 5 | 49/50 | 0.6% | 1.1 s |
| Whisper `base`, beam 1 | 49/50 | 0.3% | 1.0 s |
| Whisper `base.en`, beam 5 | 48/50 | 1.6% | 1.2 s |
| Whisper `base.en`, beam 1 | 46/50 | 3.6% | 1.3 s |
| Whisper `small`, beam 5 | 49/50 | 0.6% | 3.7 s |
| Whisper `distil-small.en`, beam 5 | 42/50 | 3.9% | 3.3 s |
| Whisper `distil-small.en`, beam 1 | 40/50 | 4.5% | 3.2 s |

- Whisper hears far better than Cactus ("Chrome", "PepsiCo delay claim", "bank statement"), but
  is 5 to 16 times slower.
- **Use multilingual `base`, `--beam 1`.** Best score, fastest Whisper, and it can later take
  Marathi and Hindi; the `.en` and `distil` models can't.
- Beam size barely changes speed on short commands: Whisper pads every clip to 30 seconds, so
  the encoder's fixed cost dominates. Only a smaller encoder (`tiny`) or a model without the
  padding (Moonshine) would be much faster.
- `distil-small.en` keeps the full `small` encoder, so it is as slow as `small`, and it mostly
  ignored the keyword list (Primavira, Autokad, Larson and Tobrow).

Still a synthetic voice: your own recordings decide. Results in `results_win_*.csv`.
To regenerate the audio (no download):

```powershell
Add-Type -AssemblyName System.Speech; md synth_win -Force | Out-Null
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
Import-Csv commands.csv | % { $s.SetOutputToWaveFile(("$PWD\synth_win\{0:D2}.wav" -f [int]$_.id), $fmt); $s.Speak($_.text) }
$s.SetOutputToNull()
```

## Findings for the build

- **Needle and Whistle on Windows and Android:** release 4.x ships `windows-x86_64`,
  `windows-arm64` and `android-arm64`, but only as a static `libcactus.a` plus a C header
  (`cactus.h`). There are no Kotlin bindings, so the app needs its own JNI glue.
- **Telemetry:** only the Python wrapper (`cactus/_telemetry.py`) sends usage counts, and it stops
  when `CACTUS_TELEMETRY=0` or `DO_NOT_TRACK` is set. The Linux native engine contains no URLs and
  imports no socket calls. The Windows and Android binaries are unchecked.
- **Kokoro:** use sherpa-onnx 1.13.8. 2.0.x requires a lexicon for Kokoro, and the multi-language
  v1.0 model then silently drops every word not in it, including digits, "contractor" and
  "delayed". Spoken replies would lose times and names.
