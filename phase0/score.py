"""Phase 0 scorer: transcribe NN.wav recordings and count usable commands.

usage: python score.py <wav_dir> [--engine cactus|whisper] [--model small] [--no-bias] [--out results.csv]
cactus = Whistle (default); whisper = OpenAI Whisper via faster-whisper, --model picks its size.
A command is usable when every slot in commands.csv appears in the normalised transcript.
Pass mark from the scope doc: 45 of 50.
"""
import argparse, csv, os, re, sys, time, unicodedata
from pathlib import Path

os.environ.setdefault("CACTUS_TELEMETRY", "0")  # the scope doc requires no outbound traffic
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
import soundfile as sf
import jiwer

HERE = Path(__file__).parent
# Keyword biasing: names a stock speech model is likely to split or misspell.
KEYWORDS = ["Primavera", "WhatsApp", "AutoCAD", "PowerPoint", "Outlook", "Spotify", "Teams",
            "PepsiCo", "Ashoka", "Aadhaar", "Larsen and Toubro", "Suresh"]
NUMS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split())}
NUMS.update({"thirty": "30", "forty": "40", "fifty": "50"})
NUMS.update({w: f"{i}th" for i, w in enumerate("zeroth first second third fourth fifth sixth seventh "
                                                "eighth ninth tenth".split())})


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()  # façade -> facade
    s = s.lower().replace(":", " ").replace("-", " ").replace("’", "'")
    s = re.sub(r"\b(\d+) 00\b", r"\1", s)            # 5:00 -> 5
    s = re.sub(r"(\d)\s*([ap])\.? ?m\b\.?", r"\1 \2m", s)  # 10am, 10 p.m. -> 10 am, 10 pm
    s = re.sub(r"'s\b|s'(?=\s|$)", "s", s)              # contractor's / contractors' -> contractors
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    # shortcut: word->digit only for 0-20, tens and ordinals to tenth; "twenty five" stays partly words.
    words = [NUMS.get(w, w) for w in s.split() if w != "of"]  # "first of december" == "1 december"
    out = " ".join(words)
    return re.sub(r"\b(\d+)(st|nd|rd|th)?\b", lambda m: m[1] + ("th" if m[2] else ""), out)


def same_slot(slot: str, hyp: str) -> bool:
    # an ordinal date slot ("1th december") also matches the bare day ("1 december")
    # a trailing plural "s" still names the right thing ("contractors" for "contractor")
    return any(re.search(rf"(^| ){re.escape(s)}s?( |$)", hyp)
               for s in (slot, re.sub(r"(\d+)th", r"\1", slot)))


def load16k(path: Path) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != 16000:  # shortcut: linear resample is fine for speech scoring, not for training data
        t = np.arange(0, len(audio) / sr, 1 / 16000)
        audio = np.interp(t, np.arange(len(audio)) / sr, audio).astype("float32")
    return audio


def slot_ok(slots: str, hyp: str) -> bool:
    return all(same_slot(norm(s), hyp) for s in slots.split("|"))


assert norm("Remind me at 10am.") == "remind me at 10 am"
assert norm("the contractor's letter") == norm("the contractors' letter")
assert norm("the façade.") == "the facade"
assert same_slot(norm("first of december"), norm("Remind me on 1 December about"))
assert same_slot(norm("15th"), norm("on the 15th")) and not same_slot(norm("odd"), norm("aadhaar"))


def engine(name: str, model: str, keywords, beam: int = 5):
    """Return transcribe(audio16k) -> text for the chosen engine."""
    if name == "cactus":
        import cactus
        return lambda audio: cactus.transcribe(audio, language="en", keywords=keywords)["text"]
    from faster_whisper import WhisperModel
    m = WhisperModel(model, device="cpu", compute_type="int8")
    hot = " ".join(keywords) if keywords else None  # Whisper's form of keyword biasing
    # vad_filter cuts silence, where Whisper tends to invent words
    return lambda audio: " ".join(s.text for s in m.transcribe(
        audio, language="en", beam_size=beam, hotwords=hot, vad_filter=True)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav_dir", type=Path)
    ap.add_argument("--engine", choices=["cactus", "whisper"], default="cactus")
    ap.add_argument("--model", default="small", help="Whisper size: tiny, base, small, medium, large-v3-turbo")
    ap.add_argument("--beam", type=int, default=5, help="Whisper guesses per sentence; 1 is faster")
    ap.add_argument("--no-bias", action="store_true")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    transcribe = engine(a.engine, a.model, None if a.no_bias else KEYWORDS, a.beam)

    rows = list(csv.DictReader(open(HERE / "commands.csv")))
    results, refs, hyps = [], [], []
    for r in rows:
        wav = a.wav_dir / f"{int(r['id']):02d}.wav"
        if not wav.exists():
            print(f"missing {wav.name}", file=sys.stderr)
            continue
        t0 = time.time()
        text = transcribe(load16k(wav)).strip()
        ms = int((time.time() - t0) * 1000)
        hyp = norm(text)
        ok = slot_ok(r["slots"], hyp)
        refs.append(norm(r["text"])); hyps.append(hyp or "<empty>")
        results.append({"id": r["id"], "kind": r["kind"], "expected": r["text"],
                        "heard": text, "usable": ok, "ms": ms})
        print(f"{'OK ' if ok else 'BAD'} {r['id']:>2} {ms:>5}ms  {text}")

    if not results:
        sys.exit("no recordings found")
    n_ok = sum(x["usable"] for x in results)
    print(f"\nusable {n_ok}/{len(results)}  WER {jiwer.wer(refs, hyps):.1%}  "
          f"median {sorted(x['ms'] for x in results)[len(results)//2]}ms  bias={'off' if a.no_bias else 'on'}  "
          f"engine={a.engine}{f'/{a.model}/beam{a.beam}' if a.engine == 'whisper' else ''}")
    for kind in ("open", "remind", "find", "dictate"):
        k = [x for x in results if x["kind"] == kind]
        if k:
            print(f"  {kind:8} {sum(x['usable'] for x in k)}/{len(k)}")
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=results[0].keys()); w.writeheader(); w.writerows(results)
    print("PASS" if n_ok >= 45 and len(results) == 50 else "FAIL (pass = 45 of 50, all 50 recorded)")


if __name__ == "__main__":
    main()
