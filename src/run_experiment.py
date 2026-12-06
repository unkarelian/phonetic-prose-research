#!/usr/bin/env python3
"""Reproducible 4-arm experimental runner for the Phonetic-First + TTS Writing Framework.

Arms (matched 2-pass budget, identical generator model & temperature, strictly blind to UltraBERT):
  A (Control_AntiSlop):         Anti-slop literary draft -> standard literary self-edit
  B (Phonetic_TextOnly):        Phonetic-First draft (B_pass1) -> text-only prosodic self-edit
  C (Phonetic_Plus_TTS):        Exact same B_pass1 -> Gemini TTS WAV -> multimodal audio critic -> ear-driven revision
  D (NegativeControl_Compress): Exact same A_pass1 -> strict Strunk-and-White compression stripping slack/unnecessary words
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

GEN_MODEL = "gemini-3.8-flash"
TTS_MODEL = "gemini-3.8-flash-tts"
TTS_VOICE = "Charon"
GEN_TEMP = 0.85
CRITIC_TEMP = 0.30

FRAMEWORK_PATH = Path("/home/aureal/phonetic-prose-research/PHONETIC_FRAMEWORK.md")


def load_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key
    env_path = Path.home() / ".env"
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("GEMINI_API_KEY not found")


def call_gemini_text(
    prompt: str,
    api_key: str,
    model: str = GEN_MODEL,
    temperature: float = GEN_TEMP,
    max_tokens: int = 8192,
    thinking_budget: int = 1024,
    audio_wav_bytes: bytes | None = None,
    min_words: int = 0,
    retries: int = 4,
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    parts: List[Dict[str, Any]] = [{"text": prompt}]
    if audio_wav_bytes is not None:
        parts.append({
            "inlineData": {
                "mimeType": "audio/wav",
                "data": base64.b64encode(audio_wav_bytes).decode("ascii"),
            }
        })
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
            "thinkingConfig": {"thinkingBudget": thinking_budget},
        },
    }
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            cands = body.get("candidates", [])
            if not cands:
                raise RuntimeError(f"Empty candidates: {str(body)[:250]}")
            finish = cands[0].get("finishReason", "")
            if finish != "STOP":
                raise RuntimeError(f"Non-STOP finishReason={finish}")
            text_parts = [
                p.get("text", "")
                for p in cands[0]["content"]["parts"]
                if "text" in p and not p.get("thought", False)
            ]
            out = "".join(text_parts).strip()
            if not out or len(out.split()) < min_words:
                raise RuntimeError(f"Short/empty response ({len(out.split())} words < {min_words})")
            return out
        except Exception as exc:
            if attempt == retries:
                raise
            wait = min(30, 3 * (2 ** (attempt - 1)))
            print(f"  [text retry {attempt}/{retries}] {exc} -> sleeping {wait}s", file=sys.stderr, flush=True)
            time.sleep(wait)
    raise RuntimeError("Unreachable")


def clean_for_tts(text: str) -> str:
    text = re.sub(r"^#+ .*$", "", text, flags=re.M)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"_(.+?)_", r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def call_gemini_tts(text: str, api_key: str, model: str = TTS_MODEL, voice: str = TTS_VOICE, retries: int = 4) -> bytes:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": clean_for_tts(text)}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}
            },
        },
    }
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            part = body["candidates"][0]["content"]["parts"][0]["inlineData"]
            raw = base64.b64decode(part["data"])
            mime = part.get("mimeType", "")
            if "wav" in mime or raw[:4] == b"RIFF":
                return raw
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                wf.writeframes(raw)
            return buf.getvalue()
        except Exception as exc:
            if attempt == retries:
                raise
            wait = min(30, 4 * (2 ** (attempt - 1)))
            print(f"  [tts retry {attempt}/{retries}] {exc} -> sleeping {wait}s", file=sys.stderr, flush=True)
            time.sleep(wait)
    raise RuntimeError("Unreachable")


# --- Prompts (strictly zero mention of detectors, UltraBERT, or "humanizing") ---

PROMPT_A_PASS1 = """Write a complete, standalone fiction scene based on the outline below.

Genre: {genre}
Target length: approximately {target_words} words (between 470 and 580 words).

Craft guidelines:
- Write in clean, grounded close-third (or first person if the outline calls for it) with concrete physical details.
- Avoid clichés, melodrama, purple prose, and neat moralizing summaries at the end.
- Keep dialogue natural and faithful to all plot beats in the outline.
- Output ONLY the scene prose (no title, no preamble, no notes).

Outline:
{outline}
"""

PROMPT_A_PASS2 = """Revise the draft fiction scene below to make it sharper, clearer, and more vivid as literary prose.

Instructions:
- Keep all plot events, characters, and target length (~{target_words} words, 470–580 words).
- Fix any clunky phrasing, repetition, unclear staging, or flat dialogue.
- Output ONLY the revised scene prose (no title, no commentary).

Draft:
{draft}
"""

PROMPT_D_COMPRESS = """Edit the draft fiction scene below following strict Strunk-and-White economy ("omit needless words").

Instructions:
- Preserve every plot event, character, and dialogue meaning from the draft.
- Ruthlessly cut all unnecessary filler words, qualifiers, hedges, and conversational cushions (such as "well", "just", "anyway", "though", "still", "quite", "rather", "really", "actually", "sort of", "kind of", "a bit", "a little", "perhaps", "somehow", "almost", "after all", "for a minute").
- Tighten loose or wordy clauses into crisp, lean, economical sentences.
- Output ONLY the edited scene prose (no title, no commentary).

Draft:
{draft}
"""

PROMPT_B_PASS1 = """Write a complete, standalone fiction scene based on the outline below, following the Phonetic-First Writing Framework.

Genre: {genre}
Target length: approximately {target_words} words (between 470 and 580 words).

PHONETIC-FIRST WRITING PRINCIPLES:
1. Asymmetric Breath Architecture: Never let three consecutive comma/pause-bounded phrases sit at a similar medium length. Put short 1–3 word spoken pivots directly next to long, rolling 18–30 word cumulative sentences that unfold on loose clauses (and, though, which, while) before coming to rest. Vary paragraph lengths boldly (e.g., an 85-word wandering paragraph next to a 12-word turn).
2. Keep "Unnecessary" Acoustic Slack Words: Do NOT compress sentences to bare semantic bone. Naturally include low-information spoken cushions whenever the ear wants breath, hesitation, or rhythmic glide (well, just, anyway, though, still, even, quite, rather, really, actually, sort of, kind of, a bit, a little, after all, perhaps, somehow, almost, for a minute, all the way, out there). They soften harsh stress landings and give the voice human warmth.
3. Varied Falling Cadences (Clausulae) & Zero Metronome: End more than half of your sentences on light, unstressed (falling) syllables (...waiting for it, ...in the morning, ...hardly mattered, ...all the same) instead of snapping every line shut on a hard stressed monosyllable. Break up any sing-song alternating rhythm.
4. Sonority & Vowel Color: Match phonemic texture to the mood—favor open/long vowels and smooth liquids/nasals (/l, m, n, r/) during stillness, memory, fatigue, or reflection; use dense voiceless stops (/k, t, p/) only where the moment genuinely scrapes or snaps.
5. Natural Flow: Do not open paragraphs with "The [noun]..." setting preambles; enter mid-thought, mid-action, or on a pronoun/casual connective. Do not attach a choreographed physical micro-gesture to every line of dialogue—either let dialogue run bare or weave wandering thought inside longer paragraphs. End obliquely without a symmetrical closing button.

Keep faithful to every plot beat in the outline. Output ONLY the scene prose (no title, no preamble, no notes).

Outline:
{outline}
"""

PROMPT_B_PASS2 = """Perform a text-only prosodic self-edit on the draft fiction scene below. Read it in your mind's ear and revise strictly for musicality, breath, and spoken pleasantness.

Check these five things:
1. Metronome: If 3+ consecutive sentences share a similar length or rhythm, merge two short lines into a rolling cumulative breath or add a tiny 1–3 word pivot.
2. Hard Landings: Wherever a line clicks shut too briskly or feels overly compressed, soften it with 2–4 natural spoken slack/cushion words (well, just, though, anyway, sort of, a bit, for a minute, all the same) or shift the ending to a softer falling (unstressed) cadence.
3. Phonotactics & Sonority: Smooth out unintended consonant pileups or harsh voiceless-stop clusters; let vowel openness and /l, m, n, r/ flow carry emotional passages.
4. Spoken Clarity: Make sure speaker turns and interior thoughts are effortless to follow by ear without stiff stage directions.
5. Keep all plot beats intact and stay around {target_words} words (470–580 words).

Output ONLY the revised scene prose (no title, no commentary).

Draft:
{draft}
"""

PROMPT_C_AUDIO_CRITIC = """You are an audiobook director and prosody specialist listening to a Text-to-Speech recording of a fiction scene. Listen closely to the attached WAV audio and diagnose what sounds unpleasant, mechanical, rushed, or unnatural to the ear.

Do NOT rewrite the scene yourself. Write 6 to 8 specific, concrete ear-driven revision notes referencing exact lines you heard, checking:
1. Metronome / Flat Contours: Exact stretches where consecutive sentences fall into a repeating pitch or pause cadence.
2. Hard Landings / Over-Compression: Exact sentences that click shut too bluntly or fast and would feel warmer, softer, or more human with 2–4 "unnecessary" spoken slack/cushion words (well, just, though, anyway, sort of, a bit, for a minute) or a softer unstressed falling ending.
3. Phonotactic Stumbles / Harsh Clusters: Any word or phrase the voice clipped, slurred, mispronounced, or hit awkwardly with consonant pileups.
4. Ear-Only Speaker Clarity: Any moment where a listener without text would momentarily lose who is speaking or mistake narration for dialogue.
5. Breath & Paragraph Flow: Places where breathing felt choppy and should unspool into a longer cumulative thought (or break sharply).

Reference text (for locating exact lines you heard in the audio):
{draft}
"""

PROMPT_C_PASS2 = """Revise the draft fiction scene below using ONLY the audiobook director's ear-driven listening notes.

Instructions:
- Address every acoustic, rhythmic, breath, slack-word, and pronunciation issue noted from listening to the TTS audio.
- Preserve all plot events, characters, and target length (~{target_words} words, 470–580 words).
- Prioritize how the sentences *sound and breathe aloud*—keep natural "unnecessary" spoken cushion words and varied falling cadences whenever they make the passage warmer and more pleasant to hear.
- Output ONLY the revised scene prose (no title, no commentary).

Audio Listening Notes:
{notes}

Draft:
{draft}
"""


def run_one_scene(item: Dict[str, Any], out_dir: Path, api_key: str, render_final_wavs: bool = False) -> Dict[str, Any]:
    sid = item["scene_id"]
    genre = item["genre"]
    outline = item["outline"]
    tw = item.get("target_words", 520)

    scene_dir = out_dir / sid
    scene_dir.mkdir(parents=True, exist_ok=True)
    rec_path = scene_dir / "record.json"
    if rec_path.exists():
        print(f"  [cached] {sid} ({genre})", flush=True)
        return json.loads(rec_path.read_text(encoding="utf-8"))

    print(f"  [start]  {sid} ({genre})", flush=True)
    t0 = time.time()

    # Arm A Pass 1 + Pass 2 + Arm D (shared A_pass1)
    a_pass1 = call_gemini_text(PROMPT_A_PASS1.format(genre=genre, target_words=tw, outline=outline), api_key, min_words=320)
    a_final = call_gemini_text(PROMPT_A_PASS2.format(target_words=tw, draft=a_pass1), api_key, min_words=320)
    d_final = call_gemini_text(PROMPT_D_COMPRESS.format(draft=a_pass1), api_key, min_words=240)

    # Arm B Pass 1 (shared starting draft for B and C)
    b_pass1 = call_gemini_text(PROMPT_B_PASS1.format(genre=genre, target_words=tw, outline=outline), api_key, min_words=320)
    b_final = call_gemini_text(PROMPT_B_PASS2.format(target_words=tw, draft=b_pass1), api_key, min_words=320)

    # Arm C: Real Gemini TTS render of B_pass1 -> Multimodal audio critique -> Pass 2 revision
    b_p1_wav = call_gemini_tts(b_pass1, api_key)
    (scene_dir / "b_pass1.wav").write_bytes(b_p1_wav)
    audio_notes = call_gemini_text(
        PROMPT_C_AUDIO_CRITIC.format(draft=b_pass1),
        api_key,
        temperature=CRITIC_TEMP,
        max_tokens=8192,
        thinking_budget=1024,
        audio_wav_bytes=b_p1_wav,
        min_words=100,
    )
    c_final = call_gemini_text(PROMPT_C_PASS2.format(target_words=tw, notes=audio_notes, draft=b_pass1), api_key, min_words=320)

    wav_paths = {"b_pass1_wav": str(scene_dir / "b_pass1.wav")}
    if render_final_wavs:
        a_wav = call_gemini_tts(a_final, api_key)
        c_wav = call_gemini_tts(c_final, api_key)
        (scene_dir / "arm_a.wav").write_bytes(a_wav)
        (scene_dir / "arm_c.wav").write_bytes(c_wav)
        wav_paths["arm_a_wav"] = str(scene_dir / "arm_a.wav")
        wav_paths["arm_c_wav"] = str(scene_dir / "arm_c.wav")

    rec = {
        "scene_id": sid,
        "genre": genre,
        "target_words": tw,
        "elapsed_s": round(time.time() - t0, 2),
        "a_pass1": a_pass1,
        "arm_a": a_final,
        "b_pass1": b_pass1,
        "arm_b": b_final,
        "audio_notes": audio_notes,
        "arm_c": c_final,
        "arm_d": d_final,
        "wav_paths": wav_paths,
        "word_counts": {
            "a_pass1": len(a_pass1.split()),
            "arm_a": len(a_final.split()),
            "b_pass1": len(b_pass1.split()),
            "arm_b": len(b_final.split()),
            "arm_c": len(c_final.split()),
            "arm_d": len(d_final.split()),
        },
    }
    rec_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"  [done]   {sid} ({rec['elapsed_s']}s) wc={rec['word_counts']}", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outlines_json", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--render-final-wavs", type=int, default=0, help="Render final Arm A & C WAVs for first K scenes")
    a = ap.parse_args()

    api_key = load_api_key()
    items = json.loads(a.outlines_json.read_text(encoding="utf-8"))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running 4-arm experiment on {len(items)} outlines ({a.jobs} workers) -> {a.out_dir}")

    results = [None] * len(items)
    def worker(pair):
        idx, item = pair
        return idx, run_one_scene(item, a.out_dir, api_key, render_final_wavs=(idx < a.render_final_wavs))

    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for idx, rec in ex.map(worker, enumerate(items)):
            results[idx] = rec

    summary_path = a.out_dir / "all_generations.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"ALL_DONE: {len(results)} scenes saved to {summary_path}")


if __name__ == "__main__":
    main()
