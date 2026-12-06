#!/usr/bin/env python3
"""Render a markdown story to WAV audio using Gemini TTS (gemini-3.8-flash-tts).

Splits at scene breaks ('---'), and splits long scenes into paragraph-aligned
chunks (~240-320 words) so the TTS model maintains crisp pronunciation and
never drops clauses. Trims excess leading/trailing silence per chunk, applies
a 10ms anti-click fade, and stitches chunks with controlled pauses.
"""

import argparse
import array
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
from pathlib import Path


def load_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key
    env_path = Path.home() / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line.startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("GEMINI_API_KEY not found in environment or ~/.env")


def clean_markdown_for_tts(md: str) -> list[str]:
    """Split markdown into scene texts and strip markdown markup cleanly."""
    raw_scenes = re.split(r"\n\s*---+\s*\n", md.strip())
    scenes: list[str] = []
    for raw in raw_scenes:
        lines = []
        for line in raw.splitlines():
            s = line.strip()
            if not s:
                lines.append("")
                continue
            if s.startswith("#"):
                title = s.lstrip("#").strip()
                lines.append(title + ".")
                lines.append("")
                continue
            s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
            s = re.sub(r"\*(.+?)\*", r"\1", s)
            s = re.sub(r"_(.+?)_", r"\1", s)
            lines.append(s)
        text = "\n".join(lines)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if text:
            scenes.append(text)
    return scenes


def chunk_scene_paragraphs(
    scene_text: str,
    max_words: int = 620,
    split_before: list[str] | None = None,
) -> list[str]:
    """Group paragraphs into chunks, preferring explicit beat breaks and never splitting mid-dialogue."""
    paras = [p.strip() for p in scene_text.split("\n\n") if p.strip()]
    total_words = sum(len(p.split()) for p in paras)

    # First check explicit split prefixes (e.g. time jumps or silent beat breaks)
    if split_before:
        chunks: list[str] = []
        cur: list[str] = []
        for p in paras:
            if cur and any(p.startswith(prefix) for prefix in split_before):
                chunks.append("\n\n".join(cur))
                cur = [p]
            else:
                cur.append(p)
        if cur:
            chunks.append("\n\n".join(cur))
        if len(chunks) > 1 and all(len(c.split()) <= max_words for c in chunks):
            return chunks

    if total_words <= max_words:
        return [scene_text]

    # Otherwise choose a single best non-dialogue split closest to the midpoint
    n_chunks = max(2, (total_words + max_words - 1) // max_words)
    target = total_words / n_chunks

    chunks = []
    cur = []
    cur_wc = 0
    for idx, p in enumerate(paras):
        pwc = len(p.split())
        remaining_chunks = n_chunks - len(chunks)
        starts_dialogue = p.startswith('"') or p.startswith("\u201c")
        if (
            cur
            and remaining_chunks > 1
            and not starts_dialogue
            and cur_wc + pwc > target * 1.05
            and cur_wc >= target * 0.55
        ):
            chunks.append("\n\n".join(cur))
            cur = [p]
            cur_wc = pwc
        else:
            cur.append(p)
            cur_wc += pwc
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def call_tts(text: str, api_key: str, model: str, voice: str, retries: int = 3) -> bytes:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": voice}
                }
            },
        },
    }
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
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
            print(f"  Attempt {attempt} failed ({exc}), retrying in 3s...", file=sys.stderr)
            time.sleep(3)
    raise RuntimeError("Unreachable")


def wav_params_and_frames(wav_bytes: bytes):
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        params = wf.getparams()
        frames = wf.readframes(wf.getnframes())
    return params, frames


def trim_and_fade_pcm16(frames: bytes, framerate: int, channels: int, pad_ms: int = 80, fade_ms: int = 10, threshold: int = 220) -> bytes:
    """Trim dead leading/trailing silence (leaving pad_ms) and apply soft edge fade."""
    samples = array.array("h")
    samples.frombytes(frames)
    n = len(samples)
    if n == 0:
        return frames

    # Find first and last sample above threshold
    start = 0
    while start < n and abs(samples[start]) < threshold:
        start += 1
    end = n - 1
    while end > start and abs(samples[end]) < threshold:
        end -= 1

    pad = int(framerate * pad_ms / 1000) * channels
    start = max(0, (start - pad) - ((start - pad) % channels))
    end = min(n, end + pad)
    end = end - (end % channels)
    trimmed = samples[start:end]

    fade_len = min(int(framerate * fade_ms / 1000) * channels, len(trimmed) // 4)
    for i in range(fade_len):
        factor = i / fade_len
        trimmed[i] = int(trimmed[i] * factor)
        trimmed[-(i + 1)] = int(trimmed[-(i + 1)] * factor)

    return trimmed.tobytes()


def silence_bytes(params, seconds: float) -> bytes:
    n_frames = int(params.framerate * seconds)
    return b"\x00" * (n_frames * params.nchannels * params.sampwidth)


def write_wav(path: Path, params, chunks: list[bytes]):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(params.nchannels)
        wf.setsampwidth(params.sampwidth)
        wf.setframerate(params.framerate)
        for chunk in chunks:
            wf.writeframes(chunk)


def render_story(
    md_path: Path,
    out_dir: Path,
    tag: str,
    model: str,
    voice: str,
    max_words: int = 620,
    only_scenes: list[int] | None = None,
    reuse_tag: str | None = None,
    split_before: list[str] | None = None,
    chunk_pause: float = 0.65,
):
    api_key = load_api_key()
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes = clean_markdown_for_tts(md_path.read_text(encoding="utf-8"))
    print(f"Rendering {md_path.name} ({len(scenes)} scenes, max {max_words} words/chunk) with {model} / {voice}...")

    all_frames: list[bytes] = []
    ref_params = None

    for idx, scene_text in enumerate(scenes, 1):
        scene_path = out_dir / f"{tag}_scene{idx}.wav"
        if only_scenes and idx not in only_scenes:
            src_tag = reuse_tag or tag
            src_path = out_dir / f"{src_tag}_scene{idx}.wav"
            if not src_path.exists():
                raise RuntimeError(f"Cannot reuse scene {idx}: {src_path} does not exist")
            wav_bytes = src_path.read_bytes()
            if src_path != scene_path:
                scene_path.write_bytes(wav_bytes)
            params, frames = wav_params_and_frames(wav_bytes)
            dur = params.nframes / params.framerate
            print(f"  Scene {idx}/{len(scenes)}: reused {src_path.name} ({dur:.1f}s)")
            if ref_params is None:
                ref_params = params
            all_frames.append(frames)
            if idx < len(scenes):
                all_frames.append(silence_bytes(ref_params, 1.2))
            continue

        chunks = chunk_scene_paragraphs(scene_text, max_words=max_words, split_before=split_before)
        wc = len(scene_text.split())
        print(f"  Scene {idx}/{len(scenes)}: {wc} words ({len(chunks)} chunks)...", flush=True)

        scene_frames: list[bytes] = []
        scene_params = None
        for c_idx, chunk_text in enumerate(chunks, 1):
            c_wc = len(chunk_text.split())
            print(f"    Chunk {c_idx}/{len(chunks)} ({c_wc} words)...", flush=True)
            wav_bytes = call_tts(chunk_text, api_key, model, voice)
            params, frames = wav_params_and_frames(wav_bytes)
            if scene_params is None:
                scene_params = params
            if params.sampwidth == 2:
                frames = trim_and_fade_pcm16(frames, params.framerate, params.nchannels)
            scene_frames.append(frames)
            if c_idx < len(chunks):
                scene_frames.append(silence_bytes(scene_params, chunk_pause))

        write_wav(scene_path, scene_params, scene_frames)
        with wave.open(str(scene_path), "rb") as wf:
            dur = wf.getnframes() / wf.getframerate()
        print(f"    -> {scene_path.name} ({dur:.1f}s, {scene_params.framerate}Hz, {scene_params.nchannels}ch)")

        if ref_params is None:
            ref_params = scene_params
        all_frames.extend(scene_frames)
        if idx < len(scenes):
            all_frames.append(silence_bytes(ref_params, 1.2))

    full_path = out_dir / f"{tag}_full.wav"
    write_wav(full_path, ref_params, all_frames)
    with wave.open(str(full_path), "rb") as wf:
        total_dur = wf.getnframes() / wf.getframerate()
    print(f"Full story written to {full_path} ({total_dur:.1f}s / {total_dur/60:.2f}m)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("markdown", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("./audio"))
    parser.add_argument("--tag", default="v2")
    parser.add_argument("--model", default="gemini-3.8-flash-tts")
    parser.add_argument("--voice", default="Charon")
    parser.add_argument("--max-words", type=int, default=620)
    parser.add_argument("--scenes", type=int, nargs="*", default=None)
    parser.add_argument("--reuse-tag", default=None)
    parser.add_argument("--split-before", action="append", default=None)
    parser.add_argument("--chunk-pause", type=float, default=0.65)
    args = parser.parse_args()
    render_story(
        args.markdown,
        args.out_dir,
        args.tag,
        args.model,
        args.voice,
        max_words=args.max_words,
        only_scenes=args.scenes,
        reuse_tag=args.reuse_tag,
        split_before=args.split_before,
        chunk_pause=args.chunk_pause,
    )


if __name__ == "__main__":
    main()
