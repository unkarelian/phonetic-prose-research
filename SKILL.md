---
name: phonetic-prose
description: Phonetic-first fiction writing and TTS prosodic sanity-check workflow (v1.1), grounded in classical prose cadence, psycholinguistics (nPVI, Implicit Prosody, Crystal's phonaesthetics), and an audited controlled study. Use whenever drafting, revising, or polishing fiction and narrative prose to sound natural, unhurried, and genuinely pleasant when read aloud—or when running a TTS ear-check loop on a story or chapter.
---

# Phonetic-First Prose & TTS Sanity Check (v1.1)

This skill treats fiction prose as **timed sound and breath** rather than compressed semantic payload. Its goal is to break the hyper-compressed, metronomic, screenplay-symmetrical rhythm that makes LLM drafts feel mechanical to the human ear.

> **Honest scope note (from our audited study, `research/FINAL_REPORT.md`):** Phonetic/prosodic drafting plus TTS listening measurably shifts spoken rhythm, sonority, and euphony, and catches real read-aloud misreads and stumbles. It does **not** move a frozen LLM off neural AI-detector manifolds like `UltraBERT-150M` (confirmatory $\Delta = -0.365$ logits vs a `29.9`-logit gap to human prose). Use this skill to make prose genuinely pleasant to hear and subvocalize—not to game detectors.

For the full theoretical basis and empirical benchmarks behind each rule, read `PHONETIC_FRAMEWORK.md` and `research/LITERATURE_AND_THEORY.md`. This `SKILL.md` incorporates the **v1.1 calibrations** learned from our confirmatory study so drafts stay crisp instead of bloating into run-ons.

---

## Core Acoustic Principles (Drafting Stage)

### 1. Asymmetric Breath Architecture — With a Hard Sentence-Length Band
Build **sharp local contrast** between adjacent pause-bounded phrases (high `breath_unit_npvi`, target `~68–76`):
- Put a 1–3 word spoken pivot (*"Well,"*, *"All right,"*, *"After a minute,"*, *"No, wait."*) directly beside a rolling 20–30 word cumulative sentence that unfolds on loose clauses (*and*, *though*, *which*, *while*, *as if*) before settling.
- Vary paragraph lengths widely (`para_len_cv >= 0.80`): follow a wandering 80–120 word paragraph with a plain 10–15 word turn.
- **v1.1 Calibration (anti-bloat guardrail):** Keep scene-wide **mean sentence length in `11–16` words** (human corpus norm: `11.5–13.8` words). Mix genuine `4–7` word plain hits with `20–30` word cumulative curves. **Do not** let every sentence swell past 20 words—in our confirmatory test, uncapped cumulative sentences averaged `21.6` words and hurt narrative coherence and read-aloud flow.

### 2. Acoustic Slack Words — Calibrated, Never Stuffed
Reject ruthless Strunk-and-White compression. Natural spoken thought uses low-information cushion words to control timing, unstressed glides (`0-0-0` lapses), and emotional temperature:
- Spoken cushions: *well, just, anyway, though, still, even, quite, rather, really, actually, sort of, kind of, a bit, a little, after all, perhaps, somehow, almost, for a minute, all the way, out there, I suppose, or something*.
- Ask: *"If I cut this word, does the sentence land too hard, too fast, or too bluntly?"*
- **v1.1 Calibration (anti-stuffing guardrail):** Target **`10–14` slack markers per 1,000 words** (human corpus norm: `11.1–14.6 / 1k`; max ~1 cushion every 2–3 sentences). Never stack two cushions in the same clause (e.g., `"and after all, I suppose..."` clutters articulation and causes TTS slurs).

### 3. Varied Falling Cadences (Clausulae) & Zero Accidental Meter
- **Favor soft falling (feminine/unstressed) endings** on slightly more than half of sentences (`~53–58%`: *...waiting for it.*, *...in the morning.*, *...hardly mattered.*, *...all the same.*) rather than snapping every line shut on a stressed monosyllable (*...went cold.*, *...shut tight.*).
- **Break accidental meter:** Avoid 6+ syllables of strict `da-DUM da-DUM da-DUM` alternation; let unstressed glides (`0-0-0`, target `stress_lapse_rate ~0.24–0.30`) and occasional weighted double stresses (`1-1`) interrupt the metronome.

### 4. Sonority & Phonemic Texture (Stevenson + Crystal)
- **Match sound to mood instead of announcing mood with adjectives:**
  - Stillness, weariness, memory, warmth, reflection: favor open/long vowels and high-sonority liquids and nasals (`/l, m, n, r/`, target `sonority_mean ~3.63–3.66`).
  - Reserve dense voiceless stops (`/k, t, p/`) and heavy consonant clusters for genuine physical friction, irritation, or shock—not as default narration on every object.
- Let nearby words quietly echo vowels or soft consonants without ever calling attention to themselves as "poetic."

### 5. Natural Discourse Flow & Anti-Habit Check (v1.1)
- **No `"The [noun]..."` setting preambles:** Keep `the_opener_rate <= 0.05`. Enter scenes and paragraphs mid-thought, mid-action, or on a pronoun/spoken connective.
- **Cut participial tail-clauses and choreographed micro-gestures:** Watch for the LLM reflex of tacking `", [verbing]..."` onto every action (*"sliding the keys across the wood"*, *"letting the silence hang for a long second"*, *"cutting him off without looking up"*). Let dialogue run bare or fold interior thought cleanly into a longer paragraph.
- **No tidy wrap-up buttons:** End scenes obliquely, mid-habit, or on an unremarkable practical detail—never on a symmetrical closing image or moral thesis.

---

## Measurement & TTS Sanity-Check Workflow

### Step 1: Run the Computational Phonetics Analyzer
Before or after editing, measure the draft against human reference bands with `src/phonetics.py` (requires `cmudict`, optional fallback works without it):

```bash
python3 src/phonetics.py path/to/story.md
```

Target bands (from `research/FINAL_REPORT.md` & Phase 1 unseen human novels):

| Metric | Human Norm | Healthy Target Band | Warning Sign |
|---|---:|---:|---|
| `sent_len_mean` | `11.5–13.8` | `11–16` words | `< 9.5` (choppy) or `> 18` (run-on bloat) |
| `breath_unit_npvi` | `68.9–73.2` | `68–76` | `< 65` (metronomic phrasing) |
| `para_len_cv` | `0.91–0.93` | `>= 0.78` | `< 0.65` (uniform paragraph blocks) |
| `slack_marker_per_1k` | `11.1–14.6` | `10–14` | `< 6` (over-compressed) or `> 18` (stuffed) |
| `sonority_mean` | `3.64–3.65` | `3.62–3.67` | `< 3.58` (over-percussive) |
| `feminine_ending_rate` | `0.55–0.57` | `0.52–0.58` | `< 0.48` (clipped hard landings) |
| `stress_lapse_rate` | `0.28` | `0.23–0.30` | `< 0.18` (staccato stress crowding) |
| `the_opener_rate` | `0.04` | `<= 0.05` | `> 0.08` (setting-preamble habit) |

### Step 2: Render Through TTS & Run the Targeted Ear-Check
Render the markdown story (split on `---` scene breaks) to WAV via Gemini TTS (`GEMINI_API_KEY` env var):

```bash
python3 src/tts_render.py path/to/story.md --out-dir ./audio --tag draft1 --voice Charon
```

Optionally extract objective Praat audio prosody (`praat-parselmouth` + `numpy`):

```bash
python3 src/acoustic_wav.py ./audio/draft1_full.wav
```

### Step 3: Listen Strictly for Concrete Acoustic Defects (Targeted Revision, Not Open-Ended Rewriting)
In our study, open-ended audio-driven rewriting hurt flow compared to targeted surgical edits. Use listening strictly to catch and fix five concrete defects:

1. **Pronunciation / Misread / Clutter Stumbles:** Any word or cluster the TTS mispronounces, clips, rushes, or slurs (for example, in our *Dead Tickets* case study, `"and after all, I promised your son..."` slurred into `"your fun"` until `"after all,"` was cut). Fix locally and re-render just that scene (`--scenes 4 --reuse-tag draft1 --tag final`).
2. **Metronome Runs:** 3+ consecutive sentences falling into the same pitch contour and pause spacing. Merge two short hits or insert a tiny asymmetrical pivot.
3. **Hard Landings:** Sentences that click shut too briskly or sound like polished recitation. Soften with 1–2 natural slack words or shift the final word to a falling unstressed cadence.
4. **Ear-Only Speaker / Thought Clarity:** Anywhere a listener without the text loses track of who is speaking or mistakes interior thought for dialogue. Fix with plain spoken anchors rather than stage directions.
5. **Emotional Temperature Mismatch:** Where spoken pacing contradicts the scene's mood (rushed when weary, overly smooth when panicked). Adjust breath length and vowel openness locally until the passage feels genuinely lived-in to hear.
