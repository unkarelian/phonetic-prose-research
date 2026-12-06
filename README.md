# phonetic-prose-research

A preregistered, independently audited empirical investigation into **phonetic-first AI prose writing** and **TTS prosodic sanity-check loops**—paired with a reusable agent skill (`SKILL.md`), a 31-feature computational phonetics analyzer, a Praat WAV prosody extractor, and a Gemini TTS markdown renderer.

---

## Key Findings (Audited & Adjudicated)

All primary claims in [`research/FINAL_REPORT.md`](research/FINAL_REPORT.md) were audited against three independent read-only adversarial audits ([`research/AUDIT_REPORT.md`](research/AUDIT_REPORT.md)), with `10/10` SHA-256 protocol/code/split hashes verified intact (`research/locks.json`).

### 1. Phonetics & prosody strongly separate human from AI prose
On `N = 32` unseen paired human vs. AI scenes (Phase 1 exploratory validation), **10 of 31** computational phonetic/prosodic features survived Benjamini-Hochberg FDR ($\alpha = 0.05$)—led by **`breath_unit_npvi`** ($d_z = +1.19$, $p_{\text{BH}} = 0.0010$), **`lax_vowel_ratio`** ($d_z = -0.84$), **`the_opener_rate`** ($d_z = -0.75$), **`slack_marker_per_1k`** ($d_z = +0.66$, humans use nearly 2× as many "unnecessary" spoken cushion words), and **`sonority_mean`** ($d_z = +0.71$). A pure 31-feature phonetic classifier reached **`AUC = 0.9102`** (collapsing to `0.4970 ± 0.0954` under 50 label permutations).

### 2. Yet prompt-level phonetic rewriting + TTS listening does NOT exit `UltraBERT-150M`'s AI manifold
In our preregistered 4-arm confirmatory holdout (`N = 16` unseen authors × 16 distinct genres, evaluated once on `UltraBERT-150M` via Google Colab T4):

| Arm | Raw `UltraBERT-150M` Mean (SD) | `> 0` | `bu_nPVI` | `slack/1k` | `sonority` | `fem_end` | `sent_len` | `the_open` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gold Human** | `-14.059` (`1.66`) | `0/16` | `68.87` | `11.10` | `3.643` | `0.566` | `11.50` | `0.041` |
| **Gold AI** | `+16.694` (`0.23`) | `16/16` | `65.26` | `7.01` | `3.626` | `0.540` | `10.95` | `0.120` |
| **Arm A (Anti-Slop Control)** | `+15.866` (`0.64`) | `16/16` | `69.73` | `5.63` | `3.585` | `0.467` | `11.96` | `0.095` |
| **Arm B (Phonetic Text-Only)** | `+15.479` (`0.76`) | `16/16` | `74.60` | `22.37` | `3.681` | `0.528` | `21.96` | `0.027` |
| **Arm C (Phonetic + TTS Loop)** | `+15.501` (`0.81`) | `16/16` | `74.16` | `19.07` | `3.656` | `0.548` | `21.64` | `0.030` |
| **Arm D (Compress Neg. Control)** | `+15.414` (`1.02`) | `16/16` | `64.59` | `1.38` | `3.577` | `0.466` | `9.43` | `0.079` |

| Preregistered Hypothesis | Result (`N = 16`, Holm FWER $\alpha = 0.05$) | Audited Verdict |
|---|---|---|
| **$H_1$ (`Arm C` vs `Arm A`)** | $\Delta = -0.365$ logits (95% CI `[-0.618, -0.094]`, $p_{\text{Holm}} = 0.0432$); closes **1.2%** of the `29.9`-logit gap to Human | **`PARTIAL / SMALL EFFECT` / Practical $H_1$ ($\le -2.5$) FALSIFIED** |
| **$H_{2a}/H_{2b}$ (`Arm C` vs `Arm B`, TTS ablation)** | `Arm B` captures **106.2%** of `C−A`; $\Delta_{\text{C}-\text{B}} = +0.022$ ($p_{\text{Holm}} = 0.8397$); `0/7` Praat metrics survive Holm | **`H2b FALSIFIED` / `H2a CONFIRMED` on UltraBERT** |
| **$H_3$ (`Arm D` Compress vs `Arm A`)** | Raw $\Delta = -0.452$ ($p_{\text{Holm}} = 0.0160$), skewed by 1 outlier (`-3.219`) & confounded by `-19.8%` length drop | **`INCONCLUSIVE`** |
| **Phonetic Compliance (`7` prereg. features)** | **5/7** survive Holm on `C vs A`, but `sent_len` overshot (`21.6w` vs human `11.5w`) and `slack` overshot (`19–22/1k` vs `11/1k`) | **CONFIRMED (with overshoot diagnostic)** |

### 3. Practical takeaways encoded into `SKILL.md` (v1.1)
1. **Why `UltraBERT` stayed near `+15.5`:** Even with within-sentence word order scrambled (`neg_word_shuffle`), `UltraBERT-150M` scored `+15.76`—showing it anchors heavily on deep subword/lexical frequencies and residual syntactic templates (participial tail-clauses, micro-stage-direction choreography) that surface prosodic prompting leaves intact.
2. **Why uncapped v1.0 hurt read-aloud flow:** Without guardrails, `Arm B`/`Arm C` nearly doubled sentence length (`21.6–22.0w`) and over-stuffed slack (`19–22/1k`). **`SKILL.md` (v1.1)** adds explicit sentence-length (`11–16w`) and slack (`10–14/1k`) caps plus anti-participial checks.
3. **Where TTS ear-checking genuinely shines:** In the exploratory *Dead Tickets* case study ([`case_study/`](case_study/)), keeping sentence length calibrated (`9.20 -> 14.14w`) improved Praat prosody (`pause_dur_npvi 63.57 -> 72.91`, `f0_sd 4.56 -> 4.79 st`), and direct audio listening caught and fixed a real clutter-induced TTS misread in Scene 4 (`"and after all, I promised your son..."` slurring into `"your fun"`).

---

## Install as an Agent Skill

`SKILL.md` works with Claude Code, Codex, OpenCode, Antigravity, and any agent that reads `SKILL.md` skills:

```bash
# Claude Code
git clone https://github.com/unkarelian/phonetic-prose-research ~/.claude/skills/phonetic-prose

# Antigravity
git clone https://github.com/unkarelian/phonetic-prose-research ~/.gemini/config/skills/phonetic-prose

# Codex
git clone https://github.com/unkarelian/phonetic-prose-research ~/.codex/skills/phonetic-prose

# OpenCode
git clone https://github.com/unkarelian/phonetic-prose-research ~/.config/opencode/skills/phonetic-prose
```

You can also hand [`SKILL.md`](SKILL.md) (v1.1 calibrated) or [`PHONETIC_FRAMEWORK.md`](PHONETIC_FRAMEWORK.md) (locked v1.0 study prompt) directly to any writing model.

---

## Standalone Tools

### 1. Computational Phonetics & Cadence Analyzer (`src/phonetics.py`)
Computes 31 features across rhythm/meter (`breath_unit_npvi`, `inter_stress_npvi`, `stress_lapse_rate`, accidental meter runs), terminal clausulae (`feminine_ending_rate`), phonaesthetics (`sonority_mean`, Crystal euphony, `lax_vowel_ratio`), and acoustic slack (`slack_marker_per_1k`, `the_opener_rate`, `para_len_cv`):

```bash
pip install cmudict   # optional; falls back gracefully without it
python3 src/phonetics.py case_study/dead-tickets-phonetic-final.md
```

### 2. Markdown-to-WAV Gemini TTS Renderer (`src/tts_render.py`)
Splits stories at `---` scene breaks, chunks long scenes on paragraph boundaries, trims excess silence with 10ms anti-click fades, and supports single-scene re-renders (`--scenes`, `--reuse-tag`):

```bash
export GEMINI_API_KEY=...
python3 src/tts_render.py case_study/dead-tickets-phonetic-final.md \
  --out-dir ./audio --tag final --voice Charon
```

### 3. Objective Praat WAV Prosody Extractor (`src/acoustic_wav.py`)
Extracts `f0_sd_semitones`, `f0_iqr_semitones`, `pause_dur_npvi`, `breath_dur_npvi`, `pause_count_per_min`, `speech_ratio`, and intensity dynamics from rendered WAV audio:

```bash
pip install praat-parselmouth numpy
python3 src/acoustic_wav.py ./audio/final_full.wav
```

---

## Repository Structure

| Path | Description |
|---|---|
| [`SKILL.md`](SKILL.md) | Agent skill (**Framework v1.1**): calibrated phonetic drafting rules, target metric bands, and targeted TTS sanity-check workflow |
| [`PHONETIC_FRAMEWORK.md`](PHONETIC_FRAMEWORK.md) | Locked v1.0 framework specification evaluated in the confirmatory study (byte-identical to `research/locks.json`) |
| [`src/phonetics.py`](src/phonetics.py) | 31-feature computational phonetics, meter, cadence, and acoustic-slack analyzer |
| [`src/tts_render.py`](src/tts_render.py) | Paragraph-chunked Gemini TTS markdown-to-WAV renderer with silence trimming and scene reuse |
| [`src/acoustic_wav.py`](src/acoustic_wav.py) | Praat (`parselmouth`) acoustic prosody extractor for WAV files |
| [`src/run_experiment.py`](src/run_experiment.py) | Locked 4-arm experimental runner (`Arms A/B/C/D`) |
| [`src/eval_ultrabert.py`](src/eval_ultrabert.py) | Locked `UltraBERT-150M` + phonetics batch evaluation harness |
| [`research/FINAL_REPORT.md`](research/FINAL_REPORT.md) | Final audited & adjudicated research report |
| [`research/AUDIT_REPORT.md`](research/AUDIT_REPORT.md) | 3 independent read-only adversarial audits (Statistical, Leakage/Code, Claims/Logic) and point-by-point adjudication |
| [`research/PROTOCOL.md`](research/PROTOCOL.md) | Preregistered experimental protocol & decision rules |
| [`research/LITERATURE_AND_THEORY.md`](research/LITERATURE_AND_THEORY.md) | Classical, psycholinguistic, and phonaesthetic literature synthesis + Phase 1 discovery summary |
| [`research/LAB_NOTEBOOK.md`](research/LAB_NOTEBOOK.md) | Chronological experiment log |
| [`research/MODEL_INFO_SHEET.md`](research/MODEL_INFO_SHEET.md) | Model hashes & Kapoor-Narayanan 8-type leakage audit |
| [`research/results.tsv`](research/results.tsv) | Append-only experiment ledger (all 6 runs including Phase 3 truncation bug catch) |
| [`research/locks.json`](research/locks.json) | SHA-256 integrity hashes for the 10 locked protocol, framework, code, and split files |
| [`research/*.json`](research/) | All numeric evaluation results, Praat acoustics, blind judge scores, and bootstrap/Holm stats |
| [`case_study/`](case_study/) | Original short story (*Dead Tickets*) progression: `dead-tickets-baseline.md` -> `dead-tickets-phonetic-draft1.md` -> `dead-tickets-phonetic-final.md` |

---

## Data & Copyright Exclusion Note

To respect third-party copyrights and keep the repository lightweight:
- **Excluded:** Raw excerpts, outlines, and outline-derived rewrites from published contemporary novels (`sealed_test_refs.json`, `phase1_input.json`, `confirmatory_eval_input.json`, `blind_test_outlines.json`, `val_smoke_outlines.json`, `phase3_smoke_input.json`, and `runs/`) as well as large rendered `.wav` audio files.
- **Included:** Every locked script and framework file (byte-identical to their SHA-256 hashes in `research/locks.json`), split manifests and hashes (`research/splits.json`), all numeric `UltraBERT-150M`, phonetic, Praat, and statistical result JSONs, the complete audit trail, and all three original drafts of the *Dead Tickets* case study.

## License

MIT — see [`LICENSE`](LICENSE).
