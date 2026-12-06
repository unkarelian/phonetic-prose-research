# Preregistered Research Protocol: Phonetic-First AI Writing Framework & TTS Sanity Check

- **Study ID:** `phonetic-prose-v1`
- **Date Preregistered:** `2026-12-05`
- **Research Mode Intensity:** Standard (preregistered competing hypotheses, hash-locked eval & splits, Phase 3 sanity/negative controls, paired bootstrap + permutation + Holm-Bonferroni FWER control, append-only ledger, parallel independent read-only adversarial audits).
- **Compute Environment:** `UltraBERT-150M` inference and `Praat/parselmouth` acoustic WAV analysis run exclusively on remote Google Colab T4 GPU (`phonetic-research`); zero local GPU/CPU ML compute. Text generation and TTS run via Gemini API (`gemini-3.8-flash`, `gemini-3.8-flash-tts` / `Charon`).

---

## 1. Research Question & Competing Hypotheses (Strong Inference)

**Central Question:** Can a principled **phonetic- and prosody-first writing framework**—grounded in classical cadence (*clausulae*), stress-timed rhythm (nPVI), phonaesthetic sonority, and deliberate retention of "unnecessary" spoken slack words, paired with a **TTS audio sanity-check revision loop**—measurably move frontier LLM prose off the "AI writing" manifold (`UltraBERT-150M` whole-scene log-odds, kept strictly blind during drafting/revision) and closer to human acoustic prosody?

### Competing Hypotheses
- **$H_0$ (Null / Sunk AI-Manifold Hypothesis):**  
  Prompt-level phonetic/prosodic principles and TTS listening revisions cannot meaningfully move a post-trained LLM off `UltraBERT-150M`'s AI writing manifold. Specifically, mean paired $\Delta_{\text{C}-\text{A}} > -2.0$ logits or paired permutation $p_{\text{Holm}} \ge 0.05$.
- **$H_1$ (Phonetic-Prosodic Framework + TTS Shift Hypothesis):**  
  Writing with the Phonetic-First Framework (`PHONETIC_FRAMEWORK.md`) plus TTS audio sanity-check revision (`Arm C`) significantly lowers `UltraBERT-150M` scene log-odds relative to matched anti-slop literary drafting (`Arm A`) by $\Delta_{\text{C}-\text{A}} \le -2.5$ logits ($p_{\text{Holm}} < 0.05$), with zero `guard()` formatting/casing tricks, preserved outline coherence, and measurable movement toward human norms on targeted phonetic metrics (`breath_unit_npvi`, `slack_marker_per_1k`, `sonority_mean`, `feminine_ending_rate`).
- **$H_2$ (Mechanism Decomposition — Text Spec vs. TTS Audio Loop):**  
  - *$H_{2a}$ (Text-Spec Sufficiency):* `Arm B` (`Phonetic_TextOnly`) captures $\ge 80\%$ of `Arm C`'s UltraBERT shift and `Arm C − Arm B` is non-significant ($p_{\text{Holm}} \ge 0.05$), meaning the acoustic writing rules—not the audio loop itself—drive the manifold shift (though TTS may still improve audio pleasantness / Praat prosody).
  - *$H_{2b}$ (TTS Causal Value):* `Arm C` significantly outperforms `Arm B` on UltraBERT ($\Delta_{\text{C}-\text{B}} \le -1.0$ logits, $p_{\text{Holm}} < 0.05$) AND/OR moves objective Praat WAV prosody (`breath_dur_npvi`, `f0_sd_semitones`) closer to human-text-through-TTS.
- **$H_3$ (Anti-Slack Mechanism Confirmation — Negative Control `Arm D`):**  
  If "unnecessary" spoken slack words genuinely contribute to human prose feel, then strictly stripping them via Strunk-and-White compression (`Arm D` vs `Arm A`) will NOT lower UltraBERT log-odds ($\Delta_{\text{D}-\text{A}} \ge 0$, i.e., equal or *more* AI-like). Conversely, if `Arm D` significantly lowers UltraBERT ($\Delta_{\text{D}-\text{A}} \le -2.0$, $p_{\text{Holm}} < 0.05$), our slack-word mechanism is **falsified**.

---

## 2. Experimental Design & Parity Controls

- **Confirmatory Test Set (`research/blind_test_outlines.json`, hash-locked):**
  - `N = 16` unseen novel scene outlines deterministically sampled (`seed=20261205`) from `ProseLang`'s held-out `test_scenes`, stratified across 16 distinct genres and 16 unique authors with **0% overlap** against `val_scenes` (Phase 1 exploratory set) and `UltraBERT-150M` training authors.
  - Gold `human_text` and baseline `ai_text` are sealed in `research/sealed_test_refs.json` and NEVER exposed to any generation or revision prompt.
- **Four Paired Arms (Matched `gemini-3.8-flash`, `temperature=0.85`, target `520` words, 2 passes each, 100% blind to UltraBERT):**
  1. **`Arm A` (`Control_AntiSlop`):** Pass 1 anti-slop literary draft -> Pass 2 standard literary self-edit.
  2. **`Arm B` (`Phonetic_TextOnly`):** Pass 1 draft using `PHONETIC_FRAMEWORK.md` (`B_pass1`) -> Pass 2 text-only prosodic self-edit (no audio).
  3. **`Arm C` (`Phonetic_Plus_TTS`):** Exact same `B_pass1` -> render WAV via `gemini-3.8-flash-tts` (`Charon`) -> multimodal audio critique (`gemini-3.8-flash`, `temp=0.3`, ingesting WAV bytes + 5 acoustic rubric items) -> Pass 2 ear-driven revision (`C_final`).
  4. **`Arm D` (`NegativeControl_Compress`):** Exact same `A_pass1` -> Pass 2 strict Strunk-and-White compression stripping all unnecessary filler/slack/cushion words.
- **Secondary Applied Case Study (Explicitly labeled `EXPLORATORY`):**
  - Apply the exact `Arm C` Phonetic-First + TTS Listening workflow (including direct listening via `read_file`) to all 4 scenes of `/home/aureal/djinn-story/dead-tickets.md`, comparing v3 vs v5 on Colab `UltraBERT-150M`, computational phonetics, and Praat WAV acoustics.

---

## 3. Metrics, Guardrails & Statistical Plan

- **Primary Decisive Metric:** Whole-scene **`UltraBERT-150M` log-odds** (exact `detector.py` preprocessing + `trust_remote_code=False`, `fp32` on Colab T4; lower = more human; human `val` mean `-14.31`, AI `val` mean `+16.79`).
- **Secondary / Mechanistic Metrics:**
  1. **Targeted Phonetic Shift (`phonetics.py`):** `breath_unit_npvi`, `slack_marker_per_1k`, `sonority_mean`, `feminine_ending_rate`, `stress_lapse_rate`, `para_len_cv`, `the_opener_rate`.
  2. **Objective Audio Prosody (`acoustic_wav.py` via Praat on Colab):** Rendered `Charon` WAVs for `Arm A`, `Arm C`, and `Gold Human` (first ~520 words matched on `N=8` paired test scenes: `breath_dur_npvi`, `pause_dur_npvi`, `f0_sd_semitones`, `intensity_sd_db`).
  3. **Anti-Goodhart Guardrails (Mandatory):**
     - `detector.guard()` warnings MUST equal `0` across all confirmatory scenes (rules out casing/typo/punctuation gaming).
     - Word count parity: mean word count within `[420, 680]` words for every arm (except `Arm D`, expected slightly shorter due to compression).
     - Outline fidelity & coherence check (blind side-by-side LLM fidelity check + manual inspection of worst- and best-scoring scenes to rule out incoherent gibberish).
- **Power & Statistical Tests (`stats_toolkit.py`):**
  - At `N = 16` paired scenes and assumed $\sigma_\Delta = 2.5$ logits, `MDES = 1.86` logits ($0.74\sigma$) at $\alpha = 0.05$, power $0.80$.
  - **Pre-specified Confirmatory Family (`m = 4` contrasts, Holm-Bonferroni FWER $\alpha = 0.05$):**
    1. `C vs A` (Full Phonetic+TTS vs Anti-Slop Control)
    2. `B vs A` (Phonetic Text-Only vs Anti-Slop Control)
    3. `C vs B` (Incremental TTS Audio Listening effect)
    4. `D vs A` (Anti-Slack Compression Negative Control)
  - For every contrast: **Paired Bootstrap ($B = 10{,}000$, 95% CI on paired $\Delta$)** + **Two-Sided Paired Permutation Test ($B = 10{,}000$)** + **Paired Cohen's $d_z$** + **Holm-Bonferroni adjusted $p_{\text{Holm}}$**.
- **Stopping Rule & Holdout Policy:**
  - Phase 3 sanity & pipeline smoke test runs ONLY on `val_smoke_outlines.json` (`N = 4` `val` scenes).
  - *Pre-confirmatory Phase 3 Amendment (2026-12-05, 0 test scenes touched):* `phase3_val_smoke_v1_truncated` revealed that `gemini-3.8-flash` thinking tokens exhausted `maxOutputTokens=2400` (~74 words/scene). Fixed `src/run_experiment.py` to set `maxOutputTokens=8192`, `thinkingBudget=1024`, filter out `thought` parts, and assert `finishReason == "STOP"` + minimum word length before touching any test scene.
  - Confirmatory `test` (`N = 16`, 64 scenes + 16 gold human refs) is evaluated on Colab `UltraBERT-150M` **EXACTLY ONCE** after generation is frozen and committed to git. Any subsequent tweaks or extra analyses MUST be labeled `EXPLORATORY`.
- **Decision Criteria:**
  - `CONFIRMATORY SUPPORT FOR H1`: $\Delta_{\text{C}-\text{A}} \le -2.5$ logits, $p_{\text{Holm}} < 0.05$, `guard_warnings == 0`, coherence preserved.
  - `PARTIAL / SMALL EFFECT`: $-2.5 < \Delta_{\text{C}-\text{A}} < 0$ with $p_{\text{Holm}} < 0.05$ (honestly note practical ceiling vs human `-14`).
  - `FALSIFIED / NULL (H0)`: $\Delta_{\text{C}-\text{A}} \ge 0$ or $p_{\text{Holm}} \ge 0.05$.
