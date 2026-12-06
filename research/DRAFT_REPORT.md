# Draft Research Report: Phonetic-First AI Writing Framework & TTS Sanity Check (`phonetic-prose-v1`)

> **Status:** Draft prepared for mandatory independent read-only adversarial audit (Phase 6). All confirmatory holdout evaluations are complete and frozen; no post-hoc test re-runs were conducted.

---

## 1. Executive Verdict & Claim Status

| Hypothesis / Claim | Preregistered Criterion (`PROTOCOL.md`) | Observed Result (`N=16` paired unseen scenes) | Claim Status |
|---|---|---|---|
| **$H_0$ (Sunk AI-Manifold Null)** | Mean paired $\Delta_{\text{C}-\text{A}} > -2.0$ logits OR $p_{\text{Holm}} \ge 0.05$ | $\Delta_{\text{C}-\text{A}} = -0.365$ logits (95% CI $[-0.618, -0.094]$, $p_{\text{Holm}} = 0.0432$); $16/16$ scenes stay $> +13.3$ logits vs Human $-14.06$ | **CONFIRMED ($H_0$ holds practically; `PARTIAL / SMALL EFFECT` band statistically)** |
| **$H_1$ (Phonetic+TTS Moves Off AI Manifold)** | $\Delta_{\text{C}-\text{A}} \le -2.5$ logits, $p_{\text{Holm}} < 0.05$, `guard=0`, coherence preserved | Raw $\Delta = -0.365$ (closes only **1.2%** of the `29.9`-logit gap to Human); length-normalized `UB/1kT` $\Delta = +0.159$ ($p = 0.6263$) | **FALSIFIED (practically null on detector manifold)** |
| **$H_{2a}$ vs $H_{2b}$ (TTS Loop Causal Value)** | $H_{2b}$: $\Delta_{\text{C}-\text{B}} \le -1.0$ ($p_{\text{Holm}} < 0.05$) and/or Praat WAV shift toward Human | $\Delta_{\text{C}-\text{B}} = +0.022$ (95% CI $[-0.184, +0.233]$, $p_{\text{Holm}} = 0.8397$); Praat `pause_dur_npvi` $+3.30$ ($p=0.380$), `f0_sd` $+0.20$ st ($p=0.425$) | **$H_{2b}$ FALSIFIED / $H_{2a}$ CONFIRMED** (Note: TTS *did* curb Arm B's slack/sonority overshoots, secondary $p \le 0.026$) |
| **$H_3$ (Anti-Slack Compression `Arm D vs A`)** | Prediction: $\Delta_{\text{D}-\text{A}} \ge 0$ (falsified if $\le -2.0$) | Raw $\Delta_{\text{D}-\text{A}} = -0.452$ ($p_{\text{Holm}} = 0.0160$), **confounded by $-164.1$ fewer tokens (`-20%`)**. Per 1k tokens: `UB/1kT` $\Delta = +4.148$ ($d_z = +2.59, p = 0.0001$) | **INCONCLUSIVE ON RAW / CONFIRMATORY LENGTH CONFOUND** (Arm D is the *densest* AI signal per token) |
| **Manipulation Check (Phonetic/Prosodic Shift)** | Significant shift toward human norms on targeted phonetic features | **7 of 8 targeted features shifted strongly** ($p \le 0.009$, $d_z = 0.70$ to $3.82$; `breath_unit_npvi` `B-A +4.87, p=0.0091`; `C-A +4.43, p=0.0510`), while `sent_len_mean` overshot (`21.6w` vs human `11.5w`) | **CONFIRMED (with diagnosed sentence-length overshoot in autonomous v1.0)** |
| **Applied Case Study (*Dead Tickets* v3 vs Phonetic Final)** | Explicitly labeled `EXPLORATORY` (`N=4` scenes) | Raw UB $+15.805 \to +15.978$ (`+0.173`, longer text); `UB/1kT` `17.37 -> 15.16` (`-2.21`); Praat `pause_dur_npvi +9.34`, `f0_sd +0.24 st`, `f0_iqr +0.51 st`; TTS ear check fixed Scene 4 misread (`"your fun"` $\to$ `"your son"`) | **EXPLORATORY** |

**Bottom Line:** Surface phonetics and prosody genuinely distinguish human from AI fiction (`AUC = 0.9102` on 31 pure phonetic features in Phase 3, collapsing to `0.4970` under label permutation) and can be systematically steered by a phonetic-first framework + TTS sanity check to produce warmer, cleaner read-aloud rhythm. **However, closing the surface phonetic gap does NOT move a frozen post-trained LLM (`gemini-3.8-flash`) off `UltraBERT-150M`'s AI-writing manifold.** Every prompt-level arm (`A`, `B`, `C`, `D`) remained locked in a narrow `+15.41` to `+15.87` logit ceiling (versus `-14.06` for matched unseen human authors), because phonetic rewriting preserves deeper LLM syntactic-pragmatic templates (participial tail-clauses, micro-stage-direction choreography, and subword transition priors).

---

## 2. Experimental Design, Parity & Compute Hygiene

- **Detector (`UltraBERT-150M`):** Local checkpoint `~/.cache/fiction-prose-style/detector/model-fiction-scene` (`model.safetensors`, SHA-256 `b580a8da2a348f0985183d41670dac6fad868133ea3f1bc5587b54f933b297a3`, `trust_remote_code=False`, exact `fp32`, unmodified `detector.py` preprocessing). Evaluated exclusively on remote Google Colab T4 GPU (`phonetic-research`); Praat WAV acoustics evaluated exclusively on remote CPU Colab (`praat-cpu`). Zero local GPU/CPU ML compute used. Both Colab sessions were terminated immediately after downloads (`colab sessions` verified `0` active).
- **Determinism & Guardrails:** Exact `N=5` repeat check on Colab yielded `max_abs_diff = 0.0000000000`. Across all `96` confirmatory records and `4` case-study records, `detector.guard()` emitted **`0` warnings** and `0` non-finite scores. All `96` confirmatory scenes fit unchunked (`mean_chunks = 1.00`) inside `UltraBERT-150M`'s `1536`-token window.
- **Strict Split Hygiene (`research/splits.json`):**
  - Exploratory discovery (`val`): `N=32` unseen paired outlines (`human_val`, `ai_val`) from `ProseLang` (`pl2_raw_pack.json`).
  - Phase 3 smoke (`val_smoke`): `N=4` outlines from `val`.
  - Confirmatory holdout (`test`, `research/blind_test_outlines.json`): `N=16` outlines stratified across **16 distinct genres** and **16 unique unseen authors** (`seed=20261205`), with **0% author overlap** against `val` and `UltraBERT-150M` training data. Gold texts sealed in `research/sealed_test_refs.json` and never shown to any generator or critic.
  - Confirmatory holdout evaluated on `UltraBERT-150M` **EXACTLY ONCE** (`task-277`) after `research_ledger.py verify-locks` confirmed `all_locks_valid: true` (`10/10 OK`).
- **Four Matched Arms (`gemini-3.8-flash`, `temp=0.85`, `maxOutputTokens=8192`, `thinkingBudget=1024`, 2 passes each, strictly blind to UltraBERT):**
  - `Arm A` (`Control_AntiSlop`): Anti-slop literary draft $\to$ literary self-edit.
  - `Arm B` (`Phonetic_TextOnly`): `PHONETIC_FRAMEWORK.md` draft (`B_pass1`) $\to$ text-only prosodic self-edit.
  - `Arm C` (`Phonetic_Plus_TTS`): Exact same `B_pass1` $\to$ `gemini-3.8-flash-tts` (`Charon`) WAV $\to$ multimodal audio critic (`gemini-3.8-flash`, `temp=0.30`) $\to$ ear-driven revision.
  - `Arm D` (`NegativeControl_Compress`): Exact same `A_pass1` $\to$ strict Strunk-and-White compression stripping slack/unnecessary words.
- **Total Run Denominator (`research/results.tsv`, append-only):** **6 logged runs total** (`1` Phase 1 exploratory calibration `keep`, `1` Phase 3 truncation bug `crash` caught and fixed pre-confirmatory, `1` Phase 3 label-permutation negative control `keep`, `1` Phase 3 clean `val` smoke `keep`, `1` Phase 4 single confirmatory test `keep`, `1` Phase 4 exploratory *Dead Tickets* case study `keep`). Note: `phase4_confirmatory_test` logged `git_dirty=dirty` solely because new untracked output artifacts were present prior to final commit; all 10 hash-locked protocol/code/split files remained 100% unmodified (`all_locks_valid: true`).

---

## 3. Confirmatory Evidence Tables (`N = 16` Unseen Paired Scenes)

### Table 1: Arm-Level Summary (UltraBERT, Length, Guardrails, Blind Fidelity, & Key Phonetics)

| Arm | `UltraBERT` Mean (SD) | `> 0` | `UB / 1k Tok` | Margin over 1% Flag | Mean Tokens (Words) | Tok / Word | Guard Warns | Blind Fidelity / Coher. / Flow (Wins) | `bu_nPVI` | `slack/1k` | `sonority` | `fem_end` | `sent_len` | `the_open` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gold Human** | `-14.059` (`1.66`) | `0/16` | `-11.71` | `-5.93` | `1203.9` (`879.2`) | `1.369` | `0` | — | `68.87` | `11.10` | `3.643` | `0.566` | `11.50` | `0.041` |
| **Gold AI** | `+16.694` (`0.23`) | `16/16` | `+13.01` | `+24.95` | `1297.2` (`978.0`) | `1.327` | `0` | — | `65.26` | `7.01` | `3.626` | `0.540` | `10.95` | `0.120` |
| **Arm A (Control)** | `+15.866` (`0.64`) | `16/16` | `+19.27` | `+23.05` | `827.9` (`585.9`) | `1.413` | `0` | `4.38 / 4.69 / 4.38` (`5/16`) | `69.73` | `5.63` | `3.585` | `0.467` | `11.96` | `0.095` |
| **Arm B (Phonetic Text)** | `+15.479` (`0.76`) | `16/16` | `+19.98` | `+22.41` | `779.9` (`603.2`) | `1.292` | `0` | `4.56 / 4.56 / 4.44` (`4/16`) | `74.60` | `22.37` | `3.681` | `0.528` | `21.96` | `0.027` |
| **Arm C (Phonetic+TTS)** | `+15.501` (`0.81`) | `16/16` | `+19.43` | `+22.56` | `802.9` (`621.6`) | `1.292` | `0` | `4.59 / 4.44 / 4.25` (`2/16`) | `74.16` | `19.07` | `3.656` | `0.548` | `21.64` | `0.030` |
| **Arm D (Compress Ctrl)** | `+15.414` (`1.02`) | `16/16` | `+23.42` | `+21.70` | `663.8` (`460.0`) | `1.442` | `0` | `4.84 / 4.69 / 4.28` (`5/16`) | `64.59` | `1.38` | `3.577` | `0.466` | `9.43` | `0.079` |

*(Source: `research/phase5_stats.json`, `research/confirmatory_eval_results.json`, `research/confirmatory_fidelity_check.json`.)*

### Table 2: Preregistered Confirmatory Family (`m = 4`, Holm-Bonferroni FWER $\alpha=0.05$) & Length-Sensitivity

| Contrast | Primary Raw `UltraBERT` $\Delta$ | 95% Bootstrap CI ($B=10{,}000$) | Cohen's $d_z$ (Neg/16) | $p_{\text{perm}}$ | $p_{\text{Holm}}$ | Sensitivity: `UB / 1k Tok` $\Delta$ ($p_{\text{perm}}$) | Sensitivity: `Margin over Flag` $\Delta$ ($p_{\text{perm}}$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`H1`: C vs A** | **`-0.365`** | `[-0.618, -0.094]` | `-0.651` (`13/16`) | `0.0216` | **`0.0432`** | `+0.159` (`0.6263`) | `-0.489` (`0.0106`) |
| **`H1b`: B vs A** | **`-0.387`** | `[-0.657, -0.131]` | `-0.689` (`12/16`) | `0.0140` | **`0.0420`** | `+0.709` (`0.0464`) | `-0.635` (`0.0019`) |
| **`H2`: C vs B** | **`+0.022`** | `[-0.184, +0.233]` | `+0.051` (`6/16`) | `0.8397` | **`0.8397`** | `-0.550` (`0.0457`) | `+0.145` (`0.2201`) |
| **`H3`: D vs A** | **`-0.452`** | `[-0.880, -0.150]` | `-0.566` (`15/16`) | `0.0040` | **`0.0160`** | **`+4.148`** (`0.0001`, $d_z=+2.59$) | `-1.348` (`0.0001`) |

### Table 3: Phonetic & Prosodic Manipulation Checks (`N = 16` Paired Scenes)

| Feature | Human Ref | `Arm A` | `Arm B` | `Arm C` | `Arm D` | `C − A` ($d_z$, $p_{\text{perm}}$) | `C − B` ($p_{\text{perm}}$) | `D − A` ($d_z$, $p_{\text{perm}}$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `breath_unit_npvi` | `68.87` | `69.73` | `74.60` | `74.16` | `64.59` | `+4.43` (`+0.54`, `0.0510`) | `-0.44` (`0.7426`) | `-5.14` (`-1.11`, `0.0014`) |
| `breath_unit_cv` | `0.740` | `0.657` | `0.704` | `0.719` | `0.629` | `+0.062` (`+0.78`, `0.0065`) | `+0.015` (`0.2839`) | `-0.028` (`-0.67`, `0.0179`) |
| `slack_marker_per_1k` | `11.10` | `5.63` | `22.37` | `19.07` | `1.38` | `+13.44` (`+2.23`, `0.0001`) | **`-3.29`** (`0.0264`) | `-4.25` (`-1.56`, `0.0001`) |
| `sonority_mean` | `3.643` | `3.585` | `3.681` | `3.656` | `3.577` | `+0.072` (`+3.82`, `0.0001`) | **`-0.025`** (`0.0001`) | `-0.008` (`-0.35`, `0.1906`) |
| `feminine_ending_rate` | `0.566` | `0.467` | `0.528` | `0.548` | `0.466` | `+0.080` (`+0.80`, `0.0075`) | `+0.020` (`0.2562`) | `-0.001` (`-0.02`, `0.9331`) |
| `stress_lapse_rate` | `0.279` | `0.171` | `0.224` | `0.212` | `0.155` | `+0.041` (`+1.27`, `0.0002`) | `-0.012` (`0.0100`) | `-0.016` (`-0.66`, `0.0198`) |
| `the_opener_rate` | `0.041` | `0.095` | `0.027` | `0.030` | `0.079` | `-0.065` (`-0.70`, `0.0093`) | `+0.003` (`0.7507`) | `-0.016` (`-0.28`, `0.2648`) |
| `lax_vowel_ratio` | `0.565` | `0.576` | `0.554` | `0.557` | `0.570` | `-0.019` (`-0.88`, `0.0033`) | `+0.003` (`0.4032`) | `-0.006` (`-0.31`, `0.2364`) |
| `function_word_ratio` | `0.506` | `0.415` | `0.479` | `0.477` | `0.413` | `+0.062` (`+3.49`, `0.0001`) | `-0.002` (`0.3187`) | `-0.002` (`-0.09`, `0.7299`) |
| `sent_len_mean` | `11.50` | `11.96` | `21.96` | `21.64` | `9.43` | `+9.68` (`+3.17`, `0.0001`) | `-0.32` (`0.5396`) | `-2.53` (`-2.57`, `0.0001`) |
| `para_len_cv` | `0.930` | `0.658` | `0.742` | `0.759` | `0.662` | `+0.102` (`+0.42`, `0.1013`) | `+0.017` (`0.3376`) | `+0.004` (`+0.08`, `0.7699`) |

### Table 4: Objective Praat WAV Acoustics (`N = 8` Matched Confirmatory Triplets, `Charon` Voice)

| Acoustic Metric | Gold Human | `Arm A` | `Arm C` | `C − A` (95% CI, $p_{\text{perm}}$) | `Human − A` ($p_{\text{perm}}$) |
|---|---:|---:|---:|---:|---:|
| `pause_dur_npvi` | `63.16` | `63.95` | `67.26` | `+3.30` (`[-2.05, +9.43]`, `0.3796`) | `-0.79` (`0.8445`) |
| `breath_dur_npvi` | `64.82` | `65.06` | `65.40` | `+0.34` (`[-6.62, +7.15]`, `0.9316`) | `-0.24` (`0.9062`) |
| `f0_sd_semitones` | `4.08` | `3.55` | `3.75` | `+0.20` (`[-0.25, +0.63]`, `0.4252`) | `+0.53` (`0.0869`) |
| `f0_iqr_semitones` | `5.20` | `4.47` | `4.48` | `+0.01` (`[-0.68, +0.72]`, `0.9684`) | `+0.72` (`0.1944`) |
| `pause_count_per_min` | `28.13` | `28.12` | `26.25` | `-1.87` (`[-3.31, -0.40]`, `0.0546`) | `+0.01` (`1.0000`) |
| `speech_ratio` | `0.61` | `0.62` | `0.66` | **`+0.04`** (`[+0.02, +0.07]`, `0.0145`) | `-0.01` (`0.4741`) |

---

## 4. Mechanistic Diagnosis & Qualitative Spot-Check

Manual inspection of the best-scoring (`971ca142fe9b`, historical romance, `Arm C = +13.364` vs `Arm A = +14.288`) and worst-scoring (`1d80728cdfcd`, spy thriller, `Arm C = +16.409` vs `Arm A = +16.155`) confirmatory scenes confirms zero gibberish, high plot fidelity (`4.59/5`), and explains **three exact mechanisms** behind our results:

1. **Why UltraBERT Stayed at `+15.5` Despite Huge Phonetic Shifts:** Even after `Arm C` matched human norms on sonority (`3.656` vs `3.643`), feminine endings (`0.548` vs `0.566`), `The`-openers (`0.030` vs `0.041`), and Anglo-Saxon tokenization (`1.292` vs `1.413 tok/word`), `gemini-3.8-flash` retained unmistakable syntactic-pragmatic habits—especially **participial tail-clauses** (`"making her look like an absolute calla lily"`, `"casually sliding the floor plans..."`, `"grunting some dry remark..."`, `"cutting us off without looking up"`) and **cinematic micro-stage-direction choreography** (`"letting the word hang in the air for a long second"`). `UltraBERT-150M` responds overwhelmingly to these deeper token-transition and syntactic templates rather than surface prosody alone.
2. **Why `Arm D` Showed `-0.452` Raw Log-Odds (Length Confound Exposed):** `UltraBERT-150M` scores every confirmatory scene in a single unchunked pass (`max_len=1536`, `mean_chunks=1.00`), where raw logit magnitude scales with token count (`detector.json` 1% flag line drops from `+0.3` at 75 tokens to `-8.5` at 1400 tokens). `Arm D` stripped `164.1` tokens (`-20%`), lowering raw log-odds by `-0.452` while **spiking per-token AI density to `+23.42 / 1k tok`** (`+4.148` above `Arm A`, $p = 0.0001$). Similarly, `Arm B` (`780 tok`) and `Arm C` (`803 tok`) had `-48` and `-25` fewer BPE tokens than `Arm A` (`828 tok`) despite *more* words (`603` / `622` vs `586`) because plain spoken Anglo-Saxon words use fewer subwords per word (`1.292` vs `1.413`). That subword-count reduction likely accounts for a substantial share of the tiny `-0.37` raw shift (`UB/1kT` `C vs A = +0.159`, $p=0.6263$).
3. **Autonomous v1.0 Framework Overshoot & the Real Value of the TTS Loop:** Without explicit sentence-length guardrails, `Arm B` over-indexed on "winding breath sentences" (`sent_len_mean = 21.96w` vs Human `11.50w`) and packed synthetic slack (`22.37/1k` vs Human `11.10/1k`), raising `speech_ratio` to `0.66` (fewer pauses per minute: `26.25` vs Human `28.13`) and slightly lowering blind coherence (`4.56`/`4.44` vs `Arm A 4.69`). Crucially, **listening to TTS in `Arm C` caught and rolled back `Arm B`'s synthetic overshoots** (`slack -3.29/1k, p=0.0264`; `sonority -0.025, p=0.0001`; `UB/1kT -0.550, p=0.0457`).

---

## 5. Exploratory Applied Case Study: *Dead Tickets* (`v3` vs `dead-tickets-phonetic-final.md`)

Applying the exact Phonetic-First + TTS Listening loop by hand to `/home/aureal/djinn-story/dead-tickets.md` (`v3`, 2,754 words) -> `case_study/dead-tickets-phonetic-final.md` (3,263 words, `N=4` scenes, explicitly `EXPLORATORY`) corroborated both halves of our confirmatory finding:

- **UltraBERT-150M (`EXPLORATORY`):** Raw scene mean was unchanged (`+15.805 -> +15.978`, $\Delta = +0.173$, reflecting longer passages `4,298` vs `3,757` tokens; `0` guard warnings), while token-normalized `UB/1kT` dropped from **`17.37` to `15.16` (`-2.21`)**.
- **Phonetics & Praat WAV Acoustics (with Human-Calibrated Sentence Length `14.14w` vs Human `val` `13.83w`):**
  - `breath_unit_npvi`: `68.71 -> 75.44` (`+6.73`); `slack_marker_per_1k`: `7.59 -> 19.67` (`+12.08`); `sonority_mean`: `3.570 -> 3.609` (`+0.038`); `stress_lapse_rate`: `0.166 -> 0.191` (`+0.025`); `sent_len_mean`: `9.20 -> 14.14` (`+4.94`); `the_opener_rate`: `0.029 -> 0.000`.
  - Full-story Praat WAV (`dead-tickets.wav` 15.16m vs `phon_final_full.wav` 17.51m): **`pause_dur_npvi 63.57 -> 72.91` (`+9.34`)**, **`f0_sd_semitones 4.56 -> 4.79 st` (`+0.24`)**, **`f0_iqr_semitones 5.69 -> 6.20 st` (`+0.51`)**, **`pause_count_per_min 30.48 -> 27.47`** (matching Human `28.13`), **`speech_ratio 0.59 -> 0.62`** (matching Human `0.61`).
- **Concrete TTS Sanity-Check Catch:** Direct listening to all 4 rendered WAVs caught a subtle clutter-induced TTS misread in Scene 4 (`"and after all, I promised your son your natural days"` mispronounced as `"your fun"`). Cutting `"after all,"` eliminated the stumble cleanly in `phon_final_scene4.wav`.

---

## 6. Threats to Validity, v1.1 Framework Fixes & Next Falsification Experiment

### Threats to Validity
1. **Single Generator & Single Detector:** Confirmatory arms used `gemini-3.8-flash` and `UltraBERT-150M` (`model-fiction-scene`). Prompt-level sensitivity could differ on other LLM families (e.g., Claude/GPT) or non-DeBERTa detectors.
2. **Modest Sample Size (`N=16` text, `N=8` Praat WAVs):** Powered for $\ge 1.86$-logit shifts on UltraBERT; Praat WAV acoustics at `N=8` had wide confidence intervals (`pause_dur_npvi` 95% CI `[-2.05, +9.43]`).
3. **Token-Length Sensitivity of Raw UltraBERT Log-Odds:** Raw whole-scene log-odds shifts with subword token count even within a single 1536-token window (`Arm D` `-164` tokens yielded `-0.452` raw vs `+4.148` per 1k tokens). Future preregistrations must match **exact token count** (not just word count) or use length-calibrated residuals as primary metric.
4. **LLM-Judge Blind Fidelity:** Our blind fidelity/coherence check used `gemini-3.8-flash` as a blind randomized judge (same model family as generator, though blinded to arm identity); true human listener A/B preference tests remain future work.
5. **Untracked-File Dirty Tree Warning:** `phase4_confirmatory_test` was logged before committing the newly produced `runs/confirmatory_test/` outputs (`git_dirty=dirty`), though all 10 hash-locked files passed `verify-locks` (`all_locks_valid: true`).

### Concrete Framework v1.1 Improvements (Post-Confirmatory, Not Yet Tested)
1. **Hard Sentence-Length Band (`11–16` words mean, mixing `4–7w` short hits with `22–32w` longer curves):** Prevents the autonomous `21.6w` run-on bloat observed in `Arm B`/`C`.
2. **Slack Ceiling (`10–15` markers / 1k words, max 1 per 2–3 sentences):** Prevents synthetic slack stuffing (`22.4/1k` in `Arm B`).
3. **Anti-Participial & Anti-Choreography Syntax Rule:** Explicitly target the syntactic tells that survived phonetic rewriting (`", -ing"` trailing participial tails, `"letting the word hang"`, micro-stage-direction tags).

### Next Highest-Leverage Falsification Experiment
- **2×2 Factorial (`Syntactic/SFT vs Frozen Prompt` × `Phonetic+TTS v1.1 vs Control`) at Exact Token-Matched Length:** Test whether combining a human-book-tuned generator (e.g., `ProseLang` SFT weights) with Phonetic+TTS v1.1 achieves *both* negative UltraBERT log-odds (`< -5`) *and* human-matched Praat acoustic prosody (`f0_sd ~ 4.1 st`, `pause_dur_npvi ~ 70+`) in a blinded human listening test.
