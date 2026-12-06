# Lab Notebook — Phonetic-First AI Writing Framework (`phonetic-prose-v1`)

## Entry 1 — Phase 1 Exploratory Discovery & Pipeline Calibration (2026-12-05)

### Observation (Raw Executed Artifacts)
- **Colab Environment:** `phonetic-research` (T4 GPU), `UltraBERT-150M` (`model-fiction-scene`, SHA-256 `b580a8da2a348f0985183d41670dac6fad868133ea3f1bc5587b54f933b297a3`), exact `fp32`, `trust_remote_code=False`, unmodified `detector.py` preprocessing.
- **Artifact:** `research/phase1_results.json` (84 records, elapsed 28.70s), `research/phase1_bh_summary.json`.
- **Determinism Check (`N=5`):** `max_abs_diff = 0.0000000000`.
- **UltraBERT-150M Scores (`val`, strictly unseen authors):**
  - `human_val` (`N=32`): mean `-14.31`, median `-14.74`, sd `1.17`, `0/32` (`0.0%`) > 0, `0/32` over 1% flag, `0` guard warnings.
  - `ai_val` (`N=32`): mean `+16.79`, median `+16.83`, sd `0.20`, `32/32` (`100.0%`) > 0, `32/32` over 1% flag, `0` guard warnings.
  - `neg_word_shuffle` (`N=16`, within-sentence word shuffle of `ai_val`): mean `+15.76`, median `+15.82`, sd `0.23`, `16/16` > 0. *(Note: within-sentence shuffling retains AI lexical distribution/punctuation for bidirectional UltraBERT; separate lexical/label-permutation negative control planned in Phase 3.)*
  - `dead_tickets_v3` (`N=4` scenes): mean `+15.80` (`S1 +16.17`, `S2 +16.56`, `S3 +15.68`, `S4 +14.81`), `4/4` > 0, `0` guard warnings.
- **BH-FDR Surviving Phonetic/Prosodic Differences (`human_val` vs `ai_val`, `N=32` pairs, 10/31 features at `p_BH < 0.05`):**
  - `breath_unit_npvi`: H `73.23` vs AI `66.00` (`Δ = +7.24`, $d_z = +1.19$, `p_BH = 0.00103`) [Dead Tickets: `68.71`]
  - `lax_vowel_ratio`: H `0.554` vs AI `0.568` (`Δ = -0.014`, $d_z = -0.84$, `p_BH = 0.00103`) [Dead Tickets: `0.530`]
  - `the_opener_rate`: H `0.038` vs AI `0.104` (`Δ = -0.066`, $d_z = -0.75$, `p_BH = 0.00103`)
  - `slack_marker_per_1k`: H `14.56` vs AI `8.74` (`Δ = +5.82`, $d_z = +0.66$, `p_BH = 0.00155`) [Dead Tickets: `7.59`]
  - `breath_unit_cv`: H `0.746` vs AI `0.681` (`Δ = +0.065`, $d_z = +0.70$, `p_BH = 0.00258`)
  - `sonority_mean`: H `3.652` vs AI `3.631` (`Δ = +0.021`, $d_z = +0.71$, `p_BH = 0.00258`) [Dead Tickets: `3.570`]
  - `para_len_cv`: H `0.909` vs AI `0.701` (`Δ = +0.207`, $d_z = +0.50$, `p_BH = 0.01107`) [Dead Tickets: `0.624`]
  - `oov_rate`: H `0.014` vs AI `0.009` (`Δ = +0.005`, $d_z = +0.38$, `p_BH = 0.01472`)
  - `sent_len_mean`: H `13.83` vs AI `11.70` (`Δ = +2.13`, $d_z = +0.45$, `p_BH = 0.02893`) [Dead Tickets: `9.20`]
  - `function_word_ratio`: H `0.510` vs AI `0.529` (`Δ = -0.019`, $d_z = -0.47$, `p_BH = 0.02914`) [Dead Tickets: `0.467`]
  - Borderline: `stress_lapse_rate` H `0.281` vs AI `0.262` (`p_raw=0.021`, `p_BH=0.059`, Dead Tickets `0.166`); `feminine_ending_rate` H `0.551` vs AI `0.512` (`p_raw=0.026`, `p_BH=0.066`, Dead Tickets `0.438`).

### Interpretation
- `dead-tickets.md` sits deeply in `UltraBERT-150M`'s AI manifold (`+15.80`) despite zero lexical slop flags and clean TTS pronunciation, exhibiting extreme hyper-compression (`sent_len_mean=9.20`, `slack_marker_per_1k=7.59`, `stress_lapse_rate=0.166`, `sonority_mean=3.570`, `feminine_ending_rate=0.438`).
- The #1 empirical phonetic separator between human and AI prose on identical outlines is `breath_unit_npvi` ($d_z=+1.19$), followed by open/long vowel share, low `"The"` openers, high sonority, and nearly 2× higher spoken slack/cushion markers (`14.56` vs `8.74` / 1k words)—directly grounding our `PHONETIC_FRAMEWORK.md` principles prior to locking `PROTOCOL.md` and `splits.json`.


---

## Entry 2 — Phase 2–3 Preregistration, Bug Catch, Negative Control & Smoke Test (2026-12-05)

### Observation (Raw Executed Artifacts)
- **Preregistration & Locks (`research/locks.json`):** Locked 10 files (`PROTOCOL.md`, `MODEL_INFO_SHEET.md`, `splits.json`, `blind_test_outlines.json`, `sealed_test_refs.json`, `PHONETIC_FRAMEWORK.md`, `src/eval_ultrabert.py`, `src/phonetics.py`, `src/acoustic_wav.py`, `src/run_experiment.py`). Zero overlap between `val` (`N=32`), confirmatory `test` (`N=16`, 16 unseen authors × 16 genres), and `UltraBERT-150M` training authors.
- **Bug Caught in Phase 3 (`phase3_val_smoke_v1_truncated`, status=`crash`):** On `N=4` `val` smoke outlines, `gemini-3.8-flash` internal thinking tokens consumed `maxOutputTokens=2400`, truncating generated scenes to ~74 words. Logged crash in `results.tsv`, documented pre-confirmatory amendment in `PROTOCOL.md`, fixed `src/run_experiment.py` (`maxOutputTokens=8192`, `thinkingBudget=1024`, filter `not p.get("thought")`, assert `finishReason == "STOP"` and `min_words`), and re-locked prior to touching any test outline.
- **Label-Permutation Negative Control (`phase3_phonetic_neg_control`, status=`keep`):** 4-fold logistic regression on the 31 pure phonetic features (`N=64` `val` scenes) achieved `AUC = 0.9102`, collapsing cleanly to `0.4970` (`sd = 0.0954`, 50 permutations) under shuffled labels.
- **Clean Phase 3 Smoke (`phase3_val_smoke_v2`, status=`keep`, `research/phase3_smoke_results.json`):** `N=4` `val` outlines × 4 arms produced clean word counts (`A=555w`, `B=562w`, `C=595w`, `D=429w`), `0` guard warnings, strong phonetic shifts (`bu_nPVI 65.6 -> 77.1`, `slack 5.7 -> 20.8`, `sonority 3.593 -> 3.673`), Praat `pause_dur_npvi 61.2 -> 72.6`, and UltraBERT means `A=+15.88`, `B=+15.64`, `C=+14.92`, `D=+15.09`. Identified token-length confound risk for `Arm D` prior to confirmatory run.

---

## Entry 3 — Phase 4–5 Confirmatory Test, Praat Acoustics & Exploratory Case Study (2026-12-05)

### Observation (Raw Executed Artifacts)
- **Lock Verification:** `research_ledger.py verify-locks` returned `all_locks_valid: true` (`10/10 OK`) both immediately prior to generation (`task-229`) and immediately prior to the single Colab confirmatory evaluation (`task-277`).
- **Artifacts:**
  - `runs/confirmatory_test/all_generations.json` (`16` unseen outlines × `4` arms = `64` scenes, `0` retries/truncations)
  - `research/confirmatory_eval_results.json` (`96` records scored in a single Colab T4 pass: `64` generated + `16` gold human + `16` gold AI; `0` NaNs, `0` guard warnings, `mean_chunks = 1.00` unchunked inside `max_len=1536`)
  - `research/confirmatory_praat_results.json` (`24` matched confirmatory WAVs across `N=8` triplets + `2` full-story *Dead Tickets* WAVs, run on CPU Colab `praat-cpu`, immediately stopped afterward; `0` active Colab sessions verified)
  - `research/confirmatory_fidelity_check.json` (blind randomized 4-arm audit by `gemini-3.8-flash`, `seed=20261205`)
  - `research/case_study_eval_results.json` (`4` scenes of `case_study/dead-tickets-phonetic-final.md`, explicitly `exploratory`)
  - `research/phase5_stats.json` (all `stats_toolkit.py` paired bootstrap $B=10{,}000$, paired permutation $B=10{,}000$, and Holm-Bonferroni $m=4$ outputs)
- **Note on Ledger Hygiene Warning:** `phase4_confirmatory_test` logged `git_dirty=dirty` solely because newly generated untracked output artifacts (`runs/confirmatory_test/`, `research/confirmatory_eval_results.json`, `case_study/`) were not yet committed; all 10 locked protocol/code/split files remained 100% unmodified (`all_locks_valid: true`).
- **Confirmatory Primary UltraBERT Results (`N=16` paired unseen scenes, Holm FWER $m=4$, $\alpha=0.05$):**
  - Means: `gold_human = -14.059` (`0/16 > 0`), `gold_ai = +16.694` (`16/16 > 0`), `arm_a = +15.866` (`16/16 > 0`), `arm_b = +15.479` (`16/16 > 0`), `arm_c = +15.501` (`16/16 > 0`), `arm_d = +15.414` (`16/16 > 0`).
  - `H1 (C vs A)`: $\Delta = -0.365$, 95% CI $[-0.618, -0.094]$, $d_z = -0.651$ (`13/16` neg), $p_{\text{perm}} = 0.0216$, $p_{\text{Holm}} = 0.0432$ (`sig=True`, **FALSIFIED vs preregistered `-2.5` practical threshold**; confirms $H_0$ `> -2.0`).
  - `H1b (B vs A)`: $\Delta = -0.387$, 95% CI $[-0.657, -0.131]$, $d_z = -0.689$ (`12/16` neg), $p_{\text{perm}} = 0.0140$, $p_{\text{Holm}} = 0.0420$.
  - `H2 (C vs B)`: $\Delta = +0.022$, 95% CI $[-0.184, +0.233]$, $d_z = +0.051$, $p_{\text{perm}} = 0.8397$, $p_{\text{Holm}} = 0.8397$ (**NULL / $H_{2a}$ confirmed, $H_{2b}$ falsified**).
  - `H3 (D vs A)`: raw $\Delta = -0.452$, 95% CI $[-0.880, -0.150]$, $d_z = -0.566$, $p_{\text{perm}} = 0.0040$, $p_{\text{Holm}} = 0.0160$ — **length-confounded** (`Arm D` dropped `-164.1` tokens, `-20%` length). On length-normalized `UB/1kT`, `D vs A = +4.148` ($d_z = +2.59, p = 0.0001$, highest AI density), `C vs A = +0.159` ($p = 0.6263$, null), `C vs B = -0.550` ($p = 0.0457$).
- **Phonetic Manipulation & Overshoot Diagnosis (`N=16`):**
  - Massive intended shifts (`C vs A`): `slack_marker_per_1k +13.44` ($d_z=+2.23, p=0.0001$), `sonority_mean +0.072` ($d_z=+3.82, p=0.0001$), `feminine_ending_rate +0.080` ($d_z=+0.80, p=0.0075$), `stress_lapse_rate +0.041` ($d_z=+1.27, p=0.0002$), `the_opener_rate -0.065` ($d_z=-0.70, p=0.0093$), `breath_unit_cv +0.062` ($d_z=+0.78, p=0.0065$), `breath_unit_npvi +4.43` ($d_z=+0.54, p=0.0510$; `B vs A +4.87, p=0.0091`).
  - Unintended overshoots in autonomous v1.0 execution: `sent_len_mean` bloated from `11.96` (`Arm A`, human `11.50`) to `21.96` (`Arm B`) / `21.64` (`Arm C`), and `slack` overshot human `11.10` to `22.37` (`Arm B`). Crucially, the TTS listening pass in `Arm C` significantly **tempered** `Arm B`'s overshoots (`slack -3.29, p=0.0264`; `sonority -0.025, p=0.0001`; `UB/1kT -0.550, p=0.0457`).
- **Confirmatory Praat Acoustics (`N=8` matched triplets, `Charon`):** `pause_dur_npvi` `63.95 -> 67.26` (`+3.30, p=0.380`), `f0_sd_semitones` `3.55 -> 3.75` (`+0.20, p=0.425`; Human `4.08`), `speech_ratio` `0.62 -> 0.66` (`+0.04, p=0.0145`, reflecting Arm C's 21.6w run-on sentences vs Human `0.61`).
- **Exploratory *Dead Tickets* Case Study (`N=4` scenes, human-curated sentence length `14.1w`):** Raw UB `+15.805 -> +15.978` (`+0.173`, longer text `4,298` vs `3,757` tok), `UB/1kT` `17.37 -> 15.16` (`-2.21`), Praat `pause_dur_npvi` `63.57 -> 72.91` (`+9.34`), `f0_sd` `4.56 -> 4.79 st` (`+0.24`), `f0_iqr` `5.69 -> 6.20 st` (`+0.51`), `pause_count_per_min` `30.48 -> 27.47` (matching Human `28.13`), and direct TTS listening caught and fixed a real phonetic clutter misread in Scene 4 (`"your fun"` -> `"your son"`).

### Interpretation
- **Core Scientific Finding (Two Orthogonal Dimensions):** Surface phonetics/prosody is a real, high-signal dimension separating human from AI fiction (`AUC = 0.91` on pure phonetics; large acoustic improvements when sentence length is calibrated), **yet** prompt-level phonetic/TTS rewriting leaves a frozen LLM's deeper syntactic-discourse signature (participial tail-clauses, cinematic stage-direction micro-beats, subword transition priors) virtually untouched to a fine-tuned 150M classifier (`UltraBERT-150M` stays at `+15.5` vs human `-14.1`). Prompt-level phonetics optimizes *how prose sounds aloud*; exiting the AI manifold requires changing the underlying syntactic/generative distribution (consistent with `ProseLang`'s SFT finding).


---

## Entry 4 — Phase 6 Independent Adversarial Audit Adjudication & Corrections (2026-12-05)
- Audited commit `2a1c6abc3934` via 3 independent read-only subagents (`research/AUDIT_REPORT.md`).
- **Key Corrections Applied in `research/FINAL_REPORT.md` & `research/phase5_stats_audited.json`:**
  1. Retired `UB / 1k tokens` (`FATAL-1`: invalid $1/T$ denominator artifact on saturated log-odds) and reclassified `H3` as `INCONCLUSIVE` (raw `-0.452`, $p_{\text{Holm}}=0.0160$, single-outlier LOO `N=15` mean `-0.268`, $p=0.0086$).
  2. Fixed `UltraBERT-150M` window size (`max_len=2048`, not `1536`) and recomputed exact `margin_over_flag` from `passage_flags[0]` (`detector.py` log-token interpolation).
  3. Reported strictly on the `7` preregistered phonetic features (`5/7` Holm-sig on `C vs A`, qualified as instructed lexical/structural compliance) and restored omitted Praat `intensity_sd_db` (`0/7` Holm-sig; disclosed failed Praat human-vs-AI positive control on `pause_dur_npvi` and missing `Arm B`).
  4. Disclosed blind LLM-judge edge-position bias ($p=0.0213$), `Arm C` last-place coherence/flow scores, `Arm C vs B` 3-call-vs-2-call compute confound, Phase 1 `neg_word_shuffle` lexical-prior evidence, and local active-dictionary `guard()` verification (`0/64` generated confirmatory, `0/4` case-study, `1/16` gold human).
