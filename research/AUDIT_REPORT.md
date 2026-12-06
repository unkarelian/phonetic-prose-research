# Independent Adversarial Audit & Adjudication Report (`phonetic-prose-v1`)

Three independent, read-only `research` subagents audited commit `2a1c6abc39347e811c7a559d54820ba51aa40868` (`DRAFT_REPORT.md`, `LAB_NOTEBOOK.md`, `PROTOCOL.md`, `MODEL_INFO_SHEET.md`, `locks.json`, `splits.json`, `results.tsv`, `src/*.py`, `runs/confirmatory_test/all_generations.json`, and all raw JSON results) prior to final reporting. Every finding is recorded and adjudicated below.

---

## Summary of Auditor Verdicts

| Auditor | FATAL | MAJOR | MINOR | Clean / Verified Axes |
|---|---:|---:|---:|---|
| **1. Leakage & Reward-Hacking Auditor** | 0 | 4 (`L-01`–`L-04`) | 5 (`L-05`–`L-09`) | Zero train/val/test author overlap (exact & fuzzy across 57,867 human scenes); zero gold-text/UltraBERT prompt leakage; `10/10` SHA-256 locks verified; strict chronological lock $\to$ gen $\to$ single eval; `0/96` NaNs. |
| **2. Statistical & Methodology Auditor** | **1 (`FATAL-1`)** | 6 (`MAJOR-1`–`6`) | 4 (`MINOR-1`–`4`) | Holm-Bonferroni (`m=4`) verified exact (matches exact $2^{16}$ sign-flip); Phase 1 BH-FDR (`m=31`) verified exact; Praat `N=8` subset unbiased (first 8 outlines); `H2a` 80% rule verified (`106.2%`); word-count parity met. |
| **3. Claim-to-Artifact Verifier** | 0 | 2 (`C-M1`, `C-M2`) | 5 (`C-m1`–`C-m5`) | All primary UltraBERT stats, CIs, p-values, Holm p-values, Cohen's $d_z$, `54/54` Table 4 cells, `142/143` Table 3 cells, all 5 verbatim quotes, *Dead Tickets* Scene 4 edit, 6-run denominator, and model SHA-256 verified exact. |

---

## Adjudication of All FATAL and MAJOR Findings

### FATAL
1. **`[FATAL-1]` `UB / 1k tokens` is algebraically invalid for saturated neural log-odds (Statistical Auditor)**
   - **Finding:** Dividing saturated whole-scene log-odds (`~+15.5` across `580–1600` tokens, empirical within-arm slopes `0.09` to `-0.23`/100 tok) by `total_tokens / 1000` assumes linear proportionality through zero ($\approx +1.92$/100 tok), creating a mechanical $1/T$ denominator artifact (reductio ad absurdum: `Gold AI` at `+16.69` raw appears more human at `+13.01 / 1kT` than `Arm C` at `+19.43` solely due to being 1,297 tokens long). This fabricated the reported `+4.148` for `Arm D vs A`, `-0.550` for `C vs B`, and `-2.21` for *Dead Tickets*, and contradicted `margin_over_flag` (`-1.269` exact).
   - **Adjudication:** **ACCEPTED IN FULL.** Removed `UB / 1k tokens` as an evidentiary metric from `FINAL_REPORT.md` (replaced with an explicit methodological warning demonstrating *why* naive token division fails on saturated logits and why `margin_over_flag` shifts in the opposite direction). Reclassified `H3` honestly as `INCONCLUSIVE` (raw `-0.452`, $p_{\text{Holm}}=0.0160$, directionally opposed to $\ge 0$, skewed by 1 outlier `825eb5cd3d14` at `-3.219`, confounded by `-19.8%` length asymmetry, formal $\le -2.0$ falsification bar not crossed). Removed `UB / 1kT` claims for `C vs B` and *Dead Tickets*.

### MAJOR
2. **`[MAJOR-1]` Protocol Section 1 vs Section 3 Claim-Status Label Mismatch (Statistical Auditor)**
   - **Finding:** Under `PROTOCOL.md` Section 3 Decision Criteria, `(-2.5 < -0.365 < 0, p_Holm=0.0432 < 0.05)` strictly triggers `PARTIAL / SMALL EFFECT`, while Section 1 defines $H_0$ as `> -2.0` and $H_1$ as `<= -2.5`.
   - **Adjudication:** **ACCEPTED.** `FINAL_REPORT.md` explicitly reports the Section 3 label (`PARTIAL / SMALL EFFECT` statistically; `H1 <= -2.5` falsified / practical null vs human `-14.06`) and notes the minor internal threshold gap between `PROTOCOL.md` Sections 1 and 3.

3. **`[MAJOR-2]` & `[L-03]` Secondary Multiplicity, Preregistered Feature Count (`5/7`, not `7/8`), and Teaching-to-the-Test (Statistical, Leakage & Verifier Auditors)**
   - **Finding:** `PROTOCOL.md` preregistered **7** phonetic features (not 8); on `C vs A`, **5/7** survive Holm ($m=7$, $\alpha=0.05$) (`breath_unit_npvi` $p_{\text{raw}}=0.0510, p_{\text{Holm}}=0.1020$; `para_len_cv` $p_{\text{raw}}=0.1013, p_{\text{Holm}}=0.1020$). Moreover, `run_experiment.py` fed `14/21` single and `8/25` multi slack markers, `/l, m, n, r/`, and `"The [noun]..."` rules verbatim from `phonetics.py` into prompts.
   - **Adjudication:** **ACCEPTED.** `FINAL_REPORT.md` reports Holm-adjusted (`m=7`) results strictly on the 7 preregistered features (`5/7` significant on `C vs A`), labels all 4 extra features exploratory, and explicitly qualifies these manipulation checks as **instructed lexical/structural compliance checks** rather than emergent prosodic measurements.

4. **`[MAJOR-3]` Praat Selective Outcome Reporting, Failed Positive Control, & Missing `Arm B` (Statistical Auditor)**
   - **Finding:** `DRAFT_REPORT.md` omitted preregistered `intensity_sd_db` (`C-A = -0.04 dB, p=0.3398`), added 3 unpreregistered metrics (`speech_ratio` becomes $p_{\text{Holm}}=0.1015$ under $m=7$), failed the human positive control on `pause_dur_npvi` (`Gold Human 63.16 < Arm A 63.95, p=0.8445`), and omitted `Arm B` from Praat rendering (so Praat cannot isolate TTS causality for `H2b`).
   - **Adjudication:** **ACCEPTED.** `FINAL_REPORT.md` Table 4 restores `intensity_sd_db`, clearly partitions the 4 preregistered vs 3 exploratory metrics, reports `m=7` Holm p-values (`0/7` significant), explicitly discloses the failed Praat human-vs-AI positive control on `pause_dur_npvi` (preventing any claim that higher `pause_dur_npvi` moves "toward human prosody"), and notes `Arm B` was not rendered for Praat.

5. **`[MAJOR-4]` Blind LLM-Judge Position Bias ($p=0.0213$) & Buried Adverse `Arm C` Flow/Coherence Result (Statistical Auditor)**
   - **Finding:** `13/16` (81.3%) `best_read_aloud` wins landed in edge slots 0 or 3 (exact binomial $p=0.0213$), favoring `Arm A` (`11/16` edge slots) over `Arm C` (`6/16`). Same-model judge rated `Arm C` last on coherence (`4.44`, $p=0.0547$) and read-aloud flow (`4.25`, $p=0.0625$; `2/16` wins).
   - **Adjudication:** **ACCEPTED.** `FINAL_REPORT.md` prominently discloses both the edge-position bias ($p=0.0213$) and `Arm C`'s adverse coherence/flow scores without spin.

6. **`[MAJOR-5]` Unadjusted Power MDES, Underpowered `N=8` Praat, & `Arm D` Single-Outlier Skew (Statistical Auditor)**
   - **Finding:** Protocol MDES (`1.86`) ignored Holm step-1 $\alpha/4$ (`~2.31` at $\sigma_\Delta=2.5$); `N=8` Praat CIs are very wide; `825eb5cd3d14` (`-3.219`) accounts for 44% of `Arm D - A`'s `-0.452` mean (leave-one-out `N=15` mean = `-0.268`, 95% CI `[-0.402, -0.095]`, $p=0.0086$).
   - **Adjudication:** **ACCEPTED.** Added exact leave-one-outlier-out stats (`research/phase5_stats_audited.json`) and power/Praat precision caveats to `FINAL_REPORT.md`.

7. **`[MAJOR-6]` Overclaimed Syntactic-Only Mechanism Contradicts Phase 1 `neg_word_shuffle` (Statistical Auditor)**
   - **Finding:** Phase 1 within-sentence word-shuffling destroyed clause syntax yet left `16/16` AI scenes at `+15.76` (only `-1.03` below `+16.79`), proving `UltraBERT-150M` relies heavily on lexical/subword distributional frequencies beyond intact syntax.
   - **Adjudication:** **ACCEPTED.** Rewrote Section 4 mechanism synthesis to integrate Phase 1 `neg_word_shuffle` directly.

8. **`[L-01]` Arm C vs Arm B Compute/Architecture Confound (Leakage Auditor)**
   - **Finding:** `Arm C` used 3 LLM calls + 1 TTS call (including a dedicated `temp=0.30` critic call averaging `588.5` words) vs `Arm B`'s 2 LLM calls, confounding audio modality with a separate low-temperature analytical critic pass.
   - **Adjudication:** **ACCEPTED.** Downgraded all secondary `Arm C vs Arm B` interpretations in `FINAL_REPORT.md` to explicitly state the unidentifiable audio-vs-critic-call confound.

9. **`[L-02]` Arm D Prompt-Level Length Asymmetry (Leakage Auditor)**
   - **Finding:** `PROMPT_D_COMPRESS` omitted the `470–580` word target and lowered `min_words` from `320` to `240`, causing `-19.8%` fewer tokens.
   - **Adjudication:** **ACCEPTED.** Documented explicitly under `H3` and Threats to Validity.

10. **`[L-04]` Colab Missing System Dictionary (`guard()`) & `scene_passages` Bypass in `eval_ultrabert.py` (Leakage Auditor)**
    - **Finding:** Colab lacked `/usr/share/dict/words`, silently disabling the typo check (locally with active dictionary, **`0/64` generated confirmatory scenes** and **`0/4` case-study scenes** trigger any warning, while `1/16` `gold_human` [`dd95327b3df8`] triggers at 3% typos). Also `eval_ultrabert.py` ran `body_text(raw)` directly without `detector.scene_passages()`, pooling `14/96` records containing `_BREAK` markers asymmetrically across arms.
    - **Adjudication:** **ACCEPTED.** Corrected `FINAL_REPORT.md` to report exact active-dictionary local `guard()` results (`0/64` generated, `0/4` case study, `1/16` gold human) and explicitly documented whole-text pooling vs `scene_passages` (without modifying locked `eval_ultrabert.py` or `MODEL_INFO_SHEET.md` so all 10 locks stay valid).

11. **`[C-M1]` & `[L-06]` / `[MINOR-2]` `UltraBERT-150M` Context Window (`2048`, not `1536`) (All 3 Auditors)**
    - **Finding:** `detector.json` has `"max_len": 2048` (not `1536`); `dd95327b3df8__gold_ai` has `1,611` tokens scored in 1 chunk.
    - **Adjudication:** **ACCEPTED.** Fixed to `2048` in `FINAL_REPORT.md` and appended correction note in `LAB_NOTEBOOK.md`.

12. **`[C-M2]` & `[MINOR-1]` `Margin over 1% Flag` Linear vs Log Interpolation Discrepancy (Statistical & Verifier Auditors)**
    - **Finding:** `phase5_stats.json` used piecewise-linear interpolation instead of `detector.py`'s log-token `passage_flags[0]`, causing `0.014`–`0.159` discrepancies.
    - **Adjudication:** **ACCEPTED.** Recomputed exact `margin_over_flag` directly from `confirmatory_eval_results.json`'s `passage_flags[0]` in `research/phase5_stats_audited.json` and updated `FINAL_REPORT.md` Tables 1 & 2.

---

## Adjudication of All MINOR Findings

- **`[C-m1]`–`[C-m5]` (Rounding, word-count definitions, SD `ddof`, crash word count):** Fixed in `FINAL_REPORT.md` (`sent_len_mean C-A = +9.67`, *Dead Tickets* v3 `bu_nPVI = 68.70`, explicit whitespace vs regex word counts `3,263 / 3,285`, Phase 3 crash 4-arm mean `80.06` [Arm C `73.5`], Arm C min `+13.36` vs Arm D min `+11.88`).
- **`[L-05]` & `[MINOR-3]` (Git-freeze timing, `git_dirty=dirty`, missing external lock entries, `results.tsv` note):** Documented transparently in `FINAL_REPORT.md` Hygiene & Threats to Validity (append-only `results.tsv` and `locks.json` left unmodified to preserve audit trail).
- **`[L-07]`–`[L-09]` (Prompt length asymmetry A vs B, unused `FRAMEWORK_PATH`, `"human"` wording in 2 prompt lines, per-scene word overshoots, empty `group`/`condition` metadata):** Documented transparently in `FINAL_REPORT.md` Threats to Validity.
