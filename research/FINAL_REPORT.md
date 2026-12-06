# Final Audited Research Report: Phonetic-First AI Writing Framework & TTS Sanity Check (`phonetic-prose-v1`)

- **Audit Status:** **AUDITED & ADJUDICATED** against 3 independent read-only adversarial audits (`research/AUDIT_REPORT.md`). All `FATAL`, `MAJOR`, and `MINOR` findings resolved; all `10/10` locked protocol/code/split SHA-256 hashes remain intact (`all_locks_valid: true`).
- **Artifacts:** `research/PROTOCOL.md`, `research/LITERATURE_AND_THEORY.md`, `PHONETIC_FRAMEWORK.md`, `research/confirmatory_eval_results.json`, `research/confirmatory_praat_results.json`, `research/confirmatory_fidelity_check.json`, `research/phase5_stats.json`, `research/phase5_stats_audited.json`, `research/results.tsv`, `research/AUDIT_REPORT.md`, `case_study/dead-tickets-phonetic-final.md`.

---

## 1. Executive Verdict & Claim Status

| Hypothesis / Claim | Preregistered Decision Rule (`PROTOCOL.md`) | Observed Result (`N = 16` paired unseen scenes) | Audited Claim Status |
|---|---|---|---|
| **$H_1$ vs $H_0$ (`Arm C` vs `Arm A`, Primary `UltraBERT`)** | Sec. 3: `CONFIRMATORY H1` if $\Delta \le -2.5, p_{\text{Holm}} < 0.05$; `PARTIAL / SMALL EFFECT` if $-2.5 < \Delta < 0, p_{\text{Holm}} < 0.05$; Sec. 1 defines $H_0$ practical null as $\Delta > -2.0$ | $\Delta_{\text{C}-\text{A}} = -0.365$ logits (95% CI $[-0.618, -0.094]$, $d_z = -0.651$, $p_{\text{perm}} = 0.0216$, $p_{\text{Holm}} = 0.0432$); closes **1.2%** of `29.9`-logit gap to Human (`-14.06`); `16/16` Arm C scenes stay $> +13.36$ | **`PARTIAL / SMALL EFFECT` (statistically significant) / `H1 (<= -2.5) FALSIFIED` (practical null on detector manifold)** |
| **$H_{2a}$ vs $H_{2b}$ (`Arm C` vs `Arm B`, TTS Loop Ablation)** | $H_{2a}$: `Arm B` captures $\ge 80\%$ of `C-A` & `C-B` NS; $H_{2b}$: $\Delta_{\text{C}-\text{B}} \le -1.0$ ($p_{\text{Holm}} < 0.05$) and/or Praat WAV shift | `Arm B` captures **106.2%** of `C-A` ($\Delta_{\text{B}-\text{A}} = -0.387, p_{\text{Holm}} = 0.0420$); $\Delta_{\text{C}-\text{B}} = +0.022$ (95% CI $[-0.184, +0.233]$, $p_{\text{Holm}} = 0.8397$); `0/7` Praat metrics survive Holm (`m=7`); `Arm B` not rendered in Praat | **`H2b FALSIFIED` / `H2a CONFIRMED` on UltraBERT** (Praat cannot isolate `C vs B`) |
| **$H_3$ (`Arm D` Compress vs `Arm A`, Anti-Slack Neg. Control)** | Prediction: $\Delta_{\text{D}-\text{A}} \ge 0$ (falsification bar: $\Delta \le -2.0, p_{\text{Holm}} < 0.05$) | Raw $\Delta_{\text{D}-\text{A}} = -0.452$ (95% CI $[-0.880, -0.150]$, $p_{\text{Holm}} = 0.0160$), skewed by 1 outlier (`825eb5cd3d14`: `-3.219`; LOO `N=15` mean `-0.268`, $p=0.0086$) and confounded by `-19.8%` length drop (`-164.1` tokens) | **`INCONCLUSIVE`** (directionally opposed to $\ge 0$, confounded by length asymmetry; formal $\le -2.0$ falsification bar not crossed) |
| **Phonetic Compliance Check (`7` Preregistered Features)** | Shift toward human norms on the 7 features in `PROTOCOL.md` §3.1 | **5 of 7** preregistered features survive Holm (`m=7`, $\alpha=0.05$) on `C vs A` (`slack`, `sonority`, `feminine_ending`, `stress_lapse`, `the_opener`; `bu_nPVI` $p_{\text{raw}}=0.0510$, `para_len_cv` $p_{\text{raw}}=0.1013$); `sent_len` overshot (`21.6w` vs human `11.5w`) | **CONFIRMED AS INSTRUCTED COMPLIANCE** (qualified: prompt listed verbatim markers from `phonetics.py`) |
| **Applied Case Study (*Dead Tickets* v3 vs Phonetic Final)** | Explicitly preregistered `EXPLORATORY` (`N = 4` scenes) | Raw `UltraBERT`: `+15.805 -> +15.978` (`+0.173`, `0/4` guard warnings); `sent_len 9.20 -> 14.14w`; Praat `pause_dur_npvi 63.57 -> 72.91`, `f0_sd 4.56 -> 4.79 st`, `f0_iqr 5.69 -> 6.20 st`; direct TTS listening fixed Scene 4 misread (`"your fun"` $\to$ `"your son"`) | **`EXPLORATORY`** |

*(Protocol note: `PROTOCOL.md` had a slight internal boundary gap between §1 [$H_0$: $\Delta > -2.0$] and §3 [`PARTIAL / SMALL EFFECT`: $-2.5 < \Delta < 0, p_{\text{Holm}} < 0.05$]; both are reported transparently above.)*

**Core Scientific Conclusion:**
1. **Surface phonetics and prosody ARE a real, separable signal of human vs. AI prose** (Phase 1: 10/31 features survive BH-FDR on unseen paired scenes; Phase 3 negative control: pure 31-feature phonetic classifier achieves `AUC = 0.9102` and collapses to `0.4970` [`sd=0.0954`] under label permutation).
2. **Yet prompt-level phonetic/prosodic rewriting + TTS listening does NOT move a frozen post-trained LLM (`gemini-3.8-flash`) off `UltraBERT-150M`'s AI-writing manifold.** Every prompt-level arm (`A`, `B`, `C`, `D`) stayed clustered in a tight `+15.41` to `+15.87` logit ceiling versus `-14.06` for unseen human authors. Combined with Phase 1's within-sentence word-shuffle control (`+15.76` even after destroying clause syntax), this demonstrates that `UltraBERT-150M`'s AI manifold is anchored primarily in **deep lexical/subword distributional frequencies and residual syntactic templates** that surface prosodic prompting leaves intact.

---

## 2. Experimental Parity, Split Hygiene & Denominator Summary

- **Compute & Determinism:** All `UltraBERT-150M` (`model-fiction-scene`, `model.safetensors` SHA-256 `b580a8da2a348f0985183d41670dac6fad868133ea3f1bc5587b54f933b297a3`, `fp32`, `trust_remote_code=False`, `max_len=2048`) inference ran on remote Colab T4 (`phonetic-research`); Praat WAV acoustics ran on remote CPU Colab (`praat-cpu`). Zero local ML compute used; both VMs terminated immediately (`colab sessions` = `0`). Repeat determinism check (`N=5`): `max_abs_diff = 0.0000000000`. All `96` confirmatory records fit unchunked (`mean_chunks = 1.00`, max `1,611` tokens $\le 2048$) with `0` NaNs.
- **Active-Dictionary Guardrail Verification (Post-Audit Check):** Colab lacked `/usr/share/dict/words`, silently disabling `detector.py`'s typo check during Colab scoring (`0/96` reported). Independent re-verification using local unmodified `detector.py` with `/usr/share/dict/words` active confirmed **`0/64` generated confirmatory scenes** (`max typo = 2.40%`) and **`0/4` case-study scenes** (`max typo = 0.80%`) triggered any warning (while `1/16` `gold_human` scenes, `dd95327b3df8`, triggered at 3% typos). Note also that `eval_ultrabert.py` scored each scene via `body_text()` as a single whole-text passage rather than calling `detector.scene_passages()` (`14/96` records contained internal `_BREAK` delimiters).
- **Zero-Leakage Splits (`research/splits.json`):** Exploratory `val` (`N=32`), Phase 3 smoke (`N=4` from `val`), Confirmatory `test` (`N=16`, **16 distinct genres × 16 unique unseen authors**, `seed=20261205`). Independent audit verified **0 exact or fuzzy author/scene overlap** against `val`, `pl2_raw_pack` train (`N=1,200`), and `57,867` source human scenes, and **0** gold-text or detector-term leaks into prompts. Confirmatory holdout was scored on `UltraBERT-150M` **EXACTLY ONCE** (`task-277`) with `10/10` SHA-256 locks verified valid (`all_locks_valid: true`).
- **Full Run Denominator (`research/results.tsv`, append-only):** **6 logged runs total** (`1` Phase 1 calibration `keep`, `1` Phase 3 truncation bug `crash` [4-arm mean `80.06` whitespace words, Arm C `73.5`, fixed & re-locked pre-confirmatory], `1` Phase 3 label-permutation negative control `keep`, `1` Phase 3 clean `val` smoke `keep`, `1` Phase 4 single confirmatory test `keep`, `1` Phase 4 exploratory case study `keep`). *Hygiene note:* `phase4_confirmatory_test` was evaluated and logged before committing newly created output files (`git_dirty=dirty`, violating `PROTOCOL.md` L63's commit-before-eval ordering), though all 10 hash-locked files remained 100% unchanged throughout.

---

## 3. Audited Evidence Tables (`N = 16` Unseen Paired Scenes)

### Table 1: Arm-Level Summary (Exact Raw `UltraBERT`, Exact `passage_flags[0]` Margin, Length, Blind Judge, & Key Phonetics)

| Arm | `UltraBERT` Mean (SD) | `> 0` | Exact Margin over 1% Flag (`passage_flags[0]`) | Mean Tokens (Regex / WS Words) | Tok / Word | Local Guard Warns | Blind Judge: Fid / Coh / Flow (Wins*) | `bu_nPVI` | `slack/1k` | `sonority` | `fem_end` | `sent_len` | `the_open` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gold Human** | `-14.059` (`1.66`) | `0/16` | `-5.88` | `1203.9` (`879.2` / `861.1`) | `1.369` | `1/16` | — | `68.87` | `11.10` | `3.643` | `0.566` | `11.50` | `0.041` |
| **Gold AI** | `+16.694` (`0.23`) | `16/16` | `+24.98` | `1297.2` (`978.0` / `960.3`) | `1.327` | `0/16` | — | `65.26` | `7.01` | `3.626` | `0.540` | `10.95` | `0.120` |
| **Arm A (Control)** | `+15.866` (`0.64`) | `16/16` | `+23.13` | `827.9` (`585.9` / `570.9`) | `1.413` | `0/16` | `4.38 / 4.69 / 4.38` (`5/16`) | `69.73` | `5.63` | `3.585` | `0.467` | `11.96` | `0.095` |
| **Arm B (Phonetic Text)** | `+15.479` (`0.76`) | `16/16` | `+22.52` | `779.9` (`603.2` / `593.1`) | `1.292` | `0/16` | `4.56 / 4.56 / 4.44` (`4/16`) | `74.60` | `22.37` | `3.681` | `0.528` | `21.96` | `0.027` |
| **Arm C (Phonetic+TTS)** | `+15.501` (`0.81`) | `16/16` | `+22.65` | `802.9` (`621.6` / `611.6`) | `1.292` | `0/16` | `4.59 / 4.44 / 4.25` (`2/16`) | `74.16` | `19.07` | `3.656` | `0.548` | `21.64` | `0.030` |
| **Arm D (Compress Ctrl)** | `+15.414` (`1.02`) | `16/16` | `+21.86` | `663.8` (`460.0` / `448.6`) | `1.442` | `0/16` | `4.84 / 4.69 / 4.28` (`5/16`) | `64.59` | `1.38` | `3.577` | `0.466` | `9.43` | `0.079` |

*\*Blind Judge Warning:* Same-model judge (`gemini-3.8-flash`) exhibited statistically significant **edge-position bias** (`13/16 = 81.3%` wins in slots 0 or 3, exact binomial $p = 0.0213$; `Arm A` drew `11/16` edge slots vs `Arm C` `6/16`). Notably, `Arm C` still finished **last** on `narrative_coherence` (`4.44` vs `Arm A 4.69`, $p=0.0547$) and `read_aloud_flow` (`4.25` vs `Arm B 4.44`, $p=0.0625$).

### Table 2: Preregistered Confirmatory Family (`m = 4`, Holm-Bonferroni FWER $\alpha = 0.05$)

| Contrast | Primary Raw `UltraBERT` $\Delta$ | 95% Bootstrap CI ($B=10{,}000$) | Cohen's $d_z$ (Neg/16) | $p_{\text{perm}}$ | $p_{\text{Holm}}$ | Exact `Margin over Flag` $\Delta$ ($p_{\text{perm}}$)* |
|---|---:|---:|---:|---:|---:|---:|
| **`H1`: C vs A** | **`-0.365`** | `[-0.618, -0.094]` | `-0.651` (`13/16`) | `0.0216` | **`0.0432`** | `-0.476` (`0.0098`) |
| **`H1b`: B vs A** | **`-0.387`** | `[-0.657, -0.131]` | `-0.689` (`12/16`) | `0.0140` | **`0.0420`** | `-0.602` (`0.0023`) |
| **`H2`: C vs B** | **`+0.022`** | `[-0.184, +0.233]` | `+0.051` (`6/16`) | `0.8397` | **`0.8397`** | `+0.126` (`0.2811`) |
| **`H3`: D vs A** | **`-0.452`** | `[-0.880, -0.150]` | `-0.566` (`15/16`) | `0.0040` | **`0.0160`** | `-1.269` (`0.0001`) |

*\*Why naive length-normalization fails on saturated neural log-odds (Post-Audit Methodological Finding):* Neither `UB / 1k tokens` nor `margin_over_flag` is a valid length-neutralizer for AI-side log-odds. Dividing saturated logits (`~+15.5` across `580–1600` tokens, empirical slope `< 0.1` logits/100 tok) by `T` creates a pure $1/T$ denominator artifact (e.g., `Gold AI` at `+16.69` raw falsely appears more human at `+13.01 / 1kT` than `Arm C` at `+19.43` purely due to 1,297-token length). Conversely, subtracting the *human* 1%-FPR `passage_flags[0]` curve (`-6.44` at 664 tok vs `-7.26` at 828 tok) mechanically subtracts `-0.82` from shorter `Arm D` passages, amplifying `D-A` to `-1.269`. Additionally, `Arm D`'s `-0.452` raw delta is heavily skewed by a single outlier (`825eb5cd3d14`: `D-A = -3.219`, 44% of the mean; leave-one-out `N=15` mean = `-0.268`, 95% CI `[-0.402, -0.095]`, $p=0.0086$). Proper length control requires **token-matched generation**, not post-hoc division.

### Table 3: Phonetic Compliance Checks (`N = 16` Paired Scenes; 7 Preregistered + 4 Exploratory)

*Qualification (`L-03`): Because `run_experiment.py` listed `14/21` single and `8/25` multi slack markers, `/l, m, n, r/`, and `"The [noun]..."` rules verbatim from `phonetics.py`, these measure instructed lexical/structural compliance rather than emergent prosody.*

| Feature (`Prereg` vs `Expl`) | Human Ref | `Arm A` | `Arm B` | `Arm C` | `Arm D` | `C − A` ($d_z$, $p_{\text{perm}}$, $p_{\text{Holm,7}}$) | `C − B` ($p_{\text{raw}}$)* | `D − A` ($p_{\text{raw}}$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `slack_marker_per_1k` *(Prereg)* | `11.10` | `5.63` | `22.37` | `19.07` | `1.38` | `+13.44` (`+2.23`, `0.0001`, **`0.0007`**) | `-3.29` (`0.0264`) | `-4.25` (`0.0001`) |
| `sonority_mean` *(Prereg)* | `3.643` | `3.585` | `3.681` | `3.656` | `3.577` | `+0.072` (`+3.82`, `0.0001`, **`0.0007`**) | `-0.025` (`0.0001`) | `-0.008` (`0.1906`) |
| `stress_lapse_rate` *(Prereg)* | `0.279` | `0.171` | `0.224` | `0.212` | `0.155` | `+0.041` (`+1.27`, `0.0002`, **`0.0010`**) | `-0.012` (`0.0100`) | `-0.016` (`0.0198`) |
| `feminine_ending_rate` *(Prereg)* | `0.566` | `0.467` | `0.528` | `0.548` | `0.466` | `+0.080` (`+0.80`, `0.0075`, **`0.0300`**) | `+0.020` (`0.2562`) | `-0.001` (`0.9331`) |
| `the_opener_rate` *(Prereg)* | `0.041` | `0.095` | `0.027` | `0.030` | `0.079` | `-0.065` (`-0.70`, `0.0093`, **`0.0300`**) | `+0.003` (`0.7507`) | `-0.016` (`0.2648`) |
| `breath_unit_npvi` *(Prereg)* | `68.87` | `69.73` | `74.60` | `74.16` | `64.59` | `+4.43` (`+0.54`, `0.0510`, `0.1020`) | `-0.44` (`0.7426`) | `-5.14` (`0.0014`) |
| `para_len_cv` *(Prereg)* | `0.930` | `0.658` | `0.742` | `0.759` | `0.662` | `+0.102` (`+0.42`, `0.1013`, `0.1020`) | `+0.017` (`0.3376`) | `+0.004` (`0.7699`) |
| `breath_unit_cv` *(Expl)* | `0.740` | `0.657` | `0.704` | `0.719` | `0.629` | `+0.062` (`+0.78`, `0.0065`, —) | `+0.015` (`0.2839`) | `-0.028` (`0.0179`) |
| `lax_vowel_ratio` *(Expl)* | `0.565` | `0.576` | `0.554` | `0.557` | `0.570` | `-0.019` (`-0.88`, `0.0033`, —) | `+0.003` (`0.4032`) | `-0.006` (`0.2364`) |
| `function_word_ratio` *(Expl)* | `0.506` | `0.415` | `0.479` | `0.477` | `0.413` | `+0.062` (`+3.49`, `0.0001`, —) | `-0.002` (`0.3187`) | `-0.002` (`0.7299`) |
| `sent_len_mean` *(Expl)* | `11.50` | `11.96` | `21.96` | `21.64` | `9.43` | `+9.67` (`+3.17`, `0.0001`, —) | `-0.32` (`0.5396`) | `-2.53` (`0.0001`) |

*\*Compute Confound (`L-01`):* `Arm C` executed 3 LLM calls + 1 TTS call (including a dedicated `temp=0.30` critic averaging `588.5` words) vs `Arm B`'s 2 LLM calls; any `C vs B` reduction in `Arm B`'s slack/sonority overshoots confounds audio modality with having a separate low-temperature analytical critic pass.

### Table 4: Objective Praat WAV Acoustics (`N = 8` Matched Confirmatory Triplets, `Charon` Voice)

| Acoustic Metric (`Prereg` vs `Expl`) | Gold Human | `Arm A` | `Arm C` | `C − A` (95% CI, $p_{\text{raw}}$, $p_{\text{Holm,7}}$) | `Human − A` ($p_{\text{raw}}$) |
|---|---:|---:|---:|---:|---:|
| `pause_dur_npvi` *(Prereg)* | `63.16` | `63.95` | `67.26` | `+3.30` (`[-2.05, +9.43]`, `0.3796`, `1.0000`) | `-0.79` (`0.8445`) |
| `breath_dur_npvi` *(Prereg)* | `64.82` | `65.06` | `65.40` | `+0.34` (`[-6.62, +7.15]`, `0.9316`, `1.0000`) | `-0.24` (`0.9062`) |
| `f0_sd_semitones` *(Prereg)* | `4.08` | `3.55` | `3.75` | `+0.20` (`[-0.25, +0.63]`, `0.4252`, `1.0000`) | `+0.53` (`0.0869`) |
| `intensity_sd_db` *(Prereg)* | `6.21` | `6.24` | `6.20` | `-0.04` (`[-0.11, +0.04]`, `0.3398`, `1.0000`) | `-0.03` (`0.5181`) |
| `f0_iqr_semitones` *(Expl)* | `5.20` | `4.47` | `4.48` | `+0.01` (`[-0.68, +0.72]`, `0.9684`, `1.0000`) | `+0.72` (`0.1944`) |
| `pause_count_per_min` *(Expl)* | `28.13` | `28.12` | `26.25` | `-1.87` (`[-3.31, -0.40]`, `0.0546`, `0.3276`) | `+0.01` (`1.0000`) |
| `speech_ratio` *(Expl)* | `0.61` | `0.62` | `0.66` | `+0.04` (`[+0.02, +0.07]`, `0.0145`, `0.1015`) | `-0.01` (`0.4741`) |

*(Audit notes: **0 of 7** Praat metrics survive `m=7` Holm adjustment; `N=8` is severely underpowered; **`Gold Human` failed to separate from `Arm A`** on `pause_dur_npvi` [`63.16 < 63.95`, `p=0.8445`], so higher `pause_dur_npvi` cannot be interpreted as movement "toward human prosody"; `Arm B` was not rendered in Praat, so Praat cannot isolate TTS causality for `H2b`.)*

---

## 4. Mechanistic Synthesis & Exploratory *Dead Tickets* Case Study

- **Why `UltraBERT-150M` Stayed at `+15.5`:** Two converging pieces of evidence explain the ceiling. First, **Phase 1's `neg_word_shuffle` control** (`N=16` within-sentence word-shuffled AI scenes) destroyed syntactic word order yet left `16/16` scenes at **`+15.76`** (only `-1.03` below `+16.79`), proving `UltraBERT-150M` responds heavily to **lexical/subword distributional frequencies** independent of intact clause order. Second, manual inspection of `Arm C`'s lowest-scoring (`971ca142fe9b`, historical romance, `+13.364`) and highest-scoring (`1d80728cdfcd`, spy thriller, `+16.409`) scenes shows that even after matching human sonority, feminine endings, and Anglo-Saxon tokenization (`1.292` vs `1.413 tok/word`), `gemini-3.8-flash` retained residual lexical-syntactic habits (e.g., participial tail clauses `"making her look like an absolute calla lily"`, `"casually sliding the floor plans"`, `"grunting some dry remark"`, `"cutting us off without looking up"` and stage-direction clichés `"letting the word hang in the air for a long second"`).
- **Why Autonomous Framework v1.0 Hurt Flow/Coherence:** Without explicit sentence-length and slack caps, `Arm B` and `Arm C` nearly doubled sentence length (`21.96w` / `21.64w` vs Human `11.50w`) and over-stuffed slack (`22.37` / `19.07` vs Human `11.10/1k`), which lowered `Arm C` to last place on blind coherence (`4.44`) and read-aloud flow (`4.25`).
- **Exploratory *Dead Tickets* Case Study (`N=4` scenes, `v3` `2,754` ws / `2,755` regex words $\to$ `dead-tickets-phonetic-final.md` `3,263` ws / `3,285` regex words):**
  - **UltraBERT (`EXPLORATORY`):** Raw scene mean remained unchanged (`+15.805 -> +15.978`, $\Delta = +0.173$; `0/4` active-dictionary guard warnings), confirming the confirmatory null on detector manifold exit.
  - **Prosody & Human-Ear TTS Utility:** Keeping sentence length calibrated (`9.20 -> 14.14w`, matching Phase 1 human `val` `13.83w`) shifted `breath_unit_npvi` `68.70 -> 75.44` (`+6.73`), `slack` `7.59 -> 19.67`, `sonority` `3.570 -> 3.609`, and full-story Praat WAV metrics (`pause_dur_npvi 63.57 -> 72.91`, `f0_sd 4.56 -> 4.79 st`, `f0_iqr 5.69 -> 6.20 st`, `pause_count/min 30.48 -> 27.47`, `speech_ratio 0.59 -> 0.62`, `15.16m -> 17.51m`). Direct listening caught and fixed a real clutter-induced TTS misread in Scene 4 (`"and after all, I promised your son..."` mispronounced as `"your fun"` $\to$ cut `"after all,"`, verified crystal clear in `case_study/audio/phon_final_scene4.wav`).

---

## 5. Threats to Validity, Framework v1.1 Fixes & Next Falsification Experiment

### Threats to Validity
1. **Single Generator (`gemini-3.8-flash`) & Single Detector (`UltraBERT-150M`):** Findings may differ on other model families or non-DeBERTa detectors.
2. **Compute & Prompt Asymmetries (`L-01`, `L-02`, `L-07`):** `Arm C` had 3 LLM calls + 1 TTS call vs `Arm B`'s 2 LLM calls; `Arm D` lacked the `470–580` word target (`-19.8%` tokens); `PROMPT_B` was 3–4× longer than `PROMPT_A` and hardcoded inline rather than reading `FRAMEWORK_PATH`.
3. **Evaluation Preprocessing Differences (`L-04`):** `eval_ultrabert.py` pooled whole text via `body_text()` instead of `detector.scene_passages()`, and Colab lacked `/usr/share/dict/words` (mitigated via local active-dictionary verification: `0/64` generated warnings).
4. **Underpowered Praat (`N=8`) & Biased Blind LLM Judge ($p=0.0213$ edge bias):** Objective audio conclusions require larger `N`, `Arm B` WAVs, and blinded human listeners.
5. **Hygiene Imperfections (`L-05`):** Confirmatory generation was evaluated before git commit (`git_dirty=dirty`), though `10/10` hash-locked files remained unmodified (`all_locks_valid: true`).

### Actionable Framework v1.1 Fixes & Next Falsification Experiment
- **Framework v1.1 Fixes (Post-Confirmatory, Untested):** (1) Hard sentence-length band (`11–16w` mean, mixing `4–7w` short hits with `20–30w` curves) to stop `21.6w` run-on bloat; (2) Slack cap (`10–14 / 1k` words, max 1 per 2–3 sentences); (3) Anti-participial / anti-choreography syntax check; (4) Use TTS strictly as a **targeted misread/stumble/overshoot sanity check** (not a generic open-ended rewriter).
- **Next Highest-Leverage Falsification Experiment:** A **token-length-matched 2×2 factorial** (`Human-Book SFT Weights vs Frozen Base Prompt` $\times$ `Phonetic+TTS v1.1 vs Text-Critic-Matched Control`) with **blind human audio preference ratings** alongside `UltraBERT-150M`, cleanly separating audio modality from critic compute and testing whether SFT + Phonetic+TTS achieves *both* negative UltraBERT log-odds and superior spoken prose.
