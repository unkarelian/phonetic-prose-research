# Model Info Sheet & Leakage Audit (REFORMS / Kapoor-Narayanan)

- **Project:** Phonetic-First AI Writing Framework & TTS Prosodic Sanity Check
- **Date:** 2026-12-05
- **Evaluator Model:** `UltraBERT-150M` (`~/.cache/fiction-prose-style/detector/model-fiction-scene`, SHA-256 `b580a8da2a348f0985183d41670dac6fad868133ea3f1bc5587b54f933b297a3`), loaded on Google Colab T4 GPU with `trust_remote_code=False`, exact `fp32`, unmodified `detector.py` preprocessing (`normalize`, `clean`, `guard`, `proper_nouns`, `chunks`, `scene_passages`).
- **Generator & Audio Models:** `gemini-3.8-flash` (text generation `temp=0.85`; multimodal audio critique `temp=0.3`), `gemini-3.8-flash-tts` (voice `Charon`, 24kHz PCM WAV).
- **Acoustic Analyzer:** `praat-parselmouth` (`src/acoustic_wav.py`) and `cmudict` (`src/phonetics.py`) running on Google Colab.

## Kapoor-Narayanan 8-Type Leakage Audit

| # | Leakage Vector | Status | Concrete Prevention & Verification |
| :- | :--- | :--- | :--- |
| 1 | **No clean train/test split** | `CLEAR` | Phase 1 exploratory discovery uses exclusively `val_scenes` (`N=32`). Phase 3 smoke test uses `val_smoke_outlines.json` (`N=4` from `val_scenes`). Confirmatory evaluation uses `blind_test_outlines.json` (`N=16` from `test_scenes`) evaluated **once** on `UltraBERT-150M`. |
| 2 | **Joint preprocessing** | `CLEAR` | `UltraBERT-150M` is frozen pre-trained; `phonetics.py` and `acoustic_wav.py` compute purely per-document deterministic acoustic statistics with zero cross-document fitting. |
| 3 | **Joint feature selection** | `CLEAR` | Framework design (`PHONETIC_FRAMEWORK.md`) was finalized exclusively from classical/psycholinguistic literature and Phase 1 `val_scenes` (`N=32`) BEFORE any `test_scenes` text was generated or scored. |
| 4 | **Duplicates / near-duplicates** | `CLEAR` | `pl2_raw_pack.json` already enforces NFKD + token-set + substring zero-overlap between train, `val_scenes`, `test_scenes`, and `UltraBERT-150M` training set; `splits.json` verified `0` overlapping scene IDs and `0` overlapping authors between `val` and `test`. |
| 5 | **Illegitimate / target-proxy features** | `CLEAR` | `detector.guard()` enforces normal casing, spelling, and punctuation (`guard_warnings == 0` required); `detector.body_text()` normalizes all dashes/quotes/ellipses/markdown and masks proper nouns to `Name`. Neither generator nor audio critic ever sees `UltraBERT-150M` scores or knows an AI detector exists. |
| 6 | **Temporal leakage** | `N/A` | Scenes are independent fiction outlines across distinct authors/genres. |
| 7 | **Non-independence (Group leakage)** | `CLEAR` | Strict author-level independence: 16 unique unseen authors (`1` scene per author) in confirmatory test; all statistical tests pair arms within the same outline (`N=16` independent clusters). |
| 8 | **Test distribution / sampling bias** | `CLEAR` | Stratified deterministically (`seed=20261205`) across 16 distinct fiction genres from `test_scenes` without cherry-picking or filtering by difficulty. |
