#!/usr/bin/env python3
"""Computational phonetics, meter, cadence, and acoustic-slack analyzer for English prose.

Grounded in:
- Patel & Daniele (2003) / Grabe & Low (2002): normalized Pairwise Variability Index (nPVI)
- Saintsbury (1912) / Attridge: stress alternation, clashes, lapses, terminal clausulae
- Crystal (1995) / Matzinger & Kosic: phonaesthetics, sonority hierarchy, short/lax vowel share
- Stevenson (1885) / Menninghaus et al. (2017, 2023): local phonetic parallelism (assonance/alliteration)
- Fodor (2002): Implicit Prosody Hypothesis (breath/intonational phrase lengths)
- Spoken discourse linguistics & ProseInterp/StoryScope: function-word slack, discourse cushions,
  parataxis, cumulative multi-clause sentences, 'The'-openers, dialogue choreography.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Tuple

try:
    import cmudict
    _CMU = cmudict.dict()
except Exception:
    _CMU = {}

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])(?:[\"'\u201d\u2019)]+)?\s+")
_BREATH_SPLIT_RE = re.compile(r"[,;:—–\-\.\!\?…]+")

# Phonological sonority scale for ARPAbet phonemes (vowels=6 .. voiceless stops=0.5)
_SONORITY: Dict[str, float] = {
    # Glides
    "W": 5.0, "Y": 5.0,
    # Liquids
    "L": 4.0, "R": 4.0,
    # Nasals
    "M": 3.0, "N": 3.0, "NG": 3.0,
    # Voiced fricatives
    "V": 2.3, "DH": 2.3, "Z": 2.3, "ZH": 2.3,
    # Voiceless fricatives & aspirate
    "F": 1.8, "TH": 1.8, "S": 1.8, "SH": 1.8, "HH": 2.0,
    # Affricates
    "JH": 1.5, "CH": 1.2,
    # Voiced stops
    "B": 1.0, "D": 1.0, "G": 1.0,
    # Voiceless stops
    "P": 0.5, "T": 0.5, "K": 0.5,
}

_CRYSTAL_EUPHONIC = {"L", "M", "N", "R"}
_LAX_SHORT_VOWELS = {"IH", "EH", "AH", "AE", "UH"}
_LONG_DIPH_VOWELS = {"IY", "EY", "AA", "AO", "OW", "UW", "AY", "AW", "OY", "ER"}

# Closed-class English function words (determiners, prepositions, pronouns, auxiliaries, particles)
_FUNCTION_WORDS = {
    "a", "an", "the", "this", "that", "these", "those", "my", "your", "his", "her", "its", "our", "their",
    "i", "me", "you", "he", "him", "she", "it", "we", "us", "they", "them", "myself", "himself", "herself",
    "itself", "ourselves", "themselves", "who", "whom", "whose", "which", "what", "whoever", "whatever",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "up", "down", "out", "off", "over", "under",
    "into", "onto", "about", "around", "through", "between", "behind", "beside", "before", "after", "against",
    "without", "within", "along", "across", "toward", "towards", "near", "until", "till", "since", "during",
    "and", "but", "or", "nor", "so", "yet", "for", "as", "if", "than", "though", "although", "while", "when",
    "where", "whether", "because", "unless", "once",
    "be", "am", "is", "are", "was", "were", "been", "being", "have", "has", "had", "having",
    "do", "does", "did", "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    "not", "no", "never", "n't", "don't", "didn't", "doesn't", "won't", "wouldn't", "couldn't", "shouldn't",
    "can't", "isn't", "aren't", "wasn't", "weren't", "hasn't", "haven't", "hadn't",
    "there", "here", "then", "now", "just", "only", "also", "too", "very", "quite", "still", "even",
    "some", "any", "all", "both", "each", "every", "few", "more", "most", "other", "such", "many", "much",
    "one", "two", "else", "well", "anyway",
}

# Spoken acoustic "slack" / cushion markers (multi-word and single-word)
_SLACK_MULTI = [
    "sort of", "kind of", "i mean", "you know", "all the way", "for a minute", "for a second",
    "for a while", "out there", "up there", "down there", "over there", "in there",
    "after all", "or something", "a bit", "a little", "of course", "as if", "at least",
    "right now", "just about", "pretty much", "no doubt", "more or less",
]
_SLACK_SINGLE = {
    "well", "just", "anyway", "though", "still", "even", "quite", "rather", "really",
    "actually", "somehow", "maybe", "perhaps", "almost", "nearly", "anyway", "hardly",
    "merely", "simply", "suppose", "guess", "reckon",
}

_COORDINATORS = {"and", "but", "or", "so"}


def _npvi(seq: List[float]) -> float:
    """Normalized Pairwise Variability Index (Grabe & Low 2002; Patel & Daniele 2003)."""
    if len(seq) < 2:
        return 0.0
    total = 0.0
    valid = 0
    for a, b in zip(seq[:-1], seq[1:]):
        denom = (a + b) / 2.0
        if denom > 0:
            total += abs(a - b) / denom
            valid += 1
    return (100.0 * total / valid) if valid else 0.0


def _cv(seq: List[float]) -> float:
    if len(seq) < 2:
        return 0.0
    mu = sum(seq) / len(seq)
    if mu == 0:
        return 0.0
    var = sum((x - mu) ** 2 for x in seq) / len(seq)
    return math.sqrt(var) / mu


def _fallback_phones(word: str) -> Tuple[List[str], List[int]]:
    """Deterministic heuristic phoneme/stress fallback for OOV words."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return [], []
    # Rough vowel groups -> syllable count
    groups = re.findall(r"[aeiouy]+", w)
    if w.endswith("e") and len(groups) > 1 and not w.endswith("le"):
        groups = groups[:-1]
    n_syl = max(1, len(groups))
    # Map letters roughly to ARPAbet-like classes for sonority
    phones: List[str] = []
    stresses: List[int] = []
    v_idx = 0
    i = 0
    while i < len(w):
        ch = w[i]
        if ch in "aeiouy":
            st = 1 if v_idx == 0 else 0
            phones.append(f"AH{st}")
            stresses.append(st)
            v_idx += 1
            while i < len(w) and w[i] in "aeiouy":
                i += 1
        else:
            m = {
                "l": "L", "r": "R", "m": "M", "n": "N", "w": "W", "y": "Y",
                "v": "V", "z": "Z", "f": "F", "s": "S", "h": "HH",
                "b": "B", "d": "D", "g": "G", "p": "P", "t": "T", "k": "K", "c": "K", "q": "K", "j": "JH", "x": "S",
            }
            phones.append(m.get(ch, "T"))
            i += 1
    if not stresses:
        stresses = [1]
        phones.append("AH1")
    return phones, stresses


def word_phones_stresses(word: str) -> Tuple[List[str], List[int], bool]:
    """Return (arpabet_phones, syllable_stresses, is_oov). Function monosyllables demoted to 0."""
    w = word.lower()
    entries = _CMU.get(w)
    if not entries and w.endswith("'s"):
        base = _CMU.get(w[:-2])
        if base:
            entries = [base[0] + ["Z"]]
    if entries:
        phones = entries[0]
        stresses = [int(p[-1]) for p in phones if p[-1].isdigit()]
        # In connected English speech, monosyllabic function words are prosodically unstressed (0)
        if len(stresses) == 1 and w in _FUNCTION_WORDS:
            stresses = [0]
        else:
            stresses = [1 if s == 1 else 0 for s in stresses]
        return phones, stresses, False
    phones, stresses = _fallback_phones(w)
    if len(stresses) == 1 and w in _FUNCTION_WORDS:
        stresses = [0]
    return phones, stresses, True


def strip_markdown(text: str) -> str:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"^#+ .*$", "", text, flags=re.M)
    text = re.sub(r"^\s*[-*_]{3,}\s*$", "", text, flags=re.M)
    text = text.replace("*", "").replace("_", "")
    return text.strip()


def analyze_text(raw_text: str) -> Dict[str, float]:
    """Extract full phonetic, metrical, prosodic, and acoustic-slack feature dictionary."""
    text = strip_markdown(raw_text)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(re.sub(r"\s+", " ", text)) if len(_WORD_RE.findall(s)) >= 1]

    words = _WORD_RE.findall(text)
    n_words = max(1, len(words))

    all_stresses: List[int] = []
    all_sonorities: List[float] = []
    consonants: List[str] = []
    lax_vowels = 0
    long_vowels = 0
    oov_count = 0
    cluster_count = 0
    total_syllables = 0

    # Per-sentence features
    sent_word_lens: List[float] = []
    breath_unit_lens: List[float] = []
    feminine_endings = 0
    scored_endings = 0
    terminal_patterns: List[str] = []
    allit_hits = 0
    asson_hits = 0
    local_pairs = 0
    cumulative_long = 0

    for sent in sentences:
        swords = _WORD_RE.findall(sent)
        if not swords:
            continue
        sent_word_lens.append(float(len(swords)))

        # Breath units (pause-delimited intonational phrases)
        for bu in _BREATH_SPLIT_RE.split(sent):
            bw = _WORD_RE.findall(bu)
            if bw:
                breath_unit_lens.append(float(len(bw)))

        # Cumulative long multi-clause sentence (ProseInterp L33.189 proxy)
        clause_breaks = len(re.findall(r"[,;—–]|\b(?:and|but|which|that|while|when|because|though|as)\b", sent, flags=re.I))
        if len(swords) >= 25 and clause_breaks >= 2:
            cumulative_long += 1

        sent_stresses: List[int] = []
        content_onsets: List[str] = []
        content_vowels: List[str] = []

        for w in swords:
            phones, st, is_oov = word_phones_stresses(w)
            if is_oov:
                oov_count += 1
            sent_stresses.extend(st)
            all_stresses.extend(st)
            total_syllables += len(st)

            # Phoneme sonority, clusters, vowels
            cur_cons_run = 0
            first_cons = None
            stressed_v = None
            for p in phones:
                if p[-1].isdigit():
                    base = p[:-1]
                    all_sonorities.append(6.0)
                    if base in _LAX_SHORT_VOWELS:
                        lax_vowels += 1
                    elif base in _LONG_DIPH_VOWELS:
                        long_vowels += 1
                    if p[-1] == "1" and stressed_v is None:
                        stressed_v = base
                    if cur_cons_run >= 3:
                        cluster_count += 1
                    cur_cons_run = 0
                else:
                    consonants.append(p)
                    all_sonorities.append(_SONORITY.get(p, 1.5))
                    if first_cons is None:
                        first_cons = p
                    cur_cons_run += 1
            if cur_cons_run >= 3:
                cluster_count += 1

            # Local phonetic cohesion over content words (Stevenson's arabesque / Menninghaus)
            if w.lower() not in _FUNCTION_WORDS and len(w) >= 3:
                for prev_c in content_onsets[-2:]:
                    local_pairs += 1
                    if first_cons and prev_c == first_cons:
                        allit_hits += 1
                for prev_v in content_vowels[-2:]:
                    if stressed_v and prev_v == stressed_v:
                        asson_hits += 1
                if first_cons:
                    content_onsets.append(first_cons)
                if stressed_v:
                    content_vowels.append(stressed_v)

        if len(sent_stresses) >= 2:
            scored_endings += 1
            if sent_stresses[-1] == 0:
                feminine_endings += 1
            tail = "".join(str(x) for x in sent_stresses[-3:])
            terminal_patterns.append(tail)

    # Inter-stress intervals (in syllables) -> true stress-timing nPVI
    stress_positions = [i for i, s in enumerate(all_stresses) if s == 1]
    inter_stress_intervals = [float(b - a) for a, b in zip(stress_positions[:-1], stress_positions[1:])]

    # Stress clashes (1-1), lapses (positions inside 0-0-0+), and alternating iambic runs
    n_syl = max(1, len(all_stresses))
    clashes = sum(1 for a, b in zip(all_stresses[:-1], all_stresses[1:]) if a == 1 and b == 1)
    lapse_pos = 0
    run0 = 0
    for s in all_stresses:
        if s == 0:
            run0 += 1
        else:
            if run0 >= 3:
                lapse_pos += run0
            run0 = 0
    if run0 >= 3:
        lapse_pos += run0

    # Strict alternating (0-1-0-1 or 1-0-1-0) run lengths (metronomic / blank-verse check)
    alt_run = 1
    max_alt_run = 1
    in_alt_6plus = 0
    for i in range(1, len(all_stresses)):
        if all_stresses[i] != all_stresses[i - 1]:
            alt_run += 1
            if alt_run > max_alt_run:
                max_alt_run = alt_run
        else:
            if alt_run >= 6:
                in_alt_6plus += alt_run
            alt_run = 1
    if alt_run >= 6:
        in_alt_6plus += alt_run

    # Terminal foot entropy
    tp_counts = Counter(terminal_patterns)
    tp_total = max(1, sum(tp_counts.values()))
    terminal_entropy = -sum((c / tp_total) * math.log2(c / tp_total) for c in tp_counts.values())

    # Sonority smoothness (mean abs step between adjacent phonemes; lower = smoother)
    son_steps = [abs(b - a) for a, b in zip(all_sonorities[:-1], all_sonorities[1:])]

    # Function-word ratio, slack markers, parataxis
    lower_words = [w.lower() for w in words]
    func_count = sum(1 for w in lower_words if w in _FUNCTION_WORDS)
    coord_count = sum(1 for w in lower_words if w in _COORDINATORS)

    text_low = " " + re.sub(r"\s+", " ", text.lower()) + " "
    slack_hits = sum(text_low.count(" " + m + " ") for m in _SLACK_MULTI)
    slack_hits += sum(1 for w in lower_words if w in _SLACK_SINGLE)

    # Paragraph-level macro features
    n_paras = max(1, len(paragraphs))
    the_openers = sum(1 for p in paragraphs if re.match(r"^The\b", p))
    para_lens = [float(len(_WORD_RE.findall(p))) for p in paragraphs]

    # Dialogue choreography ratio: dialogue paragraphs that also carry >=7 words of narration/action
    diag_paras = 0
    choreo_paras = 0
    for p in paragraphs:
        if '"' in p or "\u201c" in p or re.search(r"(?:^|\s)'[^']{4,}'", p):
            diag_paras += 1
            # Remove quoted spans and count remaining narration words
            non_q = re.sub(r"\"[^\"]*\"|\u201c[^\u201d]*\u201d", " ", p)
            nar_words = len(_WORD_RE.findall(non_q))
            if nar_words >= 7:
                choreo_paras += 1

    # Tail ratio P90/P10 of sentence lengths
    sl_sorted = sorted(sent_word_lens) if sent_word_lens else [1.0]
    p10 = sl_sorted[max(0, int(0.10 * (len(sl_sorted) - 1)))]
    p90 = sl_sorted[min(len(sl_sorted) - 1, int(0.90 * (len(sl_sorted) - 1)))]

    return {
        "n_words": float(n_words),
        "n_sentences": float(len(sentences)),
        "n_paragraphs": float(len(paragraphs)),
        "oov_rate": oov_count / n_words,
        # Rhythm & Meter
        "inter_stress_npvi": _npvi(inter_stress_intervals),
        "stress_density": sum(all_stresses) / n_syl,
        "stress_clash_rate": clashes / max(1, n_syl - 1),
        "stress_lapse_rate": lapse_pos / n_syl,
        "alternating_6plus_rate": in_alt_6plus / n_syl,
        "max_alternating_run": float(max_alt_run),
        "sent_len_mean": sum(sent_word_lens) / max(1, len(sent_word_lens)),
        "sent_len_cv": _cv(sent_word_lens),
        "sent_len_npvi": _npvi(sent_word_lens),
        "sent_len_p90_p10": p90 / max(1.0, p10),
        "breath_unit_mean": sum(breath_unit_lens) / max(1, len(breath_unit_lens)),
        "breath_unit_cv": _cv(breath_unit_lens),
        "breath_unit_npvi": _npvi(breath_unit_lens),
        "para_len_mean": sum(para_lens) / n_paras,
        "para_len_cv": _cv(para_lens),
        # Terminal Cadence / Clausulae
        "feminine_ending_rate": feminine_endings / max(1, scored_endings),
        "terminal_foot_entropy": terminal_entropy,
        # Phonaesthetics & Euphony
        "sonority_mean": sum(all_sonorities) / max(1, len(all_sonorities)),
        "sonority_step_mean": sum(son_steps) / max(1, len(son_steps)),
        "crystal_euphony_rate": sum(1 for c in consonants if c in _CRYSTAL_EUPHONIC) / max(1, len(consonants)),
        "cluster_per_100syl": 100.0 * cluster_count / max(1, total_syllables),
        "lax_vowel_ratio": lax_vowels / max(1, lax_vowels + long_vowels),
        "local_alliteration_rate": allit_hits / max(1, local_pairs),
        "local_assonance_rate": asson_hits / max(1, local_pairs),
        # Acoustic Slack / Unnecessary Words & Discourse Structure
        "function_word_ratio": func_count / n_words,
        "slack_marker_per_1k": 1000.0 * slack_hits / n_words,
        "parataxis_per_100w": 100.0 * coord_count / n_words,
        "cumulative_long_sent_rate": cumulative_long / max(1, len(sentences)),
        "the_opener_rate": the_openers / n_paras,
        "dialogue_choreo_rate": (choreo_paras / diag_paras) if diag_paras > 0 else 0.0,
    }


if __name__ == "__main__":
    import json, sys
    from pathlib import Path
    for p in sys.argv[1:]:
        print(p, json.dumps(analyze_text(Path(p).read_text(encoding="utf-8")), indent=2))
