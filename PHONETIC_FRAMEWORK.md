# The Phonetic-First AI Writing Framework (v1.0)

*Grounded in classical prose cadence (clausulae/cursus, Saintsbury, Stevenson), empirical psycholinguistics (Fodor's Implicit Prosody, Patel's nPVI, Crystal's phonaesthetics, Menninghaus's parallelism/deviation), and Phase 1 corpus acoustics (`N=32` unseen paired human vs. AI scenes).*

This framework treats prose primarily as **timed sound and breath** rather than compressed semantic payload. Its goal is NOT to game an AI detector—it is to break the hyper-compressed, metronomic, screenplay-symmetrical rhythm that makes LLM writing sound like "AI writing" to the human ear.

---

## Core Acoustic Principles (Drafting Stage)

### 1. Asymmetric Breath Architecture (High Breath-Unit nPVI)
Never let three consecutive pause-bounded phrases sit at a comfortable medium length. Build **sharp local contrast** between adjacent breath units:
- Put a 1–3 word spoken pivot (*"Well,"*, *"All right,"*, *"After a minute,"*, *"No, wait."*) directly beside a sprawling 18–30 word cumulative sentence that keeps unfolding on loose clauses (*and*, *though*, *which*, *while*, *as if*) before it finally comes to rest.
- Let paragraphs vary wildly in size (a loose 80–120 word paragraph that follows a wandering thought, next to a 10–15 word plain turn). Do not chop every beat into tidy 25-word blocks.
- Allow **cumulative long sentences** ($\ge 25$ words with trailing qualifications and afterthoughts)—not just short clipped declarative hits.

### 2. Keep "Unnecessary" Acoustic Slack Words
Reject ruthless Strunk-and-White compression. Natural spoken thought carries low-information cushion words that control **timing, stress-glides (`0-0-0` lapses), and emotional temperature**:
- Use spoken cushions organically when the ear wants breath or hesitation: *well, just, anyway, though, still, even, quite, rather, really, actually, sort of, kind of, a bit, a little, after all, perhaps, somehow, almost, for a minute, all the way, out there, I suppose, or something*.
- Ask not *"Can I cut this word without losing literal meaning?"* but *"If I cut this word, does the sentence land too hard, too fast, or too bluntly?"*

### 3. Varied Falling Cadences (Clausulae) & Zero Accidental Meter
- **Favor soft falling (feminine/unstressed) endings** on more than half of your sentences (*...waiting for it.*, *...in the morning.*, *...hardly mattered.*, *...all the same.*) rather than snapping every sentence shut on a stressed monosyllable (*...went cold.*, *...held still.*, *...shut tight.*).
- **Avoid accidental blank-verse metronomes**: break up long stretches of strict `da-DUM da-DUM da-DUM` alternation with natural unstressed glides (`0-0-0`) and occasional weighted double stresses (`1-1`).

### 4. Sonority & Phonemic Texture (Stevenson's Web + Crystal's Euphony)
- **Match sound to mood instead of announcing mood with adjectives**:
  - For stillness, weariness, memory, warmth, or interior reflection: favor **open/long vowels and high-sonority liquids & nasals (`/l, m, n, r/`)** with smooth transitions.
  - Reserve dense **voiceless stops (`/k, t, p/`)** and heavy consonant clusters for moments of genuine physical friction, annoyance, or shock—not as your default narrative texture on every concrete noun and verb.
- Let nearby words quietly echo vowels or soft consonants (assonance/consonance) without ever calling attention to themselves as "poetic."

### 5. Natural Discourse Flow (No Preambles, No Tidy Symmetry)
- **Never open a scene or paragraph with a `"The [noun]..."` setting preamble** unless unavoidable; enter mid-thought, mid-action, or on a pronoun/casual connective.
- **Weave dialogue organically**: don't attach a neat choreographed micro-gesture (*rubbed his cuff*, *zipped her coat*, *gripped the edge*) to every single line. Either let spoken exchanges run bare, or fold a speaker's wandering interior thought inside a longer paragraph.
- **No thematic wrap-up buttons**: let scenes end obliquely, mid-habit, or on an unremarkable practical detail rather than a symmetrical closing image or spoken moral thesis.

---

## The TTS Prosodic Sanity Check Loop (Revision Stage)

After drafting, render the scene through TTS (`gemini-3.8-flash-tts`, neutral audiobook voice `Charon`) and **listen to the audio** specifically for five acoustic defects—ignoring detector metrics completely:

1. **The Metronome Check:** Do 3+ consecutive sentences fall into the same pitch contour and pause spacing? If yes, merge two short hits into a rolling cumulative breath, or insert a tiny asymmetrical pivot.
2. **The Hard-Landing / Compression Check:** Where does a sentence "click shut" too briskly or sound like a polished recitation? Soften the landing with 2–4 "unnecessary" acoustic slack words or shift the final word to a falling (unstressed) cadence.
3. **The Phonotactic / Pronunciation Check:** Flag any word or cluster the TTS clips, rushes, slurs, or stumbles over—especially dense voiceless-stop sequences—and replace with cleaner, more sonorous phrasing.
4. **The Ear-Only Clarity Check:** Without looking at the text, did you ever lose track of who is speaking or mistake an interior thought for spoken dialogue? Fix with natural spoken anchors rather than stiff stage directions.
5. **The Emotional Temperature Check:** Does the spoken rhythm actually *feel* like the scene's emotional state (unhurried when weary, ragged and asymmetric when panicked, soft when tender)? Adjust breath length and vowel color until it is genuinely pleasant and lived-in to hear.
