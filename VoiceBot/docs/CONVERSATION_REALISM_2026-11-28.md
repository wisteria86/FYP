# Why a Hikari call does not feel real — 28 November 2026

Sources: the real sessions in `data/hikari.db` (the 25 Nov "Ordering Food" call, the 14 and 19 Nov "First Greetings" calls, and an older v2 "Difficult Meeting" call), the event log timings, and the code paths named below. Nothing here was rated by a human listener. The timings are from server timestamps; exact end-of-speech-to-audible numbers are only in the browser console (`[Hikari latency]`) and were not captured.

## Bottom line

The model is not the main problem. The server produces the first sentence in **0.3 s median (p90 0.75 s, 86 turns)**. What makes the call feel unreal is everything around the model:

1. **Timing.** Every reply waits for 1.5 s of silence, then a batch transcription, and the character never makes a sound while you talk or while it "thinks". People leave gaps of about 200 ms and fill longer ones with "mm", "oh", "right".
2. **The director speaks louder than the character.** Each learner turn gets exactly one forced move with a hard word cap, so characters answer like a menu, ignore what was said when the move does not fit, and step out of the fiction to teach.
3. **Repair is robotic.** A real bug sends "Okay, now what" to the "I didn't catch that" script, and misheard words are treated as real words.
4. **The voice is flat.** Each sentence is synthesised alone in a neutral Kokoro voice chosen by seat number, not by character or mood.

## Evidence from the 25 Nov "Ordering Food" call (v3 engine)

| Learner said | Director move | Sam said | What a person would do |
|---|---|---|---|
| I will not order anything, Mister Sam | advance_beat | Okay. Is there anything you want to ask about the menu? | React to the refusal: "Oh! Just looking, then?" |
| Nah, I do not know what to ask | orient | You can ask me about the food. You can say: What do you recommend? | A waiter does not script the customer. Hint in-world: "Most people get the cheese sandwich." |
| No, I meant Baneer better | redirect | Sorry, I do not know Baneer. | Guess the word: "Paneer? Sorry, no paneer today." |
| Banir | probe | What is Banir? | Same. |
| Okay now what | clarify (stock) | Sorry, I missed that. Could you say it again? | It was heard fine. Answer: "Now I'll bring your order." |
| Okay, now what | clarify (stock) | I didn't quite catch that. Could you say it another way? | — |
| Wait what | clarify (stock) | Sorry, I missed that. Could you say it again? | — |

Across all v3 sessions: AI turns average **7.7 words**, and **41 %** end in a question. Short, question-heavy turns read as an interview or a form, not a chat.

The "First Greetings" call shows the same pattern: "Oh, it is busy" → "Yeah, very busy." → "I really must go now." → "Okay, I am leaving now." The character has almost nothing to say beyond its fact list, so it repeats or leaves.

## Root causes, with the code that causes them

### 1. Turn-taking and dead air (biggest effect on "feels real")

- `frontend/src/turnEnding.mjs`: `silenceMs: 1500`. Every turn waits 1.5 s after you stop, whether you finished a sentence or paused mid-thought. VAD has no idea whether the sentence is finished, so the only safe setting is a long one.
- Transcription runs after the turn ends (`/transcribe` in `Call.jsx`), adding roughly 0.5–1 s.
- Estimated end-of-speech → first audible word: **about 2.5–3.5 s**, of which 1.5 s is the fixed wait and 0.3 s is the model.
- Nothing fills the gap. The character does not say "mm" while you talk, does not react with "oh" before the full answer, and does not breathe. Humans aim for ~200 ms gaps across languages ([Stivers et al. 2009, PNAS](https://pubmed.ncbi.nlm.nih.gov/19553212/); [Scientific American](https://www.scientificamerican.com/article/universal-social-rules-underlie-languages/)) and predict the end of a turn instead of waiting for silence ([Frontiers 2015 review](https://www.frontiersin.org/articles/10.3389/fpsyg.2015.00731/full)).
- Barge-in (`bargeIn.mjs`) needs 350 ms of very confident speech (p ≥ 0.92), then the character stops dead. A person yields more gradually and does not stop for a "yeah".

### 2. Director over character

- `intelligence/scene_director.py` picks one move per turn (`MOVES`) and `LEVEL_WORD_CAP` limits beginners to 16 words. The model is told "Your next line: …" in a final system message, so it follows the move even when the learner just did something the move did not expect (the refusal above).
- `orient` and the `coach_note` "smaller step" lines are spoken by the character ("You can say: …"). That breaks the fiction and contradicts the character rule "You are not a teacher" in `dialogue_style.py`.
- One AI turn per learner turn, always. Real speakers sometimes just react ("Ha, fair."), sometimes run on, sometimes hand the floor back without a question.
- Second speakers come from authored `second_line`s, so they sound pasted in.

### 3. Turn reading and repair

- **Bug:** `read_local` marks any ≤ 4-word turn ending in a word from `_FRAGMENT_END` as garbled. "what" is in that set, so "Okay now what", "Okay, now what", "Alright, now what" and "Wait what" all return `garbled` and get the stock "I missed that" lines. Checked on 28 Nov:

  ```
  'Okay now what'  -> garbled
  'Wait what'      -> garbled
  'So what now?'   -> question
  ```
  These are exactly the turns of a learner who is lost, so the bot ignores confusion at the worst moment.
- Stock repair lines rotate through three fixed sentences, so a second miss sounds canned.
- ASR errors ("Baneer", "Banir", "a T seashell seashell") are passed to the model as real words. The model is never told the text came from speech recognition and may be wrong, so it cannot do what a person does: guess the nearest sensible word.

### 4. Written register, not spoken

- `LEVEL['beginner']` asks for "very common words and sentences under 10 words". The model reads that as textbook English: "I do not know Maya", "We do not have paneer", no contractions, no "oh", "well", "hmm", "ah".
- The rules forbid stock openers but never ask for spoken features (contractions, discourse markers, fragments, self-correction). Evaluation in the speech literature finds that single-sentence naturalness barely predicts conversational naturalness; turn-taking and fillers drive it ([arXiv 2603.01467](https://arxiv.org/pdf/2603.01467v1)).
- Characters have no inner life beyond the fact ledger, and the prompt says "This is ALL you know". A cafe server who cannot say anything about the weather, the day or the sandwich runs out of lines in four turns.

### 5. Voice

- `modules/tts_kokoro.py`: `synthesize_participant` picks a voice by participant index (`af_heart`, `am_michael`, `af_bella`, `am_adam`), not by the character's gender, age or role, and always at speed 1.0.
- Sentences are synthesised one at a time, so intonation resets at each full stop and two-sentence turns sound like two announcements.
- The director already computes a mood (`reaction_for`: pleased, doubtful, firm…), but it only drives the portrait. The voice never hears it.
- Kokoro has no emotion or non-verbal control. "Voice presence" work (Sesame) argues that conversational context has to shape prosody ([Sesame research](https://sesame.com/research)).

## Improvements, ranked by effect per effort

All of these stay inside the free-tier, local-speech constraint.

### Quick wins (hours each)

1. **Fix the garbled rule.** Treat "now what / wait what / so what" as `confused_task`, and only use the fragment rule when ASR confidence is low. Add the seven phrases above to `tests/test_scene_engine.py`.
2. **Shorter, smarter end of turn.** Drop `silenceMs` to ~600–700 ms and run a semantic end-of-turn model on the last audio before replying; wait longer only when it says "not finished". Open options: [Pipecat Smart Turn](https://huggingface.co/pipecat-ai/smart-turn-v2) (audio-based, ~360 MB, single probability) and [LiveKit turn detector](https://livekit.com/blog/using-a-transformer-to-improve-end-of-turn-detection) (~25 ms per inference; check the model licence). Either runs on CPU. This alone should save about 0.8–1 s per turn and stop cutting people off mid-thought.
3. **Instant acknowledgement.** Pre-synthesise a few short reactions per Kokoro voice ("Mm.", "Oh!", "Right.", "Hmm.") and play one within ~200 ms of end of turn while the real reply is generated, picked from the director's mood. Tell the model the reaction was already said so it does not repeat it.
4. **Spoken register in the prompt.** Use contractions; open with a small reaction ("Oh", "Ah", "Well") when it fits; do not end every turn with a question; a short reaction alone is a fine turn. For beginners keep the vocabulary simple but allow contractions.
5. **Keep teaching out of the character's mouth.** Turn `orient` lines into in-world hints ("Most people get the cheese sandwich"), and send "You can say: …" to the coach panel or caption only.
6. **Voice per character.** Add `voice` (and optionally `speed`) to character cards; map gender and age; vary speed slightly by mood (firm 0.95, pleased 1.05).

### Medium (a few days each)

7. **ASR-aware repair.** Mark speech-sourced turns in the prompt ("This was transcribed from speech and may contain misheard words; if a word makes no sense, guess what they meant and check"). Also fuzzy-match learner words against ledger items and menu words (phonetic match) before the model sees them.
8. **Loosen the director.** Phrase the move as an intention ("If it fits, …") and let the model react first to refusals, jokes and side remarks. Add a `react_only` move for short replies with no question. Keep the hard checks (invented numbers, leaked limits) in `check_sentence`; they are what protects scoring, not the move text.
9. **Give characters a small life.** Add 3–5 harmless small-talk facts per card (the day, a habit, a minor opinion). Allow these freely while keeping the validator on numbers and scene-critical facts.
10. **One synthesis per turn, or sentence context.** Synthesise the whole short turn at once (turns are ~8 words, so first-audio cost is small), or pass the previous sentence so intonation carries over.

### Larger (only if time remains)

11. **Expressive TTS.** Test local engines that accept emotion or non-verbal control on the RTX 5060 (for example Chatterbox's emotion intensity or Orpheus's `<laugh>`/`<sigh>` tags, or Sesame CSM-1B), driven by the director's mood. Measure first-audio time against Kokoro before switching; the October benchmark showed ChatTTS was too slow.
12. **Backchannels while the learner talks.** Quiet "mm-hmm" at pauses inside long learner turns. Recent work finds well-timed backchannels improve perceived naturalness and engagement ([RESPOND, arXiv 2603.21682](https://arxiv.org/html/2603.21682v2); [backchannel control, arXiv 2609.29418](https://arxiv.org/pdf/2609.29418)), but it depends on reliable echo cancellation and can trigger barge-in. Try it last.
13. **Speech-native / full-duplex model.** The Omni research on `F:\Hikari-Omni-Research` is the long-term route to real overlap and timing. Not needed to fix the problems above.

## How to tell if it worked

Add to the Monitor and to `scripts/conversation_eval/metrics.py`:

- Response gap: end of learner speech → first audible AI sound. Target p50 < 1 s (with an acknowledgement clip) and < 1.5 s to the full reply.
- Cut-ins: how often the learner kept talking after the turn was closed.
- Stock-line rate and `garbled` rate on turns with confident ASR.
- Question ratio per AI turn (now 41 %) and share of turns opening with a reaction.
- Human rating: add a 1–5 "felt like a real conversation" item to `EVALUATION_PROTOCOL.md`. Only people can judge this; the gates cannot.
