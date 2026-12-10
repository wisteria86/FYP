# How humans actually talk, and why Hikari doesn't — 28 November 2026

This compares what conversation research says about the structure of human talk with what Hikari's scene engine does, using the real calls in `data/hikari.db` (cafe "Ordering Food" 25 Nov, neighbour "First Greetings" 14 and 19 Nov). It is about **flow**: what comes next, and why. Voice and audio are out of scope here.

## The one-sentence answer

Hikari runs a conversation as **a list of stages, one reply per learner turn, with the reply type chosen from a menu**. People run a conversation as **a chain of small paired actions, where each turn is shaped by what the previous turn made due**. Almost every unnatural moment in the transcripts comes from that difference.

## Part 1. How human conversation is organised

Conversation analysis (CA) has studied recorded everyday talk for fifty years. The findings below are the stable core. They hold across languages.

### 1. The unit is the sequence, not the turn

Talk is built from **adjacency pairs**: a first action that makes a matching second action due (question → answer, offer → accept/decline, greeting → greeting, request → grant/refuse). Schegloff calls this "the basic unit of sequence organization" ([Schegloff 2007, *Sequence Organization in Interaction*](https://www.cambridge.org/core/books/sequence-organization-in-interaction/insert-expansion/7E01D8FD1B90854C305BFFA54B9FFFC1)).

Pairs grow in three places, and these expansions are found in every language studied ([Kendrick et al., "Sequence organization: a universal infrastructure for action"](https://forms.mpi.nl/node/48354)):

| Expansion | What it does | Cafe example |
|---|---|---|
| **Pre-** | Checks the ground before the main action | "Are you ready to order?" before "What would you like?" |
| **Insert** | Sorts something out before answering | "What would you like?" → "Is the sandwich hot?" → "Yes, toasted." → "Then one of those." |
| **Post-** | Receives or closes the answer | "One sandwich." → "Lovely." |

So the question "what happens next?" has a precise answer in human talk: **whatever the last first-action made due**. If nothing is due, someone starts a new pair.

### 2. Preference: yes and no are built differently

Second actions are not equal. Agreeing, accepting and granting are **preferred**: said quickly and plainly. Refusing, disagreeing and declining are **dispreferred**: delayed, softened with "well", "oh" or "hmm", given a reason, and often paired with an alternative ([Pomerantz 1984; Pomerantz & Heritage 2012](https://pure.mpg.de/pubman/item/item_3034731_3/component/file_3055705/Enfield_etal_2018.pdf)). Answers that do not really answer arrive later than ones that do (Stivers et al. 2009).

- Preferred: "Do you have paneer?" → "Yes, we do!"
- Dispreferred: "Do you have paneer?" → "Ah, sorry, no. We've only got the cheese sandwich today. It's good, though."

### 3. Third position: people receive answers before moving on

When someone answers, the asker usually marks receipt before doing anything else: **"oh"** (that's news to me), **"okay"** (accepted), or an assessment ("oh nice", "that's a shame"). Heritage called "oh" a *change-of-state token* (Heritage 1984, in *Structures of Social Action*). This small turn closes the sequence and shows the answer landed. Without it, the next question reads as if the answer was ignored.

### 4. Answers do more than the question asked

People seldom give the bare minimum. A yes/no answer is often expanded or reshaped ([Stivers, transformative answers](https://pure.mpg.de/pubman/item/item_66701_8/component/file_224876/Stivers_Transformative_Answers_Lang_in_Soc_20120.pdf)). Extra details ("I just moved in, I'm a nurse at the hospital") give the other person something to pick up. That is how talk keeps going without anyone running an interview.

### 5. Topics move step by step

New topics usually grow out of the last thing said: a word or idea from one turn becomes the hook for the next. This is **stepwise topic transition** (Jefferson 1984; [Yang thesis, ch. 3](https://etheses.whiterose.ac.uk/id/eprint/26984/)). Abrupt, unconnected changes are marked ("anyway…", "by the way…") and rarer ([Riou 2017](https://hal.archives-ouvertes.fr/hal-01915836/file/Riou%202017_ACCEPTED_Transitioning%20to%20a%20new%20topic%20in%20AmE%20conversation.pdf)).

### 6. Repair is constant, short and specific

Listeners flag trouble about **once every 1.4 minutes** in every language studied. They choose the **most specific** form available, and the fix is usually no longer than the original turn ([Dingemanse et al. 2015, PLOS ONE](https://pmc.ncbi.nlm.nih.gov/articles/PMC4573759/)). The three types, weakest to strongest:

1. Open: "Huh?", "Sorry?" (I didn't get any of it)
2. Restricted: "You like *what* better?" (I got part of it)
3. Candidate understanding: "Paneer?" or "You mean paneer?" (I think I got it; confirm)

People prefer to fix their own trouble and avoid saying the other person is wrong ([Schegloff, Jefferson & Sacks 1977](https://www.cambridge.org/core/books/sequence-organization-in-interaction/summary-and-applications/F6AEF84D870896D43A9DE877DC1F8691)).

### 7. Turns vary a lot in size

Human turns run from one-word continuers ("yeah", "mm", "oh really?") to long tellings. Who gets the floor follows rules: the current speaker can select the next one (by name or gaze, or by asking a question), otherwise someone self-selects (Sacks, Schegloff & Jefferson 1974). Gaps are short, about 200 ms on average ([Stivers et al. 2009](https://pubmed.ncbi.nlm.nih.gov/19553212/)).

### 8. Reciprocity

Personal questions get returned ("And you?"), and one story invites a matching one (a "second story"). Neither person does all the asking.

### 9. Openings and closings are sequences too

People do not just stop. A closing has a **pre-closing** ("Okay…", "Well, I'd better…"), which the other person may accept or use to raise one more thing. Then come closings proper (thanks, arrangements: "see you around") and a **terminal exchange** ("Bye." / "Bye!") ([Schegloff & Sacks 1973, "Opening up closings"](https://conversationanalysis.org/mp-files/opening-up-closings.pdf)). Once goodbyes are exchanged, the conversation is over.

### 10. Grounding

Speakers keep checking that they are understood: acknowledgments, read-backs ("so one tea, one sandwich"), clarifications. LLMs do this far less. Off-the-shelf models were **77.5 % less likely** to produce grounding acts than humans in the same context, and preference training (RLHF-style) made it worse ([Shaikh et al., NAACL 2024](https://aclanthology.org/2024.naacl-long.348)).

### What we know about LLM dialogue vs human dialogue

- Compared with the Switchboard phone corpus, LLM-simulated conversations had **turns that ran substantially longer** and **less variety in how turns are built** ([Mayor et al. 2025, *Cognitive Science*](https://onlinelibrary.wiley.com/doi/10.1111/cogs.70106)).
- In task conversations, LLM agents took fewer, much longer turns than humans ([arXiv 2509.17619](https://arxiv.org/html/2509.17619v1)).
- Human-likeness drops as conversations get longer: models that pass at 6 turns fail more at 12 ([DialogueForge](https://arxiv.org/pdf/2507.15752)).

Hikari already prevents long turns with word caps. The problem it has is the opposite one: every turn is the **same** short shape.

## Part 2. Side-by-side: human flow vs Hikari

### Cafe, 25 Nov (real lines; "Human" is what CA predicts a server would do)

| # | Learner | Hikari (move) | What went wrong in flow terms | Human |
|---|---|---|---|---|
| 1 | What is the menu here Sam | We have tea and a cheese sandwich. (answer) | Fine, but a bare minimum answer with no hook. | "Just two things tonight: tea, and a cheese sandwich. The sandwich is really good." |
| 2 | Oh, but is that all there is to the menu | Yes, just tea and the cheese sandwich. (create_opportunity) | The learner's "oh, but is that all" is a mild complaint. A complaint makes an account due. None is given. | "I know, sorry! It's a small place. Kitchen closes early." |
| 3 | Okay, by the way, my name is Abdul Rahman | Nice to meet you, Abdul. What will you order? (redirect) | Marked as off topic. A name is a social move; it is reciprocated, not redirected. | "Oh, nice to meet you, Abdul! I'm Sam. So, what can I get you?" |
| 4 | I will not order anything, Mister Sam | Okay. Is there anything you want to ask about the menu? (advance_beat) | A refusal is a dispreferred answer, and it gets ignored. The stage moved on **because two turns had passed** (`stall_turns: 2`), not because of anything said. | "Oh! No problem. Just looking? Take your time." |
| 5 | Nah, I do not know what to ask | You can ask me about the food. You can say: What do you recommend? (orient) | The server tells the customer what to say. That is a teacher, not a waiter. | "Well, most people get the sandwich. Want to try it?" |
| 6 | …but I I like bunny better | We do not have bunny. Only tea and cheese sandwich. | Treats a mishearing as real. Answers a "no" flatly. | "Sorry, you like *what* better?" |
| 7 | No, I meant Baneer better | Sorry, I do not know Baneer. | Second chance at repair missed. | "Oh, paneer? Ah, sorry, no paneer here." |
| 8 | Banir | What is Banir? | Third. | — |
| 9 | Do you have grilled cheese sandwich | Yes. | Minimal answer with no expansion, then the server waits. | "Yes! That's the one, it's toasted. Want one?" |
| 10 | Oh cool | Would you like tea with that? (probe) | Okay: an offer as the next pair. | Same. |
| 11 | Okay now what | Sorry, I missed that. Could you say it again? (clarify) | **Bug**: classed as garbled audio. The learner is lost and gets open-class repair. | "Now I'll bring it over. That's four, please." |
| 12 | Okay, now what | I didn't quite catch that. Could you say it another way? | Same bug, repeated. | — |

### Neighbour, 14 Nov

| Learner | Hikari | Flow problem |
|---|---|---|
| Hello Alex, my name is Abdul | Nice to meet you, Abdul. I am a nurse. | "I am a nurse" comes from nowhere. Cause: `_body_move` reveals a fact **on every even-numbered move** (`len(scene['moves']) % 2 == 0`), whatever was said. The name is not returned ("And you?" is missing even though Alex asked first). |
| Okay, you're there so what can I do for you | Hello, Abdul. I just moved in. | Greets again; repeats the opening. The question is not answered. |
| Oh, it is busy | Yeah, very busy. | No expansion, no hook. Dead end. |
| can you tell me about Maya | I don't know Maya. | Flat dispreferred answer with no "hmm", no account, and no question back ("Is she on this floor?"). |
| Okay, let's go | I really must go now. | Pre-closing… |
| Yeah, you could go by | Okay, I am leaving now. | …another pre-closing… |
| Alright | Good luck finding the shop | …a third. There is never a terminal exchange ("Bye! See you around."), and then the chat continues ("Try the corner store"). Closings are three separate lines from a list, not one sequence. |

### Counting the pattern (all v3 sessions)

- AI turns average **7.7 words**, with little variety. In human talk, many turns are one or two words and some are long.
- **41 %** of AI turns end in a question. Asking keeps coming from the AI side, so it feels like an interview.
- Third-position receipts ("oh", "okay", "nice") open only a handful of turns.
- Learner turns like "now what" and "what are we doing now" come up repeatedly. The learner is never given a natural next action, because the character waits for the learner to perform a stage objective.

## Part 3. Why the engine produces this

| Human mechanism | What Hikari does instead | Where |
|---|---|---|
| Next action = what the last turn made due | Next action = a move picked from stage, turn count and keyword patterns | `scene_director.direct`, `_body_move` |
| Stages emerge from completed sequences | A stage advances when a regex matches, or after `stall_turns` (2) regardless of what was said | `beat['signals']`, `stalled` in `direct` |
| Preferred vs dispreferred shapes | No idea whether the learner accepted, refused or complained | `read_local` has no accept/refuse/complain act |
| Third-position receipts | Not modelled; `advance_beat` says "react in a few words" only sometimes | `MOVES` |
| Expanded answers with hooks | Word caps (16 for beginners) and "one easy question" squeeze out expansion | `LEVEL_WORD_CAP`, `LEVEL` in `dialogue_style.py` |
| Stepwise topics | New topics are pulled from a fixed `opportunity` list | `_next_line(scene, beat['opportunity'])` |
| Specific repair | Garbled → three stock open-class lines; "now what" misread as garbled | `read_local`, `STOCK` |
| Reciprocity | Not tracked: who asked what, who still owes an answer | — |
| Closings as one sequence | Closing is a stage with separate lines; nothing ends the call after goodbye | `close` beat, `wind_down` |
| Character as a person with things to say | "This is ALL you know" plus 3–4 ledger facts | `dialogue_style.character_prompt` |
| Teacher and character are separate roles | `orient` and coach steps are spoken by the character | `direct` confusion branch, `orient` lines in packs |

## Part 4. The flow: a human-shaped turn model for Hikari

Keep what works: code still owns facts, figures, limits and scoring. Change **what the director tracks and how it builds a turn**.

### A. Track open sequences, not just stages

Keep a small per-scene record:

```
open:     what first-action is waiting for a second, and who owes it
          e.g. {by: 'sam', type: 'offer', text: 'Would you like tea?', owed_by: 'learner'}
last_act: what the learner just did — answer | accept | refuse | complain | question |
          request | offer | greeting | self-intro | news | assessment | ack | lost | trouble
owed:     things the character owes back — a returned name, a returned "and you?",
          an account after a complaint, an answer to a question
hooks:    words or ideas the learner offered that can be picked up (stepwise topics)
```

The learner's act can come from local rules plus the existing optional reader; the model only needs to fill a few fields.

### B. Build each AI turn from slots, in this order

```
[1 Receipt]  oh / okay / ah / right / an assessment of what they said   (if they answered or told news)
[2 Due]      whatever is owed:
               their question            → answer it (preferred: plain; dispreferred: soften + reason + alternative)
               their refusal/complaint   → accept or account; never ignore
               their greeting/intro      → return it ("I'm Sam")
               trouble in what they said → most specific repair ("Paneer?")
[3 Expand]   optional: one extra detail or a hook                              (varies turn length)
[4 Next]     optional: a new first-action, ONLY if nothing is still open,
             linked to a hook (stepwise), and not if the last two AI turns ended in a question
```

Slots 1 and 4 are optional and should often be empty. Some turns are just "Oh, nice!", some are three sentences. This replaces the single-move menu. The stage goal moves into slot 4 as the character's own reason to talk ("I want to take the order"), not as a line to say.

### C. Move stages only when a sequence completes

- Stage 1 of the cafe ends when the order request (or an explicit "nothing for me") has been **answered and received**, not after two turns.
- If the learner stalls, the character makes a new offer inside the scene ("Most people get the sandwich. Want one?") instead of jumping stages.
- Keep `stall_turns` only as a last-resort safety net, say 5 turns, so a scene still cannot loop.

### D. Repair by specificity

1. Confident ASR, but the meaning is unclear → candidate understanding ("Paneer?") using phonetic matches against the ledger and menu words.
2. Part of it heard → restricted repair, repeating the heard part ("You like what better?").
3. Nothing usable → open repair, said briefly and differently each time.
4. "Now what?", "What are we doing?" → the character gives the next natural action in the world ("Now I'll bring it. That's four, please."). Coach hints go to the side panel, never in the character's mouth.

### E. Make closings one sequence

Pre-closing (with a reason: "Oh, my bus!") → if the learner accepts, closing proper ("Nice meeting you, Abdul") → terminal exchange ("Bye! See you around.") → **the call ends**. If the learner declines the pre-closing ("Wait, one more thing"), the closing pauses.

### F. Give characters something to say

Add 3–5 harmless small-talk details per card (why they're here today, a minor opinion, something about the place) that the model can use freely for expansion and second stories. The validator still blocks invented figures and scene-critical claims.

### G. Prompt changes to match

- Replace "Your next line: {move}" with the slot plan above, filled in by code ("They refused your offer. Accept it lightly. Nothing is open. You may offer something else linked to: 'just looking'").
- Show the model the open sequence and the hooks.
- Allow spoken English: contractions, "oh/ah/well", fragments. Simple vocabulary for beginners is fine; textbook grammar is not.
- Drop the bare cap of one question per turn in favour of the rule that slot 4 is skipped after two AI questions in a row.

## Part 5. Fix order

1. **Bugs that break flow now.** "now what" read as garbled; stage moving on after 2 turns; facts revealed on every even move; character saying "You can say…".
2. **Receipts and preference.** Add learner acts accept/refuse/complain/self-intro, plus slots 1–2. This alone fixes rows 2, 3, 4, 6 and 9 in the cafe table.
3. **Specific repair** with candidate understanding.
4. **Sequence tracker and slot 4** (questions only when nothing is open, linked to hooks).
5. **Closing sequence** and call end.
6. **Small-talk details** on cards.

## How to check it

Gate-style checks can count structure. Add these to `scripts/conversation_eval/metrics.py`:

- Share of AI turns that open with a receipt after a learner answer (target: most).
- Share ending in a question (now 41 %; target below about 25 %).
- Unanswered owed items: returned names, "and you?", accounts after complaints (target 0).
- Spread of AI turn length (standard deviation, not just the mean).
- Stage changes with no completed sequence (target 0).
- Repair type used vs ASR confidence.

Only people can judge whether it now *feels* human. Add one human rating item ("this felt like a real conversation", 1–5) to `EVALUATION_PROTOCOL.md`, and re-read the transcripts, as before.
