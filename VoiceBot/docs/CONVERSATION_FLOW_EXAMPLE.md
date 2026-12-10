# Human conversation flow — worked examples

These are the same two beginner lessons Hikari already has (`english-06` cafe, `english-01` neighbour), with the same characters and facts, written the way people actually talk. Every AI turn is annotated with:

- **Open:** what is still waiting for a reply before this turn, and who owes it.
- **Slots:** the four-part turn from `CONVERSATION_FLOW_2026-11-28.md`:
  `R` Receipt (oh / okay / reaction) · `D` Due (what is owed) · `E` Expand (extra detail, hook) · `N` Next (a new question or offer). A dash means the slot is empty on purpose.
- **Why:** the human pattern behind it.

The learner lines are invented to cover the hard cases from the real calls: refusal, complaint, mishearing, "now what", an unexpected question, and a goodbye. Lines in *italics* are what the speech recogniser produced.

Beginner rule used throughout: simple words and short sentences, but **spoken** English (contractions, "oh", "ah", fragments). Never textbook English.

---

## Example 1 — Ordering at a small cafe (Sam, server)

Facts Sam has: menu is tea (2) and cheese sandwich (4); Sam recommends the sandwich. Small-talk details added to the card: the kitchen closes soon; the sandwich is toasted; it's a busy evening.

| # | Speaker | Line | Open before this turn | Slots | Why |
|---|---|---|---|---|---|
| 1 | **Sam** | Hi, good evening! Just you tonight? | — | R– D– E– **N** | Opening. One easy question that's simple to answer. |
| 2 | Learner | Yes, just me. | Sam's question → learner | | |
| 3 | **Sam** | Great. Sit anywhere you like. Here's the menu. It's a short one tonight! | none | **R** "Great" · D– · **E** "short one tonight" · N– | Receives the answer. No question: the hook "short one" invites the learner to speak. |
| 4 | Learner | Short? What is on the menu? | | | Learner picks up the hook (stepwise topic). |
| 5 | **Sam** | Just two things: tea, and a cheese sandwich. Sorry, the kitchen's almost closed. | learner's question → Sam | R– · **D** answer · **E** reason · N– | Answer first, plainly. The reason heads off a complaint before it comes. |
| 6 | Learner | Oh. Only two? | learner complaint → Sam owes a reply | | A mild complaint makes a reply due. |
| 7 | **Sam** | I know, I know! But the sandwich is really good. I'd get that. | complaint | **R** affiliation "I know" · **D** account / make up for it · **E** recommendation · N– | Agrees with the feeling instead of defending. The recommendation is an offer without a question mark. |
| 8 | Learner | Hmm. I am not hungry. I will not order anything. | Sam's implied offer → declined | | **Refusal** (a dispreferred answer). |
| 9 | **Sam** | Oh, that's fine! No problem. Maybe just a tea? It's only two. | refusal received | **R** "Oh" · **D** accept it lightly · E– · **N** smaller linked offer | A refusal is accepted first, never ignored. The next offer is smaller and tied to what they said ("not hungry" → just a drink). |
| 10 | Learner | Hmm… okay. One tea. | | | |
| 11 | **Sam** | One tea. Milk? | Sam must take the order properly | **R** read-back "One tea" · D– · E– · **N** insert question | Read-back is grounding. "Milk?" is an insert question that sorts out a detail before the order is complete. Two words is a perfectly human turn. |
| 12 | Learner | *What?* | learner open repair → Sam | | |
| 13 | **Sam** | Milk. In your tea? | repair | **D** repeat the key word, shorter | Repair is short and specific. Not "Sorry, could you repeat that?" from a stock list. |
| 14 | Learner | Ah, yes please. A little milk. By the way, my name is Abdul. | Milk answered. New first action: self-intro → Sam owes a return. | | Two actions in one turn. Both need a reply. |
| 15 | **Sam** | A little milk, got it. Oh, hi Abdul! I'm Sam. | intro | **R** "got it" · **D** return name · E– · N– | Closes the milk exchange, then returns the introduction. A name is a social move, not "off topic". |
| 16 | Learner | *Do you have banner?* | learner question; the word is probably misheard | | ASR heard "banner". |
| 17 | **Sam** | Paneer? Ah, sorry, no. Only cheese tonight. | question with likely trouble | **D** candidate repair "Paneer?" + dispreferred "Ah, sorry, no" + alternative | Most specific repair: guess and check in one word. The "no" is softened and offers what there is. |
| 18 | Learner | Okay. The cheese sandwich… it is hot? | | | |
| 19 | **Sam** | Yeah, it's toasted. Nice and hot. | question | R– · **D** answer · **E** detail | Answer plus a little more, so it doesn't end at "Yes." |
| 20 | Learner | Okay, one sandwich also. | Earlier refusal reversed. Now an order. | | |
| 21 | **Sam** | Oh, good choice! So that's one tea with a little milk, and one cheese sandwich. Anything else? | order | **R** assessment · **D** read the order back · E– · **N** pre-closing of the order | "Check the order" (stage b3) happens because a server naturally reads back, not because a stage timer fired. |
| 22 | Learner | Now what? | "Anything else?" is answered by implication (no) | | The learner is lost. In a real cafe, the reply is the next step. |
| 23 | **Sam** | Now I make it! That's six, please. You can pay now or later. | | **D** treat as "no" and give the next step in the scene · **N** payment | No "I didn't catch that". No "You can say…". The scene itself shows what comes next. |
| — | *Coach panel (silent, not spoken by Sam)* | *Tip: try "I'll pay now" or "Can I pay by card?"* | | | Teaching stays out of the character's mouth. |
| 24 | Learner | I pay now. Card is okay? | | | |
| 25 | **Sam** | Card's fine. … There you go. Thanks! | question | **D** preferred: quick and plain | A "yes" needs no softening. |
| 26 | Learner | Thank you, Sam. | thanks → Sam | | |
| 27 | **Sam** | You're welcome! I'll bring it over in a minute. | thanks | **D** return the thanks · **E** what happens next (closing) | Service closing: thanks returned, then a future arrangement. The scene ends here. |

### What the director would hold at a few points

```
after turn 8   last_act: refuse   open: none   owed: [accept refusal]
               hooks: ["not hungry"]   stage b1: not done (no order yet, no explicit "nothing")
               → slots R + D(accept) + N(offer linked to "not hungry")

after turn 14  last_act: [answer(milk), self_intro]   owed: [receipt milk, return name]
               → slots R + D(return name); N empty because two owed items already fill the turn

after turn 16  last_act: question   asr_confidence: low on "banner"
               phonetic match → "paneer" (not on menu)   → D(candidate repair + dispreferred no + alternative)

after turn 22  last_act: lost   open: Sam's "Anything else?"
               → treat open question as answered "no", give next action in world; coach hint to panel
```

### The same moments as Hikari handled them on 25 Nov

| Moment | Hikari | Above |
|---|---|---|
| Complaint "is that all?" | "Yes, just tea and the cheese sandwich." | "I know, I know! But the sandwich is really good." |
| Name given | "Nice to meet you, Abdul. What will you order?" | "Oh, hi Abdul! I'm Sam." |
| Refusal | "Okay. Is there anything you want to ask about the menu?" | "Oh, that's fine! No problem. Maybe just a tea?" |
| Mishearing | "Sorry, I do not know Baneer." / "What is Banir?" | "Paneer? Ah, sorry, no. Only cheese tonight." |
| Lost | "Sorry, I missed that. Could you say it again?" ×3 | "Now I make it! That's six, please." |

---

## Example 2 — Meeting a new neighbour (Alex)

Facts Alex has: moved into flat 12 last week; works as a nurse; looking for the nearest food shop; has to leave soon to catch a bus. Hidden need: feels a little lonely, shared only if asked a good question. Small-talk details added: still unpacking boxes; works night shifts.

| # | Speaker | Line | Open before this turn | Slots | Why |
|---|---|---|---|---|---|
| 1 | **Alex** | Oh, hi! Sorry, I'm new. I just moved into flat 12. | — | **N** greeting + self-intro | Opens with a greeting and a reason to talk. No interview question. |
| 2 | Learner | Hello. Welcome. I am Abdul. | | | |
| 3 | **Alex** | Thanks! Hi Abdul, I'm Alex. Nice to meet you. | greeting, name → Alex owes return | **R** "Thanks" · **D** return name | Names are swapped as a pair. Alex asks nothing yet. |
| 4 | Learner | When did you come? | | | |
| 5 | **Alex** | Just last week. Still so many boxes! | question | **D** answer · **E** "boxes" hook | Answer plus a hook to talk about. |
| 6 | Learner | Haha, boxes. It is hard. | learner assessment → a second assessment is due | | |
| 7 | **Alex** | So hard. And I don't know the area at all yet. | assessment | **D** agree, stronger ("So hard") · **E** new hook | People answer an assessment with a matching or stronger one. The new hook steps toward the shop topic. |
| 8 | Learner | What is your work? | | | |
| 9 | **Alex** | I'm a nurse, at the hospital. Lots of night shifts. What about you? | question | **D** answer · **E** detail · **N** return the question | Reciprocity: a personal question gets returned. |
| 10 | Learner | I am a student. | | | |
| 11 | **Alex** | Oh, nice! What do you study? | answer | **R** "Oh, nice" · **N** stepwise follow-up | Receipt first, then a follow-up built on their answer. |
| 12 | Learner | Computer. | | | |
| 13 | **Alex** | Computers! Clever. Hey, maybe you know: is there a food shop near here? | answer | **R** assessment · **N** marked topic shift ("Hey, maybe you know") | The shift is signalled and tied to "don't know the area" from turn 7. |
| 14 | Learner | Yes, uh… corner. Left side. | | | |
| 15 | **Alex** | On the corner, on the left? Oh, perfect. Thank you! | answer, partly unclear | **D** candidate understanding · **R** "Oh, perfect" + thanks | Checks by repeating. Grounding is natural here. |
| 16 | Learner | It is open late. | news → receipt due | | |
| 17 | **Alex** | Oh, great. That's good for my night shifts. | news | **R** "Oh" (that's news to me) · **E** link back to turn 9 | Ties the news to something already said: shared memory of the conversation. |
| 18 | Learner | You live alone? | good personal question → may unlock the hidden need | | |
| 19 | **Alex** | Yeah, just me. Honestly, it's a bit quiet. It's nice to meet someone. | | **D** answer · **E** hidden need | Shared because the learner asked a good question, not on a turn counter. |
| 20 | Learner | Me too. Nice to meet you. | | | |
| 21 | **Alex** | Oh, what time is it? Ah, I have to catch my bus. | — | **N** pre-closing with a reason | A closing starts with a pre-closing the learner can accept or delay. |
| 22 | Learner | Okay, no problem. | pre-closing accepted | | |
| 23 | **Alex** | It was really nice to meet you, Abdul. See you around? | | **D** closing proper: appreciation + future | |
| 24 | Learner | Yes, see you. | | | |
| 25 | **Alex** | Bye! | | **D** terminal exchange | **The call ends here.** Nothing is said after goodbye. |

### Branches (what changes if the learner does something else)

**Learner delays the pre-closing (after turn 21):**
> Learner: Wait, one question. Where is the bus stop?
> **Alex:** Oh, sure, quick! It's just outside, I think? *(D: grant the delay, answer)*
> Learner: Yes, outside.
> **Alex:** Great. Okay, I really have to run. Nice meeting you, Abdul! *(pre-closing again, then closing proper)*

**Learner asks something Alex can't know ("Can you tell me about Maya?"):**
> **Alex:** Maya? Hmm, I don't think I know her. Does she live here? *(candidate check + dispreferred "hmm, I don't think" + a question back. Not "I don't know Maya.")*

**Learner gives a one-word answer twice in a row ("Yes." / "Okay."):**
> **Alex:** *(nothing open, so Alex offers something easy to pick up instead of a harder question)* I like the building, the people seem nice. Have you lived here long?

**Learner is lost ("What are we doing?"):**
> **Alex:** Oh, just saying hi! I'm new here. *(answer in the world)*
> *Coach panel: Tip: tell Alex your name, or ask where they moved from.*

**Learner says goodbye early (turn 6: "Okay, bye"):**
> **Alex:** Oh, okay! Nice to meet you. Bye! *(Accept it. The call ends. Score shows the unfinished goals; Alex does not drag the learner back.)*

---

## What to look for when you judge

1. Does every AI turn deal with what was just said before doing anything new?
2. Are refusals, complaints and names answered, not skipped?
3. Do turn lengths vary? (Here they range from two words, "One tea. Milk?", to three sentences.)
4. Are fewer than about a quarter of AI turns questions? (Cafe: 6 of 14 turns contain one. Neighbour: 6 of 13. Several are offers or returns, not interview questions.)
5. Does the character ever teach? It shouldn't. Hints live in the coach panel.
6. Does the goodbye end the call?
