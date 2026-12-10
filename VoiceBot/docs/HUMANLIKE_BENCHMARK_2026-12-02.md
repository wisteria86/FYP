# Does Hikari sound human? Two benchmarks, 2 December 2026

Two established methods were adapted to Hikari. Neither needs human raters. Both use only free models or no model.

| Benchmark | Based on | What it answers |
|---|---|---|
| Real-talk statistics (`scripts/conversation_eval/realtalk.py`) | Switchboard Dialog Act Corpus (Jurafsky, Shriberg & Biasca 1997): 1,155 recorded phone calls, hand-labelled | Do the characters' turns have the shape of real talk? |
| Pairwise AI judging (`scripts/conversation_eval/pairwise.py`) | ACUTE-Eval (Li, Weston & Roller 2019) | Shown two whole conversations, which character sounds more human? |

## What was compared

Every version used the same scripted learner lines: three scenes (cafe, neighbour, support call), one run each.

- **before**: commit `26a8e5c`, the last version before today's flow fixes, on Qwen.
- **now**: today's working tree, on Qwen with the backups switched off.
- **backup model**: today's working tree with every line from `gpt-oss-120b` (neighbour and cafe only).
- **prepared lines**: a run where the daily limit ran out and most replies were prepared lines.
- **human-written**: the cafe conversation from `CONVERSATION_FLOW_EXAMPLE.md`. It was written to show the target, so it is not a recording.

## 1. Real-talk statistics

The same plain word rules measure both the real calls and Hikari's character turns. Placement shows where Hikari falls among the 2,298 real speakers:

- **typical**: inside the middle 50%;
- **unusual**: in the outer 30%;
- **rare**: beyond the 10th or 90th percentile.

| Measure | Real calls: middle half (median) | before | now | human-written |
|---|---|---|---|---|
| Words per turn (median) | 4 to 9 (6) | 8, typical | 9, typical | 10, unusual |
| Short turns, 1 to 3 words | 29% to 50% (39%) | 8%, rare | 15%, rare | 11%, rare |
| Turns that ask a question | 2% to 10% (6%) | 42%, rare | **65%, rare** | 44%, rare |
| Turns that only show listening | 18% to 39% (29%) | 0%, rare | 12%, unusual | 11%, unusual |
| Fuller turns that open with a reaction | 15% to 27% (20%) | 23%, typical | **42%, rare** | 22%, typical |
| Turns with an opinion or feeling (weak rule) | 7% to 17% (12%) | 4%, rare | 15%, typical | 22%, unusual |
| Turns saying something about themselves | 22% to 39% (31%) | 42%, unusual | 54%, rare | 44%, unusual |
| Turns that reuse a word from the other person | 5% to 12% (8%) | 23%, rare | 19%, rare | 11%, typical |

How well the rules match Switchboard's own hand labels:

| Rule | Precision | Recall |
|---|---|---|
| Question | 89% | 72% |
| Listening only | 84% | 89% |
| Opinion | 46% | 35% |

The opinion rule is too weak to rely on.

**What it shows**
- **Better than before:** characters now sometimes just show they are listening (from 0% to 12% of turns), and they give opinions.
- **Worse than before:** characters ask questions far too often, in 65% of turns against 42% before. They also open with "Oh,"/"Right," almost twice as often as real speakers do. Both are most likely caused by today's instruction to "end on something they can easily respond to", plus the reaction-first rule.
- **Not every gap is a fault.** A service or hosting scene with a learner naturally asks more than two strangers chatting by phone: even the human-written cafe asks in 44% of turns. So the fair target is closer to 40% than to 6%, and 65% is still too high.
- **Very few short turns.** All versions, including the human-written one, have far fewer 1-to-3-word turns than real talk. Real speakers trade short turns much more.

## 2. Pairwise AI judging (ACUTE-Eval style)

**How it works**
- Each pair of conversations is judged twice, with the two sides swapped.
- A side only wins a question if the judge picks it in both orders; otherwise it is a tie.
- There are two judges from different model families: Qwen and gpt-oss-120b.
- Judges must pass calibration pairs with a known better side.

**Calibration**
- Both judges picked the known better side in 100% of calibration pairs.
- No verdict flipped when the sides were swapped.
- The calibration pairs are easy, though: in each one the better side is very clearly better. So passing shows the judges can tell an obvious difference, not that they are sensitive to small ones.

| Comparison | Judge | Sounds more human | Prefer to talk to | More interesting | Listens better |
|---|---|---|---|---|---|
| now vs before | gpt-oss-120b | now 3 of 3 | now 3 of 3 | now 3 of 3 | now 3 of 3 |
| now vs human-written | gpt-oss-120b | human 1 of 1 | human 1 of 1 | human 1 of 1 | human 1 of 1 |
| now (Qwen) vs backup (gpt-oss) | gpt-oss-120b | backup 1 of 1 | backup 1 of 1 | backup 1 of 1 | backup 1 of 1 |

Example reasons the judge gave:
- On now vs before, the judge quoted Sam's "It's a slow night. Want the sandwich?" as "a natural, off-script comment".
- On now vs human-written, it quoted "I know, I know! But the sandwich is really good" as the spontaneous reaction the current version still lacks.

**Limits of this run**
- **The Qwen judge is missing** for the last three comparisons. Its daily limit ran out partway through the run. Rerunning the command fills in only what is missing:
  `.venv\Scripts\python.exe -m scripts.conversation_eval.pairwise --plan tmp/eval/bench-plan.json --output tmp/eval/pairwise-2026-12-02 --delay 18`
- **The judge favours longer conversations.** In decided verdicts, the side with more character words won 71% of the time, so length explains part of each win.
- **The backup-model verdict is suspect.** It came from gpt-oss judging its own writing, which is exactly the self-preference case the Qwen judge is there to check. Do not trust it until the Qwen verdict is in.
- **The samples are small**, with one run per scene. Treat the direction of each result as meaningful, not the exact percentages.

## What to do next

1. **Ask fewer questions.** Change "end on something they can easily respond to" so that a remark, an offer or an opinion also counts as something to respond to. A turn should end on a question at most about half the time. Then rerun both benchmarks to check that the question rate falls towards 40% while the pairwise wins hold.
2. **Allow more short turns.** Let the director choose a short receipt or reaction ("Oh, nice.", "Ha, fair.") as a whole turn when nothing is owed.
3. **Use more runs.** Re-run with `--runs 2` or more per version once the daily limits have reset, and spread the runs across days.

## How to rerun

```
.venv\Scripts\python.exe -m scripts.conversation_eval.humanlike --runs 1 --delay 22 --output tmp/eval/bench-now
python -I scripts/conversation_eval/realtalk.py --sets "now=tmp/eval/bench-now.json" "before=tmp/eval/bench-before.json" --output tmp/eval/realtalk
.venv\Scripts\python.exe -m scripts.conversation_eval.pairwise --plan tmp/eval/bench-plan.json --output tmp/eval/pairwise --delay 18
```

The corpus is read straight from `tmp/corpora/swda/swda.zip`, downloaded from github.com/cgpotts/swda under the GPL-2.0 licence. It is not committed. Each full benchmark pass uses roughly 70,000 Qwen tokens for generation and 50,000 for judging, so run generation and judging on different days, or leave the backups on for generation.
