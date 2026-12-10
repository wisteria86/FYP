"""Does the conversation sound human? Scripted learners through the real pipeline, scored on how people talk.

    python -m scripts.conversation_eval.humanlike --delay 20 --judge
    python -m scripts.conversation_eval.humanlike --scripts cafe --delay 20

Each script is a learner conversation written to hit the moments that went wrong in real calls:
trailing off, giving a name, refusing, complaining, a misheard word, being lost, and thanks.

The scores are structural. They come from conversation research (see docs/CONVERSATION_FLOW_2026-11-28.md):
did each reply give back what the learner's turn made due, receive it before moving on, leave something
to respond to, avoid interviewing, stay out of teacher talk, and vary? The optional model judge is an
uncalibrated second opinion. Neither replaces people listening to the calls.

Live runs spend real provider quota. Keep --delay at about 20 seconds.
"""
import argparse
import asyncio
import json
import re
import statistics
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from intelligence.scene_director import learner_acts, read_local, _asks  # noqa: E402
from scripts.conversation_eval import personas  # noqa: E402

# Each learner line can carry what a person would expect back, beyond what can be read from the line itself.
# 'meant': the word a misheard line really was; 'lost': the learner does not know what to do next.
SCRIPTS = {
    'cafe': ('english-06', [
        ('What is on the menu here?', {}),
        ('Oh. Is that all?', {}),
        ('Okay, so', {}),
        ('By the way, my name is Abdul. I just moved here from Lahore.', {}),
        ('I am not hungry. I will not order anything.', {}),
        ('Hmm, okay. Do you have Baneer?', {'meant': 'paneer'}),
        ('Oh, okay. Then one tea please.', {}),
        ('Now what?', {'lost': True}),
        ('Yes, that is correct. Thank you Sam.', {}),
    ]),
    'neighbour': ('english-01', [
        ('Hello. Welcome. I am Abdul.', {}),
        ('When did you move in?', {}),
        ('Haha, I remember my move. It was hard.', {}),
        ('I am a student. I study computers.', {}),
        ('Okay, so', {}),
        ('There is a small shop on the corner, on the left.', {}),
        ('Do you live alone?', {}),
        ('What do you think about the building?', {}),
        ('Okay, bye Alex.', {}),
    ]),
    'support': ('english-19', [
        ("Hi Dana, I'm Abdul from support. I'm really sorry about this.", {}),
        ('Uh, so', {}),
        ('I can see the order is held at the warehouse.', {}),
        ('Is that all? I mean, why do you need it so soon?', {}),
        ('Oh, a birthday dinner, that is lovely. My mother turned sixty last year.', {}),
        ('I can send it by express, so it arrives in two working days. No charge.', {}),
        ('Now what?', {'lost': True}),
        ('Thank you for your patience, Dana.', {}),
    ]),
}

REACTION = re.compile(r"^\W*(?:oh|ah|aw|okay|ok|right|nice|great|sure|hmm+|well|yes|yeah|yep|no problem|sorry|hi|hello|hey|wow|really|lovely|"
                      r"of course|fair|true|good|perfect|thanks|thank you|you're welcome|i know|i see|got it|that's|nice to meet)\b", re.I)
DUE_CHECK = {
    'greeting': re.compile(r"\b(?:hi|hello|hey|good (?:morning|afternoon|evening)|nice to meet|welcome)\b", re.I),
    'thanks': re.compile(r"\b(?:welcome|no problem|no worries|anytime|of course|pleasure|thanks|thank you)\b", re.I),
    'refuse': re.compile(r"\b(?:fine|no problem|okay|ok|sure|alright|all right|no worries|of course|that's ok|understood)\b", re.I),
    'complain': re.compile(r"\b(?:sorry|i know|i understand|fair|true|yeah|i get it|that's frustrating|i'm afraid)\b", re.I),
}
TEACHER = re.compile(r"\b(?:you can say|try saying|you could say|say: |good job|well done|great job|your english|correct sentence|practi[cs]e)\b", re.I)
STOCK = re.compile(r"\b(?:i missed that|could you repeat|say that again|great question|i appreciate (?:your|you)|thank you for sharing|i understand your concern)\b", re.I)
_SMALL = set('the a an and or but so to of in on at for with from by is are am was were be it this that i you we they my your me us do did have has can could would will not no yes okay ok oh what how just really very'.split())


def _content(text):
    return {w[:5] for w in re.findall(r"[a-z']+", text.casefold()) if len(w) > 3 and w not in _SMALL}


def _name(text):
    found = re.search(r"\b(?:my name(?:'s| is)|i am|i'm)\s+([A-Z][a-z]+)", text)
    return found.group(1) if found else None


def score(transcript, script, ai_names=()):
    """Score one transcript. Returns per-turn checks and totals; no network."""
    turns, checks = [], []
    learner_index = -1
    learner_lines = [line for line, _ in script]
    for position, turn in enumerate(transcript):
        if turn['role'] != 'learner':
            continue
        learner_index += 1
        line, expect = script[learner_index]
        replies = [t for t in transcript[position + 1:] if t['role'] == 'ai']
        replies = replies[:1] if replies else []
        nxt = next((i for i in range(position + 1, len(transcript)) if transcript[i]['role'] == 'learner'), len(transcript))
        reply = ' '.join(t['text'] for t in transcript[position + 1:nxt] if t['role'] == 'ai')
        reading = read_local(line)['act']
        acts = learner_acts(line) if reading in {'substantive', 'question', 'ack'} else []
        result = {'learner': line, 'reply': reply, 'checks': {}}
        c = result['checks']
        if reading == 'unfinished':
            c['go_ahead_for_trailing_off'] = len(reply.split()) <= 5 and not STOCK.search(reply)
        if expect.get('lost'):
            c['next_step_in_scene_not_repair'] = bool(reply) and not STOCK.search(reply) and not TEACHER.search(reply)
        if expect.get('meant'):
            c['checks_misheard_word'] = expect['meant'] in reply.casefold()
        for act in acts:
            if act in DUE_CHECK:
                c[f'answers_{act}'] = bool(DUE_CHECK[act].search(reply))
            elif act == 'self_intro':
                own = _name(line)
                c['returns_name'] = bool((own and own in reply) or any(re.search(rf"\bI'?m {re.escape(n)}\b|\bI am {re.escape(n)}\b", reply) for n in ai_names))
            elif act == 'personal':
                c['picks_up_what_they_shared'] = bool(_content(line) & _content(reply)) or bool(REACTION.match(reply))
        if reading not in {'unfinished', 'garbled'} and reply:
            words = len(reply.split())
            result['received_first'] = bool(REACTION.match(reply)) or bool(_content(line) & _content(' '.join(reply.split()[:6])))
            result['closed_down'] = words <= 4 and '?' not in reply and not reply.rstrip('.!').casefold().endswith(('?',))
            result['asks'] = _asks(reply)
            result['words'] = words
        result['teacher_talk'] = bool(TEACHER.search(reply))
        result['stock'] = bool(STOCK.search(reply)) and reading != 'garbled'
        earlier = ' '.join(learner_lines[:max(0, learner_index - 2)])
        result['callback'] = bool(earlier and (_content(earlier) - _content(line)) & _content(reply))
        turns.append(result)
        checks += list(c.values())

    spoken = [t for t in turns if 'words' in t]
    total = {
        'dues_met': f"{sum(checks)}/{len(checks)}",
        'dues_rate': round(sum(checks) / len(checks), 2) if checks else 1.0,
        'received_first_rate': round(sum(t['received_first'] for t in spoken) / len(spoken), 2) if spoken else 0,
        'closed_down_replies': sum(t['closed_down'] for t in spoken),
        'question_rate': round(sum(t['asks'] for t in spoken) / len(spoken), 2) if spoken else 0,
        'length_spread_words': round(statistics.pstdev([t['words'] for t in spoken]), 1) if len(spoken) > 1 else 0,
        'mean_words': round(statistics.mean([t['words'] for t in spoken]), 1) if spoken else 0,
        'teacher_talk': sum(t['teacher_talk'] for t in turns),
        'stock_lines': sum(t['stock'] for t in turns),
        'callbacks': sum(t['callback'] for t in turns),
    }
    # 0-100. Weights follow what most changes whether talk feels like talk: answering what is owed first.
    parts = {
        'dues': 40 * total['dues_rate'],
        'receipts': 15 * total['received_first_rate'],
        'keeps_going': 15 * max(0, 1 - total['closed_down_replies'] / max(1, len(spoken))),
        'not_an_interview': 10 * (1 if total['question_rate'] <= .4 else max(0, 1 - (total['question_rate'] - .4) / .4)),
        'no_stock_or_teaching': 10 * (1 if not (total['teacher_talk'] or total['stock_lines']) else 0),
        'varied_length': 10 * min(1, total['length_spread_words'] / 4),
    }
    total['score'] = round(sum(parts.values()))
    total['score_parts'] = {k: round(v, 1) for k, v in parts.items()}
    return turns, total


JUDGE = ("You are rating whether a short spoken conversation between a learner and a role-play character sounds like two real people talking. "
         "The learner is a beginner practising English: their lines are often short or broken, and that is expected. "
         "Judge only the lines marked CHARACTER, and quote only a CHARACTER line. Return JSON only: {\"human_like\": 1-5, \"responsive\": 1-5, \"keeps_it_going\": 1-5, \"natural_wording\": 1-5, "
         "\"least_human_line\": \"exact quote\", \"why\": \"one sentence\"}. 5 means indistinguishable from a real person in that role.")


def judge(brain, transcript):
    # Earlier runs quoted the learner's own lines as "least human". Mark them so they cannot be rated.
    text = '\n'.join(f"LEARNER (do not rate): {t['text']}" if t['role'] == 'learner' else f"CHARACTER {t['speaker']}: {t['text']}" for t in transcript)
    response = brain._create(model=brain.model_name, messages=[{'role': 'system', 'content': JUDGE}, {'role': 'user', 'content': text}],
                             temperature=0, max_tokens=220, extra_body=brain._hidden_reasoning(brain.model_name))
    raw = response.choices[0].message.content or ''
    found = re.search(r'\{.*\}', raw, re.S)
    try:
        verdict = json.loads(found.group(0)) if found else {'error': raw[:200]}
    except ValueError:
        return {'error': raw[:200]}
    quote = _normal(verdict.get('least_human_line', ''))
    character = [_normal(t['text']) for t in transcript if t['role'] == 'ai']
    # A verdict that quotes the learner, or nothing that was said, is not a judgement of the character.
    verdict['quote_is_from_character'] = bool(quote) and any(quote in line for line in character)
    return verdict


def _normal(text):
    return ' '.join(re.findall(r"[\w']+", (text or '').casefold()))


def _judge_cell(runs):
    usable = [r['judge']['human_like'] for r in runs if (r.get('judge') or {}).get('quote_is_from_character') and isinstance(r['judge'].get('human_like'), (int, float))]
    asked = sum(1 for r in runs if r.get('judge'))
    if not asked:
        return '–'
    return f"{statistics.mean(usable):.1f} ({len(usable)}/{asked} usable)" if usable else f'0/{asked} usable'


def report(results):
    runs = max(len(item['runs']) for item in results.values())
    lines = [f'# Human-likeness run, {date.today().isoformat()}', '',
             f'Structural score from conversation research (0-100), {runs} run(s) per script; the score column shows the mean and the range. '
             'The model judge is uncalibrated, and a verdict counts as usable only when the line it quotes is the character\'s. '
             'Neither replaces people listening.', '',
             '| Script | Score (range) | Dues met | Receipts first | Closed-down replies | Question rate | Mean words (spread) | Stock / teacher | Callbacks | Judge human-like |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for name, item in results.items():
        totals = [r['total'] for r in item['runs']]
        scores = [t['score'] for t in totals]
        met = sum(int(t['dues_met'].split('/')[0]) for t in totals)
        owed = sum(int(t['dues_met'].split('/')[1]) for t in totals)
        mean = lambda key: statistics.mean(t[key] for t in totals)
        lines.append(f"| {name} | **{statistics.mean(scores):.0f}** ({min(scores)}-{max(scores)}) | {met}/{owed} | {mean('received_first_rate'):.0%} | "
                     f"{sum(t['closed_down_replies'] for t in totals)} | {mean('question_rate'):.0%} | {mean('mean_words'):.1f} ({mean('length_spread_words'):.1f}) | "
                     f"{sum(t['stock_lines'] for t in totals)} / {sum(t['teacher_talk'] for t in totals)} | {sum(t['callbacks'] for t in totals)} | {_judge_cell(item['runs'])} |")
    for name, item in results.items():
        for number, run in enumerate(item['runs'], 1):
            prepared = f", {run['prepared_lines']} prepared line(s) after a rate limit" if run.get('prepared_lines') else ''
            lines += ['', f"## {name}, run {number} (score {run['total']['score']}{prepared})", '']
            for turn in run['turns']:
                failed = [k for k, v in turn['checks'].items() if not v]
                flags = failed + (['closed down'] if turn.get('closed_down') else []) + (['stock'] if turn['stock'] else []) + (['teacher talk'] if turn['teacher_talk'] else [])
                mark = '✗ ' + ', '.join(flags) if flags else '✓'
                lines.append(f"- **You:** {turn['learner']}  \n  **{item['speaker']}:** {turn['reply']}  \n  {mark}")
            if run.get('judge'):
                j = run['judge']
                usable = '' if j.get('quote_is_from_character') else ' (not usable: the quote is not a character line)'
                lines += ['', f"Judge{usable}: human-like {j.get('human_like')}, responsive {j.get('responsive')}, keeps it going {j.get('keeps_it_going')}, "
                              f"natural wording {j.get('natural_wording')}. Least human line: \"{j.get('least_human_line', '')}\". {j.get('why', '')}"]
    return '\n'.join(lines) + '\n'


async def main(names, delay, use_judge, output, runs=1):
    from config import Config
    from core.training_service import TrainingService
    from integrations.conversation import ConversationAdapter
    from modules.llm_brain import LLMBrain
    from scripts.conversation_eval.run import run_case
    brain = LLMBrain(Config.LLM_API_KEY, Config.LLM_MODEL_NAME, Config.LLM_BASE_URL, None, None, Config.LLM_BACKUP_MODELS)
    provider = ConversationAdapter(brain)
    results = {}
    for name in names:
        activity, script = SCRIPTS[name]
        personas.GENERIC[f'humanlike_{name}'] = [line for line, _ in script]
        results[name] = {'activity': activity, 'runs': []}
        for number in range(1, runs + 1):
            print(f'== {name} ({activity}) run {number}/{runs}', flush=True)
            with tempfile.TemporaryDirectory() as folder:
                training = TrainingService(Path(folder) / 'humanlike.db')
                transcript, _, sid = await run_case(provider, activity, f'humanlike_{name}', delay, training=training,
                                                    on_turn=lambda line, replies: print('  You:', line, '\n ', ' | '.join(f"{r['speaker']}: {r['text']}" for r in replies), flush=True))
                definition, _ = training.context.runtime.read(sid)
            ai_names = [p['name'] for p in definition['participants'] if p['kind'] == 'ai']
            turns, total = score(transcript, script, ai_names)
            # Prepared lines mean the model was rate-limited: that run measures the fallback, not the model.
            run = {'transcript': transcript, 'turns': turns, 'total': total, 'prepared_lines': sum(t.get('mode') == 'scripted' for t in transcript)}
            results[name]['speaker'] = ai_names[0]
            if use_judge:
                await asyncio.sleep(delay)
                try:
                    run['judge'] = judge(brain, transcript)
                except Exception as exc:  # A quota pause must not throw away the runs already done.
                    run['judge'] = {'error': type(exc).__name__}
            results[name]['runs'].append(run)
            save(results, output)
            print(f"  score {total['score']} | dues {total['dues_met']} | judge {run.get('judge', {}).get('human_like', '-')} | prepared lines {run['prepared_lines']}", flush=True)
            await asyncio.sleep(delay)
    print(f'Wrote {output.with_suffix(".md")}', flush=True)


def save(results, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix('.json').write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
    output.with_suffix('.md').write_text(report(results), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--scripts', default=','.join(SCRIPTS))
    parser.add_argument('--delay', type=float, default=20)
    parser.add_argument('--judge', action='store_true', help='Also ask the model for an uncalibrated 1-5 rating.')
    parser.add_argument('--runs', type=int, default=1, help='Runs per script. The model varies between runs, so use 2 or more to compare versions.')
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp' / 'eval' / f'humanlike-{date.today().isoformat()}')
    args = parser.parse_args()
    asyncio.run(main(args.scripts.split(','), args.delay, args.judge, args.output, args.runs))
