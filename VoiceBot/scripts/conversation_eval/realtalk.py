"""How close a character's turns are to real conversation, with recorded phone calls as the yardstick.

    python -m scripts.conversation_eval.realtalk --corpus tmp/corpora/swda/swda.zip \
        --sets now=tmp/eval/bench-now.json before=tmp/eval/bench-before.json --output tmp/eval/realtalk

The yardstick is the Switchboard Dialog Act Corpus (Jurafsky, Shriberg & Biasca 1997; 1,155 transcribed
telephone conversations between strangers, every utterance hand-labelled with what it does). The same
simple rules measure both the real calls and Hikari's character lines, so the two are compared like for
like, and Switchboard's own hand labels show how far those rules can be trusted.

No model is called. Real calls are chats between equals on an assigned topic, and a Hikari character is
playing a role with a learner, so a measure outside the real range is a question to look at, not a failure.
"""
import argparse
import csv
import io
import json
import re
import statistics
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# --- Cleaning Switchboard transcription markup ------------------------------------------------
_NONSPEECH = re.compile(r'<+[^<>]*>+')
# {F uh, } fillers and {E I mean} editing terms are not words said to the partner. Switchboard also files
# "oh" as a filler, but "oh" marks news being taken in (Heritage 1984), so it stays.
_FILLER = re.compile(r'\{(?:E [^{}]*|F (?![Oo]h\b)[^{}]*)\}')
_OH = re.compile(r'\{F ([Oo]h\b[^{}]*)\}')
_MARKER = re.compile(r'\{[DCAK] ([^{}]*)\}')       # {D Well, } {C and } keep their words
_REPAIR = re.compile(r'\[([^\[\]+]*)\+([^\[\]]*)\]')  # [ I, + I ] keeps only the repaired words


def clean(text):
    """Return the words a listener would take in from one Switchboard utterance."""
    text = _NONSPEECH.sub(' ', text)
    for _ in range(4):
        text = _FILLER.sub(' ', text)
        text = _OH.sub(r'\1', text)
        text = _MARKER.sub(r'\1', text)
    for _ in range(6):
        text, count = _REPAIR.subn(r'\2', text)
        if not count:
            break
    text = re.sub(r'\(\(|\)\)|[\[\]+#{}/]|--|\B-(?=\s|$)', ' ', text)
    text = re.sub(r'\b\w+-(?=[\s,.?!]|$)', ' ', text)   # words cut off mid-way ("s-")
    text = re.sub(r'\s+([,.?!])', r'\1', text)
    text = re.sub(r'([,.?!])(?:\s*[,.])+', r'\1', text)
    return re.sub(r'\s+', ' ', text).strip(' ,')


def swda_conversations(path):
    """Yield conversations as lists of turns: {'speaker', 'text', 'tags'}. A turn runs until the other caller speaks."""
    with zipfile.ZipFile(path) as archive:
        for name in sorted(n for n in archive.namelist() if n.endswith('.utt.csv') and not n.startswith('__MACOSX')):
            turns = []
            with archive.open(name) as raw:
                for row in csv.DictReader(io.TextIOWrapper(raw, encoding='utf-8')):
                    words = clean(row['text'])
                    if not re.search(r'[A-Za-z]', words):
                        continue
                    if turns and turns[-1]['speaker'] == row['caller']:
                        turns[-1]['text'] += ' ' + words
                        turns[-1]['tags'].append(row['act_tag'])
                    else:
                        turns.append({'speaker': row['caller'], 'text': words, 'tags': [row['act_tag']]})
            yield name, turns


# --- One set of rules for both corpora -------------------------------------------------------
WORD = re.compile(r"[a-z]+(?:['-][a-z]+)*")
LISTENING = {'uh-huh', 'um-hum', 'mm-hm', 'mhm', 'mm', 'hm', 'hmm', 'huh', 'yeah', 'yes', 'yep', 'right', 'okay', 'ok', 'oh',
             'really', 'wow', 'sure', 'i', 'see', 'true', "that's", 'exactly', 'gosh', 'go', 'on', 'uh', 'ah', 'so', 'no', 'well',
             'alright', 'yup', 'absolutely', 'definitely', 'nice', 'cool', 'is', 'it', 'that', 'right', 'good', 'great', 'sorry'}
REACTION = {'oh', 'ah', 'aw', 'wow', 'yeah', 'yes', 'right', 'okay', 'ok', 'well', 'hm', 'hmm', 'mm', 'uh-huh', 'um-hum', 'mm-hm',
            'really', 'sure', 'gosh', 'no', 'nice', 'great', 'exactly', 'true', 'ooh', 'huh', 'alright', 'yep', 'ha', 'haha', 'ah'}
OPINION = re.compile(
    r"\b(?:i (?:really |kind of |sort of |just )?(?:think|guess|feel|believe|suppose|love|like|hate|prefer|enjoy|wish|reckon)\b"
    r"|i'd (?:say|rather|get|go|recommend)|i recommend|in my opinion|if you ask me|to me\b"
    r"|(?:it's|it is|that's|that is|they're|they are|it was|that was|he's|she's) (?:really |so |pretty |very |kind of |a bit |too |just )?"
    r"(?:good|nice|great|hard|tough|lovely|bad|terrible|awful|fun|interesting|true|amazing|boring|crazy|funny|ridiculous|important|easy|difficult|expensive|cheap|tasty|quiet|noisy|best|worst|wonderful|beautiful|strange|weird|sad|scary|silly|fine)"
    r"|(?:the )?(?:best|worst) (?:thing|part|way)|is (?:really |so )?(?:good|nice|great|lovely))", re.I)
SELF = re.compile(r"\b(?:i|i'm|i've|i'd|i'll|my|me|mine|myself)\b", re.I)
STOP = set('''about above after again against also although always another anything around because been before being below
between both cannot could does doing down during each even ever every from further have having here into just know like
make many might more most much must need never only other over really same should since some something still such than
that their them then there these they thing things think this those though through very want well were what when where
which while will with would your yeah okay right going gonna kind sort mean said says lot little pretty good well'''.split())


def words(text):
    return WORD.findall(text.lower().replace('’', "'"))


def content(text):
    return {w[:5] for w in words(text) if len(w) >= 4 and w not in STOP}


def features(text, partner_before=''):
    """Booleans and counts for one turn. Identical rules for real calls and Hikari."""
    ws = words(text)
    listening = 0 < len(ws) <= 4 and all(w in LISTENING for w in ws) and not OPINION.search(text)
    return {
        'words': len(ws),
        'short': len(ws) <= 3,
        'long': len(ws) >= 25,
        'question': '?' in text,
        'listening_only': listening,
        'opens_with_reaction': bool(ws) and not listening and (ws[0] in REACTION or ' '.join(ws[:2]) in {'i see', 'oh no', 'oh wow'}),
        'opinion': bool(OPINION.search(text)),
        'self_disclosure': bool(SELF.search(re.sub(r'[^.?!]*\?', ' ', text))),
        'picks_up_their_words': bool(content(text) & content(partner_before)) if partner_before else None,
    }


MEASURES = [
    # key, label, how it is summarised for one speaker in one conversation
    ('words', 'Words per turn (median)', 'median'),
    ('short', 'Short turns, 1 to 3 words', 'rate'),
    ('long', 'Long turns, 25+ words', 'rate'),
    ('question', 'Turns that ask a question', 'rate'),
    ('listening_only', 'Turns that only show listening ("uh-huh", "oh really?")', 'rate'),
    ('opens_with_reaction', 'Fuller turns that open with a reaction ("oh", "yeah", "well")', 'rate'),
    ('opinion', 'Turns with an opinion or feeling (weak rule, see below)', 'rate'),
    ('self_disclosure', 'Turns saying something about themselves', 'rate'),
    ('picks_up_their_words', "Turns that reuse a word from the other person's last turn", 'rate'),
]


def summarise_speaker(rows):
    out = {}
    for key, _, kind in MEASURES:
        values = [r[key] for r in rows if r[key] is not None]
        if not values:
            out[key] = None
        elif kind == 'median':
            out[key] = statistics.median(values)
        else:
            out[key] = sum(values) / len(values)
    return out


def speaker_profiles(turns, min_turns=10):
    """One profile per speaker who took enough turns in this conversation."""
    rows = {}
    for i, turn in enumerate(turns):
        partner = next((t['text'] for t in reversed(turns[:i]) if t['speaker'] != turn['speaker']), '')
        rows.setdefault(turn['speaker'], []).append(features(turn['text'], partner))
    return [summarise_speaker(r) for r in rows.values() if len(r) >= min_turns]


# --- Checking the rules against Switchboard's hand labels -----------------------------------
LABEL_RULES = {
    'question': (lambda tags: any(t.split('^')[0].rstrip('(') in {'qy', 'qw', 'qo', 'qr', 'qrr', 'qh', 'bh', '^g', 'qw^d', 'qy^d', '^d', 'br'} or t.startswith('q') for t in tags), 'question'),
    'listening_only': (lambda tags: all(t.split('^')[0] in {'b', 'bk', 'ba', 'bh', 'aa', 'b^m', 'x', '%'} for t in tags) and any(t.split('^')[0] in {'b', 'bk', 'ba', 'bh'} for t in tags), 'listening_only'),
    'opinion': (lambda tags: any(t.startswith('sv') for t in tags), 'opinion'),
}


def check_rules(conversations):
    """Precision and recall of each rule against Switchboard's own labels, over every turn."""
    counts = {k: {'tp': 0, 'fp': 0, 'fn': 0} for k in LABEL_RULES}
    for turns in conversations:
        for turn in turns:
            found = features(turn['text'])
            for key, (labelled, feature) in LABEL_RULES.items():
                truth, guess = labelled(turn['tags']), found[feature]
                counts[key]['tp'] += truth and guess
                counts[key]['fp'] += guess and not truth
                counts[key]['fn'] += truth and not guess
    return {k: {'precision': c['tp'] / max(1, c['tp'] + c['fp']), 'recall': c['tp'] / max(1, c['tp'] + c['fn'])} for k, c in counts.items()}


# --- Hikari transcripts ----------------------------------------------------------------------
def hikari_runs(path):
    """Yield (script, transcript) from a saved human-likeness or benchmark file, old or new layout."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    for name, entry in data.items():
        for run in entry.get('runs') or ([entry] if 'transcript' in entry else []):
            yield name, run['transcript']


def character_turns(transcript):
    """Character turns after the opening line, each with the learner turn it answered."""
    turns, partner = [], ''
    for turn in transcript:
        if turn['role'] == 'learner':
            partner = turn['text']
        elif partner:
            turns.append(features(turn['text'], partner))
    return turns


def percentile(values, p):
    values = sorted(values)
    k = (len(values) - 1) * p
    low, high = int(k), min(int(k) + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (k - low)


def compare(conversations, sets):
    profiles = [p for turns in conversations for p in speaker_profiles(turns)]
    real = {}
    for key, _, _ in MEASURES:
        values = [p[key] for p in profiles if p[key] is not None]
        real[key] = {'p10': percentile(values, .1), 'p25': percentile(values, .25), 'median': percentile(values, .5),
                     'p75': percentile(values, .75), 'p90': percentile(values, .9), 'values': values}
    hikari = {}
    for label, paths in sets.items():
        rows = [row for path in paths for _, transcript in hikari_runs(path) for row in character_turns(transcript)]
        hikari[label] = {'turns': len(rows), **summarise_speaker(rows)} if rows else {'turns': 0}
    return len(profiles), real, hikari


def place(value, spread):
    """Where a value sits among real speakers: the share of real speakers below it."""
    if value is None:
        return None
    values = spread['values']
    return sum(v < value for v in values) / len(values) + .5 * sum(v == value for v in values) / len(values)


def verdict(share):
    if share is None:
        return '-'
    if .25 <= share <= .75:
        return 'typical'
    if .10 <= share <= .90:
        return 'unusual'
    return 'rare'


def fmt(key, value):
    if value is None:
        return '-'
    return f'{value:.0f}' if key == 'words' else f'{100 * value:.0f}%'


def report(n_conversations, n_profiles, real, hikari, rules):
    labels = list(hikari)
    lines = [
        '# Real-talk statistics: Hikari characters against recorded phone calls', '',
        f'Yardstick: Switchboard Dialog Act Corpus, {n_conversations} real telephone conversations, {n_profiles} speakers with 10 or more turns. '
        'Each measure is worked out per speaker per conversation; "middle half" is where the middle 50% of real speakers fall.', '',
        'Placement says where Hikari sits among real speakers: **typical** = inside the middle half, **unusual** = in the outer 30% '
        '(10th to 25th or 75th to 90th percentile), **rare** = beyond the 10th or 90th percentile.', '',
        '| Measure | Real calls: middle half (median) | ' + ' | '.join(f'{l} ({hikari[l]["turns"]} turns)' for l in labels) + ' |',
        '|---|---|' + '---|' * len(labels),
    ]
    for key, label, _ in MEASURES:
        r = real[key]
        cells = []
        for l in labels:
            value = hikari[l].get(key)
            cells.append(f'{fmt(key, value)} ({verdict(place(value, r))})' if hikari[l]['turns'] else '-')
        lines.append(f"| {label} | {fmt(key, r['p25'])} to {fmt(key, r['p75'])} ({fmt(key, r['median'])}) | " + ' | '.join(cells) + ' |')
    lines += ['', '## How far the rules can be trusted', '',
              "Checked against Switchboard's hand labels on every turn. Precision: when the rule fires, how often the label agrees. "
              'Recall: of the labelled turns, how many the rule finds.', '',
              '| Rule | Precision | Recall | Switchboard label used |', '|---|---|---|---|']
    names = {'question': 'any question tag (qy, qw, qo, qr, bh...)', 'listening_only': 'turn made only of backchannels (b, bk, ba, bh)',
             'opinion': 'statement-opinion (sv)'}
    for key, value in rules.items():
        lines.append(f"| {key.replace('_', ' ')} | {100 * value['precision']:.0f}% | {100 * value['recall']:.0f}% | {names[key]} |")
    lines += ['', 'The opinion rule misses most opinions and is wrong about half the time it fires, so treat that row as a rough hint only.']
    lines += ['', '## Reading this fairly', '',
              '- Real calls are two strangers chatting on an assigned topic. A Hikari character is playing a role with an English learner, '
              'so it is expected to ask somewhat more and listen-only somewhat less. Look hardest at measures that are **rare**.',
              '- The other rules (length, reactions, reusing their words, saying something about yourself) have no hand label to check against; '
              'they are plain word rules, applied identically to both sides.',
              '- Spoken fillers ("uh", "um") are removed from the real calls, because Hikari is not meant to produce them.']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--corpus', type=Path, default=ROOT / 'tmp' / 'corpora' / 'swda' / 'swda.zip')
    parser.add_argument('--sets', nargs='+', required=True, help='label=file.json[,file2.json] for each version to place')
    parser.add_argument('--output', type=Path, default=ROOT / 'tmp' / 'eval' / 'realtalk')
    args = parser.parse_args()
    sets = {}
    for item in args.sets:
        label, files = item.split('=', 1)
        sets[label] = files.split(',')
    conversations = [turns for _, turns in swda_conversations(args.corpus)]
    n_profiles, real, hikari = compare(conversations, sets)
    rules = check_rules(conversations)
    text = report(len(conversations), n_profiles, real, hikari, rules)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix('.md').write_text(text, encoding='utf-8')
    slim = {k: {kk: vv for kk, vv in v.items() if kk != 'values'} for k, v in real.items()}
    args.output.with_suffix('.json').write_text(json.dumps({'real': slim, 'hikari': hikari, 'rules': rules}, indent=2), encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
