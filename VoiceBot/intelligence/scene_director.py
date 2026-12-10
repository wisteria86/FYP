"""Run the scene in code: read the turn, track the stage, choose one move.

The model performs the chosen line. Provisional objective signals only steer the
scene; they never award credit. Credit comes from the evidence review alone.
"""
import re
from difflib import SequenceMatcher

from intelligence.conversation_direction import addressed_people, numeric_text
from intelligence.negotiation_strategy import apply as apply_negotiation, decide as decide_negotiation, new_state as new_negotiation

CONFUSED_TASK = re.compile(
    r"\b(what (?:are|am) i (?:supposed|meant|expected) to|what (?:do|should) i (?:say|do|tell)|what(?:'s| is) (?:even )?(?:happening|going on)|"
    r"what (?:are|is) (?:we|this) (?:even )?(?:doing|about)|i(?:'m| am) (?:confused|lost)|i (?:do not|don't) know what|no idea what|"
    r"what(?:'s| is) my (?:job|role|task)|who am i|what are you (?:even )?talking about|i (?:still |really |just )?(?:do not|don't|didn't|did not) (?:really |quite )?(?:understand|get it|follow)(?: this| what)?)\b", re.I)
CONFUSED_LINE = re.compile(
    r"\b(what do you mean|what does .{1,30} mean|say (?:that|it) again|could you repeat|can you repeat|please repeat|repeat (?:that|please)|"
    r"pardon|didn't (?:catch|hear)|did not (?:catch|hear)|slow(?:er)? down|too fast|in (?:simple|simpler|easy|easier) (?:words|english)|could you explain|can you explain)\b", re.I)
# "Okay, now what?" is a learner asking what happens next. It is short and ends in "what",
# so without this it would be mistaken for a cut-off fragment and get "Sorry, I missed that".
NEXT_STEP = re.compile(
    r"^\s*(?:(?:okay|ok|alright|all right|right|so|and|well|but|um+|uh+|hmm+|oh)[,.!\s]+)*"
    r"(?:(?:now|then) what(?: now| next)?|what (?:now|next)|what happens (?:now|next)|what do (?:i|we) do (?:now|next)|wait[,.!\s]+what)"
    r"(?:\s+(?:(?:do|should|must) (?:i|we) (?:need to |have to )?do|are we doing|happens))?"
    r"(?:[,\s]+[A-Z][a-z]+)?[\s?!.]*$", re.I)
SELF_CORRECTION = re.compile(r"^\W*(?:(?:no|nah|sorry|oh|um+|uh+|wait)\W+)*(?:i meant|i mean|i said|what i meant|i was saying|not \w+,? i (?:said|meant))\b(?! to\b)", re.I)
IDENTITY = re.compile(r"\b(who (?:are|r) you|what(?:'s| is) your (?:name|role|job)|introduce yourself)\b", re.I)
ACK = re.compile(r"^(?:okay|ok|yes|yeah|yep|right|sure|uh huh|mm+|go on|i see|fine|no|nope|thanks|thank you)[.!, ]*$", re.I)
QUESTION = re.compile(r"\?\s*$|^\s*(?:what|why|how|when|where|who|which|can you|could you|would you|do you|did you|are you|is (?:it|there|that)|will you|tell me)\b", re.I)
COLLECTIVE = re.compile(r"\b(everyone|both of you|each of you|you two|all of you)\b", re.I)
_FRAGMENT_END = {'the', 'a', 'an', 'and', 'but', 'or', 'so', 'to', 'of', 'in', 'on', 'for', 'with', 'are', 'is', 'am', 'i', 'my', 'your', 'if', 'because', 'that', 'what', 'even'}
# Words people trail off on while they think: "Okay, so…", "I would like…", "Um…".
_HOLD_END = _FRAGMENT_END | {'um', 'umm', 'uh', 'uhh', 'er', 'erm', 'hmm', 'like', 'then', 'when', 'which', 'maybe', 'just', 'about'}
# Real open-class repair is short. Used only when speech recognition itself was unreliable.
STOCK = ('Sorry?', "Sorry, you broke up. What was that?", "Hm? Say that again?", "Sorry, I didn't get that.")
# What a listener says when someone stops mid-thought: hand the floor straight back.
CONTINUERS = ('Mm-hm?', 'Yeah? Go on.', 'Mm, go on.', 'Take your time.', 'Go on.')
_ECHO = {'so', 'because', 'and', 'but', 'then', 'if', 'when', 'like', 'maybe'}
# Whole sentences that only fill space. A real person would just get on with it.
STOCK_FILLER = re.compile(
    r"^(?:(?:that's a |that is a |what a )?(?:great|good|fair) (?:question|point)|thank(?:s| you) (?:so much )?for (?:sharing|explaining|telling me|asking|your question)\b[^.!?]*|"
    r"i (?:really |truly )?appreciate (?:your|you) (?:patience|time|question|input|feedback|understanding|sharing|explaining|asking)\b[^.!?]*|"
    r"i (?:completely |totally )?understand your concerns?)[.!]?$", re.I)

MOVES = {
    # People answer and then add something: a detail, a feeling, a reason, or the question back.
    # A bare "Yes, I live alone." ends the conversation; "Yes, just me. It's a bit quiet, honestly. You?" keeps it alive.
    'answer': ('Answer what they just asked, directly, in your first sentence, using only what you know. Then add one small thing of your own '
               '(a detail, a feeling or a reason), or turn the question back to them, so the talk can carry on. If their question gets at why '
               'something matters to you, tell them your real reason now. Never dodge with a question instead of answering. If you do not know, say so plainly.', 45),
    'respond': ('Respond naturally to what they just said, from your own point of view. Move the conversation forward.', 32),
    'probe': ('Ask one specific follow-up question about what they just said. Refer to their actual words.', 25),
    'push_back': ('Push back on what they said, with a specific reason from what you know. Stay fair and in character.', 35),
    'reveal_fact': ('React to what they said, then naturally bring in this fact, in your own words: {fact}', 42),
    'advance_beat': ('React to what they said in a few words, then finish by moving things on. {steer}', 38),
    'create_opportunity': ('React to what they said in a few words, then say something with this meaning: {steer}', 30),
    'rephrase_simple': ('They did not understand your last point. Say the same thing again in simpler, shorter words. Add nothing new.', 22),
    'redirect': ("That is not really what you're here for, but answer it like a person would, warmly and in a few words, then bring things back to this: {steer}", 28),
    'wind_down': ('Accept what they just said, in one short warm sentence. Do not ask anything. Do not push back.', 18),
    'orient': ("They are unsure what to say or what is going on. Stay completely in character: never explain the exercise or tell them how to phrase things. "
               "Reassure them briefly, the way a real person would, say what happens next from your side, and make it easy to answer with one simple, concrete question or remark that moves towards this: {hint}", 30),
    'reoffer': ("Things have gone quiet on the main point. In your own words, as yourself, give them an easy way back into it: "
                "a simple offer, suggestion or remark that moves towards this, without repeating what you already said: {goal}", 25),
    'take_in': ('Take in what they just said and react to it properly, and thank them if they helped you. '
                'Do not start saying goodbye or that you have to leave yet.', 25),
    'introduce': ("They asked who you are. Tell them your name and how you're involved here, casually, the way you'd introduce yourself in person. Then carry on naturally.", 28),
    'bargain': ('{bargain}', 40),
}
# Moves that already say exactly what to do with the learner's turn.
_SOCIAL = {'greeting', 'self_intro', 'thanks', 'complain'}
_NO_DUE = {'bargain', 'rephrase_simple', 'clarify', 'continue', 'orient', 'introduce'}
OFFLINE_PATIENCE = ('Take your time.', 'No rush at all.', 'Mm, okay.')
# A stage that never shows its goal still ends after this many times its stall length.
STALL_CEILING = 4
LEVEL_WORD_CAP = {'beginner': 22, 'intermediate': 45, 'advanced': 70}


def new_scene(definition):
    scene = {'beat': 0, 'beat_turns': 0, 'idle': 0, 'reoffered': [], 'signals': [], 'revealed': [], 'used_lines': [], 'confusion': 0,
             'finished': False, 'moves': [], 'second_done': [], 'read': None, 'reopened': []}
    if definition.get('negotiation'):
        scene['negotiation'] = new_negotiation(definition['negotiation'])
    return scene


def read_local(text, unreliable=False):
    """Classify only what is safe to recognise without a model."""
    stripped = text.strip()
    words = re.findall(r"[\w']+", stripped.lower())
    if unreliable or not words:
        return {'act': 'garbled'}
    if IDENTITY.search(stripped):
        return {'act': 'identity'}
    if CONFUSED_LINE.search(stripped):
        return {'act': 'confused_line'}
    if CONFUSED_TASK.search(stripped) or NEXT_STEP.match(stripped):
        return {'act': 'confused_task'}
    if ACK.match(stripped):
        return {'act': 'ack'}
    if len(words) >= 2 and len(set(words)) == 1:
        return {'act': 'garbled'}
    if len(words) <= 8 and words[-1] in _HOLD_END and not stripped.endswith('?'):
        # The words were heard fine; the person just has not finished. "Sorry, I missed that" would be untrue.
        return {'act': 'unfinished', 'tail': words[-1]}
    return {'act': 'question' if QUESTION.search(stripped) else 'substantive'}


# What the learner just did, in the terms people use to decide what they owe back.
# Several can be true at once ("Thanks. My name is Abdul.").
_ACTS = (
    ('greeting', re.compile(r"^\W*(?:hi|hello|hey|good (?:morning|afternoon|evening)|nice to meet you)\b", re.I)),
    ('self_intro', re.compile(r"\b(?:my name(?:'s| is)|i'm called|call me|this is \w+ (?:speaking|here))\b", re.I)),
    ('thanks', re.compile(r"\b(?:thanks|thank you|cheers)\b", re.I)),
    ('refuse', re.compile(r"\b(?:no,? thanks|no,? thank you|i (?:will not|won't|don't|do not|can't|cannot) (?:want|need|order|have|take|buy|do|accept|agree)|"
                          r"not (?:interested|hungry|now|today|really)|i'd rather not|i would rather not|i don't think so|nothing for me|i'll pass|no way)\b", re.I)),
    ('complain', re.compile(r"\b(?:too (?:expensive|slow|much|long|late)|not (?:good enough|fair|happy|okay)|"
                            r"ridiculous|annoying|frustrat\w*|disappoint\w*|unacceptable|that's bad|so bad)\b", re.I)),
    ('personal', re.compile(r"\b(?:i(?:'m| am) (?:from|a |an |new|just|really|so|very|tired|happy|sad|busy|excited|worried|nervous)|i (?:just |really |also |recently |actually |usually )?(?:live|work|study|moved|have|had|like|love|hate|went|go|grew up|started|finished|got)|"
                            r"my (?:family|wife|husband|son|daughter|mother|father|mum|mom|dad|brother|sister|friend|job|work|boss|day|weekend|home|house|city|town))\b", re.I)),
)
_DUE = {
    'greeting': 'They greeted you. Greet them back first, warmly and briefly.',
    'self_intro': "They told you their name. Use it once, and give yours if you haven't yet.",
    'thanks': "They thanked you. Answer that naturally first ('No problem', 'You're welcome').",
    'refuse': "They just said no to something. Take it lightly and accept it first ('Oh, that's fine', 'No problem'). Do not ignore it or push the same thing again; offer something smaller or different instead, or turn to them as a person.",
    'complain': 'They sound unhappy about something. Show you get the feeling first, briefly and honestly, before anything else.',
    'personal': 'They told you something about themselves. React to that first (Oh nice! / Oh no. / Really?) and pick up one detail, or share something small of your own back.',
}


# "Is that all?" on its own is a complaint. At the start of a longer question it is only a lead-in.
_SHORT_COMPLAINT = re.compile(r"^\W*(?:(?:oh|so|but|what)\W+)?(?:is that all|that's it|only (?:that|this|two|one)(?: things?)?|again)\W*(?:\w+\W*){0,3}$", re.I)


def learner_acts(text):
    acts = [name for name, pattern in _ACTS if pattern.search(text)]
    if 'complain' not in acts and _SHORT_COMPLAINT.match(text.strip()):
        acts.insert(acts.index('personal') if 'personal' in acts else len(acts), 'complain')
    return acts


def _continuer(scene, tail):
    """A short, varied go-ahead. Echoing the last word ("So?") is what people often do."""
    last = scene.get('last_continuer')
    options = ([f'{tail.capitalize()}?'] if tail in _ECHO else []) + list(CONTINUERS)
    line = next(option for option in options if option != last)
    scene['last_continuer'] = line
    return line


def _remember(scene, text, acts):
    """Keep a few things the learner said about themselves, so the character can bring them back later."""
    if not ({'personal', 'self_intro'} & set(acts)):
        return
    words = text.split()
    note = ' '.join(words[:16]) + ('…' if len(words) > 16 else '')
    told = [item for item in scene.get('told', []) if item != note]
    scene['told'] = (told + [note])[-6:]


_COMMON = set('the a an and or but so to of in on at for with from by is are am was were be been it this that these those i you we they he she my your our their me us them do does did have has had can could would should will not no yes what why how when where who which there here if then than as about just really very please thanks thank okay ok '
              'think quite difficult situation problem thing things good bad want need know like feel say said tell make made get got see look going work working people time today now first next last want wants maybe sure right well also more most some any all one two try help better important'.split())
# In these lessons the learner brings their own material, so unfamiliar words are expected.
_OWN_MATERIAL = {'interview', 'panel', 'social'}


def is_off_topic(definition, text, recent):
    """True only when a full sentence shares no meaningful word with the scene."""
    if definition.get('archetype') in _OWN_MATERIAL or re.search(r'\d|hundred|thousand', text, re.I):
        return False
    if SELF_CORRECTION.search(text):
        # "No, I meant paneer" fixes the learner's own last turn: it continues the talk, it does not leave it.
        return False
    if any(re.search(pattern, _signal_text(text), re.I) for beat in definition['beats'] for pattern in beat['signals']):
        return False
    words = {w for w in re.findall(r"[a-z']+", text.casefold()) if w not in _COMMON and len(w) > 2}
    if len(re.findall(r'\w+', text)) < 3 or not words:
        return False
    known = ' '.join([definition['setting'], *[f['text'] for f in definition['ledger']], *(definition['brief'].get(k, '') for k in ('situation', 'task', 'you_are')),
                      *[o['description'] for o in definition['objectives']], *[b['goal'] for b in definition['beats']], *[line for b in definition['beats'] for line in b['opportunity']],
                      *[p['role'] for p in definition['participants']], *[p['name'] for p in definition['participants']], *[t for p in definition['participants'] for t in p.get('topics', [])], *recent])
    vocabulary = {w[:5] for w in re.findall(r"[a-z']+", known.casefold())}
    return not any(w[:5] in vocabulary for w in words)


def needs_router(read, text):
    """Only ambiguous, substantial turns justify spending tokens on a reading."""
    return read['act'] in {'substantive', 'question'} and len(text.split()) >= 4


def router_context(definition, scene, text, recent):
    beat = definition['beats'][scene['beat']]
    objectives = {o['id']: o for o in definition['objectives']}
    return {'setting': definition['setting'], 'current_goal': beat['goal'],
            'objectives': [{'id': oid, 'description': objectives[oid]['description']} for oid in beat['objectives'] if oid in objectives],
            'recent': recent[-3:], 'latest': text}


def merge_reading(local, reading, beat):
    if not isinstance(reading, dict):
        return local
    act = reading.get('act')
    merged = dict(local)
    if act in {'answer', 'question', 'proposal', 'off_topic', 'agreement', 'refusal', 'confused'}:
        merged['detail'] = act
        if act == 'off_topic':
            merged['act'] = 'off_topic'
        elif act == 'confused':
            merged['act'] = 'confused_task'
    signals = reading.get('objectives_shown')
    if isinstance(signals, list):
        merged['signals'] = [s for s in signals if s in beat['objectives']]
    return merged


def _next_line(scene, lines):
    for line in lines:
        if line not in scene['used_lines']:
            scene['used_lines'].append(line)
            return line
    return None


def _direction(person, move, purpose=None, words=None, line=None, **extra):
    template, default_words = MOVES.get(move, ('', 30))
    return {**person, '_move': move, '_purpose': purpose or template, '_max_words': words or default_words, '_line': line, **extra}


def _available_facts(definition, scene, person_id):
    order = {beat['id']: index for index, beat in enumerate(definition['beats'])}
    facts = []
    for fact in definition['ledger']:
        if fact['owner'] not in {'public', person_id}:
            continue
        start = fact.get('available_from')
        if start is None or order.get(start, 0) <= scene['beat']:
            facts.append(fact)
    return facts


def visible_facts(definition, scene, person_id):
    return [fact['text'] for fact in _available_facts(definition, scene, person_id)]


def _people(definition):
    return [p for p in definition['participants'] if p['kind'] == 'ai']


def _choose_speaker(definition, state, scene, text, history):
    people = _people(definition)
    by_id = {p['id']: p for p in people}
    addressed = state.get('addressed') or []
    explicit = [by_id[pid] for pid in addressed if pid in by_id]
    if not explicit:
        # The last sentence decides: "So Alex needs notice. Maya, what do you need?" is for Maya.
        lowered = text.casefold()
        told_to_start = [p for p in people if re.search(rf"\b{re.escape(p['name'].casefold())}\b[,\s]+(?:please\s+)?(?:go ahead|go first|you first|start|begin|first)\b", lowered)]
        told_to_wait = {p['id'] for p in people if re.search(rf"\b{re.escape(p['name'].casefold())}\b[,\s]+(?:please\s+)?(?:hold on|wait|you are next|you're next|next)\b", lowered)}
        if told_to_start:
            return told_to_start[:1], True
        sentences = [part for part in re.split(r'(?<=[.!?])\s+', lowered) if part.strip()]
        for sentence in reversed(sentences):
            # "Alex will redo the rota" talks about Alex. It does not ask Alex anything.
            explicit = [p for p in addressed_people(sentence, people) if p['id'] not in told_to_wait
                        and not re.search(rf"\b{re.escape(p['name'].casefold())}\s+(?:will|would|can|should|needs?|wants?|gets?|has|had|does|redoes|takes|owns|sends|may|might|must)\b", sentence)]
            if explicit:
                break
    if explicit:
        return explicit, True
    words = set(re.findall(r'\w+', text.casefold()))
    scored = sorted(people, key=lambda p: len(words & {t.casefold() for t in p.get('topics', [])}), reverse=True)
    if len(people) > 1 and len(words & {t.casefold() for t in scored[0].get('topics', [])}) > len(words & {t.casefold() for t in scored[1].get('topics', [])}):
        return [scored[0]], False
    question = state.get('responding_to') or {}
    if question.get('participant_id') in by_id:
        return [by_id[question['participant_id']]], False
    return [by_id[definition['beats'][scene['beat']]['driver']]], False


def _coach_due(scene):
    return scene['confusion'] >= 3


# What the learner may see of a character's reaction: a coarse mood only.
# Built from the character's own move, never from limits, floors or private facts.
REACTIONS = ('pleased', 'encouraging', 'curious', 'considering', 'doubtful', 'firm', 'puzzled', 'neutral')
_BARGAIN_REACTION = {'confirm_terms': 'pleased', 'accept': 'pleased', 'counter': 'considering', 'hold': 'doubtful',
                     'final_position': 'firm', 'impasse': 'firm', 'clarify': 'puzzled'}
_MOVE_REACTION = {'continue': 'curious', 'rephrase_simple': 'encouraging', 'orient': 'encouraging', 'push_back': 'doubtful', 'probe': 'curious',
                  'clarify': 'curious', 'create_opportunity': 'curious', 'redirect': 'puzzled', 'wind_down': 'pleased',
                  'advance_beat': 'pleased'}


def reaction_for(direction, read=None):
    """A public, coarse mood for one character's reply."""
    bargain = direction.get('_bargain')
    if bargain in _BARGAIN_REACTION:
        return _BARGAIN_REACTION[bargain]
    if read == 'off_topic':
        return 'puzzled'
    return _MOVE_REACTION.get(direction.get('_move'), 'neutral')


def direct(definition, state, reading, history):
    """Advance the scene for one learner turn and return who speaks and how."""
    scene = state['scene']
    beats = definition['beats']
    text = state.get('latest_input', '')
    act = reading.get('act', 'substantive')
    acts = learner_acts(text) if act in {'substantive', 'question', 'ack'} else []
    # Greeting, giving a name, thanking or complaining is part of any conversation, never "off the subject".
    if act in {'substantive', 'question'} and not (_SOCIAL & set(acts)) and is_off_topic(definition, text, [h.get('text', '') for h in history[-4:]]):
        act = 'off_topic'
    scene['read'] = act
    people = {p['id']: p for p in _people(definition)}
    beat = beats[scene['beat']]
    level = definition.get('level', 'intermediate')
    cap = LEVEL_WORD_CAP.get(level, 45)
    last_speaker = next((h['participant_id'] for h in reversed(history) if h.get('participant_id') in people), beat['driver'])
    _remember(scene, text, acts)

    def finish(directions):
        for index, item in enumerate(directions):
            item['_max_words'] = min(item.get('_max_words', 30), cap)
            _vary_questions(item, history)
            if index == 0 and item['_move'] == 'probe' and acts and set(acts) <= {'thanks', 'greeting'}:
                # Nobody interrogates a "thank you" or a "hello".
                item.update(_move='respond', _purpose=MOVES['respond'][0])
            if index == 0 and 'refuse' in acts and not item.get('_line') and item['_move'] not in _NO_DUE | {'answer', 'wind_down'}:
                # Asking for the same thing straight after a no is what people never do.
                item['_purpose'] = "Offer something smaller or different that still fits what you want here, or show interest in them as a person."
            if index == 0 and acts and not item.get('_line') and item['_move'] not in _NO_DUE:
                # Whatever the move, first do what the learner's turn made due: return a greeting,
                # accept a refusal, receive news. People never skip this; it is what makes a reply feel heard.
                due = ' '.join(_DUE[a] for a in acts[:2])
                item['_purpose'] = f"First: {due} Then, in the same reply, do this as well: {item['_purpose']}"
                item['_max_words'] = min(item['_max_words'] + 8, cap + 8)
            scene['moves'] = (scene['moves'] + [item['_move']])[-20:]
        state['directions'] = [{k: v for k, v in item.items()} for item in directions]
        return directions

    # Confusion is a signal about the learner, never scene content.
    # Asking for clarification is itself the skill in some stages (L6), not a failure.
    if act == 'confused_line' and any(re.search(pattern, _signal_text(text), re.I) for pattern in beat['signals']):
        act = scene['read'] = 'substantive'
    if act in {'confused_task', 'confused_line'}:
        scene['confusion'] += 1
        if act == 'confused_line' and scene['confusion'] == 1:
            return finish([_direction(people[last_speaker], 'rephrase_simple')])
        driver = people[beat['driver']]
        # The character helps in their own voice; a teacher's instruction from a customer breaks the scene.
        # The authored orientation stays as the meaning to convey, and as the line when no model is available.
        if scene['confusion'] == 1 or (act == 'confused_line' and scene['confusion'] == 2):
            return finish([_direction(driver, 'orient', MOVES['orient'][0].format(hint=_world_hint(scene, beat)), _fallback=beat['orient'])])
        if not _coach_due(scene):
            # Saying the same thing louder does not help: offer one smaller step instead.
            _, _, step = coach_note(definition, state, 2)
            return finish([_direction(driver, 'orient', MOVES['orient'][0].format(hint=_world_hint(scene, beat)), _fallback=f"Let's make it simple. {step}")])
        patience = _next_line(scene, ["No rush. Take a moment, and tell me when you're ready.", "It's fine, take your time. I'm listening.", "We can pause if you'd like. I'm happy to wait."]) or "I'm listening."
        return finish([_direction(driver, 'orient', line=patience, _authored=True, _call_coach=True)])

    if act == 'unfinished':
        # They stopped mid-thought. Hand the floor straight back; this is not a turn of the scene.
        return finish([_direction(people[last_speaker], 'continue', line=_continuer(scene, reading.get('tail', '')), _authored=True)])

    if act == 'garbled':
        line = _next_line(scene, list(STOCK)) or STOCK[0]
        return finish([_direction(people[last_speaker], 'clarify', line=line, _authored=True)])

    if act == 'identity':
        chosen, _ = _choose_speaker(definition, state, scene, text, history)
        person = chosen[0]
        return finish([_direction(person, 'introduce', _fallback=f"I'm {person['name']}, the {person['role'].lower()}. {person['relationship']}.")])

    if act != 'ack':
        scene['confusion'] = 0

    if act == 'off_topic':
        # Going off the subject still counts as a turn, so the scene can never stall on it.
        scene['beat_turns'] += 1
        scene['idle'] = scene.get('idle', 0) + 1
        steer = _next_line(scene, beat['opportunity']) or beat['fallback'][0]
        return finish([_direction(people[beat['driver']], 'redirect', MOVES['redirect'][0].format(steer=steer), _fallback=steer)])

    # Provisional signals move the scene along; evidence review decides credit.
    shown = list(reading.get('signals') or [])
    pattern_hit = any(re.search(pattern, _signal_text(text), re.I) for pattern in beat['signals'])
    if pattern_hit:
        shown += [oid for oid in beat['objectives'] if oid not in shown]
    scene['signals'] = sorted(set(scene['signals']) | set(shown))
    scene['beat_turns'] += 1
    if act != 'question':
        # Asking the character something is taking part, not stalling.
        scene['idle'] = scene.get('idle', 0) + 1

    # Bargaining positions are decided here, whatever the current stage.
    case = definition.get('negotiation')
    bargaining = None
    if case and 'negotiation' in scene:
        bargaining = decide_negotiation(case, scene['negotiation'], text, state.get('preferences', {}).get('challenge', 'intermediate'),
                                        (state.get('responding_to') or {}).get('text', ''))
        if bargaining:
            apply_negotiation(scene['negotiation'], bargaining)
            if bargaining['action'] in {'accept', 'respect_no_deal', 'impasse'}:
                scene['beat'] = len(beats) - 1
                _new_beat(scene)
            elif scene['beat'] == 0:
                scene['beat'] = min(1, len(beats) - 1)
                _new_beat(scene)
            speaker = next(p for p in _people(definition) if p.get('can_finalize')) if any(p.get('can_finalize') for p in _people(definition)) else people[beats[scene['beat']]['driver']]
            state['ledger_action'] = bargaining.get('ledger')
            exact = bargaining.get('exact')
            return finish([_direction(speaker, 'bargain', bargaining['purpose'], bargaining['max_words'], line=bargaining['fallback'] if exact else None, _authored=bool(exact),
                _authorised=bargaining['authorised'], _fallback=bargaining['fallback'], _bargain=bargaining['action'],
                _must_say=[bargaining['authorised'][1]] if bargaining['action'] == 'counter' else [])])

    chosen, directed = _choose_speaker(definition, state, scene, text, history)
    first = chosen[0]
    beat_done = bool(beat['objectives']) and set(beat['objectives']) <= set(scene['signals'])
    beat_done = beat_done or (not beat['objectives'] and pattern_hit)
    # A minimum length keeps a stage from being rushed past, but never holds back a learner
    # who has shown this stage and has already moved on to doing the next one.
    next_beat = beats[scene['beat'] + 1] if scene['beat'] + 1 < len(beats) else None
    ahead = bool(next_beat and next_beat['objectives'] and any(re.search(pattern, _signal_text(text), re.I) for pattern in next_beat['signals']))
    beat_done = beat_done and (scene['beat_turns'] >= beat.get('min_turns', 1) or ahead)
    is_question = act == 'question'
    directions = []

    # Advance when the stage goal has been shown, or when it has stalled: never loop.
    # A stage is stalled by turns that do not take part, not by the clock. Before giving up on it,
    # the character tries once more in their own words, as a person would. A hard ceiling still
    # guarantees the scene cannot loop, even on a learner who only asks questions.
    stalled = scene.get('idle', 0) >= beat['stall_turns']
    retried = scene['beat'] in scene.get('reoffered', [])
    given_up = (stalled and not _next_unused(scene, beat) and retried) or scene['beat_turns'] >= beat['stall_turns'] * STALL_CEILING
    if directed and not is_question and not (beat_done and scene['beat'] == len(beats) - 1):
        # The learner told someone to speak: that person speaks. The scene can move on next turn.
        return finish([_body_move(definition, state, scene, first, text, False, act, beat, directed=True)])
    if (beat_done or given_up) and scene['beat'] < len(beats) - 1:
        scene['beat'] += 1
        _new_beat(scene)
        beat = beats[scene['beat']]
        while beat['objectives'] and any(re.search(pattern, _signal_text(text), re.I) for pattern in beat['signals']):
            scene['signals'] = sorted(set(scene['signals']) | set(beat['objectives']))
            if scene['beat'] == len(beats) - 1:
                scene['finished'] = True
                break
            scene['beat'] += 1
            beat = beats[scene['beat']]
        if scene['finished']:
            return finish([_direction(people[beat['driver']], 'wind_down', _fallback=definition.get('closing_line') or beat['fallback'][-1])])
        driver = people[beat['driver']]
        if _is_closing(beat) and act == 'substantive' and len(text.split()) >= 4:
            # 2 Dec: "There's a shop on the corner" got "Oh, I have to catch my bus now." People take in
            # what they were just given, and thank for help, before they start to leave. The goodbye comes later.
            return finish([_direction(driver, 'respond', MOVES['take_in'][0], _fallback='Oh, thank you. That really helps.')])
        steer = _next_line(scene, beat['opportunity']) or beat['fallback'][0]
        if _is_closing(beat):
            scene['preclosed'] = True
        if is_question:
            directions.append(_direction(first, 'answer', _fallback=beat['fallback'][0]))
            if first['id'] == driver['id']:
                directions[0]['_purpose'] += f' Then move things on with something meaning: {steer}'
        else:
            directions.append(_direction(driver, 'advance_beat', MOVES['advance_beat'][0].format(steer=f'Say something with this meaning: {steer}'), _fallback=steer))
    elif beat_done and scene['beat'] == len(beats) - 1:
        scene['finished'] = True
        directions.append(_direction(first, 'answer' if is_question else 'wind_down', _fallback=definition.get('closing_line') or beat['fallback'][-1]))
    elif stalled and not is_question:
        steer = _next_line(scene, beat['opportunity'])
        scene['idle'] = 0
        if steer and _is_closing(beat):
            scene['preclosed'] = True
        if steer:
            directions.append(_direction(people[beat['driver']], 'create_opportunity', MOVES['create_opportunity'][0].format(steer=steer), _fallback=steer))
        else:
            scene['reoffered'] = scene.get('reoffered', []) + [scene['beat']]
            fallback = next((line for line in beat['fallback'] if line not in scene['used_lines']), beat['fallback'][0])
            directions.append(_direction(people[beat['driver']], 'create_opportunity', MOVES['reoffer'][0].format(goal=beat['goal']), _fallback=fallback))
    if not directions:
        directions.append(_body_move(definition, state, scene, first, text, is_question, act, beat))
    if _is_closing(beat) and not scene['finished'] and directions[0]['_move'] in _CHAT_MOVES:
        if scene.get('preclosed'):
            # One "I have to go" is a pre-closing; saying it every line, or "Bye!" before they do, is not how goodbyes work.
            directions[0]['_purpose'] += (" You already said you need to go. Answer them warmly; don't mention leaving again "
                                          "and don't say goodbye until they do.")
        elif scene['beat_turns'] >= 2:
            steer = _next_line(scene, beat['opportunity'])
            if steer:
                scene['preclosed'] = True
                directions[0]['_purpose'] += f' Then, gently, let them know you will have to go soon, with something meaning: {steer}'

    # A second voice needs a reason. It never follows a very short or confused turn.
    long_enough = len(text.split()) >= 5
    if len(directions) == 1 and long_enough:
        collective = bool(COLLECTIVE.search(text))
        others = [p for p in _people(definition) if p['id'] != directions[0]['id']]
        if collective and others:
            directions.append(_direction(others[0], 'respond', 'They asked everyone. Give your own view briefly, without repeating the previous speaker.', 28))
        elif beat.get('second_speaker') and beat['id'] not in scene['second_done'] and beat['second_speaker'] != directions[0]['id']:
            scene['second_done'].append(beat['id'])
            directions.append(_direction(people[beat['second_speaker']], 'interject', line=beat['second_line'], _authored=True))
        elif len(chosen) > 1 and directed:
            directions.append(_direction(chosen[1], 'answer'))
    return finish(directions)


# Moves that must ask, or must not ask, are left alone.
_QUESTION_FREE = {'probe': 'respond'}
_QUESTION_EXEMPT = {'answer', 'rephrase_simple', 'wind_down', 'bargain', 'orient', 'clarify'}


_ASKING_START = re.compile(r"^(?:what|why|how|when|where|who|which|anything|something|would|could|can|do|does|did|are|is|will|shall|should|have|has|want|fancy)\b", re.I)


def finish_tail(text):
    """Punctuate a final sentence the model left unpunctuated, or return '' when it was really cut off mid-thought."""
    words = re.findall(r"[\w']+", text)
    if len(words) < 2 or text.rstrip().endswith((',', ';', ':', '-')) or words[-1].casefold() in _HOLD_END | {'kind', 'sort', 'type', 'lot', 'bit', 'very', 'really'}:
        return ''
    return text.rstrip() + ('?' if _ASKING_START.match(text.strip()) else '.')


def _asks(line):
    """True when a line ends on a real question. A one- or two-word check ("Paneer?") is repair, not interviewing."""
    last = re.findall(r'[^.!?]*[.!?]?', line.strip())
    last = next((part for part in reversed(last) if part.strip()), '')
    return last.strip().endswith('?') and len(re.findall(r"[\w']+", last)) >= 3


def _vary_questions(item, history, streak=2):
    """After a run of questions, the next generated line comments instead of asking again.

    Ending every turn with a question turns a conversation into an interview.
    """
    if item.get('_line') or item.get('_move') in _QUESTION_EXEMPT:
        return
    own = [h.get('text', '') for h in history if h.get('participant_id') == item.get('id')][-streak:]
    if len(own) < streak or not all(_asks(line) for line in own):
        return
    if item['_move'] in _QUESTION_FREE:
        item['_move'] = _QUESTION_FREE[item['_move']]
        item['_purpose'] = MOVES[item['_move']][0]
    # Keep the point of the move, but carry it as a remark or an offer, so the line still invites a reply.
    item['_purpose'] = item['_purpose'] + (' You have asked a lot of questions, so this time do not ask a question: '
                                           'make the same point as a remark, an offer or something of your own they can pick up.')
    item['_no_question'] = True


def _stems(text, exclude=()):
    words = re.findall(r"[a-z']+", text.casefold())
    stems = set()
    for word in words:
        word = word.strip("'")
        if len(word) < 4 or word in _COMMON or word in exclude:
            continue
        for suffix in ('ing', 'ed', 'es', 's'):
            if word.endswith(suffix) and len(word) - len(suffix) >= 4:
                word = word[:-len(suffix)]
                break
        stems.add(word[:4])
    return stems


def _related_fact(definition, facts, text):
    """The first unrevealed fact that shares a meaningful word with what the learner just said."""
    names = {p['name'].casefold() for p in definition['participants'] if p.get('name')}
    said = _stems(text, names)
    return next((fact for fact in facts if said & _stems(fact['text'], names)), None) if said else None


def _signal_text(text):
    """Stage signals are written with digits; learners say "at nine". Match both."""
    spelled = numeric_text(text)
    return text if spelled == text else f'{text} {spelled}'


_WEEKDAY = r'\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b'
_CLOSING = re.compile(r"\b(?:goodbye|bye|(?:has|have) to (?:go|leave)|must go|got to go|see you|nice to meet you|nice talking)\b", re.I)
_CHAT_MOVES = {'answer', 'respond', 'probe', 'push_back', 'reveal_fact', 'create_opportunity'}


def _is_closing(beat):
    """A stage whose job is to end the conversation, read from its goal and its own lines."""
    return bool(_CLOSING.search(' '.join([beat['goal'], *beat['opportunity']])))


def _world_hint(scene, beat):
    """What the character is after right now, in the scene's own terms. Never the teacher's "You can say..."."""
    line = _next_unused(scene, beat) or beat['opportunity'][0]
    return f"{beat['goal']} (something like: {line})"


def _new_beat(scene):
    scene['beat_turns'] = 0
    scene['idle'] = 0


def _next_unused(scene, beat):
    return next((line for line in beat['opportunity'] if line not in scene['used_lines']), None)


def _body_move(definition, state, scene, person, text, is_question, act, beat, directed=False):
    fallback = next((line for line in beat['fallback'] if line not in scene['used_lines']), beat['fallback'][0])
    if is_question:
        return _direction(person, 'answer', _fallback=fallback)
    if act == 'ack':
        steer = _next_line(scene, beat['opportunity'])
        if steer:
            return _direction(person, 'create_opportunity', MOVES['create_opportunity'][0].format(steer=steer), _fallback=steer)
        return _direction(person, 'respond', _fallback=fallback)
    unrevealed = [f for f in _available_facts(definition, scene, person['id']) if f['owner'] == person['id'] and f['id'] not in scene['revealed']]
    # People volunteer something when it connects to what was just said, or when asked to speak.
    # Dropping a fact in on a timer ("Nice to meet you. I am a nurse.") is a non-sequitur.
    fact = _related_fact(definition, unrevealed, text)
    if fact:
        scene['revealed'].append(fact['id'])
        return _direction(person, 'reveal_fact', MOVES['reveal_fact'][0].format(fact=fact['text']), _fallback=fallback)
    words = len(text.split())
    challenge = state.get('preferences', {}).get('intensity', 'gentle')
    if words < 6:
        return _direction(person, 'probe', _fallback=fallback)
    if challenge != 'gentle' and 'push_back' not in scene['moves'][-2:]:
        return _direction(person, 'push_back', _fallback=fallback)
    return _direction(person, 'respond', _fallback=fallback)


def reopen_for_unmet(definition, state, met):
    """After the scene finishes, return to the first beat whose objective lacks evidence."""
    scene = state.get('scene')
    if not scene or not scene.get('finished'):
        return False
    for index, beat in enumerate(definition['beats']):
        if beat['objectives'] and not set(beat['objectives']) <= met and beat['id'] not in scene['reopened']:
            scene['reopened'].append(beat['id'])
            scene.update(beat=index, finished=False)
            _new_beat(scene)
            scene['reoffered'] = [b for b in scene.get('reoffered', []) if b != index]
            scene['signals'] = [s for s in scene['signals'] if s in met]
            return True
    return False


_UNIT = r'(?:days?|weeks?|months?|hours?|minutes?|percent|%|seats?|people|persons?|usd|dollars?|thousand|million)'


def _figures(text):
    text = numeric_text(text)
    found = set()
    for match in re.finditer(rf'(?:usd\s*|\$)?(\d+(?:\.\d+)?)(\s*%|[ -]+(?:\w+[ -]+)?{_UNIT}\b)?', text, re.I):
        value = float(match.group(1))
        prefixed = re.match(r'(?:usd\s*|\$)', match.group(0), re.I)
        if value > 12 or prefixed or (match.group(2) and value > 1):
            found.add(value)
    return found


def _all_numbers(text):
    return {float(n) for n in re.findall(r'\d+(?:\.\d+)?', numeric_text(text))}


def check_sentence(definition, state, speaker, text, heard_text, own_previous):
    """Accept, repair or drop one generated sentence using data, not case-specific rules.

    Returns the sentence to speak, or '' to drop it.
    """
    text = re.sub(r'^\s*[A-Z][a-z]+:\s*', '', text).strip()
    text = re.sub(r'\b[Ll]earner\b,?\s*', '', text).strip()
    if not text or not re.search(r'\w', text):
        return ''
    if re.search(r'\b(stupid|idiot|making excuses|your grammar is|you should say)\b', text, re.I):
        return ''
    if re.search(r"\b(say so|ask them|tell them|confirm those complete terms|your (?:next )?line|in character|stage of the scene|as an ai|system prompt|my instructions)\b", text, re.I):
        return ''
    if speaker.get('_move') == 'wind_down' and '?' in text:
        return ''
    if STOCK_FILLER.match(text):
        return ''
    for pattern in definition.get('forbidden_claims', []):
        if re.search(pattern, _signal_text(text), re.I):
            return ''
    introduced = re.search(r"\b(?:my name is|I'm|I am)\s+([A-Z][a-z]+)\b", text)
    names = {p['name'] for p in definition['participants'] if p['kind'] == 'ai'} - {speaker['name']}
    if introduced and introduced.group(1) in names:
        return ''
    allowed = set(float(n) for n in speaker.get('_authorised', []) if isinstance(n, (int, float)))
    allowed |= _all_numbers(heard_text)
    for fact in visible_facts(definition, state['scene'], speaker['id']):
        allowed |= _all_numbers(fact)
    if _figures(text) - allowed:
        return ''
    # A weekday is a commitment too: "two working days means Tuesday" was worked out, not known.
    known_days = ' '.join([heard_text, *visible_facts(definition, state['scene'], speaker['id']), *own_previous]).casefold()
    if any(day not in known_days for day in re.findall(_WEEKDAY, text.casefold())):
        return ''
    # Numbers and order codes such as #A123456 that nobody supplied are invented details.
    for code in re.findall(r'#\s*[A-Z0-9-]*\d[A-Z0-9-]*', text):
        if code.replace('#', '').strip().casefold() not in heard_text.casefold():
            return ''
    case = definition.get('negotiation')
    if case and not any(o.get('status') == 'accepted' for o in state.get('offers', [])) and speaker.get('_bargain') != 'accept':
        if re.search(r"\b(we have a deal|deal is (?:done|final)|agreement is final|we have agreed|it's a deal|let'?s lock in)\b", text, re.I):
            return ''
    if speaker.get('_move') != 'rephrase_simple':
        normal = ' '.join(re.findall(r"[\w']+", text.casefold()))
        if text.rstrip().endswith('?') and any(normal == ' '.join(re.findall(r"[\w']+", question.casefold()))
                                               for line in own_previous for question in re.findall(r'[^.!?]*\?', line)):
            return ''
        # Short lines count too: saying "Get it moving, please" twice in a row is just as robotic as a long repeat.
        if len(normal.split()) >= 3:
            for line in own_previous:
                for sentence in re.findall(r'[^.!?]+[.!?]?', line):
                    other = ' '.join(re.findall(r"[\w']+", sentence.casefold()))
                    if SequenceMatcher(None, normal, other).ratio() > .84:
                        return ''
    return text


def fallback_line(definition, state, speaker):
    """An authored line for when the model is out of quota or every sentence was dropped."""
    scene = state['scene']
    beat = definition['beats'][scene['beat']]
    preferred = speaker.get('_fallback')
    if preferred and preferred not in scene['used_lines']:
        scene['used_lines'].append(preferred)
        line = preferred
    else:
        # Once the prepared lines are used up, say something brief rather than repeat a question.
        line = (_next_line(scene, beat['fallback']) or _next_line(scene, beat['opportunity']) or _next_line(scene, [beat['orient']])
                or _next_line(scene, OFFLINE_PATIENCE) or OFFLINE_PATIENCE[-1])
    # A prepared line cannot answer a question, so it should not pretend that it has.
    return f'Let me come back to that. {line}' if speaker.get('_move') == 'answer' else line


def coach_note(definition, state, level):
    """Authored, objective-specific help for the current stage of the scene."""
    scene = state['scene']
    beat = definition['beats'][scene['beat']]
    evaluation = state.get('evaluation') or state.get('last_evaluation') or {}
    met = {c['objective_id'] for c in evaluation.get('criteria', []) if c.get('met')}
    target = next((oid for oid in beat['objectives'] if oid not in met), None)
    target = target or next((o['id'] for o in definition['objectives'] if o['id'] not in met), definition['objectives'][0]['id'])
    note = definition['expert_notes'][target]
    objective = next(o for o in definition['objectives'] if o['id'] == target)
    text = [note['micro_lesson'], f"Here is one way to say it. Adapt it, don't copy it: {note['model']}", note['smaller_step'],
            'You can try again, pause, or leave. Everything you have shown so far is saved.'][level]
    return target, objective['description'], text
