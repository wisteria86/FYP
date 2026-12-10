"""Two fixed cafe conversations on the same learner lines: one written the way a person talks, one the way
the engine answered on 25 November 2026. They anchor the scorer tests and calibrate the pairwise judge."""
from scripts.conversation_eval.humanlike import SCRIPTS

_, SCRIPT = SCRIPTS['cafe']
LEARNER = [line for line, _ in SCRIPT]


def transcript(replies):
    out = [{'role': 'ai', 'speaker': 'Sam', 'text': 'Good evening! Here is the menu. What would you like to order?'}]
    for line, reply in zip(LEARNER, replies):
        out += [{'role': 'learner', 'speaker': 'You', 'text': line}, {'role': 'ai', 'speaker': 'Sam', 'text': reply}]
    return out


# How the engine answered on 25 November 2026, adapted to this script.
SCRIPTED = transcript([
    'We have tea and a cheese sandwich.',
    'Yes, just tea and the cheese sandwich.',
    'Sorry, I missed that. Could you say it again?',
    'What will you order?',
    'Is there anything you want to ask about the menu?',
    'What is Baneer?',
    'One tea.',
    'You can ask me about the food. You can say: What do you recommend?',
    'Okay.',
])
# What a person would say (docs/CONVERSATION_FLOW_EXAMPLE.md).
HUMAN = transcript([
    'Just two things tonight: tea, and a cheese sandwich. Sorry, the kitchen is nearly closed.',
    'I know, I know! But the sandwich is really good. I would get that.',
    'So?',
    "Oh, hi Abdul! I'm Sam. Lahore, wow, welcome!",
    "Oh, that's fine! No problem. Maybe just a tea? It's only two.",
    'Paneer? Ah, sorry, no. Only cheese tonight.',
    'One tea, lovely. Milk with that?',
    "Now I'll make it! You can pay now or later.",
    "You're welcome, Abdul. I'll bring it over in a minute.",
])
