"""The real-talk statistics and the pairwise judge, checked offline."""
import unittest

from scripts.conversation_eval import pairwise, realtalk
from scripts.conversation_eval.reference import HUMAN, SCRIPTED


class TestRealTalk(unittest.TestCase):
    def test_switchboard_markup_leaves_the_words_a_listener_hears(self):
        self.assertEqual(realtalk.clean('[ [ I, + {F uh, } my sister has a, ] + she just had a ] baby,  /'), 'she just had a baby')
        self.assertEqual(realtalk.clean("{D Well, } I ] don't remember.  /"), "Well, I don't remember.")
        self.assertEqual(realtalk.clean('{F Oh, } really? /'), 'Oh, really?')   # "oh" is news being taken in, not a filler
        self.assertEqual(realtalk.clean('Does it make a recording or s-, /'), 'Does it make a recording or')
        self.assertEqual(realtalk.clean('Okay <beep>.  /'), 'Okay.')

    def test_turn_rules(self):
        f = realtalk.features
        self.assertTrue(f('Uh-huh.')['listening_only'])
        self.assertTrue(f('Oh, really?')['listening_only'])
        self.assertFalse(f('Oh, really? I never knew that.')['listening_only'])
        self.assertTrue(f('Oh, I never knew that.')['opens_with_reaction'])
        self.assertTrue(f('I think the sandwich is better.')['opinion'])
        self.assertTrue(f('Do you have kids?')['question'])
        # A question about them is not saying something about yourself.
        self.assertFalse(f('Do you like my cafe?')['self_disclosure'])
        self.assertTrue(f('Paneer? Sorry, no paneer.', 'Do you have paneer?')['picks_up_their_words'])

    def test_hikari_turns_skip_the_opening_line(self):
        turns = realtalk.character_turns(HUMAN)
        self.assertEqual(len(turns), len(HUMAN) // 2)
        self.assertTrue(any(t['question'] for t in turns))

    def test_rules_are_scored_against_hand_labels(self):
        convo = [{'speaker': 'A', 'text': 'Do you have kids?', 'tags': ['qy']},
                 {'speaker': 'B', 'text': 'Uh-huh.', 'tags': ['b']},
                 {'speaker': 'A', 'text': 'I think it is great.', 'tags': ['sv']},
                 {'speaker': 'B', 'text': 'We went there in May.', 'tags': ['sd']}]
        rules = realtalk.check_rules([convo])
        self.assertEqual(rules['question'], {'precision': 1.0, 'recall': 1.0})
        self.assertEqual(rules['listening_only'], {'precision': 1.0, 'recall': 1.0})
        self.assertEqual(rules['opinion']['recall'], 1.0)


class FakeJudge:
    """Always prefers the conversation containing `favourite`, unless biased toward whichever is shown first."""
    REASONING_ALLOWANCE = 300

    def __init__(self, favourite=None, first=False):
        self.favourite, self.first = favourite, first

    def _hidden_reasoning(self, model):
        return None

    def _runtime_json(self, instructions, context, max_tokens, model=None):
        pick = 'A' if self.first or self.favourite in context['conversation_A'] else 'B'
        return {k: {'reason': 'x', 'winner': pick} for k in pairwise.QUESTIONS}


class TestPairwise(unittest.TestCase):
    def test_a_judge_must_agree_in_both_orders(self):
        steady = FakeJudge('Paneer?')
        forward = pairwise.ask(steady, 'm', 'Sam', HUMAN, SCRIPTED)
        backward = pairwise.ask(steady, 'm', 'Sam', SCRIPTED, HUMAN)
        self.assertEqual(set(pairwise.settle(forward, backward).values()), {'x'})
        biased = FakeJudge(first=True)
        forward = pairwise.ask(biased, 'm', 'Sam', HUMAN, SCRIPTED)
        backward = pairwise.ask(biased, 'm', 'Sam', SCRIPTED, HUMAN)
        self.assertEqual(set(pairwise.settle(forward, backward).values()), {'tie'})

    def test_trust_comes_from_calibration_and_the_report_flags_an_untrusted_judge(self):
        rows = []
        for judge, verdict in (('good', 'x'), ('bad', 'tie')):
            rows.append({'judge': judge, 'calibration': True, 'expect': 'human', 'x': 'human', 'y': 'scripted', 'comparison': 'cal',
                         'script': 'cafe', 'verdict': {k: verdict for k in pairwise.QUESTIONS}, 'x_words': 80, 'y_words': 40,
                         'forward': {k: {'reason': 'r'} for k in pairwise.QUESTIONS}, 'backward': {k: {'reason': 'r'} for k in pairwise.QUESTIONS}})
        self.assertEqual(pairwise.judge_trust(rows), {'bad': 0.0, 'good': 1.0})
        plan = {'comparisons': [{'name': 'cal', 'x': 'human', 'y': 'scripted', 'calibration': True}]}
        text = pairwise.report({str(i): r for i, r in enumerate(rows)}, plan)
        self.assertIn('| bad | 0% | **no** |', text)
        self.assertIn('bad (not trusted)', text)
        self.assertIn('100% (1 won, 0 tied, of 1)', text)
        self.assertIn('50% (0 won, 1 tied, of 1)', text)

    def test_the_plan_pairs_conversations_on_the_same_script(self):
        plan = {'sets': {'human': 'reference:HUMAN', 'scripted': 'reference:SCRIPTED'},
                'comparisons': [{'name': 'cal', 'x': 'human', 'y': 'scripted', 'expect': 'human', 'calibration': True}]}
        found = pairwise.pairs(plan)
        self.assertEqual([(p['script'], p['expect'], p['calibration']) for p in found], [('cafe', 'human', True)])
        self.assertIs(found[0]['x_transcript'], HUMAN)


if __name__ == '__main__':
    unittest.main()
