"""The human-likeness scorer, checked offline on two hand-written cafe transcripts."""
import unittest

from scripts.conversation_eval.humanlike import score
from scripts.conversation_eval.reference import HUMAN, SCRIPT, SCRIPTED


class TestHumanlikeScore(unittest.TestCase):
    def test_human_transcript_scores_far_above_the_scripted_one(self):
        _, human = score(HUMAN, SCRIPT, ['Sam'])
        _, scripted = score(SCRIPTED, SCRIPT, ['Sam'])
        self.assertGreaterEqual(human['score'], 80, human)
        self.assertLessEqual(scripted['score'], 45, scripted)

    def test_each_failure_from_the_real_call_is_caught(self):
        turns, total = score(SCRIPTED, SCRIPT, ['Sam'])
        by_line = {t['learner']: t for t in turns}
        self.assertFalse(by_line['Okay, so']['checks']['go_ahead_for_trailing_off'])
        self.assertFalse(by_line['By the way, my name is Abdul. I just moved here from Lahore.']['checks']['returns_name'])
        self.assertFalse(by_line['I am not hungry. I will not order anything.']['checks']['answers_refuse'])
        self.assertFalse(by_line['Hmm, okay. Do you have Baneer?']['checks']['checks_misheard_word'])
        self.assertTrue(by_line['Now what?']['teacher_talk'])
        self.assertGreaterEqual(total['closed_down_replies'], 2)

    def test_human_transcript_meets_what_each_turn_made_due(self):
        turns, total = score(HUMAN, SCRIPT, ['Sam'])
        failed = [(t['learner'], k) for t in turns for k, v in t['checks'].items() if not v]
        self.assertEqual(failed, [])
        self.assertEqual(total['stock_lines'] + total['teacher_talk'], 0)


class FakeBrain:
    model_name = 'fake'

    def __init__(self, quote):
        self.quote = quote

    def _hidden_reasoning(self, model):
        return None

    def _create(self, **kwargs):
        from types import SimpleNamespace
        content = '{"human_like": 4, "responsive": 4, "keeps_it_going": 4, "natural_wording": 4, "least_human_line": "%s", "why": "x"}' % self.quote
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class TestJudgeAndReport(unittest.TestCase):
    def test_a_verdict_quoting_the_learner_is_not_usable(self):
        from scripts.conversation_eval.humanlike import judge
        self.assertFalse(judge(FakeBrain('Okay, so'), HUMAN)['quote_is_from_character'])
        self.assertTrue(judge(FakeBrain('Paneer? Ah, sorry, no.'), HUMAN)['quote_is_from_character'])

    def test_report_shows_the_mean_and_range_over_runs(self):
        from scripts.conversation_eval.humanlike import judge, report
        runs = []
        for transcript_, quote in ((HUMAN, 'So?'), (SCRIPTED, 'Okay, so')):
            turns, total = score(transcript_, SCRIPT, ['Sam'])
            runs.append({'transcript': transcript_, 'turns': turns, 'total': total, 'judge': judge(FakeBrain(quote), transcript_)})
        text = report({'cafe': {'activity': 'english-06', 'speaker': 'Sam', 'runs': runs}})
        low, high = sorted(r['total']['score'] for r in runs)
        self.assertIn(f'({low}-{high})', text)
        self.assertIn('1/2 usable', text)
        self.assertIn('## cafe, run 2', text)


if __name__ == '__main__':
    unittest.main()
