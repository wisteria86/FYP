import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from modules.llm_quota import ProviderQuota,QuotaDeferred,seconds,shared_quota
from modules.llm_brain import LLMBrain


class QuotaTests(unittest.TestCase):
    def test_retry_after_is_shared_and_does_not_send_retries(self):
        now=[10.0];gate=ProviderQuota(lambda:now[0])
        gate.observe({'Retry-After':'32'},limited=True)
        with self.assertRaises(QuotaDeferred) as caught:gate.reserve(10)
        self.assertEqual(caught.exception.retry_after,32)
        self.assertEqual(gate.requests,0)
        now[0]=42;gate.reserve(10)
        self.assertEqual(gate.requests,1)
        self.assertIs(shared_quota('https://test','secret','m'),shared_quota('https://test/','secret','m'))
        self.assertIsNot(shared_quota('https://test','secret','m'),shared_quota('https://test','other','m'))

    def test_token_budget_and_background_priority(self):
        now=[10.0];gate=ProviderQuota(lambda:now[0])
        gate.observe({'x-ratelimit-remaining-tokens':'500','x-ratelimit-reset-tokens':'1m2s'})
        gate.reserve(300)
        with self.assertRaises(QuotaDeferred):gate.reserve(300)
        with self.assertRaises(QuotaDeferred):gate.reserve(10,background=True)
        now[0]=23;gate.reserve(10,background=True)
        now[0]=73;gate.reserve(800)

    def test_header_durations_and_missing_headers(self):
        self.assertEqual(seconds('1m2.5s'),62.5)
        self.assertEqual(seconds('125ms'),.125)
        self.assertEqual(seconds('invalid',15),15)
        gate=ProviderQuota();gate.observe({});gate.reserve(500)

    def test_actual_429_suppresses_next_call_and_reads_success_headers(self):
        brain=LLMBrain.__new__(LLMBrain);brain.quota=ProviderQuota()
        brain.client=Mock()
        exc=RuntimeError('limited');exc.status_code=429;exc.response=SimpleNamespace(headers={'retry-after':'30'})
        create=brain.client.chat.completions.with_raw_response.create
        create.side_effect=exc
        with self.assertRaises(RuntimeError):brain._create(messages=[],max_tokens=10)
        with self.assertRaises(QuotaDeferred):brain._create(messages=[],max_tokens=10)
        self.assertEqual(create.call_count,1)

    def test_group_stream_validates_ids_order_and_closes(self):
        brain=LLMBrain.__new__(LLMBrain);brain.model_name='test';brain.base_url='local'
        class Stream:
            closed=False
            def __iter__(self):
                for token in ['{"participant_id":"p1","text":"First."}\n', '{"participant_id":"p2","text":"Second."}']:
                    yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=token))])
            def close(self):self.closed=True
        stream=Stream();brain._create=Mock(return_value=stream)
        prompt={'instructions':'test','context':{},'speaker_ids':['p1','p2']}
        self.assertEqual(len(list(brain.generate_group_response(prompt))),2)
        self.assertTrue(stream.closed)
        for bad in [{'participant_id':'learner','text':'Hello'}, {'participant_id':'p2','text':'Hello'}, {'participant_id':'p1','text':''}]:
            with self.assertRaises(ValueError):brain._validate_group_line(bad,['p1','p2'],0)

    def test_diagnostics_keep_quota_numbers_without_organization_identity(self):
        gate=ProviderQuota()
        gate.observe_error('organization org_private on tokens per day (TPD): Limit 200000, Used 199900, Requested 1600. Try again later')
        self.assertEqual(gate.limit_reason['kind'],'tokens per day')
        self.assertNotIn('org_private',str(gate.limit_reason))


def _chunks(*tokens):
    return [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=t))]) for t in tokens]


class BackupModelTests(unittest.TestCase):
    def brain(self, backups):
        brain=LLMBrain.__new__(LLMBrain)
        brain.model_name='qwen/main';brain.base_url='https://api.groq.com/openai/v1';brain.backup_models=backups;brain.last_model=None
        return brain

    def scene(self, brain):
        return ''.join(brain.generate_contextual_response({'messages':[{'role':'user','content':'Hi'}],'max_tokens':100}))

    def test_a_rate_limited_main_model_hands_the_line_to_the_backup(self):
        brain=self.brain(['openai/gpt-oss-120b'])
        limited=QuotaDeferred(3600)
        def create(**kwargs):
            if kwargs['model']=='qwen/main':raise limited
            return _chunks('Oh, ','hi!')
        brain._create=Mock(side_effect=create)
        self.assertEqual(self.scene(brain),'Oh, hi!')
        self.assertEqual(brain.last_model,'openai/gpt-oss-120b')
        backup=brain._create.call_args_list[1].kwargs
        # A reasoning model gets room to think and never speaks its reasoning.
        self.assertEqual(backup['max_tokens'],100+LLMBrain.REASONING_ALLOWANCE)
        self.assertFalse(backup['extra_body']['include_reasoning'])

    def test_backups_are_tried_in_order_and_the_first_error_is_kept(self):
        brain=self.brain(['b1','b2'])
        first=RuntimeError('main down');first.status_code=429
        brain._create=Mock(side_effect=[first,RuntimeError('b1 down'),RuntimeError('b2 down')])
        with self.assertRaises(RuntimeError) as caught:self.scene(brain)
        self.assertIs(caught.exception,first)
        self.assertEqual([c.kwargs['model'] for c in brain._create.call_args_list],['qwen/main','b1','b2'])

    def test_a_healthy_main_model_is_used_alone_and_a_mid_line_failure_is_not_stitched(self):
        brain=self.brain(['b1'])
        brain._create=Mock(return_value=_chunks('Hello.'))
        self.assertEqual(self.scene(brain),'Hello.')
        self.assertEqual(brain._create.call_count,1)
        self.assertEqual(brain._create.call_args.kwargs['max_tokens'],100)
        def broken():
            yield from _chunks('Half ')
            raise RuntimeError('stream dropped')
        brain._create=Mock(return_value=broken())
        with self.assertRaises(RuntimeError):self.scene(brain)
        self.assertEqual(brain._create.call_count,1)

    def test_the_main_model_is_never_listed_as_its_own_backup(self):
        brain=LLMBrain('key','qwen/main','https://api.groq.com/openai/v1',backup_models=['qwen/main','','b1'])
        self.assertEqual(brain.backup_models,['b1'])

    def test_print_style_spaces_and_hyphens_become_plain(self):
        brain=self.brain([])
        brain._create=Mock(return_value=_chunks('It’s 2 pm, a well‑known cafe.'))
        self.assertEqual(self.scene(brain),'It’s 2 pm, a well-known cafe.')
