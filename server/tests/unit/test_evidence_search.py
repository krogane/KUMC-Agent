from dataclasses import replace
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from kumc_agent.domain.cancellation import CancellationToken, OperationCancelled
from kumc_agent.domain.models.answer import Answer
from kumc_agent.domain.models.chunk import Chunk
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.features.rag.config import EvidenceSearchSettings
from kumc_agent.features.rag.evidence import (
    EvidenceItem, EvidenceReview, parse_review, search_with_evidence,
)
from kumc_agent.features.rag.service import RagService
from kumc_agent.utils.operation_budget import BudgetExceeded, current_budget, operation_budget
from tests.unit.test_material_search_matching import _rag_config


def chunk(key):
    return Chunk(key, key, key + ' 根拠', 0, {'source_type':'hatenablog', 'access_scope':{'visibility':'public'}})


def missing(query='focused'):
    return EvidenceReview('insufficient', (EvidenceItem('未解決の論点', 'missing'),), query)


def sufficient(index=0):
    return EvidenceReview('sufficient', (EvidenceItem('論点', 'supported', (index,)),))


class EvidenceSearchTests(unittest.TestCase):
    def test_rewritten_request_cannot_restart_the_turn_retry_budget(self):
        from kumc_agent.utils.operation_budget import RetryAllowance, bind_retry_allowance
        allowance=RetryAllowance()
        review=Mock(); review.review.side_effect=[missing('one'),missing('two'),missing('three')]
        first=Mock(side_effect=[[chunk('b')],[chunk('c')]])
        with bind_retry_allowance(allowance):
            self.assertEqual(self.run_search(review,first).searches,2)
            review.review=Mock(return_value=missing('new query'))
            second=Mock()
            self.assertEqual(self.run_search(review,second).stop_reason,'search_limit')
            second.assert_not_called()

    def test_native_payload_keeps_deployed_plugin_contract(self):
        from kumc_agent.infra.openclaw.rag_worker import build_rag_tool_payload
        answer=Answer('ok','rag',metadata={'evidence_search':{
            'state':'insufficient','stop_reason':'search_limit','additional_searches':2,
            'items':[{'item':'broker-local checklist','status':'missing'}]},'llm_prompt':'private'})
        payload=build_rag_tool_payload(answer)
        self.assertEqual(payload['metadata'],{'reason':'evidence:insufficient;stop:search_limit;additional_searches:2'})
        self.assertNotIn('broker-local checklist',json.dumps(payload))

    def run_search(self, reviewer, retrieve=None, **kwargs):
        return search_with_evidence(query='question', initial_query='question', chunks=[chunk('a')],
            reviewer=reviewer, retrieve=retrieve or Mock(return_value=[chunk('b')]),
            settings=kwargs.pop('settings', EvidenceSearchSettings(enabled=True)),
            filter_access=kwargs.pop('filter_access', list), render=lambda c: c.text, **kwargs)

    def test_only_missing_item_is_retried_and_new_support_is_retained(self):
        review=Mock(); review.review.side_effect=[missing(), sufficient()]
        retrieve=Mock(return_value=[chunk('b')])
        result=self.run_search(review, retrieve, settings=EvidenceSearchSettings(final_max_contexts=1))
        self.assertEqual(result.stop_reason, 'sufficient')
        self.assertEqual(result.searches, 1)
        self.assertEqual(result.chunks, (chunk('b'),))
        self.assertEqual(retrieve.call_args.args[0], 'focused')
        self.assertEqual(review.review.call_args.kwargs['attempted_queries'], ['question','focused'])
        self.assertIsNone(current_budget())

    def test_limit_duplicate_no_new_data_and_terminal_states_stop(self):
        review=Mock(); review.review.side_effect=[missing('one'),missing('two'),missing('three')]
        retrieve=Mock(side_effect=[[chunk('b')],[chunk('c')]])
        result=self.run_search(review,retrieve)
        self.assertEqual((result.stop_reason,retrieve.call_count),('search_limit',2))
        for state in ('sufficient','not_found','access_denied','refused','tool_error'):
            with self.subTest(state=state):
                review.review=Mock(return_value=replace(sufficient(),state=state))
                retrieve=Mock()
                result=self.run_search(review,retrieve)
                self.assertEqual(result.stop_reason,state)
                retrieve.assert_not_called()
        review.review=Mock(return_value=missing(' ＱＵＥＳＴＩＯＮ '))
        self.assertEqual(self.run_search(review).stop_reason,'duplicate_or_empty_query')
        review.review=Mock(return_value=missing())
        result=self.run_search(review, Mock(return_value=[chunk('a')]))
        self.assertEqual((result.stop_reason,review.review.call_count),('no_new_evidence',1))

    def test_exception_preserves_evidence_and_cancellation_propagates(self):
        review=Mock(); review.review.return_value=missing()
        result=self.run_search(review,Mock(side_effect=RuntimeError('provider failed')))
        self.assertEqual(result.stop_reason,'tool_error')
        self.assertEqual(result.chunks,(chunk('a'),))
        with self.assertRaises(OperationCancelled):
            self.run_search(review,Mock(side_effect=OperationCancelled()))

    def test_shared_deadline_expiry_is_not_user_cancellation(self):
        review=Mock(); review.review.side_effect=BudgetExceeded('expired')
        result=self.run_search(review)
        self.assertEqual((result.stop_reason,result.chunks),('budget_exhausted',(chunk('a'),)))
        self.assertIsNone(current_budget())
        token=CancellationToken(); token.cancel()
        with self.assertRaises(OperationCancelled):
            self.run_search(review,cancel_token=token)

    def test_acl_rechecked_before_review_and_after_last_provider_call(self):
        revoked=False
        def check(chunks):
            return [c for c in chunks if c.id!='a' or not revoked]
        def review(**kwargs):
            nonlocal revoked
            self.assertEqual([c['text'] for c in kwargs['contexts']],['a 根拠'])
            revoked=True
            return sufficient()
        result=self.run_search(SimpleNamespace(review=review),filter_access=check)
        self.assertEqual(result.chunks,())
        self.assertEqual(result.stop_reason,'support_removed')
        self.assertEqual(result.review.state,'insufficient')
        self.assertEqual(result.review.items[0].status,'missing')

    def test_old_support_indices_do_not_shift_after_new_evidence(self):
        review=Mock(); review.review.side_effect=[
            EvidenceReview('insufficient',(EvidenceItem('既知','supported',(0,)),EvidenceItem('不明','missing')),'other'),
            BudgetExceeded(),
        ]
        result=self.run_search(review,settings=EvidenceSearchSettings(final_max_contexts=1))
        self.assertEqual(result.chunks,(chunk('a'),))
        self.assertEqual(result.stop_reason,'budget_exhausted')

    def test_later_review_cannot_evict_previously_supported_part(self):
        review = Mock()
        review.review.side_effect = [
            EvidenceReview('insufficient', (EvidenceItem('既知', 'supported', (0,)),
                EvidenceItem('別の論点', 'missing')), 'other'),
            EvidenceReview('insufficient', (EvidenceItem('別の論点', 'missing'),), ''),
        ]
        result = self.run_search(review, Mock(return_value=[chunk('b'), chunk('c')]),
            settings=EvidenceSearchSettings(final_max_contexts=1))
        self.assertEqual(result.chunks, (chunk('a'),))
        self.assertEqual(review.review.call_args.kwargs['contexts'][0]['text'], chunk('a').text)

    def test_unreviewed_retry_results_do_not_replace_initial_ranking(self):
        review = Mock()
        review.review.side_effect = [missing(), BudgetExceeded()]
        result = self.run_search(review, Mock(return_value=[chunk('b'), chunk('c')]),
            settings=EvidenceSearchSettings(final_max_contexts=1))
        self.assertEqual(result.chunks, (chunk('a'),))

    def test_retained_support_still_obeys_revoked_access(self):
        revoked = False
        def retrieve(*args):
            nonlocal revoked
            revoked = True
            return [chunk('b')]
        review = Mock()
        review.review.side_effect = [
            EvidenceReview('insufficient', (EvidenceItem('既知','supported',(0,)),
                EvidenceItem('別の論点','missing')), 'other'), sufficient(),
        ]
        result = self.run_search(review, retrieve,
            filter_access=lambda cs: [c for c in cs if not revoked or c.id != 'a'])
        self.assertEqual(result.chunks, (chunk('b'),))

    def test_whole_context_budget_and_dropped_support(self):
        review=Mock(); review.review.return_value=sufficient()
        result=self.run_search(review,context_max_characters=1)
        self.assertEqual(result.chunks,())
        self.assertEqual(result.review.state,'insufficient')

    def test_reviewer_schema_rejects_hallucinated_source_indices(self):
        data={'state':'sufficient','items':[{'item':'原稿','status':'supported','supporting_context_indices':[0]}], 'next_query':''}
        self.assertEqual(parse_review(json.dumps(data),allowed_indices={0}).state,'sufficient')
        for indices in ([1], [True], []):
            data['items'][0]['supporting_context_indices']=indices
            with self.assertRaises(ValueError):
                parse_review(json.dumps(data),allowed_indices={0})

    def test_inconsistent_sufficiency_is_downgraded_without_claiming_tool_failure(self):
        data={'state':'sufficient','items':[{'item':'原稿全体','status':'missing','supporting_context_indices':[]}], 'next_query':''}
        review=parse_review(json.dumps(data),allowed_indices={0})
        self.assertEqual(review.state,'insufficient')
        self.assertEqual(review.normalization,'sufficient_downgraded_to_item_status')

    def test_service_retries_inside_one_snapshot_and_filters_access(self):
        events=[]
        from contextlib import contextmanager
        @contextmanager
        def snapshot():
            events.append('enter')
            yield SimpleNamespace(manifest_sha256='fixed')
            events.append('exit')
        retrieval=SimpleNamespace(snapshot_context=snapshot, active_snapshot=SimpleNamespace(manifest_sha256='fixed'))
        generation=SimpleNamespace(_chunk_to_context=lambda c:c.text,
            generate_rag_answer=Mock(return_value=Answer('ok','rag')))
        review=Mock(); review.review.side_effect=[missing(),sufficient()]
        config=replace(_rag_config(),evidence=EvidenceSearchSettings(enabled=True))
        service=RagService(config=config,router=None,retrieval=retrieval,generation=generation,
                           reranker=None,evidence_reviewer=review)
        secret=Chunk('secret','secret','private',0,{'source_type':'docs','access_scope':{'visibility':'admin'}})
        def retrieve(**kw):
            self.assertEqual(events,['enter'])
            return [chunk('a')] if kw['query']=='question' else [chunk('b'),secret]
        with patch.object(service,'_retrieve_chunks',side_effect=retrieve), patch.object(service,'_rank_and_select_chunks',side_effect=lambda **kw:kw['chunks']):
            answer=service.answer(query='question',access_context=AccessContext(),force_fast_mode=True,disable_history=True)
        self.assertEqual(events,['enter','exit'])
        self.assertEqual(answer.metadata['evidence_search']['additional_searches'],1)
        self.assertNotIn(secret,generation.generate_rag_answer.call_args.kwargs['chunks'])


class BudgetTests(unittest.TestCase):
    def test_deadline_and_parent_are_shared_and_context_is_reset(self):
        with patch('kumc_agent.utils.operation_budget.time.monotonic',return_value=100):
            with operation_budget(seconds=40) as outer:
                self.assertEqual(outer.remaining(),40)
                with operation_budget(seconds=90) as inner:
                    self.assertEqual(inner.deadline,140)
                with patch('kumc_agent.utils.operation_budget.time.monotonic',return_value=141):
                    with self.assertRaises(BudgetExceeded): outer.remaining()
        self.assertIsNone(current_budget())
        token=CancellationToken()
        with operation_budget(seconds=40,parent=token) as budget:
            token.cancel()
            with self.assertRaises(OperationCancelled): budget.wait(0.1)

    def test_gemini_http_timeout_and_no_hash_fallback_inside_budget(self):
        from kumc_agent.infra.embeddings.gemini import GeminiEmbedder, _gemini_embed_config
        with operation_budget(seconds=30):
            config=_gemini_embed_config(task_type='RETRIEVAL_QUERY',dimensions=256)
            self.assertLessEqual(config.http_options.timeout,30000)
            self.assertEqual(config.http_options.retry_options.attempts,1)
            with patch('kumc_agent.infra.embeddings.gemini._gemini_embedding_client',return_value=None):
                embedder=GeminiEmbedder(api_key='',model_name='model')
                with self.assertRaises(RuntimeError): embedder.embed_query('question')


if __name__=='__main__': unittest.main()
