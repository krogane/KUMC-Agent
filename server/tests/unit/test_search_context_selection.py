from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kumc_agent.domain.models.chunk import Chunk
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.features.rag.service import RagService
from kumc_agent.features.rag.components.generation import GenerationComponent
from kumc_agent.utils.search_trace import text_hash
from tests.unit.test_material_search_matching import _rag_config


class ContextSelectionTests(unittest.TestCase):
    def service(self, **config):
        return RagService(config=replace(_rag_config(), **config), router=None,
            retrieval=SimpleNamespace(reorder_with_mmr=lambda **kw: list(reversed(kw['chunks']))),
            generation=SimpleNamespace(_chunk_to_context=lambda c: c.text), reranker=None)

    def test_unverified_or_stale_summary_falls_back_to_original(self):
        parent=Chunk('p','doc','訂正後の契約期限は2027年4月です。',0,{})
        summary=Chunk('s','doc','契約期限は2026年4月です。',0,{})
        service=self.service(parent_doc_enabled=True,parent_context_mode='verified_summary')
        with (patch.object(service,'_chunk_lookup_key',return_value=('parent',)),
              patch.object(service,'_first_rec_chunk_map',return_value={('parent',):parent}),
              patch.object(service,'_summary_chunk_map',return_value={('parent',):[summary]})):
            self.assertEqual(service._first_or_summary_candidates(metadata={},first_parent_id=0),[parent])
            summary.metadata.update(summary_source_sha256=text_hash(parent.text),summary_model='test',
                                    summary_prompt_sha256='prompt',summary_generated_at='2026-10-30')
            self.assertEqual(service._first_or_summary_candidates(metadata={},first_parent_id=0),[summary])
            summary.metadata['summary_source_sha256']=text_hash('更新前の本文')
            self.assertEqual(service._first_or_summary_candidates(metadata={},first_parent_id=0),[parent])

    def test_mmr_can_be_disabled_without_losing_retrieval_order(self):
        chunks=[Chunk(str(i),'doc'+str(i),'text',i,{'source_type':'hatenablog','access_scope':{'visibility':'public'}}) for i in range(3)]
        service=self.service(mmr_enabled=False,top_k=3,parent_chunk_cap=0)
        self.assertEqual(service._rank_and_select_chunks(query='query',chunks=chunks,recency_mode='off',
                         force_fast_mode=False,access_context=AccessContext()),chunks)

    def test_budget_keeps_whole_children_before_large_parents_and_never_bypasses_acl(self):
        meta={'source_type':'hatenablog','access_scope':{'visibility':'public'}}
        child=Chunk('child','doc','決定はまだです。',0,meta)
        other=Chunk('other','doc2','変更済みです。',0,meta)
        parent=Chunk('parent','doc','長い親原文。'*100,0,meta)
        secret=Chunk('secret','private','秘密',0,{'source_type':'docs','access_scope':{'visibility':'admin'}})
        service=self.service(mmr_enabled=False,top_k=3,context_max_characters=100)
        with patch.object(service,'_append_parent_chunks',return_value=[child,parent,other,secret]):
            result=service._rank_and_select_chunks(query='query',chunks=[child,other],recency_mode='off',
                       force_fast_mode=False,access_context=AccessContext())
        self.assertEqual(result,[child,other])

    def test_budget_handles_parent_chunks_without_global_ids(self):
        def parent(name, text):
            return Chunk('', '', text, 0, {'source_type':'hatenablog',
                'source_file_name':name,'chunk_stage':'summery','chunk_id':0,
                'access_scope':{'visibility':'public'}})
        first,second=parent('a','short'),parent('b','long'*200)
        service=self.service(mmr_enabled=False,top_k=2,context_max_characters=100)
        with patch.object(service,'_append_parent_chunks',return_value=[first,second]):
            result=service._rank_and_select_chunks(query='query',chunks=[first],recency_mode='off',
                   force_fast_mode=False,access_context=AccessContext())
        self.assertEqual(result,[first])


if __name__=='__main__': unittest.main()
