from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
import unittest

from kumc_agent.domain.models.answer import Answer
from kumc_agent.domain.models.chunk import Chunk
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.domain.models.routing import RoutingDecision
from kumc_agent.domain.models.source import Source
from kumc_agent.features.rag.components.generation import _drive_url_from_metadata
from kumc_agent.features.rag.components.retrieval import RetrievalResult
from kumc_agent.features.rag.query_resolution import resolve_retrieval_query
from kumc_agent.features.rag.service import RagService
from kumc_agent.frontends.discord.app import _conversation_scope
from tests.unit.test_rag_history_regression import _rag_config
from kumc_agent.usecases.chat.entry import ChatEntryRequest, ChatEntryUsecase
from tests.unit.test_chat_entry_usecase import _FakeChatUsecase, _OpenClawSuccessClient


class QueryResolutionTests(unittest.TestCase):
    def test_native_citations_use_broker_uri_even_when_model_changes_digits(self):
        entry=ChatEntryUsecase(chat_usecase=_FakeChatUsecase(),openclaw_client=_OpenClawSuccessClient())
        good='https://discord.com/channels/1/2/345'
        bad='https://discord.com/channels/1/2/346'
        canonical=Source('source:1','confirmed',good)
        answer=entry._to_answer('リンク '+bad,payload={'sources':[{'id':'source:1','label':'invented','uri':bad}]},
            session_id='test',append_sources_to_response=True,verified_sources=(canonical,))
        self.assertEqual(answer.sources,[canonical]);self.assertNotIn(bad,answer.text)
        self.assertEqual(answer.metadata['canonical_source_repairs'],1)

    def test_native_unverified_protected_citation_is_dropped_without_trusting_label(self):
        entry=ChatEntryUsecase(chat_usecase=_FakeChatUsecase(),openclaw_client=_OpenClawSuccessClient())
        bad='https://drive.google.com/file/d/unknown/view'
        answer=entry._to_answer('資料 '+bad,payload={'sources':[{'id':'invented','label':bad,'uri':bad}]},
            session_id='test',append_sources_to_response=True,verified_sources=())
        self.assertEqual(answer.sources,[]);self.assertNotIn(bad,answer.text)
        self.assertEqual(answer.metadata['unverified_source_drops'],1)

    def test_worker_rewrite_cannot_replace_user_conditions_in_generation(self):
        from unittest.mock import Mock
        from kumc_agent.usecases.chat.answer import ChatAnswerUsecase, ChatRequest
        chunk = Chunk('a','d','素材の所在',0,{'source_type':'hatenablog','access_scope':{'visibility':'public'}})
        router=Mock(route=Mock(return_value=RoutingDecision('rag')))
        retrieval=SimpleNamespace(retrieve=Mock(return_value=RetrievalResult(chunks=(chunk,),query_vector=None,snapshot=None)),
                                  reorder_with_mmr=lambda **kwargs:kwargs['chunks'])
        generation=SimpleNamespace(generate_rag_answer=Mock(return_value=Answer('answer','rag')),
                                   _chunk_to_context=lambda chunk:chunk.text)
        service=RagService(config=replace(_rag_config(),parent_doc_enabled=False),router=router,
                           retrieval=retrieval,generation=generation,reranker=None)
        original='2026年の資料は2025年のものを再利用しました。リンクは？'
        usecase=ChatAnswerUsecase(rag_service=service)
        usecase.execute(ChatRequest(query='2025年の資料リンク',original_user_query=original,
                                    access_context=AccessContext(),disable_history=True))
        self.assertEqual(router.route.call_args.args[0],original)
        self.assertEqual(retrieval.retrieve.call_args.args[0],'2025年の資料リンク')
        self.assertEqual(generation.generate_rag_answer.call_args.kwargs['query'],original)

    def test_retained_answers_do_not_cross_permission_changes_or_native_sessions(self):
        client = _OpenClawSuccessClient()
        entry = ChatEntryUsecase(chat_usecase=_FakeChatUsecase(), openclaw_client=client)
        access = AccessContext(user_id="u", guild_id="g", channel_id="c", is_admin=True)
        entry.execute(ChatEntryRequest(query="資料は？", access_context=access, history_scope="shared"))
        first_session = client.last_session_id
        entry.execute(ChatEntryRequest(query="リンクは？", access_context=access, history_scope="shared"))
        self.assertTrue(client.user_contexts[-1]["routing_history"])
        self.assertNotEqual(first_session, client.last_session_id)
        entry.execute(ChatEntryRequest(query="リンクは？", access_context=replace(access, is_admin=False),
                                       history_scope="shared"))
        self.assertEqual(client.user_contexts[-1]["routing_history"], [])

    def test_source_revision_and_index_change_invalidate_history_scope(self):
        revision = ["active"]
        retrieval = SimpleNamespace(active_snapshot=SimpleNamespace(manifest_sha256="index1"))
        lifecycle = SimpleNamespace(history_revision=lambda: revision[0])
        service = RagService(config=_rag_config(), router=None, retrieval=retrieval, generation=None,
                             reranker=None, discord_source_status=lifecycle)
        access = AccessContext(user_id="u")
        before = service.conversation_scope("conversation", access)
        revision[0] = "permission-lost"
        after = service.conversation_scope("conversation", access)
        self.assertNotEqual(before, after)
        retrieval.active_snapshot.manifest_sha256 = "index2"
        self.assertNotEqual(after, service.conversation_scope("conversation", access))

    def test_rewrite_requires_history_and_does_not_drop_explicit_year(self):
        decision = RoutingDecision("rag", use_additional_memory=True,
                                   standalone_query="2025年の11月祭の会場図のリンク")
        def resolve(query="リンク出して", history=("history",), enabled=True):
            return resolve_retrieval_query(query=query, decision=decision, history=history, enabled=enabled)
        self.assertEqual(resolve(), decision.standalone_query)
        self.assertEqual(resolve(history=[]), "リンク出して")
        self.assertEqual(resolve(enabled=False), "リンク出して")
        self.assertEqual(resolve(query="2026年の方です"), "2026年の方です")

    def test_search_uses_resolved_query_and_generation_keeps_original_and_history(self):
        queries, generations = [], []
        chunk = Chunk("a", "d", "2025年の会場図", 0,
                      {"source_type": "hatenablog", "access_scope": {"visibility": "public"}})
        history = [("2025年の会場図は？", "資料があります", ["https://drive.google.com/file/d/map/view"])]
        decision = RoutingDecision("rag", use_additional_memory=True, standalone_query="2025年の会場図のリンク")

        class Retrieval:
            def retrieve(self, query, **kwargs):
                queries.append(query)
                return RetrievalResult(chunks=(chunk,), query_vector=None, snapshot=None)
            def reorder_with_mmr(self, **kwargs):
                return kwargs["chunks"]
        class Generation:
            def generate_rag_answer(self, **kwargs):
                generations.append(kwargs)
                return Answer(text="リンク", route="rag")
        service = RagService(config=replace(_rag_config(), parent_doc_enabled=False),
                             router=SimpleNamespace(route=lambda *args, **kwargs: decision),
                             retrieval=Retrieval(), generation=Generation(), reranker=None)
        service.answer(query="リンク出して", access_context=AccessContext(), disable_history=True,
                       routing_history_override=history, generation_history_override=history)
        self.assertEqual(queries, [decision.standalone_query])
        self.assertEqual(generations[0]["query"], "リンク出して")
        self.assertEqual(generations[0]["history"], history)

    def test_native_and_binary_drive_urls_and_verified_web_link(self):
        for mime, expected in {
            "application/pdf": "https://drive.google.com/file/d/file/view",
            "image/png": "https://drive.google.com/file/d/file/view",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "https://drive.google.com/file/d/file/view",
            "application/vnd.google-apps.document": "https://docs.google.com/document/d/file/",
            "application/vnd.google-apps.spreadsheet": "https://docs.google.com/spreadsheets/d/file/",
            "application/vnd.google-apps.presentation": "https://docs.google.com/presentation/d/file/",
        }.items():
            with self.subTest(mime=mime):
                self.assertEqual(_drive_url_from_metadata({"drive_file_id": "file", "drive_mime_type": mime}), expected)
        link = "https://docs.google.com/spreadsheets/d/file/edit#gid=3"
        self.assertEqual(_drive_url_from_metadata({"drive_file_id": "file", "drive_web_view_link": link}), link)
        self.assertEqual(_drive_url_from_metadata({"drive_file_id": "file", "drive_web_view_link": "https://other.example/file"}),
                         "https://drive.google.com/file/d/file/view")

    def test_conversation_scopes_separate_users_channels_threads_and_guilds(self):
        scopes = []
        for guild, channel, parent, user in ((1, 10, None, 2), (1, 10, None, 3), (1, 11, None, 2),
                                              (1, 20, 10, 2), (1, 21, 10, 2), (2, 10, None, 2)):
            message = SimpleNamespace(guild=SimpleNamespace(id=guild),
                                      channel=SimpleNamespace(id=channel, parent_id=parent),
                                      author=SimpleNamespace(id=user, roles=[]))
            scopes.append(_conversation_scope(message))
        self.assertEqual(len(scopes), len(set(scopes)))
