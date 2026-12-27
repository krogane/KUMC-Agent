from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import yaml

from kumc_agent.domain.cancellation import CancellationToken, OperationCancelled
from kumc_agent.domain.models.answer import Answer
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.frontends.canary.server import CanaryServer, CanaryService
from kumc_agent.frontends.discord.canary import CanaryChatEntry
from kumc_agent.usecases.chat.entry import ChatEntryRequest
from kumc_agent.utils.evaluation_budget import EvaluationHalted


class SearchCanaryTests(unittest.TestCase):
    def setUp(self):
        # macOS AF_UNIX paths have a short length limit.
        self.tmp = tempfile.TemporaryDirectory(prefix='kc-', dir='/tmp')
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.path = self.base/'configs/ops/search_canary.yaml'
        self.path.parent.mkdir(parents=True)
        self.settings = {'enabled': True, 'guild_id':'123', 'channel_id':'456',
            'socket_path':'worker.sock', 'stop_file':'STOP', 'state_file':'state.json',
            'expires_at':(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat(),
            'max_requests':3, 'max_request_bytes':65536, 'timeout_seconds':3,
            'history_namespace':'trial'}
        self.save()
        self.access = AccessContext(user_id='7',guild_id='123',channel_id='456')
        self.request = ChatEntryRequest(query='question',access_context=self.access,history_scope='unsafe-old-key')
        self.baseline = Mock(execute=Mock(return_value=Answer('old','baseline')))
        self.bridge = CanaryChatEntry(self.baseline,base_dir=self.base)
        self.entry = Mock(execute=Mock(return_value=Answer('candidate','openclaw')))
        self.budget = Mock(check=Mock(return_value=None))
        self.service = CanaryService(SimpleNamespace(chat_entry=self.entry),base=self.base,budget=self.budget)

    def save(self):
        self.path.write_text(yaml.safe_dump(self.settings))

    def payload(self, **extra):
        return {'request_id':'a'*32,'query':'question','access_context':self.access.as_dict(),
                'question_time':datetime.now(timezone.utc).isoformat(), **extra}

    def start_server(self):
        server = CanaryServer(str(self.base/'worker.sock'),self.service)
        thread = threading.Thread(target=server.serve_forever,kwargs={'poll_interval':0.05},daemon=True)
        thread.start()
        def close():
            server.shutdown();server.server_close();thread.join(timeout=2)
        self.addCleanup(close)
        return server

    def test_only_exact_guild_channel_and_no_thread_are_routed(self):
        for access in (replace(self.access,guild_id='999'),replace(self.access,channel_id='999'),
                       replace(self.access,thread_id='888'),replace(self.access,user_id='')):
            with self.subTest(access=access):
                self.assertEqual(self.bridge.execute(replace(self.request,access_context=access)).route,'baseline')
        self.assertEqual(self.baseline.execute.call_count,4)

    def test_missing_configuration_preserves_baseline(self):
        self.path.unlink()
        self.assertEqual(self.bridge.execute(self.request).route,'baseline')

    def test_disabled_expired_stopped_or_missing_worker_never_falls_back(self):
        for change in ({'enabled':False},{'expires_at':'2000-01-01T00:00:00Z'},{}):
            original=dict(self.settings);self.settings.update(change);self.save()
            self.assertEqual(self.bridge.execute(self.request).route,'canary_stopped')
            self.settings=original
        self.save();(self.base/'STOP').write_text('operator stop')
        self.assertEqual(self.bridge.execute(self.request).route,'canary_stopped')
        self.baseline.execute.assert_not_called()

    def test_socket_roundtrip_preserves_identity_and_separates_old_history(self):
        self.start_server()
        answer=self.bridge.execute(replace(self.request,routing_history_override=('OLD',),
            generation_history_override=('OLD',),force_fast_mode=True))
        self.assertEqual(answer.text,'candidate')
        forwarded=self.entry.execute.call_args.args[0]
        self.assertEqual(forwarded.access_context,self.access)
        self.assertEqual(forwarded.history_scope,'trial:guild:123:channel:456:user:7')
        self.assertIsNone(forwarded.routing_history_override)
        self.assertIsNone(forwarded.generation_history_override)
        self.assertTrue(forwarded.force_fast_mode)
        self.assertEqual((self.base/'worker.sock').stat().st_mode & 0o777,0o600)
        self.assertEqual(answer.metadata['search_canary'],'trial')
        self.baseline.execute.assert_not_called()

    def test_worker_rechecks_target_and_does_not_elevate_permissions(self):
        denied=self.payload(access_context=replace(self.access,channel_id='other').as_dict())
        self.assertEqual(self.service.execute(denied,CancellationToken()).route,'canary_stopped')
        self.entry.execute.assert_not_called()
        self.service.execute(self.payload(),CancellationToken())
        self.assertFalse(self.entry.execute.call_args.args[0].access_context.is_admin)

    def test_user_scopes_do_not_mix(self):
        self.service.execute(self.payload(),CancellationToken())
        first=self.entry.execute.call_args.args[0].history_scope
        self.service.execute(self.payload(access_context=replace(self.access,user_id='8').as_dict()),CancellationToken())
        second=self.entry.execute.call_args.args[0].history_scope
        self.assertNotEqual(first,second)

    def test_request_count_survives_restart_and_stops_at_limit(self):
        self.settings['max_requests']=1;self.save()
        self.service.execute(self.payload(),CancellationToken())
        restarted=CanaryService(SimpleNamespace(chat_entry=self.entry),base=self.base,budget=self.budget)
        self.assertEqual(restarted.execute(self.payload(),CancellationToken()).route,'canary_stopped')
        self.assertEqual(self.entry.execute.call_count,1)
        self.assertTrue((self.base/'STOP').exists())

    def test_budget_stop_blocks_before_runtime(self):
        self.budget.check.side_effect=EvaluationHalted('limit')
        self.assertEqual(self.service.execute(self.payload(),CancellationToken()).route,'canary_stopped')
        self.entry.execute.assert_not_called()
        self.assertTrue((self.base/'STOP').exists())

    def test_native_fallback_is_not_delivered_and_stops_worker(self):
        self.entry.execute.return_value=Answer('fallback','rag',metadata={'openclaw_fallback':True})
        answer=self.service.execute(self.payload(),CancellationToken())
        self.assertEqual(answer.route,'canary_stopped')
        self.assertNotIn('fallback',answer.text)
        self.assertTrue((self.base/'STOP').exists())

    def test_parallel_request_is_rejected_without_spending(self):
        with self.service.lock:
            answer=self.service.execute(self.payload(),CancellationToken())
        self.assertEqual(answer.metadata['canary_stop_reason'],'busy')
        self.entry.execute.assert_not_called()
        self.budget.check.assert_not_called()

    def test_client_cancellation_disconnects_and_cancels_worker(self):
        entered=threading.Event();cancelled=threading.Event()
        def execute(request):
            entered.set()
            if request.cancel_token.wait(2):
                cancelled.set()
            request.cancel_token.raise_if_cancelled()
            return Answer('late','openclaw')
        self.entry.execute.side_effect=execute
        self.start_server();token=CancellationToken()
        def trigger():
            entered.wait(1);token.cancel()
        thread=threading.Thread(target=trigger);thread.start()
        with self.assertRaises(OperationCancelled):
            self.bridge.execute(replace(self.request,cancel_token=token))
        thread.join(timeout=2)
        self.assertTrue(cancelled.wait(2))
        self.baseline.execute.assert_not_called()

    def test_stop_during_generation_suppresses_answer(self):
        def execute(request):
            (self.base/'STOP').write_text('manual stop')
            return Answer('private answer','openclaw')
        self.entry.execute.side_effect=execute
        with self.assertRaises(OperationCancelled):
            self.service.execute(self.payload(),CancellationToken())
        self.assertFalse(self.service.answer_path.exists())


if __name__=='__main__':
    unittest.main()
