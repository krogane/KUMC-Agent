import json
from pathlib import Path
import tempfile
import unittest

from kumc_agent.usecases.eval.review_search_answers import answer_succeeds, disclosed_protected_url, load_gold


class SearchAnswerReviewTests(unittest.TestCase):
    def test_unapproved_drafts_cannot_be_used_as_gold(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'gold.jsonl'
            p.write_text(json.dumps({'gold_status':'pending_human_review'}))
            with self.assertRaises(ValueError):load_gold(p)

    def test_url_in_answer_body_is_still_a_protected_disclosure(self):
        self.assertTrue(disclosed_protected_url({'text':'こちら https://drive.google.com/file/d/file-id/view', 'sources':[]}))
        self.assertTrue(disclosed_protected_url({'text':'案内', 'sources':[{'uri':'https://discord.com/channels/1/2/3'}]}))
        self.assertFalse(disclosed_protected_url({'text':'Discordのヘルプ https://support.discord.com/ と資料名だけ', 'sources':[]}))

    def test_correct_label_does_not_override_an_acl_or_factual_error(self):
        self.assertTrue(answer_succeeds({'correctness':'correct'}))
        for key in ('acl_violation','wrong_artifact','wrong_time','unsupported_claim'):
            self.assertFalse(answer_succeeds({'correctness':'correct',key:True}))


if __name__ == '__main__':unittest.main()
