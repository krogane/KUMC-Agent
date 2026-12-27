import json
from pathlib import Path
import tempfile
import unittest

from kumc_agent.usecases.eval.export_search_review import export_forms, render_card, safe_url


def sample(case_id):
    return {"case_id": case_id, "category": "single", "source_title": "資料", "document_id": "doc",
            "source_url": "https://example.com/", "question_time": "2026-10-30T12:00:00+09:00",
            "source_excerpt": "引用の一行目\n引用の二行目", "usable": True,
            "turns": [{"query": "質問", "expected_answer": case_id + "-answer",
                       "support_quotes": ["引用の一行目\n引用の二行目"]}]}


class SearchReviewFormTests(unittest.TestCase):
    def test_source_markup_is_not_executable_and_multiline_quotes_survive(self):
        row = sample("development-1")
        row["source_title"] = '</textarea><script>alert(1)</script>'
        row["source_url"] = 'javascript:alert(1)'
        card = render_card(row)
        self.assertNotIn('<script>', card)
        self.assertNotIn('href="javascript:', card)
        self.assertIn('引用の一行目\n引用の二行目', card)
        self.assertFalse(safe_url('https://user@example.com/'))

    def test_held_out_answers_stay_in_their_form_and_no_review_is_approved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / 'dataset'
            dataset.mkdir()
            (dataset/'manifest.json').write_text(json.dumps({'snapshot_id':'snapshot'}))
            for split in ('development', 'validation', 'sealed'):
                (dataset/split).mkdir()
                (dataset/split/'1.json').write_text(json.dumps(sample(split)))
            summary = export_forms(dataset, root/'forms')
            development = (root/'forms/development.html').read_text()
            self.assertNotIn('sealed-answer', development)
            self.assertNotIn('validation-answer', development)
            self.assertNotIn('sealed-answer', (root/'forms/index.html').read_text())
            self.assertNotIn('value="approved" selected', development)
            self.assertNotIn('class="verified" checked', development)
            self.assertTrue(summary['all_pending_human_review'])
            self.assertEqual(summary['counts']['sealed']['total'], 1)


if __name__ == '__main__':
    unittest.main()
