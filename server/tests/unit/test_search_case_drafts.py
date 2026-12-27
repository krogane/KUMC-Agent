import unittest
from kumc_agent.usecases.eval.build_search_cases import source_group, validate_draft


class SearchCaseDraftTests(unittest.TestCase):
    def test_exported_versions_and_one_channel_stay_in_one_split(self):
        self.assertEqual(source_group({'id':'a','metadata':{'drive_file_path':'25NF/運営マニュアル.pdf'}}),
                         source_group({'id':'b','metadata':{'drive_file_path':'25NF/運営マニュアル.docx'}}))
        self.assertEqual(source_group({'id':'a','metadata':{'guild_id':'g','channel_id':'c'}}),
                         source_group({'id':'b','metadata':{'guild_id':'g','channel_id':'c'}}))

    def test_fabricated_or_changed_quote_cannot_become_usable_gold(self):
        row={'usable':True,'turns':[{'query':'いつ？','expected_answer':'10月30日',
             'support_quotes':['締切は10月30日です。']}]}
        validate_draft(row,source='締切は10月30日です。変更予定です。',category='single')
        with self.assertRaises(ValueError):
            validate_draft(row,source='締切は10月31日です。',category='single')
        with self.assertRaises(ValueError):
            validate_draft(row,source='締切は10月30日です。',category='followup')


if __name__=='__main__':unittest.main()
