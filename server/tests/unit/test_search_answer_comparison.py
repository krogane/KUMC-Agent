import unittest

from kumc_agent.usecases.eval.compare_search_answers import compare


def grade(episode, success):
    return dict(episode_id=episode, success=success, elapsed_seconds=1,
                acl_violation=False, wrong_time=False, wrong_artifact=False,
                unsupported_claim=False, needs_review=False, citation_support="supported")


class SearchAnswerComparisonTests(unittest.TestCase):
    def test_followup_turns_count_as_one_paired_episode(self):
        a = {"a-t1": grade("a", True), "a-t2": grade("a", False), "b-t1": grade("b", True)}
        b = {"a-t1": grade("a", True), "a-t2": grade("a", True), "b-t1": grade("b", True)}
        result = compare(a, b)
        self.assertEqual(result["control"]["successful_episodes"], 1)
        self.assertEqual(result["candidate"]["successful_episodes"], 2)
        self.assertEqual(result["episode_delta_percentage_points"], 50)
        self.assertEqual(result["improved_episodes"], ["a"])

    def test_missing_turns_are_not_silently_dropped(self):
        with self.assertRaises(ValueError):
            compare({"a": grade("a", True)}, {})


if __name__ == "__main__":
    unittest.main()
