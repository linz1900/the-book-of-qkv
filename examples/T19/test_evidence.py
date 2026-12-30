import unittest

from solution import CONFLICT, GOLD, MODES, run


class Evidence(unittest.TestCase):
    def test_correct_without_support(self):
        r = run("none")
        self.assertTrue(r.correct)
        self.assertFalse(r.supported)
        self.assertEqual(r.shown, ())

    def test_retrieval_and_truncation(self):
        self.assertEqual(run("retrieve").retrieved, (GOLD,))
        r = run("retrieve", keep=False)
        self.assertEqual(r.retrieved, (GOLD,))
        self.assertFalse(r.shown)
        self.assertFalse(r.supported)
        self.assertEqual(run("retrieve", corpus=()).retrieved, ())
        r = run("retrieve", corpus=(("Blue", "S3", "4"),))
        self.assertTrue(r.correct)
        self.assertFalse(r.supported)

    def test_support_and_use_are_separate(self):
        self.assertTrue(run("oracle", follow=False).supported)
        r = run("conflict")
        self.assertEqual(r.shown, (CONFLICT,))
        self.assertTrue(r.supported)
        self.assertFalse(r.correct)
        without = run("conflict", follow=False)
        self.assertTrue(without.correct)
        self.assertFalse(without.supported)

    def test_paired_prompt_budget(self):
        for mode in MODES:
            r, s = run(mode), run(mode, demo=True)
            self.assertEqual((len(r.prompt), len(s.prompt)), (8, 8))
            self.assertEqual(r.prompt[3:], s.prompt[3:])
            self.assertTrue(r.answer.isdigit())
            self.assertEqual(s.answer, "P-" + r.answer)
            self.assertEqual(r.correct, s.correct)
            self.assertEqual(r.supported, s.supported)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            run("invalid")
        with self.assertRaises(TypeError):
            run("oracle", keep=1)
        with self.assertRaises(ValueError):
            run("retrieve", corpus=[("short",)])


if __name__ == "__main__":
    unittest.main()

