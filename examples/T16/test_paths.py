import unittest

from solution import END, advance, beam, index, tree


class Search(unittest.TestCase):
    def test_width_changes_winner(self):
        for width, path, score in ((1, "Ax", .30), (2, "Bx", .36)):
            tokens, p = beam(tree(), width)
            self.assertEqual(tokens, tuple(path))
            self.assertAlmostEqual(p, score)

    def test_live_upper_bound(self):
        rows = {(): {END: .4, "A": .6}, ("A",): {END: .2, "B": .8},
                ("A", "B"): {END: 1.}}
        tokens, p = beam(rows, 1)
        self.assertEqual(tokens, ("A", "B"))
        self.assertAlmostEqual(p, .48)
        self.assertEqual(beam(rows, 1, limit=2)[0], ())

    def test_bad_inputs_and_truncation(self):
        for row in ({END: .4}, {END: float("nan")}, {"x": -.1, END: 1.1}):
            with self.assertRaises(ValueError):
                beam({(): row}, 1)
        for width in (0, -1, True):
            with self.assertRaises(ValueError):
                beam(tree(), width)
        with self.assertRaises(ValueError):
            beam(tree(), 1, limit=2)

    def test_crossing_boundary(self):
        table = index(["7]", "[7]", "[", "77", "]", END])
        self.assertEqual(table[1]["7]"], 3)
        self.assertEqual(table[0]["[7]"], 3)
        self.assertNotIn("77", table[1])
        self.assertNotIn("]", table[1])
        self.assertEqual(table[3], {END: 4})
        self.assertIsNone(advance(1, END))
        self.assertIsNone(advance(1, "٧]"))
        for state, token in ((-1, "["), (4, "x"), (1, "")):
            with self.assertRaises(ValueError):
                advance(state, token)


if __name__ == "__main__":
    unittest.main()
