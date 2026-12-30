import unittest
from solution import build,read,allocate,budget


class Bridge(unittest.TestCase):
    def test_lengths(self):
        self.assertEqual([len(build(m)) for m in ("patch","pool","external")],[17,8,6])

    def test_visibility(self):
        self.assertEqual(read(0,[1],[2]),0)
        self.assertEqual(read(2,[1]*4,[2]*9),read(2,[1]*4,[5]*9))
        self.assertNotEqual(read(2,[1],[2],True),read(2,[1],[5],True))
        self.assertAlmostEqual(read(2,[1]*4,[2]*9,True),22/13)
        self.assertAlmostEqual(read(2,[1]*4,[5]*9,True),49/13)
        self.assertEqual(read(5,[1],[5]),5)

    def test_budget(self):
        self.assertEqual(allocate([2,0,1],2),[0,2])
        self.assertEqual(budget(32),(1,3,1))
        self.assertEqual(budget(48),(3,1,1))
        with self.assertRaises(ValueError):
            budget(49)
        with self.assertRaises(ValueError):
            allocate([0,0],1)


if __name__=="__main__":
    unittest.main()
