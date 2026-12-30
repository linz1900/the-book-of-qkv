"""Section 19.1. Keep the answer key fixed when altering the shown evidence."""
from dataclasses import dataclass, replace
import unittest
from solution import QUESTION


@dataclass(frozen=True)
class Record:
    line: int
    station: str
    service: str
    platform: int | None


ROW = Record(17, *QUESTION, 3)
DECOYS = [Record(i + 1, QUESTION[0], f"S{i}", 6) for i in range(6)]


def top_five(records):
    def matches(r):
        return (r.station == QUESTION[0]) + (r.service == QUESTION[1])
    return sorted(records, key=matches, reverse=True)[:5]


def answer(shown, *, follow):
    match = next((r for r in shown if (r.station, r.service) == QUESTION), None)
    value = 3
    if follow and match and match.platform is not None:
        value = match.platform
    cited = match.line if match else None
    supported = bool(match and value == match.platform)
    return value, cited, value == ROW.platform, supported


class LineSeventeen(unittest.TestCase):
    def test_correct_and_supported_are_distinct(self):
        retrieved = top_five([*DECOYS, ROW])
        self.assertEqual(retrieved, [ROW, *DECOYS[:4]])
        for follow in (False, True):
            self.assertEqual(answer([], follow=follow), (3, None, True, False))
            for shown in (retrieved, [ROW]):
                self.assertEqual(answer(shown, follow=follow), (3, 17, True, True))
        conflict = [replace(ROW, platform=8)]
        self.assertEqual(answer(conflict, follow=True), (8, 17, False, True))
        self.assertEqual(answer(conflict, follow=False), (3, 17, True, False))

    def test_lost_field_and_missed_document(self):
        retrieved = top_five([*DECOYS, ROW])
        assembled = [replace(r, platform=None) for r in retrieved]
        self.assertEqual(answer(assembled, follow=True), (3, 17, True, False))
        self.assertEqual(answer(top_five(DECOYS), follow=True), (3, None, True, False))


if __name__ == "__main__":
    unittest.main()
