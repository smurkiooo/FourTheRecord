import unittest

from scripts.codebook_study import choose


class CodebookStudyTests(unittest.TestCase):
    def test_quality_gate_and_fallback_order(self):
        dense = dict(bytes=400, hr20=0.15)
        def select(*rows):
            return choose([dict(k=k, bytes=b, hr20=h) for k,b,h in rows], dense)
        self.assertEqual(select((64, 70, .146), (128, 80, .15)), 64)
        self.assertEqual(select((64, 70, .13), (128, 100, .14), (256, 101, .16)), 128)
        self.assertEqual(select((256, 200, .15), (128, 190, .15), (64, 190, .15)), 64)
