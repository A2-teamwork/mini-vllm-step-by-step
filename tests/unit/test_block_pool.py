import unittest

from mini_vllm.block_pool import BlockPool


class PoolTests(unittest.TestCase):
    def check(self, pool, expected):
        self.assertEqual(pool.tables, expected)
        occupied = [block for table in pool.tables.values() for block in table]
        self.assertCountEqual(occupied + list(pool.free), range(pool.num_blocks))

    def test_exclusive_growth_and_reuse(self):
        p = BlockPool(3, 2)
        self.check(p, {})
        for owner, length, tables in [
            ("A", 2, {"A": (0,)}), ("B", 1, {"A": (0,), "B": (1,)}),
            ("A", 3, {"A": (0, 2), "B": (1,)}),
        ]:
            self.assertTrue(p.ensure(owner, length))
            self.check(p, tables)
        self.assertEqual(p.release("B"), (1,))
        self.check(p, {"A": (0, 2)})
        self.assertEqual(p.release("B"), ())
        self.check(p, {"A": (0, 2)})
        self.assertTrue(p.ensure("C", 1))
        self.check(p, {"A": (0, 2), "C": (1,)})
        p.release("A")
        self.check(p, {"C": (1,)})
        p.release("C")
        self.check(p, {})

    def test_failed_growth_is_atomic(self):
        p = BlockPool(3, 2)
        p.ensure("A", 2)
        for owner, length in [("A", 7), ("B", 5)]:
            self.assertFalse(p.ensure(owner, length))
            self.check(p, {"A": (0,)})
            self.assertEqual(list(p.free), [1, 2])
