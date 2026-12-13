import unittest

import torch

from mini_vllm.paged_kv import PagedKV


class KVTests(unittest.TestCase):
    def test_noncontiguous_addresses_and_reuse(self):
        kv = PagedKV(3, 2)
        def write(owner, total, numbers):
            self.assertTrue(kv.pool.ensure(owner, total))
            tensor = torch.tensor(numbers).view(1, -1, 1)
            kv.append(owner, 7, tensor, tensor + 100)

        write("A", 2, [10, 11])
        write("B", 2, [50, 51])
        write("A", 4, [12, 13])
        self.assertEqual(kv.pool.tables, {"A": (0, 2), "B": (1,)})
        for t, address in enumerate([(0, 0), (0, 1), (2, 0), (2, 1)]):
            k, v = kv.read("A", 7, t, t + 1)
            block, offset = address
            self.assertEqual([s[block, 0, offset, 0].item() for s in kv.layers[7]],
                             [10 + t, 110 + t])
            self.assertEqual((k.item(), v.item()), (10 + t, 110 + t))
        self.assertEqual(kv.read("A", 7, 1, 3)[0].flatten().tolist(), [11, 12])
        self.assertEqual(kv.read("B", 7)[1].flatten().tolist(), [150, 151])
        kv.release("B")
        write("C", 1, [80])
        self.assertEqual(kv.pool.tables["C"], (1,))
        self.assertEqual([x.item() for x in kv.read("C", 7)], [80, 180])
        for owner, end in [("C", 2), ("B", 1)]:
            with self.assertRaises(IndexError):
                kv.read(owner, 7, 0, end)
        self.assertEqual(kv.read("A", 7)[0].flatten().tolist(), [10, 11, 12, 13])

    def test_one_write_crosses_blocks_and_layers_have_independent_lengths(self):
        kv = PagedKV(3, 2)
        kv.pool.ensure("A", 1)
        kv.pool.ensure("B", 1)
        kv.pool.ensure("A", 3)
        x = torch.arange(12).reshape(2, 3, 2)
        kv.append("A", 0, x, -x)
        kv.append("A", 1, x[:, :1], -x[:, :1])
        torch.testing.assert_close(kv.read("A", 0)[1], -x)
        with self.assertRaises(IndexError):
            kv.read("A", 1, 0, 2)
        with self.assertRaises(ValueError):
            kv.append("A", 0, x, x)
        self.assertEqual(kv.lengths["A", 0], 3)
