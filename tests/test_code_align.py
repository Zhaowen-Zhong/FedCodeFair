"""单测：对齐后码号 remap（2026-12-20，芮老师反馈 #1）。

可直接跑（只依赖 numpy）:
    python tests/test_code_align.py

核心小例子：ref = [A, B, C]，客户端本地中心顺序是 [C, A, B]
（local k -> ref order[k] = [2, 0, 1]）。某用户本地码 [0, 1, 2]
旧逻辑拿它去查新码本会得到 A,B,C（全错）；remap 后应为 [2, 0, 1] -> C,A,B（正确）。
"""
import importlib.util
import pathlib
import unittest

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    'code_align', _HERE / 'flalgorithm' / 'code_align.py')
code_align = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(code_align)

remap_user_codes = code_align.remap_user_codes
order_is_identity = code_align.order_is_identity


def greedy_match(local, ref):
    """与 rqfedrec.RQFedRec._hungarian_match 同语义的 numpy 版本（local k -> ref j）。"""
    d = ((local[:, None, :] - ref[None, :, :]) ** 2).sum(-1)
    used = np.zeros(len(ref), dtype=bool)
    order = np.zeros(len(local), dtype=np.int64)
    for k in range(len(local)):
        row = d[k].copy()
        row[used] = np.inf
        j = int(row.argmin())
        order[k] = j
        used[j] = True
    return order


class TestCodeRemap(unittest.TestCase):
    def setUp(self):
        # ref 三个中心（名字 A/B/C 只是方便看）
        self.ref = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]], dtype=np.float32)  # A,B,C
        # 客户端本地中心 = [C, A, B]（等于 ref[[2,0,1]]）
        self.local = self.ref[[2, 0, 1]].copy()

    def test_swapped_two_codes_small_example(self):
        order = greedy_match(self.local, self.ref)
        np.testing.assert_array_equal(order, np.array([2, 0, 1]))
        # 用户本地码 [0,1,2]：旧逻辑直接查新码本 = A,B,C（错）
        old_codes = np.array([0, 1, 2], dtype=np.int64)
        wrong = self.ref[old_codes]
        self.assertFalse(np.allclose(wrong, self.local[old_codes]))
        # remap 后 = order[old] = [2,0,1]；查 server 码本正好是原来的本地中心
        new_codes, stats = remap_user_codes({0: old_codes}, [order, order, order])
        np.testing.assert_array_equal(new_codes[0], np.array([2, 0, 1]))
        np.testing.assert_allclose(self.ref[new_codes[0]], self.local[old_codes])
        self.assertEqual(stats['users_changed'], 1)
        self.assertEqual(stats['changed_by_level'], [1, 1, 1])

    def test_two_codes_swap_exact(self):
        # 最小的“两个码号互换”：本地 [B, A]，ref [A, B]
        ref2 = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float32)
        local2 = ref2[[1, 0]].copy()
        order = greedy_match(local2, ref2)
        np.testing.assert_array_equal(order, np.array([1, 0]))
        new_codes, stats = remap_user_codes({7: np.array([0, 1])}, [order, order])
        np.testing.assert_array_equal(new_codes[7], np.array([1, 0]))
        self.assertEqual(stats['changed_by_level'], [1, 1])
        self.assertFalse(order_is_identity(order))

    def test_identity_no_change(self):
        order = np.arange(3)
        new_codes, stats = remap_user_codes({0: np.array([0, 1, 2])}, [order, order, order])
        np.testing.assert_array_equal(new_codes[0], np.array([0, 1, 2]))
        self.assertEqual(stats['users_changed'], 0)
        self.assertEqual(stats['changed_by_level'], [0, 0, 0])
        self.assertTrue(order_is_identity(order))

    def test_partial_level_remap(self):
        # 只有第 0 级发生置换，其他级恒等：只改第 0 位
        orders = [np.array([1, 0]), np.arange(2), np.arange(2)]
        new_codes, stats = remap_user_codes(
            {1: np.array([0, 1, 0]), 2: np.array([1, 0, 1])}, orders)
        np.testing.assert_array_equal(new_codes[1], np.array([1, 1, 0]))
        np.testing.assert_array_equal(new_codes[2], np.array([0, 0, 1]))
        self.assertEqual(stats['users_changed'], 2)
        self.assertEqual(stats['changed_by_level'], [2, 0, 0])


if __name__ == '__main__':
    unittest.main()
