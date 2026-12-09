"""小 ET 实验：推理可续跑、表头不符拒绝、阈值扫描与连通块分析的计数正确（CPU）。"""
import contextlib
import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import importlib.util
import unittest
import test_brats_relation_probe as probe_tests  # 只借用夹具；不直接导入类，免得其测试被重复收集

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('brats_small_et', ROOT / 'scripts/brats_small_et.py')
small = importlib.util.module_from_spec(spec)
spec.loader.exec_module(small)


class SmallETTests(unittest.TestCase):
    def setUp(self):
        # 借用关系探针测试的夹具：合成 NIfTI 数据集与带 checkpoint 的 run 目录
        self.fixture = probe_tests.CommandLineTests('test_refusals_before_inference')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root, self.cases, self.make_run = self.fixture.root, self.fixture.cases, self.fixture.make_run
        torch.set_num_threads(2)

    def call(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = small.main(list(map(str, args)))
        return status, out.getvalue(), err.getvalue()

    def test_predict_resume_refuse_and_analyze(self):
        run = self.make_run('fold', variant='no_relation', ledger={self.cases[1]: [.5, None, .25]})
        output = self.root / 'small_et'
        command = ('run', '--run', run, '--output', output, '--device', 'cpu', '--threads', 2, '--checkpoint-name', 'best-dev.ckpt')
        status, out, err = self.call(*command, '--max-cases', 1)
        self.assertEqual(status, 0, err)
        self.assertEqual(len(list((output / 'cases').glob('*.npz'))), 1)
        self.assertIn('WARNING: only 1/2 cases', out)
        status, out, err = self.call(*command)  # 续跑：只补剩下的一例
        self.assertEqual(status, 0, err)
        self.assertEqual(sorted(p.stem for p in (output / 'cases').glob('*.npz')), self.cases[1:])
        self.assertNotIn('WARNING', out)
        for value in ('Pre-flight Checklist', '[Prediction Started]', '[Fold 0/1]', '| Cases      : 2/2', '[DONE] Analyzed 2 cases'):
            self.assertIn(value, out)
        for line in out.splitlines():
            if line.startswith(('====', '----', '[Fold', '[DONE]', '[INFO]')):
                self.assertLessEqual(len(line), 64, line)
        with patch.object(small, 'build_model', side_effect=AssertionError('finished cases must not be predicted again')):
            self.assertEqual(self.call(*command)[0], 0)
        case = small.load_case(output / 'cases' / f'{self.cases[1]}.npz')
        self.assertEqual(case['meta']['ledger_dice'], [.5, None, .25])
        self.assertEqual(case['et_prob'].dtype, np.float32)
        for name in ('summary.txt', 'sweep_cases.csv', 'components.csv', 'case_thresholds.csv'):
            self.assertTrue((output / name).exists(), name)
        other = self.make_run('other', variant='no_relation')
        status, _, err = self.call('run', '--run', other, '--output', output, '--device', 'cpu', '--checkpoint-name', 'best-dev.ckpt')
        self.assertEqual(status, 2)
        self.assertIn('existing output', err)

    def test_sweep_thresholds_and_blocks(self):
        shape = (12, 12, 12)
        prob = np.zeros(shape, np.float32)
        prob[2:4, 2:4, 2:4] = .3      # 真小 ET：只有阈值降到 0.3 以下才能找回
        prob[8:10, 8:10, 8:10] = .6   # 误报块
        label = np.zeros(shape, np.int64)
        label[1:5, 1:5, 1:5] = 2
        label[2:4, 2:4, 2:4] = 3      # ET 8 体素（小 ET）
        image = np.ones((4, *shape), np.float32)
        image[1][2:4, 2:4, 2:4] = 3.0
        path = self.root / 'case.npz'
        wt = label > 0
        small.save_atomic(path, et_prob=prob.astype(np.float16), wt05=np.packbits(wt), tc05=np.packbits(np.zeros(shape, bool)),
                          shape=np.array(shape), meta=np.frombuffer(json.dumps(dict(case_id='c', fold=0, dice_05=[1, None, 0],
                                                                                    ledger_dice=None)).encode(), dtype=np.uint8))
        sample = type('S', (), dict(image=torch.from_numpy(image), label=torch.from_numpy(label)))
        result = small.analyze_case(path, lambda meta: sample)
        sweep = {r['threshold']: r for r in result['sweep']}
        self.assertEqual(result['threshold']['category'], 'small_et')
        self.assertFalse(sweep[0.5]['detected'])
        self.assertTrue(sweep[0.3]['detected'])
        self.assertEqual(sweep[0.5]['fp_voxels'], 8)
        self.assertAlmostEqual(result['threshold']['max_prob_in_gt_et'], .3, places=3)
        blocks = {(r['level'], r['true_block']): r for r in result['components']}
        self.assertEqual(sorted(blocks), [(0.05, False), (0.05, True), (0.2, False), (0.2, True), (0.5, False)])
        self.assertEqual(blocks[(0.2, True)]['voxels'], 8)
        self.assertAlmostEqual(blocks[(0.2, True)]['z_T1ce'], 3.0)
        self.assertEqual(blocks[(0.2, False)]['frac_in_pred_wt'], 0.0)
        self.assertEqual(small.auc([3, 4], [1, 2]), 1.0)
        self.assertEqual(small.auc([1], [1]), .5)
