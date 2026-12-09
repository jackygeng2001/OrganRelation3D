"""腹部位置图实验：全部阶段在合成 CT 上跑通；中断续跑与不中断逐位一致；评估分类正确（CPU）。"""
import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import nibabel as nib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('abdomen_location_prior', ROOT / 'scripts/abdomen_location_prior.py')
exp = importlib.util.module_from_spec(spec)
sys.modules['abdomen_location_prior'] = exp  # 多进程重采样需要能按名字找到模块
spec.loader.exec_module(exp)


def write_case(folder, split, number, rng):
    shape = (20, 20, 8)  # x, y, z；间距 3×3×6 mm，重采样后为 40×40×16
    label = np.zeros(shape, np.uint8)
    label[2:9, 2:16, 1:7] = 6     # 肝
    label[11:17, 4:10, 2:6] = 7   # 胃
    label[12:17, 12:17, 2:6] = 1  # 脾
    label[9:12, 9:13, 3:5] = 10   # 胰腺
    if number % 3:
        label[6:8, 15:17, 3:5] = 4  # 胆囊（每三例缺一个）
    hu = rng.normal(0, 20, shape).astype(np.float32) + np.where(label > 0, 60 + 10 * label, -100)
    affine = np.diag([3.0, 3.0, 6.0, 1.0])
    for kind, array in (('images', hu), ('labels', label)):
        path = folder / f'{kind}{split}'
        path.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(array, affine), str(path / f'amos_{number:04d}.nii.gz'))


class AbdomenTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        rng = np.random.default_rng(0)
        for n in range(1, 7):
            write_case(self.root / 'amos', 'Tr', n, rng)
        write_case(self.root / 'amos', 'Tr', 507, rng)  # MRI 编号，必须被排除
        for n in range(11, 14):
            write_case(self.root / 'amos', 'Va', n, rng)
        cfg = json.loads(exp.CONFIG.read_text())
        cfg.update(patch_zyx=[8, 16, 16], batch_size=2,
                   network=dict(channels=[4, 8], strides=[2], num_res_units=0),
                   anchor=dict(epochs=2, iterations_per_epoch=2, folds=2), target=dict(epochs=2, iterations_per_epoch=2))
        self.config = self.root / 'config.json'
        self.config.write_text(json.dumps(cfg))

    def call(self, work, *extra):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = exp.main(['run', '--data-root', str(self.root / 'amos'), '--work-dir', str(work), '--config', str(self.config),
                               '--device', 'cpu', '--threads', '2', '--workers', '2', *map(str, extra)])
        return status, out.getvalue(), err.getvalue()

    def test_all_stages_resume_and_summary(self):
        whole, broken = self.root / 'whole', self.root / 'broken'
        status, out, err = self.call(whole)
        self.assertEqual(status, 0, err)
        splits = json.loads((whole / 'data' / 'done.json').read_text())['splits']
        self.assertEqual(len(splits['train']), 6)
        self.assertEqual(len(splits['test']), 3)
        self.assertNotIn('amos_0507', splits['train'])
        image = np.load(whole / 'data' / 'amos_0001.npz')['image']
        self.assertEqual(image.shape, (16, 40, 40))
        self.assertTrue(0 <= image.min() and image.max() <= 1)
        priors = sorted(p.stem for p in (whole / 'prior_predicted').glob('amos_*.npz'))
        self.assertEqual(priors, sorted(splits['train'] + splits['test']))  # 训练病例来自五折交叉预测
        folds = json.loads((whole / 'prior_predicted' / 'folds.json').read_text())['folds']
        self.assertEqual(sorted(sum(folds, [])), sorted(splits['train']))
        for group in ('G1', 'G1b', 'G2', 'G3'):
            self.assertEqual(len(list((whole / 'predictions' / group).glob('*.npz'))), 3, group)
        # 终端输出与主训练同一格式：检查清单、64 列每轮报告与结束块
        for value in ('Pre-flight Checklist', '[INFO] Run        : abdomen_location_prior / anchor_fold0',
                      '[Training Started]', '[Epoch 001/002] | Train Loss :', '| Model      : G3',
                      '[INFO] No validation; the last epoch is used', '[DONE] Reached the maximum of 2 epochs',
                      '[DONE] Predicted 3 cases', '[DONE] Evaluated 3 test cases'):
            self.assertIn(value, out)
        blocks = [line for line in out.splitlines() if line.startswith(('====', '----', '[Epoch', '[DONE]', '[INFO]'))]
        self.assertTrue(blocks)
        for line in blocks:
            self.assertLessEqual(len(line), 64, line)
            if line.startswith(('====', '----', '[Epoch', '[DONE]')):
                self.assertEqual(len(line), 64, line)
        text = (whole / 'results' / 'summary.txt').read_text()
        for value in ('== pancreas', '== gallbladder', 'G2 vs G1: rescued', 'G3 vs G1', 'G1b vs G1',
                      '== predicted neighbour maps', 'train  ', 'test   '):
            self.assertIn(value, text)
        with (whole / 'results' / 'anchor_quality.csv').open() as stream:
            anchor = list(csv.DictReader(stream))
        self.assertEqual(len(anchor), 9)  # 6 个训练病例 + 3 个测试病例
        self.assertEqual({r['split'] for r in anchor}, {'train', 'test'})
        for r in anchor:
            for organ in ('liver', 'stomach', 'spleen'):
                if r[f'{organ}_dice']:
                    self.assertTrue(0.0 <= float(r[f'{organ}_dice']) <= 1.0)
        # 中断续跑：第一个锚点模型只训练 1 轮就停，再执行同一条命令补完，结果与不中断逐位一致
        status, _, err = self.call(broken, '--stop-after-epochs', 1)
        self.assertEqual(status, 0, err)
        self.assertFalse((broken / 'results').exists())
        self.assertEqual(self.call(broken)[0], 0)
        for model in ('anchor_fold0', 'anchor_full', 'G2', 'G3'):
            a = torch.load(whole / 'models' / model / 'final.pt', weights_only=False)['model']
            b = torch.load(broken / 'models' / model / 'final.pt', weights_only=False)['model']
            for key in a:
                self.assertTrue(torch.equal(a[key], b[key]), (model, key))
        self.assertEqual((whole / 'results' / 'summary.txt').read_text(), (broken / 'results' / 'summary.txt').read_text())
        # 再执行一次：全部跳过，结果不变
        before = (whole / 'results' / 'cases.csv').read_text()
        self.assertEqual(self.call(whole)[0], 0)
        self.assertEqual((whole / 'results' / 'cases.csv').read_text(), before)
        # 换了配置不得续写同一工作目录
        cfg = json.loads(self.config.read_text()); cfg['seeds']['main'] += 1
        self.config.write_text(json.dumps(cfg))
        status, _, err = self.call(whole)
        self.assertEqual(status, 2)
        self.assertIn('another config', err)

    def test_failure_classes(self):
        gt = np.zeros((4, 4, 4), bool); gt[1:3, 1:3, 1:3] = True
        empty = np.zeros_like(gt)
        far = np.zeros_like(gt); far[0, 0, 0] = True
        half = np.zeros_like(gt); half[1, 1:3, 1:3] = True; half[3, :, 3] = True; half[0, :, 0] = True
        self.assertEqual(exp.classify(empty, empty, .5), ('absent_ok', None))
        self.assertEqual(exp.classify(far, empty, .5), ('false_positive', 0.0))
        self.assertEqual(exp.classify(empty, gt, .5), ('missed', 0.0))
        self.assertEqual(exp.classify(far, gt, .5)[0], 'wrong_location')
        self.assertEqual(exp.classify(gt, gt, .5), ('ok', 1.0))
        self.assertEqual(exp.classify(half, gt, .5)[0], 'low_dice')
        self.assertAlmostEqual(exp.centroid_error_mm(gt, gt, [3, 1.5, 1.5]), 0.0)


if __name__ == '__main__':
    unittest.main()
