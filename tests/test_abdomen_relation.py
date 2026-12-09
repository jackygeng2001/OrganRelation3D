"""腹部关系推理四组：全部阶段在合成 CT 上跑通；中断续跑与不中断逐位一致；模型结构与梯度通路（CPU）。"""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
from test_abdomen_location_prior import write_case  # noqa: E402  同一套合成 CT

spec = importlib.util.spec_from_file_location('abdomen_relation', ROOT / 'scripts/abdomen_relation.py')
exp = importlib.util.module_from_spec(spec)
sys.modules['abdomen_relation'] = exp
spec.loader.exec_module(exp)
sys.modules.setdefault('abdomen_location_prior', exp.alp)  # 多进程重采样需要能按名字找到模块


def small_config():
    cfg = json.loads(exp.CONFIG.read_text())
    cfg['model']['rounds'] = 2
    cfg['training']['epochs'] = 2
    return cfg


class AbdomenRelationRunTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        rng = np.random.default_rng(0)
        for n in range(1, 5):
            write_case(self.root / 'amos', 'Tr', n, rng)
        for n in range(11, 14):
            write_case(self.root / 'amos', 'Va', n, rng)
        self.config = self.root / 'config.json'
        self.config.write_text(json.dumps(small_config()))

    def call(self, work, *extra):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = exp.main(['run', '--data-root', str(self.root / 'amos'), '--work-dir', str(work), '--config', str(self.config),
                               '--device', 'cpu', '--threads', '2', '--workers', '2', *map(str, extra)])
        return status, out.getvalue(), err.getvalue()

    def test_all_arms_resume_and_summary(self):
        whole, broken = self.root / 'whole', self.root / 'broken'
        # 两组一个进程、另两组另一个进程（与实际两个终端并行的用法相同）；第一次只有两组时不评估
        status, out, err = self.call(whole, '--arms', 'unet', 'no_relation')
        self.assertEqual(status, 0, err)
        self.assertIn('[INFO] Evaluation waits for all four arms', out)
        self.assertFalse((whole / 'results').exists())
        status, out, err = self.call(whole, '--arms', 'fixed', 'contour')
        self.assertEqual(status, 0, err)
        for value in ('Pre-flight Checklist', '[Training Started]', '| Model      : contour', '[Epoch 002/002]',
                      '[INFO] No validation; the last epoch is used', '[DONE] Reached the maximum of 2 epochs',
                      '[DONE] Predicted 3 cases', '[DONE] Evaluated 3 test cases'):
            self.assertIn(value, out)
        for line in out.splitlines():
            if line.startswith(('====', '----', '[Epoch', '[DONE]', '[INFO]')):
                self.assertLessEqual(len(line), 64, line)
        text = (whole / 'results' / 'summary.txt').read_text()
        for value in ('== Dice per organ', 'contour vs fixed', 'fixed vs no_relation', 'no_relation vs unet',
                      'is the relation used?', 'per-round contour Dice', 'gallbladder absent in'):
            self.assertIn(value, text)
        summary = json.loads((whole / 'results' / 'comparisons.json').read_text())
        self.assertEqual(np.array(summary['contour/round_dice']).shape, (3, 5))  # 粗分割 + 2 轮，5 个器官
        for arm in exp.ARMS:
            self.assertEqual(len(list((whole / 'arms' / arm / 'predictions').glob('*.npz'))), 3, arm)
        # 中断续跑：contour 只训练 1 轮就停，再执行同一条命令补完，权重与不中断逐位一致
        status, _, err = self.call(broken, '--arms', 'contour', '--stop-after-epochs', 1)
        self.assertEqual(status, 0, err)
        self.assertFalse((broken / 'arms' / 'contour' / 'final.pt').exists())
        self.assertEqual(self.call(broken, '--arms', 'contour')[0], 0)
        a = torch.load(whole / 'arms' / 'contour' / 'final.pt', weights_only=False)['model']
        b = torch.load(broken / 'arms' / 'contour' / 'final.pt', weights_only=False)['model']
        for key in a:
            self.assertTrue(torch.equal(a[key], b[key]), key)
        history = (broken / 'arms' / 'contour' / 'history.jsonl').read_text().splitlines()
        self.assertEqual([json.loads(r)['epoch'] for r in history], [1, 2])
        # 再执行一次：全部跳过，结果不变
        before = (whole / 'results' / 'cases.csv').read_text()
        self.assertEqual(self.call(whole, '--arms', 'unet')[0], 0)
        self.assertEqual((whole / 'results' / 'cases.csv').read_text(), before)
        # 换了配置不得续写同一工作目录
        cfg = json.loads(self.config.read_text()); cfg['model']['rounds'] = 3
        self.config.write_text(json.dumps(cfg))
        status, _, err = self.call(whole, '--arms', 'unet')
        self.assertEqual(status, 2)
        self.assertIn('another config', err)


class AbdomenRelationModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cfg = small_config()
        self.x = torch.rand(1, 1, 16, 32, 32)

    def build(self, arm):
        torch.manual_seed(0)
        return exp.build_model(arm, self.cfg, torch.device('cpu'))

    def test_outputs_and_gradient_paths(self):
        target = torch.zeros(1, 5, 16, 32, 32, dtype=torch.uint8)
        target[:, 0, 2:10, 4:20, 4:20] = 1
        target[:, 3, 5:8, 20:24, 20:24] = 1
        for arm in exp.ARMS:
            model = self.build(arm)
            out = model(self.x)
            self.assertEqual(tuple(out.final_logits.shape), (1, 5, 16, 32, 32), arm)
            self.assertEqual(tuple(out.coarse_logits.shape), (1, 5, 2, 4, 4), arm)
            self.assertEqual(out.presence_logits is None, arm == 'unet', arm)
            self.assertEqual(len(out.contour_logits), 2 if arm == 'contour' else 0, arm)
            self.assertEqual(hasattr(model, 'relation'), arm in ('fixed', 'contour'), arm)
            if arm != 'unet':
                self.assertEqual(tuple(out.last_alpha.shape), (1, 5, 5))
                self.assertTrue(torch.all(out.last_alpha[0].diagonal() == 0))
            loss, parts = exp.compute_loss(out, target, self.cfg)
            self.assertEqual('contour' in parts, arm == 'contour')
            loss.backward()
            names = {'unet': ['decoder.head.weight'],
                     'no_relation': ['presence.3.weight', 'node_to_space.W_Q.weight'],
                     'fixed': ['relation.readout.weight', 'presence.3.weight'],
                     'contour': ['contour_query.weight', 'contour_key.weight', 'relation.gru.W_z.weight',
                                 'relation.relation_hidden.weight', 'relation.readout.weight']}[arm]
            params = dict(model.named_parameters())
            for name in names:
                self.assertTrue(params[name].grad is not None and params[name].grad.abs().sum() > 0, (arm, name))
            for p in model.parameters():
                self.assertTrue(p.grad is None or torch.isfinite(p.grad).all())
            self.assertTrue(contour_shape_ok(out, arm))

    def test_edges_off_changes_relation_arms_only_through_messages(self):
        fixed = self.build('fixed')
        with torch.no_grad():
            fixed.relation.readout.weight.normal_(0, 0.1)  # 零初始化的读出一旦学到非零，"边权置 0"就会改变输出
            a, b = fixed(self.x).final_logits, fixed(self.x, edge_scale=0.0).final_logits
        self.assertFalse(torch.allclose(a, b))
        contour = self.build('contour')
        with torch.no_grad():  # 即使读出为零，消息也会经过轮廓 → 重新池化影响输出
            a, b = contour(self.x).final_logits, contour(self.x, edge_scale=0.0).final_logits
        self.assertFalse(torch.allclose(a, b))

    def test_presence_gate_closes_an_organ(self):
        model = self.build('no_relation')
        with torch.no_grad():
            model.presence[-1].bias.fill_(-30.0)
            model.presence[-1].weight.zero_()
            prob = model(self.x).final_logits.sigmoid()
        self.assertLess(float(prob.max()), 1e-10)

    def test_body_box(self):
        image = np.zeros((30, 50, 41), np.float32)
        image[0:30, 10:31, 5:40] = 0.5  # 第一轴整个体积都是身体（30 层），需要补到 32
        box = exp.body_box(image, 8)
        for (start, stop), size in zip(box, image.shape):
            self.assertEqual((stop - start) % 8, 0)
        self.assertEqual(box[0], (0, 32))  # 体积只有 30 层：从 0 起补到 32
        self.assertTrue(box[1][0] <= 10 and box[1][1] >= 31 and box[1][1] <= 50)
        self.assertTrue(box[2][0] <= 5 and box[2][1] >= 40 and box[2][1] <= 41)


def contour_shape_ok(out, arm):
    return all(tuple(c.shape) == (1, 5, 4, 8, 8) for c in out.contour_logits)


if __name__ == '__main__':
    unittest.main()
