"""精修上限实验：去门控概率与注意力图的重算与模型内部一致；推理（CPU）→ 分析在合成 BraTS 上跑通、续跑跳过、只读。"""
import contextlib
import gzip
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

import nibabel as nib
import numpy as np
import torch

from organ_relation.data.brats import index_cases
from organ_relation.models.brain_tumor import BrainTumorConfig, BrainTumorSegmentor, existence_gate
from organ_relation.provenance import code_hashes, sha256
from organ_relation.training.brain_tumor import region_dice
from organ_relation.training.state import digest, save_checkpoint

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('brats_refine_oracle', ROOT / 'scripts/brats_refine_oracle.py')
oracle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oracle)
CFG = json.loads((ROOT / 'configs/development/implementation_check.json').read_text())
GATED = dict(CFG['model'], graph='nested_chain', relation_conditioning='layernorm_residual', containment='gate',
             output_hierarchy='nested')


def build(model_cfg, seed=0):
    torch.manual_seed(seed)
    model = BrainTumorSegmentor(BrainTumorConfig(**model_cfg))
    with torch.no_grad():
        model.decoder.eta.copy_(torch.tensor([.5, -.4, .3]))
        if model_cfg.get('containment') == 'gate':  # 让门控明显小于 1，去门控才有可见差别
            model.relation.containment_output.bias[1] = -1.5
    return model.eval()


class FormulaTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_ungated_probabilities_invert_the_existence_gate(self):
        generator = torch.Generator().manual_seed(0)
        logits = torch.randn((2, 3, 4, 5, 6), generator=generator) * 4
        existence = torch.tensor([[-3.0, 1.0], [2.0, -6.0]])
        gated = existence_gate(logits, existence)
        recovered = oracle.ungated_probabilities(gated, existence)
        self.assertTrue(torch.allclose(recovered, logits.sigmoid(), atol=1e-5, rtol=1e-4))

    def test_attention_map_reproduces_the_decoder_writeback(self):
        model = build(GATED)
        image = torch.randn(1, 4, 16, 16, 16)
        with torch.no_grad():
            diag = model.forward_with_diagnostics(image)
            attention = oracle.full_resolution_attention(model, diag)
            query = model.decoder.queries[-1]
            weights = diag.scale_weights[:, :, 2:3]
            content = query.forward_projected(diag.features[0], diag.zK, weights, model.decoder.skip_projection[2],
                                              model.decoder.eta[2])
            V = query.W_V(diag.zK)
            values = model.decoder.skip_projection[2](V.transpose(1, 2).unsqueeze(-1).unsqueeze(-1))
            values = values.squeeze(-1).squeeze(-1).transpose(1, 2) * model.decoder.eta[2]
            rebuilt = torch.bmm((attention.flatten(2) * weights).transpose(1, 2), values).transpose(1, 2)
        self.assertEqual(tuple(attention.shape), (1, 3, 16, 16, 16))
        self.assertTrue(torch.allclose(rebuilt.reshape(content.shape), content, atol=1e-6))

    def test_refine_and_oracle_counts(self):
        pred = np.array([1, 1, 0, 0, 0, 1], bool)
        gt = np.array([1, 0, 1, 1, 0, 1], bool)
        # 原始 TP 2、FP 1、FN 2
        self.assertAlmostEqual(oracle.refine(pred, gt, np.array([2, 4]), 2), 2 * 3 / (6 + 1 + 1))
        self.assertAlmostEqual(oracle.oracle_dice(pred, gt, 2), 1.0 * 2 * 4 / (8 + 1))
        self.assertAlmostEqual(oracle.oracle_dice(pred, gt, 3), 1.0)
        self.assertEqual(oracle.official(np.zeros(3, bool), np.zeros(3, bool)), 1.0)
        order = oracle.top_order(np.array([0.1, 0.9, 0.5, 0.9]), 3)
        self.assertEqual(sorted(order.tolist()), [1, 2, 3])

    def test_logistic_separates(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(400, 2))
        y = (x[:, 0] + 0.1 * rng.normal(size=400)) > 0
        p = oracle.fit_logistic(x, y)(x)
        self.assertGreater(np.mean((p > .5) == y), .9)


class CommandLineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'data'
        self.cases = [f'BraTS-GLI-{i:05d}-000' for i in range(10)]
        shape = (12, 10, 9)
        for n, case in enumerate(self.cases):
            folder = self.source / case
            folder.mkdir(parents=True)
            grid = np.arange(np.prod(shape)).reshape(shape)
            for role in ('t1n', 't1c', 't2w', 't2f', 'seg'):
                if role == 'seg':
                    array = np.zeros(shape)
                    array[2:9, 2:8, 2:7] = 2
                    array[3:7, 3:7, 3:6] = 1
                    if n % 3:  # 每三例中有两例有 ET
                        array[4:6, 4:6, 3:5] = 3
                else:
                    array = grid + 1 + n + 50 * (role == 't2f')
                (folder / f'{case}-{role}.nii.gz').write_bytes(
                    gzip.compress(nib.Nifti1Image(array.astype(np.float32), np.eye(4)).to_bytes()))
        self.manifest = index_cases(self.source, cohort='brats2023_gli')

    def make_runs(self, prefix, model_cfg):
        for fold in range(5):
            dev = self.cases[2 * fold:2 * fold + 2]
            split = dict(cohort='brats2023_gli', train=[c for c in self.cases if c not in dev], dev=dev)
            training = dict(CFG['training'], max_epochs=4)
            identity = dict(mode='brats_regions', model=model_cfg, loss=CFG['loss'], threshold=.5,
                            preprocessing=CFG['preprocessing'], training=training,
                            data=dict(manifest=self.manifest, manifest_hash=digest(self.manifest), split=split,
                                      split_hash=digest(split)),
                            runtime=dict(convolution_backend='depth_sliced', convolution_depth_chunk=4, dtype='float32',
                                         cpu_threads=2),
                            provenance=dict(source_hashes=code_hashes(), git=dict(commit='cpu-fixture', dirty=False)))
            run = self.root / 'runs' / f'{prefix}_fold{fold}'
            run.mkdir(parents=True)
            (run / 'run.json').write_text(json.dumps(dict(identity=identity, run_id=f'{prefix}{fold}')))
            model = BrainTumorSegmentor(BrainTumorConfig(**model_cfg), convolution_backend='depth_sliced')
            model.load_state_dict(build(model_cfg, seed=fold).state_dict())
            state = dict(schema_version=1, identity=identity, run_id=f'{prefix}{fold}', model=model.state_dict(), optimizer={},
                         scheduler=None, progress=dict(global_step=100, epoch=4), rng={}, sampler_generator=None,
                         loader_generator=None, log={})
            save_checkpoint(run / 'last.ckpt', state)
            folder = run / 'validation' / 'step_00000100'
            folder.mkdir(parents=True)
            (folder / 'marker.json').write_text(json.dumps(dict(completed=True)))
            for case in dev:
                (folder / f'{case}.json').write_text(json.dumps(dict(case_id=case, result=dict(organs=[dict(dice=.5)] * 3))))
        return self.root / 'runs' / prefix

    def call(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = oracle.main([*map(str, args)])
        return status, out.getvalue(), err.getvalue()

    def test_infer_then_analyze(self):
        nodes = self.make_runs('nodes', dict(CFG['model'], variant='no_relation'))
        gated = self.make_runs('gated', GATED)
        tracked = [p for p in (self.root / 'runs').rglob('*') if p.is_file()] + [p for p in self.source.rglob('*') if p.is_file()]
        before = {str(p): sha256(p) for p in tracked}
        output = self.root / 'oracle'
        status, _, err = self.call('infer', '--arm', f'nodes={nodes}', '--arm', f'gated={gated}', '--output', output,
                                   '--device', 'cpu', '--threads', '2')
        self.assertEqual(status, 0, err)
        self.assertIn('[gated fold4] 2/2', err)
        for label in ('nodes', 'gated'):
            files = sorted((output / label).glob('*.npz'))
            self.assertEqual([f.stem for f in files], self.cases)
        with np.load(output / 'gated' / f'{self.cases[1]}.npz') as data:
            self.assertEqual(data['prob'].shape[0], 3)
            self.assertIn('prob_ungated', data.files)
            self.assertIn('existence', data.files)
            self.assertTrue(np.all(data['prob_ungated'][1:].astype(int) >= data['prob'][1:].astype(int) - 1))
            self.assertNotIn('quantization_flips', data.files)
            self.assertEqual(int(data['fold']), 0)
        with np.load(output / 'nodes' / f'{self.cases[0]}.npz') as data:
            self.assertNotIn('prob_ungated', data.files)
            self.assertTrue(np.allclose(data['ledger_dice'], .5))
        self.assertEqual({str(p): sha256(p) for p in tracked}, before)  # 只读
        # 再执行一次：全部跳过
        stamp = (output / 'gated' / f'{self.cases[3]}.npz').stat().st_mtime_ns
        status, _, err = self.call('infer', '--arm', f'nodes={nodes}', '--arm', f'gated={gated}', '--output', output,
                                   '--device', 'cpu')
        self.assertEqual(status, 0, err)
        self.assertEqual((output / 'gated' / f'{self.cases[3]}.npz').stat().st_mtime_ns, stamp)
        self.assertEqual(len(json.loads((output / 'header.json').read_text())['passes']), 2)
        # 分析
        status, out, err = self.call('analyze', output, '--expected-cases', 10, '--threads', 2)
        self.assertEqual(status, 0, err)
        text = (output / 'analysis' / 'summary.txt').read_text()
        for value in ('== Part 1 [nodes]', '== Part 1 [gated]', 'oracle (true presence)', 'volume + method vs volume only',
                      '== Part 2 [gated]', '-- ET:', 'logistic: + method content', 'oracle (true errors)',
                      'pre-set rule'):
            self.assertIn(value, text)
        rows = (output / 'analysis' / 'part1_gated.csv').read_text().splitlines()
        self.assertEqual(len(rows), 11)
        self.assertEqual(self.call('analyze', output, '--expected-cases', 11)[0], 2)

    def test_rejects_a_non_final_checkpoint(self):
        nodes = self.make_runs('nodes', dict(CFG['model'], variant='no_relation'))
        run = Path(f'{nodes}_fold0')
        record = json.loads((run / 'run.json').read_text())
        from organ_relation.training.state import load_checkpoint
        state = load_checkpoint(run / 'last.ckpt', record['identity'])
        state['progress']['epoch'] = 3
        save_checkpoint(run / 'last.ckpt', state)
        status, _, err = self.call('infer', '--arm', f'nodes={nodes}', '--output', self.root / 'o', '--device', 'cpu')
        self.assertEqual(status, 2)
        self.assertIn('not the final epoch', err)


if __name__ == '__main__':
    unittest.main()
