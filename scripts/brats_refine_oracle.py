"""BraTS 精修上限实验：方法内部的内容能否把"精修"指到对的地方，与上限比较（只读，用已训练好的模型，不训练）。

infer：对每个方案的五折模型，各自在自己的验证折上整例推理一次（执行设置与训练时相同：设备、卷积后端、
  混合精度、内存布局），逐例保存 npz：最终概率、去掉存在性门控后的概率（有门控的模型）、解码器全分辨率的
  区域查询注意力（节点 → 空间）、最深层粗分割概率、节点属性（质心、大小、置信度）、末轮边权、尺度权重、
  存在 logit，以及真值区域（只用于评估）。逐例 Dice 与该 run 自己的验证记录对账。已完成的病例跳过。
analyze（CPU）：
  第一部分（病例级，"这例有没有 ET"）：在不带门控的 ET 预测上，决定清空还是保留。比较
    上限（已知真值有没有 ET）、只看体积的阈值、只用体积特征的逻辑回归、体积 + 方法内容的逻辑回归；
    阈值与回归都在另外四折上拟合（留一折），只用于被留出的那一折。
  第二部分（体素级，"错在哪里"）：给每例一个精修预算（预测 WT 体积的一定比例），假设精修器完美，
    只把被错误图排在前面的预算内体素改成真值，看 Dice 能恢复多少。错误图：不确定性、粗分割与最终不一致、
    注意力与预测不一致、只用非方法信息的逻辑回归、加上方法内容的逻辑回归、上限（真实错误，漏分优先）。
真值只用于监督这两个小判别器（训练折）与评估，不进入分割模型；不改写 runs/、源数据与 checkpoint。

用法：
  PYTORCH_MIOPEN_SUGGEST_NHWC=1 python scripts/brats_refine_oracle.py infer --arm r2=runs/brats2018_p2_r2_nodes \
      --arm r3ad=runs/brats2018_p2_r3ad_nested --output <新目录> --data-cache cache/npy --device cuda:0
  python scripts/brats_refine_oracle.py analyze <同一目录> [--threads 8]
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np
import torch
from torch.nn import functional

from organ_relation.data.brats import BraTSDataset, index_cases
from organ_relation.losses import REGION_NAMES, region_targets
from organ_relation.models.brain_tumor import BrainTumorConfig, BrainTumorSegmentor
from organ_relation.models.depth_sliced_conv import DEPTH_CHUNK
from organ_relation.provenance import git_state, sha256
from organ_relation.training.brain_tumor import region_dice
from organ_relation.training.state import digest

SCHEMA = 'brats_refine_oracle_v1'
FOLDS = 5
BUDGETS = (0.05, 0.1, 0.2, 0.4)  # 精修预算：预测 WT 体积的比例
SAMPLES = (4000, 12000)  # 第二部分训练判别器时每例每区域抽取的（错误体素, 随机体素）上限


# ---------------------------------------------------------------- 推理

def ungated_probabilities(final_logits, existence):
    """去掉存在性门控后的概率 P = P' / pi（TC: pi_TC；ET: pi_TC * pi_ET），WT 不变。

    门控 P'_j = pi_j * sigmoid(L_j)，所以 log P_j = logsigmoid(L'_j) - log pi_j；用 log 计算，pi 很小时也有限。
    """
    log_sigmoid = functional.logsigmoid
    e_tc, e_et = existence[:, 0].float(), existence[:, 1].float()
    log_pi = torch.stack((log_sigmoid(e_tc), log_sigmoid(e_tc) + log_sigmoid(e_et)), 1).view(-1, 2, 1, 1, 1)
    inner = (log_sigmoid(final_logits[:, 1:].float()) - log_pi).clamp(max=0).exp()
    return torch.cat((final_logits[:, :1].float().sigmoid(), inner), 1)


def full_resolution_attention(model, diag):
    """解码器最后一个区域查询（全分辨率跳跃特征）的空间注意力 sigmoid(Q W_K^T E_0 / sqrt(d) + beta)，[B,3,D,H,W]。

    与 ProjectedRegionQuery.forward_projected 中的计算相同（混合精度时同样用 bf16 操作数、FP32 累加）；
    不含尺度权重（另存）。这是节点"认为区域在哪里"的空间图，不是分割概率。
    """
    query_module = model.decoder.queries[-1]
    skip = diag.features[0]
    query = functional.linear(query_module.W_Q(diag.zK), query_module.W_K.weight.transpose(0, 1))
    flat = skip.flatten(2)
    if skip.dtype == torch.bfloat16:
        scores = torch.bmm(query.to(skip.dtype), flat).float()
    else:
        scores = torch.bmm(query, flat)
    scores = scores / math.sqrt(query_module.attention_channels) + query_module.beta.view(1, -1, 1)
    return scores.sigmoid().view(skip.shape[0], 3, *skip.shape[2:])


def as_uint8(probability):
    return np.round(probability.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


def pack_label(target):
    """[3,D,H,W] bool -> uint8 位：WT=1，TC=2，ET=4。"""
    t = target.cpu().numpy().astype(np.uint8)
    return t[0] | (t[1] << 1) | (t[2] << 2)


def unpack_label(bits):
    return np.stack([(bits >> i) & 1 for i in range(3)]).astype(bool)


def atomic_npz(path, **arrays):
    temporary = path.with_name(path.name + '.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def parse_arm(text):
    label, sep, prefix = text.partition('=')
    if not sep or not label.isidentifier() or not prefix:
        raise argparse.ArgumentTypeError('--arm must be LABEL=RUN_PREFIX (folds are RUN_PREFIX_fold0..4)')
    return label, Path(prefix)


def load_ledger(run_dir, step):
    folder = run_dir / 'validation' / f'step_{step:08d}'
    ledger = {}
    for path in folder.glob('*.json') if folder.is_dir() else ():
        row = json.loads(path.read_text())
        if 'result' in row:
            ledger[row['case_id']] = [r['dice'] for r in row['result']['organs']]
    return ledger


def open_run(run_dir, checkpoint_name, device):
    """按 brats_diagnose 的规则载入（身份与源码校验），按训练时的执行设置在 device 上构建模型。"""
    import brats_diagnose
    run = json.loads((run_dir / 'run.json').read_text())
    if run['identity'].get('mode') != 'brats_regions':
        raise ValueError(f'{run_dir}: BraTS region run required')
    checkpoint = run_dir / checkpoint_name
    state = brats_diagnose.load_run_checkpoint(checkpoint, run)
    identity = state['identity']
    compatibility = brats_diagnose.verify_source(identity)
    epoch, last = state['progress'].get('epoch'), identity['training'].get('max_epochs')
    if last is not None and epoch != last:
        raise ValueError(f'{run_dir}: {checkpoint_name} is epoch {epoch}, not the final epoch {last}')
    config = BrainTumorConfig(**identity['model'])
    if config.variant not in (None, 'no_relation'):
        raise ValueError(f'{run_dir}: needs region nodes (full method or no_relation)')
    runtime = identity['runtime']
    backend = runtime['convolution_backend']
    if backend == 'depth_sliced' and runtime['convolution_depth_chunk'] != DEPTH_CHUNK:
        raise ValueError('depth chunk differs from checkpoint')
    model = BrainTumorSegmentor(config, convolution_backend=backend,
                                convolution_compute_dtype=identity['training'].get('convolution_compute_dtype'),
                                mixed_precision=identity['training'].get('mixed_precision'))
    model.load_state_dict(state['model'], strict=True)
    memory_format = identity['training'].get('memory_format', 'contiguous')
    model = model.to(device).eval()
    if memory_format == 'channels_last_3d':
        model.to(memory_format=torch.channels_last_3d)
    step = state['progress']['global_step']
    header = dict(run_dir=str(run_dir.resolve()), run_id=run['run_id'], checkpoint=checkpoint_name,
                  checkpoint_sha256=sha256(checkpoint), global_step=step, epoch=epoch, variant=config.variant,
                  containment=config.containment, output_hierarchy=config.output_hierarchy,
                  training_commit=identity['provenance'].get('git'), source_compatibility=compatibility,
                  memory_format=memory_format, mixed_precision=identity['training'].get('mixed_precision'),
                  convolution_backend=backend)
    return dict(model=model, identity=identity, header=header, ledger=load_ledger(run_dir, step), memory_format=memory_format)


@torch.no_grad()
def infer_case(model, image, label, threshold):
    diag = model.forward_with_diagnostics(image)
    out = diag.output
    final = out.final_logits.float()
    existence = getattr(out, 'containment_logits', None)
    gated = existence is not None and model.config.containment == 'gate'
    target = region_targets(label)[0]
    dice = region_dice(final.cpu(), label, threshold)
    arrays = dict(
        prob=as_uint8(final.sigmoid()[0]),
        attention=as_uint8(full_resolution_attention(model, diag)[0]),
        coarse=out.coarse_logits.float().sigmoid()[0].cpu().numpy().astype(np.float16),
        label=pack_label(target),
        centroid=diag.nodes.centroid[0].float().cpu().numpy(),
        size=diag.nodes.size[0, :, 0].float().cpu().numpy(),
        confidence=diag.nodes.confidence[0, :, 0].float().cpu().numpy(),
        last_alpha=diag.last_alpha[0].float().cpu().numpy(),
        scale_weights=diag.scale_weights[0].float().cpu().numpy(),
        dice=np.array([np.nan if r['dice'] is None else r['dice'] for r in dice['organs']]))
    if gated:
        arrays['prob_ungated'] = as_uint8(ungated_probabilities(final, existence[..., 1])[0])
        arrays['existence'] = existence[0, :, 1].float().cpu().numpy()
    # 保存的 uint8 概率阈值化后必须给出同样的预测（>= 128 等价于 p >= 0.5）
    saved = torch.from_numpy(arrays['prob'] >= 128)
    if not torch.equal(saved, (final.sigmoid()[0] >= threshold).cpu()):
        arrays['quantization_flips'] = np.array(int((saved != (final.sigmoid()[0] >= threshold).cpu()).sum()))
    return arrays


def run_infer(args):
    if args.output.exists() and not (args.output / 'header.json').exists():
        raise ValueError('--output exists and is not an earlier inference directory')
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError('requested accelerator unavailable')
        torch.cuda.set_device(device)
    torch.set_num_threads(args.threads)
    labels = [label for label, _ in args.arm]
    if len(set(labels)) != len(labels):
        raise ValueError('arm labels must be unique')
    runs, first = {}, None
    for label, prefix in args.arm:
        for fold in range(FOLDS):
            run_dir = Path(f'{prefix}_fold{fold}').resolve()
            if not run_dir.is_dir():
                raise ValueError(f'missing run {run_dir}')
            run = json.loads((run_dir / 'run.json').read_text())['identity']
            if first is None:
                first = run
            for key in ('preprocessing', 'threshold'):
                if run[key] != first[key]:
                    raise ValueError(f'{run_dir}: {key} differs between runs')
            if run['data']['manifest_hash'] != first['data']['manifest_hash']:
                raise ValueError(f'{run_dir}: data manifest differs between runs')
            if run['training'].get('memory_format') == 'channels_last_3d' and device.type == 'cuda' and torch.version.hip \
                    and os.environ.get('PYTORCH_MIOPEN_SUGGEST_NHWC') != '1':
                raise ValueError('ROCm requires process-start PYTORCH_MIOPEN_SUGGEST_NHWC=1')
            runs[(label, fold)] = run_dir
    saved = first['data']['manifest']
    source = (args.source or Path(saved['source'])).resolve()
    output = args.output.resolve()
    if any(output.is_relative_to(d) for d in runs.values()) or output.is_relative_to(source if source.is_dir() else source.parent):
        raise ValueError('--output must be outside the runs and the source dataset')
    manifest = index_cases(source, cohort=saved['cohort'], partition=saved.get('source_partition', 'all'))
    if manifest != saved or digest(manifest) != first['data']['manifest_hash']:
        raise ValueError('source metadata differs from the runs\' manifest')
    by_id = {r['case_id']: r for r in manifest['records']}
    threshold = first['threshold']
    headers = {}
    output.mkdir(parents=True, exist_ok=True)
    started_all = time.perf_counter()
    for (label, fold), run_dir in runs.items():
        identity = json.loads((run_dir / 'run.json').read_text())['identity']
        cases = sorted(identity['data']['split']['dev'])
        folder = output / label
        folder.mkdir(exist_ok=True)
        todo = [c for c in cases if not (folder / f'{c}.npz').exists()]
        opened = None
        if todo:
            opened = open_run(run_dir, args.checkpoint_name, device)
            headers[f'{label}/fold{fold}'] = opened['header']
        else:
            headers[f'{label}/fold{fold}'] = dict(run_dir=str(run_dir), skipped='all cases already written')
        if not todo:
            continue
        dataset = BraTSDataset(dict(manifest, records=[by_id[c] for c in todo]), **identity['preprocessing'],
                               cache_dir=args.data_cache)
        for index, case in enumerate(todo):
            started = time.perf_counter()
            sample = dataset[index]
            image = sample.image[None].float().to(device)
            if opened['memory_format'] == 'channels_last_3d':
                image = image.contiguous(memory_format=torch.channels_last_3d)
            label_tensor = sample.label[None]
            arrays = infer_case(opened['model'], image, label_tensor, threshold)
            ledger = opened['ledger'].get(case)
            arrays['ledger_dice'] = np.array([np.nan if d is None else d for d in ledger]) if ledger else np.full(3, np.nan)
            arrays['fold'] = np.array(fold)
            atomic_npz(folder / f'{case}.npz', **arrays)
            gap = np.nanmax(np.abs(arrays['dice'] - arrays['ledger_dice'])) if ledger and not np.all(
                np.isnan(arrays['dice'] - arrays['ledger_dice'])) else float('nan')
            print(f'[{label} fold{fold}] {index + 1}/{len(todo)} {case} {time.perf_counter() - started:.1f}s '
                  f'Dice {" ".join(f"{d:.3f}" for d in arrays["dice"])} |ledger gap| {gap:.4f}', file=sys.stderr, flush=True)
        del opened
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    header = dict(schema=SCHEMA, arms={label: str(prefix) for label, prefix in args.arm}, runs=headers,
                  threshold=threshold, data_cache=str(args.data_cache) if args.data_cache else None,
                  inference_commit=git_state(), torch=str(torch.__version__), rocm=torch.version.hip, device=str(device),
                  seconds=time.perf_counter() - started_all)
    previous = json.loads((output / 'header.json').read_text()) if (output / 'header.json').exists() else {}
    previous.setdefault('passes', []).append(header)
    (output / 'header.json').write_text(json.dumps(previous, indent=1))
    return output


# ---------------------------------------------------------------- 分析：共用

def official(pred, gt):
    """官方计分：预测与真值都为空记 1。"""
    s = int(pred.sum()) + int(gt.sum())
    return 1.0 if s == 0 else 2 * int((pred & gt).sum()) / s


def dice_counts(tp, fp, fn):
    s = 2 * tp + fp + fn
    return 1.0 if s == 0 else 2 * tp / s


def fit_logistic(x, y, l2=1.0, weights=None, iterations=100):
    """带 L2 的逻辑回归（牛顿法），特征先标准化；返回预测函数。截距不惩罚。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(y) == 0 or y.min() == y.max():  # 训练集只有一类：常数预测（只在极小的合成数据上出现）
        constant = float(y.mean()) if len(y) else 0.0
        return lambda q: np.full(len(q), constant)
    weights = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    mean, scale = x.mean(0), x.std(0) + 1e-9
    z = np.c_[np.ones(len(x)), (x - mean) / scale]
    w = np.zeros(z.shape[1])
    penalty = np.r_[0.0, np.full(z.shape[1] - 1, l2)]
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-np.clip(z @ w, -30, 30)))
        hessian = (z * (weights * p * (1 - p))[:, None]).T @ z + np.diag(penalty)
        step = np.linalg.solve(hessian, z.T @ (weights * (p - y)) + penalty * w)
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    return lambda q: 1 / (1 + np.exp(-np.clip(np.c_[np.ones(len(q)), (np.asarray(q, float) - mean) / scale] @ w, -30, 30)))


def wilcoxon(a, b):
    from scipy import stats
    d = np.asarray(a) - np.asarray(b)
    return 1.0 if not np.any(d) else float(stats.wilcoxon(d).pvalue)


def load_arm(folder):
    files = sorted(folder.glob('*.npz'))
    if not files:
        raise ValueError(f'{folder}: no inference outputs')
    return files


# ---------------------------------------------------------------- 第一部分：病例级 ET 有无

def case_features(data):
    """一例的 ET 判断特征。volume：只看不带门控的 ET 预测本身；method：方法内部的内容。"""
    prob = (data['prob_ungated'] if 'prob_ungated' in data.files else data['prob']).astype(np.float32) / 255
    et = prob[2] >= 0.5
    volume = int(et.sum())
    volume_features = [math.log1p(volume), float(prob[2].max()), float(prob[2][et].mean()) if volume else 0.0]
    size, confidence, centroid = data['size'], data['confidence'], data['centroid']
    coarse = data['coarse'].astype(np.float32)
    attention = data['attention'][2].astype(np.float32) / 255
    method = [float(confidence[2]), math.log(size[2] + 1e-9), math.log((size[2] + 1e-9) / (size[1] + 1e-9)),
              float(np.linalg.norm(centroid[2] - centroid[1])), float(coarse[2].max()),
              math.log(float(coarse[2].sum()) + 1e-6), float(attention[et].mean()) if volume else float(attention.max()),
              float(data['last_alpha'][1, 2]), float(data['last_alpha'][2, 1])]
    names = ['ET node confidence', 'log ET node size', 'log ET/TC node size', 'ET-TC centroid distance',
             'coarse ET max', 'log coarse ET mass', 'ET attention in prediction', 'edge TC->ET', 'edge ET->TC']
    if 'existence' in data.files:
        method += [float(data['existence'][0]), float(data['existence'][1])]
        names += ['existence logit TC', 'existence logit ET']
    return et, volume_features, method, names


def part_one(files, label_name):
    rows = []
    for path in files:
        with np.load(path) as data:
            et, volume_features, method, names = case_features(data)
            gt = unpack_label(data['label'])[2]
            own = data['prob'][2] >= 128  # 模型实际输出（有门控的模型已经过门控）
            rows.append(dict(case=path.stem, fold=int(data['fold']), gt_has_et=bool(gt.any()), volume=int(et.sum()),
                             keep=official(et, gt), clear=1.0 if not gt.any() else 0.0, own=official(own, gt),
                             volume_features=volume_features, method=method))
    folds = np.array([r['fold'] for r in rows])
    keep = np.array([r['keep'] for r in rows])
    clear = np.array([r['clear'] for r in rows])
    has_pred = np.array([r['volume'] > 0 for r in rows])
    absent = np.array([not r['gt_has_et'] for r in rows])
    oracle = np.where(has_pred & absent, clear, keep)

    def decide(score_of):
        """score_of(train_mask, test_mask) -> 每例"应清空"的得分；阈值在训练折上选（最大化 ET 官方 Dice）。"""
        decision = np.zeros(len(rows), bool)
        for k in range(FOLDS):
            train, test = (folds != k) & has_pred, (folds == k) & has_pred
            score = score_of(train, test)
            candidates = np.unique(np.r_[score[train], np.inf])
            gains = [np.sum(np.where(score[train] >= t, clear[train], keep[train])) for t in candidates]
            best = candidates[int(np.argmax(gains))]
            decision[test] = score[test] >= best
        return np.where(decision, clear, keep), decision

    volume = np.array([r['volume'] for r in rows], float)
    xv = np.array([r['volume_features'] for r in rows])
    xm = np.array([r['method'] for r in rows])

    def logistic(features):
        def score(train, test):
            out = np.zeros(len(rows))
            model = fit_logistic(features[train], absent[train])
            out[train | test] = model(features[train | test])
            return out
        return score
    methods = {
        'volume threshold': decide(lambda train, test: -volume),
        'logistic: volume features': decide(logistic(xv)),
        'logistic: method content only': decide(logistic(xm)),
        'logistic: volume + method content': decide(logistic(np.c_[xv, xm])),
    }
    base, top = keep.mean(), oracle.mean()
    lines = [f'== Part 1 [{label_name}]: is there ET? (official ET Dice, {len(rows)} cases, '
             f'{int(absent.sum())} without ET; decisions fitted on the other four folds)',
             f'{"rule":<36}{"ET Dice":>9}{"gain":>9}{"of oracle":>11}{"FP cleared":>12}{"true ET cleared":>17}']
    lines.append(f'{"no gate (keep every ET prediction)":<36}{base:>9.4f}')
    lines.append(f'{"model output (its own gate, if any)":<36}{np.mean([r["own"] for r in rows]):>9.4f}'
                 f'{np.mean([r["own"] for r in rows]) - base:>+9.4f}')
    summary = dict(cases=len(rows), no_et=int(absent.sum()), keep=base, oracle=top,
                   own=float(np.mean([r['own'] for r in rows])), rules={})
    for name, (score, decision) in methods.items():
        fixed, broke = int((decision & absent).sum()), int((decision & ~absent).sum())
        share = (score.mean() - base) / (top - base) if top > base else float('nan')
        lines.append(f'{name:<36}{score.mean():>9.4f}{score.mean() - base:>+9.4f}{share:>10.0%}{fixed:>12}{broke:>17}')
        summary['rules'][name] = dict(et_dice=float(score.mean()), share_of_oracle=float(share), fp_cleared=fixed,
                                      true_et_cleared=broke, per_case=score.tolist())
    lines.append(f'{"oracle (true presence)":<36}{top:>9.4f}{top - base:>+9.4f}{1:>10.0%}{int((has_pred & absent).sum()):>12}{0:>17}')
    a = methods['logistic: volume + method content'][0]
    b = methods['logistic: volume features'][0]
    p = wilcoxon(a, b)
    extra = (a.mean() - b.mean()) / (top - base) if top > base else float('nan')
    verdict = 'useful' if p < 0.05 and extra >= 0.10 else 'not useful'
    lines.append(f'volume + method vs volume only: {a.mean() - b.mean():+.4f} ET Dice (paired Wilcoxon p={p:.3g}), '
                 f'{extra:+.0%} of the oracle gain -> method content {verdict} '
                 '(pre-set rule: p < 0.05 and at least +10% of the oracle gain)')
    summary.update(method_vs_volume=dict(diff=float(a.mean() - b.mean()), p=p, share=float(extra), verdict=verdict),
                   cases_list=[r['case'] for r in rows])
    return lines, summary, rows


# ---------------------------------------------------------------- 第二部分：体素级"错在哪里"

def voxel_maps(data):
    """每个区域的逐体素量：概率 p、不确定性、粗分割上采样、注意力；以及预测与真值。"""
    prob = data['prob'].astype(np.float32) / 255
    coarse = functional.interpolate(torch.from_numpy(data['coarse'].astype(np.float32))[None], size=prob.shape[1:],
                                    mode='trilinear', align_corners=False)[0].numpy()
    attention = data['attention'].astype(np.float32) / 255
    gt = unpack_label(data['label'])
    pred = data['prob'] >= 128
    return prob, coarse, attention, pred, gt


BASE_FEATURES = ('uncertainty', 'probability')
METHOD_FEATURES = ('coarse disagreement', 'attention disagreement', 'attention', 'coarse')


def features_for(prob, coarse, attention, r, index=None):
    p, c, a = prob[r], coarse[r], attention[r]
    if index is not None:
        p, c, a = p.reshape(-1)[index], c.reshape(-1)[index], a.reshape(-1)[index]
    uncertainty = 1 - 2 * np.abs(p - 0.5)
    base = np.stack((uncertainty, p), -1)
    method = np.stack((np.abs(c - p), np.abs(a - p), a, c), -1)
    return base, method


def refine(pred, gt, order, budget):
    """完美精修器：order 排在前 budget 的体素改成真值。返回官方 Dice。"""
    p, g = pred.reshape(-1), gt.reshape(-1)
    tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())
    chosen = order[:budget]
    fp -= int((p[chosen] & ~g[chosen]).sum())
    fixed_fn = int((~p[chosen] & g[chosen]).sum())
    return dice_counts(tp + fixed_fn, fp, fn - fixed_fn)


def oracle_dice(pred, gt, budget):
    """上限：先修漏分（对 Dice 收益更大），再修误报。"""
    p, g = pred.reshape(-1), gt.reshape(-1)
    tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())
    fixed_fn = min(fn, budget)
    fixed_fp = min(fp, budget - fixed_fn)
    return dice_counts(tp + fixed_fn, fp - fixed_fp, fn - fixed_fn)


def top_order(score, budget):
    flat = score.reshape(-1)
    if budget <= 0:
        return np.empty(0, np.int64)
    budget = min(budget, flat.size)
    index = np.argpartition(-flat, budget - 1)[:budget]
    return index[np.argsort(-flat[index], kind='stable')]


def part_two(files, label_name, seed=0):
    rng = np.random.default_rng(seed)
    # 第 1 遍：每例每区域抽样（错误体素 + 随机体素），用于留一折训练两个判别器
    samples = {r: [] for r in range(3)}
    folds = []
    for path in files:
        with np.load(path) as data:
            prob, coarse, attention, pred, gt = voxel_maps(data)
            fold = int(data['fold'])
        folds.append(fold)
        for r in range(3):
            error = (pred[r] != gt[r]).reshape(-1)
            wrong = np.flatnonzero(error)
            wrong = rng.choice(wrong, min(SAMPLES[0], wrong.size), replace=False) if wrong.size else wrong
            anywhere = rng.choice(error.size, min(SAMPLES[1], error.size), replace=False)
            index = np.r_[wrong, anywhere]
            base, method = features_for(prob, coarse, attention, r, index)
            # 分层抽样加权回整体分布：错误体素由两层各估计一次、取平均（各占 1/2），正确体素只由随机层估计
            random_weight = np.full(anywhere.size, error.size / anywhere.size)
            random_weight[error[anywhere]] *= 0.5
            weights = np.r_[np.full(wrong.size, 0.5 * error.sum() / max(wrong.size, 1)), random_weight]
            samples[r].append((fold, base, method, error[index], weights))
    models = {}
    for r in range(3):
        for k in range(FOLDS):
            train = [s for s in samples[r] if s[0] != k]
            base = np.concatenate([s[1] for s in train])
            method = np.concatenate([s[2] for s in train])
            y = np.concatenate([s[3] for s in train])
            w = np.concatenate([s[4] for s in train])
            w = w / w.mean()
            models[(r, k, 'base')] = fit_logistic(base, y, weights=w)
            models[(r, k, 'method')] = fit_logistic(np.c_[base, method], y, weights=w)
    # 第 2 遍：各错误图在各预算下的完美精修 Dice
    names = ('no refinement', 'uncertainty', 'coarse disagreement', 'attention disagreement',
             'logistic: uncertainty + probability', 'logistic: + method content', 'oracle (true errors)')
    results = {(r, b, n): [] for r in range(3) for b in BUDGETS for n in names}
    recall = {(r, b, n): [] for r in range(3) for b in BUDGETS for n in names[1:-1]}
    for path in files:
        with np.load(path) as data:
            prob, coarse, attention, pred, gt = voxel_maps(data)
            fold = int(data['fold'])
        wt_volume = max(int(pred[0].sum()), 1)
        for r in range(3):
            base, method = features_for(prob, coarse, attention, r)
            shape = prob[r].shape
            scores = {
                'uncertainty': base[..., 0],
                'coarse disagreement': method[..., 0],
                'attention disagreement': method[..., 1],
                'logistic: uncertainty + probability': models[(r, fold, 'base')](base.reshape(-1, base.shape[-1])).reshape(shape),
                'logistic: + method content': models[(r, fold, 'method')](
                    np.c_[base.reshape(-1, base.shape[-1]), method.reshape(-1, method.shape[-1])]).reshape(shape),
            }
            error = (pred[r] != gt[r]).reshape(-1)
            before = official(pred[r], gt[r])
            for b in BUDGETS:
                budget = int(round(b * wt_volume))
                results[(r, b, 'no refinement')].append(before)
                results[(r, b, 'oracle (true errors)')].append(oracle_dice(pred[r], gt[r], budget))
                for name, score in scores.items():
                    order = top_order(score, budget)
                    results[(r, b, name)].append(refine(pred[r], gt[r], order, budget))
                    recall[(r, b, name)].append(error[order].sum() / max(error.sum(), 1))
    lines = [f'== Part 2 [{label_name}]: where are the errors? perfect refiner on the top-ranked voxels; '
             f'budget = share of the predicted WT volume (official Dice, {len(files)} cases)']
    summary = {}
    for r, region in enumerate(REGION_NAMES):
        lines.append(f'-- {region}: mean Dice after refining (share of the oracle gain) / recall of error voxels')
        lines.append(f'{"error map":<38}' + ''.join(f'{f"budget {b:.0%}":>24}' for b in BUDGETS))
        for name in names:
            cells = []
            for b in BUDGETS:
                value = np.mean(results[(r, b, name)])
                none, top = np.mean(results[(r, b, 'no refinement')]), np.mean(results[(r, b, 'oracle (true errors)')])
                share = (value - none) / (top - none) if top > none else float('nan')
                text = f'{value:.4f} ({share:4.0%})'
                if (r, b, name) in recall:
                    text += f' r{np.mean(recall[(r, b, name)]):.2f}'
                cells.append(text)
                summary[f'{region}/{b}/{name}'] = dict(dice=float(value), share=float(share),
                                                      recall=float(np.mean(recall[(r, b, name)])) if (r, b, name) in recall else None)
            lines.append(f'{name:<38}' + ''.join(f'{c:>24}' for c in cells))
        verdicts = []
        for b in BUDGETS:
            a, c = results[(r, b, 'logistic: + method content')], results[(r, b, 'logistic: uncertainty + probability')]
            none, top = np.mean(results[(r, b, 'no refinement')]), np.mean(results[(r, b, 'oracle (true errors)')])
            p = wilcoxon(a, c)
            extra = (np.mean(a) - np.mean(c)) / (top - none) if top > none else float('nan')
            verdicts.append(p < 0.05 and extra > 0)
            lines.append(f'   budget {b:.0%}: + method content vs uncertainty + probability {np.mean(a) - np.mean(c):+.4f} '
                         f'(p={p:.3g}, {extra:+.0%} of the oracle gain)')
            summary[f'{region}/{b}/method_vs_base'] = dict(diff=float(np.mean(a) - np.mean(c)), p=p, share=float(extra))
        verdict = 'useful' if all(verdicts) else 'not useful'
        lines.append(f'   -> method content {verdict} for {region} '
                     '(pre-set rule: significantly better at every budget, paired Wilcoxon p < 0.05)')
        summary[f'{region}/verdict'] = verdict
    return lines, summary


def run_analyze(args):
    torch.set_num_threads(args.threads)
    folder = args.directory.resolve()
    header = json.loads((folder / 'header.json').read_text())
    if header['passes'][0]['schema'] != SCHEMA:
        raise ValueError('not a refine-oracle inference directory')
    out = folder / 'analysis'
    out.mkdir(exist_ok=True)
    text, summary = [], {}
    for label in header['passes'][0]['arms']:
        files = load_arm(folder / label)
        if len(files) != args.expected_cases:
            raise ValueError(f'{label}: {len(files)} cases, expected {args.expected_cases}; finish the inference first')
        lines, part1, rows = part_one(files, label)
        text += lines + ['']
        with (out / f'part1_{label}.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['case', 'fold', 'gt_has_et', 'ungated_et_voxels', 'keep', 'clear', 'model_output']
                            + list(part1['rules']))
            for i, row in enumerate(rows):
                writer.writerow([row['case'], row['fold'], int(row['gt_has_et']), row['volume'], f'{row["keep"]:.6f}',
                                 f'{row["clear"]:.6f}', f'{row["own"]:.6f}']
                                + [f'{part1["rules"][n]["per_case"][i]:.6f}' for n in part1['rules']])
        for rule in part1['rules'].values():
            rule.pop('per_case')
        print('\n'.join(lines), flush=True)
        lines, part2 = part_two(files, label)
        text += lines + ['']
        print('\n'.join(lines), flush=True)
        summary[label] = dict(part1=part1, part2=part2)
    (out / 'summary.txt').write_text('\n'.join(text) + '\n')
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, allow_nan=True))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    infer = commands.add_parser('infer', help='one read-only forward per validation case of every fold model')
    infer.add_argument('--arm', type=parse_arm, action='append', required=True, help='LABEL=RUN_PREFIX (repeatable)')
    infer.add_argument('--output', type=Path, required=True)
    infer.add_argument('--checkpoint-name', default='last.ckpt')
    infer.add_argument('--source', type=Path, help='defaults to the source saved in the runs; metadata must match')
    infer.add_argument('--data-cache', type=Path, help='npy cache directory shared with training')
    infer.add_argument('--device', default='cuda:0')
    infer.add_argument('--threads', type=int, default=4)
    analyze = commands.add_parser('analyze', help='part 1 (ET presence) and part 2 (error location) against the oracle')
    analyze.add_argument('directory', type=Path)
    analyze.add_argument('--expected-cases', type=int, default=285)
    analyze.add_argument('--threads', type=int, default=4)
    args = parser.parse_args(argv)
    try:
        print(run_infer(args) if args.command == 'infer' else run_analyze(args))
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print('refine oracle stopped: ' + str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
