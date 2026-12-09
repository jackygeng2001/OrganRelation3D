"""Small-ET experiment: is a missed small ET "not seen" or "seen but thresholded away"? (read only)

用若干折已训练模型（每折只预测自己的验证病例）重新推理全部验证病例，然后在 CPU 上分析：
  1. ET 阈值从 0.5 逐步降低（WT/TC 固定 0.5）：小 ET 病例（真值 ET 1–999 体素）找回几例、
     无 ET 病例的误报增加多少、有 ET 病例与全体的 Dice 怎么变；
  2. 病例级阈值：小 ET 病例真值 ET 内的最大 ET 概率（要找回需降到多少）对比
     无 ET 病例全脑的最大 ET 概率（降到多少开始误报），以及二者的可分性（AUC）；
  3. 预测 ET 连通块：与真值 ET 重叠为真块，否则为误报块；比较大小、概率、位置
     （是否在预测 TC/WT 内、到预测 TC 的距离、到脑边缘的距离）与亮度（四模态 z 分数、
     T1ce − T1、相对周边一圈的 T1ce 对比），给出每个特征的 AUC 与按折交叉验证的逻辑回归 AUC。
真值只用于评估、划分真块/误报块，不作为任何特征。

一条命令完成推理与分析，可中断续跑（已完成的病例跳过；表头不一致时拒绝续写）：
  python scripts/brats_small_et.py run --run runs/brats2018_p2_r2_nodes_fold0 ... --run runs/..._fold4 \
      --data-cache cache/npy --output outputs/small_et_r2 --device cuda:0
  python scripts/brats_small_et.py analyze --output outputs/small_et_r2      # 只重做分析
推理默认与训练相同（GPU：depth_sliced 卷积、整网 bf16、channels_last；须 PYTORCH_MIOPEN_SUGGEST_NHWC=1）；
--device cpu 时用 FP32 原生卷积。每例的 0.5 阈值 Dice 与该 run 自己最后一次验证记录对照，写进 summary。
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np

# 终端输出与主训练相同：检查清单、64 列报告块、结束块、ASCII 进度条
from organ_relation.training.console import checklist, duration, end_block, progress_bar, report_block, write  # noqa: E402

SCHEMA = 'brats_small_et_v1'
THRESHOLDS = (0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01)
COMPONENT_LEVELS = (0.5, 0.2, 0.05)
PRESENTATION_ONLY = {'src/organ_relation/training/console.py'}
SMALL_ET = 1000  # 真值 ET 体素数 < 1000 为小 ET（与 scripts/brats_report.py 相同）
MODALITIES = ('T1', 'T1ce', 'T2', 'FLAIR')
FEATURES = ('log_voxels', 'max_prob', 'mean_prob', 'frac_in_pred_tc', 'frac_in_pred_wt', 'dist_to_pred_tc',
            'dist_to_brain_edge', 'z_T1', 'z_T1ce', 'z_T2', 'z_FLAIR', 'enhancement', 't1ce_contrast')


# ---------------------------------------------------------------- 推理

def load_run(run_dir, checkpoint_name, allow_source_change):
    from organ_relation.provenance import code_hashes, sha256
    from organ_relation.training.state import load_checkpoint
    run_dir = Path(run_dir).resolve()
    run = json.loads((run_dir / 'run.json').read_text())
    identity = run['identity']
    if identity.get('mode') != 'brats_regions':
        raise ValueError(f'{run_dir.name}: BraTS region run required')
    checkpoint = run_dir / checkpoint_name
    state = load_checkpoint(checkpoint, identity)  # SHA256 与身份严格核对
    if state['run_id'] != run['run_id']:
        raise ValueError(f'{run_dir.name}: checkpoint/run_id mismatch')
    saved = {k: v for k, v in identity['provenance']['source_hashes'].items() if k.startswith('src/')}
    current = {k: v for k, v in code_hashes().items() if k.startswith('src/')}
    # 只负责终端显示的文件不影响推理，不参与比较；模型、数据、损失等其余源码仍严格比较
    differing = sorted(k for k in set(saved) | set(current) if saved.get(k) != current.get(k) and k not in PRESENTATION_ONLY)
    if differing and not allow_source_change:
        raise ValueError(f'{run_dir.name}: package source differs from the training commit ({len(differing)} files); '
                         'pass --allow-source-change only if those versions compute identically')
    step = state['progress']['global_step']
    header = dict(run_dir=str(run_dir), run_id=run['run_id'], checkpoint=checkpoint_name,
                  checkpoint_sha256=sha256(checkpoint), global_step=step, epoch=state['progress'].get('epoch'),
                  training_commit=identity['provenance'].get('git'), source_matches_training=not differing,
                  fold=identity['data']['split'].get('fold'))
    return dict(identity=identity, state=state, header=header, run_dir=run_dir)


def build_model(identity, state, device):
    import torch
    from organ_relation.models.brain_tumor import BrainTumorConfig, BrainTumorSegmentor
    if device.type == 'cuda':  # 与训练时相同的执行方式
        training, runtime = identity['training'], identity['runtime']
        if torch.version.hip and training.get('memory_format') == 'channels_last_3d' \
                and os.environ.get('PYTORCH_MIOPEN_SUGGEST_NHWC') != '1':
            raise ValueError('ROCm requires process-start PYTORCH_MIOPEN_SUGGEST_NHWC=1')
        model = BrainTumorSegmentor(BrainTumorConfig(**identity['model']),
                                    convolution_backend=runtime['convolution_backend'],
                                    convolution_compute_dtype=training.get('convolution_compute_dtype'),
                                    mixed_precision=training.get('mixed_precision'))
        channels_last = training.get('memory_format') == 'channels_last_3d'
    else:  # CPU：FP32 原生卷积
        model = BrainTumorSegmentor(BrainTumorConfig(**identity['model']))
        channels_last = False
    model.load_state_dict(state['model'], strict=True)
    model = model.to(device).eval()
    if channels_last:
        model = model.to(memory_format=torch.channels_last_3d)
    return model, channels_last


def ledger_dice(run_dir, step):
    """该 run 在 checkpoint 那一步自己的逐病例验证 Dice（训练时写入）。"""
    result = {}
    for path in (run_dir / 'validation' / f'step_{step:08d}').glob('*.json'):
        row = json.loads(path.read_text())
        if 'result' in row:
            result[row['case_id']] = [o['dice'] for o in row['result']['organs']]
    return result


def dataset_for(identity, source, data_cache, case_ids):
    from organ_relation.data.brats import BraTSDataset, index_cases
    from organ_relation.training.state import digest
    saved = identity['data']['manifest']
    source = Path(source or saved['source']).resolve()
    manifest = index_cases(source, cohort=saved['cohort'], partition=saved.get('source_partition', 'all'))
    if manifest != saved or digest(manifest) != identity['data']['manifest_hash']:
        raise ValueError('source metadata differs from the run manifest')
    by_id = {r['case_id']: r for r in manifest['records']}
    return BraTSDataset(dict(manifest, records=[by_id[c] for c in case_ids]), **identity['preprocessing'],
                        cache_dir=data_cache)


def dice(pred, gt):
    p, g = int(pred.sum()), int(gt.sum())
    return None if p + g == 0 else 2 * int((pred & gt).sum()) / (p + g)


def save_atomic(path, **arrays):
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def predict(args):
    import torch
    from organ_relation.losses import region_targets
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    output = args.output.resolve()
    runs = [load_run(path, args.checkpoint_name, args.allow_source_change) for path in args.run]
    for i, r in enumerate(runs):  # 划分里没有记录折号时，按 --run 的顺序编号
        if r['header']['fold'] is None:
            r['header']['fold'] = i
    folds = [r['header']['fold'] for r in runs]
    if len(set(folds)) != len(folds):
        raise ValueError('each run must be a different fold')
    for r in runs:
        if output.is_relative_to(r['run_dir']):
            raise ValueError('--output must be outside the runs')
    header = dict(kind='header', schema=SCHEMA, runs=[r['header'] for r in runs],
                  execution=dict(device=device.type, precision='training settings' if device.type == 'cuda' else 'fp32 native'),
                  source=str(args.source) if args.source else None, data_cache=str(args.data_cache) if args.data_cache else None)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cases').mkdir(exist_ok=True)
    header_path = output / 'header.json'
    if header_path.exists():
        old = json.loads(header_path.read_text())
        if old.get('schema') != SCHEMA or old.get('runs') != header['runs'] or old.get('execution') != header['execution']:
            raise ValueError('existing output was written for other runs, checkpoints or devices; choose a new --output')
    else:
        header_path.write_text(json.dumps(header, indent=1))
    from organ_relation.provenance import git_state
    total_cases = sum(len(r['identity']['data']['split']['dev']) for r in runs)
    done_cases = sum((output / 'cases' / f'{c}.npz').exists() for r in runs for c in r['identity']['data']['split']['dev'])
    if device.type == 'cuda':
        gpu = torch.cuda.get_device_name(device)
        gpu += f", ROCm {'.'.join(torch.version.hip.split('.')[:2])}" if torch.version.hip else f', CUDA {torch.version.cuda}'
    else:
        gpu = 'CPU'
    git = git_state()
    first = runs[0]['identity']
    write(checklist([
        ('Run', f'small-ET experiment, {len(runs)} runs'),
        ('Folds', ', '.join(str(f) for f in folds) + f" of {first['data']['split'].get('folds', len(runs))}"),
        ('Device', gpu),
        ('Code', (f"{git['commit'][:7]} ({'dirty' if git.get('dirty') else 'clean'})" if git.get('commit') else '-')
                 + f", PyTorch {torch.__version__.split('+')[0]}"),
        ('Models', f"{runs[0]['run_dir'].name.rsplit('_fold', 1)[0]}, {args.checkpoint_name}"),
        ('Trained', ', '.join(sorted({(r['header']['training_commit'] or {}).get('commit', '-')[:7] for r in runs}))),
        ('Cases', f'{total_cases} validation cases, {done_cases} already predicted'),
        ('Precision', 'training settings (bf16, depth_sliced)' if device.type == 'cuda' else 'FP32, native convolutions'),
        ('Thresholds', f'ET {THRESHOLDS[0]:g} to {THRESHOLDS[-1]:g} ({len(THRESHOLDS)} steps), WT/TC 0.5'),
        ('Output', f'{output.parent.name}/{output.name}'),
        ('Resume', f'{done_cases}/{total_cases} cases done' if done_cases else 'fresh run')],
        started='[Prediction Started]'))
    session_seconds, session_cases = 0.0, 0
    for r in runs:
        identity = r['identity']
        cases = sorted(identity['data']['split']['dev'])
        todo = [c for c in cases if not (output / 'cases' / f'{c}.npz').exists()]
        if args.max_cases is not None:  # 只用于试跑：每个 run 最多再预测这么多例，可随后续跑补齐
            todo = todo[:args.max_cases]
        name = r['run_dir'].name
        fold_label = f"[Fold {r['header']['fold']}/{identity['data']['split'].get('folds', len(runs))}]"
        if not todo:
            write(fold_report(fold_label, r, cases, output, None, None, None, done=True))
            continue
        run_started = time.perf_counter()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        model, channels_last = build_model(identity, r['state'], device)
        ledger = ledger_dice(r['run_dir'], r['header']['global_step'])
        dataset = dataset_for(identity, args.source, args.data_cache, todo)
        threshold = identity['threshold']
        bar = progress_bar(len(todo), 0, f"Fold {r['header']['fold']} Predict")
        for index, case in enumerate(todo):
            started = time.perf_counter()
            sample = dataset[index]
            image = sample.image.unsqueeze(0).float().to(device)
            if channels_last:
                image = image.contiguous(memory_format=torch.channels_last_3d)
            with torch.inference_mode():
                probs = model(image).final_logits.float().sigmoid()[0].cpu().numpy()
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            targets = region_targets(sample.label.unsqueeze(0))[0].numpy().astype(bool)
            hard = probs >= threshold
            meta = dict(case_id=case, fold=r['header']['fold'], run=name,
                        dice_05=[dice(hard[i], targets[i]) for i in range(3)], ledger_dice=ledger.get(case),
                        seconds=time.perf_counter() - started)
            # ET 概率存 float16（阈值扫描需要连续值）；WT/TC 只用 0.5 阈值的结果，按位压缩
            save_atomic(output / 'cases' / f'{case}.npz', et_prob=probs[2].astype(np.float16),
                        wt05=np.packbits(hard[0]), tc05=np.packbits(hard[1]), shape=np.array(probs.shape[1:]),
                        meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8))
            session_seconds += meta['seconds']
            session_cases += 1
            bar.update(1)
        bar.close()
        peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None
        remaining = total_cases - sum((output / 'cases' / f'{c}.npz').exists() for q in runs for c in q['identity']['data']['split']['dev'])
        write(fold_report(fold_label, r, cases, output, peak, time.perf_counter() - run_started,
                          session_seconds / session_cases * remaining))
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def fold_report(label, run, cases, output, peak, seconds, eta, done=False):
    """一折的报告块：已预测病例的 0.5 阈值平均 Dice、与训练时验证记录的最大差、显存峰值、用时。"""
    metas = [load_case(output / 'cases' / f'{c}.npz')['meta'] for c in cases if (output / 'cases' / f'{c}.npz').exists()]
    means = [np.mean([d for d in m['dice_05'] if d is not None]) for m in metas if any(d is not None for d in m['dice_05'])]
    gaps = [abs(a - b) for m in metas if m['ledger_dice'] for a, b in zip(m['dice_05'], m['ledger_dice'])
            if a is not None and b is not None]
    gap = max(gaps) if gaps else None
    status = ('[INFO] No training ledger to compare with' if gap is None else
              f'[WARN] Dice differs from the training ledger by {gap:.4f}' if gap > 1e-4 else
              '[INFO] Already predicted; matches the training ledger' if done else
              '[INFO] Dice at 0.5 matches the training ledger')
    return report_block(label, [('Cases', f'{len(metas)}/{len(cases)}', 'Val Dice', f'{np.mean(means):.4f}' if means else '-'),
                                ('Ledger Gap', '-' if gap is None else f'{gap:.4f}', 'GPU Peak',
                                 '-' if done else f'{peak / 2**30:.2f} GiB' if peak is not None else 'CPU'),
                                ('Model', f"fold {run['header']['fold']}", 'Time', '-' if seconds is None else duration(seconds))],
                        status, 'ETA -' if eta is None else f'ETA {duration(eta)}')


# ---------------------------------------------------------------- 分析

def load_case(path):
    data = np.load(path)
    shape = tuple(int(v) for v in data['shape'])
    unpack = lambda key: np.unpackbits(data[key])[:int(np.prod(shape))].reshape(shape).astype(bool)
    return dict(et_prob=data['et_prob'].astype(np.float32), wt05=unpack('wt05'), tc05=unpack('tc05'),
                meta=json.loads(bytes(data['meta']).decode()))


def category(gt_et_voxels):
    return 'no_et' if gt_et_voxels == 0 else 'small_et' if gt_et_voxels < SMALL_ET else 'large_et'


def auc(positive, negative):
    """Mann–Whitney AUC（并列计一半）；任一组为空返回 None。"""
    pos, neg = np.asarray(positive, float), np.asarray(negative, float)
    if not len(pos) or not len(neg):
        return None
    from scipy.stats import rankdata
    ranks = rankdata(np.concatenate([pos, neg]))
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def components(case, prob, level, image, wt05, tc05, gt_et, brain, edge_distance, tc_distance):
    """一个病例在某一阈值下的 ET 连通块（26 连通）及其特征；真值只用于标注真块/误报块。"""
    from scipy import ndimage
    mask = prob >= level
    labels, count = ndimage.label(mask, structure=np.ones((3, 3, 3), bool))
    rows = []
    if not count:
        return rows
    index = np.arange(1, count + 1)
    voxels = ndimage.sum(mask, labels, index)
    overlap = ndimage.sum(gt_et, labels, index)
    shell_struct = np.ones((3, 3, 3), bool)
    objects = ndimage.find_objects(labels)
    for k, box in enumerate(objects, start=1):
        pad = tuple(slice(max(s.start - 3, 0), s.stop + 3) for s in box)
        comp = labels[pad] == k
        p = prob[pad][comp]
        shell = ndimage.binary_dilation(comp, shell_struct, iterations=2) & ~comp & brain[pad]
        t1, t1ce = image[0][pad], image[1][pad]
        rows.append(dict(
            case_id=case, level=level, voxels=int(voxels[k - 1]), true_block=bool(overlap[k - 1] > 0),
            log_voxels=float(np.log10(voxels[k - 1])), max_prob=float(p.max()), mean_prob=float(p.mean()),
            frac_in_pred_tc=float(tc05[pad][comp].mean()), frac_in_pred_wt=float(wt05[pad][comp].mean()),
            dist_to_pred_tc=float(tc_distance[pad][comp].min()), dist_to_brain_edge=float(edge_distance[pad][comp].max()),
            **{f'z_{m}': float(image[i][pad][comp].mean()) for i, m in enumerate(MODALITIES)},
            enhancement=float((t1ce[comp] - t1[comp]).mean()),
            t1ce_contrast=float(t1ce[comp].mean() - t1ce[shell].mean()) if shell.any() else 0.0))
    return rows


def analyze_case(path, sample_loader):
    from scipy import ndimage
    from organ_relation.losses import region_targets
    case = load_case(path)
    meta = case['meta']
    sample = sample_loader(meta)
    import torch
    targets = region_targets(sample.label.unsqueeze(0))[0].numpy().astype(bool)
    image = sample.image.numpy()
    gt_wt, gt_tc, gt_et = targets
    prob = case['et_prob']
    if prob.shape != gt_et.shape:
        raise ValueError(f"{meta['case_id']}: prediction and label grids differ")
    gt_voxels = int(gt_et.sum())
    cat = category(gt_voxels)
    brain = (image != 0).any(0)
    edge_distance = ndimage.distance_transform_edt(brain)
    tc_distance = ndimage.distance_transform_edt(~case['tc05']) if case['tc05'].any() else np.full(prob.shape, 999.0)
    sweep = []
    for level in THRESHOLDS:
        pred = prob >= level
        tp = int((pred & gt_et).sum())
        d_et = dice(pred, gt_et)
        d_wt, d_tc = dice(case['wt05'], gt_wt), dice(case['tc05'], gt_tc)
        valid = [d for d in (d_wt, d_tc, d_et) if d is not None]
        sweep.append(dict(case_id=meta['case_id'], fold=meta['fold'], category=cat, gt_et_voxels=gt_voxels, threshold=level,
                          pred_et_voxels=int(pred.sum()), tp_voxels=tp, fp_voxels=int((pred & ~gt_et).sum()),
                          detected=tp > 0, dice_et=d_et, dice_wt=d_wt, dice_tc=d_tc,
                          case_mean=sum(valid) / len(valid) if valid else None))
    rows = []
    for level in COMPONENT_LEVELS:
        for row in components(meta['case_id'], prob, level, image, case['wt05'], case['tc05'], gt_et, brain,
                              edge_distance, tc_distance):
            rows.append(dict(row, fold=meta['fold'], category=cat))
    threshold = dict(case_id=meta['case_id'], fold=meta['fold'], category=cat, gt_et_voxels=gt_voxels,
                     max_prob_in_gt_et=float(prob[gt_et].max()) if gt_voxels else None,
                     max_prob_outside_gt_et=float(prob[~gt_et & brain].max()) if brain.any() else None,
                     dice_05=meta['dice_05'], ledger_dice=meta['ledger_dice'])
    return dict(sweep=sweep, components=rows, threshold=threshold)


def logistic_cv(rows, features, folds_key='fold'):
    """按折交叉验证的 L2 逻辑回归（特征先在训练折上标准化）；返回合并后的 AUC。"""
    from scipy.optimize import minimize
    x = np.array([[r[f] for f in features] for r in rows], float)
    y = np.array([r['true_block'] for r in rows], float)
    groups = np.array([r[folds_key] for r in rows])
    scores = np.full(len(rows), np.nan)
    for g in np.unique(groups):
        train, test = groups != g, groups == g
        if len(np.unique(y[train])) < 2 or not test.any():
            continue
        mu, sd = x[train].mean(0), x[train].std(0) + 1e-9
        xt = np.c_[np.ones(train.sum()), (x[train] - mu) / sd]

        def loss(w):
            z = xt @ w
            return np.sum(np.logaddexp(0, z) - y[train] * z) + .5 * np.sum(w[1:] ** 2)
        w = minimize(loss, np.zeros(xt.shape[1]), method='L-BFGS-B').x
        scores[test] = np.c_[np.ones(test.sum()), (x[test] - mu) / sd] @ w
    keep = ~np.isnan(scores)
    return auc(scores[keep & (y == 1)], scores[keep & (y == 0)])


def write_csv(path, rows):
    header = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for r in rows:
            writer.writerow(['' if r.get(k) is None else (f'{r[k]:.6g}' if isinstance(r[k], float) else r[k]) for k in header])


def summarize(sweep, comps, thresholds):
    lines = []
    cats = {c: [t for t in thresholds if t['category'] == c] for c in ('small_et', 'no_et', 'large_et')}
    lines.append(f"cases: {len(thresholds)} (small ET {len(cats['small_et'])}, no ET {len(cats['no_et'])}, "
                 f"larger ET {len(cats['large_et'])}); small ET = ground-truth ET 1-{SMALL_ET - 1} voxels")
    matched = [(t['dice_05'][i], t['ledger_dice'][i]) for t in thresholds if t['ledger_dice'] for i in range(3)
               if t['dice_05'][i] is not None and t['ledger_dice'][i] is not None]
    if matched:
        diff = np.abs([a - b for a, b in matched])
        lines.append(f'check vs training validation ledger: {len(matched)} case-region Dice, mean |diff| {diff.mean():.4f}, max {diff.max():.4f}')
    lines.append('\n== ET threshold sweep (WT/TC fixed at 0.5)')
    lines.append('thr    small ET found  small ET Dice  no-ET FP cases  no-ET FP voxels(median)  ET Dice(has ET)  ET Dice(project)  mean Dice')
    for level in THRESHOLDS:
        s = [r for r in sweep if r['threshold'] == level]
        small = [r for r in s if r['category'] == 'small_et']
        none = [r for r in s if r['category'] == 'no_et']
        has = [r['dice_et'] for r in s if r['category'] != 'no_et']
        proj = [r['dice_et'] for r in s if r['dice_et'] is not None]
        means = [r['case_mean'] for r in s if r['case_mean'] is not None]
        fp = [r['fp_voxels'] for r in none if r['fp_voxels']]
        lines.append(f"{level:<6} {sum(r['detected'] for r in small):>3}/{len(small):<11} "
                     f"{np.mean([r['dice_et'] for r in small]) if small else float('nan'):>12.3f}  "
                     f"{sum(r['pred_et_voxels'] > 0 for r in none):>5}/{len(none):<9} "
                     f"{int(np.median(fp)) if fp else 0:>20}  {np.mean(has):>15.4f}  {np.mean(proj):>15.4f}  {np.mean(means):>9.4f}")
    lines.append('\n== case-level thresholds')
    small_q = [t['max_prob_in_gt_et'] for t in cats['small_et']]
    none_q = [t['max_prob_outside_gt_et'] for t in cats['no_et']]
    q = lambda v: ', '.join(f'{x:.3g}' for x in sorted(v, reverse=True))
    lines.append(f'small ET, max ET probability inside ground-truth ET (to recover, threshold must be <= this): {q(small_q)}')
    lines.append(f'no ET, max ET probability anywhere in the brain (a false positive appears at <= this): {q(none_q)}')
    sep = auc(small_q, none_q)
    lines.append(f"case-level separability AUC (small ET vs no ET): {f'{sep:.3f}' if sep is not None else '-'}")
    for level in COMPONENT_LEVELS:
        c = [r for r in comps if r['level'] == level]
        small_true = [r for r in c if r['true_block'] and r['category'] == 'small_et']
        fp_none = [r for r in c if not r['true_block'] and r['category'] == 'no_et']
        fp_all = [r for r in c if not r['true_block']]
        true_all = [r for r in c if r['true_block']]
        lines.append(f'\n== blocks at ET probability >= {level}: true {len(true_all)} (in small-ET cases {len(small_true)}), '
                     f'false {len(fp_all)} (in no-ET cases {len(fp_none)})')
        lines.append('feature             AUC small-ET true vs no-ET false   AUC all true vs all false   median true-small | false-noET')
        for f in FEATURES:
            a1 = auc([r[f] for r in small_true], [r[f] for r in fp_none])
            a2 = auc([r[f] for r in true_all], [r[f] for r in fp_all])
            med = lambda rows: f'{np.median([r[f] for r in rows]):.3g}' if rows else '-'
            fa = lambda v: f'{v:.3f}' if v is not None else '  -  '
            lines.append(f'{f:<20} {fa(a1):>14}                     {fa(a2):>10}              {med(small_true):>10} | {med(fp_none)}')
        lr_small = logistic_cv(small_true + fp_none, FEATURES) if small_true and fp_none else None
        lr_all = logistic_cv(c, FEATURES) if true_all and fp_all else None
        fa = lambda v: f'{v:.3f}' if v is not None else '-'
        lines.append(f'logistic regression, cross-validated by fold: small-ET true vs no-ET false AUC {fa(lr_small)}; '
                     f'all true vs all false AUC {fa(lr_all)}')
    lines.append('\nAUC: 0.5 = no separation; values far from 0.5 in either direction separate the groups.')
    return '\n'.join(lines)


def analyze(args):
    output = args.output.resolve()
    header = json.loads((output / 'header.json').read_text())
    if header.get('schema') != SCHEMA:
        raise ValueError('not a small-ET output directory')
    from organ_relation.training.state import load_checkpoint  # noqa: F401  确保包可导入
    runs = {}
    for h in header['runs']:
        identity = json.loads((Path(h['run_dir']) / 'run.json').read_text())['identity']
        runs[h['fold']] = identity
    loaders = {}

    def sample_loader(meta):
        fold = meta['fold']
        if fold not in loaders:
            identity = runs[fold]
            cases = sorted(identity['data']['split']['dev'])
            loaders[fold] = (dataset_for(identity, header['source'], header['data_cache'], cases), cases)
        dataset, cases = loaders[fold]
        return dataset[cases.index(meta['case_id'])]
    cache = output / 'analysis_cache'
    cache.mkdir(exist_ok=True)
    key = hashlib.sha256(json.dumps([THRESHOLDS, COMPONENT_LEVELS, SMALL_ET, FEATURES]).encode()).hexdigest()[:12]
    sweep, comps, thresholds = [], [], []
    files = sorted((output / 'cases').glob('*.npz'))
    expected = sum(len(json.loads((Path(h['run_dir']) / 'run.json').read_text())['identity']['data']['split']['dev'])
                   for h in header['runs'])
    started, bar = time.perf_counter(), progress_bar(len(files), 0, 'Analyze')
    for index, path in enumerate(files):
        done = cache / f'{path.stem}.{key}.json'
        if done.exists():
            result = json.loads(done.read_text())
        else:
            result = analyze_case(path, sample_loader)
            tmp = done.with_suffix('.tmp')
            tmp.write_text(json.dumps(result))
            os.replace(tmp, done)
        bar.update(1)
        sweep += result['sweep']
        comps += result['components']
        thresholds.append(result['threshold'])
    write_csv(output / 'sweep_cases.csv', sweep)
    write_csv(output / 'components.csv', comps)
    write_csv(output / 'case_thresholds.csv', thresholds)
    text = summarize(sweep, comps, thresholds)
    if len(files) < expected:
        text = f'WARNING: only {len(files)}/{expected} cases predicted so far\n' + text
    bar.close()
    (output / 'summary.txt').write_text(text + '\n')
    write(end_block(f'[DONE] Analyzed {len(files)} cases', f'Time {duration(time.perf_counter() - started)}', '',
                    'see summary.txt'))
    print(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('run', help='predict (resumable), then analyze')
    run.add_argument('--run', type=Path, action='append', required=True, help='run directory, one per fold')
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--checkpoint-name', default='last.ckpt')
    run.add_argument('--source', type=Path, help='defaults to the source saved in the runs; metadata must match')
    run.add_argument('--data-cache', type=Path)
    run.add_argument('--device', default='cuda:0')
    run.add_argument('--threads', type=int, default=4)
    run.add_argument('--allow-source-change', action='store_true')
    run.add_argument('--max-cases', type=int, help='trial only: predict at most this many more cases per run')
    report = commands.add_parser('analyze', help='analyze existing predictions only')
    report.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'run':
            predict(args)
        analyze(args)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print('small-ET experiment stopped: ' + str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
