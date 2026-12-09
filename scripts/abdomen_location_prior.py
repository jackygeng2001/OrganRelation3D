"""Abdominal location-prior experiment on AMOS22 CT: do neighbour-organ maps recover hard small organs?

同一个 3D U-Net、同样的训练设置，只改输入通道，比较目标器官（胰腺、胆囊）的分割：
  G1   只输入 CT；
  G1b  同 G1，换一个种子（估计"只换种子"的差异）；
  G2   CT + 锚点模型预测的邻近器官（肝、胃、脾）概率图——实际可用的情况；
       训练病例的概率图来自五折交叉预测（每例由没见过它的锚点模型预测），测试病例来自用全部训练病例训练的锚点模型；
  G3   CT + 真实标注的邻近器官掩码——上限，只用于判断这条路最多能好多少。
重点看失败病例（漏分、位置错、Dice < 0.5、无胆囊病例的误报）：G1 失败的病例，G2/G3/G1b 各救回几例、又新增几例失败。

一条命令依次完成全部阶段，可随时中断，再执行同一条命令从断点继续：
  python scripts/abdomen_location_prior.py run --data-root /home/geng/datasets/AMOS22/amos22 \
      --work-dir /home/geng/projects/OrganRelation3D/outputs/abdomen_location_prior --device cuda:0
阶段：prepare（重采样到 1.5×1.5×3 mm、HU 窗口归一化）→ 锚点模型五折 + 全量 → 目标模型 G1、G1b、G2、G3 → 评估。
每个模型每轮结束保存 checkpoint（模型、优化器、学习率进度、全部随机状态）；推理逐例保存，已完成的跳过。
官方验证集的 100 例 CT 只作测试集，不参与训练、选轮或调参；所有模型训练固定轮数、取最后一轮。
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
# 终端输出与主训练相同：检查清单、64 列每轮报告、结束块、ASCII 进度条
from organ_relation.training.console import checklist, duration, end_block, progress_bar, report_block, write  # noqa: E402

CONFIG = ROOT / 'configs/abdomen/location_prior.json'


# ---------------------------------------------------------------- 工具

def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=1))
    os.replace(tmp, path)


def atomic_npz(path, **arrays):
    tmp = path.with_name(path.stem + '.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def gib(value):
    return f'{value / 2**30:.2f} GiB' if value is not None else 'CPU'


def environment_items(device):
    """检查清单里的设备与代码版本两项。"""
    import torch
    from organ_relation.provenance import git_state
    if device.type == 'cuda':
        name = torch.cuda.get_device_name(device)
        name += f", ROCm {'.'.join(torch.version.hip.split('.')[:2])}" if torch.version.hip else f', CUDA {torch.version.cuda}'
    else:
        name = 'CPU'
    git = git_state()
    code = (f"{git['commit'][:7]} ({'dirty' if git.get('dirty') else 'clean'})" if git.get('commit') else '-')
    return [('Device', name), ('Code', code + f", PyTorch {torch.__version__.split('+')[0]}")]


def config_digest(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- 数据准备

def list_ct(data_root):
    """官方训练集 CT（编号 ≤ 500）作训练，官方验证集 CT 作测试。"""
    out = {}
    for split, name in (('Tr', 'train'), ('Va', 'test')):
        files = sorted(f for f in os.listdir(data_root / f'images{split}')
                       if f.startswith('amos_') and f.endswith('.nii.gz') and int(f[5:9]) <= 500)
        out[name] = [(f[:9], data_root / f'images{split}' / f, data_root / f'labels{split}' / f) for f in files]
    return out


def resample_case(item, spacing, window):
    """RAS 规范方向；图像线性插值、标签最近邻，到目标间距；HU 截断到窗口后线性映射到 [0,1]。数组轴序 (z, y, x)。"""
    import nibabel as nib
    from scipy import ndimage
    case, image_path, label_path = item
    image = nib.as_closest_canonical(nib.load(str(image_path)))
    label = nib.as_closest_canonical(nib.load(str(label_path)))
    if image.shape != label.shape or not np.allclose(image.affine, label.affine, atol=1e-3):
        raise ValueError(f'{case}: image and label grids differ')
    source = np.array(image.header.get_zooms()[:3], float)
    factors = source / np.array(spacing, float)
    hu = np.asarray(image.dataobj, np.float32)
    lab = np.asarray(label.dataobj).astype(np.uint8)
    hu = ndimage.zoom(hu, factors, order=1, mode='nearest', grid_mode=True)
    lab = ndimage.zoom(lab, factors, order=0, mode='nearest', grid_mode=True)
    lo, hi = window
    image01 = (np.clip(hu, lo, hi) - lo) / (hi - lo)
    meta = dict(case=case, source_spacing=source.tolist(), source_shape=list(image.shape), shape_zyx=list(lab.shape[::-1]))
    return case, image01.transpose(2, 1, 0).astype(np.float16), lab.transpose(2, 1, 0), meta


def prepare(cfg, data_root, work, workers):
    out = work / 'data'
    out.mkdir(parents=True, exist_ok=True)
    marker = out / 'done.json'
    key = dict(spacing=cfg['spacing_xyz_mm'], window=cfg['hu_window'], root=str(data_root))
    if marker.exists():
        if json.loads(marker.read_text())['key'] != key:
            raise ValueError('prepared data were made with other settings; choose a new --work-dir')
        return json.loads(marker.read_text())['splits']
    cases = list_ct(data_root)
    items = [i for split in cases.values() for i in split if not (out / f'{i[0]}.npz').exists()]
    from multiprocessing import Pool
    started, bar = time.perf_counter(), progress_bar(len(items), 0, 'Prepare')
    with Pool(workers) as pool:
        for case, image, label, meta in pool.imap_unordered(
                _resample_worker, [(i, cfg['spacing_xyz_mm'], cfg['hu_window']) for i in items]):
            atomic_npz(out / f'{case}.npz', image=image, label=label, meta=np.frombuffer(json.dumps(meta).encode(), np.uint8))
            bar.update(1)
    bar.close()
    write(end_block(f'[DONE] Resampled {len(items)} CT cases', 'Prepare', '', f'Time {duration(time.perf_counter() - started)}'))
    splits = {name: [c for c, _, _ in items_] for name, items_ in cases.items()}
    atomic_json(marker, dict(key=key, splits=splits))
    return splits


def _resample_worker(args):
    return resample_case(*args)


class Store:
    """把需要的病例全部读进内存（float16 图像、uint8 标签与先验）。"""

    def __init__(self, work, cases, prior=None):
        self.cases = list(cases)
        self.image, self.label, self.prior, self.foreground = {}, {}, {}, {}
        for c in self.cases:
            data = np.load(work / 'data' / f'{c}.npz')
            self.image[c], self.label[c] = data['image'], data['label']
            if prior is not None:
                self.prior[c] = prior(c)


def gt_prior(store_label, organs):
    return np.stack([(store_label == v) for v in organs.values()]).astype(np.uint8) * 255


def load_predicted_prior(path):
    return np.load(path)['prob']


# ---------------------------------------------------------------- 模型与训练

def network(cfg, in_channels, out_channels):
    from monai.networks.nets import UNet
    n = cfg['network']
    return UNet(spatial_dims=3, in_channels=in_channels, out_channels=out_channels, channels=n['channels'],
                strides=n['strides'], num_res_units=n['num_res_units'])


def model_input(image, prior):
    """CT（0–1）加可选的先验通道（uint8 0–255 → 0–1）。"""
    x = image.astype(np.float32)[None]
    if prior is not None:
        x = np.concatenate([x, prior.astype(np.float32) / 255.0])
    return x


def sample_patch(rng, store, case, outputs, cfg):
    """训练块：以 foreground_fraction 的概率以目标结构内随机一点为中心，否则在全体积内均匀取中心；体积不足时补零。
    先裁剪再转换类型；目标结构的体素坐标每例只算一次。"""
    image, label = store.image[case], store.label[case]
    prior = store.prior.get(case)
    size = np.array(cfg['patch_zyx'])
    shape = np.array(image.shape)
    center = None
    if rng.random() < cfg['foreground_fraction']:
        key = (case, tuple(outputs.values()))
        if key not in store.foreground:
            store.foreground[key] = np.argwhere(np.isin(label, list(outputs.values()))).astype(np.int32)
        fg = store.foreground[key]
        if len(fg):
            center = fg[rng.integers(len(fg))]
    if center is None:
        center = np.array([rng.integers(s) for s in shape])
    start = center - size // 2
    src = tuple(slice(max(a, 0), min(a + s, d)) for a, s, d in zip(start, size, shape))
    dst = tuple(slice(sl.start - a, sl.stop - a) for sl, a in zip(src, start))
    x = model_input(image[src], None if prior is None else prior[(slice(None), *src)])
    crop = label[src]
    px = np.zeros((x.shape[0], *size), np.float32)
    py = np.zeros((len(outputs), *size), np.float32)
    px[(slice(None), *dst)] = x
    py[(slice(None), *dst)] = np.stack([(crop == v) for v in outputs.values()])
    aug = cfg['intensity_augmentation']
    px[0] = px[0] * (1 + rng.uniform(-aug['scale'], aug['scale'])) + rng.uniform(-aug['shift'], aug['shift'])
    return px, py


def loss_fn(logits, target):
    import torch
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    p = logits.sigmoid()
    dims = (0, 2, 3, 4)
    dice = 1 - (2 * (p * target).sum(dims) + 1e-5) / (p.sum(dims) + target.sum(dims) + 1e-5)
    return bce + dice.mean()


def capture_rng(rng, device):
    import torch
    state = dict(numpy=rng.bit_generator.state, torch=torch.get_rng_state())
    if device.type == 'cuda':
        state['cuda'] = torch.cuda.get_rng_state(device)
    return state


def restore_rng(rng, state, device):
    import torch
    rng.bit_generator.state = state['numpy']
    torch.set_rng_state(state['torch'])
    if device.type == 'cuda' and 'cuda' in state:
        torch.cuda.set_rng_state(state['cuda'], device)


def train_model(model_dir, store, outputs, in_channels, cfg, schedule, seed, device, *, stop_after=None,
                inputs_text='CT', fold_text='-'):
    """固定轮数训练，每轮结束原子保存完整状态；已有 checkpoint 时严格续跑。返回最后一轮的模型。"""
    import torch
    name = model_dir.name
    short = name.replace('anchor_fold', 'anchor ').replace('anchor_full', 'anchor all')  # 报告栏宽 10 字符
    model_dir.mkdir(parents=True, exist_ok=True)
    final = model_dir / 'final.pt'
    identity = dict(config=config_digest(cfg), outputs=outputs, in_channels=in_channels, cases=store.cases,
                    schedule=schedule, seed=seed)
    if final.exists():
        state = torch.load(final, map_location='cpu', weights_only=False)
        if state['identity'] != identity:
            raise ValueError(f'{model_dir}: finished model was trained under another identity')
        model = network(cfg, in_channels, len(outputs)).to(device)
        model.load_state_dict(state['model'])
        write(end_block('[INFO] Already trained, final model loaded', f'Model {name}'))
        return model
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = network(cfg, in_channels, len(outputs)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['optimizer']['lr'], weight_decay=cfg['optimizer']['weight_decay'])
    total = schedule['epochs'] * schedule['iterations_per_epoch']
    lr_at = lambda step: cfg['optimizer']['lr'] * (1e-3 + (1 - 1e-3) * 0.5 * (1 + math.cos(math.pi * step / total)))
    epoch = 0
    checkpoint = model_dir / 'last.pt'
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if state['identity'] != identity:
            raise ValueError(f'{model_dir}: checkpoint belongs to another identity; not resumed')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        restore_rng(rng, state['rng'], device)
        epoch = state['epoch']
    autocast = dict(device_type='cuda', dtype=torch.bfloat16) if device.type == 'cuda' else None
    history = model_dir / 'history.jsonl'
    epochs, iterations = schedule['epochs'], schedule['iterations_per_epoch']
    net, aug = cfg['network'], cfg['intensity_augmentation']
    write(checklist([
        ('Run', f'abdomen_location_prior / {name}'), ('Fold', fold_text), *environment_items(device),
        ('Dataset', f'AMOS22 CT, {len(store.cases)} train cases'),
        ('Data', 'x'.join(f'{v:g}' for v in cfg['spacing_xyz_mm']) + f" mm, HU {cfg['hu_window'][0]}..{cfg['hu_window'][1]}, "
                 + 'patch ' + 'x'.join(map(str, cfg['patch_zyx']))),
        ('Model', f'MONAI UNet {net["channels"][0]}-{net["channels"][-1]}, {in_channels} in / {len(outputs)} out'),
        ('Inputs', inputs_text),
        ('Params', f'{sum(p.numel() for p in model.parameters()):,}'),
        ('Loss', 'BCE + Dice, ' + ' / '.join(outputs)),
        ('Precision', 'bf16 autocast' if autocast else 'FP32'),
        ('Optimizer', f"AdamW, lr {cfg['optimizer']['lr']:.2e} cosine, wd {cfg['optimizer']['weight_decay']:g}, batch {cfg['batch_size']}"),
        ('Epochs', f'max {epochs} x {iterations} steps, no validation'),
        ('Augment', f"intensity +-{aug['scale']:g}, no flip"),
        ('Checkpoint', 'every epoch'),
        ('Resume', f'after epoch {epoch}/{epochs}' if epoch else 'fresh run')]))
    session_seconds, session_epochs = 0.0, 0
    while epoch < schedule['epochs']:
        model.train()
        started, losses = time.perf_counter(), []
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        bar = progress_bar(iterations, 0, f'Model {name} Epoch {epoch + 1}/{epochs}')
        for it in range(schedule['iterations_per_epoch']):
            step = epoch * schedule['iterations_per_epoch'] + it
            for group in optimizer.param_groups:
                group['lr'] = lr_at(step)
            batch = [sample_patch(rng, store, store.cases[rng.integers(len(store.cases))], outputs, cfg)
                     for _ in range(cfg['batch_size'])]
            x = torch.from_numpy(np.stack([b[0] for b in batch])).to(device)
            y = torch.from_numpy(np.stack([b[1] for b in batch])).to(device)
            optimizer.zero_grad(set_to_none=True)
            if autocast:
                with torch.autocast(**autocast):
                    logits = model(x)
            else:
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            if not torch.isfinite(loss):
                raise RuntimeError(f'{model_dir.name}: non-finite loss at epoch {epoch + 1}')
            loss.backward()
            optimizer.step()
            losses.append(float(loss))
            seconds_per_step = (time.perf_counter() - started) / (it + 1)
            bar.set_postfix_str(f'loss {np.mean(losses):.3f} ETA {duration(seconds_per_step * (iterations - it - 1))}', refresh=False)
            bar.update(1)
        bar.close()
        epoch += 1
        row = dict(epoch=epoch, loss=float(np.mean(losses)), lr=lr_at(epoch * schedule['iterations_per_epoch'] - 1),
                   seconds=time.perf_counter() - started)
        tmp = model_dir / 'last.tmp.pt'
        torch.save(dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        rng=capture_rng(rng, device), epoch=epoch), tmp)
        os.replace(tmp, checkpoint)
        with history.open('a') as stream:  # 日志在 checkpoint 之后追加；续跑时以 checkpoint 为准
            stream.write(json.dumps(row) + '\n')
        session_seconds += row['seconds']
        session_epochs += 1
        peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None
        write(report_block(f'[Epoch {epoch:03d}/{epochs:03d}]',
                           [('Train Loss', f"{row['loss']:.4f}", 'Val Dice', '-'),
                            ('Lr', f"{row['lr']:.2e}", 'GPU Peak', gib(peak)),
                            ('Model', short, 'Time', duration(row['seconds']))],
                           '[INFO] No validation; the last epoch is used',
                           f'ETA {duration(session_seconds / session_epochs * (epochs - epoch))}'))
        if stop_after is not None and epoch >= stop_after:
            return None
    tmp = model_dir / 'final.tmp.pt'
    torch.save(dict(identity=identity, model=model.state_dict()), tmp)
    os.replace(tmp, final)
    trained = sum(json.loads(line)['seconds'] for line in history.read_text().splitlines() if line.strip())
    write(end_block(f'[DONE] Reached the maximum of {epochs} epochs', f'Model {name}', '', f'Train {duration(trained)}'))
    return model


def predict(model, cases, store_loader, out_dir, cfg, device, outputs):
    """滑窗推理，逐例保存 uint8 概率（0–255）；已存在的病例跳过。"""
    import torch
    from monai.inferers import sliding_window_inference
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in cases if not (out_dir / f'{c}.npz').exists()]
    if not todo:
        return
    model.eval()
    inf = cfg['inference']
    started, bar = time.perf_counter(), progress_bar(len(todo), 0, f'Predict {out_dir.name}')
    for c in todo:
        image, prior = store_loader(c)
        x = torch.from_numpy(model_input(image, prior))[None].to(device)
        with torch.inference_mode():
            if device.type == 'cuda':
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    logits = sliding_window_inference(x, cfg['patch_zyx'], inf['sw_batch_size'], model,
                                                      overlap=inf['overlap'], mode='gaussian')
            else:
                logits = sliding_window_inference(x, cfg['patch_zyx'], inf['sw_batch_size'], model,
                                                  overlap=inf['overlap'], mode='gaussian')
        prob = logits.float().sigmoid()[0].cpu().numpy()
        atomic_npz(out_dir / f'{c}.npz', prob=np.round(prob * 255).astype(np.uint8),
                   organs=np.array(list(outputs)))
        bar.update(1)
    bar.close()
    write(end_block(f'[DONE] Predicted {len(todo)} cases', f'Output {out_dir.name}', '',
                    f'Time {duration(time.perf_counter() - started)}'))


# ---------------------------------------------------------------- 阶段

def anchor_stage(cfg, work, splits, device, stop_after=None):
    """锚点模型：训练集五折交叉预测（得到训练病例的先验）+ 全量训练预测测试集。"""
    organs = cfg['anchor_organs']
    train = splits['train']
    rng = np.random.default_rng(cfg['seeds']['main'])
    order = list(rng.permutation(len(train)))
    k = cfg['anchor']['folds']
    folds = [[train[i] for i in order[f::k]] for f in range(k)]
    prior_dir = work / 'prior_predicted'
    jobs = [(f'anchor_fold{f}', [c for c in train if c not in folds[f]], folds[f]) for f in range(k)]
    jobs.append(('anchor_full', train, splits['test']))
    for name, fit, apply in jobs:
        if all((prior_dir / f'{c}.npz').exists() for c in apply):
            continue
        store = Store(work, fit)
        fold_text = (f"anchor {name[len('anchor_fold'):]}/{k}, {len(fit)} fit / {len(apply)} predicted"
                     if name.startswith('anchor_fold') else f'- (all {len(fit)} training cases)')
        model = train_model(work / 'models' / name, store, organs, 1, cfg, cfg['anchor'], cfg['seeds']['main'], device,
                            stop_after=stop_after, inputs_text='CT', fold_text=fold_text)
        if model is None:
            return False
        del store
        predict(model, apply, lambda c: (np.load(work / 'data' / f'{c}.npz')['image'], None), prior_dir, cfg, device, organs)
    atomic_json(work / 'prior_predicted' / 'folds.json', dict(folds=folds))
    return True


def group_stage(cfg, work, splits, device, groups, stop_after=None):
    targets, anchors = cfg['target_organs'], cfg['anchor_organs']
    for name in groups:
        spec = cfg['groups'][name]
        out_dir = work / 'predictions' / name
        if all((out_dir / f'{c}.npz').exists() for c in splits['test']):
            continue
        if spec['inputs'] == 'ct':
            prior = None
        elif spec['inputs'] == 'ct+predicted_prior':
            prior = lambda c: load_predicted_prior(work / 'prior_predicted' / f'{c}.npz')
        elif spec['inputs'] == 'ct+ground_truth_prior':
            prior = lambda c: gt_prior(np.load(work / 'data' / f'{c}.npz')['label'], anchors)
        else:
            raise ValueError(f'unknown inputs {spec["inputs"]}')
        channels = 1 + (0 if prior is None else len(anchors))
        store = Store(work, splits['train'], prior)
        inputs_text = {'ct': 'CT', 'ct+predicted_prior': 'CT + predicted ' + '/'.join(anchors),
                       'ct+ground_truth_prior': 'CT + true ' + '/'.join(anchors)}[spec['inputs']]
        model = train_model(work / 'models' / name, store, targets, channels, cfg, cfg['target'],
                            cfg['seeds'][spec['seed']], device, stop_after=stop_after, inputs_text=inputs_text,
                            fold_text=f"- (official split, seed {cfg['seeds'][spec['seed']]})")
        if model is None:
            return False
        del store
        predict(model, splits['test'], lambda c: (np.load(work / 'data' / f'{c}.npz')['image'], None if prior is None else prior(c)),
                out_dir, cfg, device, targets)
    return True


# ---------------------------------------------------------------- 评估

def classify(pred, gt, low):
    """失败类型：missed（有真值、无预测）、wrong_location（有预测但与真值不重叠）、low_dice、
    false_positive（真值为空却有预测）、ok、absent_ok（都为空，不计分）。"""
    p, g = int(pred.sum()), int(gt.sum())
    if g == 0:
        return ('absent_ok', None) if p == 0 else ('false_positive', 0.0)
    if p == 0:
        return 'missed', 0.0
    tp = int((pred & gt).sum())
    d = 2 * tp / (p + g)
    if tp == 0:
        return 'wrong_location', d
    return ('low_dice' if d < low else 'ok'), d


def centroid_error_mm(pred, gt, spacing_zyx):
    """预测最大连通块质心到真值质心的距离（mm）。"""
    from scipy import ndimage
    if not pred.any() or not gt.any():
        return None
    labels, n = ndimage.label(pred)
    sizes = ndimage.sum(pred, labels, range(1, n + 1))
    largest = labels == (int(np.argmax(sizes)) + 1)
    a, b = np.array(ndimage.center_of_mass(largest)), np.array(ndimage.center_of_mass(gt))
    return float(np.linalg.norm((a - b) * np.array(spacing_zyx)))


def anchor_quality(cfg, work, splits, thr):
    """G2 所用的预测位置图有多准：每例肝/胃/脾的 Dice，以及真实目标器官有多少体素落在某个预测邻近器官里。

    训练病例的位置图来自五折交叉预测，测试病例来自全量锚点模型；真值为空时 Dice 与覆盖比例记为空。
    """
    rows = []
    for split in ('train', 'test'):
        for c in splits[split]:
            prob = load_predicted_prior(work / 'prior_predicted' / f'{c}.npz') >= thr
            label = np.load(work / 'data' / f'{c}.npz')['label']
            row = dict(case=c, split=split)
            for i, (organ, value) in enumerate(cfg['anchor_organs'].items()):
                gt = label == value
                total = int(gt.sum()) + int(prob[i].sum())
                row[f'{organ}_dice'] = 2 * float((gt & prob[i]).sum()) / total if gt.any() else None
            neighbour = prob.any(0)
            for organ, value in cfg['target_organs'].items():
                gt = label == value
                row[f'{organ}_in_neighbour'] = float(neighbour[gt].mean()) if gt.any() else None
            rows.append(row)
    return rows


def evaluate(cfg, work, splits, groups):
    from scipy import stats
    targets = cfg['target_organs']
    low, thr = cfg['evaluation']['low_dice'], round(cfg['inference']['threshold'] * 255)
    spacing_zyx = cfg['spacing_xyz_mm'][::-1]
    rows = []
    for c in splits['test']:
        label = np.load(work / 'data' / f'{c}.npz')['label']
        for g in groups:
            prob = np.load(work / 'predictions' / g / f'{c}.npz')['prob']
            for i, (organ, value) in enumerate(targets.items()):
                gt, pred = label == value, prob[i] >= thr
                status, d = classify(pred, gt, low)
                rows.append(dict(case=c, group=g, organ=organ, status=status, dice=d, gt_voxels=int(gt.sum()),
                                 pred_voxels=int(pred.sum()), centroid_error_mm=centroid_error_mm(pred, gt, spacing_zyx)))
    by = {(r['case'], r['group'], r['organ']): r for r in rows}
    lines, summary = [], {}
    for organ in targets:
        lines.append(f'\n== {organ}')
        lines.append('group  mean Dice  median  failures  (missed / wrong location / Dice<0.5 / false positive)')
        for g in groups:
            rs = [r for r in rows if r['group'] == g and r['organ'] == organ]
            d = [r['dice'] for r in rs if r['dice'] is not None]
            f = {s: sum(r['status'] == s for r in rs) for s in ('missed', 'wrong_location', 'low_dice', 'false_positive')}
            lines.append(f"{g:<6} {np.mean(d):>9.4f} {np.median(d):>7.4f} {sum(f.values()):>9}  "
                         f"({f['missed']} / {f['wrong_location']} / {f['low_dice']} / {f['false_positive']})")
            summary[f'{organ}/{g}'] = dict(mean=float(np.mean(d)), median=float(np.median(d)), failures=f)
        base_fail = [c for c in splits['test'] if by[(c, 'G1', organ)]['status'] not in ('ok', 'absent_ok')]
        lines.append(f'G1 failures: {len(base_fail)} cases')
        for g in groups:
            if g == 'G1':
                continue
            rescued = [c for c in base_fail if by[(c, g, organ)]['status'] in ('ok', 'absent_ok')]
            new = [c for c in splits['test'] if by[(c, 'G1', organ)]['status'] in ('ok', 'absent_ok')
                   and by[(c, g, organ)]['status'] not in ('ok', 'absent_ok')]
            pairs = [(by[(c, 'G1', organ)]['dice'], by[(c, g, organ)]['dice']) for c in splits['test']
                     if by[(c, 'G1', organ)]['dice'] is not None and by[(c, g, organ)]['dice'] is not None]
            diff = np.array([b - a for a, b in pairs])
            fail_diff = np.array([by[(c, g, organ)]['dice'] - by[(c, 'G1', organ)]['dice'] for c in base_fail
                                  if by[(c, g, organ)]['dice'] is not None and by[(c, 'G1', organ)]['dice'] is not None])
            t = stats.ttest_1samp(diff, 0).pvalue if len(diff) > 1 and diff.any() else 1.0
            w = stats.wilcoxon(diff).pvalue if len(diff) > 1 and diff.any() else 1.0
            lines.append(f'{g} vs G1: rescued {len(rescued)}/{len(base_fail)}, new failures {len(new)}; '
                         f'mean Dice {diff.mean():+.4f} (t p={t:.3g}, Wilcoxon p={w:.3g}); '
                         f'on G1 failures {fail_diff.mean() if len(fail_diff) else float("nan"):+.4f}')
            summary[f'{organ}/{g}_vs_G1'] = dict(rescued=rescued, new_failures=new, mean_diff=float(diff.mean()),
                                                 t_p=float(t), wilcoxon_p=float(w),
                                                 failure_cases_mean_diff=float(fail_diff.mean()) if len(fail_diff) else None)
    out = work / 'results'
    out.mkdir(exist_ok=True)
    anchor_rows = anchor_quality(cfg, work, splits, thr)
    lines.append('\n== predicted neighbour maps (anchor model, threshold 0.5)')
    lines.append('split  anchor Dice ' + ' / '.join(cfg['anchor_organs'])
                 + '  |  target voxels inside a predicted neighbour, mean (cases > 10%)')
    for split in ('train', 'test'):
        rs = [r for r in anchor_rows if r['split'] == split]
        dice = ' / '.join(f"{np.mean([r[f'{a}_dice'] for r in rs if r[f'{a}_dice'] is not None]):.4f}"
                          for a in cfg['anchor_organs'])
        cover = []
        for organ in targets:
            v = [r[f'{organ}_in_neighbour'] for r in rs if r[f'{organ}_in_neighbour'] is not None]
            cover.append(f'{organ} {np.mean(v):.4f} ({sum(x > 0.1 for x in v)}/{len(v)})')
        lines.append(f'{split:<6} {dice}  |  ' + ', '.join(cover))
    with (out / 'anchor_quality.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(anchor_rows[0]))
        writer.writeheader()
        writer.writerows(anchor_rows)
    with (out / 'cases.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(out / 'comparisons.json', summary)
    text = (f'test cases: {len(splits["test"])}; groups: {", ".join(groups)}; '
            'G1b is G1 with another seed (run-to-run noise); G3 is an upper bound with ground-truth neighbour masks.'
            + '\n'.join(lines))
    (out / 'summary.txt').write_text(text + '\n')
    write(end_block(f'[DONE] Evaluated {len(splits["test"])} test cases', f'Groups {len(groups)}', '',
                    'see results/summary.txt'))
    print(text)


def run(args):
    cfg = json.loads(args.config.read_text())
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    saved = work / 'config.json'
    if saved.exists() and json.loads(saved.read_text()) != cfg:
        raise ValueError('work directory was started with another config; choose a new --work-dir')
    atomic_json(saved, cfg)
    import torch
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    splits = prepare(cfg, args.data_root.resolve(), work, args.workers)
    if args.limit:  # 只用于试跑
        splits = {k: v[:args.limit] for k, v in splits.items()}
    groups = list(cfg['groups'])
    if not anchor_stage(cfg, work, splits, device, args.stop_after_epochs):
        return
    if not group_stage(cfg, work, splits, device, groups, args.stop_after_epochs):
        return
    evaluate(cfg, work, splits, groups)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('run', help='run or resume every stage')
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--work-dir', type=Path, required=True)
    p.add_argument('--config', type=Path, default=CONFIG)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--workers', type=int, default=8, help='processes for resampling')
    p.add_argument('--limit', type=int, help='trial only: use the first N training and test cases')
    p.add_argument('--stop-after-epochs', type=int, help='testing only: stop the current model after this many epochs')
    args = parser.parse_args(argv)
    try:
        run(args)
    except (ValueError, RuntimeError, OSError) as exc:
        print('abdomen experiment stopped: ' + str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
