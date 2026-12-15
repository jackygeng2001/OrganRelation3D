"""Abdominal relation experiment on AMOS22 CT: does relation reasoning with per-round contours help?

同一个整例网络（不分块）、同样的数据与训练设置，四组只差结构（配置 configs/abdomen/relation_arms.json）：
  unet         普通 U-Net 编码器与解码器（基线）；
  no_relation  双感受野编码器 + 区域节点（由粗分割池化）+ 节点回写与解码查询 + 存在性门控，不传消息；
  fixed        no_relation + 节点之间传消息（完全图，K 轮），轮廓固定为粗分割（原方法）；
  contour      fixed + 每轮把更新后的节点向量变回 1/4 分辨率的轮廓（受真值监督），
               再按新轮廓重新池化出节点向量与几何量，然后再传下一轮消息。
器官：肝、脾、胃（大、易分）与胆囊、胰腺（小、难分；胆囊贴肝，胰腺贴胃与脾）。每个器官独立 sigmoid，
BCE + Dice；腹部器官不嵌套，不用脑肿瘤的嵌套输出与层级损失。真值只进损失与评估，不进模型。

一条命令完成：prepare（重采样到 2×2×4 mm、HU 窗口归一化）→ 训练所列各组 → 测试集整例推理 →
四组都完成后自动评估。可随时中断，再执行同一条命令从断点继续。两组可以同时跑（两个终端，各给不同的 --arms）：
  python scripts/abdomen_relation.py run --data-root /home/geng/datasets/AMOS22/amos22 \
      --work-dir /home/geng/projects/OrganRelation3D/outputs/abdomen_relation --arms unet no_relation --device cuda:0
官方验证集的 100 例 CT 只作测试集，不参与训练、选轮或调参；各组训练固定轮数、取最后一轮。
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import abdomen_location_prior as alp  # noqa: E402  预处理、失败分类、原子写入沿用上一个腹部实验
from organ_relation.training.console import checklist, duration, end_block, progress_bar, report_block, write  # noqa: E402

CONFIG = ROOT / 'configs/abdomen/relation_arms.json'
ARMS = ('unet', 'no_relation', 'fixed', 'contour')
SHORT = {'unet': 'U-Net', 'no_relation': 'no graph', 'fixed': 'fixed', 'contour': 'contour'}


# ---------------------------------------------------------------- 数据

def body_box(image, multiple):
    """图像非零（HU > 窗口下限）体素的包围盒，在体积内扩到 multiple 的倍数；体积本身不够时由调用方补零。只看图像。"""
    box = []
    for axis, size in enumerate(image.shape):
        hit = np.where((image > 0).any(axis=tuple(a for a in range(3) if a != axis)))[0]
        start, stop = (int(hit[0]), int(hit[-1]) + 1) if len(hit) else (0, size)
        target = min(-(-(stop - start) // multiple) * multiple, -(-size // multiple) * multiple)
        grow = target - (stop - start)
        start = max(0, min(start - grow // 2, size - target)) if target <= size else 0
        box.append((start, start + target))
    return box


def load_case(work, case, organs, multiple):
    """[1,D,H,W] float32 图像与 [N,D,H,W] uint8 器官掩码（身体框裁剪、补到 multiple 的倍数）。"""
    data = np.load(work / 'data' / f'{case}.npz')
    image, label = data['image'], data['label']
    box = body_box(image, multiple)
    region = tuple(slice(a, min(b, s)) for (a, b), s in zip(box, image.shape))
    shape = tuple(b - a for a, b in box)
    x = np.zeros(shape, np.float32)
    lab = np.zeros(shape, np.uint8)
    inner = tuple(slice(0, r.stop - r.start) for r in region)
    x[inner], lab[inner] = image[region], label[region]
    total = np.isin(label, list(organs.values())).sum()
    if np.isin(lab, list(organs.values())).sum() != total:
        raise ValueError(f'{case}: organ voxels fall outside the body box')
    target = np.stack([lab == v for v in organs.values()]).astype(np.uint8)
    return x[None], target, [list(b) for b in box]


# ---------------------------------------------------------------- 模型

class Output(NamedTuple):
    coarse_logits: object          # [B,N,d,h,w]（1/8）
    final_logits: object           # [B,N,D,H,W]
    presence_logits: Optional[object] = None   # [B,N]
    contour_logits: tuple = ()     # 每轮一个 [B,N,D/4,H/4,W/4]
    last_alpha: Optional[object] = None        # [B,N,N]


def network_class():
    import torch
    from torch import nn
    from torch.nn import functional
    from organ_relation.models.brain_tumor import BrainDecoder, BrainEncoder, PlainDecoder
    from organ_relation.models.coarse_head import CoarseHead
    from organ_relation.models.dynamic_relation import DynamicRelation
    from organ_relation.models.node_to_space import NodeToSpace
    from organ_relation.models.residual_fusion import ResidualFusion
    from organ_relation.models.space_to_node import SpaceToNode

    class AbdomenRelationNet(nn.Module):
        """BraTS 方法的同一组模块，改为 N 个器官节点、1 个输入通道；见模块说明里的四组。"""

        def __init__(self, arm, organ_count, m, *, depth_sliced=False, mixed_precision=False):
            super().__init__()
            if arm not in ARMS:
                raise ValueError(f'arm must be one of {ARMS}')
            self.arm, self.n, self.m = arm, organ_count, m
            self.volume_dtype = torch.bfloat16 if mixed_precision else None
            self.encoder = BrainEncoder(bias=m['conv_bias'], dual_receptive_field=arm != 'unet', in_channels=1)
            self.coarse_head = CoarseHead(256, bias=m['coarse_bias'], out_channels=organ_count, activation='sigmoid')
            if arm == 'unet':
                self.decoder = PlainDecoder(bias=m['conv_bias'], align_corners=m['align_corners'], out_channels=organ_count)
            else:
                self.space_to_node = SpaceToNode(epsilon=m['epsilon'], node_count=organ_count, include_background=False)
                if arm in ('fixed', 'contour'):
                    self.relation = DynamicRelation(256, relation_channels=m['relation_channels'], rounds=m['rounds'],
                                                    node_count=organ_count, graph='complete',
                                                    conditioning='layernorm_residual')
                self.node_to_space = NodeToSpace(256, attention_channels=m['attention_channels'],
                                                 content_channels=m['content_channels'], node_count=organ_count)
                self.fusion = ResidualFusion(256, content_channels=m['content_channels'], bias=m['fusion_bias'],
                                             learnable_relation_scale=True, relation_scale_init=m['gamma_init'])
                self.decoder = BrainDecoder(bias=m['conv_bias'], align_corners=m['align_corners'], node_count=organ_count)
                # 存在性门控：每个器官由自己的节点判断"是否存在"，最终概率 = 存在概率 × 体素概率
                self.presence = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, m['presence_hidden']),
                                              nn.LeakyReLU(0.01), nn.Linear(m['presence_hidden'], 1))
                with torch.no_grad():
                    self.presence[-1].bias.fill_(m['presence_bias_init'])
                if arm == 'contour':
                    # 节点向量 → 轮廓：1/4 分辨率编码特征的键与节点的查询做点积，加在粗分割（插值到 1/4）之上
                    self.contour_key = nn.Conv3d(128, m['contour_channels'], 1, bias=False)
                    self.contour_query = nn.Linear(256, m['contour_channels'], bias=False)
                    self.contour_bias = nn.Parameter(torch.zeros(organ_count))
            if depth_sliced:
                from organ_relation.models.depth_sliced_conv import enable_depth_sliced_convolutions
                enable_depth_sliced_convolutions(self)

        def contour(self, key, base, h):
            """[B,N,d4,h4,w4] 轮廓 logit = 粗分割 logit + <W_k F4(x), W_q h_i>/sqrt(d) + b_i。"""
            query = self.contour_query(h)
            scores = torch.bmm(query, key.flatten(2)).view(base.shape) / math.sqrt(self.m['contour_channels'])
            return base + scores + self.contour_bias.view(1, self.n, 1, 1, 1)

        def forward(self, image, *, edge_scale=1.0):
            if image.ndim != 5 or image.shape[1] != 1 or not torch.isfinite(image).all():
                raise ValueError('finite image [B,1,D,H,W] required')
            reduced = self.volume_dtype is not None
            features = self.encoder(image.to(self.volume_dtype) if reduced else image)
            F = features[-1].float()
            coarse = self.coarse_head(F)
            if self.arm == 'unet':
                return Output(coarse.logits, self.decoder(features[-1], features).float())
            nodes = self.space_to_node(F, coarse.probabilities)
            contours, alpha = [], None
            if self.arm == 'no_relation':
                zK, alpha = nodes.z0, nodes.z0.new_zeros(nodes.z0.shape[0], self.n, self.n)
            elif self.arm == 'fixed':
                h = self.relation.initial_state(nodes.z0)
                for _ in range(self.m['rounds']):
                    alpha, _, h = self.relation.step(h, nodes.centroid, nodes.size, nodes.confidence, edge_scale=edge_scale)
                zK = nodes.z0 + self.relation.readout(h)
            else:
                F4 = features[2].float()
                key = self.contour_key(F4)
                base = functional.interpolate(coarse.logits, size=F4.shape[2:], mode='trilinear',
                                              align_corners=self.m['align_corners'])
                norm = self.relation.state_norm
                h = norm(nodes.z0)
                for _ in range(self.m['rounds']):
                    alpha, _, h_new = self.relation.step(h, nodes.centroid, nodes.size, nodes.confidence,
                                                         edge_scale=edge_scale)
                    logits4 = self.contour(key, base, h_new)        # 向量 → 轮廓
                    contours.append(logits4)
                    pooled = functional.adaptive_avg_pool3d(logits4.sigmoid(), F.shape[2:])
                    new_nodes = self.space_to_node(F, pooled)        # 轮廓 → 向量与几何量
                    h = h_new + norm(new_nodes.z0) - norm(nodes.z0)  # 保留消息带来的部分，换上新轮廓池化的内容
                    nodes = new_nodes
                zK = nodes.z0 + self.relation.readout(h)
            content = self.node_to_space(F, zK)
            fused = self.fusion(F, content)
            if reduced:
                fused = fused.to(self.volume_dtype)
            logits = self.decoder(fused, features, zK, nodes, alpha).float()
            presence = self.presence(zK).squeeze(-1)
            log_sigmoid = functional.logsigmoid
            e = presence.view(*presence.shape, 1, 1, 1)
            log_p = log_sigmoid(e) + log_sigmoid(logits)
            log_not_p = torch.logaddexp(log_sigmoid(-e), log_sigmoid(e) + log_sigmoid(-logits))
            final = log_p - log_not_p
            if not torch.isfinite(final).all():
                raise ValueError('nonfinite final logits')
            return Output(coarse.logits, final, presence, tuple(contours), alpha)

    return AbdomenRelationNet


def build_model(arm, cfg, device):
    import torch
    cuda = device.type == 'cuda'
    model = network_class()(arm, len(cfg['organs']), cfg['model'], depth_sliced=cuda,
                            mixed_precision=cuda and cfg['training']['mixed_precision'] == 'bfloat16')
    model = model.to(device)
    if cuda:
        model = model.to(memory_format=torch.channels_last_3d)
    return model


# ---------------------------------------------------------------- 损失

def branch(logits, target, eps):
    """与 BraTS 区域损失相同：逐器官概率 BCE（体素平均）+ (1 − Dice)，器官间平均。返回 (损失, 逐器官 Dice)。"""
    p = logits.sigmoid()
    t = target.to(p.dtype)
    bce = -(t * (p + eps).log() + (1 - t) * (1 - p + eps).log()).mean()
    inter = (p * t).flatten(2).sum(2)
    dice = (2 * inter + eps) / (p.flatten(2).sum(2) + t.flatten(2).sum(2) + eps)
    return bce + 1 - dice.mean(), dice


def compute_loss(out, target, cfg):
    import torch
    from torch.nn import functional
    lc = cfg['loss']
    eps = lc['epsilon']
    final, _ = branch(out.final_logits, target, eps)
    coarse_up = functional.interpolate(out.coarse_logits, size=target.shape[2:], mode='trilinear',
                                       align_corners=cfg['model']['align_corners'])
    coarse, _ = branch(coarse_up, target, eps)
    parts = dict(final=final, coarse=coarse)
    total = final + lc['lambda_c'] * coarse
    if out.presence_logits is not None:
        present = (target.flatten(2).sum(2) > 0).to(out.presence_logits.dtype)
        parts['presence'] = functional.binary_cross_entropy_with_logits(out.presence_logits, present)
        total = total + lc['lambda_presence'] * parts['presence']
    if out.contour_logits:
        soft = functional.adaptive_avg_pool3d(target.float(), out.contour_logits[0].shape[2:])
        parts['contour'] = torch.stack([branch(c, soft, eps)[0] for c in out.contour_logits]).mean()
        total = total + lc['lambda_contour'] * parts['contour']
    return total, {k: float(v.detach()) for k, v in parts.items()}


# ---------------------------------------------------------------- 训练

def identity_of(cfg, arm, cases):
    return dict(config=alp.config_digest(cfg), arm=arm, cases=list(cases))


def augment(x, cfg, step):
    """只做强度增强（不翻转：左右位置本身是信息）；随机数由 (种子, 全局步) 决定，续跑时逐位一致。"""
    aug = cfg['training']['intensity_augmentation']
    rng = np.random.default_rng([cfg['training']['seed'], step])
    return (x * rng.uniform(1 - aug['scale'], 1 + aug['scale']) + rng.uniform(-aug['shift'], aug['shift'])).astype(np.float32)


def train_arm(arm, cfg, work, cases, device, stop_after=None):
    """固定轮数训练，每轮结束原子保存模型与优化器；已有 checkpoint 时严格续跑。返回最后一轮的模型（中途停止时为 None）。"""
    import torch
    model_dir = work / 'arms' / arm
    model_dir.mkdir(parents=True, exist_ok=True)
    final_path, last_path, history = model_dir / 'final.pt', model_dir / 'last.pt', model_dir / 'history.jsonl'
    identity = identity_of(cfg, arm, cases)
    tr = cfg['training']
    if final_path.exists():
        state = torch.load(final_path, map_location='cpu', weights_only=False)
        if state['identity'] != identity:
            raise ValueError(f'{model_dir}: finished model was trained under another identity')
        model = build_model(arm, cfg, device)
        model.load_state_dict(state['model'])
        write(end_block('[INFO] Already trained, final model loaded', f'Model {SHORT[arm]}'))
        return model
    torch.manual_seed(tr['seed'])
    model = build_model(arm, cfg, device)
    opt_cfg = cfg['optimizer']
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt_cfg['lr'], weight_decay=opt_cfg['weight_decay'],
                                  betas=tuple(opt_cfg['betas']), eps=opt_cfg['eps'], foreach=False)
    epochs, per_epoch = tr['epochs'], len(cases)
    total_steps = epochs * per_epoch
    lr_at = lambda step: tr['min_lr'] + (opt_cfg['lr'] - tr['min_lr']) * 0.5 * (1 + math.cos(math.pi * step / total_steps))
    epoch = 0
    if last_path.exists():
        state = torch.load(last_path, map_location='cpu', weights_only=False)
        if state['identity'] != identity:
            raise ValueError(f'{model_dir}: checkpoint belongs to another identity; not resumed')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        epoch = state['epoch']
        if history.exists():  # 去掉 checkpoint 之后未提交的日志尾部
            rows = [line for line in history.read_text().splitlines() if line.strip()][:epoch]
            history.write_text(''.join(r + '\n' for r in rows))
    elif history.exists():
        history.unlink()
    cuda = device.type == 'cuda'
    m = cfg['model']
    write(checklist([
        ('Run', f'abdomen_relation / {arm}'), ('Fold', 'official train 200 / test 100'),
        *alp.environment_items(device),
        ('Dataset', f'AMOS22 CT, {len(cases)} train cases'),
        ('Data', 'x'.join(f'{v:g}' for v in cfg['spacing_xyz_mm']) + f" mm, HU {cfg['hu_window'][0]}..{cfg['hu_window'][1]}, "
                 'whole body box'),
        ('Model', {'unet': 'U-Net 32-256',
                   'no_relation': 'DRF + nodes, no messages',
                   'fixed': f"DRF + nodes, {m['rounds']} rounds",
                   'contour': f"DRF + nodes, {m['rounds']} contour rounds"}[arm]),
        ('Organs', ', '.join(cfg['organs'])),
        ('Params', f'{sum(p.numel() for p in model.parameters()):,}'),
        ('Loss', 'BCE + Dice' + ('' if arm == 'unet' else ', presence') + (', contours' if arm == 'contour' else '')),
        ('Precision', 'bf16 volumes, FP32 nodes' if cuda else 'FP32'),
        ('Optimizer', f"AdamW, lr {opt_cfg['lr']:.2e} cosine, wd {opt_cfg['weight_decay']:g}, batch 1"),
        ('Epochs', f'max {epochs} x {per_epoch} steps, no validation'),
        ('Augment', f"intensity +-{tr['intensity_augmentation']['scale']:g}, no flip"),
        ('Checkpoint', 'every epoch'),
        ('Resume', f'after epoch {epoch}/{epochs}' if epoch else 'fresh run')]))
    session_seconds, session_epochs = 0.0, 0
    while epoch < epochs:
        model.train()
        order = np.random.default_rng([tr['seed'], epoch]).permutation(len(cases))
        started, losses, parts_sum = time.perf_counter(), [], {}
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        bar = progress_bar(per_epoch, 0, f'Model {SHORT[arm]} Epoch {epoch + 1}/{epochs}')
        for it, index in enumerate(order):
            step = epoch * per_epoch + it
            for group in optimizer.param_groups:
                group['lr'] = lr_at(step)
            image, target, _ = load_case(work, cases[index], cfg['organs'], cfg['crop']['multiple_of'])
            x = torch.from_numpy(augment(image, cfg, step))[None].to(device)
            y = torch.from_numpy(target)[None].to(device)
            if cuda:
                x = x.contiguous(memory_format=torch.channels_last_3d)
            optimizer.zero_grad(set_to_none=True)
            loss, parts = compute_loss(model(x), y, cfg)
            if not torch.isfinite(loss):
                raise RuntimeError(f'{arm}: non-finite loss at epoch {epoch + 1}, case {cases[index]}')
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            for k, v in parts.items():
                parts_sum[k] = parts_sum.get(k, 0.0) + v
            per_step = (time.perf_counter() - started) / (it + 1)
            bar.set_postfix_str(f'loss {np.mean(losses):.3f} ETA {duration(per_step * (per_epoch - it - 1))}', refresh=False)
            bar.update(1)
        bar.close()
        epoch += 1
        row = dict(epoch=epoch, loss=float(np.mean(losses)), lr=lr_at(epoch * per_epoch - 1),
                   seconds=time.perf_counter() - started, **{k: v / per_epoch for k, v in parts_sum.items()})
        tmp = model_dir / 'last.tmp.pt'
        torch.save(dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch), tmp)
        os.replace(tmp, last_path)
        with history.open('a') as stream:  # 日志在 checkpoint 之后追加；续跑时以 checkpoint 为准
            stream.write(json.dumps(row) + '\n')
        session_seconds += row['seconds']
        session_epochs += 1
        peak = torch.cuda.max_memory_allocated(device) if cuda else None
        write(report_block(f'[Epoch {epoch:03d}/{epochs:03d}]',
                           [('Train Loss', f"{row['loss']:.4f}", 'Val Dice', '-'),
                            ('Lr', f"{row['lr']:.2e}", 'GPU Peak', alp.gib(peak)),
                            ('Model', SHORT[arm], 'Time', duration(row['seconds']))],
                           '[INFO] No validation; the last epoch is used',
                           f'ETA {duration(session_seconds / session_epochs * (epochs - epoch))}'))
        if stop_after is not None and epoch >= stop_after and epoch < epochs:
            return None
    tmp = model_dir / 'final.tmp.pt'
    torch.save(dict(identity=identity, model=model.state_dict()), tmp)
    os.replace(tmp, final_path)
    trained = sum(json.loads(line)['seconds'] for line in history.read_text().splitlines() if line.strip())
    write(end_block(f'[DONE] Reached the maximum of {epochs} epochs', f'Model {SHORT[arm]}', '', f'Train {duration(trained)}'))
    return model


# ---------------------------------------------------------------- 推理

def dice_np(pred, gt):
    s = int(pred.sum()) + int(gt.sum())
    return None if s == 0 else 2 * int((pred & gt).sum()) / s


def predict_arm(model, arm, cfg, work, cases, device):
    """测试集整例推理。逐例保存 uint8 概率（身体框内）与诊断：存在概率、末轮平均边权、"边权置 0"后的 Dice、
    contour 组每一轮轮廓（1/4 分辨率）与真值的 Dice。已完成的病例跳过。"""
    import torch
    from torch.nn import functional
    out_dir = work / 'arms' / arm / 'predictions'
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in cases if not (out_dir / f'{c}.npz').exists()]
    if not todo:
        return
    model.eval()
    thr, cuda = cfg['threshold'], device.type == 'cuda'
    started, bar = time.perf_counter(), progress_bar(len(todo), 0, f'Predict {SHORT[arm]}')
    for c in todo:
        image, target, box = load_case(work, c, cfg['organs'], cfg['crop']['multiple_of'])
        x = torch.from_numpy(image)[None].to(device)
        if cuda:
            x = x.contiguous(memory_format=torch.channels_last_3d)
        diag = {}
        with torch.inference_mode():
            out = model(x)
            prob = out.final_logits.sigmoid()[0].float().cpu().numpy()
            if out.presence_logits is not None:
                diag['presence'] = out.presence_logits.sigmoid()[0].float().cpu().numpy()
            if out.last_alpha is not None and arm in ('fixed', 'contour'):
                n = len(cfg['organs'])
                off = ~torch.eye(n, dtype=torch.bool, device=out.last_alpha.device)
                diag['mean_edge'] = np.array(float(out.last_alpha[0][off].mean()))
                knocked = model(x, edge_scale=0.0).final_logits[0].float().cpu().numpy() > 0
                gt = target.astype(bool)
                diag['edges_off_dice'] = np.array([np.nan if (d := dice_np(knocked[i], gt[i])) is None else d
                                                   for i in range(n)])
            if out.contour_logits:
                soft = functional.adaptive_avg_pool3d(torch.from_numpy(target)[None].float().to(device),
                                                      out.contour_logits[0].shape[2:])[0] > 0.5
                base = functional.interpolate(out.coarse_logits, size=out.contour_logits[0].shape[2:], mode='trilinear',
                                              align_corners=cfg['model']['align_corners'])[0] > 0
                rounds = [base] + [r[0] > 0 for r in out.contour_logits]
                gt4 = soft.cpu().numpy()
                diag['round_dice'] = np.array([[np.nan if (d := dice_np(r.cpu().numpy()[i], gt4[i])) is None else d
                                                 for i in range(len(cfg['organs']))] for r in rounds])
        alp.atomic_npz(out_dir / f'{c}.npz', prob=np.round(prob * 255).astype(np.uint8), box=np.array(box),
                       organs=np.array(list(cfg['organs'])), **diag)
        bar.update(1)
    bar.close()
    write(end_block(f'[DONE] Predicted {len(todo)} cases', f'Model {SHORT[arm]}', '',
                    f'Time {duration(time.perf_counter() - started)}'))


# ---------------------------------------------------------------- 评估

COMPARISONS = (('no_relation', 'unet'), ('fixed', 'no_relation'), ('contour', 'fixed'),
               ('contour', 'no_relation'), ('contour', 'unet'))


def evaluate(cfg, work, splits):
    from scipy import stats
    organs = list(cfg['organs'])
    low, thr = cfg['evaluation']['low_dice'], round(cfg['threshold'] * 255)
    spacing_zyx = cfg['spacing_xyz_mm'][::-1]
    rows, diag = [], {arm: [] for arm in ARMS}
    for c in splits['test']:
        _, target, _ = load_case(work, c, cfg['organs'], cfg['crop']['multiple_of'])
        for arm in ARMS:
            data = np.load(work / 'arms' / arm / 'predictions' / f'{c}.npz')
            diag[arm].append({k: data[k] for k in data.files if k not in ('prob', 'box', 'organs')})
            for i, organ in enumerate(organs):
                gt, pred = target[i].astype(bool), data['prob'][i] >= thr
                status, d = alp.classify(pred, gt, low)
                rows.append(dict(case=c, arm=arm, organ=organ, status=status, dice=d, gt_voxels=int(gt.sum()),
                                 pred_voxels=int(pred.sum()), centroid_error_mm=alp.centroid_error_mm(pred, gt, spacing_zyx)))
    by = {(r['case'], r['arm'], r['organ']): r for r in rows}
    good = ('ok', 'absent_ok')
    lines, summary = [], {}
    lines.append('== Dice per organ (mean / median), failures = missed + wrong location + Dice<0.5 + false positive')
    lines.append('arm          ' + ''.join(f'{o:>20}' for o in organs) + '     mean')
    for arm in ARMS:
        cells, means = [], []
        for organ in organs:
            rs = [r for r in rows if r['arm'] == arm and r['organ'] == organ]
            d = [r['dice'] for r in rs if r['dice'] is not None]
            fails = sum(r['status'] not in good for r in rs)
            cells.append(f'{np.mean(d):.4f}/{np.median(d):.3f} f{fails:<2}')
            means.append(np.mean(d))
            summary[f'{organ}/{arm}'] = dict(mean=float(np.mean(d)), median=float(np.median(d)), failures=fails,
                                             by_status={s: sum(r['status'] == s for r in rs) for s in
                                                        ('missed', 'wrong_location', 'low_dice', 'false_positive')})
        lines.append(f'{arm:<12} ' + ''.join(f'{c:>20}' for c in cells) + f'   {np.mean(means):.4f}')
    lines.append('\n== paired comparisons over test cases (Wilcoxon; p not corrected for multiple comparisons)')
    for a, b in COMPARISONS:
        lines.append(f'-- {a} vs {b}')
        for organ in organs:
            pairs = [(by[(c, b, organ)]['dice'], by[(c, a, organ)]['dice']) for c in splits['test']
                     if by[(c, a, organ)]['dice'] is not None and by[(c, b, organ)]['dice'] is not None]
            diff = np.array([y - x for x, y in pairs])
            w = stats.wilcoxon(diff).pvalue if len(diff) > 1 and diff.any() else 1.0
            fail_b = [c for c in splits['test'] if by[(c, b, organ)]['status'] not in good]
            rescued = [c for c in fail_b if by[(c, a, organ)]['status'] in good]
            new = [c for c in splits['test'] if by[(c, b, organ)]['status'] in good and by[(c, a, organ)]['status'] not in good]
            lines.append(f'   {organ:<12} mean Dice {diff.mean():+.4f} (p={w:.3g}); rescued {len(rescued)}/{len(fail_b)}, '
                         f'new failures {len(new)}')
            summary[f'{organ}/{a}_vs_{b}'] = dict(mean_diff=float(diff.mean()), wilcoxon_p=float(w),
                                                  rescued=rescued, new_failures=new)
    lines.append('\n== is the relation used? (test cases)')
    for arm in ('fixed', 'contour'):
        edge = np.mean([d['mean_edge'] for d in diag[arm]])
        off = np.nanmean(np.stack([d['edges_off_dice'] for d in diag[arm]]), 0)
        on = [np.mean([by[(c, arm, o)]['dice'] for c in splits['test'] if by[(c, arm, o)]['dice'] is not None]) for o in organs]
        lines.append(f'{arm:<8} mean edge weight {edge:.3f}; Dice change with all edges set to 0: '
                     + ', '.join(f'{o} {x - y:+.4f}' for o, x, y in zip(organs, off, on)))
        summary[f'relation/{arm}'] = dict(mean_edge=float(edge), edges_off_minus_on=[float(x - y) for x, y in zip(off, on)])
    rd = np.nanmean(np.stack([d['round_dice'] for d in diag['contour']]), 0)  # [rounds+1, organs]
    lines.append('contour  per-round contour Dice at 1/4 resolution (round 0 = coarse head):')
    for organ_index, organ in enumerate(organs):
        lines.append(f'   {organ:<12} ' + ' '.join(f'{v:.3f}' for v in rd[:, organ_index]))
    summary['contour/round_dice'] = rd.tolist()
    presence = {arm: np.stack([d['presence'] for d in diag[arm]]) for arm in ('no_relation', 'fixed', 'contour')}
    gi = organs.index('gallbladder') if 'gallbladder' in organs else None
    if gi is not None:
        absent = [k for k, c in enumerate(splits['test']) if by[(c, 'unet', 'gallbladder')]['gt_voxels'] == 0]
        lines.append(f'gallbladder absent in {len(absent)} test cases; false positives: '
                     + ', '.join(f"{arm} {sum(by[(splits['test'][k], arm, 'gallbladder')]['status'] == 'false_positive' for k in absent)}"
                                 for arm in ARMS)
                     + '; mean presence probability on them: '
                     + ', '.join(f'{arm} {presence[arm][absent, gi].mean():.2f}' for arm in presence))
    out = work / 'results'
    out.mkdir(exist_ok=True)
    with (out / 'cases.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    alp.atomic_json(out / 'comparisons.json', summary)
    text = (f'test cases: {len(splits["test"])}; arms: {", ".join(ARMS)}; one run each (no seed repeat); '
            f'spacing {"x".join(f"{v:g}" for v in cfg["spacing_xyz_mm"])} mm\n' + '\n'.join(lines))
    (out / 'summary.txt').write_text(text + '\n')
    write(end_block(f'[DONE] Evaluated {len(splits["test"])} test cases', f'Arms {len(ARMS)}', '', 'see results/summary.txt'))
    print(text)


# ---------------------------------------------------------------- 入口

def run(args):
    import torch
    cfg = json.loads(args.config.read_text())
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    saved = work / 'config.json'
    if saved.exists() and json.loads(saved.read_text()) != cfg:
        raise ValueError('work directory was started with another config; choose a new --work-dir')
    alp.atomic_json(saved, cfg)
    device = torch.device(args.device)
    if device.type == 'cuda':
        if torch.version.hip and os.environ.get('PYTORCH_MIOPEN_SUGGEST_NHWC') != '1':
            raise SystemExit('ROCm: export PYTORCH_MIOPEN_SUGGEST_NHWC=1 before starting (channels_last_3d)')
        torch.cuda.set_device(device)
    torch.set_num_threads(args.threads)
    splits = alp.prepare(cfg, args.data_root.resolve(), work, args.workers)
    if args.limit:  # 只用于试跑
        splits = {k: v[:args.limit] for k, v in splits.items()}
    for arm in args.arms:
        model = train_arm(arm, cfg, work, splits['train'], device, args.stop_after_epochs)
        if model is None:
            return
        predict_arm(model, arm, cfg, work, splits['test'], device)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    done = [a for a in ARMS if all((work / 'arms' / a / 'predictions' / f'{c}.npz').exists() for c in splits['test'])]
    if len(done) == len(ARMS):
        evaluate(cfg, work, splits)
    else:
        write(end_block('[INFO] Evaluation waits for all four arms', 'Done ' + (', '.join(SHORT[a] for a in done) or '-')))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('run', help='prepare, train the listed arms, predict, and evaluate once all four exist')
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--work-dir', type=Path, required=True)
    p.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    p.add_argument('--config', type=Path, default=CONFIG)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--workers', type=int, default=8, help='processes for resampling')
    p.add_argument('--limit', type=int, help='trial only: use the first N training and test cases')
    p.add_argument('--stop-after-epochs', type=int, help='testing only: stop the current arm after this many epochs')
    args = parser.parse_args(argv)
    try:
        run(args)
    except (ValueError, RuntimeError, OSError) as exc:
        print('abdomen relation experiment stopped: ' + str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
