# -*- coding: utf-8 -*-
"""抹字（文字擦除 / 图像修复）—— LaMa-manga 的 PyTorch 移植。

来源：`E:\\project\\manga-remake\\textdet\\inpaint_lama.py`（manga-remake 已验证实现），
按本仓库结构适配；模型、推理窗口和预处理逻辑保持不变。

对齐 Koharu（https://github.com/koharu-rs/koharu）的抹字实现：
- 模型：`crates/koharu-ml/src/lama/model.rs` 的 FFC ResNet 生成器
  （Big-LaMa 结构，权重 `mayocream/lama-manga`，漫画文字擦除微调版）；
- 预处理 / 推理窗口：`crates/koharu-ml/src/lama/mod.rs`、`processor.rs`
  （IOPaint 的 InpaintModel 默认行为：长边 ≤800 整页一次；否则按蒙版连通域的
  外接框外扩 128px 逐窗推理；对称填充到 8 的倍数；输出只按蒙版贴回）。

对外接口：
    erase_text_image(img_bgr, mask, ...) -> (cleaned_bgr, info)
只需要 numpy BGR 图 + 0/255 蒙版，不依赖 Koharu 本体。
"""

import os

# 第一次跑某个卷积形状时 MIOpen 会做算子查找/编译，默认 NORMAL 很慢；FAST 用启发式直接选
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Koharu：长边不超过 800 整页一次推理，超过则按蒙版连通域裁窗（外扩 128px）
WHOLE = 800
CROP_MARGIN = 128

# 抹字加速（用户要求吃满显卡、别慢）：
# 原版每个蒙版窗按自身尺寸（补到 8 的倍数）单独推理，一张图十几~几十个不同尺寸，
# ROCm/MIOpen 每见一个新形状都要重新找/编译卷积核，实测 33s 里约 30s 是编译等待，
# 真正前向计算不到 1s。这里把每个窗对称补成固定的方桶尺寸（少量形状），同一形状
# 只编译一次，之后每窗复用已编译核；硬件占用和速度都上来。
# 想要和旧版逐像素一致（不稳、每页都要重编译）可设环境变量 MANGA_LAMA_EXACT=1。
BUCKET_SIDES = (256, 384, 512, 640, 768, 1024, 1280, 1536)


def _lama_fast_enabled():
    return os.environ.get("MANGA_LAMA_EXACT", "0") != "1"


def _bucket_side(h, w):
    s = max(h, w)
    for v in BUCKET_SIDES:
        if s <= v:
            return v
    return ((s + 255) // 256) * 256


# 同一个 (权重路径, 设备) 只加载一次
_CACHE = {}


# ----------------------------------------------------------------------------
# 网络结构（逐层对应 koharu-ml/src/lama/model.rs）
# ----------------------------------------------------------------------------

class _FourierUnit(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_layer = nn.Conv2d(in_channels * 2, out_channels * 2, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels * 2)

    def forward(self, x):
        h, w = x.shape[-2:]
        ffted = torch.view_as_real(torch.fft.rfftn(x.float(), dim=(-2, -1), norm="ortho"))
        # (B, C, H, Wf, 2) -> (B, C, 2, H, Wf) -> (B, 2C, H, Wf)
        ffted = ffted.permute(0, 1, 4, 2, 3).reshape(x.shape[0], -1, h, ffted.shape[3])
        ffted = F.relu(self.bn(self.conv_layer(ffted.to(x.dtype))), inplace=True)
        ffted = ffted.reshape(x.shape[0], -1, 2, h, ffted.shape[-1]).permute(0, 1, 3, 4, 2)
        ffted = torch.view_as_complex(ffted.contiguous().float())
        return torch.fft.irfftn(ffted, s=(h, w), dim=(-2, -1), norm="ortho").to(x.dtype)


class _SpectralTransform(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.stride = stride
        hidden = out_channels // 2
        # 对齐 Koharu 的 nn.Sequential(conv, bn)：权重键为 conv1.0.*（卷积）/ conv1.1.*（BN）
        self.conv1 = nn.Sequential(nn.Conv2d(in_channels, hidden, 1, bias=False),
                                   nn.BatchNorm2d(hidden))
        self.fu = _FourierUnit(hidden, hidden)
        self.conv2 = nn.Conv2d(hidden, out_channels, 1, bias=False)

    def forward(self, x):
        if self.stride == 2:
            x = F.avg_pool2d(x, 2, 2, 0, False, True)
        x = F.relu(self.conv1(x), inplace=True)
        return self.conv2(x + self.fu(x))


class _FFC(nn.Module):
    def __init__(self, in_channels, out_channels, kernel, stride, padding, ratio_gin, ratio_gout):
        super().__init__()
        in_cg = int(in_channels * ratio_gin)
        in_cl = in_channels - in_cg
        out_cg = int(out_channels * ratio_gout)
        out_cl = out_channels - out_cg

        def conv(ci, co):
            return nn.Conv2d(ci, co, kernel, stride=stride, padding=padding,
                             padding_mode="reflect", bias=False)

        self.convl2l = conv(in_cl, out_cl) if (in_cl and out_cl) else None
        self.convl2g = conv(in_cl, out_cg) if (in_cl and out_cg) else None
        self.convg2l = conv(in_cg, out_cl) if (in_cg and out_cl) else None
        self.convg2g = _SpectralTransform(in_cg, out_cg, stride) if (in_cg and out_cg) else None

    def forward(self, local_in, global_in):
        lo = self.convl2l(local_in) if self.convl2l is not None else None
        if self.convg2l is not None and global_in is not None:
            t = self.convg2l(global_in)
            lo = t if lo is None else lo + t
        go = self.convl2g(local_in) if self.convl2g is not None else None
        if self.convg2g is not None and global_in is not None:
            t = self.convg2g(global_in)
            go = t if go is None else go + t
        return lo, go


class _FFCBnAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel, stride, padding, ratio_gin, ratio_gout):
        super().__init__()
        global_channels = int(out_channels * ratio_gout)
        local_channels = out_channels - global_channels
        self.ffc = _FFC(in_channels, out_channels, kernel, stride, padding, ratio_gin, ratio_gout)
        self.bn_l = nn.BatchNorm2d(local_channels) if ratio_gout != 1.0 else None
        self.bn_g = nn.BatchNorm2d(global_channels) if ratio_gout != 0.0 else None
        self.act_l = ratio_gout != 1.0
        self.act_g = ratio_gout != 0.0

    def forward(self, local_in, global_in):
        lo, go = self.ffc.forward(local_in, global_in)
        if self.bn_l is not None:
            lo = self.bn_l(lo)
            if self.act_l:
                lo = F.relu(lo, inplace=True)
        if go is not None and self.bn_g is not None:
            go = self.bn_g(go)
            if self.act_g:
                go = F.relu(go, inplace=True)
        return lo, go


class _FFCResnetBlock(nn.Module):
    def __init__(self, channels, ratio_gin, ratio_gout):
        super().__init__()
        self.conv1 = _FFCBnAct(channels, channels, 3, 1, 1, ratio_gin, ratio_gout)
        self.conv2 = _FFCBnAct(channels, channels, 3, 1, 1, ratio_gin, ratio_gout)

    def forward(self, local_in, global_in):
        lo, go = self.conv2(*self.conv1(local_in, global_in))
        lo = lo + local_in
        if go is not None and global_in is not None:
            go = go + global_in
        elif go is None and global_in is not None:
            go = global_in
        return lo, go


class _FFCResNetGenerator(nn.Module):
    """Big-LaMa FFCResNetGenerator（input_nc=4, output_nc=3, ngf=64, n_blocks=18）。"""

    def __init__(self):
        super().__init__()
        ngf, max_features = 64, 1024
        self.initial = _FFCBnAct(4, ngf, 7, 1, 0, 0.0, 0.0)
        self.downsample = nn.ModuleList()
        for idx in range(3):
            ratio_gout = 0.75 if idx + 1 == 3 else 0.0
            mult = 1 << idx
            self.downsample.append(_FFCBnAct(min(max_features, ngf * mult),
                                             min(max_features, ngf * mult * 2),
                                             3, 2, 1, 0.0, ratio_gout))
        bottleneck = min(max_features, ngf * (1 << 3))
        self.blocks = nn.ModuleList([_FFCResnetBlock(bottleneck, 0.75, 0.75) for _ in range(18)])
        self.upsample = nn.ModuleList()
        for idx in range(3):
            mult = 1 << (3 - idx)
            cin = min(max_features, ngf * mult)
            cout = min(max_features, ngf * mult // 2)
            self.upsample.append(nn.ModuleList([
                nn.ConvTranspose2d(cin, cout, 3, stride=2, padding=1, output_padding=1, bias=True),
                nn.BatchNorm2d(cout),
            ]))
        self.final_conv = nn.Conv2d(ngf, 3, 7, padding=0, bias=True)

    def forward(self, x):
        # 输入 (B, 4, H, W)：前 3 通道是被蒙版涂黑后的图，第 4 通道是 0/1 蒙版
        x = F.pad(x, (3, 3, 3, 3), mode="reflect")
        local = x[:, :4]
        global_ = None
        local, global_ = self.initial(local, global_)
        for layer in self.downsample:
            local, global_ = layer(local, global_)
        for block in self.blocks:
            local, global_ = block(local, global_)
        x = local if global_ is None else torch.cat([local, global_], dim=1)
        for conv, bn in self.upsample:
            x = F.relu(bn(conv(x)), inplace=True)
        x = F.pad(x, (3, 3, 3, 3), mode="reflect")
        # 大核 7x7 conv 显存展开大，按行分带跑（结果与整图卷积一致，仅浮点舍入差）
        h, w = x.shape[-2], x.shape[-1]
        rows = h - 6
        if x.is_cuda and rows > 64:
            need = x.shape[1] * 7 * 7 * w * 4
            band = max(1, (192 << 20) // max(need, 1))
            parts = [self.final_conv(x[:, :, top:top + band + 6]) for top in range(0, rows, band)]
            out = torch.cat(parts, dim=2)
        else:
            out = self.final_conv(x)
        return torch.sigmoid(out)


def _remap_state_dict(state):
    """权重键 `model.<idx>.*`（Koharu 的扁平 ModuleList）→ 本模块的层级命名。"""
    remap = {"1": "initial", "2": "downsample.0", "3": "downsample.1", "4": "downsample.2",
             "24": "upsample.0.0", "25": "upsample.0.1", "27": "upsample.1.0", "28": "upsample.1.1",
             "30": "upsample.2.0", "31": "upsample.2.1", "34": "final_conv"}
    for i in range(18):
        remap[str(5 + i)] = f"blocks.{i}"
    out = {}
    for k, v in state.items():
        parts = k.split(".", 2)
        if parts[0] != "model" or len(parts) < 2 or parts[1] not in remap:
            raise KeyError(f"未知的 LaMa 权重键：{k}")
        out[remap[parts[1]] + ("." + parts[2] if len(parts) > 2 else "")] = v
    return out


def load_lama(weight_path=None, device=None, log=print):
    """加载 LaMa-manga 生成器（eval 模式、float32）。失败抛异常由上层决定是否跳过。"""
    from safetensors.torch import load_file
    if not weight_path:
        raise ValueError("LaMa-manga weight path is required")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    key = (os.path.abspath(weight_path), str(device))
    if key in _CACHE:
        return _CACHE[key]
    net = _FFCResNetGenerator()
    state = _remap_state_dict(load_file(weight_path, device="cpu"))
    missing, unexpected = net.load_state_dict(state, strict=False)
    # num_batches_tracked 之类的缓冲区允许缺；有实质层对不上直接报错，避免静默算错
    missing = [k for k in missing if not k.endswith("num_batches_tracked")]
    unexpected = [k for k in unexpected if not k.endswith("num_batches_tracked")]
    if missing or unexpected:
        raise RuntimeError(f"LaMa 权重与网络结构不匹配：missing={missing[:5]} unexpected={unexpected[:5]}")
    net.eval()
    net.to(device)
    _CACHE[key] = net
    return net


# ----------------------------------------------------------------------------
# 预处理 / 推理（对应 koharu lama/mod.rs + processor.rs）
# ----------------------------------------------------------------------------

def _symmetric_indices(length, output_length):
    idx = torch.arange(output_length, dtype=torch.long)
    period = length * 2
    idx = idx - torch.div(idx, period, rounding_mode="floor") * period
    idx = torch.where(idx < length, idx, period - idx - 1)
    return idx


def _pad_to_modulo(t, modulo=8):
    h, w = t.shape[-2:]
    out_h = ((h + modulo - 1) // modulo) * modulo
    out_w = ((w + modulo - 1) // modulo) * modulo
    if out_h == h and out_w == w:
        return t
    ih = _symmetric_indices(h, out_h).to(t.device)
    iw = _symmetric_indices(w, out_w).to(t.device)
    return t.index_select(-2, ih).index_select(-1, iw)


def _boxes_from_mask(mask):
    """蒙版连通域（8 连通）的外接框列表 [x0, y0, x1, y1)，对应 Koharu 的外轮廓框。"""
    n, _, stats, _ = cv2.connectedComponentsWithStats((mask > 127).astype(np.uint8), connectivity=8)
    boxes = []
    h, w = mask.shape[:2]
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        x1, y1 = min(w, x + bw), min(h, y + bh)
        if x1 > x and y1 > y:
            boxes.append([int(x), int(y), int(x1), int(y1)])
    return boxes


def _crop_box(w, h, box, margin):
    """Koharu processor.rs::crop_box：外扩 margin 并居中，越界时向里平移、钳回页面内。"""
    left, top, right, bottom = box
    cw = (right - left) + margin * 2
    ch = (bottom - top) + margin * 2
    cx, cy = (left + right) // 2, (top + bottom) // 2
    raw_l, raw_r = cx - cw // 2, cx + cw // 2
    raw_t, raw_b = cy - ch // 2, cy + ch // 2
    l, r, t, b = max(raw_l, 0), min(raw_r, w), max(raw_t, 0), min(raw_b, h)
    if raw_l < 0:
        r += -raw_l
    if raw_r > w:
        l -= raw_r - w
    if raw_t < 0:
        b += -raw_t
    if raw_b > h:
        t -= raw_b - h
    return [int(min(max(v, 0), lim)) for v, lim in ((l, w), (t, h), (r, w), (b, h))]


@torch.no_grad()
def _pad_forward(net, image, mask, device):
    """IOPaint _pad_forward：对称补到 8 的倍数 → 网络 → 裁回 → 按蒙版贴回。"""
    h, w = image.shape[:2]
    img_t = torch.from_numpy(np.ascontiguousarray(image[:, :, ::-1])).to(device)  # RGB
    img_t = img_t.permute(2, 0, 1).unsqueeze(0).float() / 255.0
    mask_t = torch.from_numpy((mask > 0).astype(np.float32)).to(device).unsqueeze(0).unsqueeze(0)
    model_img = _pad_to_modulo(img_t, 8)
    model_mask = _pad_to_modulo(mask_t, 8)
    inv = 1.0 - model_mask
    pred = net(torch.cat([model_img * inv, model_mask], dim=1))
    out = pred * model_mask + model_img * inv
    out = out[:, :, :h, :w].clamp(0.0, 1.0).mul(255.0)
    # 与 Koharu 输出一致：先转 uint8，再按蒙版 alpha 与原因混合
    out_u8 = out.to(torch.uint8).float()
    src = img_t[:, :, :h, :w] * 255.0
    alpha = mask_t
    blended = out_u8 * alpha + src * (1.0 - alpha)
    out_np = blended[0].permute(1, 2, 0).to(torch.uint8).cpu().numpy()  # RGB
    return out_np[:, :, ::-1].copy()  # BGR


@torch.no_grad()
def _pad_forward_bucket(net, image, mask, device):
    """加速版：把窗补成固定边长 side×side（图像对称延拓，蒙版窗外按 0 处理），
    网络出来再裁回原尺寸、按蒙版贴回。形状只有少数几种桶，卷积核只编译一次。"""
    h, w = image.shape[:2]
    side = _bucket_side(h, w)
    img_t = torch.from_numpy(np.ascontiguousarray(image[:, :, ::-1])).to(device)
    img_t = img_t.permute(2, 0, 1).unsqueeze(0).float() / 255.0
    mask_t = torch.from_numpy((mask > 0).astype(np.float32)).to(device).unsqueeze(0).unsqueeze(0)
    if side == h and side == w:
        model_img, model_mask = img_t, mask_t
    else:
        ih = _symmetric_indices(h, side).to(device)
        iw = _symmetric_indices(w, side).to(device)
        model_img = img_t.index_select(-2, ih).index_select(-1, iw)
        model_mask = torch.zeros((1, 1, side, side), dtype=torch.float32, device=device)
        model_mask[:, :, :h, :w] = mask_t
    inv = 1.0 - model_mask
    pred = net(torch.cat([model_img * inv, model_mask], dim=1))
    out = pred * model_mask + model_img * inv
    out = out[:, :, :h, :w].clamp(0.0, 1.0).mul(255.0)
    out_u8 = out.to(torch.uint8).float()
    src = img_t[:, :, :h, :w] * 255.0
    blended = out_u8 * mask_t + src * (1.0 - mask_t)
    out_np = blended[0].permute(1, 2, 0).to(torch.uint8).cpu().numpy()  # RGB
    return out_np[:, :, ::-1].copy()  # BGR


def _lama_inference(net, image_bgr, mask, device, fast=None, stats=None):
    """对应 Koharu lama/mod.rs::inference：长边 ≤800 整页，否则每块蒙版裁窗。

    fast=True 时每个窗按固定桶尺寸推理（加速，见 BUCKET_SIDES 注释）；None 时读环境变量。
    """
    if fast is None:
        fast = _lama_fast_enabled()
    h, w = image_bgr.shape[:2]
    if max(w, h) <= WHOLE:
        return _pad_forward(net, image_bgr, mask, device)
    result = image_bgr.copy()
    for box in _boxes_from_mask(mask):
        l, t, r, b = _crop_box(w, h, box, CROP_MARGIN)
        if r <= l or b <= t:
            continue
        crop = np.ascontiguousarray(image_bgr[t:b, l:r])
        cmask = np.ascontiguousarray(mask[t:b, l:r])
        if not (cmask > 127).any():
            continue
        if fast:
            if stats is not None:
                stats.setdefault("buckets", set()).add(_bucket_side(b - t, r - l))
            filled = _pad_forward_bucket(net, crop, cmask, device)
        else:
            filled = _pad_forward(net, crop, cmask, device)
        # Koharu：imageops::replace 把整窗结果贴回（窗内非蒙版像素与原因一致，等于按蒙版贴）
        result[t:b, l:r] = filled
    return result


# ----------------------------------------------------------------------------
# 对外接口：抹字
# ----------------------------------------------------------------------------

def _fill_plain_tiers(image_bgr, mask, ring=4, plain_tol=16, ring_pixels=16):
    """Koharu flat.rs 的「纯色纸面」档（简化）：蒙版四周 4px 的环带是单一颜色时，
    直接用环带中位色填平；环带碰到笔画/画面线条的部件留给 LaMa。

    返回 (处理后的图, 仍需 LaMa 的蒙版)。
    """
    out = image_bgr.copy()
    left = np.zeros(mask.shape, np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 127).astype(np.uint8), connectivity=8)
    if n <= 1:
        return out, left
    h, w = mask.shape[:2]
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        x0, y0 = max(0, x - ring), max(0, y - ring)
        x1, y1 = min(w, x + bw + ring), min(h, y + bh + ring)
        sub = labels[y0:y1, x0:x1] == i
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring * 2 + 1, ring * 2 + 1))
        ring_mask = (cv2.dilate(sub.astype(np.uint8), k) > 0) & ~sub
        rp = out[y0:y1, x0:x1][ring_mask]
        if rp.shape[0] < ring_pixels:
            left[y:y + bh, x:x + bw][sub[y - y0:y - y0 + bh, x - x0:x - x0 + bw]] = 255
            continue
        med = np.median(rp, axis=0)
        if np.abs(rp.astype(np.float32) - med).max() <= plain_tol:
            out[y0:y1, x0:x1][sub] = np.rint(med).astype(np.uint8)
        else:
            left[y:y + bh, x:x + bw][sub[y - y0:y - y0 + bh, x - x0:x - x0 + bw]] = 255
    return out, left


def erase_text_image(image_bgr, mask, net=None, weight_path=None, device=None,
                     grow=0, plain_fill=True, log=print, fast=None):
    """抹字：把 image_bgr 蒙版（>127）内的文字/笔画擦掉，返回 (擦除后的 BGR 图, info)。

    :param grow: 推理前把蒙版额外外扩的像素（盖住笔画抗锯齿/压缩晕边），默认 0（蒙版本身已带检测扩张）
    :param plain_fill: 先走「纯色纸面」档（四周 4px 环带同色 → 直接填环带中位色），其余交 LaMa
    :param net: 已加载的 LaMa 网络（load_lama 的返回值）；None 时按 weight_path/默认路径自动加载
    """
    if image_bgr is None or mask is None:
        raise ValueError("抹字需要底图和蒙版")
    h, w = image_bgr.shape[:2]
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    m = ((mask > 127).astype(np.uint8)) * 255
    if grow and grow > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(grow) * 2 + 1, int(grow) * 2 + 1))
        m = cv2.dilate(m, k)
    info = {"mask_px": int((m > 127).sum()), "plain_px": 0, "lama_px": 0, "windows": 0}
    if info["mask_px"] == 0:
        return image_bgr.copy(), info

    work = image_bgr
    rest = m
    if plain_fill:
        work, rest = _fill_plain_tiers(work, m)
    info["plain_px"] = info["mask_px"] - int((rest > 127).sum())
    info["lama_px"] = int((rest > 127).sum())

    if info["lama_px"] > 0:
        if net is None:
            net = load_lama(weight_path=weight_path, device=device, log=log)
        if device is None:
            device = next(net.parameters()).device
        if max(w, h) <= WHOLE:
            info["windows"] = 1
        else:
            info["windows"] = len(_boxes_from_mask(rest))
        result = _lama_inference(net, work, rest, device, fast=fast, stats=info)
        # 只取 LaMa 负责的那部分（纯色档已填好的像素保持不动）
        out = work.copy()
        sel = rest > 127
        out[sel] = result[sel]
    else:
        out = work
    return out, info