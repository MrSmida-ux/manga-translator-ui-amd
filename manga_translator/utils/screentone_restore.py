# -*- coding: utf-8 -*-
"""抹字后的周期性网点修复（可选步骤，纯 OpenCV/NumPy，不依赖 GPU）。

背景：旧汉化页的网点又糊又偏，所以「原文模板换成抹字」以后，旧页只在译文笔画处提供像素，
纸面/画面/网点全部回用高清底图。但底图上被 LaMa 抹掉的原文区域是平滑补色，若原文压在
网点/灰色半调上，会留下「一块没网点的灰补丁」。通用 AI 超分/修复只能生成「像真的」细节，
无法保证和周围高清底图逐点一致；这里改走更稳的物理路线：

  1. 对每个抹字连通块，看它四周环带是不是中性灰的半调网点（有周期纹理）；
  2. 在环带网点上做自相关，找出两个亚像素晶格周期向量（半调点阵的重复方向）；
  3. 只在这个连通块内、确实属于网点（不是白气泡/实心黑线）的像素，按晶格向量从周围
     未抹掉的高清底图取样回填（双三次亚像素 remap；先由近到远，深处再放宽偏移范围）。

边界与局限：
  - 只改「抹字底图」的蒙版内部，蒙版外逐像素保持底图原样；
  - 不是网点/周期不明显的区域（纯纸面、实心黑、彩色画面、复杂线稿）整块跳过，不硬造；
  - 周期明显但扫描噪点大/网点密度渐变很快时，只能做到纹理一致，不能保证逐点像素相等；
  - 单块过大（内存/耗时保护）会跳过；可用环境变量 MANGA_ST_RESTORE=0 全局关闭。
"""
import os

import cv2
import numpy as np

# 单块裁剪后超过这个像素数就跳过（约 1200x1200；避免大扫描页内存/耗时失控）
MAX_COMP_CROP_PX = 1_200_000


def _hp(g):
    return g - cv2.GaussianBlur(g, (0, 0), 1.5)


def _find_lattice(g, valid, D=18):
    """从有效网点区的自相关里找两个独立的亚像素晶格向量；找不到返回 None。"""
    a = _hp(g) * valid.astype(np.float32)
    if float((a * a).sum()) < 1e-3:
        return None
    F = np.fft.rfft2(a)
    ac = np.fft.irfft2(F * np.conj(F), s=a.shape)
    e = float((a * a).sum()) + 1e-6
    H, W = a.shape
    C = np.zeros((2 * D + 1, 2 * D + 1), np.float32)
    for iy, dy in enumerate(range(-D, D + 1)):
        for ix, dx in enumerate(range(-D, D + 1)):
            C[iy, ix] = float(ac[dy % H, dx % W]) / e
    # 把自相关表面投影后做峰值检测（向量化，避免 4 重 Python 循环）
    yy, xx = np.mgrid[-D:D + 1, -D:D + 1]
    r2 = xx * xx + yy * yy
    valid_pk = (r2 >= 6) & (r2 <= D * D) & (C >= 0.35)
    if not valid_pk.any():
        return None
    # 3x3 局部极大值
    dil = cv2.dilate(C, np.ones((3, 3), np.float32))
    pk = valid_pk & (C >= dil - 1e-6)
    pys, pxs = np.where(pk)
    cands = []
    for iy, ix in zip(pys.tolist(), pxs.tolist()):
        c = float(C[iy, ix])
        sx = sy = 0.0
        if 0 < ix < 2 * D:
            l, m, r = C[iy, ix - 1], C[iy, ix], C[iy, ix + 1]
            den = l - 2 * m + r
            if abs(den) > 1e-6:
                sx = float(np.clip(0.5 * (l - r) / den, -0.5, 0.5))
        if 0 < iy < 2 * D:
            u_, m, d = C[iy - 1, ix], C[iy, ix], C[iy + 1, ix]
            den = u_ - 2 * m + d
            if abs(den) > 1e-6:
                sy = float(np.clip(0.5 * (u_ - d) / den, -0.5, 0.5))
        cands.append((ix - D + sx, iy - D + sy, c, int(r2[iy, ix])))
    if not cands:
        return None
    cands.sort(key=lambda t: -t[2])
    peaks = []
    for dx, dy, c, _ in cands:
        if any((dx - px) ** 2 + (dy - py) ** 2 < 6 for px, py, _ in peaks):
            continue
        peaks.append((dx, dy, c))
        if len(peaks) >= 12:
            break
    best = None
    for i in range(len(peaks)):
        for j in range(i + 1, len(peaks)):
            ux, uy, cu = peaks[i]
            vx, vy, cv = peaks[j]
            cross = abs(ux * vy - uy * vx)
            nu = max(1e-3, (ux * ux + uy * uy) ** .5)
            nv = max(1e-3, (vx * vx + vy * vy) ** .5)
            if cross < 0.3 * nu * nv:
                continue
            score = cu * cv
            if best is None or score > best[0]:
                best = (score, (ux, uy, cu), (vx, vy, cv))
    if best is None:
        return None
    return [best[1], best[2]]


def _fill_component(bg, er, m, comp_id, lab):
    h, w = m.shape
    comp = (lab == comp_id)
    ys, xs = np.where(comp)
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    M = 48
    y0, y1 = max(0, y0 - M), min(h, y1 + M)
    x0, x1 = max(0, x0 - M), min(w, x1 + M)
    if (y1 - y0) * (x1 - x0) > MAX_COMP_CROP_PX:
        return None
    rgb = bg[y0:y1, x0:x1]
    gray = rgb.mean(2).astype(np.float32)
    mc = (lab[y0:y1, x0:x1] == comp_id)
    fm = m[y0:y1, x0:x1]
    spread = rgb.max(2).astype(np.int16) - rgb.min(2).astype(np.int16)
    hp = _hp(gray)
    eng = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 6))
    # 网点像素：中性灰 + 高频能量明显（亮网点保留白隙，不再用灰度上限把白隙排掉）
    tone = ((spread < 26) & (gray > 25) & (eng > 4.0) & (~fm)).astype(np.float32)
    ring = (cv2.dilate(mc.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0) & (~fm)
    if ring.sum() < 80:
        return None
    tf_ring = float(tone[ring].mean())
    if tf_ring < 0.22:
        return None
    vr = ring & (tone > 0.5)
    if vr.sum() < 120:
        return None
    vecs = _find_lattice(gray, vr, D=18)
    if vecs is None:
        return None
    u, v = vecs[0], vecs[1]
    offs = []
    for k in range(-6, 7):
        for l in range(-6, 7):
            if k == 0 and l == 0:
                continue
            dx = k * u[0] + l * v[0]
            dy = k * u[1] + l * v[1]
            if abs(dx) > 64 or abs(dy) > 64:
                continue
            offs.append((dx * dx + dy * dy, dx, dy))
    offs.sort()
    barrier = cv2.dilate(fm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    wgt = cv2.GaussianBlur((~fm).astype(np.float32), (0, 0), 5) + 1e-4
    tf = cv2.GaussianBlur(tone, (0, 0), 5) / wgt
    low_tone = (~fm) & (tf < 0.28)
    dist_low = cv2.distanceTransform((~low_tone).astype(np.uint8), cv2.DIST_L2, 3)
    src_ok = (~barrier) & (spread < 32) & (tf > 0.25)
    fillmask = mc & (tf > 0.35) & (dist_low > 3.0)
    if not fillmask.any():
        return None
    out = er[y0:y1, x0:x1].copy()
    filled = np.zeros_like(mc)
    hh, ww = mc.shape
    yy0, xx0 = np.mgrid[:hh, :ww].astype(np.float32)
    for _, dx, dy in offs:
        need = fillmask & (~filled)
        if not need.any():
            break
        qx = xx0 + dx
        qy = yy0 + dy
        yi = np.rint(qy).astype(np.int32)
        xi = np.rint(qx).astype(np.int32)
        inb = (yi >= 0) & (yi < hh) & (xi >= 0) & (xi < ww)
        sel = need & inb
        if not sel.any():
            continue
        dy_, dx_ = np.where(sel)
        yv = yi[dy_, dx_]
        xv = xi[dy_, dx_]
        okv = src_ok[yv, xv]
        sel = np.zeros_like(need)
        sel[dy_[okv], dx_[okv]] = True
        if not sel.any():
            continue
        samp = cv2.remap(rgb, qx, qy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        out[sel] = np.clip(samp[sel], 0, 255).astype(np.uint8)
        filled[sel] = True
    # 第二阶段：宽笔画深处，用更远的晶格偏移在裁剪范围内继续找干净网点源
    rem = fillmask & (~filled)
    if rem.any():
        wide = []
        for k in range(-40, 41):
            for l in range(-40, 41):
                if k == 0 and l == 0:
                    continue
                dx = k * u[0] + l * v[0]
                dy = k * u[1] + l * v[1]
                r = dx * dx + dy * dy
                if r > 220 * 220:
                    continue
                wide.append((r, dx, dy))
        wide.sort()
        ry, rx = np.where(rem)
        rx = rx.astype(np.float32)
        ry = ry.astype(np.float32)
        for _, dx, dy in wide:
            if len(ry) == 0:
                break
            qx = rx + dx
            qy = ry + dy
            xi = np.rint(qx).astype(np.int32)
            yi = np.rint(qy).astype(np.int32)
            inb = (yi >= 0) & (yi < hh) & (xi >= 0) & (xi < ww)
            ok = np.zeros(len(ry), bool)
            if inb.any():
                ok[inb] = src_ok[yi[inb], xi[inb]]
            if not ok.any():
                continue
            mx = qx[ok].reshape(1, -1)
            my = qy[ok].reshape(1, -1)
            samp = cv2.remap(rgb, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            ty = ry[ok].astype(np.int32)
            tx = rx[ok].astype(np.int32)
            out[ty, tx] = np.clip(samp.reshape(-1, 3), 0, 255).astype(np.uint8)
            filled[ty, tx] = True
            keep = ~ok
            rx = rx[keep]
            ry = ry[keep]
    frac = float((filled & fillmask).sum()) / max(1, int(fillmask.sum()))
    if frac < 0.35:
        return None
    return y0, y1, x0, x1, out, filled, frac


def restore_screentone(bg, erased, mask, log=print):
    """把抹字底图里被擦掉的网点按周围晶格周期回填；返回 (结果, 统计 dict)。

    :param bg: 原始高清底图 BGR（只作为取样源，不会被修改）
    :param erased: 抹字后的底图 BGR（只改蒙版内被判定为网点的像素）
    :param mask: 抹字实际使用的蒙版（>127 生效；按抹字 grow 后的蒙版传入更准）
    """
    out = erased.copy()
    stats = {'components': 0, 'filled_components': 0, 'pixels': 0}
    if bg is None or erased is None or mask is None:
        return out, stats
    h, w = bg.shape[:2]
    if erased.shape[:2] != (h, w):
        return out, stats
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    m = (mask > 127)
    if int(m.sum()) < 40:
        return out, stats
    n, lab, stats_cc, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        area = int(stats_cc[i, cv2.CC_STAT_AREA])
        if area < 40:
            continue
        stats['components'] += 1
        r = _fill_component(bg, erased, m, i, lab)
        if r is None:
            continue
        y0, y1, x0, x1, o, filled, frac = r
        sub = out[y0:y1, x0:x1]
        ch = filled & (sub != o).any(2)
        if not ch.any():
            continue
        sub[filled] = o[filled]
        stats['filled_components'] += 1
        stats['pixels'] += int(ch.sum())
    if stats['filled_components'] and log is not None:
        try:
            log(f"[网点] 抹字区域网点回填：{stats['filled_components']}/{stats['components']} 块，"
                f"覆盖 {stats['pixels']} px")
        except Exception:
            pass
    return out, stats


def enabled_by_env():
    """环境变量开关：默认开；MANGA_ST_RESTORE=0 关闭。"""
    return os.environ.get('MANGA_ST_RESTORE', '1') != '0'