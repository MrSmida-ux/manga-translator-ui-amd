"""纯色气泡填色与逐块修复辅助。"""
import logging
import os
from typing import Dict, List, Tuple

import cv2
import numpy as np

from ..rendering.ballon_extractor import enlarge_window
from ..utils.bubble import calc_bbox_mask_overlap_ratio

logger = logging.getLogger(__name__)


MODEL_BUBBLE_SHRINK_RATIO = 0.02

# 检测框常常只是一条细长笔画时，比例外扩几乎不涨；额外补足绝对边距，
# 否则裁窗落在气泡内部、看不到闭合边界，轮廓推导必然失败
LOCAL_BALLOON_MIN_PAD = 48
LOCAL_BALLOON_PAD_RATIO = 0.8
# 背景纯度阈值：非文字像素相对中位色的最大通道标准差
UNIFORM_STD_THRESHOLD = 7.0
UNIFORM_STD_THRESHOLD_NOISE = 10.0
# 太小的连通块不值得单独推导气泡（噪点、标点）
MIN_BALLOON_FILL_AREA = 12


def _balloon_window(x1: int, y1: int, x2: int, y2: int, im_w: int, im_h: int):
    """
    局部裁窗：先按比例外扩，再补足绝对边距，保证气泡边界能进画面。
    细长检测框（手写拟声词常被框成一条竖笔画）只靠比例外扩是没用的。
    """
    w, h = x2 - x1, y2 - y1
    pad_x = max(int(round(w * LOCAL_BALLOON_PAD_RATIO)), LOCAL_BALLOON_MIN_PAD)
    pad_y = max(int(round(h * LOCAL_BALLOON_PAD_RATIO)), LOCAL_BALLOON_MIN_PAD)
    return (max(0, x1 - pad_x), max(0, y1 - pad_y),
            min(im_w, x2 + pad_x), min(im_h, y2 + pad_y))


def _dominant_color(rgb_pixels: np.ndarray, bins: int = 8):
    """取主色（量化后出现次数最多的一档），返回 (颜色, 占比)。"""
    quant = (rgb_pixels // bins * bins).astype(np.int16)
    codes = (quant[:, 0].astype(np.int32) << 16) | (quant[:, 1] << 8) | quant[:, 2]
    values, counts = np.unique(codes, return_counts=True)
    best = values[int(np.argmax(counts))]
    chosen = codes == best
    return np.median(rgb_pixels[chosen], axis=0), float(counts.max()) / float(codes.size)


def _uniform_region_around_strokes(crop: np.ndarray, msk: np.ndarray,
                                   ring_px: int = 8, edge_px: int = 3,
                                   color_tol: int = 16,
                                   min_dominant_share: float = 0.2):
    """
    判断笔画外圈是否有明确底色，并按同色区域生长出“这个气泡的内部”。

    为什么不用 BT 的 Canny 轮廓法：手写拟声词的笔画常常紧贴气泡边缘，
    `canny & ~mask` 会把气泡轮廓切出缺口，闭合轮廓就找不到了。
    这里改成外圈取主色 + 同色连通生长，对黑底白字、白底黑字都成立，
    而且能顺带覆盖同一气泡里**没被检测到**的其他文字。

    Args:
        crop: 局部裁窗（RGB）
        msk: 裁窗坐标下的笔画掩码（>0 为文字）
    Returns:
        (fill_mask, base_color)；外圈没有明确底色时返回 (None, None)
    """
    if msk is None or not np.any(msk > 0):
        return None, None

    binary = np.where(msk > 0, 255, 0).astype(np.uint8)
    inner = cv2.dilate(binary, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * edge_px + 1, 2 * edge_px + 1)))
    outer = cv2.dilate(binary, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * ring_px + 1, 2 * ring_px + 1)))
    ring = cv2.bitwise_and(outer, 255 - inner)
    ring_pixels = crop[ring > 0]
    if ring_pixels.size == 0:
        return None, None

    base, share = _dominant_color(ring_pixels)
    if share < min_dominant_share:
        # 外圈颜色很杂，多半是压在画面/网点上的字，交给修复模型
        return None, None

    diff = np.abs(crop.astype(np.int16) - base.astype(np.int16)).max(axis=2)
    # 边缘当作屏障，否则白底气泡会和画面里的白色区域连成一片，区域一路漏出去
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    edges = cv2.dilate(cv2.Canny(gray, 60, 160, L2gradient=True), np.ones((3, 3), np.uint8))
    similar = np.where((diff <= color_tol) & (edges == 0), 1, 0).astype(np.uint8)
    _, label_map = cv2.connectedComponents(similar, connectivity=8)
    seed_labels = [int(v) for v in np.unique(label_map[ring > 0]) if v != 0]
    if not seed_labels:
        return None, None

    region = np.isin(label_map, seed_labels)
    # 同色区域必须明显大于笔画本身，否则说明只是零星同色像素，
    # 填出来的色块会和周围脱节
    if float(np.count_nonzero(region)) < 0.8 * float(np.count_nonzero(inner)):
        return None, None

    return (region | (inner > 0)), base


def solid_fill_uniform_balloons(
    img: np.ndarray,
    remaining_mask: np.ndarray,
    mask_tight: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    气泡模型未命中时的兜底：按待修复蒙版的连通块逐个裁窗，判断笔画外圈是否为纯色，
    是就直接用底色填掉（含同一气泡里漏检的文字），完全跳过修复模型。

    这一路专门解决“气泡内原文擦掉后还留黑色残影”：反色气泡（黑底白字）、
    手写拟声词这类位置，精修蒙版往往只盖住笔画中心，交给 LaMa 会把周围的黑/白
    继续抹进洞里，于是留下鬼影。纯色填充没有这个问题，而且不花显存。

    Returns:
        (filled_img, remaining_mask, filled_region_count)
    """
    filled = img.copy()
    rgb = filled[:, :, :3] if filled.ndim == 3 and filled.shape[2] == 4 else filled
    remaining = remaining_mask.copy()
    im_h, im_w = rgb.shape[:2]
    tight_bin = np.where(mask_tight >= 127, 255, 0).astype(np.uint8)
    filled_count = 0

    # 按连通块处理：一个检测框可能横跨好几个气泡（手写拟声词常被并成一框）
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
        np.where(remaining > 0, 1, 0).astype(np.uint8), connectivity=8)

    for idx in range(1, num_labels):
        x1, y1, w, h, area = [int(v) for v in stats[idx]]
        if area < MIN_BALLOON_FILL_AREA or w <= 0 or h <= 0:
            continue
        x2, y2 = x1 + w, y1 + h

        ex1, ey1, ex2, ey2 = _balloon_window(x1, y1, x2, y2, im_w, im_h)
        if ex2 <= ex1 or ey2 <= ey1:
            continue
        crop = rgb[ey1:ey2, ex1:ex2]
        msk = np.zeros(crop.shape[:2], dtype=np.uint8)
        msk[y1 - ey1:y2 - ey1, x1 - ex1:x2 - ex1] = tight_bin[y1:y2, x1:x2]
        if not np.any(msk > 0):
            continue

        fill_sel, base = _uniform_region_around_strokes(crop, msk)
        if fill_sel is None:
            logger.debug("[balloon-fill] block %s window=%s -> surroundings not uniform, leave to model",
                         (x1, y1, x2, y2), crop.shape[:2])
            continue

        crop[fill_sel] = np.clip(np.round(base), 0, 255).astype(np.uint8)
        rem_win = remaining[ey1:ey2, ex1:ex2]
        rem_win[fill_sel] = 0
        filled_count += 1

    return filled, remaining, filled_count


def solid_fill_pure_bubbles(
    img: np.ndarray,
    mask: np.ndarray,
    text_regions: List,
    mask_tight: np.ndarray,
    bubble_mask: np.ndarray,
    overlap_threshold: float,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    对匹配的纯色气泡，只在修复蒙版与气泡蒙版的交集内直接用背景中位色填充，避免覆盖修复蒙版之外的气泡内容。

    Args:
        img: RGB 或 RGBA 工作图
        mask: 精修（膨胀）后的修复掩码，与 img 同高宽；填色区域会从中清零
        text_regions: 文本区域列表，用现有模型气泡重叠逻辑选择对应气泡
        mask_tight: 膨胀后的原始文字蒙版，仅用于从气泡中扣除文字像素、采样背景色
        bubble_mask: 已按比例内缩的气泡模型输出蒙版，用于识别匹配的气泡连通块
        overlap_threshold: 文本框位于模型气泡内的最小重叠率

    Returns:
        (filled_img, remaining_mask, filled_region_count)，不修改输入。
    """
    filled_img = img.copy()
    remaining_mask = mask.copy()
    rgb = filled_img[:, :, :3] if filled_img.ndim == 3 and filled_img.shape[2] == 4 else filled_img
    tight_bin = np.where(mask_tight >= 127, 255, 0).astype(np.uint8)
    bubble_bin = np.where(bubble_mask > 0, 255, 0).astype(np.uint8)
    if not np.any(bubble_bin):
        return filled_img, remaining_mask, 0

    num_labels, label_map = cv2.connectedComponents(
        np.where(bubble_bin > 0, 1, 0).astype(np.uint8),
        connectivity=8,
    )
    overlap_threshold = max(0.0, min(float(overlap_threshold), 1.0))

    region_bboxes = []
    for region in text_regions:
        try:
            x1, y1, x2, y2 = [int(round(float(v))) for v in region.xyxy]
        except Exception:
            continue
        if x2 > x1 and y2 > y1:
            region_bboxes.append((x1, y1, x2 - x1, y2 - y1))

    filled_regions = set()
    for label_idx in range(1, num_labels):
        region_bubble = np.where(label_map == label_idx, 255, 0).astype(np.uint8)
        matched_regions = {
            idx for idx, bbox in enumerate(region_bboxes)
            if calc_bbox_mask_overlap_ratio(bbox, region_bubble) >= overlap_threshold
        }
        if not matched_regions:
            continue

        non_text_mask = cv2.bitwise_and(region_bubble, 255 - tight_bin)
        non_text_px = rgb[non_text_mask > 0]
        if not non_text_px.size:
            continue
        average_bg_color = np.median(non_text_px, axis=0)
        std_rgb = np.std(non_text_px - average_bg_color, axis=0)
        inpaint_thresh = 7 if np.std(std_rgb) > 1 else 10
        if np.max(std_rgb) >= inpaint_thresh:
            continue

        # 气泡蒙版只负责识别候选气泡；实际填色严格限制在修复蒙版内。
        fill_region = (region_bubble > 0) & (mask > 0)
        if not np.any(fill_region):
            continue
        rgb[fill_region] = np.clip(np.round(average_bg_color), 0, 255).astype(np.uint8)
        remaining_mask[fill_region] = 0
        filled_regions.update(matched_regions)

    return filled_img, remaining_mask, len(filled_regions)


# 逐块修复的固定画布尺寸桶（仅在 ROCm 等动态尺寸编译开销极大的后端启用）。
# 原因：ROCm/MIOpen 每遇到一个新的输入尺寸都要重新 autotune 并编译卷积算子，
# 实测每个新尺寸约 8s；不设桶时一页十几个连通块逐块重编译反而比整页慢数倍。
# 桶上限放开至 2048（仍受用户 inpainting_size 约束），避免默认 2048 档位下的
# 高清裁窗被硬压到 1024 再放大变糊。CUDA/MPS/CPU 动态尺寸开销低，保持自然正方形。
INPAINT_CANVAS_BUCKETS = (256, 384, 512, 768, 1024, 1536, 2048)

# 同文本框合并的紧凑度上限：合并后外接框面积不能超过各子块外接框面积和的该倍数，
# 防止把斜向/分散拟声词或纯色填充后留在气泡四角的残余碎块揉成一个超大裁窗。
PER_BLOCK_MERGE_MAX_AREA_BLOAT = 2.5


def _canvas_bucket(longest_side: int, size_limit: int = 0) -> int:
    """
    选不小于 longest_side 的最小桶。

    size_limit 是用户的 inpainting_size，作为硬上限：逐块修复不能绕过它
    用更大的画布，否则设置里的「修复大小」在逐块模式下失效。
    """
    limit = int(size_limit) if size_limit and size_limit > 0 else 0
    buckets = [b for b in INPAINT_CANVAS_BUCKETS if not limit or b <= limit]
    if not buckets:
        # 上限比最小桶还小：直接把上限当画布，由 _pad_to_square 等比缩小
        return max(1, limit)
    for size in buckets:
        if longest_side <= size:
            return size
    return buckets[-1]


def _pad_to_square(crop: np.ndarray, msk: np.ndarray, canvas: int):
    """
    把裁窗塞进 canvas×canvas：超出的等比缩小，剩余部分镜像补齐（不做无谓放大）。

    使用 BORDER_REFLECT 同步补齐图像与掩码：
    - 纹理在边界处自然衔接，不会像 BORDER_REPLICATE 那样把单像素边缘（如气泡黑框、
      深色头发或贴边蒙版）拉成横贯画布的条纹或巨型白带；
    - 与 BORDER_REFLECT_101 不同，BORDER_REFLECT 在宽/高为 1px 时也能安全工作；
    - 掩码同步镜像，避免补边中出现的文字被模型当成背景原样保留。

    返回 (crop_sq, msk_sq, content_h, content_w)，content_* 是缩小后的有效内容尺寸，
    贴回时用它裁掉补边。
    """
    ch, cw = crop.shape[:2]
    longest = max(ch, cw)
    if longest > canvas:
        scale = canvas / float(longest)
        nw = max(1, int(round(cw * scale)))
        nh = max(1, int(round(ch * scale)))
        crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
        # 缩小掩码不能丢笔画：最近邻会整行整列跳过，1px 竖线可能直接消失，
        # 而 remaining_mask 仍按原标签清除，于是字留下来却被标记成已修复。
        # 面积平均后取 >0 保住任何非零覆盖；必须先转 float32：uint8 下 OpenCV
        # 会对结果做整数舍入，2048→64 这种倍率里单个白像素的均值约 0.25，
        # 直接舍入成 0，后面的 >0 就再也捞不回来。
        msk = np.where(
            cv2.resize(msk.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA) > 0,
            255, 0,
        ).astype(np.uint8)
        ch, cw = nh, nw

    pad_bottom, pad_right = canvas - ch, canvas - cw
    crop_sq = cv2.copyMakeBorder(crop, 0, pad_bottom, 0, pad_right, cv2.BORDER_REFLECT)
    msk_sq = cv2.copyMakeBorder(
        np.ascontiguousarray(msk), 0, pad_bottom, 0, pad_right, cv2.BORDER_REFLECT
    )
    return crop_sq, msk_sq, ch, cw


def _group_components_by_region(
    labels: np.ndarray,
    stats: np.ndarray,
    text_regions,
    im_w: int = 0,
    im_h: int = 0,
    size_limit: int = 0,
    expand_ratio: float = 0.05,
    max_area_bloat: float = PER_BLOCK_MERGE_MAX_AREA_BLOAT,
) -> Dict[int, int]:
    """
    把落在同一个文本框（略微外扩 expand_ratio）里且布局紧凑的连通块归到一组：
    同一气泡内紧邻的多行文字共用一次上下文，避免邻行未遮罩文字混入 2× 裁窗。

    防退化保护：
    - 每个连通块只归属面积最小的匹配文本框，不做跨框传递合并，避免相邻气泡被
      外扩框链式串成一个超大裁窗；
    - 紧凑度检查：合并外接框面积超过各子块外接框面积和的 max_area_bloat 倍时
      不合并（如斜向分散拟声词、纯色填充后留在气泡四角的碎块）；
    - 降采样保护：若合并后 2× 扩窗超过 size_limit（会强行触发缩图）且大于任意
      单个子块扩窗，则保持拆分，避免原本能 1:1 精修的块被合并压糊。

    返回 {label_idx: group_id}，只包含成组的连通块；未命中的各自成组。
    组号取组内最小 label，保证结果与文本框遍历顺序无关。
    """
    if not text_regions:
        return {}

    num_labels = len(stats)
    if num_labels <= 2:
        return {}

    if (im_w <= 0 or im_h <= 0) and labels is not None and getattr(labels, "ndim", 0) >= 2:
        im_h, im_w = labels.shape[:2]

    region_rects = []
    for region_idx, region in enumerate(text_regions):
        try:
            x1, y1, x2, y2 = [float(v) for v in region.xyxy]
        except Exception:
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        rw = x2 - x1
        rh = y2 - y1
        ex = rw * expand_ratio
        ey = rh * expand_ratio
        region_rects.append((rw * rh, region_idx, x1 - ex, y1 - ey, x2 + ex, y2 + ey))

    if not region_rects:
        return {}

    region_members: Dict[int, List[int]] = {}
    for idx in range(1, num_labels):
        sx, sy, sw, sh, area = stats[idx]
        if area <= 0:
            continue
        cx, cy = sx + sw / 2.0, sy + sh / 2.0
        best_region = None
        for r_area, r_idx, rx1, ry1, rx2, ry2 in region_rects:
            if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                cand = (r_area, r_idx)
                if best_region is None or cand < best_region:
                    best_region = cand
        if best_region is not None:
            region_members.setdefault(best_region[1], []).append(idx)

    limit = int(size_limit) if size_limit and size_limit > 0 else 0
    group_of: Dict[int, int] = {}
    for members in region_members.values():
        if len(members) < 2:
            continue

        xs1 = min(int(stats[i][0]) for i in members)
        ys1 = min(int(stats[i][1]) for i in members)
        xs2 = max(int(stats[i][0]) + int(stats[i][2]) for i in members)
        ys2 = max(int(stats[i][1]) + int(stats[i][3]) for i in members)
        merged_bbox_area = (xs2 - xs1) * (ys2 - ys1)
        sum_member_bbox_area = sum(int(stats[i][2]) * int(stats[i][3]) for i in members)
        if sum_member_bbox_area <= 0 or merged_bbox_area > max_area_bloat * sum_member_bbox_area:
            continue

        if limit > 0 and im_w > 0 and im_h > 0:
            mex1, mey1, mex2, mey2 = enlarge_window([xs1, ys1, xs2, ys2], im_w, im_h, ratio=2.0)
            merged_long = max(mex2 - mex1, mey2 - mey1)
            if merged_long > limit:
                max_member_long = 0
                for idx in members:
                    mx1, my1, mw, mh, _ = map(int, stats[idx])
                    ix1, iy1, ix2, iy2 = enlarge_window(
                        [mx1, my1, mx1 + mw, my1 + mh], im_w, im_h, ratio=2.0
                    )
                    max_member_long = max(max_member_long, ix2 - ix1, iy2 - iy1)
                if merged_long > max_member_long:
                    continue

        root = min(members)
        for idx in members:
            if idx != root:
                group_of[idx] = root
    return group_of


async def inpaint_regions_per_block(img: np.ndarray, remaining_mask: np.ndarray,
                                    inpaint_fn, text_regions=None,
                                    size_limit: int = 0,
                                    use_canvas_buckets: bool = False) -> Tuple[np.ndarray, int]:
    """
    逐块修复：将填色后优化蒙版的每个孤立连通块，
    按自身外接框裁 2 倍窗口单独修复再只回写蒙版像素。

    与整页修复的差异：
    - 逐块小窗口内掩码占比大，LaMa 修复质量远好于整页长条掩码（整页会留文字鬼影）
    - 同一文本框内紧凑的多行连通块合为一组，避免同行邻近文字未遮罩混入裁窗；
      跨框、稀疏或会导致被迫缩图的情况保持拆分
    - 默认（CUDA/MPS/CPU）按每个裁窗的自然最长边镜像补方，不强塞固定大桶，
      保留 1:1 清晰度且不增加 CPU/CUDA 多余填充算力
    - 开启 use_canvas_buckets（ROCm 自动启用）时，补齐到固定尺寸桶并按桶排序，
      避免 MIOpen 逐块重编译卷积算子

    Args:
        inpaint_fn: async (crop, mask) -> inpainted crop
        text_regions: 可选，用于把同一气泡内紧凑的多行连通块合并
        size_limit: 可选，用户的 inpainting_size，作为合并与固定画布桶的尺寸上限
        use_canvas_buckets: 是否将裁窗收敛到固定画布桶（ROCm 推荐开启）
    Returns:
        (result_img, inpainted_block_count)。img 不被修改；
        remaining_mask 会被原地清零已修复连通块。
    """
    result = img.copy()
    im_h, im_w = result.shape[:2]
    mask_bin = np.where(remaining_mask > 0, 255, 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bin, connectivity=8)
    if num_labels <= 1:
        return result, 0

    limit = int(size_limit) if size_limit and size_limit > 0 else 0
    merge_limit = limit
    if use_canvas_buckets:
        max_bucket = _canvas_bucket(INPAINT_CANVAS_BUCKETS[-1], limit)
        merge_limit = min(limit, max_bucket) if limit > 0 else max_bucket

    group_of = _group_components_by_region(
        labels, stats, text_regions, im_w=im_w, im_h=im_h, size_limit=merge_limit
    )
    groups: Dict[int, list] = {}
    for label_idx in range(1, num_labels):
        if stats[label_idx][4] <= 0:
            continue
        groups.setdefault(group_of.get(label_idx, label_idx), []).append(label_idx)

    blocks = []
    for members in groups.values():
        xs1 = min(int(stats[i][0]) for i in members)
        ys1 = min(int(stats[i][1]) for i in members)
        xs2 = max(int(stats[i][0]) + int(stats[i][2]) for i in members)
        ys2 = max(int(stats[i][1]) + int(stats[i][3]) for i in members)
        ex1, ey1, ex2, ey2 = enlarge_window([xs1, ys1, xs2, ys2], im_w, im_h, ratio=2.0)
        if ex2 <= ex1 or ey2 <= ey1:
            continue
        longest = max(ex2 - ex1, ey2 - ey1)
        canvas = _canvas_bucket(longest, limit) if use_canvas_buckets else longest
        blocks.append((canvas, (ex1, ey1, ex2, ey2), members))

    if use_canvas_buckets:
        # 按画布桶排序：同尺寸的调用连在一起，ROCm/MIOpen 计划只编译一次
        blocks.sort(key=lambda item: item[0])

    count = 0
    for canvas, (ex1, ey1, ex2, ey2), members in blocks:
        block_sel = np.isin(labels[ey1:ey2, ex1:ex2], members)
        msk = np.where(block_sel, 255, 0).astype(np.uint8)
        crop = result[ey1:ey2, ex1:ex2].copy()
        crop_sq, msk_sq, ch, cw = _pad_to_square(crop, msk, canvas)
        out = await inpaint_fn(crop_sq, msk_sq)
        patch = out[:ch, :cw]
        if patch.shape[:2] != crop.shape[:2]:
            patch = cv2.resize(
                patch, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_CUBIC
            )
        # 只回写本组选中的像素。整块贴回会把未选中背景也过一遍缩放重采样，
        # 重叠裁窗还会覆盖别组已修好的结果。
        target = result[ey1:ey2, ex1:ex2]
        target[block_sel] = patch[block_sel]
        for label_idx in members:
            x1, y1, w, h, _ = map(int, stats[label_idx])
            remaining_view = remaining_mask[y1:y1 + h, x1:x1 + w]
            remaining_view[labels[y1:y1 + h, x1:x1 + w] == label_idx] = 0
        count += 1
    return result, count
