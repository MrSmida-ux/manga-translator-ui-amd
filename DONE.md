# DONE — 新 fork 完善替换翻译

## 分支
- 从 `upstream/main`（6c6a808）切出并切换到 `fork` 分支。
- 旧 `main` 未改动。
- 工作区原有的 `config/config-example.json` 用户改动保留，未纳入本次改动。

## 实现
- 新增 `manga_translator/utils/replace_translation_alignment.py`：
  - `find_good_matches`：优先 AKAZE + FLANN/LSH，缺失时退 ORB/SIFT；
  - `estimate_replacement_alignment`：RANSAC 单应 + ECC 精修，内点率 < 0.5、
    非有限矩阵、负行列式或 OpenCV 失败时返回 `None`；
  - `transform_regions_by_homography`：把翻译图 `TextBlock` 映射到生肉图坐标，
    按局部尺度缩放字号并清理全部几何缓存；
  - `warp_image_by_homography`：翻译图/蒙版整页 warp；
  - `filter_unchanged_regions`：自适应二值化墨线 + 距离变换，过滤两版字形未变的块。
- 接入 `manga_translator/utils/replace_translation.py`：
  - 匹配前优先用单应变换翻译图区域；失败则原样回退 `scale_regions_to_target`；
  - 可选跳过未改动区域（默认开启）；
  - 直接粘贴模式在有单应时整页 warp 翻译图与翻译图蒙版，没有单应时保持旧 resize；
  - 修复了翻译图蒙版为空时使用生肉图蒙版、又被误当成翻译图空间蒙版 warp 的边界情况。
- 配置/界面：
  - `manga_translator/config.py`、`desktop_qt_ui/core/config_models.py` 新增
    `render.replace_feature_alignment`（默认 `True`）与
    `render.replace_skip_unchanged`（默认 `True`）；
  - `desktop_qt_ui/ui/main_page/settings_tab_layout.json` 替换翻译区显示两项；
  - 全部 locale 的 `label_*` / `desc_*`、`app_logic.py` 标签映射、server 隐藏键已同步；
  - 文档：`doc/SETTINGS.md`、`doc/USAGE.md`。

## 测试与证据
- 新增 `test/test_replace_translation_alignment.py`（6 项）：
  - 合成页缩放+平移后的单应对齐；
  - 无特征图返回 `None`；
  - 单应变换区域坐标/字号/缓存；
  - 图像 warp 像素位移；
  - 未改动块过滤；
  - 假 translator 跑通的替换翻译流程：翻译图被缩放/平移，只有单应路径才能匹配。
- 命令：
  - `python -m pytest test/test_replace_translation_alignment.py -q`
    → `6 passed`
  - `python -m pytest test -q`
    → `998 passed, 2 skipped, 5 warnings, 11 subtests passed in 43.19s`
    （exit code 0）
- 实测环境：本地 `.venv` 的 OpenCV 为 5.0.0，缺少 `AKAZE_create`，
  因此上述测试走的是 ORB 回退后端；AKAZE 分支未在本机执行，但代码路径与 ORB 相同。
- 未验证：真实漫画页 + 真实 OCR/OCR 模型的全链路替换翻译；
  本轮只做了单元测试与假 translator 流程验证，未在完整模型环境跑过真实页面。
- 说明：`replace_skip_unchanged` 只作用于 OCR 重排渲染路径；直接粘贴模式仍使用
  翻译图完整蒙版（设置说明与 locale 描述已写明）。

## 2026-12-29 追加：自定义译文目录 + 按文件顺序匹配
- 配置项：
  - `render.replace_translated_images_dir`：默认空，走原
    `<生肉图目录>/manga_translator_work/translated_images`；非空时使用用户指定目录。
  - `render.replace_translation_match_by_order`：默认关闭；开启后忽略文件名，按自然
    文件名顺序配对（参照 manga-remake 的 `img_match_name`：1、2、10…，多余图片跳过）。
- 实现：
  - `find_translated_image` 增加可选目录参数，并抽出 `_resolve_translated_images_dir`。
  - 新增 `build_translated_image_order_map`、`_natural_sort_key`、`_list_supported_images`；
    在批处理进入循环前一次性生成顺序映射，循环内按映射取译文图。
  - 设置界面为译文目录提供输入框 +「选择文件夹」按钮；顺序匹配为开关。
  - locale、`app_logic.py` 标签映射、替换翻译页顶部提示、server 隐藏键同步更新；
    `doc/SETTINGS.md`、`doc/USAGE.md` 同步。
- 测试：
  - `python -m pytest test/test_replace_translation_alignment.py -q` → `8 passed`
  - `python -m pytest test -q` → `1000 passed, 2 skipped, 5 warnings, 11 subtests passed in 44.99s`
    （exit code 0）
  - 新增测试覆盖：自定义目录优先/默认回退、自然顺序配对、数量不等时跳过多余图片、
    假 translator 流程在自定义目录 + 顺序匹配下仍能对齐并渲染。
- 未验证：未在真实漫画页与完整模型环境中跑全链路；顺序匹配只按文件名自然排序，
  不读取文件内容判断配对是否正确。

## 2026-12-29 追加：remake 式叠图（不擦原文）设置
- 新增 `render.replace_paste_skip_erase`，默认关闭。
  - 开启后自动使用直接粘贴/叠图路径，不需要另外勾选直接粘贴。
  - 不调用 inpainting 擦生肉原文；粘贴范围取「生肉原文蒙版 ∪ 译文蒙版」，
    再把译文图像素叠上去，对应 manga-remake 默认的叠层方式。
  - 关闭时保持原行为：OCR 重排先擦原文再重排；直接粘贴也先擦原文。
- 设置界面、全部 locale、`app_logic.py` 标签映射、server 隐藏键、`doc/SETTINGS.md`、
  `doc/USAGE.md` 已同步；替换翻译页顶部提示也已说明该设置。
- 测试：
  - `python -m pytest test/test_replace_translation_alignment.py -q` → `9 passed`
  - `python -m pytest test -q` → `1001 passed, 2 skipped, 5 warnings, 11 subtests passed in 60.17s`
    （exit code 0）
  - 新测试验证：开启该设置后不调用 inpainting、不调用 OCR 重排，且输出确实发生像素变化；
    关闭时仍走原来的 inpainting + 重排路径。
- 未验证：未在真实漫画页与完整模型环境中跑全链路；不擦原文时旧扫描纸纹/色差可能保留，
  原文与译文笔画差异大时旧字边缘可能露出。
