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

## 2026-12-29 追加：按用户纠正改为 LaMa-manga 擦原文
- 之前的“不擦原文直接叠图”理解错误：`adf27a4` 已由 `57cc7d0` revert，
  最终代码中不再保留 `replace_paste_skip_erase`。
- 移植 `manga-remake/textdet/inpaint_lama.py` 为
  `manga_translator/inpainting/lama_manga_model.py`，保留其模型结构、窗口推理、
  纯色纸面填平和 `ERASE_GROW=2`；只移除了 remake 的权重下载辅助函数，改由本仓库
  `ModelWrapper` 管理下载。
- 新增 `LamaMangaInpainter` 并注册 `Inpainter.lama_manga`；权重
  `mayocream/lama-manga`（约 204MB）首次使用时下载到
  `models/inpainting/lama-manga.safetensors`，SHA-256
  `a790515e9da839b8d89af7d565ceb110d908b7d6fbdb991f2acb2ec7d9b08bdb`。
- 新增 `render.replace_use_lama_manga` 设置，默认关闭；开启时替换翻译的擦原文步骤
  固定使用 LaMa-manga，不受全局修复模型选择影响，调用后恢复原修复模型值。
- 全局修复模型下拉框也新增 `lama_manga`，可用于其他模式；locale、`app_logic.py`
  标签映射、server 隐藏键、`doc/SETTINGS.md`、`doc/USAGE.md` 已同步。
- 测试：
  - `python -m pytest test/test_replace_translation_alignment.py -q` → `10 passed`
  - `python -m pytest test -q` → `1002 passed, 2 skipped, 5 warnings, 11 subtests passed in 47.88s`
    （exit code 0）
  - 假 translator 断言：开启 `replace_use_lama_manga` 后 `_run_inpainting` 收到
    `Inpainter.lama_manga`，调用结束后恢复原 `Inpainter.none`。
  - 真实模型冒烟：用本地 `lama-manga.safetensors` 对 256×256 合成图推理，
    `erase_text_image` 返回 `mask_px=18042`、全部走 LaMa、输出最大像素差 232；
    `LamaMangaInpainter` 类的 `download/load/inpaint/unload` 均通过，约 1.7 秒。
- 未验证：真实漫画页全链路；未移植 remake 的 `screentone_restore` 网点回填。

## 2026-12-29 追加：修复 fork 分支误报更新
- 现象：当前 3.0.5，弹窗提示“最新 3.0.4”，提交 32bb7f4 → a619ca6，落后 36 个。
- 定位：
  - 桌面 UI 的 `_update_branch` 固定为 `main`，在 `fork` 分支上仍拿 `origin/main` 比较；
  - 本仓库 origin 的 fetch refspec 很窄，旧版 `fetch_origin` 只写 FETCH_HEAD，
    `origin/main` 停留在旧提交 a619ca6；
  - 更新工具会 `checkout -f -B` 目标分支并覆盖本地改动，不能对 fork 分支自动提示更新。
- 修复：
  - `desktop_qt_ui/ui/main_page/view.py`：启动时读取当前分支；main/beta 用当前分支，
    detached 回落 main，其他分支禁用自动/手动更新检查与更新入口；关于页对应按钮/下拉框禁用并显示提示。
  - `desktop_qt_ui/core/git_update_helpers.py`：`fetch_origin` 改为
    `git fetch origin +refs/heads/<branch>:refs/remotes/origin/<branch>`，确保远程引用刷新。
  - 全部 locale 新增“当前分支不自动检查更新”提示。
- 测试：
  - `python -m pytest test/test_update_service.py -q` → `12 passed`
  - `python -m pytest test -q` → `1005 passed, 2 skipped, 5 warnings, 11 subtests passed in 43.91s`
    （exit code 0）
  - 实测：在 `fork` 分支调用 `_resolve_update_branch` 得到 `supported=False`；
    修复后的 fetch 将 `origin/main` 从陈旧 a619ca6 刷新到 `9f015e6c17d4ef703497fe384743e848738c0c4b`（behind=37）。
- 边界：本次只修桌面 UI 的更新检查；手工运行打包维护脚本仍应遵循其自身分支逻辑。
