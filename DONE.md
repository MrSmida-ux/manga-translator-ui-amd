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

## 2026-12-29 追加：修复旧配置 `lama_large_512px` 校验失败
- 现象：启动替换翻译时报 `InpainterConfig` 校验错误，旧配置值 `lama_large_512px` 不在当前枚举中。
- 修复：
  - `manga_translator/config.py` 的 `InpainterConfig` 与 `desktop_qt_ui/core/config_models.py`
    的 `InpainterSettings` 增加 before-validator，兼容旧值
    `lama_large_512px` / `lama_large_512` → `lama_large`。
  - 本地 `config/config.json` 的 `inpainter` 已改为 `lama_large`。
  - `doc/SETTINGS.md`、`test/test_blur_inpainter.py` 同步。
- 测试：
  - `python -m pytest test/test_blur_inpainter.py -q` → `7 passed`
  - `python -m pytest test -q` → `1006 passed, 2 skipped, 12 warnings, 11 subtests passed in 96.83s`
    （exit code 0）
  - 直接验证 `Config(inpainter={"inpainter": "lama_large_512px"})` 解析为 `Inpainter.lama_large`。
- 清理：回退示例配置中被误写入的本地个人设置，保持 `config/config-example.json` 与上游一致。

## 2026-12-29 追加：替换翻译译文图片目录选择移到翻译任务面板
- 需求：替换翻译的译文图片目录每本书可能不同，入口应放在主页「翻译任务」面板。
- 改动：
  - `desktop_qt_ui/ui/main_page/pages/translation_page.py`：任务卡片新增「译文图片目录」行
    （输入框、浏览...、打开），初始值读取 `render.replace_translated_images_dir`；
    提交时发出 `setting_changed` 保存配置，支持清除按钮与目录打开。
  - `desktop_qt_ui/ui/main_page/runtime.py`：仅替换翻译模式显示该行，切换模式时自动显隐。
  - `desktop_qt_ui/ui/main_page/view.py`：配置加载时同步输入框；语言切换刷新标签/按钮/提示。
  - `desktop_qt_ui/ui/main_page/settings_tab_layout.json`、`dynamic_settings.py`：移除设置页
    「Mode Specific」中的重复入口。
  - `doc/SETTINGS.md`、`doc/USAGE.md` 更新界面说明；新增
    `test/test_replace_translation_task_panel.py`。
- 测试：
  - `python -m pytest test/test_replace_translation_task_panel.py test/test_workflow_stages.py test/test_import_config_workflow_sync.py test/test_replace_translation_alignment.py -q`
    → `33 passed`
  - `python -m pytest test -q` → `1009 passed, 2 skipped, 5 warnings, 11 subtests passed in 77.92s`
    （exit code 0）

## 2026-12-29 追加：修复替换翻译 `Translation result is empty`（生肉/译文文件名不同）
- 现象：替换翻译全部 24 张图片被跳过，弹窗只显示 `错误原因: Translation result is empty`。
- 根因：译文目录选择正确，但生肉图 `0003_left.jpg`… 与译文图 `009.jpg`… 文件名完全不同，
  且 `render.replace_translation_match_by_order` 为 `false`，同名匹配逐张失败。
- 改动：
  - `manga_translator/utils/replace_translation.py`：缺少同名译文/顺序无配对时设置
    `ctx.translation_error`，明确提示检查译文目录或开启「按文件顺序匹配」。
  - `desktop_qt_ui/ui/main_page/pages/translation_page.py`：任务面板新增「按文件顺序匹配」
    复选框（仅替换翻译模式显示），提交/同步 `render.replace_translation_match_by_order`。
  - `desktop_qt_ui/ui/main_page/runtime.py`、`view.py`：纳入显隐、配置同步与语言刷新。
  - `desktop_qt_ui/ui/main_page/settings_tab_layout.json`：移除设置页重复入口。
  - `doc/SETTINGS.md`、`doc/USAGE.md`、`test/test_replace_translation_task_panel.py`、
    `test/test_replace_translation_alignment.py` 同步。
  - 本地 `config/config.json` 开启 `render.replace_translation_match_by_order`；
    按自然顺序验证该本 24 张生肉图配对 24 张译文图。
- 测试：
  - `python -m pytest test/test_replace_translation_task_panel.py test/test_replace_translation_alignment.py -q`
    → `14 passed`
  - `python -m pytest test -q` → `1010 passed, 2 skipped, 5 warnings, 11 subtests passed in 75.90s`
    （exit code 0）
- 清理：回退测试写入的 `config/config-example.json` 副作用，保持与上游一致。

## 2026-12-29 追加：替换翻译专用蒙版与抹除逻辑
- 需求：MTU 原检测/擦除在替换链路有残留且偶发残影，参考 `G:\project\Koharu` 与 `E:\project\manga-remake` 打造替换链路自己的蒙版和抹除逻辑。
- 改动：
  - 新增 `manga_translator/utils/replace_erase.py`：直接消费检测器像素蒙版（Koharu 清理后字形蒙版 / 概率图滞后阈值），按匹配生肉区域扩张框做连通域门控，再做墨线吸附、填洞、小字块填实、碎点/页边清理、2px 基础膨胀 + `mask_dilation_offset` 折算（0.3x，上限 20px）；空蒙版回退匹配区域框。
  - 新增 `manga_translator/utils/screentone_restore.py`（从 remake 移植，纯 OpenCV/NumPy）。
  - `inpainting_lama_manga.py` 新增 `erase_rgb`，`_infer` 复用：remake `grow=2`、纯色纸面填色、LaMa、grow 后蒙版上的网点回填。
  - `inpainting/__init__.py` `dispatch` 增加 `allow_split` 开关；`manga_translator.py` `_run_inpainting` 识别 `ctx.replace_dedicated_erase` 后绕过 MTU 通用 solid-fill / per-block / 长页切片，直接整页调用专用抹除。
  - `replace_translation.py` 新增 `_prepare_replace_erase_mask` 并在主流程替换旧 `_prepare_replace_inpaint_mask` 调用（旧 helper 保留用于兼容测试/回退）。
  - 新增 `test/test_replace_erase_mask.py`（9 项）。
- 验证：
  - 新增测试：9 passed。
  - 全量测试：1019 passed, 2 skipped, 5 warnings, 11 subtests passed in 77.88s。
  - 真实单页替换烟测（`0003_left.jpg` 对 `009.jpg`）：success=True，`[ReplaceMask] source=detector_mask raw=134003px gated=107514px final=170784px`；`[ReplaceErase] inpainter=Inpainter.lama_manga`；`LaMa-manga erase: mask=185192px plain=7461px lama=177731px windows=12 screentone=0px`。

## 2026-12-29 追加：OCR 文本相同区域跳过蒙版与后续处理
- 现象：开启「跳过译文页没改动的区域」后，OCR 文本完全相同的区域（如 `SEX♡`、`バタン`）仍被蒙版、抹除和渲染。
- 根因：原过滤只比较墨线形状错配，不比较生肉/译文 OCR 文本；两版扫描差异使相同文本仍被保留。
- 改动：
  - `manga_translator/utils/replace_translation_alignment.py` 新增 `normalize_unchanged_text`（NFKC、去空白/换行/不可见格式字符）与 `filter_unchanged_text_matches`（文本非空且归一化相同则剔除匹配对）。
  - `manga_translator/utils/replace_translation.py` 在匹配后、构建 `matched_regions`/`inpaint_regions` 前过滤文本相同配对；这些区域不进入专用蒙版门控、不擦除、不渲染。直接粘贴模式同步从翻译图蒙版清除这些区域。
  - `doc/SETTINGS.md` 更新开关说明；`test/test_replace_translation_alignment.py` 新增 3 项测试。
- 验证：
  - `test_replace_translation_alignment.py`：14 passed；`test_replace_erase_mask.py`：9 passed。
  - 全量：1022 passed, 2 skipped, 5 warnings, 11 subtests passed in 77.92s。
  - 真实单页烟测（`0003_left.jpg` 对 `009.jpg`）：`[Unchanged] Skipped 1 text-identical matched pair(s) ... R11="SEX♡"`，`10 -> 9 region pairs`，`Final regions: 9 for rendering, 9 for inpainting`，success=True。
- 清理：已恢复 `config/config-example.json`。

## 2026-12-30 追加：修复 Windows+ROCm 模型加载 0xC0000005，并调整默认性能设置
- 现象：批量翻译（09:41「Loading models」）与编辑器 OCR（09:48「Using OCR model from property panel: hayai_ocr」）两处进程以 `0xC0000005` 退出。faulthandler 堆栈固定在 `transformers/core_model_loading.py::_materialize_copy` → `torch/storage.py::__getitem__`，由 `ThreadPoolExecutor` 异步加载线程触发；事件日志无故障模块记录（非 Qt/Hook 崩溃）。
- 根因：transformers 5.15 默认用线程池异步 materialize safetensors 权重，在 Windows + ROCm(torch 2.13.0+rocm10.2) 上偶发访问违例；此前只有 MPS 路径通过 `ensure_serial_mps_loading` 关闭了该异步加载。
- 修复：`manga_translator/__init__.py`、`desktop_qt_ui/main.py` 在 `sys.platform == 'win32'` 下 `os.environ.setdefault('HF_DEACTIVATE_ASYNC_LOAD', '1')`（可用环境变量或 `.env` 覆盖）。权重仍按原 dtype 直接上 GPU，不影响推理速度，仅模型加载阶段改同步。
- 默认性能设置（`config/config.json` 与 `config/config-example.json` 同步）：
  - `inpainter.inpainting_precision`: `fp32` → `bf16`（lama_large 走 autocast bf16，后端默认值也是 bf16）。
  - `cli.batch_concurrent`: `false` → `true`（标准/高质量批量启用四线程流水线；`replace_translation` 等不兼容模式自动回退串行）。
- 验证：
  - 未设置外部环境变量时导入 `manga_translator` 后 `HF_DEACTIVATE_ASYNC_LOAD=1`；`prepare(hayai_ocr, cuda)` 15.3s 成功、`prepare(paddleocr_vl, cuda)` 18.5s 成功。
  - `lama_large` + `bf16` + `inpainting_size=1024` 在 RX 7900 XTX 上修复冒烟通过（峰值显存 2.74GB）。
  - `pytest test/test_mps_model_loading.py test/test_hayai_ocr.py -q` → 11 passed。
  - `AppSettings` 校验两份配置通过；`py_compile` 两个改动文件通过。

## 2026-12-30 追加：关闭 AI 断句后首次渲染崩溃（0xE06D7363）— HanLP 断句模型固定 CPU
- 现象：关闭「AI断句」后重跑 3 张批量（log_20261230103638.txt，10:45:49 起），译文已恢复单句（无重复 [BR]），但在 10:47:57 渲染 047.jpg 起步阶段进程以退出码 -529697949（0xE06D7363，未捕获 C++ 异常）崩溃，日志无 Python Traceback、事件日志无故障模块。
- 根因：渲染线程首次加载中文语义断句模型 HanLP（`hanlp.load`）时默认把两个 Electra-small 模型搬到 GPU[0]，同一时刻后台修复线程正在 GPU 上跑 lama_large（bf16），Windows + ROCm 下并发占用同一设备触发原生异常。HanLP 仅在主线程单线程导出时加载过（10:11），故此前未暴露。
- 修复：`manga_translator/rendering/chinese_linebreak.py` `_get_models()` 中 `hanlp.load(..., devices=-1)`，两个语义断句模型固定跑 CPU（模型很小，不影响可感知速度，也不再碰 GPU）。
- 验证：主线程调用 `_get_models()` 返回正常、分词正常，且 `torch.cuda.is_initialized() == False`；`hanlp.load` 后仅 CPU 模型。
- 备注：用户已在界面关闭「AI 断句」（`render.disable_auto_wrap=false`），本轮日志确认译文不再产出多份改写 [BR]；此崩溃与安装环境无关，无需重装。
