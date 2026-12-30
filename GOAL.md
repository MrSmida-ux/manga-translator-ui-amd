# GOAL — 新 fork 完善替换翻译（提取译文并翻译生肉）

## 目标
在 `E:\project\manga-translator` 从 `upstream/main`（6c6a808）切出的 `fork` 分支上，
把「替换翻译」模式补强为能可靠处理**来源不同、裁剪/分辨率/轻微倾斜不同**的翻译图与生肉图：
- 翻译图与生肉图之间做几何对齐，再把翻译图的文本区域映射到生肉图坐标系；
- 跳过两版字形完全一致（未翻译的拟声词、艺术字）的区域，不擦不重排；
- 保持直接粘贴模式可用，并在有对齐矩阵时按矩阵粘贴翻译图与蒙版；
- 原有「按尺寸缩放 + 重叠率匹配」路径保留为回退，匹配失败时退回旧行为。

## 参考实现（只作蓝本，不整段搬运无关代码）
`E:\project\manga-remake`（4e55aad）中已经验证过的特性：
- `utils.find_good_matches` / `_refine_alignment` / `align_layer_to_base`：
  AKAZE + FLANN/LSH + RANSAC 单应 + ECC 亚像素精修，匹配不足或内点率低时退回缩放。
- `textdet/detector.py.filter_unchanged_blocks`：
  用自适应二值化墨线 + 距离变换的错配比例判断「同一处字是否被翻译改过」，
  对未改动块不盖蒙版，避免把旧图低清像素贴到新图上。
- `utils.__init__` 中 `text_mask_from_image` 的 `ref_detect`（上层译文页也检测）与 `diff_gate`；
  当前批次只按需移植能直接服务替换翻译的两项：几何对齐、未改动块跳过。

## 硬性底线
1. 非替换翻译模式的默认行为不变；直接粘贴模式在对齐失败时与旧逻辑一致。
2. 替换翻译默认路径：对齐可用则用特征对齐，不可用/不可靠则**逐字回退**到旧的
   `scale_regions_to_target` + `match_regions` 路径，不抛异常、不丢图。
3. 新增行为全部挂在替换翻译专属配置下；默认配置下其他模式不读取这些键。
4. 不新增模型/外部依赖；只用项目已依赖的 OpenCV / NumPy。
5. 不改 `E:\project\manga-remake`，不改上游文件命名与既有函数语义。
6. 不提交工作区中用户已有的 `config/config-example.json` 修改。

## 验收口径
- 几何：`fork` 分支上对齐函数对同页/缩放/平移/轻微透视的合成图能给出正确单应；
  低于匹配门限时返回 `None` 并走缩放回退。
- 区域：用单应变换后的 `TextBlock.lines` 落在生肉图对应位置；字号按局部尺度缩放。
- 未改动过滤：构造同一块字相同/不同的合成图，能分别保留与跳过。
- 配置/界面：新键出现在替换翻译设置区，有中英文标签与说明；默认值清楚。
- 测试：新增纯逻辑 pytest 用例；原有相关测试回归通过。
- 不验证：本轮无法在真实漫画页/完整模型环境下跑全链路，文档里明确写「未跑」。

## 范围外（留作后续）
- 把上层译文页检测结果并入生肉修复蒙版（manga-remake 的 `ref_detect`）；
- 网点回填、整页色调/纹理匹配、PSD 分层合成。

## 2026-12-29 追加：自定义译文目录 + 按文件顺序匹配
用户要求：
1. 可以自己选择译文图片目录，而不是固定使用
   `<生肉图目录>/manga_translator_work/translated_images`；
2. 文件名不一致时，支持按文件顺序配对，参照 `E:\project\manga-remake` 的
   `img_match_name`（自然文件名排序 + 一一配对 + 多余图片跳过）。

实现口径：
- `render.replace_translated_images_dir`：留空走原默认目录；非空时所有生肉图
  都从该目录按同名文件查找（同扩展名优先，其他受支持扩展名回退）。
- `render.replace_translation_match_by_order`：默认关闭；开启后忽略文件名，
  生肉图与译文图分别按自然文件名顺序（1、2、10…）排序，再按位置配对；
  数量不等时只处理能配上的部分，与 manga-remake 一致。
- 顺序配对在批处理进入循环前一次性生成映射；若未指定自定义目录，则按生肉图
  所属目录各自的默认 `translated_images` 分组后配对。
- 新设置项需要暴露到替换翻译设置区，并保持所有 locale、app_logic 标签映射、
  server 隐藏键同步。

## 2026-12-29 追加：manga-remake 的 LaMa-manga 擦原文
用户纠正：manga-remake 支持 LaMa 擦原文（`eraseTemplate`），之前的“不擦原文直接
叠图”是误解，已 revert，不在最终功能中保留。

实现口径：
- 移植 manga-remake `textdet/inpaint_lama.py` 的 LaMa-manga 推理
  （`mayocream/lama-manga`，与 remake 的抹字模型一致），新增
  `Inpainter.lama_manga` / `LamaMangaInpainter`，权重约 204MB，首次使用自动下载
  到 `models/inpainting/lama-manga.safetensors`。
- 新增 `render.replace_use_lama_manga`，默认关闭；开启后替换翻译的擦原文步骤固定
  使用 LaMa-manga，不受全局修复模型选择影响；调用结束后恢复原修复模型，避免泄漏到
  其他模式。
- 关闭时保持原行为：使用上方选择的修复模型擦原文。
- 需要暴露到替换翻译设置区，并同步所有 locale、app_logic 标签映射、server 隐藏键。
- 未移植 remake 的 `screentone_restore` 网点回填；当前只保证 LaMa-manga 擦原文。

## 2026-12-29 追加：修复 fork 分支误报更新
用户截图：当前 3.0.5 → 最新 3.0.4，提交 32bb7f4 → a619ca6，落后 36 个。

原因：
- 桌面 UI 把 `_update_branch` 固定成 `main`，不跟随当前 Git 分支；
- `fetch_origin` 只执行 `git fetch origin <branch>`，本仓库 origin 的 fetch refspec 很窄，
  该命令只写 FETCH_HEAD，不刷新 `refs/remotes/origin/<branch>`，导致
  `remote_commit` / `remote_file` 读到旧引用（a619ca6）；
- 在非 main/beta 分支（如 fork）上，更新工具会强制 checkout 目标分支并覆盖本地改动，
  不应自动提示更新。

修复：
- UI 启动时读取当前分支：detached 按 main 检查；main/beta 用当前分支；
  其他分支禁用自动/手动更新检查与更新入口，并在关于页显示提示。
- `fetch_origin` 改为 `git fetch origin +refs/heads/<branch>:refs/remotes/origin/<branch>`，
  保证比较使用最新远程引用。
- 新增 update-service 测试覆盖 fork 分支禁用、beta 分支跟随、detached 回落 main、
  以及 fetch refspec。

## 2026-12-29 追加：修复旧配置 `lama_large_512px` 校验失败
用户启动替换翻译时报 `InpainterConfig` 校验错误：`lama_large_512px` 不在当前枚举中。

处理：
- 后端 `InpainterConfig` 与桌面 `InpainterSettings` 增加 before-validator，
  将旧值 `lama_large_512px` / `lama_large_512` 自动迁移为 `lama_large`。
- 本地 `config/config.json` 中的旧值已改成 `lama_large`；
  `config/config-example.json` 上游示例原本就是 `lama_large`，无需修改。
- `doc/SETTINGS.md`、`test/test_blur_inpainter.py` 同步。

## 2026-12-29 追加：替换翻译译文图片目录选择移到翻译任务面板
用户要求：把替换翻译的译文目录选择放到主页「翻译任务」区域，因为每一本书可能不同。

实现：
- 主页「翻译任务」面板新增「译文图片目录」行（输入框 +「浏览...」+「打开」），
  仅当翻译流程模式为「替换翻译」时显示；切换模式自动显隐。
- 目录修改后直接持久化到 `render.replace_translated_images_dir`；启动/导入配置时
  同步输入框内容，切换语言同步更新标签、按钮与提示。
- 设置页「Mode Specific」中移除重复入口，避免两个控件不同步。
- `doc/SETTINGS.md`、`doc/USAGE.md` 更新说明；新增
  `test/test_replace_translation_task_panel.py` 覆盖显隐、提交/同步与去重。

## 2026-12-29 追加：修复替换翻译 `Translation result is empty`（生肉/译文文件名不同）
用户运行替换翻译后报「翻译错误 / Translation result is empty」。

原因：
- 配置中的译文目录选对了，但生肉图为 `0003_left.jpg`…`0026_right.jpg`，
  译文图为 `009.jpg`…`032.jpg`，两者文件名完全不同；
- 默认关闭「按文件顺序匹配」时，逐张按同名规则找不到任何译文图，
  24 张全部被跳过，批次失败且旧逻辑只回退为泛化错误 `Translation result is empty`。

处理：
- 主页「翻译任务」面板在「译文图片目录」下方新增「按文件顺序匹配」复选框
  （仅替换翻译模式显示），绑定 `render.replace_translation_match_by_order`，
  每本书可直接在任务面板勾选；设置页的重复入口同步移除。
- 找不到同名译文或开启顺序匹配仍无配对时，将明确原因写入 `ctx.translation_error`，
  提示检查译文目录或开启「按文件顺序匹配」。
- 本地 `config/config.json` 已将 `render.replace_translation_match_by_order` 设为 `true`；
  按自然顺序核对本子 24 张生肉图可一一配对 24 张译文图（`0003_left.jpg` → `009.jpg`）。
- 同步测试与文档。

## 2026-12-29 追加：替换翻译专用蒙版与抹除链路（参考 Koharu / remake）
用户反馈 MTU 原检测+擦除在替换翻译下会有文字残留，偶尔留下残影。
参考 `G:\project\Koharu` 的像素蒙版产物和 `E:\project\manga-remake` 的抹字实现，为替换翻译建立独立链路：

- 新增 `manga_translator/utils/replace_erase.py`：
  - 直接使用检测器像素蒙版（Koharu 布局检测的清理后字形蒙版；概率图走滞后阈值），不再走 MTU `fit_text` 的 CRF/多边形路径；
  - 用本次实际匹配到的生肉 `inpaint_regions` 扩大框做连通域门控，未匹配文字/拟声词不擦；
  - 参考 remake `merge_masks` 做墨线吸附、填洞、小字块填实、碎点/边缘碎条清理、基础 2px 椭圆膨胀；
  - 原 `mask_dilation_offset` 以 0.3 倍（上限 20px）折算为额外膨胀，保留既有调参入口；
  - 检测蒙版为空时回退到匹配区域框，避免漏擦。
- 抹除链路专用化：
  - `LamaMangaInpainter` 拆出 `erase_rgb`：remake 风格 `grow=2` + 纯色纸面填色 + LaMa，再调用移植的 `screentone_restore.py` 做网点回填，减少网点底上的灰补丁/残影；
  - `_run_inpainting` 对替换链路（`ctx.replace_dedicated_erase`）绕过 MTU 通用纯色气泡直填 / 分块策略 / 长图切片，直接走专用整页抹除；
  - `replace_translation.py` 新增 `_prepare_replace_erase_mask`，主流程改用它生成蒙版。
- 新增 `test/test_replace_erase_mask.py`（9 项：门控、回退、滞后阈值、填洞、墨线吸附、膨胀、连通域门控、LaMa-manga 抹除+网点回填调用、空蒙版早退）。
- 全量测试：`1019 passed, 2 skipped, 11 subtests passed in 77.88s`。
- 真实单页烟测（`0003_left.jpg` → `009.jpg`）：success=True，`source=detector_mask raw=134003px gated=107514px final=170784px`，LaMa-manga `mask=185192px plain=7461px lama=177731px windows=12`，无异常。

## 2026-12-29 追加：跳过 OCR 文本相同的区域（不蒙版、不擦除、不渲染）
用户反馈开启「跳过译文页没改动的区域」后，OCR 识别出相同文本的区域（如 `SEX♡`、`バタン`）仍进入蒙版、抹除和渲染。

原因：
- 原 `filter_unchanged_regions` 只在匹配前按墨线错配比例过滤译文区域，不比较生肉与译文区域的 OCR 文本；
- 两版扫描/缩放/字体差异会使相同文本的墨线错配超过阈值，导致无法跳过。

处理：
- `replace_translation_alignment.py` 新增 `normalize_unchanged_text`（NFKC、去除空白/换行/不可见格式字符、`[BR]`）和 `filter_unchanged_text_matches`：匹配后按 `(raw_region.text, translated_region.text)` 归一化比较，非空且完全相同则剔除该匹配对；OCR 文本为空不跳过。
- `replace_translation.py` 在 `match_regions` 后、创建 `matched_regions` / `inpaint_regions` 前执行文本过滤，并记录 `[Unchanged] Skipped ... text-identical matched pair(s)`；被跳过的生肉区域不进入 `inpaint_regions`，因此不生成替换蒙版、不抹除、不进入渲染列表。直接粘贴模式同步从翻译图蒙版中清除这些文本相同区域，保留生肉像素。
- 新增 3 项测试，`test/test_replace_translation_alignment.py` 14 passed；全量测试 `1022 passed, 2 skipped, 11 subtests passed`。
- 真实单页烟测（`0003_left.jpg` → `009.jpg`）：日志出现 `[Unchanged] Skipped 1 text-identical matched pair(s) ... R11="SEX♡"`，`10 -> 9 region pairs`，`Final regions: 9 for rendering, 9 for inpainting`，success=True。
