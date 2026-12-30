# TODO — 新 fork 完善替换翻译

- [x] 1. 记录分支与基线（fork @ 6c6a808），确认不提交用户 `config/config-example.json` 改动
- [x] 2. 新增 `manga_translator/utils/replace_translation_alignment.py`
  - [x] 2.1 AKAZE + FLANN/LSH + RANSAC 单应 + ECC 精修（移植参考实现的核心逻辑）
  - [x] 2.2 单应可靠性检查与失败返回 None
  - [x] 2.3 `TextBlock` 区域按单应变换（含字号局部缩放、缓存字段清理）
  - [x] 2.4 译文图/蒙版按单应 warp（供直接粘贴模式使用）
  - [x] 2.5 未改动块过滤（墨线 + 距离变换，参考 `filter_unchanged_blocks`）
- [x] 3. 接入 `manga_translator/utils/replace_translation.py`
  - [x] 3.1 匹配前计算对齐；失败回退 `scale_regions_to_target`
  - [x] 3.2 未改动过滤开关接入（过滤后的翻译区域不参与匹配/擦除）
  - [x] 3.3 直接粘贴模式使用对齐后的译文图与蒙版；无对齐时保持原 resize 行为
  - [x] 3.4 日志写明对齐来源、内点率、过滤数量
- [x] 4. 配置与界面
  - [x] 4.1 `manga_translator/config.py` 的 `RenderConfig` 新增开关与文档字符串
  - [x] 4.2 `desktop_qt_ui/core/config_models.py` 同步字段
  - [x] 4.3 `desktop_qt_ui/ui/main_page/settings_tab_layout.json` 替换翻译区加入两项
  - [x] 4.4 各 locale 补 `label_*` / `desc_*`（全部现有 locale）
  - [x] 4.5 `desktop_qt_ui/app_logic.py` 标签映射、server 隐藏键同步
- [x] 5. 测试
  - [x] 5.1 新增 `test/test_replace_translation_alignment.py`（纯 OpenCV 合成图 + 假 translator 流程）
  - [x] 5.2 运行新测试与相关回归（见 DONE.md）
- [x] 6. 文档与收尾
  - [x] 6.1 更新 `doc/USAGE.md` / `doc/SETTINGS.md` 中替换翻译说明
  - [x] 6.2 核对 git diff，确认不改其他模式默认行为
  - [x] 6.3 在 DONE.md 写完成证据、测试命令与未验证项

## 2026-12-29 追加：自定义译文目录 + 按文件顺序匹配
- [x] 7. 自定义译文目录
  - [x] 7.1 `RenderConfig` / `RenderSettings` 新增 `replace_translated_images_dir`
  - [x] 7.2 `find_translated_image` 支持传入目录；空值保持原默认目录
  - [x] 7.3 设置界面加「选择文件夹」按钮，支持手输或浏览
  - [x] 7.4 locale、app_logic、server 隐藏键同步
- [x] 8. 按文件顺序匹配
  - [x] 8.1 参照 manga-remake `img_match_name` 实现自然文件名排序 + 一一配对 + 多余跳过
  - [x] 8.2 新增 `replace_translation_match_by_order` 开关，默认关闭
  - [x] 8.3 批处理循环前预生成顺序映射，循环内按映射取译文
  - [x] 8.4 设置界面、locale、app_logic、server 隐藏键同步
- [x] 9. 测试与文档
  - [x] 9.1 自定义目录优先/默认回退测试
  - [x] 9.2 自然顺序配对与数量不等跳过测试
  - [x] 9.3 假 translator 流程接入自定义目录 + 顺序匹配
  - [x] 9.4 更新 USAGE/SETTINGS 与三份进度文档

## 2026-12-29 追加：manga-remake 的 LaMa-manga 擦原文
- [x] 10. 模型与入口
  - [x] 10.1 移植 remake `textdet/inpaint_lama.py` 为 `inpainting/lama_manga_model.py`
  - [x] 10.2 新增 `LamaMangaInpainter` 并注册 `Inpainter.lama_manga`
  - [x] 10.3 `render.replace_use_lama_manga` 开关，默认关闭；开启时替换翻译擦原文固定用该模型
  - [x] 10.4 调用后恢复原修复模型，避免影响其他模式
- [x] 11. 界面与文档
  - [x] 11.1 替换翻译设置项、inpainter 选项、locale、app_logic、server 隐藏键同步
  - [x] 11.2 `doc/SETTINGS.md`、`doc/USAGE.md` 补充 LaMa-manga 说明
- [x] 12. 验证
  - [x] 12.1 假 translator 断言开启后实际使用 `Inpainter.lama_manga` 且恢复原值
  - [x] 12.2 用本地 `lama-manga.safetensors` 做一次真实模型推理冒烟
  - [x] 12.3 全量回归（见 DONE.md）

## 2026-12-29 追加：修复 fork 分支误报更新
- [x] 13. 原因定位
  - [x] 13.1 确认 UI 的 `_update_branch` 固定为 `main`
  - [x] 13.2 确认本仓库 origin 的 fetch refspec 很窄，`origin/main` 停留在 a619ca6
  - [x] 13.3 确认更新工具会强制 checkout 目标分支
- [x] 14. 修复
  - [x] 14.1 非 main/beta 分支禁用更新检查/入口；main/beta 跟随当前分支；detached 回落 main
  - [x] 14.2 `fetch_origin` 强制刷新 `refs/remotes/origin/<branch>`
  - [x] 14.3 关于页禁用更新按钮/分支下拉并显示提示
  - [x] 14.4 locale 同步
- [x] 15. 测试
  - [x] 15.1 fork 分支禁用、beta 跟随、detached 回落测试
  - [x] 15.2 fetch refspec 测试
  - [x] 15.3 全量回归（见 DONE.md）

## 2026-12-29 追加：修复旧配置 `lama_large_512px` 校验失败
- [x] 16. 修复
  - [x] 16.1 后端 `InpainterConfig` 增加旧值迁移：`lama_large_512px` / `lama_large_512` → `lama_large`
  - [x] 16.2 桌面 `InpainterSettings` 同步迁移
  - [x] 16.3 本地 `config/config.json` 去掉 `_512px`（示例已与上游一致为 `lama_large`）
  - [x] 16.4 增加迁移测试并更新文档
  - [x] 16.5 全量回归通过（见 DONE.md）

## 2026-12-29 追加：替换翻译译文图片目录选择移到翻译任务面板
- [x] 17. 调整译文图片目录入口
  - [x] 17.1 翻译任务面板新增译文图片目录输入框、浏览和打开按钮，仅替换翻译模式可见
  - [x] 17.2 与 `render.replace_translated_images_dir` 配置双向同步并自动保存
  - [x] 17.3 移除设置页重复入口，更新文档与多语言刷新
  - [x] 17.4 新增任务面板测试并完成全量回归

## 2026-12-29 追加：修复替换翻译 `Translation result is empty`
- [x] 18. 根因与修复
  - [x] 18.1 确认生肉与译文文件名不同且配置未开启顺序匹配，导致 24 张全部跳过
  - [x] 18.2 任务面板新增「按文件顺序匹配」复选框并移除设置页重复入口
  - [x] 18.3 找不到译文/顺序配对失败时写入明确的 `translation_error`
  - [x] 18.4 本地配置开启顺序匹配并核对 24 张一一配对
  - [x] 18.5 补充测试、更新文档并全量回归通过（见 DONE.md）

## 2026-12-29 追加：替换翻译专用蒙版与抹除逻辑
- [x] 19. 参考 Koharu / remake 重建替换链路蒙版与抹除
  - [x] 19.1 新增 `replace_erase.py`：检测器像素蒙版 + 匹配区域门控 + remake 式清理与膨胀
  - [x] 19.2 移植 remake `screentone_restore.py` 到 MTU utils
  - [x] 19.3 `LamaMangaInpainter.erase_rgb` 串联 grow=2 / plain fill / LaMa / 网点回填
  - [x] 19.4 `_run_inpainting` 替换链路绕过 MTU 纯色直填、分块与切片，直接整页专用抹除
  - [x] 19.5 新增 9 项测试并完成全量回归（1019 passed, 2 skipped）
  - [x] 19.6 真实单页替换烟测通过

## 2026-12-29 追加：OCR 文本相同区域跳过蒙版与后续处理
- [x] 20. 修复「跳过未改动区域」不识别相同 OCR 文本
  - [x] 20.1 新增 OCR 文本归一化与匹配对文本过滤 helper
  - [x] 20.2 匹配后剔除文本相同配对，不进入 `inpaint_regions`、蒙版、擦除与渲染
  - [x] 20.3 直接粘贴模式同步清除文本相同区域的翻译图蒙版
  - [x] 20.4 新增单元与流程测试，更新文档并完成全量回归（1022 passed, 2 skipped）
  - [x] 20.5 真实单页烟测确认 `SEX♡` 被跳过
