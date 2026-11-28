# Hayai OCR v2.7 在 AMD ROCm 下关闭 CUDA Graph 的说明

- 涉及文件：`manga_translator/ocr/model_hayai_v27.py`
- 相关模型：`models/ocr/hayai-ocr-v2.7-supernova/modeling_hayai.py`
- 适用环境：AMD ROCm 版 PyTorch（本文实测 torch 2.9.1+rocm7.2.1 / RX 7900 XTX）
- 日期：2026-11-26

---

## 一、问题现象

翻译流程在文字检测（detection）阶段报错并中断，完整堆栈的关键一行：

```
File ".../manga_translator/detection/default.py", line 19, in det_batch_forward_default
    batch = torch.from_numpy(batch).to(device)
torch.AcceleratorError: HIP error: operation not permitted when stream is capturing
```

错误意思是：某个 GPU stream 正处于 CUDA Graph 捕获（capture）状态，此时其它线程往同一设备做 `.to(device)` 这类不被允许的操作，HIP 运行时直接拒绝。

## 二、根因分析

1. **谁在捕获**：全局搜索确认，整个项目里只有 Hayai OCR v2.7 的模型代码用了 CUDA Graph——
   `models/ocr/hayai-ocr-v2.7-supernova/modeling_hayai.py` 第 2961–2975 行的 `_capture()`：

   ```python
   with torch.cuda.graph(g, stream=s, capture_error_mode="thread_local"):
       self.decode_step(st)
   ```

   这是 v2.7 自回归解码的性能优化：把逐 token 的 `decode_step` 录成一张图，之后用 `replay()` 一次回放。

2. **为什么在 AMD 上出事**：ROCm/HIP 对 stream capture（尤其是 `capture_error_mode="thread_local"`）支持不完整。OCR 在后台线程捕获图的同时，并发页面流水线里另一张图的 detection 线程执行 `torch.from_numpy(batch).to(device)`，就撞上了 capture 状态，抛出上述 HIP 错误。

3. **为什么之前没暴露**：Hayai v2.7 的注册此前被一键更新的强制同步冲掉、模型从未真正加载；恢复接入后才第一次走到这条代码路径。

4. **现有回退机制为何不够**：模型本来有一个兜底——`_get_state()` 里若 `_capture()` 抛异常，会置 `_graph_failed=True` 并回退 eager。但 ROCm 的这次失败不是干净的 Python 异常，而是 HIP 错误打到了别的线程（detection）上，整个流程已经崩了，来不及走回退。所以必须**主动不开启** capture，而不是等它失败。

5. **开关已存在**：模型早有环境变量 `HAYAI_OCR_CUDA_GRAPH`（默认 `True`），只是没有按平台区分。

## 三、修复内容

改动集中在 `manga_translator/ocr/model_hayai_v27.py`：

1. 新增 `_is_rocm()`，通过 `torch.version.hip` 是否有值判断是不是 ROCm 版 PyTorch：

   ```python
   def _is_rocm() -> bool:
       try:
           return bool(getattr(torch.version, "hip", None))
       except Exception:
           return False
   ```

2. `use_cuda_graph` 的默认值改为按平台决定——**ROCm 关闭，NVIDIA 保持开启**：

   ```python
   self.use_cuda_graph = _env_bool(
       "HAYAI_OCR_CUDA_GRAPH", default=not _is_rocm()
   )
   ```

   显式设置过 `HAYAI_OCR_CUDA_GRAPH` 时仍以用户设置为准；没设置才用平台默认值。

3. `_load()` 开头打印一行日志，便于确认开关状态，例如：

   ```
   [Hayai v2.7] CUDA Graph=off (平台默认, ROCm=True)
   ```

   显式设置时显示 `(环境变量)`。

**参数传递链**（已逐层核对，确认开关真正生效）：

`use_cuda_graph` → `ocr(use_cuda_graph=...)` → `run(use_graph=...)` → `_get_state(..., use_graph)` → `if use_graph: self._capture(st)`

设为 `False` 后完全跳过 `_capture()`，`st.graph` 保持 `None`，解码循环走 `self.decode_step(...)` 的普通逐步执行路径。

## 四、影响评估：会不会有功能不可用？

**不会。这是纯性能开关，任何功能都不受影响。**

| 方面 | 结论 |
| --- | --- |
| 识别结果 / 精度 | 不变。权重、输入、计算逻辑完全一致 |
| 识别功能（文字框、坐标、置信度、颜色） | 全部照常，没有哪项被禁用 |
| 显存 | 略降（不再为 graph 预分配静态 buffer） |
| 速度 | 少了 graph 回放那点加速；但 ROCm 下 graph 本就报错不可用 |

具体到容易让人担心的两点：

- **两种解码路径是同一套计算**：`modeling_hayai.py` 第 3130–3133 行，有图时 `st.graph.replay()`，无图时 `self.decode_step(st, ...)`——graph 只是把 `decode_step` 录下来回放，两者跑的是同一个函数。视觉编码、projector、prefill（3086–3116 行）无论开关都走同样代码。
- **`bucket` 从 16 变 1 也不改变输出**：`gather_patches()` 里 `bucket` 只把 patch 序列长度向上对齐（第 1964 行 `L = max(1, -(-L // bucket) * bucket)`）。graph 模式对齐到 16 的倍数是为了固定张量形状便于复用；关闭后按真实长度。被 padding 的部分由 `need_mask` / `vis_valid` 遮掉，不参与有效计算。

一句话：对 AMD 而言这不是"损失速度"，而是**从"崩溃不可用"变成"能用"**——那份加速在 ROCm 上原本就拿不到。

## 五、验证情况

- 项目真实环境（`manga-env`）语法检查通过；
- 实例化 `ModelHayaiOCR27()` 确认 `use_cuda_graph=False`，日志文案正确；
- 环境变量覆盖逻辑验证：`HAYAI_OCR_CUDA_GRAPH=1` → 开、`=0` → 关、未设置 → ROCm 下关；
- 全局确认除 v2.7 模型外无其它 CUDA Graph 用法，排除其它捕获来源。

## 六、生效方式与回退

- **生效**：需重启桌面端程序（`Win-Start.bat`）让模型重新加载。重启后加载日志里应能看到 `CUDA Graph=off`。
- **如果重启后仍报同样的错**：说明 stream capture 另有来源，需进一步排查，把新日志连同本说明一起反馈。
- **想强制开启**（例如日后 ROCm 支持完善）：设置环境变量 `HAYAI_OCR_CUDA_GRAPH=1` 后重启；NVIDIA 环境无需设置，默认就是开启。
- **持久化改动**：`model_hayai_v27.py` 目前是工作区未跟踪文件。一键更新已改为 `merge` 方式，不会再删除它；另有 git tag `local/v27-keeper` 与 hook 兜底。
