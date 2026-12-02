# NeuroDynEEG 202609 部署与个体导联场

从解压目录运行示例。推理需要 NumPy 和 ONNX Runtime，CPU 环境可使用 Python 3.7 或 3.12。模型接收头皮 EEG，以及将 19 个电极投影到 90 个源节点的矩阵 `L_pinv`。随包提供的默认矩阵取自训练 checkpoint。

## 用默认矩阵推理

将 `dist/NeuroDynEEG_202609_variable_L.onnx` 与 `dist/NeuroDynEEG_202609_variable_L_L_pinv.npz` 放在同一目录。后者保存键 `L_pinv`，形状为 `(90, 19)`，类型为 `float32`。首次使用默认值时，调用代码会读取文件、与模型中记录的摘要核对，然后复用该矩阵。

```python
import numpy as np
from neurodyn_inference import NeuroDynEEG

model = NeuroDynEEG("dist/NeuroDynEEG_202609_variable_L.onnx")
eeg = np.load("your_eeg.npy", allow_pickle=False)  # 替换为自己的 EEG 窗口文件
params = model.predict(eeg)
print(params["theta"].shape)        # (B, 90)
print(params["delay_scale"].shape)  # (B, 1)
```

输入须按 **256 Hz、每窗 5 秒**准备。单窗形状为 `(19, 1280)`，多窗为 `(B, 19, 1280)`，均按下列顺序排列。

```text
FP1 FP2 FZ F3 F4 F7 F8 CZ C3 C4 PZ P3 P4 T3 T4 T5 T6 O1 O2
```

`T7/T8/P7/P8` 分别对应 `T3/T4/T5/T6`。默认输入单位为 µV。调用代码依次沿时间、沿通道去均值，再按每窗全部 19 × 1280 个值做 z-score。上游若已完成这些步骤，调用 `model.predict(eeg, preprocessed=True)`。返回的字典包含 14 个参数，其中 13 个给出每窗 90 个脑区的值，`delay_scale` 给出每窗 1 个值。

## 从个体导联场生成矩阵

生成器需要被试的**正向导联场**，形状为 `(19, 90)`。第 `j` 列表示第 `j` 个源在约定单位和方向下对 19 个电极的响应。常规 EEG 时间序列本身不足以确定这个矩阵。已有被试正向解时可直接整理其增益矩阵。需计算正向解时，可用电极位置及其与 MRI 的配准、源空间和头部体积导体模型求解。[MNE 的 EEG/MEG 正向解文档](https://mne.tools/stable/generated/mne.make_forward_solution.html)

1. **对齐电极。** 正向矩阵的 19 行与上面的 EEG 通道逐一对应。核对电极名称、参考约定，以及导联场的电位单位和源强单位。
2. **对齐脑区。** 依照随包的 [AAL90 脑区表](validation/config/aal_regions.csv) 的行顺序排列 90 列，用 `atlas_name` 和左右侧标签核对。训练代码从模板正向解按 `match_src_index` 的行顺序取列。个体源网格需要建立自己的 ROI 到源的映射。表中的顶点索引只适用于对应的模板网格。若原正向解每个源有三个方向分量，需要先按所采用的源方向得到每个脑区的一列有符号增益，并保持源方向、符号及单位与训练约定一致。
3. **选择数值尺度。** `--input-scale raw` 适用于与训练函数 `read_matched_source()` 输出同尺度的导联场，生成器会乘以 `1e-3`。若输入已经具有训练函数 `get_lead_field()` 返回的尺度，使用 `--input-scale training`，直接参与求解。其他软件输出的导联场应根据其电位和源强单位先换算。文件扩展名和矩阵形状都不能说明数值尺度。

将整理好的矩阵保存为 `subject_forward.npy`，或保存为键名为 `lead_field` 的 `.npz`。例如，下面的命令接受 `raw` 尺度的文件并生成个体矩阵。

```bash
python generate_l_pinv.py --lead-field subject_forward.npy --input-scale raw --out subject_L_pinv.npz
```

设按训练尺度处理后的正向矩阵为 `L`。生成器沿用训练时的 Tikhonov 正则化算法，以 `float64` 解线性方程 `(L.T @ L + 0.001 * I_90) @ L_pinv = L.T`，然后将解以 `float32` 写入输出文件的 `L_pinv` 键。若已经有满足上述约定的 `(90, 19)` 逆矩阵，可以直接传入数组，或用 `np.savez("subject_L_pinv.npz", L_pinv=matrix.astype(np.float32))` 保存。

## 按被试或按窗口传入矩阵

从上一节得到的 `subject_L_pinv.npz` 可直接用于推理。一个 `(90, 19)` 矩阵会对本次调用的全部窗口生效。下次省略 `l_pinv` 时仍使用 checkpoint 的默认矩阵。

```python
params = model.predict(eeg, l_pinv="subject_L_pinv.npz")

with np.load("subject_L_pinv.npz", allow_pickle=False) as f:
    matrix = f["L_pinv"]
params = model.predict(eeg, l_pinv=matrix)
```

同一批包含不同被试时，按 EEG 窗口的顺序堆叠矩阵。以下例子假定已为 A、B 两名被试生成各自的矩阵和单个 `(19, 1280)` 窗口。

```python
with np.load("A_L_pinv.npz", allow_pickle=False) as a, np.load("B_L_pinv.npz", allow_pickle=False) as b:
    matrices = np.stack([a["L_pinv"], b["L_pinv"]])   # (2, 90, 19)
eeg_a = np.load("A_window.npy", allow_pickle=False)
eeg_b = np.load("B_window.npy", allow_pickle=False)
params = model.predict(np.stack([eeg_a, eeg_b]), l_pinv=matrices)
```

直接调用 ONNX Runtime 时，需要同时提供 `eeg` 和 `L_pinv` 两个 `float32` 输入。EEG 应先完成上述预处理并保留批次维度。共享矩阵用 `matrix[None, :, :]`，形状为 `(1, 90, 19)`，逐窗口矩阵用 `(B, 90, 19)`。默认文件的读取由 Python 调用代码完成。

## 从 checkpoint 重新打包

若已使用随包模型，可直接进入推理。导出脚本已验证的环境为 CY_EEGenv（Python 3.7.12、PyTorch 1.7.1、ONNX 1.9.0、ONNX Runtime 1.12.0）和 Python 3.12.10、PyTorch 2.6.0、ONNX 1.17.0、ONNX Runtime 1.31.0。两套环境均使用 NumPy 和 filelock。PyTorch 1.7.1 使用 pickle 加载 checkpoint，请使用自己训练或来源可信的权重。将 `ROOT` 设为包含训练源码 `RetrainWorkers` 的目录。以下命令从解压目录运行，从 Linux 的只读工程读取，输出到当前可写目录。

```bash
ROOT=/gnosis/level_1/tmp_space/cuiyi/PaperWorks/JansenRitV1
python -B validation/export_neurodyn_onnx.py \
  --root "$ROOT" \
  --ckpt "$ROOT/RetrainWorkers/checkpoints-neurodynEEG/neurodynEEG-2609_best.pth" \
  --out dist/NeuroDynEEG_202609_variable_L.onnx \
  --opset 12 --variable-l-pinv
```

导出器将 checkpoint 中的 `state_dict["L_pinv"]` 直接写入默认 NPZ，加载原权重并验证 ONNX 的 14 项输出。数值一致性比较应给 PyTorch 和 ONNX 相同的预处理 EEG，以及相同的逆矩阵。切换到个体矩阵会改变源分支的投影。个体头模及其下游参数的准确性需用相应被试的数据单独评估。
