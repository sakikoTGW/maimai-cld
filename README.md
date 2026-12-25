# maimai CLD · 舞萌谱面难度预测与配置负荷分解

**Configuration-Load Decomposition** 从一份 `maidata.txt` 预测舞萌谱面定数，并把预测值分解为时间、音符、空间和七组配置的修正量。推理在本地 CPU 上运行，无需显卡、音频或玩家成绩。

本仓库发布《节奏游戏谱面难度的配置负荷分解理论与方法》中的完整可加模型 **TNSC**。三个外折各含 18 个时间网络和一个分组岭回归模型。所有权重随仓库分发，合计约 2.5 MiB。

## 快速运行

在 Python 3.10 或更高版本的独立环境中执行以下命令。已在 Python 3.13 上测试。

```bash
git clone https://github.com/sakikoTGW/maimai-cld.git
cd maimai-cld
python -m pip install -r requirements.txt
python -m cld fetch-parser
python -m unittest discover -s tests -v
```

首次使用 `fetch-parser` 下载并校验 [Asowerp/maimai-difficulty-predictor 的 simai.py](https://github.com/Asowerp/maimai-difficulty-predictor/blob/e36444f0451b6dfb15e4995e371a7b8c1a96bac9/src/charter/simai.py)。解析器固定在上述提交，保存在 `vendor/simai.py`。如已有同版本文件，可直接在预测时用 `--parser` 指定路径。解析器和谱面均不随本仓库分发。

把下面的路径替换为你本地的谱面。难度槽 4、5、6 分别对应 EXPERT、MASTER、Re:MASTER。

```bash
python -m cld predict "./maidata.txt" --slot 5
python -m cld predict "./maidata.txt" --slot 4 --json
```

默认读取 `&wholebpm`，初始速度也可通过 `--bpm 175` 指定。谱内变速按原谱执行。运行 `predict` 不会上传谱面或发送网络请求。

## Python 接口

```python
from cld import predict_file

result = predict_file("maidata.txt", slot=5, parser_path="vendor/simai.py")
print(result["rating"])
for key, value in result["terms"].items():
    print(f"{key:>16} {value:+.6f}")
```

`rating` 是未舍入的连续定数。默认对三个外折模型的输出取平均，适合估计新谱。复核原研究时，请通过 `--fold 0`、`--fold 1` 或 `--fold 2` 选取该谱所属的留出折。原实验的折外分数与三折平均服务于不同用途。

已有 45 通道事件矩阵时，可直接调用 `cld.predict(packets, names)`。也可用 `python -m cld packets input.npz --json` 读取含 `packets` 和 `names` 的 NumPy 文件。矩阵每行记录一个起音时刻，列名顺序见 [features.py](cld/features.py)。输入至少需要 6 个不同的起音时刻，谱长须为正。

## 预测值怎样分解

[时间网络](cld/temporal.py)读取起音时刻、节奏和密度。在六种时间窗口上提取摘要，用指数衰减累加瞬时负荷，再汇总峰值和整谱统计。每折取 18 次训练的预测均值并校准。

[特征模块](cld/features.py)生成 167 个时间量、110 个音符与持续占用量、80 个空间量，以及七组配置各 15 个摘要。配置摘要按训练折的分位数展开为 315 列，减去 17 个基础时间量的线性投影。[回归模块](cld/model.py)使用各外折已保存的投影、尺度和系数。

| 输出项 | 含义 |
| --- | --- |
| `time` | 截距、校准后的时间网络预测与时间统计修正之和 |
| `notes`、`space` | 音符与持续占用、空间与轨迹形状的修正 |
| `trill` | 交互，两键交替至少 4 音，相邻间隔不超过 0.25 秒 |
| `staircase` | 楼梯，沿圆周同向每次固定移动 1 或 2 键，至少 4 音，相邻间隔不超过 0.30 秒 |
| `jack` | 纵连，同键至少连续 3 音，相邻间隔不超过 0.25 秒 |
| `slide_tap` | SLIDE 与 TAP 或 TOUCH 同时开始，包含满足条件的双押和多押 |
| `double_slide` | 在一个起音时刻，至少两条轨迹正处于滑动阶段 |
| `loop_slide` | SLIDE 含 p、q、pp 或 qq 轨迹编码 |
| `far_jump` | 大位移，相邻时刻外圈落点质心在单位圆上的距离至少为 1 |

`terms` 的十项相加等于 `rating`。每折的 `time_prediction` 单列在 `folds` 里，已参与计算 `time`。每项的正负号表示模型相对固定参照的修正方向。玩家的实际失误概率和体力消耗需要另行观测。

## 模型与评测范围

训练样本包括 891 个歌曲族的 1,216 张谱，文件头定数在 12.0 至 15.0 之间。同族谱面进入同一外折。以下为原实验中每张谱只取留出折预测的结果。

| 指标 | TNSC |
| --- | ---: |
| 平均绝对误差 MAE | 0.22143 |
| 均方根误差 RMSE | 0.27757 |
| 连续预测绝对误差 ≤ 0.5 | 1,134 / 1,216（93.26%） |
| 先舍入到一位小数再判断 ±0.5 | 1,158 / 1,216（95.23%） |

CPU 版按原外折核对了 1,216 张谱。四组统计特征的 561,792 个值与原缓存逐项一致。时间网络使用 NumPy 和 SciPy，校准后的时间预测相较原 GPU 结果平均绝对差约 0.000076，最大绝对差小于 0.00039。

本版保持主实验的时间精度，起音合并到微秒，滑动区间端点保留原精度。论文补充实验中单独新增的拍滑频率和统一端点精度的 TC′ 分支不在本版 TNSC 权重中。拍滑要求 TAP 同时匹配轨迹的启动时刻和起点键位，与表中两个 SLIDE 条件分别计数。

## 模型文件

- `cld/weights/temporal{0,1,2}.npz` 保存时间网络、分折归一化参数和校准系数。
- `cld/weights/readout{0,1,2}.npz` 保存每折回归系数、分位点、时间投影及尺度。
- [SHA256SUMS](SHA256SUMS) 列出六个文件的校验值。测试会校验摘要、模型形状和固定数值，并在解析器已安装时运行一个人工构造的端到端用例。

本仓库提供推理所需的代码与参数。原始曲库、音频、实机录像和玩家数据均不包含在内。
