# 湖岸多时相软对齐算子

用于比较同一段湖岸在不同时期采得的样带。采样位置不必等距，观测可缺少部分波段或部分样点。对齐会在允许的物理距离内综合反射、偏振、纹理等连续特征，同时给出路径占用概率与供学习器使用的梯度。包含 NumPy CPU 实现、一个合成湖岸观测生成器和离线核对入口。

## 开始使用

在 Python 3.11 和 `requirements.txt` 所列版本就绪后，从目录根运行：

```sh
python -m lakewarp sample ./example
python -m lakewarp align ./example/pair.json ./example/aligned.npz
python -m lakewarp inspect ./example/aligned.npz --cell 0 0 --replay
python -m lakewarp evaluate ./example/aligned.npz ./example/reference.json
python -m lakewarp project ./example/aligned.npz ./example/signal.json ./example/projected.json --boundary 0
python -m lakewarp batch ./example/batch.json ./example/batch-out --workers 2
python -m lakewarp train ./example/training.json ./example/fitted.json
python -m lakewarp train ./example/training.json ./example/fitted.json --resume ./example/fitted.json
python -m lakewarp review ./example/review.json ./example/review-out --budget 67108864
```

`python -m lakewarp --help` 列出其他入口。各子命令都有帮助。 `audit` 用于区分几何廊道、缺少共同可用波段与路径中断，加入 `--direction` 可核查特征梯度。 `crossing` 接受区间列表，每项含 `label, start_row, stop_row, low, high`，行号为从零起算的半开区间，距离为闭区间。报告为路径至少一次穿过范围的概率。 `sensitivity` 对固定网格和缺测掩码的连续参数做方向差分。

## 成对复核

`review` 用于判断一套新标定是否适用于更多冻水交界。输入含 `anchor` 前期样带、`observations`（每项有 `scan` 与可选 `shift`）、`membership`（样带编号到站点）、`references`（各后期观测的独立人工锚点）、`recipes`（两套标定规则：`label`、`min_samples`、`floor`、可选 `priors`）与 `sampling`（`heldout` 逐轮给出的留出站点，或 `rounds`、`holdout`、`seed` 派生）。每轮按站点留出：整站的全部航次与样带都进入独立核对，其余整站才参与该轮标定；同一站的重复走测参与标定统计，但支持计数按去重站点计。两套规则在同一轮使用同一训练集合与同一批独立观测。

状态写入 `review-state.json`，只有全部任务到齐才写 `review-result.json`。预算按每个任务的工作数组估算分批执行；续算时协议指纹（含预先确定的抽样）必须一致，一套规则已完成而另一套未完成的轮次只报告进度，不进入成对统计。报告按样带保留共有锚点的变化、另一侧未交付的锚点比例，以及 `overall` 与 `comparable` 两套差异区间和两者之间的 `noncomparable_effect`。`evidence` 逐样带列出进入训练与进入独立核对的轮次。有一套规则无法建立标定或某侧不可达时，该项记录为 `no-calibration` 或 `unreachable`，另一侧结果照常保留。推导出的区间是站点层面的自助抽样，站点很少时只是描述，不是推断保证。

## 数据与数值口径

一份样带含 `station`、唯一波段名称数组 `channels`、按米递增的 `metres`，以及行对样点、列对波段的 `features`。缺测写 `null`，也可提供同形布尔数组 `valid`。连续量为有限数。适用波段的中心、尺度和非负权重可通过 `lakewarp.calibration.fit` 由另一批样带估计；传入 `stations` 时可按站点去重支持计数。比较同一对观测使用同一份标定。零权波段和未达到最小共同权重的格点均不提供特征证据。

允许匹配的右侧范围由前一期位置、输入平移量与半径决定。每个允许格的发射代价包含共同有效波段上按权重归一的伪 Huber 残差，以及缺测与位置代价。路径从左上角到右下角，前进允许同行、同列或对角，前两种步子各有代价。没有完整可行路径时返回 `unreachable` 和原因，无概率或梯度，命令行返回 2。正常结果给出整个路径族的自由能，定义为 `-temperature * log(sum(exp(-path_cost / temperature)))`，可小于零。开启 `viterbi` 可另外取得最小代价路径。同一个样点可参与多个配对，因此路径占用概率的行和可以大于一。投影及人工定位评价按各行总量归一，投影还会单独检查目标值的有效质量，支持不足的行列为空。

`gradient` 返回自由能对两侧原特征坐标的梯度。掩码和允许候选集合在求导时固定。标定尺度参与链式求导，失效波段的梯度为零。 `Transport.adjoint` 的作用域为固定路径概率时由投影输出回传给后期信号，它不回传路径概率随特征变化的导数。模板拟合对可达样本的自由能按样本权重与长度合并，在固定坐标和原缺测掩码下优化特征值。

## 内存及制品

默认优先用完整前向表，预算不足时保存若干压缩行并按块从后向前重算。只求能量可用滚动行。预算估算覆盖主要 NumPy 工作数组、检查点与结果，输入已持有内存、Python 运行时和制品写入不计入预算。批处理还为前序波次返回的结果预留空间。所有批制品写好后才更新 `batch-result.json`，旧结果文件可继续通过原清单核查。

对齐制品固定原观测、标定、参数、压缩坐标和输出数组，清单指纹用于完整性检查。 `inspect --replay` 重新运行核对内容。由于不同机器的浮点向量计算可能有细小差异，数值数组按固定容差复核，整数坐标与路径精确比较。内容指纹验证不替代可信来源认证。续拟合记录同一训练合同及各轮步长、损失与模板指纹，输入或规程不同须另开拟合。

```sh
python -m unittest discover -s tests -v
python -m compileall -q lakewarp
python -m lakewarp.acceptance
```
