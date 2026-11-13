# F0 长度与空答对照

这个对照检验 80 项 E1 成对特征相对基础长度和空答信号的收益。
两组都使用同一 F0、相同的 500 棵树 LightGBM 配置和种子 42。
八列固定为 A/B 解码字符数、A−B 字符差、平均字符数、
`(A−B)/max(A+B, 1)`、A/B 空答标记和 A−B 空答标记差。
解码后仅含空白的回答视为空答，长度仍按解码文本计算。

在 i9-13980HX／RTX 4060 目标机核对交付 ZIP 的 SHA-256，解压到独立目录。
使用此前 F0 单变量试验核验过的 Python 和目标机上的训练文件。
目标机操作者或已有 Agent 可在解压目录运行：

~~~powershell
$python = '<目标机已核验的 Python.exe 绝对路径>'
$train = '<目标机本地 train.csv 的绝对路径>'
& $python -I -B .\run_lgbm_length_control.py --train-csv $train --output .\f0_length_control.json
~~~

脚本核验目标机、依赖和数据指纹后，先在开发 F0 复现 E1，再训练
八特征对照。完成后只交回 `f0_length_control.json`；失败时回传错误代号。
这是独立预设任务，现有单变量试验接收器不接收此 ZIP。
