# FITE3010 目标机 F0 单变量试验

在已核验的 i9-13980HX＋RTX 4060 Laptop＋Windows 11 目标机运行。使用已部署的 E1 Python 环境和相同的本地训练 CSV。核对 ZIP 的 SHA-256 后解压到新目录。在该目录用普通用户 PowerShell 运行：

~~~powershell
$python = '<已验证的目标机 Python.exe 绝对路径>'
$train = '<已验证的目标机 train.csv 绝对路径>'
$machineId = '9e26916a1df4b1d7f05df00de603507f52dfbe84cf6a09e9c2c7ab42dccd5bbc'
& $python -I -B .\run_lgbm_f0_sweep.py --train-csv $train --expected-machine-id $machineId --output .\f0_lgbm_sweep.json
~~~

脚本先核验机器身份、依赖、代码包和数据 SHA-256。它按 ML v1 划分取开发 F0，复现 80 特征 E1，再按顺序独立测试叶数 15、最小叶样本 100 和 L2 为 5。E1 复现容差为 0.00001。每个变体记录对 E1 的 Log Loss 差值，正值表示改善，0.005 是投入确认的门槛。

可由目标机已有的 Codex 或 DSH 运行这条命令。只回传 `f0_lgbm_sweep.json`。发生错误时回传脚本错误代号。执行不需要 API token 或打开网络端口，最终留出集保持封存。
