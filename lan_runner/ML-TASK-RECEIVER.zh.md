# ML 任务接收器

目标机只运行一个接收进程。控制端通过原 SSH 隧道发布已签名的任务清单，
提交与清单匹配的 ZIP，轮询并取回聚合结果。新增实验时更新清单，不换接收器。

## 一次性切换

将 `ml_task_receiver.py` 放到目标机现有 E1 安装目录，与 `lan_ml_api.py`、
`manifest.json` 和 `runtime` 同级。沿用原启动器中已核对的 Python、token
和本地 train.csv 路径。确认旧作业结束，关闭旧接收进程，把启动行改为：

~~~powershell
& $python -I -B (Join-Path $PSScriptRoot 'ml_task_receiver.py') serve --token-file $tokenFile --train-csv $train --state-dir (Join-Path $PSScriptRoot 'ml-task-state')
~~~

启动后应显示 `ML task receiver ready`。目标机需要 OpenSSH 的 `ssh-keygen`
以校验清单签名。接收器只监听回环 8765。保持原 SSH 防火墙、主机指纹和
固定转发策略。每次开机只需启动此进程，多个 ML 作业可以依次提交。

## 控制端

按双端操作手册核验专用 SSH 主机密钥，建立原有的 SSH 转发。下列命令在
集成 worktree 下执行。变量 `$tokenFile` 和 `$key` 指向控制端现有 token
和专用 SSH 私钥文件。私钥留在控制端。首次发布清单或增加实验时执行
`push-manifest`。

~~~powershell
$receiver = 'lan_runner/ml_task_receiver.py'
$bundle = 'D:/Desktop/FITE3010/deliverables/lan-f0-length/FITE3010-LAN-F0-LENGTH.zip'
$task = 'E1_F0_LENGTH_CONTROL'
$id = [guid]::NewGuid().ToString('N')
$digest = (Get-FileHash -LiteralPath $bundle -Algorithm SHA256).Hash.ToLowerInvariant()
python -I -B $receiver health --token-file $tokenFile
python -I -B $receiver push-manifest --manifest lan_runner/ml_tasks.json --signing-key $key --token-file $tokenFile
python -I -B $receiver submit --task $task --bundle $bundle --request-id $id --token-file $tokenFile
python -I -B $receiver collect --task $task --bundle-sha256 $digest --request-id $id --token-file $tokenFile --output "data/processed/ml_v1/target_f0_length_control_$id.json"
~~~

接收器校验清单签名、版本和目标身份，再核对 ZIP 的 SHA-256 与大小。每个
签名任务声明一个根目录 Python 入口，使用 `--train-csv`、`--output` 两个
参数。报告须含目标机核验字段、`task`、`runner_sha256`、`elapsed_seconds`
和 `development_metrics`。现有接收器沿用这两个协议名 `scope: development`
和 `development_metrics`。第 7 版清单另登记一次 M4 冻结留出评估，其回执用
`evaluation_scope: locked_final_holdout` 标明评估口径。接收器按签名授权执行
包内 Python，输出只包含约定的聚合字段。

新增或删除任务时编辑 `ml_tasks.json`，将 `revision` 加一，由控制端重新
签名并通过隧道发布。清单和作业回执保存在目标机状态目录。同一请求 ID
不会重复执行，回执丢失时沿用原 ID 查询。
