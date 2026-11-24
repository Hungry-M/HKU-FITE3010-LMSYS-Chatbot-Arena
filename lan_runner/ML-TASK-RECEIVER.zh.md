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

在集成工作树下运行 `lan_runner/controller.py`。它用专用账户连接
`192.168.5.6:22222`，绑定既有来源地址 `192.168.5.171`，并在命令结束后
关闭本次启动的 SSH 隧道。已有隧道占用本机 `127.0.0.1:8765` 时，可继续用
下方原有命令。

~~~powershell
$controller = 'lan_runner/controller.py'
$bundle = 'D:/Desktop/FITE3010/deliverables/lan-f0-length/FITE3010-LAN-F0-LENGTH.zip'
python -I -B $controller check
python -I -B $controller health
# 首次发布清单或增加实验时执行
python -I -B $controller publish
python -I -B $controller run --task E1_F0_LENGTH_CONTROL --bundle $bundle --output 'data/processed/ml_v1/target_f0_length_control.json'
~~~

默认从 `%TEMP%\FITE3010-lan-e1-controller` 读取 `controller_ed25519`、
`target_192.168.5.6_22222_known_hosts` 和 `api.token`。若文件已移到其他目录，
将 `--identity-file`、`--known-hosts` 或 `--token-file` 放在子命令之前。
使用下方原有流程核验专用 SSH 主机公钥。

`run` 和 `submit` 都在提交前打印请求 ID。连接中断后，凭该 ID 恢复收取结果。

~~~powershell
python -I -B $controller collect --task E1_F0_LENGTH_CONTROL --bundle $bundle --request-id '<原请求 ID>' --output 'data/processed/ml_v1/target_f0_length_control.json'
~~~

`check` 只检查上述地址之间的 TCP 连通性。HKUVPN 在线时，局域网连接取决于
Cisco 配置允许的本地 LAN 访问。

### HKUVPN 在线时继续运行目标机作业

若 HKUVPN 阻止访问局域网，可在提交和收取时分别短暂断开 VPN。目标机接收作业后
独立计算，本机可以重连 VPN。首次发布清单或增加实验时，在提交前先运行上面的
`publish` 命令。

~~~powershell
# 断开 HKUVPN 后提交，收到回执后可立即重连
$id = [guid]::NewGuid().ToString('N')
python -I -B $controller submit --task E1_F0_LENGTH_CONTROL --bundle $bundle --request-id $id

# 稍后再次断开 HKUVPN，使用相同的请求 ID 收取结果
python -I -B $controller collect --no-wait --task E1_F0_LENGTH_CONTROL --bundle $bundle --request-id $id --output "data/processed/ml_v1/target_f0_length_control_$id.json"
~~~

`submit` 返回包含 `job_id` 和 `bundle_sha256` 的接单回执。记下这两个值。
`collect --no-wait` 看到作业已成功时保存结果，仍在计算时返回 `running` 并关闭
隧道。稍后使用同一个请求 ID 重试。任务包移走后，可以用
`--bundle-sha256` 加回执里的摘要代替 `--bundle`。

### 手动开隧道与分步调用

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
