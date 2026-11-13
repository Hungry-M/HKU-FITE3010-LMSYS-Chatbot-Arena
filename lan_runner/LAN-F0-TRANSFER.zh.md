# FITE3010 F0 局域网接续

目标机 Agent 只负责安装接收脚本和配置启动器。每次运行由用户手动启动
接收进程，再由控制端上传固定 ZIP、提交任务和取回聚合报告。

## 一次性安装

控制端用 Python 运行 `transfer_f0_sweep.py offer-receiver`。它仅向目标机
的私网地址提供接收脚本，成功下载一次或 15 分钟后退出。把控制端输出的
下载地址和 SHA-256 发给目标机操作者。目标机比对 SHA-256 后，将脚本放到
已解压的 E1 包目录，与 `lan_ml_api.py`、`manifest.json` 和 `runtime` 同级。
如果临时下载端口不可达，可以通过现有文件传递渠道交接这一个脚本。

目标机 Agent 准备一个普通用户运行的 PowerShell 启动器，填入已验证的
Python、token 文件、训练 CSV 和本地报告目录的绝对路径。启动器用
`$PSScriptRoot` 定位接收脚本，并生成一个未占用的聚合报告文件名。
安装验证只运行 `transfer_f0_sweep.py --help`，确认路径和参数。

## 每次运行

1. 用户在目标机确认旧作业已结束，关闭占用回环 8765 的旧接收器，并手动运行启动器。
   启动器执行以下命令。路径变量由一次性安装时配置。

~~~powershell
& $python -I -B (Join-Path $PSScriptRoot 'transfer_f0_sweep.py') serve `
  --token-file $tokenFile --train-csv $train --output $aggregateOutput
~~~

2. 控制端按双端手册检查主机公钥并建立同一个 SSH 转发。然后核验服务，
   记录请求 ID，再上传固定任务包。若 POST 回执丢失，沿用同一请求 ID
   执行 `collect`。若确认为不存在，可用同一 ID 重试上传。

~~~powershell
python -I -B $transfer health --token-file $clientToken
$job = [guid]::NewGuid().ToString('N')
Write-Output "request_id=$job"
python -I -B $transfer submit --token-file $clientToken --request-id $job --bundle $bundle
python -I -B $transfer collect --token-file $clientToken --request-id $job --output $report
~~~

3. 控制端核对并保存聚合 JSON，关闭隧道。用户可关闭接收窗口。一个接收
   进程只接受一个作业，后续运行需要用户重新启动进程。默认任务为 F0
   LightGBM 单变量对照。

## 长度与空答对照

先按「一次性安装」更新 `transfer_f0_sweep.py`，复用原有 E1 包目录和
已验证的本地路径。目标机将启动器的接收命令改成以下形式，输出路径须为
未使用的聚合 JSON 文件：

~~~powershell
& $python -I -B (Join-Path $PSScriptRoot 'transfer_f0_sweep.py') serve --task length `
  --token-file $tokenFile --train-csv $train --output $aggregateOutput
~~~

看到 `F0 length receiver ready` 后通知控制端。控制端建立原有受限 SSH
隧道，确认健康回执为 `E1_F0_LENGTH_CONTROL`，且包 SHA-256 与长度对照 ZIP
一致。控制端以同一任务参数执行三步：

~~~powershell
python -I -B $transfer health --task length --token-file $clientToken
$job = [guid]::NewGuid().ToString('N')
Write-Output "request_id=$job"
python -I -B $transfer submit --task length --token-file $clientToken --request-id $job --bundle $bundle
python -I -B $transfer collect --task length --token-file $clientToken --request-id $job --output $report
~~~

此处 `$bundle` 指向 `FITE3010-LAN-F0-LENGTH.zip`。回执包含两组开发
F0 聚合指标。客户端与接收器均校验任务、固定包、目标机、数据指纹、
30,483/15,439 行、80/8 项特征、相同模型参数和 E1 参考分数。
