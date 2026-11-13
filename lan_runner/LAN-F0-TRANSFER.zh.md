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

1. 用户在目标机关闭占用回环 8765 的旧 E1 API 进程，并手动运行启动器。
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
   进程只接受一个作业，后续运行需要用户重新启动进程。当前任务固定为
   F0 LightGBM 单变量对照，使用开发集。
