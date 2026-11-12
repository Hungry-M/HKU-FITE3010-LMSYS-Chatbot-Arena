# FITE3010 局域网执行端

本包只执行一个固定的真实数据任务 E1 F0。HTTP 服务始终监听目标机 `127.0.0.1:8765`；从当前机通过 OpenSSH 本地转发访问。首次启动只做身份和连通检查。训练使用冻结的 `9699bc6680f7c4b4d4fef2d1788e0f743238da8b`、ML v1 F0 与原始 E1 配置。

## 1. 目标机准备与只读启动

1. 用 `Get-FileHash -Algorithm SHA256` 比对 ZIP 与交付校验值。解压到新的普通用户目录，在解压目录打开 PowerShell。不要在同一目录放数据或凭据。API 用普通用户运行，数据在本地已有目录，运行期间保持 CSV 不变。
2. 准备 64 位 Python 3.10–3.12。已有满足版本要求的环境可以直接指定其 `python.exe`。新环境示例使用 Python 3.10：

```powershell
py -3.10 -m venv .venv
$python = (Resolve-Path '.venv\Scripts\python.exe').Path
& $python -m pip install -r requirements-e1.txt
$train = 'D:\填入已有训练数据的本地目录\train.csv'
$secretDir = Join-Path $env:LOCALAPPDATA 'FITE3010-LanRunner'
New-Item -ItemType Directory -Force -Path $secretDir | Out-Null
$tokenFile = Join-Path $secretDir 'api.token'
& $python -I -B .\lan_ml_api.py new-token --output $tokenFile
& $python -I -B .\lan_ml_api.py probe --train-csv $train
```

已有 token 文件时跳过 `new-token`，它不会覆盖文件。保留文件在受访问权限保护的用户目录，通过密码管理器、可信 U 盘等私下把同一 token 文件交给当前机，别将 token、私钥或 CSV 贴进对话。目标机运行本地 `probe` 后，可回传非秘密的 `machine_id`、CPU、GPU、Windows build、Python/依赖版本、提交和数据 SHA-256，作为独立身份依据。

在目标机以普通用户执行以下命令并保留窗口。默认 `training_enabled` 为 `false`。

```powershell
& $python -I -B .\lan_ml_api.py serve --token-file $tokenFile --train-csv $train
```

如训练数据尚未就位，`probe` 与只读 `serve` 可以先省略 `--train-csv`。没有匹配的数据不能启用训练。

## 2. 配置专用 SSH 隧道

以下 SSH、防火墙操作只在目标机由管理员做。若该机已经用 `sshd` 提供其他服务，保留原配置，先让管理员安排独立监听；不要覆盖正在使用的服务。

1. 确认两台机器各有可互达的 **RFC 1918 私有 IPv4**（`10.0.0.0/8`、`172.16.0.0/12`、`192.168.0.0/16`）。只有公网地址或没有可信的 Private 网络时，先停在本地预检。不要把网卡改成 Private 来绕过这一条件。不要在路由器设置端口映射、DMZ 或 UPnP 转发，也不要给 `8765` 开入站规则。
2. 当前机用 `ssh-keygen -t ed25519` 建专用客户端密钥，保留私钥并保护它。只把 `.pub` 交给目标机。目标机使用专用非管理员本地账户，例如 `fite3010tunnel`，将客户端公钥放入该账户的 `.ssh\authorized_keys`。该文件只给账户本人、SYSTEM 和 Administrators 访问；不把该账户加入管理员组。客户端密钥和目标机 SSH **主机密钥**是两对不同的密钥。
3. 目标机如需安装 Windows OpenSSH Server，按微软文档安装组件，先不要启动服务。使用 `ssh-keygen.exe -A` 准备缺失的默认主机密钥（保留已存在的密钥）。将包里的 `sshd_config.template` 填好后用作专用服务的 `%ProgramData%\ssh\sshd_config`。四处占位符必须全部替换，账户写小写，`HostKey` 指向目标机的 ED25519 **主机私钥本地路径**。先备份旧配置，再用 `sshd.exe -t -f <配置路径>` 验证；校验失败时不要启动。`MaxSessions 0` 禁止远程 Shell、登录会话和 SFTP，只留指定的本地转发。
4. 先收紧防火墙，再启动专用 SSH。确认 Windows 防火墙已开启且入站默认阻止，专用服务默认广域规则 `OpenSSH-Server-In-TCP` 如存在则禁用。确保没有其他规则为该程序或端口开放更广的入站。目标机管理员在确认私网 IP 后执行下例，只允许指定客户端来源：

```powershell
$targetLanIp = '<目标机的私网 IPv4>'
$controllerLanIp = '<当前机的私网 IPv4>'
$sshd = (Get-Command sshd.exe -ErrorAction Stop).Source
Get-NetFirewallRule -Name 'OpenSSH-Server-In-TCP' -ErrorAction SilentlyContinue | Disable-NetFirewallRule
New-NetFirewallRule -Name 'FITE3010-LAN-SSH' -DisplayName 'FITE3010 restricted LAN SSH' `
  -Direction Inbound -Action Allow -Profile Private -Protocol TCP -Program $sshd `
  -LocalAddress $targetLanIp -RemoteAddress $controllerLanIp -LocalPort 22222 -EdgeTraversalPolicy Block
& $sshd -t -f (Join-Path $env:ProgramData 'ssh\sshd_config')
if ($LASTEXITCODE -ne 0) { throw 'SSH 配置校验失败' }
Set-Service sshd -StartupType Manual
Start-Service sshd
Get-NetTCPConnection -State Listen -LocalPort 22222,8765 | Select-Object LocalAddress,LocalPort
```

预期 `22222` 只监听目标私网 IPv4，`8765` 只监听 `127.0.0.1`。若发现通配地址、额外公网监听或宽泛入站规则，先停掉本次专用 SSH 并修正。传出目标机 ED25519 **主机公钥** `ssh_host_ed25519_key.pub` 或经可信渠道对照其 SHA256 指纹。主机私钥留在目标机。

## 3. 当前机验证网络和身份

1. 当前机先确认目标 `22222` 可达、目标的直连 `8765` 不可达。将从目标机可信渠道取得并核对过的 SSH 主机公钥固定在专用 `known_hosts`，其记录格式为 `[目标私网IPv4]:22222 ssh-ed25519 公钥正文`。不要自动接受未知或变更的主机密钥。
2. 当前机建立隧道，在该窗口持续运行：

```powershell
$targetLanIp = '<已核对的目标私网 IPv4>'
$sshUser = 'fite3010tunnel'
$key = '<当前机的专用客户端私钥路径>'
$knownHosts = '<当前机的专用 known_hosts 路径>'
ssh.exe -F none -N -T -p 22222 -i $key -o "UserKnownHostsFile=$knownHosts" `
  -o StrictHostKeyChecking=yes -o IdentitiesOnly=yes -o ExitOnForwardFailure=yes `
  -o GlobalKnownHostsFile=none -o HostKeyAlgorithms=ssh-ed25519 -o UpdateHostKeys=no `
  -o ForwardAgent=no -o ServerAliveInterval=30 `
  -L '127.0.0.1:8765:127.0.0.1:8765' "${sshUser}@${targetLanIp}"
```

3. 当前机在另一窗口，用包里的客户端调用 API。客户端只连本机隧道，不使用代理，也没有本地训练子命令。

```powershell
$clientToken = '<当前机私下收到的 token 文件路径>'
python -I -B .\lan_ml_api.py health --token-file $clientToken
```

将 `machine_id` 与目标机本地 `probe` 的回执核对，并检查 `hardware_match`（i9-13980HX、RTX 4060 Laptop GPU、Windows 11）、`dependencies_match`、`dataset_match` 均为 `true`，提交正确，初次 `training_enabled` 为 `false`。目标机核验通过之前，只调用 `/health`。

## 4. 通过后只跑一次 E1 F0

收到当前机对连通与身份的确认后，目标机用 `Ctrl+C` 结束只读 API，再用相同 Python、token 和 CSV 重启。`$machineId` 是已独立核对的 `machine_id`。

```powershell
$machineId = '<已核对的 machine_id>'
& $python -I -B .\lan_ml_api.py serve --token-file $tokenFile --train-csv $train `
  --enable-e1 --expected-machine-id $machineId
```

在当前机重新 `health`，核对同一 `machine_id` 且 `training_enabled=true`，再提交并保留请求 ID。同一服务实例重复使用相同请求 ID只返回已有状态，换 ID 会被拒绝。

```powershell
$machineId = '<已核对的 machine_id>'
$jobId = [guid]::NewGuid().ToString('N')
python -I -B .\lan_ml_api.py submit --token-file $clientToken --expected-machine-id $machineId --request-id $jobId
python -I -B .\lan_ml_api.py status --token-file $clientToken --job-id $jobId
```

状态为 `succeeded` 后保存聚合结果再关服务。预期为 F0、训练 30,483 行、验证 15,439 行、80 个特征，参考 Log Loss `1.035162095949214`，数值复现判据为绝对差 `≤ 0.00001`。返回值含耗时、聚合指标和差值；服务不传出 CSV、逐行预测、模型文件或训练子进程日志，也不计算最终留出分数。若状态为 `failed`，保留错误代号，先排查原因再重启；不要静默更换输入或任务。

本次完成后关闭 SSH 隧道和目标机 API。若专用 SSH 仅为此次运行启用，在目标机停 `sshd`，并禁用 `FITE3010-LAN-SSH` 规则。服务的作业状态只保留到进程退出。

参考：[Windows OpenSSH 安装与防火墙](https://learn.microsoft.com/windows-server/administration/openssh/openssh_install_firstuse) · [Windows OpenSSH 配置](https://learn.microsoft.com/windows-server/administration/openssh/openssh-server-configuration) · [OpenSSH 转发限制](https://man.openbsd.org/sshd_config) · [Windows MaxSessions](https://learn.microsoft.com/troubleshoot/windows-server/system-management-components/troubleshoot-openssh-connection-issues-maxstartups-maxsessions)
