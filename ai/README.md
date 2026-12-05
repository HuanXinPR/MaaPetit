# AI 工具接入标准

MaaPetit 不内置模型。使用 Codex、Claude Code 等工具的用户，可以用自己的 AI 帮忙完成配置与本地调试。接入命令在软件的「设置 → AI 助手」里，已经填好本机路径。

- `mcp_server.py`：MCP 服务器，通过 stdio 通信，默认只读与配置写入模式仅依赖 Python 标准库，不需要联网。
- `gui_client.py`：纯标准库跨进程本地鉴权控制桥客户端（仅连接 `config/.mcp-control.json` 宣告的 `127.0.0.1` 随机端口，绕过系统代理）。
- `override_builder.py`：任务白名单过滤与已保存配置 `pipeline_override` 展开器（纯标准库）。
- `task_runner.py`：托管单任务/多任务队列执行器、内存热覆盖与 `agent/` 安全热重载。
- `diagnostics.py`：只读日志/错误截图检索、健康检查、离线/实时 PaddleOCR 与帧状态探针（全文本自动脱敏 UID）。
- `game_bridge.py`：可选游戏窗口桥接（`--allow-game-control`，默认关闭）。
- `skills/maapetit-setup/`：首次配置的流程说明，复制到 AI 工具的 skills 目录即可使用。

## 权限

| 模式 | 启动参数 | 工具数 | 可以做什么 |
| --- | --- | --- | --- |
| 只读（默认） | 无 | 10 | 读取任务、选项、配置页、手册、备份列表、脱敏日志、错误截图、健康检查、任务状态与热覆盖 |
| 写入 | `--allow-write` | +11 | 增删改排任务（含虚拟跳转 `__MXU_GOTO__`）、配置页队列循环 `set_page_loop`、原子批量改配置、恢复备份、内存态热覆盖与 `agent/` 安全热重载 |
| 游戏调试控制（可选） | `--allow-game-control` | +15 | 仅限本地 stdio 与《星布谷地》窗口：查找窗口、UID 自动打码截屏、水体/颜色/模板/OCR/全状态诊断、确定性分段镜头移动、白名单按键/点击、以及同步/异步任务、队列与热重启托管 |

任何模式都不联网、不读取账号登录信息、不操作《星布谷地》以外的窗口。`webServerEnabled` 保持默认 `false`。

### 跨进程鉴权控制桥（`config/.mcp-control.json`）

- 当新版 `MaaPetit.exe` 运行时，会在本地独立监听 `127.0.0.1:<随机端口>` 并写出 `config/.mcp-control.json`（仅当前登录用户与 `SYSTEM` 可读、包含 256-bit 随机 Bearer Token、强制校验 `Host` 且拒绝任意 `Origin`，与 `webServerEnabled: false` 相互独立）。
- `gui_client.py` 自动绕过系统代理（`ProxyHandler({})`）直连回环端口，异常消息绝不回显 token。
- 桥可达时，配置写入工具会先备份到 `config/ai-backups/` 再经 `PUT /mcp/v1/config` 热推并同步刷新 UI；`start_task` / `start_task_queue` / `stop_task` / `restart_task` / `reload_runtime` / `get_task_status` 自动无缝路由到运行中的客户端。
- 若客户端运行但控制桥不可达（旧版 exe），仍保持安全拒绝逻辑，提示关闭软件或升级重启。

写入与备份说明：

- 修改 `config/mxu-MaaPetit.json` 时，若 `MaaPetit.exe` 正在运行且控制桥不可达会拒绝写入；控制桥可达时支持热写入（返回 `applied_via: "gui_bridge"`）。`manage_session_overrides` 仅操作内存态，无需关闭客户端。
- 每次落盘或热推前自动备份到 `config/ai-backups/`，保留最近 20 份；可用 `restore_config_backup` 安全恢复（先备份当前配置再原子替换）。
- `apply_task_config_batch` 在深拷贝上校验全部操作，任一失败零写入，全部通过仅生成 1 份备份。

## 工具清单（共 36 个）

### 只读工具（10 个，默认可用）

| 工具 | 用途 |
| --- | --- |
| `get_setup_status` | 返回版本、软件是否运行、能否写入、配置页与开始前确认项 |
| `list_tasks` | 列出面向用户的全部任务及其说明和选项 |
| `get_task_options` | 返回任务的选项、可选值、默认值；提供 `page` 时附带当前值 |
| `read_manual` | 按章节读取用户手册 |
| `list_config_backups` | 按时间倒序列出 `config/ai-backups/` 配置备份 |
| `read_recent_logs` | 读取、过滤、去重并脱敏 UID 的最近日志；`messages` 优先读 `debug/messages/*.log`（支持按 `pid` 过滤），缺失回退 `debug/maafw.log` |
| `list_error_snapshots` | 倒序列出 `debug/on_error` 与 `debug/mcp_captures` 截图及脱敏元信息 |
| `verify_runtime_health` | 检查 Python/`cv2`/`maa` 依赖、8 个核心模板、pipeline JSON、遥测关闭状态与动作声明 |
| `get_task_status` | 非阻塞查询 MCP 托管任务/队列当前状态、耗时、最近 5 条历史与脱敏进度日志 |
| `get_session_overrides` | 查看当前内存态临时 pipeline 热覆盖条目 |

### 写入工具（11 个，需 `--allow-write`）

| 工具 | 用途 |
| --- | --- |
| `set_task_enabled` | 勾选或取消勾选任务（可选 `task_id` 精确定位同名 `__MXU_GOTO__`） |
| `add_task` | 把任务（含虚拟跳转 `__MXU_GOTO__`，支持 `target_step`/`target_task_id`/`max_jumps`/`wait_seconds`）添加到配置页末尾 |
| `remove_task` | 从配置页删除指定任务（可选 `task_id`，自动备份） |
| `reorder_tasks` | 按完整任务名数组重排配置页任务顺序（拒缺项/重复/未知项） |
| `set_task_option` | 修改任务选项（含 `__MXU_GOTO__` 的跳转参数；可选 `task_id`） |
| `set_page_loop` | 设置并持久化配置页队列循环参数 `loopSettings`（`enabled`/`count`/`interval_secs`/`stop_on_error`） |
| `set_game_keys` | 修改全局游戏键位选项（如 `GameKey_Skip`） |
| `apply_task_config_batch` | 原子批量执行 `add`/`remove`/`enable`/`option`/`game_key`/`loop`（仅生成 1 份备份） |
| `restore_config_backup` | 按严格文件名正则校验并恢复备份（先自动备份当前配置再原子替换） |
| `manage_session_overrides` | 管理内存态临时 pipeline 热覆盖（`get`/`set`/`delete`/`clear`，上限 64 条，无需关客户端） |
| `reload_runtime` | 空闲时校验 pipeline JSON、重载 `interface.json` 并清理 `agent/` 纯 Python 模块缓存 |

### 游戏控制工具（15 个，需 `--allow-game-control`，默认关闭）

| 工具 | 用途 |
| --- | --- |
| `find_game_window` | 查找运行中的《星布谷地》窗口状态 |
| `capture_game_screen` | 截取 1280×720 画面（自动遮挡右下角 UID）并保存到 `debug/mcp_captures/` |
| `inspect_water_vision` | 对实时截屏或目录内截图运行海岸/河流分割与鱼影检测 |
| `move_camera` | 确定性等步长分段相对转动前台游戏镜头（`\|dx\|<=1200, \|dy\|<=300`） |
| `game_key_action` | 前台白名单单键按下与自动抬键（`0.03..2.5s`） |
| `game_click` | 前台归一化 1280×720 坐标点击（`0.02..1.5s`，分片复核焦点） |
| `run_task_entry` | 同步执行单个公开任务（`5..300s` 超时保护，委托 `task_runner`） |
| `start_task` | 异步启动单个公开任务（`10..28800s`，默认 `1800s`） |
| `start_task_queue` | 异步顺序执行 1..20 个任务队列（支持 `loop_config`/`loop_count`/`loop_interval_seconds`/`start_from`/`start_from_index` 与虚拟 Goto `__MXU_FLOW_GOTO__`） |
| `stop_task` | 停止当前运行中的任务/队列并等待退出（支持独立 runner 与控制桥热路由） |
| `restart_task` | 一键优雅停旧任务（等旧 `mxu-agent` 退出）、可选重载资源并拉起新 `mxu-agent` 重启；省略 `task`/`items` 自动运行配置页已勾选公开任务（含 `__MXU_GOTO__` 与已启用的 `loopSettings`） |
| `ocr_game_region` | 对实时截屏或目录内截图离线运行 `MaaPetit_Daily_OCR`（过滤右下角 UID 并脱敏） |
| `sample_region_colors` | 采样指定 ROI 的 BGR/HSV 统计、通道比差及暖米白气泡占比 |
| `match_template_region` | 在指定 ROI 匹配 `resource/image/` 下的模板（`TM_CCOEFF_NORMED` + `1-TM_SQDIFF_NORMED`） |
| `detect_game_state` | 单帧快速识别对话气泡、选项胶囊、等待三点、输入弹窗、拾取、跳跃、疾跑与海/河鱼影 |

## MCP Resources（只读）

| URI | MIME 类型 | 内容 |
| --- | --- | --- |
| `maapetit://status` | `application/json` | 等同 `get_setup_status` |
| `maapetit://tasks` | `application/json` | 等同 `list_tasks` |
| `maapetit://manual` | `text/markdown` | `docs/manual.md` 完整用户手册 |

## 交互约定

1. 先调用 `get_setup_status`，不要假设对方的配置。
2. 内容以工具和手册返回的为准，不要凭记忆回答任务细节。
3. 修改配置前先说明要改什么，取得用户同意。
4. 删除已读飞件等不可恢复的设置，必须由用户亲自决定。
5. 游戏内的解锁进度和画面比例只有用户能确认，交给用户核对。
