# clovers-agent

Clovers 异步 Agent 核心插件，负责消息准入、会话、路由、模型请求、工具循环、Skill 加载和记忆压缩。当前源码版本 `0.3.11`。

安装与宿主接入见 [仓库首页](../README.md)。本包导出 `PLUGIN`、`AGENT`、`CloversAgent`、`AgentTools`、`Turn`、`Event`、`cast_invoker`。

## 配置

配置模型见 [config.py](clovers_agent/config.py)，通过 `Config.sync_config("clovers_agent")` 接入宿主配置。`api` 没有默认值，使用前必须填写。

### 顶层字段

| 字段                   | 默认值                                     | 含义                                          |
| ---------------------- | ------------------------------------------ | --------------------------------------------- |
| `path`                 | `./data/CloversAgent/`                     | 会话、用量、提示词等数据根目录                |
| `plugins`              | `[]`                                       | Python 工具模块名，如 `clovers_agent_toolkit` |
| `plugin_dirs`          | `["./AgentTools"]`                         | 本地 Python 工具目录                          |
| `skill_dirs`           | `["./AgentSkills", "~/.agents/skills"]`    | Skill 根目录，扫描直接子项，此处展开 `~`      |
| `api`                  | 必填                                       | 默认模型配置                                  |
| `apis`                 | `{}`                                       | 命名模型配置，缺失的用途回退 `api`            |
| `sentence_model`       | `BAAI/bge-small-zh-v1.5`                   | 话题检测使用的句向量模型                      |
| `sentence_model_cache` | `./data/CloversAgent/sentence_model_cache` | 句向量缓存，修改 `path` 不会连带修改它        |
| `max_call_depth`       | `40`                                       | 一条调用链最多请求模型的次数，不是工具总数    |
| `followup_cooldown`    | `180`                                      | 续聊窗口，距上次会话活动不足此秒数时判断续聊  |
| `chime_in_cooldown`    | `3600`                                     | 插话冷却，距上次会话活动超过此秒数时判断插话  |
| `httpx_timeout`        | `180`                                      | 共享 HTTP 客户端默认超时秒数，部分请求会覆盖  |
| `session`              | 见下表                                     | 记忆与短期窗口配置                            |
| `prompts`              | 见下文                                     | 默认提示词                                    |
| `constant`             | 见源码                                     | 标签、内置工具名称、描述与脚本限制等常量      |
| `check`                | 关闭 / 空列表                              | 消息准入                                      |

相对路径按宿主当前工作目录解释。启动时先打开 SQLite 数据库并创建缺失的表，再依次加载句向量模型、提示词、Python 插件和 Skill，再同步菜单、验证清单并调度启动钩子。

### 模型接入点

`api` 与 `apis.<用途>` 均使用如下结构：

```json
{
  "url": "https://your-provider.example/v1",
  "model": "your-model",
  "api_key": "your-api-key",
  "extra_body": {}
}
```

请求地址是去除末尾 `/` 后的 `url` 加 `/chat/completions`，使用 Bearer 鉴权。`extra_body` 在构建请求时合并，能覆盖 `model`、`messages` 等字段。当前按完整 JSON 响应解析，不支持流式响应。

网络请求异常、HTTP 429 和 5xx 会重试；模型请求最多尝试 3 次，并非所有 HTTP 错误都会重试。

可选 `vision` 使用相同四个字段，指向独立视觉模型，不支持继续嵌套 `vision`。有此配置时先将图片转写为文字，再交给主模型。

| `apis` 键          | 实际用途                                                                       |
| ------------------ | ------------------------------------------------------------------------------ |
| `router`           | 选择场景入口                                                                   |
| `on_chat`          | 内置普通聊天                                                                   |
| `ambient_decision` | 判断是否续聊或主动插话，输出 `YES` 或 `NO`                                     |
| `ambient`          | 决策通过后生成续聊或插话回复                                                   |
| `aside`            | 主任务运行时处理新定向消息，可直接回复或调用 `inject_prompt` 补充主任务        |
| `summary`          | 历史摘要                                                                       |
| `on_task`          | 官方工具集工作区场景，路由入口名为 `on_workspace`                              |
| 自定义键           | intro 实现通过 `agent.api(key)` 选择，纯 Markdown intro 默认使用自身归一化名称 |

未配置 `apis.aside` 时，旁路回退到默认 `api`。子代理默认继承创建它的轮次 API。配置一个键不会自动创建对应场景。

### 会话参数 `session`

| 字段              | 默认值  | 含义                                                               |
| ----------------- | ------- | ------------------------------------------------------------------ |
| `memory_timeout`  | `86400` | 完成轮次的记忆超时、图片映射保留时间、每日过期清理判断的秒数       |
| `memory_size`     | `240`   | 完成轮次数阈值，严格大于才触发压缩；一轮含输入和最终回复           |
| `silence_timeout` | `3600`  | 短期窗口保留秒数，记录新消息时淘汰旧项                             |
| `silence_size`    | `10`    | 短期消息窗口容量                                                   |
| `decouple_length` | `3000`  | 累计字符达到该值后才尝试话题检测，不是 token 上限                  |
| `decoupler_alpha` | `0.8`   | 话题向量指数衰减系数                                               |
| `router_size`     | `3`     | 路由参考的最近完成轮次数，窗口仅存于内存                           |
| `id_maxlen`       | `24`    | 图片记录中 `session_id` 字段的最大长度，私聊需计入 `private-` 前缀 |

### 准入 `check`

按顺序选择第一个满足的模式：

1. `whitelist` 非空：只接收列表中的群。
2. `blacklist` 非空：接收不在列表中的群。
3. `console_mode=true`：接收所有事件，包括私聊。
4. 否则不接收消息。

两个名单都是字符串列表，白 / 黑名单模式要求 `group_id` 非空。`console_mode` 是放行规则，不会创建独立控制台。

### 提示词覆盖

`reload_prompts()` 优先读取 `{path}/prompts/` 下的非空文件，缺失或为空时使用 `prompts` 对应配置：

| 文件                   | 回退字段                   | 用途                                         |
| ---------------------- | -------------------------- | -------------------------------------------- |
| `BASE_INPUT.md`        | `base_input_prompt`        | 输入标签与消息解读规则                       |
| `BASE_OUTPUT.md`       | `base_output_prompt`       | 回复格式与输出规则                           |
| `STYLE.md`             | `style_prompt`             | 人设与风格                                   |
| `CHAT.md`              | `chat_prompt`              | 聊天回复规则                                 |
| `ROUTER.md`            | `router_prompt`            | 场景路由                                     |
| `ASIDE.md`             | `aside_prompt`             | 旁路处理，保留用于任务输出的 `{}` 格式占位符 |
| `FOLLOWUP_DECISION.md` | `followup_decision_prompt` | 判断是否继续回应                             |
| `CHIME_IN_DECISION.md` | `chime_in_decision_prompt` | 判断是否适合主动加入讨论                     |

普通聊天、续聊和插话生成回复时，系统提示按 `STYLE`、`BASE_INPUT`、`BASE_OUTPUT`、`CHAT` 的顺序组合。任务场景通常使用前三项。续聊和插话决策只用 `BASE_INPUT` 作为系统提示，并在当前输入中附加对应的决策提示词。

从旧版升级时，将 `BASE.md` 的输入与输出规则拆到两个基础文件中。原先用 `apis.chime_in` 指定的回复模型改配到 `apis.ambient`。如需定制插话判断，使用 `CHIME_IN_DECISION.md`。当前版本不再读取 `CHIME_IN.md`。

覆盖文件不会自动创建。修改文件后重启或在宿主代码中调用 `AGENT.reload_prompts()`，没有内置聊天命令。

## 消息与调用链

```mermaid
flowchart TD
    A[宿主事件] --> B{check 放行}
    B -- 否 --> Z[忽略]
    B -- 是 --> C[定位会话并等待该会话的数据库任务]
    C --> D{定向消息或 extra_context}
    D -- 否 --> E{无提及且会话空闲且符合时间条件}
    E -- 否 --> M[仅保留短期记录]
    E -- 是 --> F{ambient_decision 判断续聊或插话}
    F -- 否 --> M
    F -- 是 --> N[ambient 生成回复]
    N -- 回复非空 --> L
    N -- 回复为空 --> O[结束，不写入完成轮次]
    D -- 是 --> G{主任务运行中}
    G -- 是 --> H[旁路回复或注入提示]
    G -- 否 --> I[摘要检查与场景路由]
    I --> J[注入工具、引用、图片和提示]
    J --> K[模型与工具循环]
    K --> L[发送回复并保存完成轮次]
```

群会话 ID 为 `group_id`，私聊为 `private-<user_id>`。输入按昵称包装为 `<user name="...">`，定向消息加 `@ME`。适配器提供的 `flat_context` 用于引用消息；可选事件属性 `extra_context` 提供额外上下文。

每个 Session 有 `execute_lock`、`aside_lock`。主任务运行时，新定向消息通常走旁路，旁路可以回复或调用 `inject_prompt` 补充主任务，不会把每条消息都排队为新的正式任务。旁路忙碌或主轮次已空闲时，该分支可能仅保留短期记录。

### 续聊与主动插话

定向消息和带有 `extra_context` 的事件走正式处理路径。其他消息进入续聊与插话判断。若 `event.at` 非空，或主任务、旁路任一忙碌，本次只记录消息。否则，按当前消息时间与 `session.last_active_time` 的间隔 `t` 依次判断。

| 默认时间间隔        | 处理方式 | 默认决策规则                                                                                     |
| ------------------- | -------- | ------------------------------------------------------------------------------------------------ |
| `t < 180` 秒        | 续聊     | 结合短期消息和最近一轮已完成的对话，判断是否仍需要或期待助手回应。话题是否延续不能单独决定结果。 |
| `180 ≤ t ≤ 3600` 秒 | 仅记录   | 不请求决策或回复模型。                                                                           |
| `t > 3600` 秒       | 主动插话 | 根据短期消息判断加入讨论是否合适。默认允许加入，只有语境表明会造成打扰或不合适时才拒绝。         |

续聊和插话共用 `ambient_decision`。自定义决策提示词应要求模型只输出 `YES` 或 `NO`。程序去除首尾空白后，忽略大小写检查结果是否以 `YES` 开头。通过后才调用 `ambient`，结合会话历史、短期消息和当前事件的图片生成回复。

正式轮次开始执行时，会话将本轮输入时间记为 `last_active_time`。续聊或插话生成非空回复后，助手发送回复、记录该轮对话，并用触发消息的时间更新 `last_active_time`。仅记录消息或决策未通过时，计时起点保持不变。

### 路由、工具与发送

路由前运行 `:router` intro 钩子。只有内置入口时直接普通聊天；多个入口时让路由模型选择。入口函数负责 `create_payload()` 并返回本轮使用的 intro 名，随后注入 `:intrinsic`、该 intro 同名分类的工具，执行 intro 钩子。路由异常回退 `on_chat`。

同一次模型响应内的 `tool_calls` 使用 `asyncio.gather` 并发执行，结果加入上下文后继续请求模型。响应即使同时含工具调用，非空文本也会发送；最终无工具调用的响应结束调用链。`pending_content` 在工具结果后作为新的 user 消息注入。

| 情况             | 返回给模型的工具结果                                       |
| ---------------- | ---------------------------------------------------------- |
| 工具不存在       | `` `name`: not found ``                                    |
| 参数 JSON 不合法 | `` `name`: bad JSON args: ... ``                           |
| 调用签名不匹配   | `` `name`: invalid args: ... ``                            |
| 工具执行异常     | `` `name` failed ``，最近 5 条异常存入内存 `tool_failures` |
| 返回值非字符串   | `` `name` returned bad result ``                           |

框架按 Python 签名调用工具，不完整验证 JSON Schema 的值类型；工具应自行校验。调用链超限或发生异常时保存 `sessions/<id>/payload_*.json` 并停用本轮。

宿主内的 `ChatAgent.send()` 按会话串行发送：不超过 4 个非空行时逐行发送，更多行整段发送，按文本长度等待，单次最多 8 秒。这是完整响应后的分片发送，不是 token 流式输出。

## 记忆与持久化

| 数据                             | 位置 / 生命周期                                                                                   |
| -------------------------------- | ------------------------------------------------------------------------------------------------- |
| 完成轮次                         | `sessions/<id>/recorder.jsonl`，每行是输入、最终回复、时间戳组成的记录                            |
| 历史摘要                         | `sessions/<id>/histories/<时间> <随机值>.md`，front matter 含 `overview`、`keywords`、`timestamp` |
| 图片记录                         | `sessions/db.sqlite3`，各会话共用，按会话 ID 和图片编号查询                                       |
| 失败现场                         | `sessions/<id>/payload_*.json`，包含当次请求上下文                                                |
| 用量                             | `usages/<日期>.json`，按请求中的模型名累计 API 返回的整数 usage 字段                              |
| 短期消息、路由窗口、锁、扩展状态 | 仅存内存                                                                                          |

正式轮次只有最终回复非空才写入完成记录，工具过程和中途文本不作为独立历史轮次保存。普通群聊会在后续回复时并入该轮输入，JSONL 不是完整原始事件日志。

正式输入开始时，已有记录非空且没有待唤醒任务，满足任一条件会尝试摘要：完成轮数 `> memory_size`；最旧记录早于 `memory_timeout`；累计字符达到阈值且检测到话题切换。摘要与路由可并行准备，执行正式轮次前等待摘要完成。

压缩清空完成记录、图片映射、路由窗口、字符计数，删除 `recorder.jsonl`，把摘要插入短期窗口，并写入历史 Markdown。历史文件不会在启动时自动读回上下文，核心没有内置历史检索工具。

每日维护在调度器时区的 02:00 执行：按 `last_active_time` 和 `memory_timeout` 清理缓存会话，删除其 `recorder.jsonl`，取消待唤醒任务，执行会话 `extra["cleanup"]` 协程及插件 `daily_tasks`。摘要目录和工具集工作区文件不会因此自动删除。用量日期及内存累计也在维护时切换，不是零点切换。

图片下载入口支持 PNG、JPEG、WebP、GIF，默认限制 10 MiB，接受 HTTP(S)、支持的 base64 data URI 和本地 `file://`。历史消息以 `[image:<id>]` 引用图片。内置工具 `read_image_by_id` 只查询当前会话。若记录仅含原始地址，工具会在首次成功下载后将图片数据写回数据库，并把图片加入下一次模型请求。

重启后，会话从数据库中已有的最大图片编号继续分配。记录短期消息时，系统异步删除该会话中已达到 `memory_timeout` 的图片记录。摘要压缩会删除该会话的全部图片记录，并从 0 重新编号。每日清理不会直接删除数据库中的图片记录。

## 扩展与唤醒

- [Python 插件开发](../AgentTools/README.md)：工具、场景、分类和生命周期钩子。
- [Skill 编写](../AgentSkills/README.md)：Markdown 工作流、可选 Python 实现、宿主脚本与资料。
- [官方工具集](../clovers-agent-toolkit/README.md)：文件工作区、搜索、网页提取与调试。

`Turn` 代表一次调用链，`Session` 继承它并增加记忆和锁。`turn.create_turn()` 创建共享会话 ID、扩展状态和用量计数的独立轮次，调用者仍需创建 payload 和输入。

`agent.submit_turn_for_wakeup(turn, event)` 在活动会话上提交后台调用链。系统保留主轮次快照，等待会话空闲及已登记任务完成，再恢复上下文处理结果。该机制只在当前进程内有效，不是持久化任务队列。

## 排查

| 现象                    | 优先核对                                                                     |
| ----------------------- | ---------------------------------------------------------------------------- |
| 不回复                  | 模型必填配置、准入、群号字符串类型、事件 `to_me`                             |
| 不续聊或不插话          | 核对 `event.at`、会话是否忙碌、时间窗口和 `ambient_decision` 的返回值        |
| 启动停留在模型加载      | 句向量模型路径、网络与缓存                                                   |
| 已安装工具集但没工具    | 核心 `plugins` 是否加入 `clovers_agent_toolkit`                              |
| 分类不可见              | 是否声明分类描述、加载插件并调用 `sync_menu()`                               |
| 旧图片提示 `is missing` | 检查会话和编号是否匹配、记录是否过期或已被压缩清理，以及原始地址是否仍可下载 |
| 重启后记忆减少          | 是否已摘要或被每日清理；短期窗口本就不落盘                                   |
| 模型调用失败            | 宿主日志与 `payload_*.json`；现场文件可能含完整对话和工具内容                |

## License

MIT，见 [LICENSE](LICENSE)。
