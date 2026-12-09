# chronomem 项目总结

> 一句话：给 AI agent 用的**跨会话记忆层**，核心不是"记住更多"，而是"知道每条记忆在**什么时间段**成立"。

写于 2026-12-09 深夜。本文档是一次完整的项目自述：要解决什么问题、系统怎么实现、每个文件负责什么、数据如何流动。

---

## 1. 要解决的问题

大多数记忆框架（mem0、Zep、LangMem 等）回答的是：

> "我关于这个用户知道些什么？"

但它们回答不了：

> "在 2024-03-12 那天，我**以为**这个用户是什么样？"

也说不清一条记忆**从什么时候开始不再成立**。结果是：用户去年住在北京、今年搬到上海，两条都会留在记忆里，模型每次都要自己猜哪条是现在的。

chronomem 的做法是把每条记忆建模成**挂钟时间上的一个区间** `[valid_from, valid_to)`：

- `valid_to = null` 表示"目前仍认为为真"；
- 新的矛盾事实到来时，旧区间被**闭合**而不是被删除；
- 于是"过期"变成一个**可查询的属性**，而不是一个隐形的故障。

历史永远保留：问"去年我在哪"和问"现在我在哪"，走同一套存储，返回不同区间的结果。

---

## 2. 核心模型

### 2.1 槽位（slot）

记忆按"属性"分组，槽位形如 `user::residence`（主体::谓词）。同一槽位在同一时刻**最多只有一条**有效记忆。

谓词会做规范化（同义词折叠），例如 "lives in" / "residence" / "home city" 落到同一个槽位，避免同义表述各自为政。

### 2.2 不变量（这是整个项目的立身之本）

1. **互斥**：同一槽位的有效区间互不重叠。
2. **无倒置**：`valid_from < valid_to`。
3. **只闭不删**：事实过期是关闭区间，绝不会删除行。
4. **模型只做语义判断，算术永远由代码负责**。

第 4 条贯穿全项目：LLM 可以说"这两句是重复的"，但绝不能决定"哪个时间戳更大"、"区间怎么闭合"。

---

## 3. 架构总览

```
                         ┌──────────────────────────────────────────┐
  对话 / turn ──────────▶ │ extract.py   LLM 抽取 → CandidateFact     │
                         └──────────────┬───────────────────────────┘
                                        ▼
                         ┌──────────────────────────────────────────┐
                         │ writer.py    编排：查候选 → 判定 → 计划   │
                         │               → 落库                      │
                         └───────┬───────────────────────┬──────────┘
                                 ▼                       ▼
                    ┌────────────────────┐   ┌───────────────────────┐
                    │ judge.py           │   │ conflict.py            │
                    │ 语义：重复/细化/   │   │ 算术：区间闭合、钳制、 │
                    │ 矛盾/无关 + 目标 id│   │ 回填、互斥校验          │
                    │ LLM + 规则 + 降级  │   │ （纯函数，无 IO）      │
                    └────────────────────┘   └───────────┬───────────┘
                                                         ▼
                                      ┌──────────────────────────────────┐
                                      │ store.py     契约 + 内存实现      │
                                      │ pg_store.py  Postgres 实现        │
                                      │ + schema.sql 同等的 SQL 约束      │
                                      └──────────────┬───────────────────┘
                                                     ▼
  问题 ──▶ temporal.py（解析"问的是哪个时刻"）──▶ context.py（预算内装配）
       ──▶ 读取模型作答
```

两个入口，一个内核：

- **Python API / 脚本**：直接调用上面的模块。
- **MCP server**（`mcp_server.py`）：把同一内核包成 Cursor / Claude Code 可调用的工具。

---

## 4. 数据是怎样流动的

### 4.1 写入路径

以一个真实例子说明：

```
用户（2024-01-05）："我搬到上海工作了。"
```

1. **`extract.py`** 把这句话交给 LLM，得到结构化的事实：

   ```
   CandidateFact(subject="user", predicate="residence", value="Shanghai",
                 valid_from=2024-01-05, valid_to=None, confidence=0.9, ...)
   ```

   输出经过 pydantic 校验：谓词必须合法、日期必须可解析、数量有上限。模型胡说会被拒绝，而不是写进库。

2. **`writer.py`** 拿到槽位 `user::residence` 的所有候选行（按 `valid_from` 倒序，最多 5 条）：
   `Berlin [2024-02-01, 2024-06-01)`、`Shanghai [2023-12-18, 2024-02-01)` 等。

3. **快速路径**：如果候选里存在**逐字相同且覆盖当前时刻**的区间，直接判为"重复"，跳过模型调用。用户反复说"我还住在上海"时，这一步省掉绝大多数判定调用。

4. **`judge.py`**（需要时）让模型只回答两件事：关系（duplicate / refines / contradicts / unrelated）和目标行的 id。
   - 模型返回的 id 必须在候选集合里，否则一律当作 unrelated——**幻觉的 id 不能变成静默覆盖**。
   - 失败重试一次，再失败就降级到规则判定，写入继续。

5. **`conflict.py`** 把"关系"翻译成"变更计划"，这里是纯算术：

   | 判定 | 做什么 |
   |---|---|
   | unrelated / 无目标 | 直接插入，窗口被下一条断言钳制 |
   | duplicate | 提升置信度（每次 +0.05，封顶 1.0）；若这次带了结束日期，则改为在结束日期闭合 |
   | refines / contradicts，且更新 | 在 `candidate.valid_from` 闭合旧区间，再插入新区间 |
   | refines / contradicts，但更旧（回填） | 不碰现任，插入一条前驱，窗口结束于**最早的后继起点** |

   回填分支是最容易写错的地方：如果直接闭合现任，会造出倒置区间；如果只按匹配到的那条钳制，会横跨多个历史窗口。

6. **`store.apply(plan)`** 在**影子副本**上先校验：同槽位不许重叠、区间不许倒置。全部通过才提交。内存实现和 Postgres 实现执行同一套契约；Postgres 侧还有 `GIST EXCLUDE` 约束兜底，代码写错也写不进坏数据。

结果：`Berlin` 被闭合，`Shanghai` 开启新区间。**没有一行被删除。**

### 4.2 读取路径

```
用户："我 2023 年 8 月住在哪？"
```

1. **`temporal.py`** 解析"问的是哪个时刻"：
   - 规则优先：`2023 年 8 月` → 2023-08-15（月中）；
   - 规则的置信度低时（"那个地方之前呢？"）才调用模型；
   - 模型给的日期必须通过校验（1900 年之后、不超过 50 年后），否则丢弃并退回规则答案。

2. **`context.py`** 装配上下文：
   - 只保留在**那个时刻**成立、且未归档的行；
   - 按与问题的相关度排序（槽位/值/实体的词元重叠），再按置信度；
   - 每条渲染成 `- residence: Beijing (2023-06-01 to 2024-01-05)`；
   - 历史是可选开关，且永远标注闭区间，放在"Earlier, no longer true"下面；
   - **参照时刻必须写进文本**（`Reference time: 2023-08-15`）。少了这一行，模型无法判断半开区间是否覆盖"现在"，所有时间问题都会退化成"我不知道"——这是真跑出来的 bug，不是推测。

3. **读取模型**只拿到这段文本作答。

### 4.3 MCP 路径

```
客户端 ──JSON-RPC(stdio)──▶ mcp_server.py ──▶ 同一个 store / writer / resolver
                                │
                                └── 持久化：Postgres（有 DSN）或 JSON 快照（原子替换）
```

四个工具：`memory_write`、`memory_recall`、`memory_timeline`、`memory_stats`。

传输层是手写的换行分隔 JSON-RPC 2.0，没有引入 SDK。两个必须做对的细节，都有测试钉住：

- **stdout 只能有协议消息**，诊断信息一律走 stderr；
- **通知（没有 id 的请求）不能有回复**。

---

## 5. 各文件在做什么

### 5.1 核心（`src/chronomem/`）

| 文件 | 职责 |
|---|---|
| `models.py` | `Memory` / `CandidateFact` / `SourceRef` 等数据模型；区间成员 `covers()`、`overlaps()`；时间工具。 |
| `slots.py` | 槽位寻址与谓词同义折叠（"lives in" → `residence`）。所有规范化文本的地方共用它。 |
| `conflict.py` | **纯算术层**。关系 → `ResolutionPlan`（insert / supersede / confirm），四个分支，区间钳制与回填。无 IO、无模型，最容易单测也最值得单测。 |
| `judge.py` | 语义层。`LLMJudge`：构造 prompt、校验模型输出、重试一次、失败降级；`RuleBasedJudge`：确定性的词元重叠版本，用于离线与降级。 |
| `writer.py` | 编排。候选查询 → 重复快速路径 → 判定 → 计划 → 落库 → `WriteResult`。 |
| `extract.py` | turn → `CandidateFact`。LLM 抽取、pydantic 校验、条数上限、失败策略（strict / 非 strict）。 |
| `llm.py` | 零依赖的 OpenAI 兼容 `/chat/completions` 适配器（标准库 urllib）。支持每次调用覆盖 `json_mode`。 |
| `store.py` | 存储契约 `MemoryStore`、内存实现 `InMemoryStore`、不变量校验、遗忘策略 `archive_stale()`。 |
| `pg_store.py` | Postgres 实现，同一契约。SQL 侧用 `GIST EXCLUDE` 强制互斥。 |
| `schema.sql` | 表结构、排除约束、GIN tsvector 索引、余弦相似度函数。 |
| `schema_pgvector.sql` | 可选的 pgvector / HNSW 升级。 |
| `retrieval.py` | 三个视图：`current()`、`as_of()`、`timeline()`。 |
| `temporal.py` | 问题 → 时刻。规则（绝对日期、相对表达、中英文、事件锚点）+ 置信度 + 受校验的模型兜底。 |
| `context.py` | 装配器：精度保证、预算强制、参照时刻、token 计数可插拔。 |
| `mcp_server.py` | MCP stdio 服务器：JSON-RPC 循环、四个工具、JSON 持久化、环境变量装配。 |

### 5.2 评测（`src/chronomem/evaluation/`）

| 文件 | 职责 |
|---|---|
| `scenarios.py` | 确定性场景：`Change`（`at` 事实成立时间 vs `stated_at` 用户说出时间）、`Query`、`Scenario`。 |
| `strategies.py` | 被比较的策略：append-only、append-only+时间戳、append-only+结束日期、最近 k 条、chronomem。 |
| `runner.py` | 跑场景，统计准确率、**过期率**（上下文里有多少条不是当时的真相）、平均上下文条数。 |

### 5.3 脚本（`scripts/`）

| 文件 | 用途 |
|---|---|
| `demo.py` | 离线走一遍完整流水线，不需要 API key。 |
| `live.py` | 同样的流水线，接真实模型。 |
| `ask.py` | 端到端问答：解析时刻 → 装配 → 提问 → 判分；同时对比"朴素全量倾倒"。 |
| `bench.py` | 上面的策略对比，确定性输出。 |
| `bench_temporal.py` | 记忆层自身的保真度基准（见 §6），不需要模型。 |

### 5.4 测试（`tests/`，152 个）

| 文件 | 覆盖 |
|---|---|
| `test_writer.py` | 冲突消解与不变量，参数化跑内存 + Postgres 两个后端。 |
| `test_valid_to.py` | 声明的结束日期、钳制、空隙、倒置区间。 |
| `test_temporal.py` | ��期解析、相对表达、锚点事件、模型输出校验。 |
| `test_context.py` | 预算纪律、不含过期事实、最新的对话轮次保留。 |
| `test_restatement.py` | 重复陈述不调用模型，且行为与走模型时一致。 |
| `test_mcp_server.py` | JSON-RPC、工具契约、持久化，以及**真子进程管道**的传输测试。 |
| `test_pg_retrieval.py` | 只有 SQL 才能验证的视图与函数。 |
| `test_judge.py` | prompt 结构、重试、幻觉 id 的安全性、降级。 |
| `test_extract.py` | schema 校验、日期处理、失败策略。 |
| `test_evaluation.py` | 基准自己的 fixture 是否自洽。 |

---

## 6. 目前验证到什么程度

### 6.1 基准一：策略对比（`scripts/bench.py`）

同一批确定性场景下比较五种策略的**准确率 / 过期率 / 上下文大小**。这个数字测的是"不同记忆策略"的差别。

### 6.2 基准二：记忆层保真度（`scripts/bench_temporal.py`）

12 个合成用户、190 条记忆、182 个问题，全部确定性、不调用模型：

```
metric                              assembled   naive dump
----------------------------------------------------------
correct value present                   1.000        1.000
exactly one value (unambiguous)         1.000        0.000
value that was false then               0.000        1.000
abstains when nothing recorded          1.000            -
tokens per answer: assembled 31, naive 48
```

要点：

- 装配后的上下文**永远只有当时唯一正确的值**；
- 朴素倾倒（所有存过的值，不带日期）在**每一个**可答问题上都混入了过期值，读起来毫无歧义可言；
- 边界时刻（恰好等于 `valid_to`）也正确：半开区间下应该返回**下一个**值；
- 没有任何记录的时刻，它如实弃答。

这组数字证明的是不变量在规模上成立，而不是模型有多聪明。

### 6.3 端到端（`scripts/ask.py`，真实模型）

四个问题分别指向四个时刻，时刻由**问题本身**解析得到：

```
Where do I live now?                       2024-03-01  assembled OK   naive XX
Where did I live in August 2023?            2023-08-15  assembled OK   naive XX
Where will I live in July 2024?             2024-07-15  assembled OK   naive XX
Which city was I in during December 2021?   2021-12-15  assembled OK   naive OK

assembled 4/4   naive 1/4
```

朴素那边全是"我不知道"，因为它拿到五条互相矛盾、没有日期的居住地，无从判断。这一列不是模型笨，而是**没有时间信息的记忆本来就回答不了时间问题**。

---

## 7. 几个关键设计决定（以及为什么）

1. **区间是半开的** `[from, to)`。相邻事实无缝衔接，不需要"减一天"这种补丁，边界查询的语义也是确定的。
2. **只闭不删**。历史是资产：审计、回溯、LoCoMo 这类时序问答都依赖它。
3. **模型与算术分离**。模型判断"这句话是什么意思"，代码判断"区间怎么合"。模型出错最多得到更差的关系判定，**永远无法破坏存储**。
4. **降级而不是抛异常**。判官失败用规则版，抽取失败返回空或按 strict 策略明确报错；记忆系统不该因为一次网络抖动就让整段会话失败。
5. **零依赖的核心**。运行只需要 `pydantic`；Postgres 是可选依赖；连 MCP 传输和 LLM 调用都用标准库自己实现。
6. **两个后端，同一套契约**。内存实现负责快速测试，Postgres 负责真实部署，SQL 约束与 Python 校验表达同样的不变量。

---

## 8. 已知局限

- **检索仍是词元重叠**。相关度排序是便宜的替代品，不是真正的混合检索；`pyproject.toml` 里的 `retrieval` extra 就是留给它的缝。
- **指代解析按字面匹配锚点**。"在搬到上海之前"能解析，是因为"上海"在存储里出现过；"那个之前的地方"则依赖模型，而模型正是这里最不可靠的一环。
- **候选窗口是最近 5 条**。槽位历史很长时，回填一条很旧的事实可能拿不到覆盖它的那一行，最终以 `InvariantViolation` 显式失败——不会写坏数据，但会失败。
- **并发写入没有重试**。两个进程同时写同一槽位时，互斥约束会让其中一个失败；目前没有自动重试。
- **尚未跑 LoCoMo**。这是下一个里程碑：需要下载数据集、消耗模型预算，所以没有在无人值守的夜里跑。

---

## 9. 怎么用

```bash
# 安装
uv venv --python 3.13 .venv
uv pip install --python .venv -e '.[dev,postgres]'

# 离线演示 / 基准（不需要 key）
.venv/Scripts/python scripts/demo.py
.venv/Scripts/python scripts/bench.py
.venv/Scripts/python scripts/bench_temporal.py

# 接真实模型
$env:CHRONOMEM_API_KEY = '...'
$env:CHRONOMEM_MODEL = 'deepseek-chat'
$env:CHRONOMEM_BASE_URL = 'https://api.deepseek.com/v1'
.venv/Scripts/python scripts/live.py
.venv/Scripts/python scripts/ask.py
```

作为 MCP 服务器挂到 Cursor（`.cursor/mcp.json` 或全局配置）：

```json
{
  "mcpServers": {
    "chronomem": {
      "command": "G:/Projects/chronomem/.venv/Scripts/python.exe",
      "args": ["-m", "chronomem.mcp_server"],
      "env": {
        "CHRONOMEM_API_KEY": "...",
        "CHRONOMEM_MODEL": "deepseek-chat",
        "CHRONOMEM_BASE_URL": "https://api.deepseek.com/v1",
        "CHRONOMEM_STATE": "C:/Users/mzx10/.chronomem/memory.json"
      }
    }
  }
}
```

没有 key 也能启动：`recall`、`timeline`、`stats` 照常可用，`write` 接受结构化 `facts`；只有抽取自然语言才需要模型。

---

## 10. 下一步

1. **LoCoMo 时序子集**：拿到一个可以对外比较的数字，而不是只和自己的基准比。
2. **真实会话**：把 MCP 服务器挂上跑一周，暴露脚本里测不出来的问题（并发、会话边界、增量抽取成本）。
3. **混合检索**：向量 + 词法 + 时间过滤，替换 `context.py` 里的重叠排序。
