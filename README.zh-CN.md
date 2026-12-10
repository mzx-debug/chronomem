# chronomem

一个给 AI agent 用的跨会话记忆层，围绕**显式的时间有效性**构建，而不是只追加的事实累积。

大多数记忆框架（mem0、Zep、LangMem）回答的是*"我关于这个用户知道些什么？"*。它们回答不了
*"在 2024-03-12 那天，我关于这个用户相信的是什么？"*，也说不清一条已存的记忆已经从什么时候
*不再成立*。chronomem 把每条记忆建模为挂钟时间上的一个区间，于是"过期"变成一个可查询的属性，
而不是一个看不见的故障模式。

## 为什么要有它

mem0 2026 年的算法转向了单遍的 **ADD-only** 抽取：记忆不断累积，任何东西都不会被覆盖。这换来
了基准分数（LoCoMo 上 92.5），代价是把所有生命周期问题都推给调用方——重复的改写、互相矛盾的
事实、无界的增长，以及没有任何信号告诉你哪些记忆已经过期。

chronomem 保留了只追加的形态（不删除任何东西），但补上了缺失的那一维：**时间**。

| | mem0（ADD-only） | chronomem |
|---|---|---|
| 矛盾的事实 | 两条都存、两条都取 | 一条胜出，另一条用 `valid_to` 闭合 |
| 重复陈述的事实 | 新增一行 | 在已有行上提升置信度，不新增行 |
| "2023 年我住在哪？" | 无法回答 | 在闭合区间上做 `as_of(ts)` |
| 过期事实的暴露 | 无界增长 | 由构造决定有界 |
| 遗忘 | 手动删除 | 置信度/闲置衰减策略 |

## 模型

一条记忆是某个*槽位*（单值属性的地址）里的一行，覆盖半开区间 `[valid_from, valid_to)`。
`valid_to IS NULL` 的意思是"目前仍认为为真"——它不等于"永远为真"，而是"尚未闭合"。

```
slot: user::residence

  2023-01-01 ┌────────── Guangzhou ──────────┐ 2023-01-31
  2023-01-31 ├─────────── Beijing ───────────┤ 2023-04-01
  2023-04-01 ├─────────── Shanghai ────▶      │ (open)
```

`current()` 读取每个槽位的头部；`as_of(t)` 读取覆盖了 `t` 的那一条；`timeline(slot)` 返回完整的
审计轨迹。

## 写入路径

```
CandidateFact ──▶ slot lookup ──▶ Judge (LLM or rules) ──▶ plan_resolution ──▶ store invariants
                                        │                        │
                                        │                        └─ confirm / supersede / insert+clamp
                                        └─ duplicate | refines | contradicts | unrelated
```

这个分工是刻意的：**模型判断语义，代码强制算术。** 模型的输出永远不可能产生倒置的区间、
被重复闭合的行，或同一槽位里两个开着的窗口。

消解规则：

- **duplicate（重复）**——同一槽位、值几乎相同 → 提升置信度、刷新 `last_confirmed_at`，
  不新增行。如果这次重复陈述还带了结束日期，则改为在那里闭合现任：
  "我住北京到十二月"是新信息。
- **更新的矛盾/细化**——在候选的 `valid_from` 处闭合现任，插入新断言，`supersedes` 指向它。
- **回填**（候选早于现任）——作为前驱插入，并钳制到槽位中最早的后继断言，使它无法横跨
  多个历史窗口。
- **声明的结束**——`valid_to` 会被尊重，但会被截断到下一条断言：一条声明不能越过取代它的
  那个事实继续延伸。
- **被占用的时刻**——起点落在已有区间内部的断言会直接报错，而不是悄悄改写历史。

## 不变量

在两处强制执行——`InMemoryStore` 和 Postgres——这样这条性质就写在审查者能找到的地方：

1. 一个槽位在每个时刻最多只有一条断言（`EXCLUDE USING gist` 作用于 `slot =` 与
   `tstzrange(valid_from, valid_to) &&`）。
2. `valid_to >= valid_from`。
3. 被取代的行不可变；只有 `ACTIVE` 的行能被闭合或确认。
4. 计划是原子应用的——被拒绝的计划不会留下部分状态。

## 模型层

两个依赖模型的部分，都挂在可替换的协议上，也都能离线测试。

**抽取器**（`extract.py`）把一个对话轮次变成 `CandidateFact`。它刻意保守：只提议，从不写入。
如果模型重试一次后仍给不出合法的 JSON，抽取器返回空列表——丢掉一轮的记忆可以接受，
写入半解析的垃圾不行。

**判官**（`judge.py`）把候选与槽位里已有的断言做分类：`duplicate`、`refines`、
`contradicts` 或 `unrelated`。

prompt 明确告诉模型两件它*不能*做的事：决定哪条断言胜出，以及推理哪个时间戳更大。它只报告
关系和一个目标 id；排序由 `plan_resolution` 执行。因此一个误解了时间的模型只会给出更差的答案，
永远不可能破坏存储。每个返回的目标 id 都会对照候选集合校验——幻觉出来的 id 会降级为
`unrelated`，而不是悄悄覆盖一条真实记忆。

失败策略是降级而不是抛异常：重试失败后判官退回到 `RuleBasedJudge`，并在判定结果里注明原因。
写入继续流动。

`LLMJudge`/`LLMExtractor` 接受任意 `ChatModel`；`OpenAICompatibleChat` 是一个零依赖的
`/chat/completions` 适配器，所以 OpenAI、DeepSeek、Qwen、Moonshot、vLLM、LM Studio 和 Ollama
都只需改一个 base URL 就能用。

## 解析问题问的是哪个时刻

只有当某些东西把这些词变成一个时刻时，时序存储才能回答"2023 年 8 月我住在哪"（`temporal.py`）。
和其它地方一样的分工：模型可以解释语言，但算术归代码。

```python
ref = resolve_reference("Where did I live before I moved to Shanghai?", now=today, anchors=memories)
assemble(question, memories, at=ref.at, budget=400)
```

`RuleBasedResolver` 处理转录里真的会出现的说法——绝对日期（`2023-08-15`、`in August 2023`、
`in 2023`、`我2023年8月`）、相对表达（`now`、`last year`、`two years ago`、`去年`、`前年`、
`上个月`），以及事件锚点（`before I moved to Shanghai`，对着已存的区间解析）。它会报告一个
**置信度**，而低置信度是有意义的：它表示"没找到时间指代，假定为现在"，而不是把猜测包装成答案。

`LLMResolver` 为模糊的情况（"是那个地方吗？"）包在它外面。当规则已经解析出显式日期时，
它完全跳过模型——花钱让模型解析一个正则既浪费又更不可靠——并校验模型返回的任何东西：
1900 年之前或 50 年之后的日期会被丢弃，改用规则答案。重试一次，然后降级，和判官完全一样。

它留下的缺口是刻意且有文档记录的：`before I moved` 是按已存的值匹配的，所以只有当措辞里
提到了存储认识的实体时才有效。大量使用代词的引用（"那个之前的地方"）正是模型路径存在的
理由，也正是它最不可靠的地方。

## 上下文装配

存下一个区间只是一半工作；另一半是把读者能直接使用的东西交给它（`context.py`）。

```python
ctx = assemble("Where do I live now?", store.all(), at=when, budget=120)
print(ctx.text)
```

```
Reference time: 2024-03-01
Question: Where do I live now?
What is true at 2024-03-01:
- residence: Berlin (2024-02-01 to 2024-06-01)
```

四个决定，每一个在成为"决定"之前都是一个 bug：

1. **参照时刻是文本的一部分。** 没有它，读者无法判断一个半开区间是否覆盖"现在"，每一个时间
   问题都会悄悄退化成"我不知道"。在你亲眼看到模型正是这样失败之前，这一点并不明显。
2. **只包含在那个时刻成立的事实。** 历史是可选开启的（`include_history`），每个槽位最多一条
   前驱，渲染在"Earlier, no longer true"标题下并带上闭合区间，读者永远不会把它误认为当前。
3. **预算是确定性执行的。** 固定排序——先按与查询匹配的事实，再按置信度，再按槽位——所以相同
   的输入永远给出相同的 prompt。放不下的条目会被*丢弃并报告*，绝不会从中间截断一条事实。
4. **token 计数是可插拔的。** 默认实现零依赖：CJK 字符算一个 token，其它按词算。当预算需要精确
   时，注入一个真正的分词器。

按查询相关度排序是恰当检索的廉价替代（对槽位、值和实体做词元重叠）；它是混合检索将来接入的缝。

## 状态

已实现并测试：时间模型、带谓词折叠的槽位规范化、LLM 抽取器、带重试与规则降级的 LLM 判官、
四分支冲突消解（含回填钳制）、声明式与推断式的区间结束、**内存和 Postgres 两种存储**中的不变量
强制、两个后端上的时序检索、时间指代解析（规则 + 受校验的模型兜底）、token 预算下的上下文装配、
带持久化的 stdio MCP 服务器、遗忘策略。

152 个测试。存储契约测试套件按后端参数化，所以同一批断言会在两个实现上各跑一遍：

```
tests/test_writer.py[memory] ........      conflict resolution, invariants, backfill clamping
tests/test_writer.py[postgres] ........    the same, against real SQL constraints
tests/test_valid_to.py ...............    stated ends, clamping, gaps, inverted-interval guards
tests/test_temporal.py ...............    date parsing, relative phrases, anchor events, guards
tests/test_context.py ................    budget discipline, no stale facts, newest turns kept
tests/test_restatement.py ............    the judge is skipped for exact restatements
tests/test_mcp_server.py .............    JSON-RPC, tool contracts, persistence, real pipe transport
tests/test_pg_retrieval.py ............    views and functions only reachable through SQL
tests/test_judge.py ...................    prompt shape, retry, hallucinated-id safety, fallback
tests/test_extract.py .................    schema validation, date handling, failure policy
tests/test_evaluation.py ..............    the benchmark validates its own fixtures
```

两个实现对同一种违规抛出*相同*的异常类型。Postgres 驱动的错误（`ExclusionViolation`、
`CheckViolation`）会被翻译成 `InvariantViolation`，所以调用方不需要根据后端分支。

使用这个项目不需要 Postgres。`schema.sql` 只需要 `btree_gist`，并把 embedding 存为 `real[]`
外加一个 `cosine_distance()` 函数；`schema_pgvector.sql` 是给装了 pgvector 的服务器准备的可选
HNSW 路径。

尚未构建——这是路线图，不是宣称：

- [x] 同一契约上的 Postgres 存储（`schema.sql`：GIST 排除约束、GIN tsvector）
- [x] 带槽位限定 prompt 和结构化输出判定的 LLM 判官
- [x] 带重试与非致命降级的 LLM 抽取器
- [x] 确定性的知识更新基准，并在基线之上做消融
- [x] 候选事实上的 `valid_to`，让"我十二月离开北京"可以表达
- [ ] 在 `current()` / `as_of()` 之上的混合检索（向量 + BM25 + 槽位/实体先验）
- [x] 上下文装配器：在 token 预算内打包 prompt + 最近轮次 + 检索到的记忆
- [x] 时间指代解析：问题 -> 时刻，规则 + 受校验的模型兜底
- [x] MCP 服务器，使该层可以挂到 Cursor / Claude Code 上
- [ ] 在 LoCoMo 和 LongMemEval 上评测，并对四个消解分支各做一次消融

## MCP 服务器

`chronomem.mcp_server` 通过 MCP stdio 传输把这一层暴露成四个工具，所以 Cursor、Claude Code 或
任何 MCP 客户端都能直接调用。

```
memory_write      记录一句话（由模型抽取）或显式的事实
memory_recall     问题所指时刻成立的事实，限制在 token 预算内
memory_timeline   单个属性的完整审计历史
memory_stats      属性、行数、开区间与闭区间
```

在客户端里注册它：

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
        "CHRONOMEM_STATE": "C:/Users/me/.chronomem/memory.json"
      }
    }
  }
}
```

启动不需要 API key：没有 key 时服务器仍然能回答 `memory_recall`、`memory_timeline` 和
`memory_stats`，并接受 `memory_write` 里的显式 `facts`。只有抽取原始文本才需要模型，而没有模型
时请求抽取会返回一条说明，而不是让整个会话失败。

设置了 `CHRONOMEM_DSN` 时状态存在 Postgres 里，否则存在 `CHRONOMEM_STATE`
（默认 `~/.chronomem/memory.json`）的 JSON 快照里，每次成功写入后原子地重写。

传输层是换行分隔的 JSON-RPC 2.0，在这里手写实现，没有用 SDK。这让安装依赖只剩 `pydantic` 一个
——和 `llm.py` 用标准库直接发 HTTP、而不是引入 OpenAI 客户端是同一个理由。两个容易做错的协议
细节都有测试钉住：stdout 只承载协议消息，别的什么都不放；通知不产生回复。

一次真实的管道往返，由 DeepSeek 抽取事实：

```
-> initialize                      {"protocolVersion":"2024-11-05","serverInfo":{"name":"chronomem"}}
-> memory_write "I live in Guangzhou but I'm moving to Beijing in June."
   <- user::residence = 'Guangzhou' (insert=1, supersede=0)
   <- user::residence = 'Beijing'   (insert=1, supersede=1)
-> memory_write "I have relocated to Shanghai for work."
   <- user::residence = 'Shanghai'  (insert=1, supersede=1)
-> memory_timeline user::residence
   <- Guangzhou [2023-01-01 .. 2023-06-01] (closed)
   <- Beijing   [2023-06-01 .. 2024-01-05] (closed)
   <- Shanghai  [2024-01-05 .. open]
```

## 评测

`scripts/bench.py` 跑一个确定性的知识更新套件：6 个场景、21 个查询、不调用模型，所以数字在两次
运行之间不会变。事实按被说出的顺序到达，每条都带着它何时成立、何时被说出，以及在说话者给出时
它何时结束。

```
| strategy          | accuracy | stale-fact rate | avg context | rows stored |
| append-only       |   38.1%  |      66.7%      |     2.6     |     19      |
| append-only+time  |   90.5%  |      66.7%      |     2.6     |     19      |
| append-only+end   |  100.0%  |      66.7%      |     2.6     |     19      |
| recency-3         |   38.1%  |      68.2%      |     2.1     |     15      |
| chronomem         |  100.0%  |       0.0%      |     0.8     |     18      |
```

三个基线是一个阶梯，每个在哪里断裂才是有用之处。

`append-only`（38.1%）用最新一次*写入*作答，所以它输掉每一个时间旅行查询，并把已过期的计划
报告成当前状态。这正是大多数"存下记忆、按相似度检索"产品的样子。

`append-only+time`（90.5%）保留了用户真正声明的时间戳，读取早于查询的最新一个。这是公平的强
基线，它几乎找回了一切——但它回答不了一个*已经结束*的事实，所以在过期事实场景上失败，
在本该如实说"我不知道"的地方报告一个过期值。

`append-only+end`（100%）加了一列结束日期。准确率就收敛了：一旦你能表示
`[valid_from, valid_to)`，"覆盖查询的最新区间"就是正确规则，存储的区间算术并没有多做任何事。

所以诚实的说法比显而易见的宣传更窄，也更站得住：

- **准确率是数据模型赢来的，不是引擎。** 任何记录了结束日期的存储都能回答历史。90.5% 和
  100% 之间的差距只是一列。
- **存储真正增加的是精度。** 交给下游模型的上下文里，在那个查询时刻为假的内容从 66.7% 降到
  0%，条目数从 2.6 降到 0.8。一个上下文里带着矛盾的记忆层，是在指望读者自己去发现它们。
- **没有任何基线增加的是强制。** chronomem 拒绝那些会重叠、会倒置区间、会改写已闭合行的计划。
  只要调用方要求，`append-only+end` 会很乐意存下关于同一时刻的两条矛盾的开区间事实。写入路径
  仍然需要 LLM 判官来判断语义，但区间是算术，而算术不讲情面。

这套件会校验自己的 fixture：`test_fixtures_match_independent_ground_truth` 仅从变更本身
重算每个期望答案，所以这个基准不可能在构造上就是错的。

## 评测计划

公开基准，尚未运行。`LoCoMo`（Maharana 等，2024）是 50 多段超长对话，每段约 300 轮、9K token，
横跨多达 35 个会话，含一个时序推理 QA 类别和一个针对不可回答问题的对抗类别。`LongMemEval`
（Wu 等，ICLR 2025）是 500 个精选问题，覆盖五种能力，与设计直接对应：信息抽取、多会话推理、
**时序推理**、**知识更新**和**弃答**。

| 配置 | LoCoMo | LongMemEval | 知识更新子集 | 过期事实率 ↓ | token/查询 | p95 延迟 |
|---|---|---|---|---|---|---|
| ADD-only 基线 | — | — | — | — | — | — |
| + 时间有效性 | — | — | — | — | — | — |
| + 冲突检测 | — | — | — | — | — | — |
| + 上下文装配器 | — | — | — | — | — | — |

## 用真实模型验证

`scripts/live.py` 用 DeepSeek（`deepseek-chat`）跑同一套流水线���共四轮。调过 prompt 之后的真实
输出：

```
2023-01-01  "I live in Guangzhou but I'm moving to Beijing in June."
    -> residence=Guangzhou            insert=1 supersede=0
    -> residence=Beijing (June 1)     insert=1 supersede=1
2023-06-02  "OK, all moved. Beijing is great."
    -> residence=Beijing              insert=0 supersede=0     (restatement confirmed)
2024-01-05  "I've relocated to Shanghai for work."
    -> residence=Shanghai             insert=1 supersede=1
2024-02-01  "I'm in Berlin on a work stint until June, then back to Shanghai."
    -> residence=Berlin (until 06-01) insert=1 supersede=1
    -> residence=Shanghai (from 06-01) insert=1 supersede=1

timeline
  2023-01-01 .. 2023-06-01  Guangzhou
  2023-06-01 .. 2024-01-05  Beijing
  2024-01-05 .. 2024-02-01  Shanghai
  2024-02-01 .. 2024-06-01  Berlin
  2024-06-01 .. open        Shanghai

as of 2023-08-01 -> Beijing        current (2024-03-01) -> Berlin
11 model calls, 0 judge fallbacks, 5867 tokens in / 768 out, 6 memories, 0 deletions
```

然后是读取端，端到端（`scripts/ask.py`）。同一个存储，四个问题指向四个不同的时刻——每个时刻都
是从问题的措辞解析出来的，不是硬编码的日期——由 DeepSeek 分别从装配后的上下文和把所有已存值
朴素倾倒的文本作答：

```
question                                   resolved      expected     assembled  naive
Where do I live now?                       2024-03-01    Berlin       OK         XX
Where did I live in August 2023?           2023-08-15    Beijing      OK         XX
Where will I live in July 2024?            2024-07-15    Shanghai     OK         XX
Which city was I in during December 2021?  2021-12-15    I don't know OK         OK

assembled 4/4   naive 1/4
```

朴素倾倒就是所有存过的值、不带日期，也就是只追加的记忆层交给模型的东西。它在三个可答问题上
全部弃答：五条互相矛盾的居住地值、没有区间，根本没有可推理的依据。装配后的上下文答对了三个，
并且在那个真正无解的问题上仍然弃答。

这里一句话产生了两个有界事实——逗留和回归——模型从"until June, then back to Shanghai"推断出
了两个日期。流水线里没有任何地方特判这种措辞；抽取器输出了 `valid_to` 和 `valid_from`，判官看到
同一槽位上两条矛盾的断言，存储做了算术。

两个只有真实流量才暴露出来的 prompt 缺陷，现在都已修复并被测试钉住：

1. 抽取器为"moving to Beijing in June"发明了一个 `planned residence` 属性。因为计划活在自己的
   槽位里，没有任何东西会取代它，于是一个 2023 年 6 月就过期的计划，在 2024 年 3 月仍被报告为
   当前状态——正是这个项目存在要防止的过期事实。修复方式是让抽取器保留自然的属性、把
   `valid_from` 设为宣布的日期；存储已有的排序逻辑随后就会安排这次转变。
2. 第一个修复矫枉过正：告诉模型只输出*即将*生效的值，丢掉了当前值，于是"2023 年 3 月我住在哪"
   变得无法回答。现在指令要求两个值都给出、各自带自己的 `valid_from`，而无论哪个先到都是安全的，
   因为回填分支会钳制后到的那个。

回归测试：`test_future_change_is_scheduled_on_the_same_attribute`。

## 它长什么样

`scripts/demo.py` 离线跑完整条流水线（脚本化的模型，不需要 API key）。四轮用户输入、三次搬迁、
一次重复陈述：

```
2023-01-01  [t1]  I live in Guangzhou.
    -> write user::residence: 'Guangzhou' (insert=1, supersede=0)
2023-06-01  [t2]  I just moved to Beijing.
    -> write user::residence: 'Beijing'   (insert=1, supersede=1)
2024-01-01  [t3]  I'm in Shanghai now.
    -> write user::residence: 'Shanghai'  (insert=1, supersede=1)

timeline for user::residence
  2023-01-01 .. 2023-06-01  Guangzhou  confidence=0.80  (closed)
  2023-06-01 .. 2024-01-01  Beijing    confidence=0.85  (closed)
  2024-01-01 .. open        Shanghai   confidence=0.90

current state
  user::residence = 'Shanghai'

as of 2023-08-01
  user::residence = 'Beijing'

re-stating the same fact (idempotence)
    -> 0 insert(s), 0 supersede(s)
```

四条记忆，零行被删除，而 2023 年的答案依然可以取回。

## 目录结构

```
src/chronomem/models.py         Memory / CandidateFact, interval membership
src/chronomem/slots.py          slot addressing, predicate synonym folding
src/chronomem/conflict.py       relation -> mutation plan, four resolution branches
src/chronomem/store.py          store contract, in-memory impl, invariants, decay policy
src/chronomem/pg_store.py       Postgres impl on the same contract
src/chronomem/retrieval.py      current / as_of / timeline
src/chronomem/temporal.py       question -> instant: rules, model fallback, guards
src/chronomem/context.py        prompt assembly: budget, precision, reference time
src/chronomem/mcp_server.py     MCP stdio server: JSON-RPC, tools, JSON persistence
src/chronomem/extract.py        turn -> CandidateFacts, validated and capped
src/chronomem/judge.py          relation classification, LLM + rule-based + fallback
src/chronomem/llm.py            dependency-free OpenAI-compatible chat adapter
src/chronomem/writer.py         orchestration: lookup -> judge -> plan -> apply
src/chronomem/schema.sql        Postgres schema: GIST exclusion, GIN tsvector, cosine fn
src/chronomem/schema_pgvector.sql  optional pgvector / HNSW upgrade
scripts/demo.py                 offline pipeline walkthrough, no API key needed
scripts/live.py                 same pipeline against a real model
scripts/ask.py                  end to end: assemble context, ask, score answers
scripts/bench.py                knowledge-update benchmark, deterministic
```

## 运行

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv -e '.[dev,postgres]'

# 只用内存实现
.venv/Scripts/python -m pytest

# 两个后端：指向一个已经应用了 schema.sql 的数据库
$env:CHRONOMEM_TEST_DSN = 'postgresql://user:pass@localhost:5432/chronomem_test'
.venv/Scripts/python -m pytest
```

应用 schema：

```bash
psql -d chronomem_test -v ON_ERROR_STOP=1 -f src/chronomem/schema.sql
```

只有当设置了 `CHRONOMEM_TEST_DSN` 时，契约测试才会跑在 Postgres 上，所以套件离线也能用。
每个测试都会先清空表，所以永远指向一个一次性的数据库。
