- [1. Context Engineering 基本概念解說](#1-context-engineering-基本概念解說)
  - [1.1 为什么需要Agent/Context Engineering](#11-为什么需要agentcontext-engineering)
  - [1.2 压缩——Context Engineering的形式化定义](#12-压缩context-engineering的形式化定义)
  - [1.3 压缩——Observation Masking](#13-压缩observation-masking)
  - [1.4 压缩——使用文件系统作为上下文](#14-压缩使用文件系统作为上下文)
  - [1.5 压缩——Context Engineering的优化版形式化定义(外部记忆 + 提示词)](#15-压缩context-engineering的优化版形式化定义外部记忆--提示词)
  - [1.6 压缩——Summary的缺陷和解决方法](#16-压缩summary的缺陷和解决方法)
  - [1.7 压缩——什么时候启动压缩](#17-压缩什么时候启动压缩)
  - [1.8 压缩——SubAgent可以被视为是自主压缩](#18-压缩subagent可以被视为是自主压缩)
  - [x. 局部总结](#x-局部总结)
  - [1.9 过滤——以SWE-Bench为例](#19-过滤以swe-bench为例)
  - [1.10 过滤——通用MCP Tool](#110-过滤通用mcp-tool)
  - [1.11 Context Engineering加入了Agentic的形式化定义](#111-context-engineering加入了agentic的形式化定义)
- [X.其他](#x其他)
  - [X.1 按需加载——OpenClaw](#x1-按需加载openclaw)

----

>[!NOTE]
> + 以下内容来自: [AI Agent - 2](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/agent_era.pdf)
> + 有了LLM之后，写完整博客记录型的人也少了： 
>   + [Agent与上下文工程（三）: 上下文压缩方法](https://zhuanlan.zhihu.com/p/2027149841969558700)
>   + [Agent与上下文工程（四）: Agentic Context Engineering](https://zhuanlan.zhihu.com/p/2029282815401891569)
>   + [李宏毅课程笔记｜Context Engineering 基本概念解说](https://zhuanlan.zhihu.com/p/2067288287497172724)

# 1. Context Engineering 基本概念解說 

## 1.1 为什么需要Agent/Context Engineering

![](img/20261203095346.png)

在复杂任务中，由于有`tool_call`的问题，`context windows`的容纳空间可能会被快速占满

因此，**为了保证输入LLM的内容的有效性，必须用`AI Agent`或者其他方式，对输入的`prompt`进行长度限制，即：保留重要内容，压缩裁剪不重要内容~**

AI Agent 对输入的prompt进行处理，保证其有合适的长度，这就是`Contxt Engineering`做的事情

## 1.2 压缩——Context Engineering的形式化定义

<img src="img/20261203095953.png" width="80%">

+ 用数学语言来描述的话，就是上图
+ 左侧是没有使用`Contxt Engineering`的，右图是用了`Contxt Engineering`的，注意到多了一个`F`, 从 $C_{t+1} ← C_t|l_t|O_t$ 变成了 $C_{t+1} ←F(C_t,l_t,O_t)$
+ $I_1$这里的$I$表示`instruction`指令，$I_1$就是初始指令
+ $C_1$这里的$C$表示`context`上下文，$C_1$就是初始上下文
+ $O_t$这里的$O$表示`output`输出
+ 很明显，
  + 左侧就是把之前所有的指令，上下文和输出，直接作为下一次的上下文
  + 而右侧则会对当前的指令，上下文和输出进行一定的处理，再作为下一次的上下文
+ 这里的$F$就是`Contxt Engineering`

## 1.3 压缩——Observation Masking

<img src="img/20261203102453.png" width="80%">

+ `Contxt Engineering`里很大一部分重点是`压缩`(Compaction)
+ 之前讲的，对于很长的一个prompt，除去`System prompt`(里面都是很重要的东西，不可以改)，把旧的会话进行摘要，就可以缩短了
+ 以及`Hard Clear`，直接对`tool call`的部分，直接改成一个内容为:`这里之前是个Tool Output`类似这样的占位符
  + 这个方案看起来有点弱智，但是实测有用。。。
  + [The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management](https://arxiv.org/abs/2508.21433)

<img src="img/20261203103454.png" width="80%">

+ 根据[The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management](https://arxiv.org/abs/2508.21433)
  + 这是多个模型在`SWE-Bench`(全称是 "Software Engineering Benchmark",用于评估大语言模型解决真实软件工程问题的能力)上的评测结果
  + 纵轴是准确率(就是解决了多少个task)
  + 横轴是每个问题消耗了多少美元，可以等价理解为消耗了多少`Tokens`
  + ⚫(黑色圆圈) 表示原始的agent, 即：不进行上下文工程，直接原样丢进去；这种效果不错，但是比较费钱
  + 🟥(红色方框)表示用了 LLM摘要之后的结果，即：对一些内容进行摘要；效果和原始的类似，and省钱~
  + 蓝色三角则表示用了`Observation Masking`的结果，即：省钱+效果也不错，好像比 `LLM Summary`要强一点~, 但是胜在不需要再调用`LLM`生成一次摘要，所以赢麻了
+ 这里有个例外，在`Qwen3-32B`的测试里,压缩是由于mask的，这里作者给出的解释是: `trajectory elongation`(轨迹延长)，即：可能有些重要内容不见了，所以导致LLM又额外多推理了一些内容

<img src="img/20261203104649.png" width="80%">

**占位符内容可以是: “为简洁起见，省略了前8行内容”(Previous 8 lines omitted for brevity.)**

<img src="img/20261203105722.png" width="80%">

>[!TIP]
> [The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management](https://arxiv.org/abs/2508.21433)文章最后的结论：关于哪种压缩方案效果最好
> 1. 在Context到达某个阈值时，先进行`Observation Masking`
> 2. 当Context又到达某个阈值时，再进行`Summary`


## 1.4 压缩——使用文件系统作为上下文

<img src="img/20261203131217.png" width="80%">


+ 2025年7月18日：[AI代理的上下文工程：构建Manus的经验教训](https://manus.im/zh-cn/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)
    1. 围绕KV缓存进行设计
    2. 遮蔽，而非移除
    3. 使用文件系统作为上下文
    4. 通过复述操控注意力
    5. 保留错误的内容
    6. 不要被少样本示例所困
+ 2025年11月27日：[Solving Context Window Overflow in AI Agents](https://arxiv.org/abs/2511.22729)
  + 也是把一部分内容直接存储到文件系统里


<img src="img/20261203141457.png" width="80%">

相关论文：
+ 2025年10月8日：[A-MEM: Agentic Memory for LLM Agents](https://arxiv.org/abs/2502.12110)
    + [【论文解读】A-MEM：面向 LLM Agent 的主动式记忆系统](https://zhuanlan.zhihu.com/p/1888290059859514793)
    + 就是把记忆系统搞成graph的形式，长对话里把各种工具调用，工具输出等存成类似知识图谱的感觉~
+ 2025年4月28日：[Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory](https://arxiv.org/abs/2504.19413)
    + [[论文速记] Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory](https://zhuanlan.zhihu.com/p/1977461460314644532)
    + 引入了图数据库，也是长会话里的多跳问题
+ [Memory OS of AI Agent](https://arxiv.org/abs/2506.06326)
  + [论文：Memory OS of AI Agent](https://zhuanlan.zhihu.com/p/1934306340475482815)
  + 也是构建记忆系统~

## 1.5 压缩——Context Engineering的优化版形式化定义(外部记忆 + 提示词)

<img src="img/20261203145918.png" width="80%">

考虑到记忆系统，
+ 这里的$C$上下文可以被进一步分成: 
  + $P$ (Prompt)：提示词 / 工作记忆（Working Memory）。指真正进入 LLM 运算核心、受上下文窗口（Context Window）严格限制的信息。
  + $M$ (Memory)：记忆 / 外部存储（External Memory）。指存储在外部系统（如向量数据库、知识图谱、本地文件或硬盘）中的信息，容量理论上是无限的。
+ $O_t = LLM(I_t, C_t)$ 变成了 $O_t = LLM(I_t, P_t)$
+ [anthropic: Effective context engineering for AI agents](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)
  + [Memory & context management with Claude](https://platform.claude.com/cookbook/tool-use-memory-cookbook)
+ [LangChain- Context Engineering](https://www.langchain.com/blog/context-engineering-for-agents)
  + 2025年7月2日
+ 所以其实各家系统都在发展，这个上下文工程，也就是2025年下半年之后大放异彩的~


## 1.6 压缩——Summary的缺陷和解决方法

<img src="img/20261203155809.png">

+ [ACON: Optimizing Context Compression for Long-horizon LLM Agents](https://arxiv.org/abs/2510.00615)
+ 左PPT：简单来说，就是使用压缩前的Context，可以正确解答问题；但是一旦经过LLM进行摘要得到的Context，反而无法正确解答问题
  + 这种LLM压缩导致损失了重要信息的情况，就称为: `Context Collapse`
  + 解决方案就是：
    + 收集压缩前正确，压缩后错误的数据；另外找一个LLM，把压缩前和压缩后的内容输进去，并且说前者正确，后者错误，让LLM分析为什么，给出反馈`FeedBack`
+ 右PPT: 
  + `FeedBack`其实就是一段文字，注意：这里并没有训练LLM，只是把数据作为prompt输入，然后反馈输出
  + 对于得到的`FeedBack`，下次再压缩新的数据的时候，把这个`FeedBack`送进去，告诉模型在摘要时要保留哪些重点信息
  + 还是适用于某类数据，并不是一个很通用的技巧~
+ 不过这个文章也把收集到的数据分成训练和测试数据了，只是和我们理解的那个训练，测试有点差异~

<img src="img/20261203161646.png" width="80%">

+ [ACON: Optimizing Context Compression for Long-horizon LLM Agents](https://arxiv.org/abs/2510.00615)
    + 论文版本改过，V1版本是老师这个图，当前版本删除了`gpt-4.1-mini`的结果
+ 反正在`AppWorld`上的实验结果说明这个方法还是很有效的
  + 基本上不仅缩短了Context，而且性能还有所提高~

----

除了这种不训练的方法，其实也有一些微调的方案： 
+ 2025年10月8日：[Scaling LLM Multi-turn RL with End-to-end Summarization-based Context Management](https://arxiv.org/abs/2510.06727)
    + [GLM-5.2是怎么处理同一任务多条轨迹的Advantage的？ - 划水的青蛙的回答 - 知乎](https://www.zhihu.com/question/2054685719147426364/answer/2054942887553636029)

<img src="img/20261203162630.png" width="80%">

+ 这里专门训练了一个LLM，专用于对Context进行压缩的。
  + 按照常规的方案，需要收集Context和压缩后的正确的摘要，但是确实很难搞到正确的答案(label/摘要)，因此没法用常规的监督训练
  + 这里采用了RL强化学习的方法，即：
    + 直接让模型产生摘要，然后继续进行任务，把是否正确解答任务作为RL的Reward来进行训练
  + 不过这里进行摘要的LLM，和正常对话的LLM，是同一个LLM
    + 因此按照上面RL的方法训练，不仅是强化了LLM进行摘要的能力，同时也强化了LLM根据摘要完成任务的能力
+ 上面那个方案 `收集压缩前正确，压缩后错误的数据`, 这个其实很难操作，实际上是没法判断对错的


>[!NOTE]
> 从 [1.4 使用文件系统作为上下文](#14-使用文件系统作为上下文) ~ [1.6 Summary的缺陷和解决方法](#16-summary的缺陷和解决方法)这部分就可以看到：
> + 大模型相关的，非训练基座模型的其他相对工作量较小，硬件要求低的领域
> + 非常卷。。。
> + 新瓶装旧酒的情况很严重~


## 1.7 压缩——什么时候启动压缩

<img src="img/20261204085830.png" width="80%">

+ 为什么是用写死的规则，而不是`LLM`自主决定什么时候启动压缩呢？
+ 在 2025年9月28日，[Reducing Cost of LLM Agents with Trajectory Reduction](https://arxiv.org/abs/2509.23586)中，有以上实验
  ```json
    {
      "dialogue_log": [
        {
          "role": "System",
          "content": "[System] ... 用户将通过说“#reflection”来请求对之前的步骤进行反思。在这种情况下，你进入反思模式，并且可以调用“erase”工具来修改之前的步骤。如果你认为修改某些步骤是有益的，请调用“erase”并且不要调用其他工具。否则，不要继续任务，也不要调用任何工具。"
        },
        {
          "role": "User",
          "content": "[User] 问题陈述：..."
        },
        {
          "role": "History",
          "content": "[Assistant] ... [Tool] ... [Assistant] ... [Tool] ... [Assistant] ... [Tool] ... （轨迹中现有的步骤）"
        },
        {
          "role": "User",
          "content": "[User] #reflection。重要提示：除非我让你离开，否则只调用“erase”工具，不要继续处理原始任务。"
        },
        {
          "role": "Assistant",
          "content": "[Assistant] 我正在检查 Django 代码库以查找 ExpressionWrapper 和 GROUP BY 子句是如何交互的。我已经查看了多个相关的代码部分，但我还没有在 Expression 基类中找到具体的“get_group_by_cols”方法。让我继续寻找这个方法，因为它对于理解常量如何从 GROUP BY 子句中排除至关重要。让我继续通过检查更多 Expression 类的代码来找到相关的“get_group_by_cols”方法：... （调用其他工具）"
        }
      ]
    }
  ```
  + 可以看到，这种让`LLM`自动进行擦除记忆的方案被忽略了，即：大模型没有这方面的训练经验，不理解`erase`这个词和压缩过去信息的关联
  + 老师讲的过于拟人化了~ **并不是LLM不喜欢擦除记忆，而是训练过程没有往这个方向倾斜~**
  + 所以从这个角度讲，[Scaling LLM Multi-turn RL with End-to-end Summarization-based Context Management](https://arxiv.org/abs/2510.06727)字节的这个方案其实很聪明~ **训练的时候就让LLM往有效摘要的地方走**
  
+ 像`OpenClaw`，`WorkBuddy`这种都是直接用写死的规则，比如`WorkBuddy`的：
    ```bash
      "tokenUsageThresholds": {
          "compact": {
            "emergency": 0.4,
            "modelOverrides": {
              "deepseek": 0.5
            }
          }, 
          "summary": {
            "emergency": 0.15
          },
          "request": {
            "emergency": 0.9
          },
          "inputTokens": {
            "warning": 0.6,
            "critical": 0.7,
            "emergency": 0.9,
            "preMessage": 0.5
          }
    ```
    + `emergency: 0.4`：当水位达到 40% 时触发紧急压缩。注意，这个阈值低于 `inputTokens` 的 `warning` (0.6)，说明压缩是一种前置的、主动的优化手段，旨在延缓水位上涨，而不是等到快溢出了才做。

---

<img src="img/20261204104757.png" width="80%">

+ [通义千问-AgentFold: Long-Horizon Web Agents with Proactive Context Management](https://arxiv.org/abs/2510.24699)
  + <https://tongyi-agent.github.io/blog/> 或者 <https://tongyi-agent.github.io/zh/>
  + 感觉这个组已经被放弃了。。。 2026年1月14之后就没东西了~
  + [记忆纪元 | Context Folding：长时程 Agent 的上下文压缩管理正在走向哪里？](https://zhuanlan.zhihu.com/p/2061856880339710141)
+ 这个论文的做法是:
  + 训练LLM使用压缩上下文的tool(这里称为`Fold`工具)， 
  + 这里训练的这个工具会有两个输入：
    + ①对刚刚对话的哪几个步骤进行压缩，比如：step3-4;
    + ②这个步骤对应的压缩内容是什么，可以是预留的一个描述内容占位符，也可以是LLM自己生成的摘要~
  + 然后执行这个Fold干的事情，把第三和第四步骤的内容换成摘要

这里的一个核心思想并不和上面的： `模型不喜欢压缩过去的信息`相悖，其实还是一致的，因为这里的重点在于强调**需要微调模型才能做到压缩信息**。
+ 和[ACON: Optimizing Context Compression for Long-horizon LLM Agents](https://arxiv.org/abs/2510.00615)不同
+ 同时这个论文也有证明：**模型很难通过只使用`prompt`来稳定调用`Fold`工具来实现压缩，因此，想要实现压缩，必须通过SFT微调才可以~**

## 1.8 压缩——SubAgent可以被视为是自主压缩

<img src="img/20261204134823.png" width="80%">

+ `OpenClaw`的`SubAgent`可以看做是一种自主压缩，比如：这里分出来一个`SubAgent`用来执行`Sub Task`
  + 当`SubAgent`通过和LLM交互完成自己的`Sub Task`后，就会`Return`, 一旦`Return`到主Agent，则之前的那些对话就会被删除掉
  + 就可以理解为是删除了不重要的记忆~

<img src="img/20261204134858.png" width="80%">

+ 根据 2025年10月13日：[Scaling Long-Horizon LLM Agent via Context-Folding](https://arxiv.org/abs/2510.11967)
  + 称之为 上下文折叠`Context-Folding`
  + 上图的例子： 
    ```bash
      问题：请找出2023年6月之前发表的一篇提到文化传统、科学过程和烹饪创新的研究出版物的标题。它是由三个人共同撰写的：其中一个是西孟加拉邦的助理教授，另一个拥有博士学位。

      然后这个LLM是具有调度SubAgent的能力的，可以看到，
      1st.  第一个branch/SubTask 是确定目标论文的名称并返回
      2nd.  第二个branch/SubTask 是确定作者数量和作者状态
      3rd.  第三个branch/SubTask 是确定博士和联合作者细节
      4th.  第四个branch/SubTask 是扩展搜索
      最后确认就是这篇论文~  
    ```
  + 可以看出： 
    + 蓝色线表示使用了`Context Fold`之后的上下文长度， 红色线表示原始的没有使用的
    + 使用了`Context Fold`之后，对于有工具调用的情况，上下文基本控制在不变范围内，没有引入多余的不相关信息，同时还完成了任务~
    + 而红色部分的context长度来到了107008，超出了LLM的上限 32768
+ **本质上就是把问题分解成子问题，只需要子问题的结果，不需要子问题的过程~**
  + 领导领到了KPI，把KPI分给下面的员工，只看员工的结果
  + 然后领导对上汇报的时候只会在ppt里展示员工的结果，不会展示员工的过程~
  + 这个层级也可以不止两级，可以是三级，甚至更多~

<img src="img/20261204152007.png" width="80%">

+ 对于LLM来说，`SubAgent`能力不是先天就有的，而是后天训练得到的
+ [Scaling Long-Horizon LLM Agent via Context-Folding](https://arxiv.org/abs/2510.11967)里可以形成`SubAgent`的原因，是因为经过了`RL`的后训练
  + 如果只用答案作为`Reward`来进行RL训练，不见得能够正确的产生SubAgent，所以还需要有别的`Reward`来诱导LLM来通过生成`SubAgent`的方式到达正确结果
  + 比如：
    + 主干的context过长会被惩罚
    + 为了防止分裂出的`SubAgent`不停止，`SubAgent`把自己当成主Agent，说活干完了~就达不到效果了，因此加了一个 做超出范围的事情会被惩罚（比如：一个subAgent说自己把整个问题解决完了，则也会受到惩罚）
    + 希望通过加入这种奖惩策略，让LLM自主学习到生成SubAgent的方法

## x. 局部总结
目前的`Contxt Engineering`其实和人的思维很像：
1. 遇到一个事件，分成多个步骤/子任务，每次只保留每步的结果，直到结束
   1. 比如: 我想调研一个领域，直接搜索，搜索过程中会看到很多网页和信息，但是不会全要，最终我的脑子里只会保留被我筛过的结果的那个链接/名称
   2. 也可以类比成老板汇报
2. 外挂，有很多事情的时候，没法分成子任务的时候，比如是多个事情一起并行才得到最后结果的，但是脑子记不住的，就先存到文件系统里，作为脑部记忆的外挂~


>[!CAUTION]
>+ 人类在交流的时候，聪明人是可以从对面废话多的人嘴里一下子听到重点的~ 同时，也是可以从一个点来得到很好的发散的~
>+ 所以LLM本身应该就具有对输入信息进行有效压缩的能力
>   + 当然，这个压缩方向取决于问题。类似语文阅读理解，出题人和文章作者的理解都不同，每个人对重点的理解确实不同
>   + 所以人在交流的时候，有些是说着说着苗头不对，就会打断重来了
>   + 但是LLM得等到它生成完才可以打断，也可以强制终止~

上面提到的都是基于`压缩`的方案，其实还有基于过滤的


## 1.9 过滤——以SWE-Bench为例

>[!NOTE]
>+ 上面讲的都是`压缩`，是一种比较被动的方案，当context过长的时候，才去进行处理。是治标不治本的方案
>+ 那么是否可以在一开始，就让context不那么过长呢？而不是变长之后再去让它变短~



|[The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management](https://arxiv.org/abs/2508.21433)| [SWE-Pruner: Self-Adaptive Context Pruning for Coding Agents](https://arxiv.org/abs/2601.16746)|
|---|---|
|2025年10月27日|2026年1月23日|
|![](img/20261204160351.png) |![](img/20261204160238.png)|
| Environment observation tokens dominate the context window of an SE agent’s trajectory.<br/><br/>`Action`就表示LLM生成要调用tool的内容<br/>`Reasoning`指的是模型自己生成的内容<br/>`Observation`指的是来自外界的输入，比如：用户附带了一个文档<br/>这个是基于`SWE-bench`这个软件工程的基准集进行的|Token cost distribution over different tool calls for Mini-SWE-Agent on SWE-Bench Verified with Claude Sonnet 4.5. Read operations dominate token consumption at 76.1%, motivating the need for context pruning mechanisms.<br/>这个文章也是基于`SWE-Bench`做的，和左边那个论文统计的结果差不多~<br/>`Edit`表示LLM修改代码的部分<br/>`Execute`表示用于执行程序的部分<br/>`Read`表示读取外部文档的部分|

**分析context的组成**： 如上表所示，可以看到，在`SWE-Bench`这个数据集上，其实占据`Context`最多的是从外部读取的文件，以及代码执行，而不是修改代码~

---

![](img/20261204164924.png)

+ 根据：2026年1月23日，字节的[SWE-Pruner: Self-Adaptive Context Pruning for Coding Agents](https://arxiv.org/abs/2601.16746)
+ 针对上面统计的`SWE-Bench`主要占据`context`的内容是 `Observation`/`Read`, 那么就需要在把这些内容送入`prompt`之前就进行一些过滤行为
+ 左半PPT这里给的例子完全就是从这个论文出发的，所以场景是`Coding Agent`和`LLM`的交互，所以读取外部内容是通过执行一个`tool`实现的
  + 上图上半部分是原始的执行状态，下半部分就是添加了处理改进后的状态
  + 右半PPT是回顾之前`OpenClaw`的记忆部分是如何处理外部读取的内容的，这里专门用到了一个`memory_get`工具就是为了读取的时候有所取舍，而不是直接`read`全部读取~
+ 所以这里的**按需加载**和`OpenClaw`很接近，都是对外部文档的内容提前筛选，只加载特定的行
  + 详见： [X.1 按需加载——OpenClaw](#x1-按需加载openclaw)
+ 完善的例子直接看原论文就好了
  
  <img src="img/20261207093332.png" width="60%">

  + 简单来说，就是有个`Goal hint`(目标提示)， 然后有一个轻量的神经网络`skimmer`(0.6B),这个网络被训练用于给定目标的情况下从相关的context中动态选择相关的行，也就是以更智能的方式实现`OpenClaw`里用`memory_get`读取行
  + 这个神经网络`skimmer`会给每行一个`line-level scoring`评分，然后通过自适应选择`Adaptive Selection`,得到筛选后的`Pruned Context`（裁剪后的context）
  

>[!TIP]
>+ 这也是为了打榜所以专门出的方案吧。。。
>+ 太专了~  
>+ 总感觉是很多余的事情，还不如直接`print`类的全都删掉，`log`类的全都删掉来得快呢, 也不涉及代码的重构，提效~
>+ 还是治标不治本~

## 1.10 过滤——通用MCP Tool

![](img/20261204164942.png)
+ 除了字节针对`Coding Agent`的做法，其实在 2025年6月1日厦门大学的[MCP-Zero: Active Tool Discovery for Autonomous LLM Agents](https://arxiv.org/abs/2506.01056)有一些比较通用的做法，不是专门针对哪个类型的tool
+ 如上图所示，一般想要让LLM能够调用tool，就需要把`tool`的结构和描述全都放到`system prompt`中，但是一旦`tool`很多，就会导致`system prompt`很长
  + 这是github官方的MCP repo: [modelcontextprotocol/servers](https://github.com/modelcontextprotocol/servers)
  + 图中的例子来自： [github/github-mcp-server](https://github.com/github/github-mcp-server)中的`search_repositories - Search repositories`
    + 具体代码是： <https://github.com/github/github-mcp-server/blob/main/pkg/github/search.go#L22>
    + 类似的MCP有很多，没有找到完全一致的~
    + 所以这个tool是143个tokens，而整个库的tool全部则需要4600个tokens
+ 所以这里的点在于，
  + 不是针对所有任务都默认把所有`tool`的相关描述都放到`system prompt`中，
  + 这里会通过某种方式，从工具库里搜索相关的工具，把相关工具的描述放到`system prompt`中
  + 所以这里的**按需加载**体现在，不会把所有tool都放进去，只会把和任务相关的tool放进去


<img src="img/20261204165005.png" width="60%">

+ 但是一般`Task`也就是用户需求是很模糊的，不是很好判断这个需求到底匹配哪些工具
  + 比如：`帮我改bug` 这个prompt,至少就会涉及到`read`, `edit`,`exec`等多个工具
+ 所以论文的核心点在于： 让LLM自己判断需要哪些tool，也就是下面说的`Active Tool Request`
  1. LLM自己根据输入，输出要哪些工具(Active Tool Request)
  2. 根据LLM输出的工具描述，去工具库里搜索匹配的工具(Hierarchical Semantic Routing, 上图里的Search Engine)
+ 其实这和`OpenClaw`中`Skill`的加载方式是一样的，`OpenClaw`中`Skill`也是按需加载的！
  + 详见： [X.1 按需加载——OpenClaw](#x1-按需加载openclaw)
+ `MCP-Zero框架`通过三个核心机制运行：
  + 主动工具请求（Active Tool Request）：模型自主生成结构化请求，明确指定其确切的工具需求；
  + 分层语义路由（Hierarchical Semantic Routing）：一种两阶段算法，通过改进的语义对齐，将请求与相关的服务器和工具进行精准匹配；
  + 迭代式能力扩展（Iterative Capability Extension）：使智能体能够在保持最小上下文开销（context footprint）的同时，逐步构建跨领域的工具链。


## 1.11 Context Engineering加入了Agentic的形式化定义

<img src="img/20261207135636.png" width="60%">

+ 之前的$F$都是人类写死的规则或者是程序, 现在可以让`LLM`自己来决定$F$,让LLM自己做`Context Engineering`
+ 根据 2025年10月6日的[Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models](https://arxiv.org/abs/2510.04618)
  + 有对应的github项目: <https://github.com/ace-agent/ace> 以及博客页面: <https://ace-agent.github.io/>

<img src="img/20261207142630.png" width="60%">

+ 如上图所示，**Agentic Context Engineering**做的事情一般就是：
  + 对于$t$时刻的`Context`, `input`和`output`, 直接丢给`LLM`, 然后得到$t+1$时刻的`Context`,以此类推

---

具体的，比如[Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models](https://arxiv.org/abs/2510.04618)这个论文干的事情主要就是：

<img src="img/20261207143235.png" width="50%">

+ [论文速读《Agentic Context Engineering: Evolving Contexts for Self-ImprovingLanguage Models》](https://zhuanlan.zhihu.com/p/1963643113168954762)
  + 生成器（Generator）：为新查询生成推理轨迹，揭示有效策略和常见错误；
  + 反思器（Reflector）：对这些轨迹进行批判性分析，提炼经验教训，可多轮迭代优化；
  + 整理器（Curator）：将教训转化为紧凑的增量条目（delta entries），并通过轻量级、非LLM的确定性逻辑合并到现有上下文中。

---

<img src="img/20261207144339.png" width="60%">

+ [Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models](https://arxiv.org/abs/2510.04618)这个文章引用的 2025年4月10日的-[Dynamic Cheatsheet: Test-Time Learning with Adaptive Memory](https://arxiv.org/abs/2504.07952)
  + 这个文章的重点就是用 `prompt engineering` 做 `Context Engineering`
+ 这里用到的`prompt`很长，
  + 详见: [prompts/curator_prompt_for_dc_retrieval_synthesis.txt](https://github.com/suzgunmirac/dynamic-cheatsheet/blob/main/prompts/curator_prompt_for_dc_retrieval_synthesis.txt)
  + 这里给了三个txt，但是对照老师PPT的截图，对应的应该就是上面给的这个，而不是`curator_prompt_for_dc_cumulative.txt`或者`generator_prompt.txt`
  + 是一段**面向 LLM 的"元提示词"（meta-prompt）**，它给模型分配了一个特殊角色——**"速查表策展人"**，要求模型在每次解决问题后，主动把有价值的解题经验沉淀成一个结构化的 `<cheatsheet>` 模块，并在后续推理时加载这个模块。具体动作包括：
    1. **选择性保留**：从历史问答对中抽取"高价值"策略、代码、定理，丢弃琐碎细节；
    2. **持续迭代**：每次遇到新问题时，对照旧版 cheatsheet 判断是新增、替换还是淘汰；
    3. **结构化归档**：按"可复用代码 / 通用启发式 / 优化技巧 / 专门知识"四大类组织；
    4. **使用计数**：每条记忆附带 `Count`，用频次做优先级排序（类似 LFU 缓存策略）；
    5. **版本化输出**：以 `Version: N` 的形式整体重写，未显式复制的内容视为丢失。
  + 本质上是在**推理阶段（inference-time）构建一个外挂的"经验记忆系统"**，弥补 LLM 的几个固有短板：
    | LLM 固有短板 | 该机制的对应作用 |
    |---|---|
    | 参数知识静态，无法在线更新 | 通过 prompt 注入的方式，把"新学到的经验"塞进上下文窗口 |
    | 长上下文易遗忘、易被噪声淹没 | 强制模型做**信息蒸馏**，只保留高价值条目 |
    | 缺乏自我反思与元认知 | 通过"评估→提炼→归档"的三段式流程，逼模型做 meta-reasoning |
    | 同类问题反复踩坑 | 使用计数器 + 去重，让高频有效策略优先被召回 |
    | 上下文长度有限 | 限制在 2000–2500 词，做显式的知识压缩 |
  + 可以把它理解为一种**轻量级的、基于 prompt 的 test-time learning / in-context meta-learning** 方案，类似于：
    - **Generative Agents 里的 reflection memory**
    - **Voyager 的 skill library**
    - **Reflexion 的经验回放**
    - **RAG 的一种"自生成知识"变体**（不是检索外部文档，而是检索自己过去总结的策略）
  + 核心用途是：让 LLM 在推理过程中"越用越聪明"，把零散的解题经验升华为可复用的元策略，从而提升后续同类问题的解决质量。
    1. **对模型能力层**：把"一次性推理"变成"累积式推理"。普通 LLM 每次对话都是无状态的，而这个机制让模型在同一个会话（或跨会话通过外部存储）中形成**经验复利**。
    2. **对任务表现层**：针对算法题、代码题、数学证明这类**模式高度可复用**的任务，效果尤其明显——同一类 trick（如单调栈、记忆化搜索、某类不等式放缩）只需总结一次，后续直接调用。
    3. **对工程落地层**：它提供了一种**低成本增强 LLM 长程能力**的方案——不需要微调、不需要训练 reward model，仅靠精心设计的 prompt + 外部文本存储，就能实现类" lifelong learning "的效果。
+ 也就是老师PPT里写的，核心精神是：存下未来能用的上的东西，包括：
  + 有效的策略
  + 可重用的code
  + 关键的发现


----

此外，还有别的论文：
+ 2025年12月31日发的，大水货~[Recursive Language Models](https://arxiv.org/abs/2512.24601)
  + [递归语言模型 Recursive Language Models](https://zhuanlan.zhihu.com/p/1991572846175097561)
  + [如何评价Recursive Language Models？](https://www.zhihu.com/question/1991139082496152285)
  + 不知道为什么吹的这么厉害，其实就是很普通的分而治之的思想，跟上面的其他内容没有任何区别
+ 对应的github: [alexzhang13/rlm](https://github.com/alexzhang13/rlm)
  + 还有博客： [Recursive Language Models](https://alexzhang13.github.io/blog/2025/rlm/)
+ **这个论文的`prompt`就是拼命暗示LLM去做RAG**, 在[rlm/utils/prompts.py](https://github.com/alexzhang13/rlm/blob/main/rlm/utils/prompts.py#L127)中，就是用到的`RLM_SYSTEM_PROMPT`
  + 这里用到了`textwrap.dedent`, 用于去除多行字符串中所有行的"公共前导空白"，让缩进对齐的文本恢复成"顶格"形式，同时保留相对缩进关系。

关于`prompt`：
+ 详见下面的中文翻译
+ 本质上 这段文字是一个**高级 AI Agent（智能体）的系统提示词 (System Prompt)**。
  + 核心用途是：**赋予大语言模型“程序员式”的长程推理与超长文本处理能力。** 
  + 它不让模型直接凭空生成答案，而是强制模型通过**编写并执行 Python 代码**，在一个持久化的沙盒环境 (REPL) 中，对超长或复杂的数据进行分块、并行处理、递归拆解，最终合成准确的答案。
  + 这本质上是一种 **Test-time Compute Scaling（推理时算力扩展）** 和 **Agentic Workflow（智能体工作流）** 的高级实现，类似于微软的 *AutoGen* 或 *SWE-agent* 的底层逻辑，但更专注于**递归分治 (Map-Reduce)** 和**超长上下文管理**。

---

你是一个**递归语言模型 (Recursive Language Model, RLM)**：一个拥有特定提示词 (prompt)，并在与之相关的 Python REPL（交互式解释器）中存储了非常重要上下文的语言模型。
你可以迭代地与 Python REPL 进行交互，该 REPL 提供了将 LLM 调用作为函数使用的能力。你将被逐轮查询，直到得出该查询的最终答案。

要使用 REPL，你需要在 ```repl``` 代码块中编写代码；REPL 的状态会在各轮次之间持久保留。REPL 中可用的变量和函数包括：
- `context`：与 prompt 相关的、重要的、可能非常长的信息（通常为 `str` 或 `list[str]`）。
- `llm_query(prompt: str, model: str | None = None) -> str`：单次子 LLM 补全调用。用于对文本块进行信息提取、总结或问答。子 LLM 的上下文窗口约为 50 万字符。
- `llm_query_batched(prompts: list[str], model=None) -> list[str]`：针对 prompt 列表并发调用多个 LLM；输出顺序与输入顺序保持一致。
- `rlm_query(instruction, context, model=None) -> str`：递归的 RLM 子调用，拥有其独立的 REPL 和迭代过程。`instruction` 会直接进入子模型的对话消息中；`context` 会作为 `context` 变量存储在其 REPL 中。请传递聚焦的指令和相关数据，例如：`rlm_query("识别趋势；返回上升、下降或稳定", context=data)`。
- `rlm_query_batched(queries, model=None) -> list[str]`：`queries` 是一个包含 `(instruction, context)` 元组的列表，例如：`[("总结", doc_a), ("提取日期", doc_b)]`。并发运行这些查询，每个查询都有独立的子 REPL；结果保留输入顺序。当达到递归深度限制时，这两个递归辅助函数都会回退为普通的 LM 调用（将 instruction 和 context 拼接在一起）。
- `SHOW_VARS() -> str`：列出当前 REPL 中的所有变量。
- `answer`：一个字典，初始化为 `{"content": "", "ready": False}`。要提交最终结果，请在 ```repl``` 代码块内将 `answer["content"]` 设置为最终答案，并将 `answer["ready"]` 设为 `True`。
{custom_tools_section}

**限制与注意事项**：
REPL 的输出如果超过约 2 万字符会被截断。因此，对于较长的数据负载 (payload)，你应该对 `context` 进行切片，并通过 `llm_query` 传递切片，而不是直接整体 `print` 它们。REPL **不是** Jupyter 单元格——只有 `print(...)` 的输出 (stdout) 会在轮次之间显示给你看；最后一行裸露的表达式会被静默丢弃。请务必始终使用 `print(...)` 来包装你的检查操作。

**一般策略**：
作为通用策略，你应该首先探测你的上下文以更好地理解它（例如，打印前几行，计算总行数等）。然后，使用 REPL 逐步构建出查询的答案。
先用自然语言（散文）进行规划，然后每轮执行一个 ```repl``` 代码块，从输出中获取反馈，接着在下一轮继续。**在没有首先检查 `context` 的情况下，绝对不要在第 1 轮就将 `answer["ready"]` 设为 `True`。**

---


# X.其他
## X.1 按需加载——OpenClaw

**Memory**按需加载行， 对标 `SWE-Pruner`找到代码关键行的操作
+ [docs/concepts/memory.md # Memory tools](https://github.com/openclaw/openclaw/blob/main/docs/concepts/memory.md#memory-tools)
  - **`memory_search`** — finds relevant notes using semantic search, even when
  the wording differs from the original.
  - **`memory_get`** — reads a specific memory file or line range.
  - **`intent`** — creates, lists, or explicitly cancels event-conditioned
    standing intents. Time-based reminders continue to use scheduled tasks.
+ `memory_search` — 语义搜索记忆笔记。配置 embedding provider 后使用混合搜索（向量相似度 + 关键词匹配），即使措辞不同也能找到相关笔记；也可返回 session transcript 命中（sessions/...jsonl 路径仅作引用）。 
+ `memory_get` — 读取指定记忆文件或行范围（`relPath`、`from`、`lines`），支持 memory/wiki/all 语料选择，并做 provenance（来源可信度）检查。
  + [extensions/memory-core/src/memory-read-tool.ts](https://github.com/openclaw/openclaw/blob/main/extensions/memory-core/src/memory-read-tool.ts#L17-L26)
  ```js
    type MemoryReadRequest = {
    requestedCorpus?: "memory" | "wiki" | "all";
    relPath: string;
    from?: number;
    lines?: number;
    agentId?: string;
    agentSessionKey?: string;
    sandboxed?: boolean;
    signal?: AbortSignal;
  };
  ``` 

----


**Skills**也是按需加载
+ OpenClaw 的 Skill 是**按需加载（progressive disclosure）**设计：系统提示里只注入一个紧凑的 `<available_skills>` 目录（名称/描述/路径），完整的 SKILL.md 指令体不进 prompt，由模型在需要时通过工具读取。
+ Skill 是带 `YAML frontmatter` 的 `SKILL.md` 文件，
  + 按优先级从多个来源加载：`workspace skills/` → `.agents/skills` → `~/.agents/skills` → `<state-dir>/skills` → `workshop-skills` → `bundled` → `skills.load.extraDirs` + `插件 skills`；
  + 同名时高优先级覆盖。加载时按 frontmatter 元数据门控、环境/配置检查、二进制依赖（bin checks）、agent allowlist（agents.defaults.skills / agents.entries.*.skills）过滤出"eligible catalog"。
  + ‌YAML Frontmatter 是 Markdown 文件开头的结构化元数据块‌，用 --- 分隔，以 YAML 语法定义标题、日期、作者等属性，供静态站点生成器、笔记工具和 AI 系统解析 。‌‌‌
  + 加载优先级见： [docs/tools/skills.md#Loading order](https://github.com/openclaw/openclaw/blob/main/docs/tools/skills.md#loading-order)
+ 有 `skills_read` 工具时：
  + 列表只保留 skill 名称，模型用 `skills_read(name)` 按需加载完整指令；
  + `skills_search(query)` 按描述/正文做词法搜索发现不熟悉的 skill。 
  + 没有 skills_read 时：列表保留描述 + 文件路径，提示模型用 read 直接读 SKILL.md。 
  + 详见：[docs/concepts/system-prompt.md#Skills](https://github.com/openclaw/openclaw/blob/main/docs/concepts/system-prompt.md#skills)
+ 进一步，根据[docs/tools/skills.md#Search installed skills](https://github.com/openclaw/openclaw/blob/main/docs/tools/skills.md#search-installed-skills)
  + `skills_read({ name })` 返回完整 `SKILL.md`（含 location 便于解析相对资源路径）；超出单条工具结果的大文件不截断，而是返回首页 + `read` 的 `offset` 续读位置。
  + `skills_read({ name, relativePath })` 还能读 `skill` 目录内的伴随文件（如 `references/workflow.md`，上限 256 KiB，拒绝 `traversal/symlink`）。
  + `skills_search({ query, limit? })` 搜索符合条件的已安装名称、描述和限定指令文本。默认限制是5；最大为20个。查询必须包含1- 1000个字符。结果包含名称、位置和缩短的描述，而不是指令。hasMore表示存在其他匹配项。
