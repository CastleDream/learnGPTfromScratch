- [1. Context Engineering 基本概念解說](#1-context-engineering-基本概念解說)
  - [1.1 为什么需要Agent/Context Engineering](#11-为什么需要agentcontext-engineering)
  - [1.2 压缩——Context Engineering的形式化定义](#12-压缩context-engineering的形式化定义)
  - [1.3 压缩——Observation Masking](#13-压缩observation-masking)
  - [1.4 压缩——使用文件系统作为上下文](#14-压缩使用文件系统作为上下文)
  - [1.5 Context Engineering的优化版形式化定义(外部记忆 + 提示词)](#15-context-engineering的优化版形式化定义外部记忆--提示词)
  - [1.6 压缩——Summary的缺陷和解决方法](#16-压缩summary的缺陷和解决方法)
  - [1.7 压缩——什么时候启动压缩](#17-压缩什么时候启动压缩)
  - [1.8 压缩——SubAgent可以被视为是自主压缩](#18-压缩subagent可以被视为是自主压缩)
  - [x. 局部总结](#x-局部总结)
  - [1.9 过滤](#19-过滤)
- [2. AI Agent 之間可以有什麼樣的互動](#2-ai-agent-之間可以有什麼樣的互動)
- [3. AI Agent 對於工作帶來的衝擊 - 以學術研究為例](#3-ai-agent-對於工作帶來的衝擊---以學術研究為例)
- [X.其他](#x其他)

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

## 1.5 Context Engineering的优化版形式化定义(外部记忆 + 提示词)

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


## 1.9 过滤

>[!NOTE]
>+ 上面讲的都是`压缩`，是一种比较被动的方案，当context过长的时候，才去进行处理。是治标不治本的方案
>+ 那么是否可以在一开始，就让context不那么过长呢？而不是变长之后再去让它变短~
>+ **第一步，分析context的组成**
>   + 如下所示，

|[The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management](https://arxiv.org/abs/2508.21433)| [SWE-Pruner: Self-Adaptive Context Pruning for Coding Agents](https://arxiv.org/abs/2601.16746)|
|---|---|
|2025年10月27日|2026年1月23日|
|![](img/20261204160351.png) |![](img/20261204160238.png)|
| Environment observation tokens dominate the context window of an SE agent’s trajectory.<br/><br/>`Action`就表示LLM生成要调用tool的内容<br/>`Reasoning`指的是模型自己生成的内容<br/>`Observation`指的是来自外界的输入，比如：用户附带了一个文档<br/>这个是基于`SWE-bench`这个软件工程的基准集进行的|Token cost distribution over different tool calls for Mini-SWE-Agent on SWE-Bench Verified with Claude Sonnet 4.5. Read operations dominate token consumption at 76.1%, motivating the need for context pruning mechanisms.<br/>这个文章也是基于`SWE-Bench`做的，和左边那个论文统计的结果差不多~<br/>`Edit`表示LLM修改代码的部分<br/>`Execute`表示用于执行程序的部分<br/>`Read`表示读取外部文档的部分|


![](img/20261204164924.png)

![](img/20261204164942.png)

<img src="img/20261204165005.png" width="60%">

# 2. AI Agent 之間可以有什麼樣的互動


# 3. AI Agent 對於工作帶來的衝擊 - 以學術研究為例



# X.其他