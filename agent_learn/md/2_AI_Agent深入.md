- [1. Context Engineering 基本概念解說](#1-context-engineering-基本概念解說)
  - [1.1 为什么需要Agent/Context Engineering](#11-为什么需要agentcontext-engineering)
  - [1.2 Context Engineering的形式化定义](#12-context-engineering的形式化定义)
  - [1.3 Observation Masking](#13-observation-masking)
  - [1.4 使用文件系统作为上下文](#14-使用文件系统作为上下文)
  - [1.5 Context Engineering的优化版形式化定义(外部记忆 + 提示词)](#15-context-engineering的优化版形式化定义外部记忆--提示词)
  - [1.6 Summary的缺陷和解决方法](#16-summary的缺陷和解决方法)
- [2. AI Agent 之間可以有什麼樣的互動](#2-ai-agent-之間可以有什麼樣的互動)
- [3. AI Agent 對於工作帶來的衝擊 - 以學術研究為例](#3-ai-agent-對於工作帶來的衝擊---以學術研究為例)
- [X.其他](#x其他)

----

>[!NOTE]
> + 以下内容来自: [AI Agent - 2](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/agent_era.pdf)
> + 有了LLM之后，写完整博客记录型的人也少了： 
>   + [Agent与上下文工程（三）: 上下文压缩方法](https://zhuanlan.zhihu.com/p/2027149841969558700)
>   + [Agent与上下文工程（四）: Agentic Context Engineering](https://zhuanlan.zhihu.com/p/2029282815401891569)

# 1. Context Engineering 基本概念解說 

## 1.1 为什么需要Agent/Context Engineering

![](img/20261203095346.png)

在复杂任务中，由于有`tool_call`的问题，`context windows`的容纳空间可能会被快速占满

因此，**为了保证输入LLM的内容的有效性，必须用`AI Agent`或者其他方式，对输入的`prompt`进行长度限制，即：保留重要内容，压缩裁剪不重要内容~**

AI Agent 对输入的prompt进行处理，保证其有合适的长度，这就是`Contxt Engineering`做的事情

## 1.2 Context Engineering的形式化定义

<img src="img/20261203095953.png" width="60%">

+ 用数学语言来描述的话，就是上图
+ 左侧是没有使用`Contxt Engineering`的，右图是用了`Contxt Engineering`的，注意到多了一个`F`, 从 $C_{t+1} ← C_t|l_t|O_t$ 变成了 $C_{t+1} ←F(C_t,l_t,O_t)$
+ $I_1$这里的$I$表示`instruction`指令，$I_1$就是初始指令
+ $C_1$这里的$C$表示`context`上下文，$C_1$就是初始上下文
+ $O_t$这里的$O$表示`output`输出
+ 很明显，
  + 左侧就是把之前所有的指令，上下文和输出，直接作为下一次的上下文
  + 而右侧则会对当前的指令，上下文和输出进行一定的处理，再作为下一次的上下文
+ 这里的$F$就是`Contxt Engineering`

## 1.3 Observation Masking

<img src="img/20261203102453.png" width="60%">

+ `Contxt Engineering`里很大一部分重点是`压缩`(Compaction)
+ 之前讲的，对于很长的一个prompt，除去`System prompt`(里面都是很重要的东西，不可以改)，把旧的会话进行摘要，就可以缩短了
+ 以及`Hard Clear`，直接对`tool call`的部分，直接改成一个内容为:`这里之前是个Tool Output`类似这样的占位符
  + 这个方案看起来有点弱智，但是实测有用。。。
  + [The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management](https://arxiv.org/abs/2508.21433)

<img src="img/20261203103454.png" width="60%">

+ 根据[The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management](https://arxiv.org/abs/2508.21433)
  + 这是多个模型在`SWE-Bench`(全称是 "Software Engineering Benchmark",用于评估大语言模型解决真实软件工程问题的能力)上的评测结果
  + 纵轴是准确率(就是解决了多少个task)
  + 横轴是每个问题消耗了多少美元，可以等价理解为消耗了多少`Tokens`
  + ⚫(黑色圆圈) 表示原始的agent, 即：不进行上下文工程，直接原样丢进去；这种效果不错，但是比较费钱
  + 🟥(红色方框)表示用了 LLM摘要之后的结果，即：对一些内容进行摘要；效果和原始的类似，and省钱~
  + 蓝色三角则表示用了`Observation Masking`的结果，即：省钱+效果也不错，好像比 `LLM Summary`要强一点~, 但是胜在不需要再调用`LLM`生成一次摘要，所以赢麻了
+ 这里有个例外，在`Qwen3-32B`的测试里,压缩是由于mask的，这里作者给出的解释是: `trajectory elongation`(轨迹延长)，即：可能有些重要内容不见了，所以导致LLM又额外多推理了一些内容

<img src="img/20261203104649.png" width="60%">

**占位符内容可以是: “为简洁起见，省略了前8行内容”(Previous 8 lines omitted for brevity.)**

<img src="img/20261203105722.png" width="60%">

>[!TIP]
> [The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management](https://arxiv.org/abs/2508.21433)文章最后的结论：关于哪种压缩方案效果最好
> 1. 在Context到达某个阈值时，先进行`Observation Masking`
> 2. 当Context又到达某个阈值时，再进行`Summary`


## 1.4 使用文件系统作为上下文

<img src="img/20261203131217.png" width="60%">


+ 2025年7月18日：[AI代理的上下文工程：构建Manus的经验教训](https://manus.im/zh-cn/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)
    1. 围绕KV缓存进行设计
    2. 遮蔽，而非移除
    3. 使用文件系统作为上下文
    4. 通过复述操控注意力
    5. 保留错误的内容
    6. 不要被少样本示例所困
+ 2025年11月27日：[Solving Context Window Overflow in AI Agents](https://arxiv.org/abs/2511.22729)
  + 也是把一部分内容直接存储到文件系统里


<img src="img/20261203141457.png" width="60%">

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

<img src="img/20261203145918.png" width="60%">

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


## 1.6 Summary的缺陷和解决方法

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

<img src="img/20261203161646.png" width="60%">

+ [ACON: Optimizing Context Compression for Long-horizon LLM Agents](https://arxiv.org/abs/2510.00615)
    + 论文版本改过，V1版本是老师这个图，当前版本删除了`gpt-4.1-mini`的结果
+ 反正在`AppWorld`上的实验结果说明这个方法还是很有效的
  + 基本上不仅缩短了Context，而且性能还有所提高~

----

除了这种不训练的方法，其实也有一些微调的方案： 
+ 2025年10月8日：[Scaling LLM Multi-turn RL with End-to-end Summarization-based Context Management](https://arxiv.org/abs/2510.06727)
    + [GLM-5.2是怎么处理同一任务多条轨迹的Advantage的？ - 划水的青蛙的回答 - 知乎](https://www.zhihu.com/question/2054685719147426364/answer/2054942887553636029)

<img src="img/20261203162630.png" width="60%">

+ 这里专门训练了一个LLM，专用于对Context进行压缩的。
  + 按照常规的方案，需要收集Context和压缩后的正确的摘要，但是很难
+ 上面那个方案 `收集压缩前正确，压缩后错误的数据`, 这个其实很难操作，实际上是没法判断对错的


>[!NOTE]
> 从 [1.4 使用文件系统作为上下文](#14-使用文件系统作为上下文) ~ [1.6 Summary的缺陷和解决方法](#16-summary的缺陷和解决方法)这部分就可以看到：
> + 大模型相关的，非训练基座模型的其他相对工作量较小，硬件要求低的领域
> + 非常卷。。。
> + 新瓶装旧酒的情况很严重~




# 2. AI Agent 之間可以有什麼樣的互動


# 3. AI Agent 對於工作帶來的衝擊 - 以學術研究為例



# X.其他