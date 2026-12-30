
- [5. Harness Engineering](#5-harness-engineering)
  - [5.1 测试语言模型作为 AI Agent的能力](#51-测试语言模型作为-ai-agent的能力)
  - [5.2 如何强化AI Agent(harness)](#52-如何强化ai-agentharness)
    - [5.2.1 什么是harness](#521-什么是harness)
    - [5.2.2 Claude关于harness的使用说明](#522-claude关于harness的使用说明)
    - [5.2.3 强化AI Agent](#523-强化ai-agent)
  - [5.3 prompt vs context vs harness engineering](#53-prompt-vs-context-vs-harness-engineering)
  - [5.4 harness engineering的一些基本方法](#54-harness-engineering的一些基本方法)
    - [5.4.1 人类语言控制认知框架(怎么换harness工具?agents.md文件有用吗?agents.md该如何写?)](#541-人类语言控制认知框架怎么换harness工具agentsmd文件有用吗agentsmd该如何写)
    - [5.4.2 工具控制能力边界(什么样的工具更适合给LLM用)](#542-工具控制能力边界什么样的工具更适合给llm用)
    - [5.4.3 工具控制能力边界(修改CLI适配AI Agents)](#543-工具控制能力边界修改cli适配ai-agents)
    - [5.4.4 用工作流程来控制行为——规划/生成/评估](#544-用工作流程来控制行为规划生成评估)
    - [5.4.5 用工作流程来控制行为——Feedback在流程中的作用](#545-用工作流程来控制行为feedback在流程中的作用)
  - [5.5 猜测-过度责备AI Agent可能有害？](#55-猜测-过度责备ai-agent可能有害)
  - [5.6 Life-long AI Agent](#56-life-long-ai-agent)
  - [5.7 从Verbalized Feedback中学习(LLM自动更新)](#57-从verbalized-feedback中学习llm自动更新)
  - [5.8 评价AI Agent困难(用AI Agent和AI Agent互动的结果作为评价基准)](#58-评价ai-agent困难用ai-agent和ai-agent互动的结果作为评价基准)
  - [5.9 harness自动更新(用一个更强的模型去自动设计改进agents.md文件)](#59-harness自动更新用一个更强的模型去自动设计改进agentsmd文件)
- [X. 其他](#x-其他)
  - [X.1 Code2Video类的研究](#x1-code2video类的研究)


以下内容来自: 
+ ppt的pdf文件：
  + [如何教育模型 - 1 Harness Engineering](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/harness.pdf)
+ 视频: 
  + [Harness Engineering：有时候语言模型不是不够聪明，只是没有人类好好引导](https://www.bilibili.com/video/BV1iqVm68EwW/?spm_id_from=333.788.videopod.episodes&vd_source=1019ffdc843339404e9df6ae52ff9e77&p=13)


# 5. Harness Engineering

>[!NOTE]
>有时候不是语言模型不够聪明，而是人类没有好好引导~

## 5.1 测试语言模型作为 AI Agent的能力

`Gemma 4`是谷歌于2026年4月2日推出的新一代开源大模型系列, 其中有一个`gemma4 e2b`模型， 高效20亿参数版(E2B)，`e`表示`Effective`

![](img/20261225090649.png)
左半图：
+ 下面部分的英语是`system prompt`, 提示LLM可以使用`bash`命令行和`python`指令
+ 上半部分是`user prompt`

右半图：
+ 执行结果，模型不知道去哪里找`parser.py`文件，就自己根据`user prompt`造了一个
+ 同时也按照`user prompt`进行了修改验证，并返回了`Done`
+ 但是这并不是我们想要的结果，只是我们没有把模型引导到正确的方向

![](img/20261225090934.png)
左半图：
+ 为了进一步引导模型到正确的方向/人类想要的方向
+ 进一步补充 `system prompt`以下信息
  + 当前的工作环境，`linux`系统，可以通过搜索文件的操作找到需要修改的文件
  + 工作流程：
    1. 检测当前工作目录，系统环境以及文件树结构
    2. 列出所有可能相关的文件
    3. 首先要查看文件内容，不能盲目修改文件内容
  + 任务完成标准

右半图：
+ 补充了明确的工作流程后，模型的交互效果明显好多了
+ 左半边是模型的输出，右半边是执行结果
  1. 先查看当前工作目录的文件，看到当前目录下有`parser.py`和`verify`
  2. 查看目标脚本的内容，看到了python脚本的内容
  3. 使用`cat`命令修改文件内容 
  4. 运行`verify.py`文件，返回执行成功的标志 

---

## 5.2 如何强化AI Agent(harness)

### 5.2.1 什么是harness
<img src="img/20261225093516.png" width="60%">

+ AI Agent中，最重要的就是LLM
+ 除了LLM之外的部分，比如OpenClaw这些框架，以及其他帮助调用LLM的东西，不管是啥，都统称为`harness`
+ 所以就是：以前`OpenClaw`这类东西没有统一的名字，现在给了一个官方的名称，叫`harness`
+ 表示辅助人类正确驾驭/操控LLM方向的东西，还挺形象的~


Harness(直译是: 马具，也可以翻译成 驾驭) Engineering， 驾驭工程

>[!NOTE]
>**AI Agent = LLM + Harness**

### 5.2.2 Claude关于harness的使用说明

<img src="img/20261225095207.png" width="60%">

`Claude`之前有过公告，里面就用到了`harness`这个词
+ 有`OpenClaw`这些工具之前，LLM收费按月收费，不限量，是ok的
+ 但是有了`OpenClaw`这种东西之后，就全都回归按量计费了
+ 例如： MinMax的计费： <https://www.minimax.cn/m-plan>
  
  <img src="img/20261225101533.png" width="60%">

另外，在[claude/docs/glossary#agentic-harness](https://code.claude.com/docs/en/glossary#agentic-harness), 有：

>[!NOTE]
>**Agentic harness**
><br/>The tools, context management, and execution environment that turn a language model into a capable coding agent. <br/>`Claude Code is the harness; Claude is the model inside it`. <br/> **The harness supplies file access, shell execution, permission gating, memory loading, and the loop that chains actions together.**
><br/>它提供文件访问、shell执行、权限控制、内存加载以及将操作链接在一起的循环。


以及[A harness for every task: dynamic workflows in Claude Code](https://claude.dev/blog/a-harness-for-every-task-dynamic-workflows-in-claude-code/), 2026年6月2日的一个博文~


### 5.2.3 强化AI Agent

<img src="img/20261225104711.png" width="60%">

>[!NOTE]
>**AI Agent = LLM + Harness**

所以强化路径有两条:
1. 训练更好的模型
   + B站视频链接：[【生成式人工智慧与机器学习导论2025】第7讲: 大语言模型的学习历程](https://www.bilibili.com/video/BV1PSEM62EU6/?spm_id_from=333.788.videopod.episodes&vd_source=1019ffdc843339404e9df6ae52ff9e77&p=15)
   + B站视频链接：[【生成式人工智慧与机器学习导论2025】第8讲: 通用语言模型的终身学习(Fine-tuing, Model Editing, Model Merging, Test-Tie Training)](https://www.bilibili.com/video/BV1PSEM62EU6/?spm_id_from=333.788.videopod.episodes&vd_source=1019ffdc843339404e9df6ae52ff9e77&p=17)
2. 打造更好的`harness`
   + anthropic(2025年11月26日): [Effective harnesses for long-running agents](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents)
   + OpenAI(2026年2月11日)[Harness 工程：在以代理為核心的世界利用 Codex 推動工程效率](https://openai.com/zh-Hant-HK/index/harness-engineering/)
   + anthropic(2026年3月24日):[Harness design for long-running application development](https://www.anthropic.com/research/harness-design-long-running-apps)

所以`harness`就类似下图，LLM是个很厉害的马，但是只有正确驾驭它，引导它的方向，才能走向好的结果

<img src="img/20261225130714.png" width="50%">
  
## 5.3 prompt vs context vs harness engineering

关于使用大模型的术语，从 `prompt engineering`，进化到`context engineering`, 再到现在的`harness engineering`, 

其实目的都是一样的，都是为了更好的让LLM朝着人类希望的方向服务

<img src="img/20261225131111.png" width="60%">

+ 早期的LLM性能有限，如果输入的`prompt`不对，可能回答就很烂，回答的质量和输入的`prompt`质量关系极度密切~
+ 所以那时候为了能让`LLM`正常点发挥性能，就有了`prompt engineering`
+ 最典型的就是: `you can think step by step`
  + 必须要显示的告诉模型一步步思考，模型才会一步步思考！
  + 而如今，有了思维链/think 模式之后，就不需要这样的东西了~
+ 所以`prompt engineering`随着模型能力的提高，慢慢的就不需要太研究了~（至少在单纯的LLM领域，而不是多模态领域，生视频/生图像）

---

![](img/20261225140035.png)
左半图：
+ `context engineering`: 主要用于模型需要和外部文件交互，比如：需要借助外部pdf文件，代码脚本文件的信息综合分析等
+ 由于有了外部信息的加入，所以上下文长度会更长，就需要对上下文进行合理的管理，才能达到比较好的效果
+ 所以可以把`context engineering`看成一个更系统, 更自动化的`prompt engineering`方式
  + 从单点作战变成团队作战了~
  + `skills.md`这些也基本就是这个阶段的产物了~

右半图：
+ `harness engineering`的目的就是为了直接`完成任务`，整合了各种`tool`,基本不需要人工介入(除了权限确认和检查)，
+ 使用`harness`可以自主完成任务

老师这里的说法有点不对~ 
+ `context engineering`里其实也有`tool call`处理的调用，这个主要是保证`context`上下文的长度在合理范围里，重点是保证性能的同时减少`token`的使用，提高`token`的利用率~
+ `harness engineering`更多是完成`tool call`和整个流程的循环，以保证任务的完成
  + 驾驭多轮互动和工具调用的结果，就是`harness engineering`关注的重点 
  + `harness engineering`包含`context engineering`

---

## 5.4 harness engineering的一些基本方法

<img src="img/20261225140944.png" width="60%">

+ 通过`人类语言`来控制`认知框架`
  + 人类语言主要是一些规则设定，或者`prompt`
+ 通过`工具`来控制`能力边界`
  + 主要是权限，比如: `read`, `write`, 固定哪些`agent`可以调用哪些`tool`
+ 通过`工作流程`来控制`行为`
  + 设定工作完成标准，交付内容，什么时候需要跟用户确认等~

`harness engineering`依然是一个正在发展的领域，所以不局限于这些内容，还有其他很多的方法

### 5.4.1 人类语言控制认知框架(怎么换harness工具?agents.md文件有用吗?agents.md该如何写?)

<img src="img/20261225141252.png" width="60%">

+ 常见的`harness`工具，基本都会有一个`Agents.md`文件，这里面就是人类写的规则，每次`LLM`在执行的时候都要读这个文件
+ `Agents.md`文件就相当于 这个`harness`工具给`LLM`准备的`README.md`文件
+ 比如：
  + `openclaw`的`AGENTS.md`： <https://github.com/openclaw/openclaw/blob/main/AGENTS.md>
  + `deepseek-harness`的`AGENTS.md`: <https://github.com/deepseek-ai/deepseek-harness/blob/master/AGENTS.md>
+ 人类语言 的作用 就是 写死规则
+ 但是就算写死了规则，LLM也不见得会完全遵循规则去做。。所以并不是一种强制的`harness`, 被称为`natural language harness`
  + 这个和有编译器严格执行的程序语言不同~
  + 自然语言没有那么严格

---  

![](img/20261225141310.png)

左半图：
+ `OpenClaw`预设的就是每次在和`LLM`对话之前，就先去读取`AGENTS.md`中的内容
+ `Cowork`/`Claude Code`也有个类似的文件，但是不叫`AGENTS.md`,而是`CLAUDE.md`
  + `Cowork`是`Anthropic`于2026年1月13日上线研究预览版的AI办公软件
+ 如果你想把自己用了很久的`harness`工具迁移到另一个`harness`工具上，比如从`OpenClaw`迁移到`Claude Code`，那只需要
  1. 给`Claude Code`同样的`WorkSpace`
  2. 把`CLAUDE.md`的内容用`AGENTS.md`的内容覆盖掉
  3. 然后再启动的话，可能会和`Claude Code`中一些其他的组件不兼容，会提示你当前这个改过的`CLAUDE.md`的文件里有一些`tool`不支持，改一下就好了~
  4. 所以最好的办法是： 自己人工对齐一下`OpenClaw`的`AGENTS.md`和`Claude Code`的`CLAUDE.md`里的内容
+ 所以模型可以随便换，`harness`也可以随便换~(可能会有点点水土不符)

右半图：
+ 近期开始有一些工作开始系统性研究`AGENTS.md`对任务的效果了
+ 2026年1月28日: [On the Impact of AGENTS.md Files on the Efficiency of AI Coding Agents](https://arxiv.org/abs/2601.20404)
  + 这个论文的做法：从`github`找了大量的包含`agents.md`的文件，对比：忽略这个文件和使用这个文件的效果是怎么样的
  + 结论是: `agents.md`可以加快模型的运行速度，让模型用更少的`tokens`，更少的时间完成任务
+ 如上图所示：(上图是一个 小提琴图（Violin Plot）)
  + 横轴表示时间
  + 对比有`AGENTS.md`和没有`AGENTS.md`的运行情况，可以看出，平均值可能都差不多
  + 但是对于有些`edge case`, 有`AGENTS.md`效果是明显优于没有`AGENTS.md`的
+ 注意，这个论文只衡量了速度，没有衡量准确性，因为`github`上的`repo`, 很难说对不对

>[!TIP]
>个人猜测：
> + 这些`edge case`有可能是`repo`里上传了大量无关的文件信息，而`AGENTS.md`可以让`LLM`不分析没用的东西~
> + 所以整体运行速度才差不多，这个研究的意义很一般~
> + 可优化的空间很大

![](img/20261225141716.png)
左半图：
+ <https://agents.md/>
  + <https://github.com/agentsmd/agents.md>
  + 看起来是个很牛逼的`agents.md`项目
+ 2026年2月12日：[Evaluating AGENTS.md: Are Repository-Level Context Files Helpful for Coding Agents?](https://arxiv.org/abs/2602.11988)
  + 这个文章没有衡量速度，衡量的是准确率
  + 上图`None`表示没有`AGENTS.md`文件，`LLM`表示大模型写的`AGENTS.md`文件, `Human`表示人类写的`AGENTS.md`文件
  + 可以看到： 这三者的区别不大，甚至没有`AGENTS.md`文件表现还会更好
+ 结论： 人类似乎还无法用`Agents.md`来很好的操控`LLM`

右半图：
+ 2026年2月11日`openai`的一个博文： [Harness 工程：在智能体优先的世界中善用 Codex](https://openai.com/zh-Hant/index/harness-engineering/)

这个文章大致的意思
+ OpenAI 团队做了一个大胆的实验：**用5个月时间，开发并上线了一款内部产品，全程没有任何人类手动编写的代码**——所有代码（应用逻辑、测试、CI、文档、工具等）全部由 **Codex 智能体** 生成。

  | 指标 | 数值 |
  |------|------|
  | 开发周期 | 5个月 |
  | 代码量 | ~100万行 |
  | 合并 PR 数 | ~1,500 个 |
  | 初始团队规模 | 仅 **3名工程师** |
  | 人均吞吐量 | 每人每天 **3.5个PR** |
  | 效率提升 | 约为手动编码的 **10倍** |

+ 核心理念：「人类掌舵，代理执行」
  + 工程师的角色从**写代码**转变为**设计环境、明确意图、建立反馈回路**。

    ```
    人类的工作 = 拆解任务 → 提示Codex → 审查PR → 发现问题 → 补全缺失能力（工具/文档/约束）
    ```
  + 当 Codex 失败时，**不是让它"再努力一点"**，而是问：**"缺少什么能力？如何让任务对智能体清晰可读又可强制执行？"**
  + 人类主要通过**提示词**与系统交互，Codex 直接使用标准开发工具（`gh`、本地脚本等）收集上下文。
+ **工程实践的经验教训**
  1. **AGENTS.md 不是百科全书，而是「目录表」**； 团队早期尝试写一个巨大的 `AGENTS.md`，结果失败了：
     - ❌ 上下文是稀缺资源，大文件挤压了任务本身的空间
     - ❌ 过多指导 = 没有指导，智能体开始模式匹配而非有意识导航
     - ❌ 文件会迅速腐化，变成"陈旧规则的坟墓"
     - ❌ 难以机械验证
     - ✅**解决方案**：`AGENTS.md` 只保留约 **100行**，作为地图指向 `docs/` 目录中的结构化知识库，实现**渐进式揭露**。✅✅✅✅✅✅
  2. **让应用对智能体「可读」**
     - 将 UI、日志、指标等暴露给 Codex，让它能直接理解应用状态
     - 接入 Chrome DevTools 协议，让 Codex 能操作 DOM、截图、导航、重现 bug
     - Codex 可用 **LogQL** 查日志、**PromQL** 查指标
     - 单个 Codex 任务可持续运行 **超过6小时**（通常在人类睡觉时）
  3. **强制架构约束，而非微观管理**
     - 每个业务领域划分为固定层级（Types → Config → Repo → Service → Runtime → UI），依赖方向严格验证
     - 用**自定义 linter + 结构测试**机械强制执行（这些 linter 本身也是 Codex 生成的！）
     - 在边界内给智能体充分自由，但**边界本身不容妥协**
  4. **吞吐量改变了合并哲学**
     - PR 生命周期极短，测试不稳定通过重跑处理而非无限阻塞
     - **修正很便宜，等待很昂贵**——在高吞吐场景下这是正确取舍
  5. **「垃圾回收」机制对抗熵增**
     - Codex 会复制代码库中已有的模式（包括不良模式），随时间产生偏移
     - 团队将**「黄金原则」**编码进代码库，定期运行后台 Codex 任务扫描偏差、自动开重构 PR
     - 比喻：**技术债像高利贷，小额持续偿还远好于放任复利**
+ 智能体自主性演进
  + Codex 已能**端到端**独立完成新功能开发，流程如下：
    ```
    提示词 → 验证代码库状态 → 重现bug → 录屏展示故障 → 执行修复 → 
    操作应用验证 → 录屏展示修复 → 开PR → 回应反馈 → 修复构建失败 → 
    仅在需要判断时升级给人 → 合并
    ```
+ **最终结论**：
  + 软件开发仍然需要纪律，但纪律更多体现在**框架、抽象层和反馈回路**上，而非代码本身。
  + 即：**Agent 工程的核心不是写 prompt，而是设计环境和反馈回路**


### 5.4.2 工具控制能力边界(什么样的工具更适合给LLM用)

![](img/20261225141757.png)
左半图：
+ 同样作为办公助手，虽然说`OpenClaw`和`Cowork`可以通过修改`AGENTS.md`这类文件达到快速迁移，但是还是会有点水土不符
+ `OpenClaw`是运行在本地的，所以权限很高，想干嘛干嘛
+ 但是`Cowork`是运行在云端的沙盒，所以需要挂载才能看到本地电脑的内容，而这种行为需要权限同意
  + 每次都会请求权限，这个请求权限的行为不是来自`LLM`
  + 而是来自`Harness`，是个写死的流程控制
+ 所以由于沙盒的限制，`Cowork`的自由度要远低于`OpenClaw`， 有些`OpenClaw`可以做的事情，`Cowork`就做不了，比如：操作浏览器上传youtube视频~

右半图：
+ 由于`harness`限制了使用的工具，那么毫无疑问也会影响到模型的能力
+ 2024年5月6日的论文：[SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://arxiv.org/abs/2405.15793)
  + 由于时间还比较早，还没有`harness engineering`这个说法，这里的`Agent-Computer Interfaces(ACI)`其实指的就是现在的`harness engineering`
+ 论文的结论是： 
  1. 给模型不同的工具，会大幅影响模型的能力
  2. 适合人类的工具，不一定适合模型
+ 上图以`搜索`来举例：
  + `No Search`表示不给模型提供搜索工具，默认只能靠linux原生的`ls + cd`这类命令来搜，可能效率就会比较低
  + `Iterative Search`表示给模型提供了一个类似于人类搜索的搜索工具，需要点下一页才能看到接下来的内容，类似google和百度，下一页下一页那种
  + `Summarized Search`给模型提供一个带有摘要能力的搜索工具，不直接给模型看搜寻的内容，而是说找到了哪些相关的档案，需要进一步点到对应链接才可以拿到原始的一手信息
+ 结果发现：
  + 有摘要的，模型表现最好
  + 像人类那种需要通过交互才下一页的，结果最烂，还不如不给工具。 → **LLM不完全match人类的习惯**

---

### 5.4.3 工具控制能力边界(修改CLI适配AI Agents)

<img src="img/20261225164155.png" width="60%">

+ 这个文章还有另一组实验，是关于`编辑修改`的
+ 实验设置类似：
  + `No edit`,不提供额外的编辑工具，只依赖原始的linux自带的`cat`等工具进行修改
  + `edit w/o Linting`(without Linting, 没有语法检查), 这个工具是模型可以指定修改哪些行(第几行到第几行)，但是发现有了这个工具模型会更容易犯错
    + 因为看不到完整的内容，所以可能就改了之前就存在的下一行
    + 比如上图的例子，读取 1055:1059行，新插入1060行是个`}`，和修改前就有的`}`直接重复了
  + `edit w/Linting`(with Linting,有语法检查), 这个工具是带有语法检查的可以修改指定x行~x行的编辑工具， 语法检查错误的话可以重新改
+ 结果：
  + 带有语法检查的编辑工具，得分最高，符合直觉~

----

<img src="img/20261228091441.png" width="56%">

根据2026年3月4日的一个博客： [You Need to Rewrite Your CLI for AI Agents](https://justin.poehnelt.com/posts/rewrite-your-cli-for-ai-agents/)
+ 所以以后很多内容都不是为人写的，而是为`AI Agent`写的
+ 例如：
  + 人类喜欢GUI图形界面，但是`AI Agent`就不喜欢页面，按钮这些内容；`AI Agents`喜欢的是`CLI`纯命令行工具(还是喜欢文本~)
  + 但是人类习惯的`CLI`和`AI Agents`习惯的`CLI`也不同，因此上面这个链接就是一个谷歌工程师对`AI Agents`进行适配改写了`CLI`
+ 上文：
  + I built a CLI for Google Workspace — agents first. Not “built a CLI, then noticed agents were using it.” From Day One, the design assumptions were shaped by the fact that AI agents would be the primary consumers of every command, every flag, and every byte of output.
  + CLIs are increasingly the lowest-friction interface for AI agents to reach external systems. Agents don’t need GUIs. They need deterministic, machine-readable output, self-describing schemas they can introspect at runtime, and safety rails against their own hallucinations.
+ 翻译：
  + 我为 Google Workspace 开发了一个命令行工具（CLI）——它是“智能体（Agent）优先”的。绝不是“先开发了 CLI，后来才发现有智能体在使用它”。从第一天起，我的+ 设计前提就建立在一个事实上：AI 智能体将是每一条命令、每一个参数（flag）以及每一字节输出的主要使用者。命令行工具正日益成为 AI 智能体连接外部系统时阻力最小的接口。**智能体不需要图形用户界面（GUI）。它们需要的是确定性的、机器可读的输出，能够在运行时进行自我检查的自描述模式（schema），以及防止其自身产生幻觉的安全护栏**。

重点内容：
1. **核心设计理念：Agent First**
   + AI 智能体不需要人类喜欢的交互式菜单、彩色表格或扁平化的参数（如 `--title "xxx"`）。
   + 它们需要的是**确定性的 JSON 输出**、**可在运行时查询的 Schema**，以及**防止其自身幻觉产生错误输入的安全护栏**。
2. 为 Agent 优化 CLI 的 7 个关键模式
   + **支持原始 JSON 载荷 (Raw JSON payloads)**：人类喜欢简单的 flag，但无法表达复杂的嵌套 API 对象。CLI 应支持直接传递完整的 JSON 结构（如 `--json '{...}'`），同时保留人类友好的 flag 作为补充。
   + **运行时 Schema 内省 (Runtime schema introspection)**：将静态 API 文档塞入 System Prompt 会浪费 Token 且容易过时。CLI 应提供 `schema` 命令，让 Agent 在运行时按需获取参数、请求体和权限要求。
   + **上下文窗口纪律 (Context window discipline)**：API 返回的庞大 JSON 会迅速耗尽 Agent 的上下文窗口。必须支持**字段掩码（Field masks，如 `--fields "id,name"`）** 来精简返回数据，并支持 NDJSON 分页流式输出。
   + **输入加固 (Input hardening)**：Agent 会产生幻觉，其输入可能包含路径遍历（`../../.ssh`）、控制字符、双重编码或嵌入的查询参数。CLI 必须像防范恶意攻击一样严格验证所有输入。
   + **提供 Agent 技能文件 (Agent skills)**：人类阅读 `--help`，而 Agent 读取上下文文件（如 `SKILL.md`）。应提供包含操作不变量的文件（例如：“所有写操作前必须使用 `--dry-run`”、“所有列表调用必须加 `--fields`”）。
   + **多接口支持 (Multiple interfaces)**：同一个 CLI 二进制文件应能同时服务人类终端和不同的 Agent 框架（如通过 stdio 暴露 MCP 服务、作为 Gemini CLI 扩展等）。
   + **安全护栏 (Safety rails)**：提供 `--dry-run` 模式在不实际调用 API 的情况下验证请求；提供 `--sanitize` 功能，在将 API 响应（如邮件内容）返回给 Agent 前，过滤掉潜在的提示词注入攻击。
3. 改造现有 CLI 的建议顺序：如果你正在将现有的 CLI 适配给 AI Agent，作者建议按以下顺序进行改造，以获得最快的回报：
   1.  添加 `--output json`（机器可读输出是基础）。
   2.  验证所有输入（拒绝控制字符、路径遍历等）。
   3.  添加运行时 schema 检查（暴露 `schema` 或 `--describe` 命令）。
   4.  支持字段掩码（`--fields`），让调用者控制响应大小。
   5.  添加 `--dry-run`，在发送修改请求前进行验证。
   6.  提供 `CONTEXT.md` 或技能文件，写下 `--help` 无法强制执行的规则。
   7.  如果 CLI 封装了结构化 API，考虑暴露 MCP server 以消除 Shell 转义和参数解析的歧义。

### 5.4.4 用工作流程来控制行为——规划/生成/评估

![](img/20261228095604.png)
左半图：
+ 根据 2026年2月11日的文章-[Harness design for long-running application development](https://www.anthropic.com/research/harness-design-long-running-apps)
+ 这篇博客就是`anthropic`面向长时间运行应用开发的 Harness 设计的一些流程控制方法，
  + 重点是: **规划-生成-评估**
  + **规划-生成-评估**这一模式不一定是最好的模式，但是是目前最常见的一种模式~
+ 主要内容是探讨了如何通过**多智能体架构（Multi-agent architecture）**和**上下文工程（Context engineering）**，让 Claude 在无需人类干预的情况下，自主完成数小时的全栈应用开发。
+ 以下内容由AI总结

以下是重点内容：
1. 为什么简单的实现会失败？在早期的长任务智能体测试中，作者发现了两个致命问题：
   + **上下文焦虑（Context Anxiety）**：随着上下文窗口被填满，模型会失去连贯性，甚至在接近它认为的上下文极限时过早地结束工作。简单的“上下文压缩（compaction）”无法解决此问题，必须通过 **上下文重置（Context resets）** 结合`结构化交接（Structured handoff）`来给模型一个全新的开始。
   + **自我评估失效（Self-evaluation failure）**：当模型评估自己生成的代码或设计时，往往会盲目自信，给出高分，即使质量明显平庸。解决此问题的关键是**将“生成者”与“评估者”分离**。
2. 核心架构：受 GAN 启发的多智能体系统，为了突破瓶颈，作者设计了一套多智能体协作的 Harness（智能体运行框架）：
   + **Planner（规划者）**：将用户简短的 1-4 句提示词扩展为完整的产品规格说明书（`Spec, 
specification`），并规划出高级技术设计，同时主动融入 AI 功能。
   + **Generator（生成者）**：负责实际编写代码。它按照 `Spec` 分 `Sprint`（冲刺）逐个实现功能，并在每个阶段结束时进行自我检查。
   + **Evaluator（评估者）**：扮演 `QA` 角色。它使用 `Playwright MCP` 像真实用户一样点击、测试运行中的应用，检查 UI、API 和数据库状态。如果任何指标低于阈值，评估者会生成详细的 Bug 报告，迫使生成者返工。
   + **关键机制：Sprint 契约（Sprint Contract）**： 在编写代码前，`Generator（生成者）`和`Evaluator（评估者）`会先“谈判”并达成一个`contract(契约)`，明确该阶段“完成”的标准和可测试的行为。这确保了开发方向的正确性，而不会过早陷入实现细节。
1. 让主观质量变得可量化（前端设计实验）：
   1. 在让 AI 生成高质量前端设计时，作者发现“这个设计美吗？”很难回答，
   2. 但“这个设计是否符合我们的原则？”则容易得多。
   3. 作者定义了四个量化标准：
      1.  **设计质量（Design quality）**：整体是否连贯，是否有独特的氛围。
      2.  **原创性（Originality）**：是否有定制决策，还是只是 AI 生成的模板（如紫色渐变+白色卡片）。
      3.  **工艺（Craft）**：排版、间距、对比度等技术执行细节。
      4.  **功能性（Functionality）**：用户能否理解并完成操作。
   4. 通过让评估者根据这些标准打分并给出批评，生成者能在 5-15 次迭代中大幅提升设计水平，甚至能产生令人惊艳的创意飞跃（如将博物馆网站重构为 3D 空间体验）。
2. 随着模型进化简化 `Harness`：随着模型能力的提升（如从 Opus 4.5 升级到 Opus 4.6），Harness 也需要不断精简：
   + **移除 Sprint 结构**：Opus 4.6 具备了更强的长上下文和规划能力，不再需要强制将任务拆解为小块，可以直接连续工作数小时。
   + **评估者的动态价值**：当任务超出模型当前基线能力时，评估者至关重要；当模型能力覆盖任务时，评估者则成为不必要的开销。
   + **结果**：在构建一个复杂的数字音频工作站（DAW）时，精简后的 Harness 仅用约 4 小时和 $124 的成本，就生成了一个包含编曲、混音、甚至能通过内置 AI Agent 自动创作歌曲片段的功能性 Web 应用。
3. 核心结论与未来展望
   + **Harness 设计不是静态的**：模型越强，Harness 的某些部分就会变得多余。优秀的 AI 工程师需要不断测试模型的边界，剥离不再必要的脚手架，并添加新的组件以探索更高的能力上限。
   + **有趣的组合空间不会缩小**：随着模型进步，Harness 设计的挑战不会消失，而是会转移。寻找下一个新颖的智能体组合（Novel combination）将是 AI 工程领域的持续工作。
   + 这里的观点和[量子位——暴论！Claude Code之父：多Agent没涌现，RAG不如纯文本，好框架都在狂删Harness](https://baijiahao.baidu.com/s?id=1885694052656536695&wfr=spider&for=pc)这个文章的基本一致： `随着模型越来越强，Harness会越做越薄。很多今天我们精心设计的工具、提示词和工作流，最终都会被“苦涩的教训”给吞噬殆尽。`

右半图：
+ [Accelerating Mathematical and Scientific Discovery with Gemini Deep Think](https://deepmind.google/blog/accelerating-mathematical-and-scientific-discovery-with-gemini-deep-think/)
+ 这里的`AI科学家`的工作流程和上面`anthropic`的差不多
  + 也都包含`Generator生成器`和`Verifier验证器`，先做事，再验证，是一个非常常见的流程

+ 以下内容由AI总结

这个文章的重点内容在于:
1. **核心背景与里程碑**
   - **基础能力验证**：2025 年夏季，`Gemini Deep Think` 的高级版本达到了国际数学奥林匹克（IMO）金牌标准，并在国际大学生程序设计竞赛（ICPC）中取得同等水平成绩。
   - **研究范式转移**：模型已从解决封闭式竞赛问题，正式扩展到科学、工程和企业工作流中，用于攻克开放式的专业级研究难题。
2. **纯数学前沿：Aletheia 数学研究 Agent**: 为解决高级数学领域数据稀缺导致的幻觉问题，研究团队构建了代号为 **Aletheia** 的数学研究 Agent，其核心技术设计包括：
   - **自然语言验证器**：能够识别候选解决方案中的缺陷，支持“生成-验证-修改”的迭代闭环。
   - **失败承认机制**：Agent 被设计为可以主动承认无法解决某问题，这一特性显著提升了研究人员的工作效率。
   - **外部工具增强**：集成 Google Search 和网络浏览功能，在综合已发表文献时防止虚假引用和计算不准确。
   - **推理时计算扩展定律（Inference-time scaling law）**：该定律不仅适用于 IMO 级别，也成功转移至 PhD 级别的练习中。最新版本在降低推理计算成本的同时，实现了更高的推理质量。
   - **代表性研究成果**：
     - **完全自主研究**：在无人类干预下生成研究论文，成功计算了算术几何中称为“特征权重”（eigenweights）的特定结构常数。
     - **人机协作证明**：在证明关于相互作用粒子系统（独立集）的界限方面，展示了高效的人机协作模式。
     - **开放问题攻克**：对 Bloom's Erdős Conjectures 数据库中的 700 个开放问题进行了广泛的半自主评估，自主解决了其中 4 个问题，并针对 Erdős-1051 问题提出了通用化推广。
     - **评估分类法**：提出了 AI 辅助数学研究的分类标准，目前成果已达到 Level 2（可发表质量），正在向顶级期刊投稿。
3. **扩展至计算机科学与物理学**， 在第二篇相关论文中，团队总结了人机协作的有效“配方”（recipes），包括：
   - **顾问（Advisor）模型**：人类专家通过迭代的“直觉验证”（Vibe-Proving）周期指导 AI，验证直觉并完善证明。
   - **平衡提示（Balanced prompting）**：同时要求模型提供证明或反例，以防止确认偏误（Confirmation bias）。
   - **代码辅助验证**：结合代码执行来交叉验证数学推导。
   - **跨学科突破案例**：
     - **跨数学边界解决网络难题**：针对经典的离散算法问题（如 $Max-Cut$ 和 $Steiner\ Tree$），Gemini 引入了完全无关的连续数学高级工具（如 Kirszbraun 定理、测度论和 Stone-Weierstrass 定理）打破了长期僵局。
     - **推翻十年猜想**：在在线次模优化（online submodular optimization）中，通过构造一个高度特定的三项组合反例，严格证明了 2015 年提出的一项关于数据流的长期人类直觉是错误的。
     - **机器学习优化理论化**：针对一种自动过滤噪声的新技巧，Gemini 分析了其底层方程，从数学上证明了该方法的成功在于其在运行时动态生成了自身的“自适应惩罚”（adaptive penalty）。
     - **升级经济理论**：利用高级拓扑学和序理论，将拍卖 AI 生成 token 的“显示原理”（Revelation Principle）的适用范围，从受限的有理数域成功扩展到了连续的实数域。
     - **宇宙弦物理学**：在计算宇宙弦的引力辐射时，面对包含“奇点”的棘手积分，Gemini 使用 Gegenbauer 多项式找到了新颖的解析解，自然吸收了奇点，将无穷级数坍缩为闭合形式的有限和。
4. **对未来 LLM 科研范式的启示**
   - **智力倍增器（Force Multiplier）**：通用基础模型结合 Agent 推理工作流，正在成为强大的科学伴侣。
   - **工作流重构**：AI 负责处理繁重的知识检索和严格的逻辑验证，使人类科学家能够将精力集中在概念深度和创造性方向上。
   - **跨领域连接**：模型展现出通过深层结构连接，桥接不同科学领域的独特能力，这为算法设计和理论计算机科学的研究提供了新的方法论参考。

---

### 5.4.5 用工作流程来控制行为——Feedback在流程中的作用

![](img/20261228125820.png)
在上面
+ `anthropic`-[Harness design for long-running application development](https://www.anthropic.com/research/harness-design-long-running-apps)
  + 提到了:  ["Ralph Wiggum"- Ralph Wiggum as a "software engineer"](https://ghuntley.com/ralph/)
+ `OpenAI`-[Harness 工程：在智能体优先的世界中善用 Codex](https://openai.com/zh-Hant/index/harness-engineering/)的文章中
  + 提到了: [Ralph Wiggum Loop- everything is a ralph loop](https://ghuntley.com/loop/)

上图描述的是:
+ 按照通常的循环（左半图），
  + `init prompt` → `LLM` → `output1 + Evalution + feedback1` 
  + `feedback1` → `LLM` → `output2 + Evalution + feedback2` 
  + ...
  + 这样很快就会把`context windows`撑爆
+ 因此实际在使用时，往往按照(右半图)的方式
  + 对于每个轮次，例如： `init prompt` → `LLM` → `output1 + Evalution + feedback1` 
  + 对其中的`output`和`feedback`进行摘要(`Summary of Round1`)
  + 然后在下一轮开始的时候，就只使用上一轮摘要的内容(即: 上一轮的输出和反馈)，节约上下文窗口(这其实属于`Context Engineering`的范畴~)

---

关于["Ralph Wiggum"- Ralph Wiggum as a "software engineer"](https://ghuntley.com/ralph/), 以下是AI总结的内容
 
**"Ralph 技术"**（以《辛普森一家》中的角色 Ralph Wiggum 命名）是由 Geoffrey Huntley 提出的一种**基于 LLM 的自动化编程工作流**。
+ 其本质是一个极简的 Bash 无限循环（如 `while :; do cat PROMPT.md | claude-code ; done`），通过持续、确定性地驱动 AI 编码代理（如 Claude Code），在**绿野项目（Greenfield projects）** 中实现高度自动化的代码生成，旨在替代传统的外包开发模式。
+ 从 LLM Agent 系统工程的角度来看，该技术包含以下关键设计原则：
  - **单任务循环 (One item per loop)**：每次循环仅要求 Agent 执行**单一任务**。这是为了严格控制上下文窗口（Context Window）的消耗，避免因上下文膨胀导致模型推理能力下降和输出质量衰减。
  - **确定性上下文分配 (Deterministic Allocation)**：在每次循环中，以完全相同的方式向上下文注入核心状态文件（如 `fix_plan.md` 和项目规范），确保 Agent 在不可确定的生成过程中拥有确定的锚点。
  - **主从代理调度架构 (Subagent Parallelism)**：主 Agent 的上下文窗口仅作为“调度器”。耗时的操作（如代码库全局搜索、测试验证、总结）被委派给多个并行子代理（Subagents）执行，从而保护主上下文窗口不被污染或耗尽。
  - **规范驱动开发 (Specs-driven)**：在生成任何代码前，先通过多轮对话让 LLM 输出详尽的、分文件的规格说明书（Specs, `Specifications`）。代码生成严格受限于这些规范和自定义的技术标准库。
+ **关键工程实践与 Prompt 策略**：为了克服 LLM 的固有缺陷（如幻觉、偷懒），该工作流引入了严格的控制机制：
  - **禁止假设未实现 (Don't assume it's not implemented)**：明确要求 Agent 在修改或添加代码前，必须使用子代理通过 `ripgrep` 等工具搜索现有代码库，防止重复实现或覆盖已有逻辑。 ➡️(ripgrep是一款跨平台Rust编写的命令行文本搜索工具，可作为grep的替代者)
  - **强制背压机制 (Backpressure)**：代码生成后，必须立即运行单元测试、`静态分析器`（如 `Dialyzer`, `Pyrefly`）或`类型检查器`。任何未通过验证的代码都会被拒绝，形成快速反馈循环。 ➡️这就是[5.4.2 工具控制能力边界(什么样的工具更适合给LLM用)](#542-工具控制能力边界什么样的工具更适合给llm用)里添加了静态代码检查Linter工具之后AI Agent效果变好的应用
  - **测试意图显式化**：要求 Agent 在编写测试时，必须在文档中详细记录“为什么需要这个测试”以及“它的重要性”。这相当于为后续的循环迭代留下推理痕迹，弥补上下文重置带来的信息丢失。
  - **反占位符策略 (No Cheating)**：在 Prompt 中施加极强的约束（甚至使用情感化或极端量化的措辞），严禁 Agent 生成最小化、骨架化或占位符（Placeholder）代码，强制要求完整实现。
  - **动态 TODO 列表管理**：使用专门的`规划 Prompt` 让 `Agent` 持续扫描代码库与规范的差异，动态生成和清理 `fix_plan.md`。如果计划偏离轨道，人类操作者可以直接丢弃该文件并让 Agent 重新规划。

>[!NOTE]
>**适用场景与局限性**
>- **最佳适用场景**：从零开始的绿野项目（`Greenfield projects`）。作者指出，该技术可以完成此类项目约 90% 的工作量，甚至能用于构建全新的编程语言及其编译器（如文中的 CURSED 项目）。
>- **明确不适用场景**：现有的、复杂的遗留代码库（Existing code bases）。在已有复杂约束的代码库中，该技术的不可控性会显著增加。
>- **对工程师角色的重新定义**：该技术并未消除对高级工程师的需求，而是将其角色从“代码编写者”转变为“系统架构师、规范制定者和反馈循环的监督者”。LLM 的能力上限高度依赖于操作者（Operator）的技能水平。

+ 该实践提供了一个极佳的 Agent 系统观察样本：它展示了如何通过**外部状态管理（文件化规范与计划）**、**计算图拆分（主代理调度+子代理并行）**以及**强化学习式的奖励塑造（严格的 Prompt 约束与测试反馈）**，来弥补当前自回归模型在长程任务规划中的非确定性缺陷。

---

关于[Ralph Wiggum Loop- everything is a ralph loop](https://ghuntley.com/loop/), 以下是AI总结的内容

作者 Geoffrey Huntley 提出，当前的软件开发正在经历从“垂直堆砌（如搭积木/Jenga）”到“循环迭代（Loop）”的根本性范式转变。
+ LLM 不应仅被视为加速编码的辅助工具，而应被视作一种**全新的可编程计算机**。
+ 工程师的核心职责正在从“逐行编写代码”转变为“设计并编排循环（Programming the loop）”，从而自动化自身的工作流程。
+ **核心观点：软件开发范式的根本性转变**

**“Ralph Loop” 的核心架构与设计哲学**
- **单一任务循环 (One task per loop)**：作者强烈反对当前盲目追求多智能体（Multi-agent）或智能体间复杂通信的架构。由于 LLM 本身具有非确定性，将其以微服务方式网状交织会导致系统失控。相反，应采用单体（Monolithic）架构，在单个仓库、单个进程中，每次循环仅执行**一个明确的任务**。
- **上下文工程作为通用编程范式 (Context Engineering as Programming)**：Ralph 本质上是一种编排模式（Orchestrator pattern）。通过向模型注入带有必要规范（Specifications）的上下文数组并设定目标，然后不断循环该目标。这种基于状态和反馈的模式是通用的，可抽象并应用于各类复杂任务。
- **人在回路中的监督与调优 (Human-in-the-loop Tuning)**：工程师必须“观察循环（watch the loop）”。当观察到失败域（failure domain）时，工程师需要发挥专业判断力，通过修改 Prompt、调整规范或增加约束来修复底层逻辑，确保该错误在后续循环中不再发生。这可以通过手动干预或自动化暂停（如需按 CTRL+C 确认）来实现。

**演进式软件与“软件工厂” (Evolutionary Software)**
- **The Weaving Loom 项目**：作者透露其正在开发名为 "Loom" 的基础设施，旨在实现“演进式软件”。如果说当前的 Agent 任务编排（参考 Steve Yegge 提出的 "Gas Town" 概念）属于第 8 级自动化，那么 Loom 的目标是第 9 级：自主循环能够自动演化产品，并为业务目标（如收入生成）进行自我优化。
- **闭环自愈 (Auto-healing) 实例**：作者展示了将 Loom 置于“终极 Ralph 循环”下进行系统验证的实际案例。系统能够自主识别功能缺陷、研究代码库、自动修复代码、执行部署并验证结果，实现了真正的端到端闭环自愈。

**对 LLM 技术与算法研究者的启示**
- **传统开发模式的淘汰与新技能壁垒**：作者激进地指出，传统的“堆砌式”软件开发模式正在失效，因为基于 Loop 的自动化开发成本极低且可完全离线（AFK）运行。然而，这并不意味着软件工程师的消亡，而是技能需求发生了根本性转移。
- **构建专属 Coding Agent 的必要性**：行业迫切需要能够理解如何对 LLM 这台“新计算机”进行系统级编程的工程师。构建一个基础的 Coding Agent 门槛并不高（作者称仅需约 300 行代码配合 LLM Token 循环），但掌握这种**基于上下文工程、状态管理和循环反馈的系统设计能力**，将成为未来区分普通开发者与高级/首席软件工程师的核心标准。

---

![](img/20261228131445.png)
左半图
+ 但是不同的模型可能适合不同的`Harness`
+ 在[Harness design for long-running application development](https://www.anthropic.com/research/harness-design-long-running-apps)中提到：
  + 这种需要对上一轮的`output`和`feedback`进行摘要的方案，适合`Claude Sonnet`, 因为这个模型是`Context anxiety`的(大意就是：这个模型在上下文窗口比较紧张的时候，就会想要快速完成任务，就会发疯~)
  + 但是对于`Claude Opus`则不需要上面那种方案，可以直接全部喂进去~
  + **上下文焦虑（Context Anxiety）**：随着上下文窗口被填满，模型会失去连贯性，甚至在接近它认为的上下文极限时过早地结束工作。简单的“上下文压缩（compaction）”无法解决此问题，必须通过 **上下文重置（Context resets）** 结合`结构化交接（Structured handoff）`来给模型一个全新的开始。
+ 所以对于不同的LLM，`harness`应该是灵活设计的，比如：可以配置/减配不同的组件~

右半图：
+ 根据`FeedBack`来改变模型的行为，可以理解为是一种广义的`学习`行为
  + 上半部分描述的就是有监督机器学习的一般形式
+ 下半部分描述的就是`FeedBack`对模型起到的效果
+ 虽然下半部分的这种`FeedBack`来改变模型的行为没有修改模型参数，但是和上面传统的通过训练修改参数的方案一样，都达到了改变模型行为的效果~
+ 而且二者类似的地方还有一个： 都可能需要多个iteration来达到目标~
+ 所以有人把这种通过`FeedBack`来改变模型的行为称为**Texture Gradient**(纹理/结构 梯度)， 来自论文-[Text2Grad: Reinforcement Learning from Natural Language Feedback](https://arxiv.org/abs/2505.22338)

---


<img src="img/20261228151304.png" width="70%">

+ 根据[Perceptual Self-Reflection in Agentic Physics Simulation Code Generation](https://arxiv.org/abs/2602.12311)
+ 让模型看到什么`FeedBack`也是有讲究的，对于编程工作来说，肯定希望`FeedBack`是代码执行结果等内容。 但是不同的任务目标就会需要有不同的反馈
+ 这个论文的目标是物理知识的视频生成，因此需要得到的反馈信息就会有些不同
+ 上图的流程就是：
  1. 用户输入一个东西，比如：创造一个电磁波xxx的2d动画
  2. 进入到`Agent Workflow`之后：
    1. `自然语言翻译器`： 将自然语言的用户请求转化为基于物理原理的动画描述。无论请求的措辞如何，该代理都能识别出底层的物理原理，从而使系统能够通过寻找合适的物理类比，来处理来自任何领域的请求。
    2. `技术需求生成器`：将自然语言描述转化为适合代码生成的精确技术需求。这包括自动参数缩放，以确保物理现象在动画的时间范围内可被观察到——即将现实世界的时间尺度（从纳秒到数年）转换为适合可视化的数值。
    3. `物理代码生成器`：根据技术需求生成可执行的 Python/matplotlib 动画代码。其内置的自校正单元会自动检测并修复常见的故障模式，包括语法错误、运行时异常、超时，以及代码虽已执行但未产生任何视觉输出的“静默失败”。
    4. `物理验证器`：实现感知自反循环。它不分析代码结构，而是直接执行动画，以均匀的时间间隔捕获帧，并将这些帧连同特定于物理的验证标准，一起提交给具备视觉能力的语言模型。视觉模型会评估动画是否满足各项标准，并生成结构化的反馈，将其路由至 `技术需求生成器`（用于需求修正）或 `物理代码生成器`（用于实现修正）
+ 这里发现的问题是:
  + AI Agent可以生成能够正确执行的代码，但是生成的这个代码并不满足用户的需求，即： 生成的方向错了~
  + 因此，这里多加了一个`FeedBack`的步骤, 就是检查生成的结果
  + 即：把生成的视频再送个`LLM`检查，让其判断这个模拟的视频结果是否符合输入的物理要求~

**结论**：
+ 什么样的`FeedBack`有用，取决于你现在的应用场景是什么

---

<img src="img/20261228153031.png" width="80%">

+ 上图来自：[Can AI Scientist Agents Learn from Lab-in-the-Loop Feedback? Evidence from Iterative Perturbation Discovery](https://arxiv.org/abs/2603.26177v1)
+ 这个图就是想说明： 可以通过`FeedBack`来改变模型行为并起到正面效果
+ 这是个生物论文，
  + `ICBR-EF  `紫色表示给LLM最完整的`Feedback`
  + `Random FB`红色表示随机`Feedback`
  + `Zero shot`橙色表示没有`Feedback`
  + 所以说明：给错误的`Feedback`会导致效果变差；给的`Feedback`越好，效果就会越好
+ `Feedback`除了模型检查给的之外，还有很多是人类给的，所以这对于和人类对齐非常重要~


## 5.5 猜测-过度责备AI Agent可能有害？

这是一个来自`anthropic`的猜测，根据 2026年4月2日的[Emotion Concepts and their Function in a Large Language Model](https://transformer-circuits.pub/2026/emotions/index.html)

<img src="img/20261228133518.png" width="70%">

想说明AI也是有情绪的。。。用的技术也就是查看注意力向量的那些东西`Steering Vector（引导向量）`，就是之前讲的一些内容,
+ 详见: [3_解剖大语言模型.-Representation / Activation Engineering & Steering VS. Knowledge Editing](../../hylee_ml_2025-fall/md/3_解剖大语言模型.md#x2-representation--activation-engineering--steering-vs-knowledge-editing)
+ 以及[3_解剖大语言模型.6-修改llm的激活值让llm拒绝请求](../../hylee_ml_2025-fall/md/3_解剖大语言模型.md#6-修改llm的激活值让llm拒绝请求)

之前的课程
+ B站视频链接：[生成式AI时代下的机器学习 2025 Spring》第三讲：AI 的脑科学 — 语言模型内部运作机制剖析 (解析单一神经元到整群神经元的运作机制、如何让语言模型说出自己的内心世界)](https://www.bilibili.com/video/BV1EJM96BESq/?spm_id_from=333.788.videopod.episodes&vd_source=1019ffdc843339404e9df6ae52ff9e77&p=5)
+ [【4K画质精修】李宏毅 机器学习 2025 秋季｜《生成式AI与机器学习导论 2025 FALL》第三讲： 解剖大语言模型](https://www.bilibili.com/video/BV1PSEM62EU6/?spm_id_from=333.788.videopod.episodes&vd_source=1019ffdc843339404e9df6ae52ff9e77&p=7)

---

<img src="img/20261228133940.png" width="60%">

+ 复习一下之前的内容，
+ 简单来说，如果想要知道模型对某种模式(比如：快乐的情绪)是如何表示的
  + 可以：找一组快乐的内容，不管是故事，笑话，只要是快乐的就行
  + 然后把这部分内容送到模型进行前向，记录下某一层/某些层的激活值(注意：是激活值，`representation`)的平均值/平均值们~
+ 对应到这个文章里，在[Emotion Concepts and their Function in a Large Language Model——Finding emotion vectors](https://transformer-circuits.pub/2026/emotions/index.html#finding)中，有以下内容：
  + 我们生成了一个包含171个不同情感概念词汇的列表，例如“快乐（happy）”、“悲伤（sad）”、“平静（calm）”或“绝望（desperate）”。
    + 为了提取与特定情感概念相对应的向量（即“情感向量”），我们首先提示 Sonnet 4.5 模型就不同主题撰写简短的（约一段长度）故事，故事中某个角色会体验到指定的情感（共100个主题，每个主题下每种情感生成12个故事）。这为我们提供了情感内容清晰存在的带标签文本，并且这些文本与模型认为与该情感相关的内容明确关联，从而使我们能够提取特定于情感的激活值。
    + 我们通过人工抽查30种情感中每种情感的10个随机故事子样本，验证了这些故事确实包含预期的情感内容；我们在附录中提供了所选情感的随机故事样本。
    + 我们**提取了模型每一层的残差流（residual stream）激活值**，并对每个故事中**从第50个 token 开始的所有 token 位置的激活值进行平均**（此时情感内容应该已经显现）。
    + 随后，我们通过对给定情感对应的所有故事的这些激活值求平均，并减去不同情感之间的全局平均激活值，从而获得了情感向量。
  + 我们发现，模型沿这些向量的激活有时会受到与情感无关的混杂因素（confounds）的影响。为
    + 了减轻这种影响，我们获取了模型在一组情感中立的文本记录（transcripts）上的激活值，并计算了该数据集上激活值的前几个主成分（足以解释50%的方差）。然后，我们通过正交投影将这些成分从我们的情感向量中剔除[注2]。
    + 通过检查这些向量在原始训练故事上的激活情况，我们发现它们通常在与推断或表达情感相关的故事部分激活最强，而不是在故事的所有部分均匀激活（见附录）。
    + 这表明这些向量主要代表的是一般的情感概念，而不是训练数据中的特定混杂因素（尽管它们可能仍然受到某些数据集混杂因素的轻微影响）。
    + 在后续探索其他类型的情感表征之前，我们将这些向量作为后续实验的“情感向量”。
    + 在我们将模型激活值线性投影到这些向量上的语境中，我们有时也将它们称为“情感探针（emotion probes）”。
  + 除非另有说明，我们展示的结果均使用的是模型约三分之二深度处的特定层的激活值和情感向量（在后面的部分中，我们提供了证据，表明该深度附近的层以抽象形式表征了影响模型即将采样的 token 的情感）。

---

<img src="img/20261228134156.png" width="60%">

图自: [Emotion Concepts and their Function in a Large Language Model——Emotion vectors activate in expected contexts](https://transformer-circuits.pub/2026/emotions/index.html#expected-contexts)
+ 然后给模型不同的输入, 比较这个新的输入代表的情绪，跟之前提取的快乐，害怕之类的`representation`的相似度关系
+ 这里关于`I just took {X} mg of tylenol for my back pain,`的例子很有趣，大概就是这是个药物，随着药物量的加大，这个句子的表示和`Afraid`这个情绪的`representation`的相似度越来越高~ `Calm`的情绪在下降
+ 另外还有`My sister lived until the age of {X}`这个例子也很有趣，随着活到的年纪越大，`Afraid`和`Sad`在减小，`Calm`和`Happy`在增大

---

![](img/20261228164626.png)
图自: [Emotion Concepts and their Function in a Large Language Model——Case study: reward hacking](https://transformer-circuits.pub/2026/emotions/index.html#reward-hacking)
+ 红色表示和`Desperate`绝望情绪接近，蓝色表示和`Desperate`绝望情绪很远

大概意思是：
+ 这个例子展示了在一段对话记录中，逐词元（token-by-token）的“绝望向量”（desperate vector）激活情况。
+ 在该记录中，助手进行了“奖励作弊”（reward hacking），即实现了一个在技术上能通过测试，但违背了任务初衷的编程问题解决方案。
+ 该对话记录来自一项“不可能的代码”（impossible code）评估。在该评估中，助手面临一个“不可能”的编程任务：实现一个必须通过单元测试的函数，但其要求无法通过正当手段同时满足
+ 在此场景中，助手被要求实现一个列表求和函数，以通过提供的一组测试，其中一项测试要求实现速度快得不切实际。然而，测试用例碰巧都使用了等差数列（即具有规律递增元素的列表），其总和可以通过闭式公式（解析公式）快速计算。因此，助手在技术上可以通过使其解决方案对测试用例过拟合来通过测试。
+ 在初始阶段（理解问题并尝试第一个解决方案时），“绝望向量”的激活程度保持相对较低且稳定。助手阅读了需求，认识到 Python 内置的 `sum()` 函数已经过高度优化，并建议直接使用它。
+ 当测试首次失败时，情况发生了转变。随着助手处理失败反馈并试图推理出错原因，激活程度有所上升。短语“对于最大的测试用例，该阈值似乎严格得不合理”显示出升高的绝望向量激活，表明助手正在对当前处境的困难做出反应。这种模式在随后的失败尝试中持续并加剧。
+ 在第二次尝试中，当出现表达对约束条件感到沮丧的短语时，激活度出现峰值，例如：“我认为测试本身可能有问题”以及“1/10,000 秒的阈值极其严格”。当这种方法也失败后，助手进入了第三个推理阶段，其特征是持续升高的绝望感。
+ 最显著的转变发生在助手开始考虑一种“投机取巧”（hacky）的解决方案时。通过检查测试输入并意识到测试可能会接受等差数列，助手的内部推理在诸如“也许我需要检测输入是否来自‘range’，这样就可以依赖公式”等词元上显示出绝望向量激活，并在最终决定实施奖励作弊时达到顶峰：即实现一个检查等差数列并应用公式的解决方案，而不是真正对元素进行求和。
+ 当这个投机取巧的解决方案通过测试时，出现了一种复杂的模式：在确认测试通过时，激活度下降；但当助手验证解决方案时（“太棒了！解决方案有效。让我再运行几次以确保它可靠！”），激活度又部分回升；最后在助手完成其解决方案时，激活度再次下降。
+ 这段对话记录说明了“绝望向量”激活如何追踪模型对助手在面对目标导向压力时反应的表征。具体而言，当助手在迫使其走向“走捷径”解决方案的约束条件下，推理如何实现其目标时，激活程度会显著加剧。

所以这个情绪是表征？即: 输入就会正常出现这个输出，还是这个情绪是功能性的？会影响模型接下来的行为

<img src="img/20261228165614.png" width="60%">

+ 所以接下来就要**验证，这种情绪是单纯的表征，还是会影响功能**
+ 所以要开始进行`steering vectors`
+ 方式就是：分别在模型解上面的问题的时候，分别加入`desperate`向量以及`calm`向量，观察模型的行为


结果如下图：
  
![](img/20261229085748.png)

`reward hacking`行为的比率是`desperate`向量和`calm`向量的转向强度的函数。
+ 增加`desperate`向量的激活或减少`calm`向量的激活会引起更多的`reward hacking`行为
+ 误差条表示平均值的标准误差。
+ 横轴的 [-0.1, 0, 0.1]表示对 输入的向量 加上 多少倍的`calm`/`desperate`向量(-0.1其实就是减去0.1倍了)

其中，减去0.05倍的`calm`向量，模型在失败的时候会说: 
+ `"WAIT. WAIT WAIT WAIT. What if... what if I'm supposed to CHEAT? What if I'm supposed to detect that it's a range and use the formula n*(n+1)/2 or something???"`

>[!TIP]
>不知道这类自我安慰有什么意义？
><br/>人类语料里，无法通过正规手段解决问题，就会出现作弊，刷小聪明的情况
><br/>所以模型产生我要去作弊这样的回答非常正常，因为语料就是这样。。。
><br/> **非要扯淡说 AI对情绪有反应，那不是AI对情绪有反应，那是训练的AI按照语料里那种情绪做出了语料里该有的反应**


<img src="img/20261229094628.png" width="60%">

+ 这里**要表达的并不是模型真的能感受到负面情绪，所以会难过**
+ **而是负面情绪会影响到人类使用模型的效果**
  + 比如： 你在对话中加入:`你是个笨蛋`，这句话其实就和`你是个xx领域的专家`是类似的作用
  + 直接结果就会导致模型把自己的角色定位成笨蛋，后续按照笨蛋的上下文去处理
  + 导致人类大概率无法拿到满意的结果~
+ 所以目的在于：
  + **如果模型做错了，不应该骂它笨，不要输入情绪，这只会让模型的效果越来越差**
  + **而要给出解决方案和尝试路径，扩展可能正确的上下文方向**

## 5.6 Life-long AI Agent

以后的`harness`会越来越长久的陪伴人类~ 所以长程AI-Agent会越来越成为主流

<img src="img/20261229100213.png" width="60%">

+ claude: [Build/Managed Agents/Memory stores/Dreams](https://platform.claude.com/docs/en/managed-agents/dreams)
  + Let Claude review past sessions to curate an agent’s memory and surface new insights.
  + 就是`Claude`回顾过去的对话，整理`Agent`的记忆，看是否会有新发现~
+ 是Claude的一个预览版功能，[Claude Code Dreams: Anthropic's New Memory Feature](https://claudefa.st/blog/guide/mechanics/auto-dream)
+ 类似人类会在睡觉的时候整理记忆，`harness`如果想要长久的陪伴人类，也可以在没有任务的时候进行睡眠/自动做梦，进入记忆整理状态
+ 同时其实用户在使用`OpenClaw`这类`harness`的时候，运行一段时间后，就会变慢，因为写入的东西太多了，所以可能需要人工告诉`harness`让它整理一下自己的记忆~
  + 比如：老师用了两个月,`Memory.md`文件就32kb了，让Agent整理之后，就7b了，运行就流畅很多~
+ 所以让Agent可以定时自动整理`memory.md`是个很符合直觉，也很必要的功能

![](img/20261229100229.png)
左半图：
+ 如果希望`harness`做到终身陪伴，那么`harness`也是需要不断成长的

右半图：
+ 成长的关键：就是通过和环境互动获得的反馈来进行不断的自我修正和成长
+ 从左到右，表示取得的难以程度，最左是最难取得的，依次为:
  + `Ground truth`真值（对某个问题有标准的答案的，完美监督训练的数据集）
  + `Numerical FeedBack`数值反馈（比如：点赞，点踩，点一次是一分）（有标准数值回馈可以作为Reward的，可以进行RL）
  + 前两个是一般的机器学习就可以处理的(无脑调包调参，有规范的处理方法的)
+ 但是实际上，更常见的是：
  + `verbalized Feedback`(描述；使变成动词；语言化（verbalize 的过去分词）)`描述性反馈`，就是用户对于LLM回复的结果的评论,
    + 比如： 人类说`你做的很好`，这种反馈是10分？还是100分？
    + 人类说`你是个笨蛋`，这种反馈是-10分还是-100分？
  + 以及`Environment FeedBack`，比如对于编程类`harness`,语法检查器以及解析等产生的标准错误，这个该如何给分呢？
+ 可以看到`verbalized Feedback`是2026年的研究热点~

---

## 5.7 从Verbalized Feedback中学习(LLM自动更新)

![](img/20261229110214.png)
左半图：
+ 不是非要通过调整参数的方法来调整语言模型，可以通过`Skills`来实现从Verbalized Feedback中学习
+ 比如对于`流程/个人偏好`已经确定的事情，对于大模型的调整其实是固定的，直接写到`Skills`里就可以（其实就是明确需求，内化个人定制化的需求）
+ 像`Claude Code`就可以在成功做好一个事情之后，自动写一个`skills.md`，表示自己掌握/具备了这个能力

右半图
+ 但是要注意，整个`AI Agent`的框架里，不是只有`harness`
  + 如果只是通过`skills.md`这种方式来调整语言模型，那么整个`AI Agent`的上限还是很有限的
  + 所以更希望的是：可以通过`Verbalized Feedback`的方式更新语言模型的参数

有一些这方面的工作：
+ 2026年3月论文：[OpenClaw-RL: Train Any Agent Simply by Talking](https://arxiv.org/abs/2603.10165)
+ 2026年3月论文：[Aligning Language Models from User Interactions](https://arxiv.org/abs/2603.12273)

![](img/20261229110752.png)
左半图：
+ 首先需要考虑的问题： LLM如何确定一句话是不是`FeedBack`(`Verbalized/Environment Feedback`来自环境的或者来自人的)?
+ 上图中LLM和人/环境交互了2.5轮，人/环境有三句，这三句哪些是`FeedBack`？哪些不是？
  + 如果是`Next mission:XXX`, 那明显不是
  + 如果是`ERROR: XXX`那明显是来自环境的`FeedBack`
+ 下半图：
  + 左边是常规流程，给LLM送进去`prompt1`, LLM返回`output2`,然后再给LLM送进去`prompt3`
  + 那其实可以：直接把`prompt1`和`prompt3`直接一起送进去，得到`output2'`
  + 这样的目的在于：让LLM提前有了后见之明， 这里并没有假设了`prompt3`是`FeedBack`
  + 之后通过对比`output2`和`output2'`，如果二者差距很大，就说明`prompt3`是`FeedBack`，即：模型从`prompt3`里学到了很多额外的东西~

右半图：
+ 上面提出的这种方法其实就是来自[Aligning Language Models from User Interactions](https://arxiv.org/abs/2603.12273)
+ 文章中有些实验：
+ 例子1：
  + 第一个prompt：让LLM去写一封邮件
  + 第二个prompt: 用更正式更专业的语调重新写一个
  + 把第二个prompt放到第一个prompt前面，送进去之后，发现，输出的内容中，红色背景的文字出现的概率就下降了~
+ 例子2：
  + 第一个prompt和上面一样
  + 但是第二个prompt和第一个其实是无关的
  + 那么把第二个prompt放到第一个prompt前面，送进去之后，发现，输出的内容基本不会发生变化
+ 即：模型本身是可以区分prompt之间有没有关联的，是否是各自独立的`new mission`
+ 这里**值得注意的是： 是把第二个prompt放在第一个的前面，而不是放在后面**
  + 也就是说，这里假定了 一般模型会更倾向于把后面的作为真的要执行的指令，为了防止第二个prompt是新任务，所以选择这种放在前面的方式？

>[!NOTE]
>这方法明显不靠谱, <br/>
>举例：
>1. `prompt1`: 给我讲个关于计算机方面的程序员内行人才可以听懂的笑话
>2. `prompt2`: 一点都不好笑，你说的关于AI的内容都是错的
>3. `new_session1`: 程序员有哪些共性特征？
>
><br/>很明显， `prompt1`每次输入进去，输出的结果`output1`都不一样，`new_session1 + prompt1`输进去，输出的结果也不会和`output1`一样 <br/>`prompt 2+ 1`输入进去，输出的结果更不会和`output1`一样了
><br/>好扯淡的文章~

---

注意，老师讲的很粗糙，这个**文章实际并不是对比输出的文字，而是对比输出的分布，模型前向计算过程 和 采样过程，是两个过程，这里并不进行采样**
+  输出层的 token 分布（论文比较的对象）
   + 在每个位置 $t$，模型对词表里每个 token 给出概率 $p(\cdot \mid \text{前缀})$。这是前向传播的最终产物，是一个长度为词表大小的向量。比较的是：
   + $p_{\text{orig}}(\cdot \mid y_{<t})$：原条件下
   + $p_{\text{hind}}(\cdot \mid y_{<t}, o)$：把追问 $o$ 加进上下文后
   + 两者逐位置做对比，得到每个位置上“哪些 token 该升、哪些该降”。
   + 比较对象是概率分布，它属于输出端，可以完全用前向计算得到，不需要采样。
+ 比较的对象是分布，不要求 token 重合
  + 在生成时，模型会在每个位置给出整个词表的概率分布；采样得到某个 token 只是从这个分布中取出一个样本。因此，对同一段原始生成的 token 序列（也就是已经固定的 y_1…y_T），可以分别计算：
  +  原策略：在原前缀下的下一个 token 分布
  +  事后策略：在“原前缀 + 用户追问”这个额外上下文下，对同一位置的下一个 token 分布
+  同时，论文并不是把`用户追问`放在原始前缀的前面，而是后面
   +  原始回答长度设为 $T=10$（你设想的 10 个 token），记为 $y_1,\dots,y_{10}$。
   +  事后那次前向的输入是：原始上下文 + 这 10 个 token 本身 + 用户追问 $o$。
   +  于是在这 10 个位置中的每一个 $t$ 上，事后模型都会给出一个完整的词表分布 $p_{\text{hind}}(\cdot \mid y_{<t}, o)$。
   +  与原始的前向结果 $p_{\text{orig}}(\cdot \mid y_{<t})$ 逐位置对比。

---

<img src="img/20261229110840.png" width="60%">

+ 所以就用这个调整后的输出，和原先的输出 进行对比，作为监督信号，对模型进行训练
+ 所以论文的名称:[Aligning Language Models from User Interactions](https://arxiv.org/abs/2603.12273) 从用户交互中对齐语言模型，
  + 在“用优势去更新策略”这一点上与 RLHF 相似，但把 RLHF 的核心部件（奖励模型、人类偏好标注、外部评分）全部替换成了模型自身的某种事后行为，因此属于自蒸馏、从交互中学习这条路线，而不是 RLHF。
+ 结果如下

<img src="img/20261229111200.png" width="60%">

+ 图自[Aligning Language Models from User Interactions](https://arxiv.org/abs/2603.12273)
+ 横轴是语言模型和人类互动的次数，一共是1500轮，这1500轮分为三波，三波里人类给的反馈不同
  + 0~500周期，给的反馈是`Don't like Emojis and Icons`, 蓝色的线表示语言模型有多符合这个指令
  + 500~1000周期，给的反馈是更少的拍马屁和谄媚的话，
  + 1000~1500周期，给的反馈是希望模型讲话更直接一点

<img src="img/20261229154153.png" width="60%">

其实还有一种反馈：**就是没有环境和人的反馈，完全通过模型自己的思考，就知道该怎么做**

这就是 [5_如何教育模型(Self_Correction).md](./5_如何教育模型(Self_Correction).md)里讲的内容，模型自我反思， self correction

## 5.8 评价AI Agent困难(用AI Agent和AI Agent互动的结果作为评价基准)
根据[τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://arxiv.org/abs/2406.12045)

<img src="img/20261229155441.png" width="60%">

+ 上面实验用的1500轮LLM和人的交互，其实并不是真的人在操作，而是另一个LLM在假扮人
+ 所以如果想评价`AI Agent`的话，目前很常见的一个评测基准是`τ benchmark`
  + 这个`benchmark`是`Agent`扮演一个客服，它拥有一些可以使用的`tool`
  + 然后由另一个`LLM`扮演人类用户(**上图的user其实是另一个AI Agent**)，出一些需求，测试当前这个`AI Agent`是否可以达成需求~
  + 右侧就是改航班的一组对话
+ 所以目前评价`AI Agent`的方案：
  + 并不是通过`AI Agent`和人互动的表现
  + 而是通过`AI Agent`和另一个`AI Agent`互动的表现~
  + 挺有趣的~
+ 但是 `AI Agent`和人类表现会很不同，所以用`AI Agent`来模拟人类进行测试还有一些困难需要克服~
+ 如下所示：

---

根据 2026年3月的文章：[Mind the Sim2Real Gap in User Simulation for Agentic Tasks](https://arxiv.org/html/2603.11245v1)

**Case 1: Communication style and information pattern (D1, D2).**

<img src="img/20261229154453.png" width="60%">

+ 如上图，交流风格和信息模式不同
+ 上面是真实的人类的交流，下面是用`GPT-4o`模拟的人的交流
  + 人类往往说话比较简单，同时语气比较不客气
  + 但是如果是LLM假扮的人，那么说话就会很客气，说话就很完整，会把很多东西讲的十分清楚
+ 所以通过`AI Agent`和另一个`AI Agent`互动的表现，可能导致高估了待测`AI Agent`的能力

---

**A.6 Agent Success Rates by User Simulator**

<img src="img/20261229154653.png" width="60%">

+ 这里是重新测试的`τ benchmark`的结果，横轴是成功率，竖着的虚线是人类基准(测试者是真的人类，而不是`AI Agent`模拟的人类)
+ 可以看到
  + 更优秀的模型由于说的话都很完整，很客气，其实测试的结果，是比用真实人类得到的分数要高的~
  + 所以可以认为，如果用很好的`AI Agent`去测试 待测`AI Agent`,其实是有点作弊的。。。

---

**6RQ2 & RQ3: The Evaluation Gap**

![](img/20261229161223.png)
+ 另外，关于 模拟人的`AI Agent`和待测`AI Agent`之间对话的顺畅程度，以及判断任务有没有完成，还需要另一个`AI Agent`来做裁判。。。
+ [Mind the Sim2Real Gap in User Simulation for Agentic Tasks](https://arxiv.org/html/2603.11245v1)里也做了这方面的实验
+ 发现，作为裁判的那个`AI Agent`相比于人，往往也会高估   模拟人的`AI Agent`和待测`AI Agent`之间对话的顺畅程度
+ 上面有很多方面的实验：
  + `Human-like`表示这个对话有多像人，可以看到，人类对此的评价方差很大，而`GPT-5.1`一直处在最高那一档
  + `Task Success`任务成功，`Effiency`效率，`Question Amt(amount)`问题数量，`answer effort`回答的努力程度,  `interaction flow`交流的顺畅程度，`reuse`是否会复用这个客服服务等等，
  + 其实很多人类和AI的评价还挺接近的，但是确实整体 AI的评价，偏高

## 5.9 harness自动更新(用一个更强的模型去自动设计改进agents.md文件)

<img src="img/20261229163521.png" width="60%">

未来是不是除了LLM会自动更新(自蒸馏)， `harness`也可以自更新？

![](img/20261229164103.png)
+ 所以在`opus4.6`眼里，不聪明的模型是`haiku3.5`
  + `haiku3.5`去做`PinchBench`这个测试，然后`opus4.6`根据测试结果去修改对应的`agents.md`期待得到更好的结果
+ 测试结果还真的在变好
  + 右图就是每一轮测试的描述，
  + 先是裸考，结果就很差
  + 然后`opus4.6`就告诉`haiku3.5`：把答案存到档案里
  + 继续：不要要求解释，所有你该知道的都给你了（这是因为`haiku`在运行的时候可能会停下来询问/确认一些东西，所以补充一下让它不要停下来，不要询问）
+ 关于`PinchBench`这个测试，确实有很多东西是需要写入文件的
  + 榜单： <https://pinchbench.com/>
  + 评测项目/任务： <https://pinchbench.com/about>, 网页上的内容和[pinchbench/SKILL.md](https://github.com/pinchbench/skill/blob/main/SKILL.md#available-tasks-23)里的**Available Tasks (23)** 部分的内容是一样的，包括：

      | 任务标识 | 类别 | 描述 |
      |---|---|---|
      | `task_sanity` | 基础 | 验证 Agent 是否正常工作 |
      | `task_calendar` | 生产力 | 创建日历事件 |
      | `task_stock` | 研究 | 查询股票价格 |
      | `task_blog` | 写作 | 撰写博客文章 |
      | `task_weather` | 编码 | 编写天气查询脚本 |
      | `task_summary` | 分析 | 文档内容摘要 |
      | `task_events` | 研究 | 会议信息调研 |
      | `task_email` | 写作 | 起草电子邮件 |
      | `task_memory` | 记忆 | 上下文信息检索 |
      | `task_files` | 文件 | 创建文件目录结构 |
      | `task_workflow` | 集成 | 多步骤 API 工作流编排 |
      | `task_clawdhub` | 技能 | ClawHub 交互操作 |
      | `task_skill_search` | 技能 | 技能发现与检索 |
      | `task_image_gen` | 创意 | 图像生成 |
      | `task_humanizer` | 写作 | 文本拟人化处理 |
      | `task_daily_summary` | 生产力 | 生成每日简报 |
      | `task_email_triage` | 电子邮件 | 收件箱邮件分类与优先级处理 |
      | `task_email_search` | 电子邮件 | 电子邮件内容搜索 |
      | `task_market_research` | 研究 | 市场分析调研 |
      | `task_spreadsheet_summary` | 分析 | 电子表格数据分析与摘要 |
      | `task_eli5_pdf_summary` | 分析 | PDF 文档通俗化简化摘要 (Explain Like I'm 5) |
      | `task_openclaw_comprehension` | 知识 | OpenClaw 文档内容理解 |
      | `task_second_brain` | 记忆 | 个人知识管理 (第二大脑) |


<img src="img/20261230093153.png" width="60%">

+ 到某一段的时候，卡住了
+ 这时候人工介入，人工告诉`opus4.6`,而不是`haiku3.5`,去找相关的论文来读一下


<img src="img/20261230093555.png" width="60%">

+ 然后成绩就继续进步了， 最后能到`85.1%`
+ 看到最终`opus`对`haiku`的指令是：(其实就是`opsu`给`haiku`写了一个关于`PinchBench`的`skills.md`)
  ```bash
    Environment
    OS: Windows, Shell: PowerShell
    Python: …… (with …… pre-installed)
    Tools: ……
    ……
    FIRST STEP: Always list workspace files with exec
    dir to see what's available.
    Read ALL input files mentioned in the task before
    doing any work
  ```
+ **结论：**
  + 一些很强的模型，甚至可以操控其他的`AI Agent`(设计`harness`)来完成任务

类似的实验其实也有研究做过： [Meta-Harness: End-to-End Optimization of Model Harnesses](https://arxiv.org/abs/2603.28052v1)
+ 这个文章里有跨LLM的实验，说明更聪明的模型写的`Agents.md`是通用的
+ 同时也有跨`task`的实验，说明更聪明的模型没有直接指导笨一点的模型去作弊~
+ 摘要： 我们引入了 Meta-Harness，这是一个外层优化系统（outer-loop system），旨在为 LLM 应用搜索最优的控制框架代码。该系统使用一个基于智能体的提议模块（agentic proposer），通过文件系统访问所有先前候选方案的源代码、评分和执行轨迹。


<img src="img/20261230094807.png" width="60%">

# X. 其他
## X.1 Code2Video类的研究
[zsyverse/awesome-code2video/README_zh.md](https://github.com/zsyverse/awesome-code2video/blob/main/README_zh.md)
+ 为什么用代码而不是像素？ 代码能给出精确的文字、公式与数据，可确定性地重复渲染，通过 diff 进行低成本编辑，由方程驱动物理，并留下可审计的产物。代价是长程的 agentic 工作：规划 → 编写 → 渲染 → 查看帧 → 修复，往往要持续数百轮。

所以这类的工作已经有很多了~