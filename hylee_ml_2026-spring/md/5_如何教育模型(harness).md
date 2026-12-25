
- [5. Harness Engineering](#5-harness-engineering)
  - [5.1 测试语言模型作为 AI Agent的能力](#51-测试语言模型作为-ai-agent的能力)
  - [5.2 如何强化AI Agent(harness)](#52-如何强化ai-agentharness)
    - [5.2.1 什么是harness](#521-什么是harness)
    - [5.2.2 Claude关于harness的使用说明](#522-claude关于harness的使用说明)
    - [5.2.3 强化AI Agent](#523-强化ai-agent)
  - [5.3 prompt vs context vs harness engineering](#53-prompt-vs-context-vs-harness-engineering)
  - [5.4 harness engineering的一些基本方法](#54-harness-engineering的一些基本方法)
    - [5.4.1 人类语言控制认知框架(怎么换harness工具?agents.md文件有用吗?agents.md该如何写?)](#541-人类语言控制认知框架怎么换harness工具agentsmd文件有用吗agentsmd该如何写)
    - [5.4.2 工具控制能力边界(什么样的工具LLM更适合)](#542-工具控制能力边界什么样的工具llm更适合)


以下内容来自: 
+ ppt的pdf文件：
  + [如何教育模型 - 1 Harness Engineering](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/harness.pdf)
  + [如何教育模型 - 2 Self-Correction](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/Self-Correction.pdf)
+ 视频: 
  + [Harness Engineering：有时候语言模型不是不够聪明，只是没有人类好好引导](https://www.bilibili.com/video/BV1iqVm68EwW/?spm_id_from=333.788.videopod.episodes&vd_source=1019ffdc843339404e9df6ae52ff9e77&p=13)
  + [AI 能自我修正吗？从 decoding、workflow 到 reasoning 的技术发展整理](https://www.bilibili.com/video/BV1iqVm68EwW/?spm_id_from=333.788.videopod.episodes&vd_source=1019ffdc843339404e9df6ae52ff9e77&p=15)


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


### 5.4.2 工具控制能力边界(什么样的工具LLM更适合)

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



<https://justin.poehnelt.com/posts/rewrite-your-cli-for-ai-agents/>