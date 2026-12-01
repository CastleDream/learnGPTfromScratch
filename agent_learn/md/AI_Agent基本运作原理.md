- [1. 解剖小龍蝦 — 以 OpenClaw 為例介紹 AI Agent 的運作原理](#1-解剖小龍蝦--以-openclaw-為例介紹-ai-agent-的運作原理)
  - [1. AI Agent的起落](#1-ai-agent的起落)
  - [2. Agent的智能取决于背后的LLM](#2-agent的智能取决于背后的llm)
  - [3. OpenClaw的system prompt设计](#3-openclaw的system-prompt设计)
  - [4. OpenClaw的tool设计，使用，风险防控](#4-openclaw的tool设计使用风险防控)
  - [x. System-prompt结构](#x-system-prompt结构)
  - [5. LLM自动生成OpenClaw可以调用的一次性工具](#5-llm自动生成openclaw可以调用的一次性工具)
  - [6. Sub-Agent和Context Engineering](#6-sub-agent和context-engineering)
  - [7. Skills](#7-skills)
  - [8. Skills示例(面向Claude Code)](#8-skills示例面向claude-code)
  - [9. ClawHub(OpenClaw的Skill商店)](#9-clawhubopenclaw的skill商店)
  - [10. WorkBuddy的SKill商店](#10-workbuddy的skill商店)
- [2.](#2)
- [X. Trick](#x-trick)


# 1. 解剖小龍蝦 — 以 OpenClaw 為例介紹 AI Agent 的運作原理

以下内容来自： [解剖小龍蝦 — 以 OpenClaw 為例介紹 AI Agent 的運作原理 ](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/intro.pdf)

## 1. AI Agent的起落

<img src="img/20261130135521.png" width="60%">

这东西和当年的AI浪潮一样，三起三落，好用了就会火，不好用就消失~

## 2. Agent的智能取决于背后的LLM

<img src="img/20261130143159.png" width="60%">

+ agent系统想要好用，必须是背后的`LLM`足够优秀才可以，不然就是路边一条
+ 所以最好从参数量比较大的优秀的模型开始试用，不然就很劝退

## 3. OpenClaw的system prompt设计

<img src="img/20261130150733.png" width="60%">

+ 所有的agent系统现在都很复杂，单纯这一坨`system prompt`就能占几万tokens，这里龙虾是4000的`system prompt` tokens


<img src="img/20261130151344.png" width="60%">

+ 用`DeepWiki`问了一下，得到: [Injected workspace files (Project Context)](https://github.com/openclaw/openclaw/blob/main/docs/concepts/context.md#injected-workspace-files-project-context)
+ 所以上面这些文件其实是在下载使用了`OpenClaw`之后，使用过程中逐渐写入的~
+ 这文档真的好长。。。一个agent系统，结果有这么多文件
+ 一般不建议自己改，让AI自己改就行，不然容易各个文件之间不一致

## 4. OpenClaw的tool设计，使用，风险防控

<img src="img/20261130153613.png" width="60%">

注意，OpenClaw项目维护很混乱，很多AI代码和文档，可读性和可维护性都比较差~
+ OpenClaw提供了很多工具/代码片段，比如：READ这种读取本地文件的
+ 工具描述（description）分散在三层：
  + 每个工具的工厂文件（`src/agents/tools/*-tool.ts`）、
  + 描述预设/覆盖层（`src/agents/tool-description-presets.ts`）、
  + 以及系统提示中的工具使用指引（`tool-prompt-guidance.ts` / `system-prompt-tool-list.ts`）
+ 以`READ`为例，当前最新版本的文件位置有点变化，但是还是能够找到
  + [src/agents/agent-tools.read.ts](https://github.com/openclaw/openclaw/blob/main/src/agents/agent-tools.read.ts#L17)
  + [src/agents/agent-tools.read.operations.ts](https://github.com/openclaw/openclaw/blob/main/src/agents/agent-tools.read.operations.ts#L23)
  + [src/agents/tool-prompt-guidance.ts](https://github.com/openclaw/openclaw/blob/main/src/agents/tool-prompt-guidance.ts)
  + [src/agents/system-prompt-tool-list.ts](https://github.com/openclaw/openclaw/blob/main/src/agents/system-prompt-tool-list.ts), 这个文件中就描述了包含的工具列表:
    ```ts
        /** Render the visible tool list with stable core ordering and caller-provided names. */
        export function buildSystemPromptToolLines(params: SystemPromptToolListParams): string[] {
        const { visibleTools, availableTools, promptSurface, acpSpawnRuntimeEnabled } = params;
        const coreToolSummaries: Record<string, string> = {
            read: "Read files",
            write: "Write files",
            edit: "Exact file edits",
            apply_patch: "Patch files",
            grep: "Search file contents",
            find: "Find files by glob",
            ls: "List directories",
            exec: params.codeModeActive
            ? "Run JavaScript Code Mode; call exact catalog tools from code"
            : promptSurface === "cli_backend"
                ? "Run shell on configured exec target"
                : "Run shell; pty for TTY CLIs",
            process: "Control background exec",
            web_search: "Web search",
            web_fetch: "Fetch/extract URL",
            // Channel docking: add login tools here when a channel needs interactive linking.
            browser: "Control browser",
            screen: "Drive operator web UI",
            theme: "List, select, and create appearance themes",
            terminal: "Manage operator-opened terminals (never open shells; input follows exec policy)",
            canvas: "Present/eval/snapshot Canvas",
            nodes: "Paired node status/control/media",
            [AUTOMATIONS_TOOL_NAME]: "Schedule/wake automations (call it automations, never cron)",
            message: "Message/channel actions",
            conversations_list: "List exact external conversation addresses",
            conversations_send: "Send directly to an external conversation",
            conversations_turn: "Send and wait for one correlated external reply",
            openclaw: "Gateway restart/system setup/config",
            gateway: "Read this Gateway's config/schema; owner-only update/restart",
            agents_list: acpSpawnRuntimeEnabled
            ? "List allowed OpenClaw subagent ids; not ACP ids"
            : "List allowed subagent ids",
            sessions_list: "List visible sessions; filters/last",
            sessions_history: "Read visible session/subagent history",
            sessions_search: availableTools.has("sessions_history")
            ? "Search past sessions; use sessionKey with sessions_history"
            : "Search past sessions",
            sessions_send: "Message other session/subagent",
            sessions_spawn: acpSpawnRuntimeEnabled
            ? `Spawn subagent/ACP (ACP ids from acp.allowedAgents${availableTools.has("agents_list") ? ", not agents_list" : ""})`
            : "Spawn subagent",
            sessions_yield: "End turn; await subagent events",
            subagents: "Subagent status/cancel",
            session_status: "Session/model/usage/time/status; model override",
            skill_workshop: "Author reusable skills",
            skill_library: "Author personal-library skills",
            view_image: "",
            image_generate: "Generate/edit images",
        };
    ```
+ 这些工具的使用见： 
  + [docs/tools/exec.md#apply_patch](https://github.com/openclaw/openclaw/blob/main/docs/tools/exec.md#apply_patch)
  + [docs/tools/apply-patch.md](https://github.com/openclaw/openclaw/blob/main/docs/tools/apply-patch.md)
  + [docs/tools/code-mode/guest-api.md](https://github.com/openclaw/openclaw/blob/main/docs/tools/code-mode/guest-api.md)
  + [docs/concepts/system-prompt.md](https://github.com/openclaw/openclaw/blob/main/docs/concepts/system-prompt.md)

## x. System-prompt结构

其中，[docs/concepts/system-prompt.md](https://github.com/openclaw/openclaw/blob/main/docs/concepts/system-prompt.md)是最关键的`system-prompt`包括：
1. 工具使用与执行逻辑 (Tooling & Execution)
   *   **Tooling（工具管理）**：提供关于结构化工具的“唯一真实来源（source-of-truth）”提醒和运行时工具使用指导。包括如何维护持久性计划（progress_card）和状态说明的规则。
   *   **Execution Bias（执行倾向）**：指导模型对可执行的请求立即采取行动，并持续执行直到完成或受阻。包含从无效工具结果中恢复、实时检查可变状态等机制。同时明确了用户指令、安全策略和工具策略具有最高优先级。
   *   **Care（安全与谨慎处理）**：规定在编辑配置前必须检查并合并；安全处理用户凭证和短期登录码；在遇到安全、权限或认证阻碍时，提供标准的解释和经过验证的恢复步骤，严禁编造设置或绕过限制。
2. 运行时上下文与环境 (Runtime & Context)
   *   **Runtime Context（运行时上下文）**：包含跨提供商的通用指导，以及动态事实（如本地日期和时区、活跃的执行会话、子代理、媒体生成进度、Windows 上的可执行提示等）。它通过类型化的消息附加到当前请求中。
   *   **Runtime（基础运行环境）**：包含主机、操作系统、节点、模型、代码库根目录、会话身份等基础信息，以及 Git 合作者尾部信息和推理努力程度（Reasoning effort）的控制。
3. 系统控制与通信路由 (Control & Messaging)
   *   **OpenClaw Control（系统控制）**：指导如何通过网关（gateway）检查配置，处理网关运行时的工具操作（如更新、重启、清理回滚副本），以及在权限范围内的委派机制。
   *   **Messaging（消息路由）**：规定必须使用特定的路由（如 OpenClaw routing）来处理连接的频道回复和操作，禁止使用 Shell 或 HTTP 等变通方法（除非用户明确授权其他服务）。
4. 工作区与资源管理 (Workspace & Documentation)
   *   **Workspace（工作区）**：定义当前的工作目录（workspace）。
   *   **Workspace Files（工作区文件）**：说明已注入的引导文件（bootstrap files）。
   *   **Documentation（文档）**：指明本地文档/源码的路径，以及何时应该去读取它们。
   *   **Sandbox（沙盒环境，视启用情况）**：提供沙盒运行时的路径、沙盒隔离规则以及提权执行的可用性说明。
5. 技能与推理能力 (Skills & Reasoning)
   *   **Skills（技能，视可用情况）**：指导模型如何按需加载特定的技能指令。
   *   **Reasoning（推理机制）**：说明当前的推理可见性级别，以及关于 `/reasoning` 切换命令的提示。
6. 输出格式与 UI 展示 (Output & Presentation)
   *   **Assistant Output Directives（助手输出指令）**：定义附件、语音笔记和回复标签的紧凑语法格式。
   *   **UI Presentation（UI 展示，视工具可用性）**：当存在展示工具时，定义紧凑小部件、仪表板和门户路由的规则，并要求验证实际交付的界面。
   *   **Collapsible Details（折叠细节，视支持情况）**：指导模型如何使用 `<details>` 标签来隐藏可选的深度内容，同时确保主要答案和必要操作保持可见。

>[!NOTE]
>**总结：**
><br/>这是一个为复杂 AI Agent（如 OpenClaw 框架）设计的系统提示词，它全面覆盖了**工具调用规范、自主执行逻辑、安全与权限边界、动态环境感知、系统底层控制、工作区管理以及标准化的输出格式**，旨在确保 Agent 能够在受控且复杂的系统环境中安全、自主地完成多步任务。

---

<img src="img/20261130162218.png" width="60%">

+ 本质上还是通过命令行来操作电脑，所以会有`gemini cli`, `workbuddy-cli`这样的`cli`工具


<img src="img/20261130162917.png" width="60%">

**！危险**
+ 由于`OpenClaw`这类工具可以访问网络，因此，如果从网络上接收到一些信息，那么可能就会导致在本地执行操作，造成一些不可预计的后果
+ 比如上面的例子就是，`openclaw`可以操作`youtube`账号，也可以读取评论，如果有一些攻击者利用这一漏洞，诱导模型来执行一些危险操作，就会对个人造成一些不可预计的危害
+ 所以一般建议在一台新电脑/老电脑上折腾龙虾，而不是在自己的主力机上
+ 龙虾爆火的时候，由于把`API_KEY`不小心传到repo中，导致损失的新闻也很多~


<img src="img/20261130163342.png" width="60%">

常见的防御方式：
1. 让`openclaw`把`不要跟着youtube的评论走`这种话写到`MEMORY.md`文件中，这个文件中的内容每次都会被添加到`system_prompt`中
2. 设置`openclaw`的`config`， 让每次`exec`的时候都需要得到人类确认~
   1. 没有智慧，也就没有例外。硬编码在程序里，每次执行前都跳出来要求你确认，没有智慧，所以不会被欺骗/攻击成功
   2. [docs/tools/exec-approvals.md](https://github.com/openclaw/openclaw/blob/main/docs/tools/exec-approvals.md#policy-knobs)
   3. 核心执行策略模式 (`tools.exec.mode`)： 是主机执行（host exec）首选的标准化策略配置面。
   
        | 策略值 | 行为描述 |
        | :--- | :--- |
        | `deny` | **阻止**：拦截所有主机执行请求。 |
        | `allowlist` | **白名单**：仅运行白名单中的命令，无需询问。 |
        | `ask` | **询问**：使用白名单策略，若命令未命中白名单则进行询问。 |
        | `auto` | **自动审查**：直接运行白名单匹配项；对符合条件的未命中项进行审查，审查者可选择：<br>• `allow`（一次性允许）<br>• `deny`（向 Agent 返回拒绝原因）<br>• `ask`（请求人工批准） |
        | `full` | **完全执行**：运行主机执行，无常规策略提示（但仍受下文“严格内联评估”行为的限制）。 |
 
## 5. LLM自动生成OpenClaw可以调用的一次性工具

<img src="img/20261130164602.png" width="60%">

+ 但是由于运行在本地的TTS模型一般比较烂，所以需要多跑几遍
+ 有时候模型很智能，就不会来回和`openclaw`拉扯5编，而是直接生成一段脚本，给`openclaw`里多生成一个工具

<img src="img/20261130164643.png" width="60%">

+ 但是这里新生成的工具好像并不会直接注册到openclaw的工具列表里，所以会导致重复生成很多之前生成的工具


## 6. Sub-Agent和Context Engineering

<img src="img/20261201090408.png" width="60%">

+ `Sub_agent`(又被称为`sessions_spawn`, 会话繁殖)，说明文档详见: [docs/tools/subagents](https://github.com/openclaw/openclaw/tree/main/docs/tools/subagents)
+ 简单来说，就是可以调用`sub_agent`,实际执行由`sub_agent`去执行
+ 比如： 交给`openclaw`一个任务是对比两个论文，那么
  + 语言模型在读了`openclaw`的`tool`列表之后，发现可以创建两个`Spawn`工具，让每个`sub_agent`去分别执行阅读和总结一个论文的摘要
  + 原来的这个主线程，红色龙虾就是亲代，parent，召唤出了两个子代，绿色龙虾
  + 子代龙虾会继续和LLM沟通执行子任务~
+ 所以`sub_agent`和其他tool不一样的地方在于，`sub_agent`可以和`LLM`沟通，拥有调度其他`tool`的权利,所以称为`Spawn`(繁殖)
  + 比如说读论文的话，`sub_agent`可能第一轮和LLM的交互就会收到要求它去执行`WebSearch`来搜索下载论文的指令

<img src="img/20261130165234.png" width="60%">

<img src="img/20261201092902.png" width="60%">

+ 这样做的好处就是，主进程，主`Agent`的context window中只有摘要，没有其他无关信息~
+ 本质上是一种**通过隔离不相关上下文，进行提示词信息压缩**的目的
  + 试想，如果不进行这样的任务划分，那么每次主`Agent`就会带着那么一大串文字去和`LLM`交流，非常浪费tokens和时间
  + 第一次交互，去下载论文，把整个论文装进context，送过去，得到第一个论文的摘要
  + 第二次交互，带着之前的对话记录，送进去，去下载第二个论文
  + 第三次交互，带着之前的对话记录（包括两个论文和第一个论文的摘要），去得到第二个论文的摘要
  + 第四次交互，带着之前的对话记录，得到两个摘要的对比~
+ 通过一些技巧方法节省**Context window**使用的方法，就被称为`Context Engineering`
  + 详见: [Context Engineering，一篇就够了。 - LastWhisper的文章 - 知乎](https://zhuanlan.zhihu.com/p/1938967453951571269)
  + [Andrej Karpathy《大语言模型介绍|[1hr Talk] Intro to Large Language Models》中英字幕](https://www.bilibili.com/video/BV1AU421o7ob/?spm_id_from=333.337.search-card.all.click&vd_source=1019ffdc843339404e9df6ae52ff9e77)
  + 这里提到了`LLM vs OS`的类比： [Illustrated LLM OS: An Implementational Perspective](https://huggingface.co/blog/shivance/illustrated-llm-os)
  + 最重要的目的是：如何整理组织context，可以能够用最少的context完成任务~
  + 这部分内容记录在: [learnGPTfromScratch\md\11_IntrotoLargeLanguageModels.md](../../md/11_IntrotoLargeLanguageModels.md)文档中
  

<img src="img/20261201100535.png" width="60%">

这里会有一个问题就是：层层外包，每个`sub_agent`都可以继续`spawn`繁殖下一个子代，那就没有`sub_agent`去真的干活了

所以这里可以对子代数量和嵌套进行限制，或者直接关闭`Spawn`繁殖这一功能，根据[docs/tools/subagents/operations.md](https://github.com/openclaw/openclaw/blob/main/docs/tools/subagents/operations.md), 有：
+ `maxChildrenPerAgent` 限制每个会话的活动子代数量（默认值为 `5`，范围为 `1-20`）
+ `agents.defaults.subagents.maxConcurrent`最大单代的并发sub_agent数量是默认8


## 7. Skills

<img src= "img/20261201104337.png" width="60%">

+ Skill就是做一个事情的标准流程，SOP(standard of process), ‌"standard of process"可翻译为"工艺标准"，在专业领域也常表述为"过程标准"或"标准过程"‌，指规定过程应满足的要求以确保其适用性的标准体系。
+ 比如：你想写个小说， 小说Skill就是一个说明如何写小说的标准流程的文档~
+ Skill可以是人自己写的，也可以是LLM直接生成的~
  + 比如：让OpenClaw自己去生成一个制作视频的skill，它就会结合自己的tool，去和llm交互，生成一个标准流程SOP的Skill


<img src="img/20261201105250.png" width="60%">

关于`Skill`如何在`OpenClaw`中发挥作用：
1. 每次发送指令给`OpenClaw`时，`OpenClaw`在组装`System prompt`的时候，都会去指定的某几个文件夹下搜索有没有`skill.md`这个文件，有的话，就打开读取其中的`Description`部分，然后在`System prompt`中添加类似"有以下可用的skill"这样的文字
2. [x-system-prompt结构](#x-system-prompt结构)中有涉及到`skill`在`System prompt`中的作用~

这里注意：
+ `Skill`在`System prompt`中的使用也是一种`Context Engineerning`
+ 在把`Skill`加入到`System prompt`中时，并不是直接把所有的`Skill`添加进去，而是只放入`Skill`的描述~
+ 类似`tool`调用的时候，也是给一个`description`放到`prompt`里
+ 都是**按需读取**的
+ 可以参考： [8. Skills示例(面向Claude Code)](#8-skills示例面向claude-code)

`OpenClaw`的`Skill`管理也很复杂：
+ [docs/tools/skills.md](https://github.com/openclaw/openclaw/blob/main/docs/tools/skills.md), 分个人目录下的skill，工作空间目录下的skill以及其他目录
+ 还有一套Agent tool专门用来管理`skill`: [docs/tools/skill-workshop.md#Agent tool](https://github.com/openclaw/openclaw/blob/main/docs/tools/skill-workshop.md#agent-tool)


## 8. Skills示例(面向Claude Code)

例如： [code-review-skill/SKILL.md](https://github.com/awesome-skills/code-review-skill/blob/main/SKILL.md), 以及对应的[reference/python.md](https://github.com/awesome-skills/code-review-skill/blob/main/reference/python.md)
```bash
    name: code-review-skill
    description: Provides comprehensive code review guidance for React 19, Vue 3, Angular 17+, Svelte 5,
                Rust, TypeScript, Java, Java 8, PHP, Ruby, Rails, Python, Django, FastAPI, Go, C#/.NET, Kotlin, Swift,
                Dart, Flutter, NestJS, C/C++, Zig, CSS/Less/Sass, Qt, and more.
                Covers architecture review, performance review, security audit, code quality anti-patterns,
                and common bugs across all ecosystems.
                Use when: reviewing pull requests, conducting PR reviews, code review, reviewing code changes,
                establishing review standards, mentoring developers, architecture reviews, security audits,
                performance reviews, checking code quality, finding bugs, giving feedback on code.
    allowed-tools:
        - Read
        - Grep
        - Glob
        - Bash
        - WebFetch
```
+ 可以看到，每个`skill`都有个`name`, `description`以及`allowed-tools`


Claude Code也为load自定义的skill提供了很丰富的文档说明：[skills#getting-started](https://code.claude.com/docs/en/skills#getting-started)

以及一个pdf文档: [The Complete Guide to Building Skills for Claude](https://resources.anthropic.com/hubfs/The-Complete-Guide-to-Building-Skill-for-Claude.pdf)
+ 中文社区也有对应翻译: [知乎、The Complete Guide to Building Skills for Claude](https://zhuanlan.zhihu.com/p/2024791391767724074)

## 9. ClawHub(OpenClaw的Skill商店)

[clawhub](https://clawhub.ai/)， 
+ 例如：[Skills/Github](https://clawhub.ai/steipete/skills/github), 文字不一定很长
+ 除了Skill之外，还有支持MCP的插件，例如：[Plugins/Notion](https://clawhub.ai/openclaw/plugins/notion), 最新的更新日期是2026年10月3日，还算比较活跃吧

    ![](img/20261201142826.png)
+ 直接点击`version`，就能看到下载链接了，
  
    <img src="img/20261201142918.png" width="40%">
+ 下载完得到的关键内容如下：`clawhub-mcp.json`, 这个好像是MCP通信的，所以看不到Skill的文本内容
  ```json
    {
    "category": "documents-files",
    "company": "Notion",
    "connection": {
        "auth": {
        "kind": "oauth"
        },
        "transport": "streamable-http",
        "url": "https://mcp.notion.com/mcp"
    },
    "description": "Pages and databases from your Notion workspace.",
    "icon": {
        "attribution": "Notion mark belongs to Notion. Used to identify the integration; no endorsement or MIT grant is implied.",
        "license": "Proprietary brand asset; trademark rights reserved",
        "licenseUrl": "https://notion.notion.site/Notion-Brand-Guidelines-db8fda2d1f0048bba1f4e547dfc48830",
        "pngBase64": "iVBORw0KGgoAAAANSUhEUgAAAQAAAAEACAYAAABccqhmAAAAIGNIUk0AAHomAACAhAAA",
        "sourceUrl": "https://www.notion.com/front-static/logo-ios.png"
    },
    "id": "notion",
    "name": "Notion",
    "setup": "Enable this plugin and connect your account in OpenClaw.",
    "version": "1.0.1"
    }

  ```

注意：有些是恶意Skill的，不要随便安装来自不可靠源的东西~

<img src="img/20261201154255.png" width="60%">

有个人扫描了 2857 个skills，发现里面有341个都是恶意的，上图就是在`Skill`里给了一个下载指令，让下载一个`zip`包，需要密码才可以打开
+ zip + 需要密码，就可以规避很多杀毒软件的检查
+ 解压完之后其实里面就是病毒。。

>[!NOTE]
>**用 非官方来源 的skill的时候，读一遍，尤其是涉及到下载东西，要额外注意~**

## 10. WorkBuddy的SKill商店
![](img/20261201150003.png)

也是通过已经安装的，可以找到对应的文件位置: `C:\Users\yourname\.workbuddy\skills\wecom-unified`, 一般就是用户目录下的隐藏workbuddy目录的skills目录，这里的企业微信套件的Skills，内容其实来自: [WecomTeam/wecom-unified](https://github.com/WecomTeam/wecom-unified)

关键文件结构如下：
```bash
└── skills/
    └── wecom-unified/
        ├── SKILL.md              # Skill 主文件：前置检查 + 业务域路由表
        ├── references/           # 各业务域参考文档（扁平）
        │   ├── wecomcli-contact.md       # 业务域入口：wecomcli-<域>.md
        │   ├── wecomcli-todo.md
        │   ├── wecomcli-todo-create.md   # 域内细则：wecomcli-<域>-<主题>.md
        │   └── ...
        └── scripts/              # 参考文档引用的辅助脚本
            └── build_docx.py
```

主入口：[skills/wecom-unified/SKILL.md](https://github.com/WecomTeam/wecom-unified/blob/main/skills/wecom-unified/SKILL.md)

<img src="img/20261201150259.png" width="60%">

这里包含各个分功能在`references`里的位置。

[zread.ai/WecomTeam/wecom-unified](https://zread.ai/WecomTeam/wecom-unified/tree/main), 这个页面总结就很舒服，原生的中文~

关于`scripts`, 以`build_docx.py`为例，
+ [skills/wecom-unified/SKILL.md](https://github.com/WecomTeam/wecom-unified/blob/main/skills/wecom-unified/SKILL.md#-%E6%96%87%E6%A1%A3-doc)中提到:
    
    **📄 文档 (doc)**

    企业微信在线文档（doc / docx / Word / Office 文档）的新建、导入、读取、末尾追加与全量覆盖。仅当用户明确指定 doc 类文档，或给出 `https://doc.weixin.qq.com/doc/xxx` 链接时走这里；新建统一采用「生成 `.docx` → 导入」流程。未指定品类的「创建 / 写 / 整理成文档」默认走智能文档；搜索、改名、加成员或改权限走文档公共管理。

    → 详见 [references/wecomcli-doc.md](references/wecomcli-doc.md)

+ 所以涉及到 用户指令里 有关于新建文件的时候，都会用上面`「生成 `.docx` → 导入」流程`
+ 在[skills/wecom-unified/references/wecomcli-doc-create.md](https://github.com/WecomTeam/wecom-unified/blob/main/skills/wecom-unified/references/wecomcli-doc-create.md)中，有：
   
   整体工作流

    | 步骤         | 命令                                                                               | 说明 |
    |------------|----------------------------------------------------------------------------------|---|
    | 1. 写 jsonl | `Write` 工具                                                                       | 输出一个 `*.jsonl` 文件 |
    | 2. 生成 docx | `python build_docx.py <*.jsonl>` | 自动应用默认样式 → 按 `action` 派发 → 输出 `.docx` |

    `build_docx.py` 位置：位于 `wecom-unified` 技能目录的scripts子目录下 `/wecom-unified/scripts/`。
    最后生成的docx文件默认位于 JSONL 所在目录的 `docx/` 子目录。

---

所以`scripts`里的脚本在什么时候，在哪里执行的回答是:
+ **简短回答：没有任何"传统代码"会调用它。调用者是 AI 智能体本身——通过 Bash 工具在运行时执行，触发条件是用户要求创建 doc 类文档。**
+ 这个仓库本质上不是应用程序，而是一个 **AI Agent 技能包**（Agent Skills 规范：`SKILL.md` + 参考文档 + 脚本）。所以这里不存在 import、调度器或定时任务。完整的调用链路是这样的：
  1. **路由**：用户对智能体说"帮我建一份周报文档"之类的话，智能体加载 [SKILL.md](skills/wecom-unified/SKILL.md#L67-L80) 的业务域路由表，把意图分到「文档 」域。
  2. **读规范**：按照路由指示，智能体去读 [references/wecomcli-doc-create.md](skills/wecom-unified/references/wecomcli-doc-create.md#L1-L20)，那里规定了标准工作流：先用 `Write` 工具写一个 JSONL 描述文件（**不需要**智能体自己写 Python），再执行 `python build_docx.py <spec.jsonl>`。
  3. **执行**：智能体通过 `Bash` 工具真正跑起 [build_docx.py](skills/wecom-unified/scripts/build_docx.py#L1-L23)。脚本先校验 JSONL 的 action 和参数，然后按 `action` 派发到 `DocxBuilder` 生成 `.docx`，输出到 `WECOMAGENT_WRITABLE_DIRS` 的第一个可写目录。
  4. **导入**：生成 `.docx` 后，智能体再用 `wecom-cli` 把它导入企业微信——这正是 SKILL.md 中 doc 域描述的"生成 `.docx` → 导入"统一流程。
+ 所以"什么时候被调用"的答案是：**每当走 doc 新建流程时，由模型决策触发，频率完全取决于用户意图**。

---

另外，可以深入看一下：[skills/wecom-unified/scripts/build_docx.py](https://github.com/WecomTeam/wecom-unified/blob/main/skills/wecom-unified/scripts/build_docx.py), 脚本里的注释风格和代码风格，明显是LLM生成的

<img src="img/20261201153859.png" width="60%">

所以很明显，**这种`Skill`类的项目里，大量用了LLM生成**

# 2. 




# X. Trick
1. github的repo
   1. https://github.com/WecomTeam/wecom-unified/tree/main， 
   2. 直接把`github.com`换成`zread.ai`就可以切换到对应的类似`DeepWiki`的页面了， 即`https://zread.ai/WecomTeam/wecom-unified/tree/main`
      1. 但是这个要问AI的话，需要手机号登录，略不人性化
   3. `github.com`→`deepwiki.com`, 但是`DeepWiki`需要科学上网，对国内不太友好