- [3. AI Agent 對於工作帶來的衝擊 - 以學術研究為例](#3-ai-agent-對於工作帶來的衝擊---以學術研究為例)
  - [3.1 政治经济学教授用CC写论文](#31-政治经济学教授用cc写论文)
  - [3.2 博士生 vs AI(效率 vs 质量)](#32-博士生-vs-ai效率-vs-质量)
  - [3.3 如何用Claude Code写论文( 1\_Agent写论文)](#33-如何用claude-code写论文-1_agent写论文)
  - [3.4 Andrej Karpathy的autoresearch( 2\_Agent优化实验)](#34-andrej-karpathy的autoresearch-2_agent优化实验)
  - [3.5  3\_Agent找创新点](#35--3_agent找创新点)
  - [3.6 4\_Agent Review论文](#36-4_agent-review论文)
  - [3.7 AI Agent写论文+审论文比赛(Agent狼人杀闯进科研圈)](#37-ai-agent写论文审论文比赛agent狼人杀闯进科研圈)
  - [3.8 总结](#38-总结)

以下内容来自: [AI Agent - 2](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/agent_era.pdf)

# 3. AI Agent 對於工作帶來的衝擊 - 以學術研究為例

## 3.1 政治经济学教授用CC写论文
<img src="img/20261208094452.png" width="60%">

+ 这个教授就是用`Claude Code`写论文，用了很长的一个prompt，如下：
  + [vbm-replication-extension/INSTRUCTIONS.md](https://github.com/andybhall/vbm-replication-extension/blob/main/INSTRUCTIONS.md)
  + 805行~
  + 整体的做法是：先给了AI一篇自己过去的论文，然后基于此，去提要求进行预测
  + 这是直接生成的论文: [output/paper/vbm_extension_paper.pdf](https://github.com/andybhall/vbm-replication-extension/blob/main/output/paper/vbm_extension_paper.pdf), 其实是直接写的`Tex`，有`Tex`文件，`tables`和`figures`文件夹, 还有`references.bib`文件~很全面。甚至还有文章的`md`文件~
+ 提示词说明：
  + **一、 项目核心目标**
    1. **复现基线**：使用原作者公开的代码和数据，复现 Thompson 等人 (2020) 发表在 PNAS 上的论文《全民邮寄投票对党派投票率或选票份额没有影响》。
    2. **数据扩展**：将原研究（截至2018年）的数据扩展至 **2024年**，覆盖加利福尼亚州、犹他州和华盛顿州。
    3. **科学验证**：检验在“后疫情时代（Post-COVID）”，原论文“邮寄投票无党派偏向性”的结论是否依然成立。
    4. **技术栈迁移**：要求 AI 将原论文的 **Stata** 代码逻辑，概念性地翻译并实现为 **Python** 代码。
  + **二、 核心工作流**
    *   **Phase 0: 项目设置与原始材料准备**
        *   **做什么**：建立标准化的数据科学项目目录结构；从 GitHub 下载原论文的 Stata 代码和原始数据；审查数据结构；制定 Stata 到 Python 的等价命令映射表（如将 Stata 的 `reghdfe` 映射为 Python 的 `linearmodels.PanelOLS`）。
    *   **Phase 1: 文献综述与背景研究**
        *   **做什么**：总结原论文的研究问题、识别策略（双重差分法 DID）和核心公式；进行文献综述。
        *   **⚠️ 关键约束**：**强制要求 AI 验证每一篇引用的文献是否真实存在**（Verified? Yes/No），这是为了防止 LLM 常见的“文献幻觉（Hallucination）”。
    *   **Phase 2: 使用原始数据进行复现**
        *   **做什么**：用 Python 加载原数据，重新跑出原论文的 Table 2（党派结果）和 Table 3（参与度结果）。
        *   **验收**：生成对比表，如果复现结果与原文差异超过 10%，必须排查是数据、设定还是计算包导致的差异。
    *   **Phase 3: 扩展数据收集**
        *   **做什么**：指导 AI 去收集 2020-2024 年的新数据。包括加州（VCA法案新增的邮寄投票县）、犹他州、华盛顿州的县级选举结果，以及人口普查局的 CVAP（适龄公民人口）数据。
    *   **Phase 4: 数据合并与预处理**
        *   **做什么**：典型的数据工程（Data Engineering）阶段。统一新旧数据的变量名，构造衍生变量（如两党得票率、投票率），将 1996-2018 年的原数据与 2020-2024 年的新数据拼接（Append），并输出描述性统计。
    *   **Phase 5: 扩展实证分析**
        *   **做什么**：使用合并后的全量数据重新运行 DID 模型。包括：主效应回归、时期异质性检验（加入 `VBM × Post2018` 交互项）、加州单独分析、以及事件研究法（Event Study）绘制动态效应图，最后进行稳健性检验（如剔除2020年异常数据）。
    *   **Phase 6: 论文撰写**
        *   **做什么**：按照标准学术论文结构（摘要、引言、背景、数据、实证策略、结果、讨论、参考文献），让 AI 生成约 10,000 字的完整论文草稿，并格式化输出表格和图表代码。
    *   **Phase 7: 代码工程化与最终交付**
        *   **做什么**：将散落的代码重构为模块化的 Pipeline（`00_setup.py` 到 `07_tables.py`），生成 `requirements.txt` 和 `README.md`，并执行端到端的从头复现测试。

----

## 3.2 博士生 vs AI(效率 vs 质量)
之后这个教授大为震撼，就发了一篇: [The 100x Research Institution](https://freesystems.substack.com/p/the-100x-research-institution)

<img src="img/20261208102743.png" width="60%">

+ 这个文章里他做了个实验，找了个博士生做相同的事情
+ 结论就是如果按照博士生的行情价，16个小时需要花费$1040, 而同样的任务`AI`试一次$10, 试5次$50
+ 作者进行了一项开创性实验：
  + 让 AI 编码助手（Claude）从零开始复现并扩展其 2020 年发表的一篇关于“邮寄投票”的实证论文。
  + 随后，由一名 UCLA 博士生进行完全独立的人工审计（作为 Ground Truth）。
  + 结果高度一致：AI 收集的数据与人工收集的数据相关性 > 0.999，30 个县中的 29 个处理时间编码正确。
  + 效率与成本颠覆：AI 在不到 1 小时内完成了工作（成本约 10 美元），而同等工作量需要熟练研究生花费 2 天时间（成本约 1040 美元）。
  + **暴露的缺陷**：AI 仍会遗漏某些数据、未执行已有输入的计算，且代码文档记录较差（这为 LLM 代码生成和 Agent 规划能力的改进指明了方向）。
+ 所以AI现在比人便宜，只是质量检查上会有些缺陷，由于不知道这个缺陷会多严重，或者多不严重，因此，还是需要人来最后拍板~

## 3.3 如何用Claude Code写论文( 1_Agent写论文)

<img src="img/20261208110350.png" width="60%">

+ [From Labor to Collaboration: A Methodological Experiment Using AI Agents to Augment Research Perspectives in Taiwan's Humanities and Social Sciences](https://arxiv.org/abs/2602.17221)


## 3.4 Andrej Karpathy的autoresearch( 2_Agent优化实验)
<img src="img/20261208125548.png" width="80%">

+ [karpathy/autoresearch](https://github.com/karpathy/autoresearch)
+ 理念：
  + 给一个AI智能体一个小型但真实的大语言模型训练环境，让它自主实验一整夜。
  + 它修改代码，训练5分钟，检查结果是否有所改进，保留或丢弃，然后重复。
  + 第二天早上醒来，你会看到一份实验日志和（希望是）一个更好的模型。
+ 可以看到上图中，随着每次实验的修改，整体的性能在不断提升(越低表示越好)
+ 这里的训练代码是`nanochat`的简化单GPU实现。
+ 不过很明显，上图里有一些改动说明不正确~
+ 这是给Agent看的提示词内容: [autoresearch/program.md](https://github.com/karpathy/autoresearch/blob/master/program.md)
  + 至少`Andrej Karpathy`的提示词写的没有那么花里胡哨


## 3.5  3_Agent找创新点

<img src="img/20261208131850.png" width="60%">

+ 2024年9月6日：[Can LLMs Generate Novel Research Ideas? A Large-Scale Human Study with 100+ NLP Researchers](https://arxiv.org/abs/2409.04109)
  + 招募超100位NLP研究人员，其中49人撰写研究想法，79人参与盲评
  + 给定七个顶会方向（Bias、Coding、Safety、Multilingual、Factuality、Math、Uncertainty），让LLM智能体和人类专家分别提出研究构想
  + 盲审对比，控制混杂因素，首次实现LLM与人类专家的头对头比较。‌‌
  + 结果如上图：
    + 新颖性‌：LLM生成的想法被评显著优于人类专家（p < 0.05）。
    + ‌可行性‌：LLM想法略逊于人类专家。
‌    + 主要短板‌：LLM自我评估能力不足，生成内容缺乏多样性。‌‌
  + 除了可行性之外，其他都是 `AI + 人类再检查`表现最好。。。
+ 这里存在一些问题：
  + 招募的NLP研究人员。。不一定会把自己最好的想法放出来，所以这个比赛有点结果可以说明点东西，但是并不准确~

>[!NOTE]
> 说白了， `AI + 人类再检查`不就相当于学生写了论文，老师给帮着看一遍吗。。。
> + 老师的视野可能有点局限，所以需要学生干苦力
> + 但是老师的深度/基本常识/逻辑体系还在，所以可以给学生指导
> + 还是 **一个负责深度，一个负责广度** 呗

---

<img src="img/20261208133348.png" width="70%">

+ 2025年6月25日：[The Ideation-Execution Gap: Execution Outcomes of LLM-Generated versus Human Research Ideas](https://arxiv.org/abs/2506.20803)
+ 同样还是上面那个论文的作者，又给了续作，把AI Agent生成的想法
+ 实验：
  + 招募43位专家级研究者，随机分配执行人类专家或LLM（基于Claude-3.5-Sonnet）生成的研究想法。
  + 每位参与者平均投入‌103小时‌执行想法，并撰写4页短论文记录实验。
  + 所有执行完的项目由NLP领域专家进行‌盲审‌，从新颖性、兴奋度、有效性和总体四个维度打分。‌‌
+ 结果：
  + ‌创意阶段‌：LLM想法在新颖性、兴奋度和预期效果上均高于人类想法，与2024年Si等人研究结论一致。
  + 执行阶段‌：LLM想法执行后评分下降幅度显著大于人类想法（p < 0.05），四项指标全部如此。
‌  + 排名反转‌：执行后，人类想法在多项指标上反超LLM想法，尽管差异未达统计显著。‌‌
+ 这说明：‌当前LLM擅长提出“看起来不错”的想法，但真正落地执行时，人类想法的韧性更强。‌ 仅凭创意阶段的评估，不足以判断研究想法最终能否产生好成果


>[!NOTE]
> 但是 2025年的AI Agent和2026年的不是一个水平， 2026年的更强了~
> + `Andrej Karpathy`就是2026年3月附近开始搞的`autoresearch`，看起来其实很不错~
> + 所以真的要拥抱AI Agent一下


## 3.6 4_Agent Review论文

<img src="img/20261208134956.png" width="60%">

AI Agent全面入侵人类科研流程~
+ 根据[一天审完两万篇！AAAI 2026首次实装AI审稿，单篇成本不到1美元](https://baijiahao.baidu.com/s?id=1862957811292663346&wfr=spider&for=pc)
  + [AAAI-26投稿量爆炸：近3万篇论文，2万来自中国，评审系统都快崩了](https://baijiahao.baidu.com/s?id=1841678108503582789&wfr=spider&for=pc)
  + 论文： [AI-Assisted Peer Review at Scale: The AAAI-26 AI Review Pilot](https://arxiv.org/abs/2604.13940)
+ 反正就是投稿量太多了，所以必须要引入AI了，平均一个论文3个人类审稿专家+一个AI
  
<img src="img/20261208140316.png" width="80%">

+ 具体来说，根据[AI当审稿人，得分比人类还高？AAAI-26的22,977篇论文实验](https://cloud.tencent.com/developer/article/2657119)
+ 审稿流程是：
  + 第一步：论文预处理
    + 系统将PDF论文中的所有图像重采样到250 DPI分辨率，然后用专门的OCR工具olmOCR将论文转换为markdown格式，保留LaTeX公式和表格结构。这样AI才能“读懂”论文。
  + 第二步：五个核心评审维度。系统将评审任务拆解为五个专业阶段
    + 故事（Story）：研究问题是否有意义、逻辑是否清晰
    + 呈现（Presentation）：论文是否可读、结构是否连贯   
    + 评估（Evaluations）：实验和基线是否充分       
    + 正确性（Correctness）：方程、算法、结论是否站得住脚  
    + 重要性（Significance）：相对于已有工作是否有价值    
  + 第三步：自我批评与最终修订
    + 生成初步评审后，系统会进入自我批评阶段——检查评审中是否存在无根据的主张、缺失的细节或前后矛盾。然后根据自我批评的结果修订生成最终评审。

<img src="img/20261208141428.png" width="80%">

另外，为了检验AI review的效果，还对AI进行了评分，并与人类`Reviewer`进行了比较
+ AI与人工评审的比较（a）以及AI评审问题（b）。
+ 左侧图展示了在九项评审质量标准中，AI与人工评审的平均响应得分差异。在九项标准中有六项，AI评审的评分高于人工评审。作者对AI评审的偏好程度强于PC、SPC和AC。
+ 右侧图显示了仅针对AI评审提出的问题的回应。
  + 总体而言，受访者普遍认为AI评审在AAAI-26试点项目中发挥了作用，并且未来同行评审流程中也将有用。
  + 受访者还表示，尽管他们进入评审过程时预期AI评审会发挥作用，但AI评审所展现的能力超出了他们的预期。
  + 针对评审人员提出的特定问题（标记为“(R)”）的回应表明，AI评审既指出了人类评审者难以察觉的问题点，同时，也忽略了人类审稿人可能注意到的要点——这体现了人工智能与人工审稿在优势上的互补性。
  + 大多数审稿人表示，AI审稿并未改变他们对论文的评价或解读，尽管少数人表示有所变化。
  + 作者（标记为“(A)”）对于AI审稿提出的、被人工审稿遗漏的问题看法不一。


## 3.7 AI Agent写论文+审论文比赛(Agent狼人杀闯进科研圈)

<img src="img/20261208135712.png" width="60%">

比赛官网： <https://agents4science.stanford.edu/>

---

论文录取情况，在<https://agents4science.stanford.edu/submissions.html>
+ 如下图，可以看到，录取率其实不高， 48/247，接受率<20%, 和顶会差不多
+ 除了用AI review，还是用了人类来给最终的评价审核

<img src="img/20261208142226.png" width="80%">

+ 可以按照`hypothesis_development`排序，找个`A`的论文，点击论文标题就可以跳转到对应的`OpenReview`页面
+ 看看AI的点评，例如： <https://openreview.net/forum?id=MIjY6VNtY0#discussion>

---

<img src="img/20261208143215.png" width="80%">

比赛结束后，比赛举办方还写了个论文，详细说了下AI写论文的优缺点
+ 根据[Exploring the use of AI authors and reviewers at Agents4Science](https://arxiv.org/abs/2511.15534)
+ 如上图所示：
  + Autonomy Level表示自主水平，即: 这个文章的纯AI含量有多高，人类介入程度是否比较低
  + `Hypothesis Development`假设开发(即: 论文创新点)是人工介入最多的地方
  + 其他： `Experimental Design`, `Data Analysis`以及`Writing`都是人类介入很少，主要由AI接手的地方
  + 但是并没有完全脱离人的控制。。。
+ 尤其是左右对比
  + 所有paper和被接收的paper相比，明显后者在 `论文创新点` 和 `实验设计` 上人类介入要更多，反而`数据分析`和`论文写作`基本都是AI在做
  + 估计后者用了比较好的LLM，以及配套了比较好的`Skills`或者`Agent`


## 3.8 总结

<img src="img/20261208144530.png" width="60%">