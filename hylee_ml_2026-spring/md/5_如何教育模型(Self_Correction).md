- [5. Self-Correction](#5-self-correction)
  - [5.1 概念说明](#51-概念说明)
  - [5.2 修改推理过程(Inference)](#52-修改推理过程inference)
    - [5.2.1 Contrastive Decoding](#521-contrastive-decoding)
    - [5.2.2 Decoding by Contrasting Layers (DoLa)](#522-decoding-by-contrasting-layers-dola)
    - [5.2.3 Layer Contrastive Decoding (LayerCD)](#523-layer-contrastive-decoding-layercd)
    - [5.2.4 Instruction Contrastive Decoding (ICD)](#524-instruction-contrastive-decoding-icd)
    - [5.2.5 Context-aware Decoding (CAD)](#525-context-aware-decoding-cad)
    - [5.2.6 Context-aware Decoding for Image](#526-context-aware-decoding-for-image)
    - [5.2.7 Audio-Aware Decoding](#527-audio-aware-decoding)
    - [5.2.8 Minimal Test-Time Intervention (MTI)](#528-minimal-test-time-intervention-mti)
    - [5.2.9 对除logits之外的表示进行修改](#529-对除logits之外的表示进行修改)
    - [5.2.9 总结](#529-总结)
  - [5.3 修改harness](#53-修改harness)
    - [5.3. 进一步分析模型的修正修为](#53-进一步分析模型的修正修为)
    - [5.3. Reflection Instruction 的用詞很重要](#53-reflection-instruction-的用詞很重要)
    - [5.3. Verification 真的划算嗎？](#53-verification-真的划算嗎)
  - [5.4 修改model parameters(Reasoning)](#54-修改model-parametersreasoning)
    - [5.4.  直接教模型自我修正](#54--直接教模型自我修正)
- [X.其他](#x其他)


以下内容来自: 
+ ppt的pdf文件：
  + [如何教育模型 - 2 Self-Correction](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/Self-Correction.pdf)
+ 视频: 
  + [AI 能自我修正吗？从 decoding、workflow 到 reasoning 的技术发展整理](https://www.bilibili.com/video/BV1iqVm68EwW/?spm_id_from=333.788.videopod.episodes&vd_source=1019ffdc843339404e9df6ae52ff9e77&p=15)


# 5. Self-Correction

这其实就是: [5_如何教育模型(harness).md](5_如何教育模型(harness).md)中提到的： `没有环境和人的反馈，完全通过模型自己的思考，就知道该怎么做`

## 5.1 概念说明

<img src="img/20261230095935.png" width="60%">

+ 第一行，如果有人负责纠正错误/给反馈，那么`AI Agent`大部分时候是可以改正的
+ 第二行，是否可以在没有人力介入的情况下，`AI Agent`自己发现错误并改正

之前也有类似的视频说到：`LLM`模型可以自我反省
+ B站视频链接：[【生成式AI】ChatGPT可以自我反省!](https://www.bilibili.com/video/BV1AV4y1C767/?spm_id_from=333.337.search-card.all.click&vd_source=1019ffdc843339404e9df6ae52ff9e77)
+ B站视频链接：[《生成式AI时代下的机器学习 2025 Spring》第七讲：DeepSeek-R1 这类大型语言模型是如何进行「深度思考」（Reasoning）的？](https://www.bilibili.com/video/BV1EJM96BESq/?spm_id_from=333.788.videopod.episodes&vd_source=1019ffdc843339404e9df6ae52ff9e77&p=15)
  + 本次的内容大部分是这个视频的延伸~

## 5.2 修改推理过程(Inference)

![](img/20261230100006.png)
左半图： 修改推理过程基本的思想：
+ 正常的前向计算/推理过程，就是
  1. 直接把输入(蓝色方块)送到`Transformer`类的网络中，然后网络输出一个概率分布，对这个概率分布进行sample，得到next token(粉色方框)
  2. 把刚刚得到的next token(粉色方框)加入到输入中去，继续前向，得到另一个概率分布，继续sample，再得到next token(绿色方框)
  3. 就这样循环~
+ 那么如何在这个`inference`过程中让模型进行自我修正呢？可以介入的时间点/步骤：
  1. 对生成的`represention`(每层输出的激活值)和模型最后输出的`probability distribution`进行`Error Detection`
  2. 然后根据`Error Detection`在最后采样的时候进行`Error Correction`修改模型最终的输出
+ 这里的`Error Detection`和`Error Correction`都是没有人工介入，都是自动进行的
+ 那么有没有可能做到呢？


右半图：
+ 这里引用一篇比较早期的文献，2023年4月的-[The Internal State of an LLM Knows When It's Lying](https://arxiv.org/abs/2304.13734)

以下内容来自AI（prompt: 用通俗易懂的话来说明这个文章做了一个什么样的实验，验证了一个什么样的结果：[The Internal State of an LLM Knows When It's Lying](https://arxiv.org/abs/2304.13734)）
+ 文章的核心发现是：**大语言模型（LLM）的“内心”其实知道自己在说真话还是假话**。即使它表面上自信地输出了错误信息（即产生幻觉），我们依然可以通过探测其隐藏层的激活状态，把它“撒谎”的行为识别出来。
+ 为了验证这一点，作者（Amos Azaria 和 Tom Mitchell）设计了一个巧妙的“测谎”实验，主要包含以下几个步骤：
  - **构造真假陈述数据集**：研究者构建了一个包含数千条事实性陈述的数据集，其中一半是真实的事实（True），另一半是伪造或错误的陈述（False）。
  - **提取隐藏层激活值**：当 LLM 阅读或生成这些句子时，研究者并不看它最终输出的文本，而是直接“解剖”模型，提取其在处理这些句子时各个隐藏层（Hidden Layers）的激活值（Activations） 。
  - **训练“测谎”分类器**：使用这些隐藏层的激活值作为特征，训练一个简单的线性分类器（例如 Logistic Regression 探针）。这个分类器的唯一任务就是：根据模型的内部状态，预测当前句子是真还是假。
  - **设置对比基线**：作为对照，研究者还测试了另一种直观方法：直接看 LLM 给这个句子分配的生成概率（Likelihood），观察概率高低是否能代表真假。
+ 实验得出了以下几个关键结论：
  - **内部状态能有效“测谎”**：在测试集上（真假句子各占一半），这个仅基于隐藏层激活值训练的分类器，判断句子真假的准确率达到了 **71% 到 83%**（具体取决于使用的基座模型）。这显著高于随机猜测，证明模型内部确实编码了关于“真实性”的特征。
  - **比“表面概率”更可靠**：研究发现，虽然 LLM 赋予句子的生成概率与真实性有一定关联，但它极易受到句子长度和常见词频的干扰（例如，模型可能单纯因为句子较短或包含高频词就给出高概率）。相比之下，基于内部状态的分类器排除了这些表面干扰，提供了更鲁棒的真实性检测。
  - **具备跨场景泛化能力**：这个“测谎仪”不仅适用于判断输入给 LLM 的外部陈述的真假，同样适用于检测 LLM **自己生成**的陈述的真实性。

+ 就是用这个线性分类器来判断某个输入对应的`representation`是否是事实，还是是假的


---

<img src="img/20261230105241.png" width="48%">

+ [TruthX: Alleviating Hallucinations by Editing Large Language Models in Truthful Space](https://arxiv.org/abs/2402.17811)
+ 这个论文展示的是：有可能通过修改模型的`represention`来修正模型错误的答案
+ 方法也差不多：
  + 也是使用专门的 TruthfulQA 数据集，该数据集包含 817 个精心设计的、容易诱导大模型产生幻觉的问题及标准答案
  + 找一堆回答正确`represention`和一堆错误的`represention`，平均后相减，得到真话和假话的差值(上图黄色)
+ 然后在那些模型原本会答错的地方，把这个黄色的差值向量加上，就会对了。。。
  + 这个实验听起来不太严谨啊，这不就是提前数据泄露了吗。。测试泛化性了？？
+ 实验设置上采用了严格的 Hold-out（留出法） 机制来避免这一点：论文在 TruthfulQA 数据集上采用了 2-fold 交叉验证（见论文 Appendix A）。
  + 具体来说，TruthfulQA 的 817 个问题被随机打乱，严格平分为两半。
  + 训练/验证集：只用其中一半（约 408 个问题及其正负回答对）来训练自编码器和寻找那个“真话差值向量 δ”。
  + 测试集：另一半（另外 408 个完全不同的问题）在训练过程中绝对不可见，仅用于最终评估编辑后的效果。
  + 因此，从实验设计规范上讲，它不存在题目级别的直接数据泄露。

所以其实是可能做到自动 `Error Detection`和`Error Correction`的，
+ 但是这里的这个例子，需要额外收集资料，所以最多是个半自动~
+ 也有全自动的不需要额外收集资料的，比如：`Contrastive Decoding`

---

### 5.2.1 Contrastive Decoding

<img src="img/20261230105330.png" width="60%">

+ 2022年10月：[Contrastive Decoding: Open-ended Text Generation as Optimization](https://arxiv.org/abs/2210.15097)
+ 也是类似的思路，但是这里是对原始的输入进行数据增强，改成可能答错的状态
+ 这里没有收集正确和错误的表示集，而是通过人工构造简化了这个过程
+ 但是原理依然类似，还是两个`represention`相减，然后把这个差值向量加到输入，来尽量让模型远离错误的答案~
+ 这里的操作还多一丢丢，差值的计算过程还多一个倍数$\alpha$, 一般是个小于1的数值
  + 一般表示为: $V_{diff} = \alpha(V_{pos} - V_{neg})$ 
  + 所以如果把这个差值和`represention`相加，希望远离错误的答案，就变成了: $V_{pos} + V_{diff} = (1+\alpha)V_{pos} - \alpha V_{neg}$
  + 也就是上图左半部分的上面那个 (1+a)蓝色格子 - a绿色格子
  + 这个公式的物理意义可以直观理解为：把正确的部分弄得更正确一点，错误的部分变得更少一点~
  + 所以称之为`Contrastive Decoding`, 有点像以前的对比损失
+ `Contrastive Decoding (CD)` 和 `对比损失 (Contrastive Loss)` 在核心思想上确实有异曲同工之妙，即“增强目标信号，抑制干扰信号”。
  + 两者都依赖于“对比”来提取或放大有价值的信息。对比损失通过拉近正样本、推远负样本来学习更好的表示
  + 都包含了“相减”或“比率”的操作来拉开差距。在对比损失中，体现为特征相似度的差值或比值；在 CD 中，直接体现为 Logits 的相减。

+ 注意，这里的这个`修正操作`是**每生成一个next token的时候都要进行**的，同时`制造错误状态`也是每生成一个next token的时候都要进行的
  + 上图演示的是生成第一个token，蓝色方框
  + 下面演示的是生成第二个token，粉色方框

![](img/20261230105016.png)
左半图：
+ 原理就是和以前的对比损失很像，每次生成的时候，都离错误更远一点，离正确的更近一点
+ 这种方式的优缺点都很显著：
  + 优点：不用额外修改模型参数
  + 缺点：增加运算量(直接翻倍)

右半图：
+ `Contrastive Decoding`的实现一般不是用中间生成的`represention`
+ 而是用模型最后生成的`probability distribution`或者是归一化后得到的`logits`来进行

<img src="img/20261230105138.png" width="48%">

整体的流程图如上所示(确实也是很早的东西了，2022年10月就有了)
+ 这个论文产生错误表示方式也很朴实，直接用一个差一点模型的输出就可以了~
+ 所以这里的假设是：不是好的模型概率最大的是最终结果，而是好的模型和差的模型差距最大的那个概率对应的token才是最终结果
  + 所以背后蕴含的思想就是: 不知道选什么的时候，和傻子选择相反的就可以。。。就是一口毒奶的意思呗

---

### 5.2.2 Decoding by Contrasting Layers (DoLa)

2023年9月的时候，有另一个用到了`Contrasting Decoding`思想的论文，这个Dola是已经广泛使用的一个内容
+ `transformers>=4.56.0`版本里，加入了`Dola`的使用
+ [transformers-community/dola](https://huggingface.co/transformers-community/dola)
+ [transformers/v4.46.0-Generation](https://huggingface.co/docs/transformers/v4.46.0/zh/main_classes/text_generation), 页面中搜索`dola_layers`即可

<img src="img/20261230105940.png" width="60%">

+ 这里其实先复习了一下之前: [hylee_ml_2025-fall/md/3_解剖大语言模型.md#8-logit-lens](../../hylee_ml_2025-fall/md/3_解剖大语言模型.md#8-logit-lens)里的内容， 这个论文也用了`logit-lens`这个概念
+ 为什么这个`Dola`引用了老师之前吐槽的他们其实比那个`logit-lens`的博客先发的论文，因为`Dola`的一作以前是老师的学生。。
+ `Dola`的思想其实也很简单
  + 做`Contrasting Decoding`最重要的一点就是找到负样本
  + 那很明显，从`logit-lens`的说明图就可以看到，网络中前面的层产生的表示大概率是错的！
+ 具体如下：

下图来自：[DoLa: Decoding by Contrasting Layers Improves Factuality in Large Language Models](https://arxiv.org/abs/2309.03883)

<img src="img/20261230110138.png" width="70%">

+ 把最后一层输出的`probability distribution`作为要增强的正样本
+ 然后把前面一些层用`lm_head`过一遍也产生一个`probability distribution`，这个作为要减弱的负样本
+ 所以该如何选择作为负样本的那个层呢？就自己研究论文吧。。

`Dola`相比于之前的`Contrasting Decoding`的优点在于：不用引入一个新的小模型，不会引入额外的计算量~

---

### 5.2.3 Layer Contrastive Decoding (LayerCD)

还有`Layer Contrastive Decoding (LayerCD)`也是用了层之前的差异来进行`Contrastive Decoding`的

图自： [Mitigating Hallucination in Multimodal LLMs with Layer Contrastive Decoding](https://arxiv.org/abs/2509.25177)

<img src="img/20261230110322.png" width="60%">

+ 这个方法是应用在图像上的，是25年的论文了~
+ 应用在多模态模型上，一般多模态会有个视觉头，有个语言头
  + 可以看到，这里如果把视觉头的最后一层，直接喂到语言模块中，模型会在黑色和白色之间摇摆
  + 因此，这里把视觉头的第一层，作为负样本，也喂到语言模块中，
  + 然后用视觉头最后一层对应的语言模型的输出概率 和 视觉头第一层对应的语言模型的输出概率 进行插值，得到最后的结果
  + 也是一个层级别的对比编码(`layer Contrastive Decoding`)~

### 5.2.4 Instruction Contrastive Decoding (ICD)

除了上面通过不同的模型，不同的layer来制造负样本，还有一种很聪明的方案——强行把模型降智的方法
+ 其实和原始的`Contrastive Decoding`用一个笨一点的小模型作为负样本 很接近了
+ 关键在于：正样本的模型 和 负样本的模型，智商差距有多大~

<img src="img/20261230125748.png" width="60%">

+ [Instructive Decoding: Instruction-Tuned Large Language Models are Self-Refiner from Noisy Instructions](https://arxiv.org/abs/2311.00233)
+ [Mitigating Hallucinations in Large Vision-Language Models with Instruction Contrastive Decoding](https://arxiv.org/abs/2403.18715)
  + 注意，和上面的那个论文很像：[Mitigating Hallucination in Multimodal LLMs with Layer Contrastive Decoding](https://arxiv.org/abs/2509.25177)
  + 好恶心的灌水啊，不是一波人，没有一样的作者~学校也不一样

这里强行把模型降智的方法就是直接通过`Instruction`实现，直接给模型加一个负面的指令
+ 比如： 你都给错误的答案；你是个很糟糕的模型等等，模型就会变得比较笨，出的答案都有可能是错的
+ 类似之前在: [5_如何教育模型(harness).md#55-猜测-过度责备ai-agent可能有害](5_如何教育模型(harness).md#55-猜测-过度责备ai-agent可能有害)中有举例说明： 
  + 在对话中告诉模型，`你是个笨蛋`，这句话其实就和`你是个xx领域的专家`是类似的作用
  + 直接结果就会导致模型把自己的角色定位成笨蛋，后续按照笨蛋的上下文去处理
  + 导致人类大概率无法拿到满意的结果~

### 5.2.5 Context-aware Decoding (CAD)

还有一种方法是: `Context-aware Decoding (CAD)`, 这个方法最早用在`RAG`上~ 根据论文[Trusting Your Evidence: Hallucinate Less with Context-aware Decoding](https://arxiv.org/abs/2305.14739)

<img src="img/20261230164625.png" width="50%">

+ 做法也很朴实，`LLM`在遇到一些时事内容的时候，往往需要借助RAG来获取外部实际信息，所以可以把有`RAG`后生成的结果作为正样本
+ 把没有`RAG`的模型完全由自己的知识生成的结果作为负样本，来进行对比编码`Contrastive Decoding`。（即：不给模型需要参考的内容来构造错误的答案）

<img src="img/20261230131458.png" width="50%">

+ 上图就是论文的流程图，也是假设了模型本身生成的更错一点，借助了外部信息的更对一点。。。 好像有点对，但又感觉不是那么靠谱？？

### 5.2.6 Context-aware Decoding for Image 

<img src="img/20261230165501.png" width="60%">

也有把这个方法用到多模态/图像领域的，放在图像领域，这个`CAD for Image`好像更容易理解一点
+ 如上图，有一个黑色香蕉的图像，对应文字是`图中香蕉是什么颜色`
+ 由于多模态模型大部分是从文字模型微调来的，因此模型面对这个问题就会很犹豫
  + 有文字模型里的直觉，香蕉应该是黄色的
  + 但是图像又是黑色
  + 所以很多时候，多模态模型可能并不会真正去看图片，而是直接凭着文本模型里获取的先验知识去回答问题了~
  + 所以如果你给的图像和常识不一致，那么多模态模型大概率会出错
+ 所以有种方法：
  + 不给图片或者把图片加噪音搞得很模糊，让图像看不清楚；然后继续问`图中香蕉是什么颜色`
  + 这样多模态模型就完全只靠着自己的先验知识回答，就得到错误的答案
  + 然后把 两种 输入对应的`representation`相减，这样就刚好可以得到对的答案了~
+ 适用场景：
  + 实时信息上，对于要求获取模型训练语料之外的内容，可以用这种CAD的方式
  + 因为很明显，这个场景下模型的回答肯定是瞎编/错的，而RAG里的肯定更对一些

<img src="img/20261230165342.png" width="60%">

+ 图自[Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding](https://arxiv.org/abs/2311.16922)， 和上面那两个迁移，真是如出一辙~
  + [Mitigating Hallucinations in Large Vision-Language Models with Instruction Contrastive Decoding](https://arxiv.org/abs/2403.18715)
  + [Mitigating Hallucination in Multimodal LLMs with Layer Contrastive Decoding](https://arxiv.org/abs/2509.25177)
+ 整体方法和上面差不多
  + 一个图像 + 问题`海滩上有？`
  + 把原始的输入图像弄失真 再问(这里采取的方法就是直接加噪声)
  + 然后把两种回复对应的`logits`进行相减，也是按照$(1+\alpha) logits(y|x,v) - \alpha logits(y| x,v')$

---

<img src="img/20261231085834.png" width="60%">

+ 图自论文：[MASED: Multi-scale Adaptive Structural Evidence Decoding for Mitigating Object Hallucination in Large Vision-Language Models](https://arxiv.org/abs/2601.03500)
  + 但是是v1版本，这论文也是牛逼，名字都改了: [SDCD: Structure-Disrupted Contrastive Decoding for Mitigating Hallucinations in Large Vision-Language Models](https://arxiv.org/pdf/2601.03500v1)
+ 这个论文研究的就是：怎样处理原始输入最好
  + 发现，不直接加噪音，而是把图片切块，重新排列，比加噪音的效果更好
+ [Mask What Matters: Mitigating Object Hallucinations in Multimodal Large Language Models with Object-Aligned Visual Contrastive Decoding](https://arxiv.org/abs/2602.11737)
  + 这个论文是看模型最关注图像的哪些内容，把关注的重点内容抹掉，送进去作为负样本
+ 所以关于对原始图像的处理，其实也有很多变形


### 5.2.7 Audio-Aware Decoding 
类似的，CAD(Context-aware Decoding)可以用在图像上，自然也可以用在语音上

<img src="img/20261231090911.png" width="60%">

+ [Reducing Object Hallucination in Large Audio-Language Models via Audio-Aware Decoding](https://arxiv.org/abs/2506.07233)
+ 也是一样的做法，
  + 一个给音频，一个给空音频
  + 正负样本相减
+ 话说这套 对比编码，当初到底水了多少论文啊

More comparison(为什么 `Context-aware Decoding` 对语音模型也能起作用)
+ [How Contrastive Decoding Enhances Large Audio Language Models](https://arxiv.org/abs/2603.09232)
+ [Nudging Hidden States: Training-Free Model Steering for Chain-of-Thought Reasoning in Large Audio-Language Models](https://arxiv.org/abs/2603.14636)

### 5.2.8 Minimal Test-Time Intervention (MTI)

图自： [Less is More: Improving LLM Reasoning with Minimal Test-Time Intervention](https://arxiv.org/abs/2510.13940), 这个论文也有好几个版本，但是2026年的版本都差不多，看最新的就可以

<img src="img/20261231092833.png" width="60%">

+ 这个论文研究的重点是：如何最小化`Contrastive Decoding`过程中的计算量
+ 由于`Contrastive Decoding`一定会包含一个正样本和负样本，所以计算量一定是翻倍的
+ 这里引入的假设是：
  + 也许不需要计算所有的内容，可能只有几个`token`是关键的
+ 上图表达的就是：
  + 可能某一个token带来的决策路径改变，很重要；
  + 其他token/节点带来的决策路径改变，没有很大的影响
+ 所以论文的操作就是： 
  + 在进行`Contrastive Decoding`的时候，不对每个`token`都进行概率修改，而只修改那些重要的`token`
  + 这样的话前向里那个`decode`阶段循环的次数就减小了~就可以节约计算量了
  + 但是这种方法真的可以节省运算量吗？？？

<img src="img/20261231092847.png" width="60%">

+ 回忆一下：`Contrastive Decoding`是在`decode`过程中每个`token`上都要进行的
+ 左半部分，是常规的`Contrastive Decoding`
  + 上面的图是正样本
  + 下面的图是负样本
+ 右半部分，是用了上面思想的`Contrastive Decoding`示意
  + 也是上面正样本
  + 下面负样本
  + 这里并不是对每个`token`都进行`Contrastive Decoding`，而是找到一个关键的路径节点，只对这个节点后的每个`token`都进行`Contrastive Decoding`
  + 这个关键的路径节点的特征，这里定义为: `high entropy(low confidence)`,即：这个token输出的概率分布都很平均，所以是低置信度，高熵值的，模型没法决定接下来往哪里走，那么就从这个`token`节点开始启动`Contrastive Decoding`

但是这种方法真的可以节省运算量吗？？？
+ 对于右半部分的下面，负样本的获取，为了得到某个token节点(`decode`阶段，比如循环第30次才得到的第30个token)，其实前面的所有`token`也是要重新计算的，根本没法共享 右半部分上面正样本前面的内容， 因为输入变了！
+ 这和  之前的`跨对话的KV Cache` 的原因是一样的！, 详见: [3_加快语言模型的生成速度.md#3.5 跨对话的kv-cache](3_加快语言模型的生成速度.md#35-跨对话的kv-cache)
+ 如果还像之前的方法一样，为了得到`负样本`，而修改输入(其实就相当于 `跨对话的KV Cache` 里破坏了前缀， 没有相同的前缀，就无法共享`kv-cache`, 就无法节省计算量)

<img src="img/20261231093556.png" width="60%">

+ 所以论文里用了另一种方案： 原始的输入 不变，`decode`过程中，生成的前一部分新的`next token`也不变，生成到某一阶段，即:
+ `high entropy(low confidence)`,即：这个token输出的概率分布都很平均，所以是低置信度，高熵值的，模型没法决定接下来往哪里走，那么就从这个`token`节点开始启动`Contrastive Decoding`的时候
+ 负样本直接加两个token(不要加太多，加太多计算量就变大了；但是这之前的token是可以共享`kv-cache`的)， `output error`, 这样得到的输出，作为负样本，去和正样本的输出去进行diff

<img src="img/20261231091639.png" width="60%">

+ 这是论文里的原图，描述的就是上面说的。
+ 直接为了得到负样本修改输入，就无法利用`kv-cache`了，所以不能修改输入，而是加两个token，然后从某个token节点再启动`Contrastive Decoding`

---

![](img/20261231091742.png)
+ 图b结果说明：
  + 横轴，$\omega$有点类似于之前说的$\alpha$,但是又有点改动，可以读论文看一下
  + $\omega = 1$，相当于没有用`Contrastive Decoding`，即: 让模型正常输出，不会改变准确率，当然也不会增加计算时间
  + $\omega$越大，横轴越靠右，说明减掉负样本的程度越多；但是$\omega$和准确率的关系并不是线性，减太多准确率也会变差
  + 但是只要认真选择$\omega$的值，其实准确率还是有非常显著的提升的
+ 图c结果说明：
  + 横轴表示 降智咒语 用的是哪两个`token`,
  + 尝试用了很多，`output error`, `output correct`, `status error`..., 结果发现还是`output error`效果最好
  + 后面测试了一些无关的词, 比如: `monkey`, `apple`这些效果都很差，就发挥不了`Contrastive Decoding`的作用了

### 5.2.9 对除logits之外的表示进行修改

<img src="img/20261231093800.png" width="60%">

图自：[Attention-space Contrastive Guidance for Efficient Hallucination Mitigation in LVLMs](https://arxiv.org/abs/2601.13707)，这个论文比较了`Contrastive Decoding`改在不同位置的区别

上图
+ 图(a):之前讲的大多数方法都是对最后输出的`logits`，或者是归一化后的概率分布进行diff的; 但是也有其他论文是对其他层的表示进行修改的，如下
+ 图(b): 这个文章的`Contrastive Decoding`改在`latent representation`上，也就是模型中间某些层的激活值上
  + 来自 `VISTA` - [The Hidden Life of Tokens: Reducing Hallucination of Large Vision-Language Models via Visual Information Steering](https://arxiv.org/abs/2502.03628)
+ 图(d): 这个文章的`Contrastive Decoding`改在`Attention`上。。。认为改在`Attention`上是最有效的
  + 来自 `ACG` - [Attention-space Contrastive Guidance for Efficient Hallucination Mitigation in LVLMs](https://arxiv.org/abs/2601.13707)

### 5.2.9 总结

注意： 下表中的`output`其实指的就是`logits`, `hidden representation`指的就是`latent representation`

| 方法 | 怎么拿到错误结果(负样本) | 改哪里(`logits`/`latent representation`/`xxx`) |
| :--- | :--- | :--- |
| Contrastive Decoding (CD) | 用另一个小模型 | output |
| Decoding by Contrasting Layers (DoLa) | 同一个模型的浅层使用`logit lens` 生成的结果 | output |
| Layer Contrastive Decoding (LayerCD) | 用浅层的`Image encoder layer` (图像)<br/>就是把DoLa迁移到图像领域 | output |
| Instruction Contrastive Decoding (ICD) | 降智咒语 | output |
| Context-aware Decoding (CAD) | 移除 Context (例如 RAG 中的检索文档) | output |
| Visual Contrastive Decoding (VCD) | 图像加噪声、打乱 Patch、盖住重要部分 | output |
| Audio-aware Decoding (AAD) | 移除音频 | output |
| Minimal Test-Time Intervention (MTI) | 降智咒语，目标: 减少算力消耗 | output |
| Visual Information Steering with Token-logit Augmentation (VISTA) | 移除图像 | hidden representation |
| Attention-space Contrastive Guidance (ACG) | 计算 Attention 时不考虑图像 | attention |

这类`Contrastive Decoding`是一种`training-free`的技术，不需要训练模型。。。所以很多缺卡的组都研究这个领域

## 5.3 修改harness

<img src="img/20261231094222.png" width="60%">

B站视频链接：[《生成式AI时代下的机器学习 2025 Spring》第七讲：DeepSeek-R1 这类大型语言模型是如何进行「深度思考」（Reasoning）的？](https://www.bilibili.com/video/BV1EJM96BESq/?spm_id_from=333.788.videopod.episodes&vd_source=1019ffdc843339404e9df6ae52ff9e77&p=15)


---

<img src="img/20261231094447.png" width="60%">

图自：[Can LLMs Correct Themselves? A Benchmark of Self-Correction in LLMs](https://arxiv.org/abs/2510.16062)
Figure5 illustrates the average performance improvements achieved by each LLM utilizing external
correction methods(S2)across various datasets.

<img src="img/20261231094620.png" width="60%">

图自：[RefineBench: Evaluating Refinement Capability of Language Models via Checklists](https://arxiv.org/abs/2511.22173)

Figure 1: (Left) Strong LMs such as Claude-Sonnet-4 can self-refine effectively on AIME-24, where
they already solve problems reasonably well in the first iteration. However, on saturated benchmarks
such as MATH-500, there is little headroom for improvement, and on our proposed benchmark,
REFINEBENCH, performance gains remain limited. Hence, REFINEBENCH serves as a testbed for
measuring self-refinement capability of frontier LMs. (Right) The biggest bottleneck when an LM
(Gemini-2.5-Pro) refines its output is that it often struggles to identify which aspects need to be
corrected. In REFINEBENCH, beyond the self-refinement setting where the LM must independently
identify and fix errors, we also introduce settings where partial hints are provided about what needs to
be revised, or where the amount of feedback varies. This enables a systematic analysis of refinement
capability.

### 5.3. 进一步分析模型的修正修为

<img src="img/20261231094924.png" width="60%">

<img src="img/20261231095117.png" width="60%">

<img src="img/20261231100200.png" width="60%">

<img src="img/20261231095049.png" width="60%">

图自：[Confidence v.s. Critique: A Decomposition of Self-Correction Capability for LLMs](https://arxiv.org/abs/2412.19513)

### 5.3. Reflection Instruction 的用詞很重要

[Confidence v.s. Critique: A Decomposition of Self-Correction Capability for LLMs](https://arxiv.org/abs/2412.19513)

<img src="img/20261231102038.png" width="60%">

![](img/20261231102220.png)

### 5.3. Verification 真的划算嗎？

<img src="img/20261231102312.png" width="60%">

[When To Solve, When To Verify: Compute-Optimal Problem Solving and Generative Verification for LLM Reasoning](https://arxiv.org/abs/2504.01005)

<img src="img/20261231102851.png" width="60%">


## 5.4 修改model parameters(Reasoning)

<img src="img/20261231102940.png" width="60%">

<img src="img/20261231103037.png" width="40%">

+ [When Do LLMs Admit Their Mistakes? Understanding The Role Of Model Belief In Retraction](https://arxiv.org/abs/2505.16170)


### 5.4.  直接教模型自我修正

<img src="img/20261231103139.png" width="60%">

+ [ReVISE: Learning to Refine at Test-Time via Intrinsic Self-Verification](https://arxiv.org/abs/2502.14565)

![](img/20261231103200.png)
+ [ReVISE: Learning to Refine at Test-Time via Intrinsic Self-Verification](https://arxiv.org/abs/2502.14565)
+ [Training Language Models to Self-Correct via Reinforcement Learning](https://arxiv.org/abs/2409.12917)


<img src="img/20261231103723.png" width="60%">


<img src="img/20261231105549.png" width="60%">

放的是个新闻链接[The cost of thinking](https://news.mit.edu/2025/cost-of-thinking-1119)
+ 但是图实际上来自这个新闻里对应的论文链接
+ [The cost of thinking is similar between large reasoning models and humans](https://www.pnas.org/doi/10.1073/pnas.2520077122)


![](img/20261231105717.png)
这三个推荐的论文都是2025年2月的
+ [Compositional Generalization from Learned Skills via CoT Training: A Theoretical and Structural Analysis for Reasoning](https://arxiv.org/abs/2502.04667)
+ [Task Generalization With AutoRegressive Compositional Structure: Can Learning From D Tasks Generalize to DT Tasks?](https://arxiv.org/abs/2502.08991)
+ [Beyond In-Distribution Success: Scaling Curves of CoT Granularity for Language Model Generalization](https://arxiv.org/abs/2502.18273)

---

![](img/20261231105747.png)


<img src="img/20261231105858.png" width="80%">

图自: [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837)
+ Figure 1: (Left) The effect of current RLVR on LLM’s reasoning ability. Search trees are generated by repeated sampling
from the base and RLVR-trained models for a given problem. Grey indicates paths that are unlikely to be sampled by
the model, while black indicates paths that are likely to be sampled. Green indicates correct paths, which has positive
rewards. Our key finding is that all reasoning paths in the RLVR model are already present in the base model. For certain
problems like Problem A, RLVR training biases the distribution toward rewarded paths, improving sampling efficiency.
However, this comes at the cost of reduced scope of reasoning capacity: For other problems like Problem B, the base
model contains the correct path, whereas that of the RLVR model does not. (Right) As RLVR training progresses, the
average performance (i.e., pass@1) improves, but the coverage of solvable problems (i.e., pass@256) decreases, indicating a
reduction in LLM’s reasoning boundary

<img src="img/20261231131218.png" width="60%">

图自: [Reasoning with Sampling: Your Base Model is Smarter Than You Think](https://arxiv.org/abs/2510.14901)
+ Figure 1: Our sampling algorithm can match and outperform RL-posttraining. Left: we compare our sampling algorithm (ours) against the base model (base) and RL-posttraining (GRPO) on three verifiable reasoning
tasks (MATH500, HumanEval, GPQA). Right: we compare them on an unverifiable general task (AlpacaEval2.0). Our algorithm achieves comparable performance to GRPO within the posttraining domain (MATH500)
but can outperform on out-of-domain tasks such as HumanEval and AlpacaEval.


![](img/20261231131326.png)


<img src="img/20261231131433.png" width="80%">

+ 图自[Reinforcement Learning with Verifiable Rewards Implicitly Incentivizes Correct Reasoning in Base LLMs](https://arxiv.org/abs/2506.14245)
+ Figure 1: An illustration of our perspective: RLVR implicitly incentivizes correct reasoning in
base LLMs. We visualize how different explanation frameworks lead to varying reasoning paths
being activated, with our perspective shown in the lower left and a recent popular hypothesis explaining Pass@K observations (Yue et al., 2025) summarized in the upper left. In this diagram,
the line width represents the sampling probability of a reasoning path, while the color distinguishes
correct paths (green) from incorrect ones (red). If all reasoning paths after applying RLVR are already present in the base model, the reasoning model merely adjusts the sampling probabilities of
these existing paths (visualized in dashed lines). This hypothesis effectively accounts for the key
observation shown in the upper-right part, where, for a moderately large K, a base LLM can catch
up to the reasoning model after RLVR using the Pass@K metric. In this study, we unveil the extended reasoning capability boundary in math tasks using a refined metric, CoT-Pass@K, which
emphasizes both the correctness of answers and the validity of reasoning CoTs.


+ [The Debate on RLVR Reasoning Capability Boundary: Shrinkage, Expansion, or Both? A Two-Stage Dynamic View](https://arxiv.org/abs/2510.04028)

# X.其他