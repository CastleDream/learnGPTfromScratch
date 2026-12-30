- [5. Self-Correction](#5-self-correction)
  - [5.1 概念说明](#51-概念说明)
  - [5.2 修改推理过程(Inference)](#52-修改推理过程inference)
    - [5.2.1 Contrastive Decoding](#521-contrastive-decoding)
    - [5.2.2 Decoding by Contrasting Layers (DoLa)](#522-decoding-by-contrasting-layers-dola)
    - [5.2.3 Layer Contrastive Decoding (LayerCD)](#523-layer-contrastive-decoding-layercd)
    - [5.2.4 Instruction Contrastive Decoding (ICD)](#524-instruction-contrastive-decoding-icd)
    - [5.2.5 Context-aware Decoding (CAD)](#525-context-aware-decoding-cad)
  - [5.3 修改harness](#53-修改harness)
  - [5.4 修改model parameters(Reasoning)](#54-修改model-parametersreasoning)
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

+ 上图就是论文的流程图，感觉不太靠谱~ 也是假设了模型本身生成的更错一点，借助了外部信息的更对一点。。。

---

<img src="img/20261230165501.png" width="60%">

也有把这个方法用到多模态/图像领域的(和上面那两个迁移，真是如出一辙~): 
+ [Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding](https://arxiv.org/abs/2311.16922)
+ [Mitigating Hallucinations in Large Vision-Language Models with Instruction Contrastive Decoding](https://arxiv.org/abs/2403.18715)
+ [Mitigating Hallucination in Multimodal LLMs with Layer Contrastive Decoding](https://arxiv.org/abs/2509.25177)

<img src="img/20261230165342.png" width="60%">

## 5.3 修改harness

## 5.4 修改model parameters(Reasoning)


# X.其他