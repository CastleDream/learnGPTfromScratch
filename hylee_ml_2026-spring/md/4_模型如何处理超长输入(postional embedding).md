- [4. 处理超长输入-positional embedding](#4-处理超长输入-positional-embedding)
  - [4.1 为什么需要位置信息(原始的self-attention没有位置信息？)](#41-为什么需要位置信息原始的self-attention没有位置信息)
  - [4.2 Absolute Positional Embedding](#42-absolute-positional-embedding)
    - [4.2.1 Sinusoidal Positional Embedding基本概念](#421-sinusoidal-positional-embedding基本概念)
    - [4.2.2 Sinusoidal Positional Embedding为什么可以体现相对位置\[体现为“固定旋转”（线性变换）\]](#422-sinusoidal-positional-embedding为什么可以体现相对位置体现为固定旋转线性变换)
    - [4.2.3 SPE中的相对位置建模对注意力分数的影响？](#423-spe中的相对位置建模对注意力分数的影响)
  - [4.3 Relative Positional Embedding](#43-relative-positional-embedding)
    - [4.3.1 ALiBi](#431-alibi)
    - [4.3.2 以T5为例(learn相对位置的bias)](#432-以t5为例learn相对位置的bias)
  - [4.4 RoPE](#44-rope)
    - [4.4.1 基本概念说明](#441-基本概念说明)
    - [4.4.2 旋转角度如何设置](#442-旋转角度如何设置)
    - [4.4.3 旋转矩阵相对位置公式推导](#443-旋转矩阵相对位置公式推导)
    - [4.4.4 RoPE不保证相对距离越远，attn\_weight越小(RoPE实操)](#444-rope不保证相对距离越远attn_weight越小rope实操)
  - [4.5 Train short, test long](#45-train-short-test-long)
    - [4.5.1 基本概念和性能比较](#451-基本概念和性能比较)
    - [4.5.2 为什么RoPE不能train shot, test long](#452-为什么rope不能train-shot-test-long)
    - [4.5.3  Position Interpolation, PI](#453--position-interpolation-pi)
    - [4.5.4 Frequency-Based Approach(高频和低频分开修改)](#454-frequency-based-approach高频和低频分开修改)
    - [4.5.5 Frequency-Based Approach——NTK-Aware Scaled RoPE](#455-frequency-based-approachntk-aware-scaled-rope)
    - [4.5.6 Dynamic Scaling](#456-dynamic-scaling)
    - [4.5.7 Frequency-Based+Dynamic](#457-frequency-baseddynamic)
  - [4.6 No Positional Embedding?!](#46-no-positional-embedding)
- [X. 其他](#x-其他)
  - [X.1 Sinusoidal Positional Embedding真的能让网络得到相对位置关系吗？](#x1-sinusoidal-positional-embedding真的能让网络得到相对位置关系吗)
  - [X.2 为什么是两两一组进行旋转，而不是整个向量一起旋转](#x2-为什么是两两一组进行旋转而不是整个向量一起旋转)
    - [X.2.1 从 Sinusoidal Positional Embedding (SPE) 看“两两一组”的起源](#x21-从-sinusoidal-positional-embedding-spe-看两两一组的起源)
    - [X.2.2 为什么必须是“二维一组”](#x22-为什么必须是二维一组)
    - [X.2.3 正交矩阵](#x23-正交矩阵)
    - [X.2.4 二维中旋转矩阵就是角度相加](#x24-二维中旋转矩阵就是角度相加)
    - [X.2.5 旋转矩阵的转置还是个旋转矩阵](#x25-旋转矩阵的转置还是个旋转矩阵)
  - [X.3 个人对RoPE存在的一些疑问](#x3-个人对rope存在的一些疑问)
    - [问题 1：通过“角度（旋转）”描述相对位置，相比于 ALiBi 的“线性偏差”，是不是太间接了？](#问题-1通过角度旋转描述相对位置相比于-alibi-的线性偏差是不是太间接了)
    - [问题 2：模型拿到的直接是旋转后的 k 和 v，Wq 和 Wk 会不会偷偷学成一个“反向旋转矩阵”，把位置信息抵消掉？](#问题-2模型拿到的直接是旋转后的-k-和-vwq-和-wk-会不会偷偷学成一个反向旋转矩阵把位置信息抵消掉)
    - [问题3：想通过loss倒逼模型学习位置是否需要额外的位置数据集](#问题3想通过loss倒逼模型学习位置是否需要额外的位置数据集)
  - [X.4 Rm q Rn k = q Rn-m k 为什么不用后者来计算RoPE的attn\_weight](#x4-rm-q-rn-k--q-rn-m-k-为什么不用后者来计算rope的attn_weight)
  - [X.5 鉴别是否AI生成](#x5-鉴别是否ai生成)
  - [X.6 插值Interpolation vs 外推Extrapolation](#x6-插值interpolation-vs-外推extrapolation)
  - [X.7 傅里叶变换/频域/离散](#x7-傅里叶变换频域离散)
  - [X.8 Yarn的使用(Qwen3 vs Qwen4)](#x8-yarn的使用qwen3-vs-qwen4)
    - [X.8.1 Qwen3.8](#x81-qwen38)
    - [X.8.2 Qwen4](#x82-qwen4)
  - [X.9 Dynamic Scaling的缺陷和改进](#x9-dynamic-scaling的缺陷和改进)


以下内容来自: 
+ ppt的pdf文件：[深入模型內部架構：模型如處理超長輸入](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/pos.pdf)
+ 视频: [如何让 Transformer 知道输入 Token 的顺序？Absolute、Relative、RoPE、到没有 Positional Embedding](https://www.bilibili.com/video/BV1iqVm68EwW/?spm_id_from=333.788.videopod.episodes&vd_source=1019ffdc843339404e9df6ae52ff9e77&p=11)


# 4. 处理超长输入-positional embedding
## 4.1 为什么需要位置信息(原始的self-attention没有位置信息？)
<img src="img/20261218094429.png" width="60%">

这个关于attention的计算图过程画的不错，留着

<img src="img/20261218125551.png" width="60%">

对于`self-attention`来说，如果把输入的位置交换了，对输出$o_D$也不会有任何影响
+ 比如把`A`和`C`顺序交换了
+ 不会影响权重计算(`qk`内积)，也不会影响softmax加权求和，也不会影响结果
+ 这里举得例子其实有问题，即便只考虑单层`self-attention`, 
  + 对最后一个位置来说，前面的内容没有位置信息就是完全一样的
  + 但是对于前面的位置，比如是$x_B$来说，位置不同，其得到的对应结果$o_B$就不同（从 `你打` 变成了 `我打`）

进一步可以看：[4.6 No Positional Embedding?!](#46-no-positional-embedding)

>[!TIP]
> 所以真的需要位置信息吗？
>+ 从普通的NLP来说，情节/逻辑只需要前后，并不需要很精确的位置
>+ 我是猪 猪是我  并不是顺序导致的问题，是语义/主谓宾导致的
>+ 山东人著名的倒装句： 你要买点啥吗？等会  → 你等会要买点啥吗？
>+ **重要的不是位置，是语义/逻辑**
>+ 因为xxx，所以xxx; 既然xxx, 但是xxx; 不是xxx, 而是xxx
>+ 本质上从语言的角度来看，并不是位置影响内容意思，而是逻辑/意义影响的
>+ **前缀只是换了个顺序，就无法cache hit匹配，就要重新计算，这很不合理**
>+ 语言明明是一种很灵活的东西~
>+ `白日依山尽，黄河入海流` 这句话中，尽在入的哪里,人都是要反应一会的，**人并不会特地去记语言的位置**

## 4.2 Absolute Positional Embedding

### 4.2.1 Sinusoidal Positional Embedding基本概念

<img src="img/20261218132049.png" width="60%">

+ 就是原始的`transformer`网络里的`pos_embed`, 直接新创建一个向量作为位置向量，每个token都有一个位置向量，然后把这个位置向量和词嵌入相加，得到包含位置信息的`word_embed`
+ 这样的话，`A`和`C`换了位置之后， 送入`self-attention`之后得到的值就不同了，就有了位置信息的差异~
+ 关于$p_0$这些位置向量的构建，最经典的就是`transformer`网络里构建方式，即:
  + Positional Encoding: `sine and cosine`
  + 原文里的公式是:

$$
\begin{aligned}
PE_{(pos, 2i)} &= \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right) \\
PE_{(pos, 2i+1)} &= \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
\end{aligned}
$$

![](img/20261218132103.png)
+ [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
+ `Sinusoidal Positional Embedding`，`Sinusoidal`就是正弦的意思
+ 上图中$p_0, p_1, p_2, p_3, p_4$的$d$用来表示这个位置向量的长度，
  + 即: $p_0$是一个$d$维向量
  + 同时，$p_0[i]$表示$p_0$这个$d$维向量的第$i$个分量
+ 原文里的公式没上图里给的清楚，所以构建`pos_embed`的时候是偶数位用`sin`, 奇数位用`cos`来赋值的
  + 上图公式里的$k$就表示是第几个位置，$k$越大，则输入这个公式的弧度值就越大 ($y = sin x$中的$x$默认是弧度（radians）)
+ 左半图:
  + 右侧上面表示所有位置的第0维的样子， `sin`图像
  + 右侧下面表示所有位置的第1维的样子, `cos`图像
+ 右半图:
  + 类似的，也是表示所有位置的第10维的样子, `sin`图像
  + 但是很明显 0维和10维的图像不一样，因为周期不同，sin里的自变量值不同~

之前其实看过这个`wpe`的嵌入的样子
+ 在[code\gpt2\10_gpt.ipynb](../../code/gpt2/10_gpt.ipynb)的 **## 参数可视化** 部分
+ 详见: [## 2.2 gpt2的wpe可视化](../../md/10_复现GPT-2.md#22-gpt2的wpe可视化)

---

![](img/20261218132144.png)
左半图：
+ 把`transformer`里的`wpe`全都画出来之后的样子
+ 横轴表示pos，纵轴表示每个pos的向量的维度
+ 所以每行的值如果画成折线图其实就是 `sin/cos`函数
+ 同时由于公式的特性，从维度0到维度120，维度0的一行，对比 后面维度120的一行，可以看到，频率在变低，周期在变长~

右半图：
+ 一般`pos_embed`都是偶数，所以对于每个位置`pos/k`来说，有一个`2i`,就一定会有个`2i+1`， 而这个$i$分别会被用在`sin`和`cos`公式里
+ 左边的公式，sin和cos里的内容都是基于$i$的 → 一个$i$会产生一个向量
  + 画在二维平面上，就是个向量
  + 随着$k$的变化(即: $i$不变，$k$进行变化)，这个向量就会在坐标轴上进行旋转
+ 关于转一圈需要多少个$k$, 即经过多少个位置循环一圈，可以计算一下, 根据
  $$\frac{k}{10000^{2i/d}}=2\pi$$
+ 则
  $$
  \begin{aligned}
    k &= 2\pi * 10000^{2i/d}\\
    d &= 128\\
    i &=0, 1, ..., \frac{d}{2}-1 = 0，..., 63\\
  \end{aligned}
  $$
+ 则当`i=0`(对应第0和1维)，`k = 2*math.pi*10000**0 = 2*math.pi`≈ 6.3， 也就是对于第`0`维和第`1`维，每`6`个位置就转了一圈
+ 当`i=32`(对应第64和65维)，`k = 2*math.pi*10000**(64/128) = 2*math.pi*10000**0.5`≈ 628.3， 也就是对于第`64`维和第`65`维，每`628`个位置才转了一圈
+ 当`i=63`(对应第126和127维)，`k = 2*math.pi*10000**(126/128) `≈ 54410， 也就是对于第`126`维和第`127`维，每`54410`个位置才转了一圈
  
```bash
In [1]: import math
In [2]: 2*math.pi
Out[2]: 6.283185307179586
In [3]: 2*math.pi*10000**0.5
Out[3]: 628.3185307179587
In [4]: 2*math.pi*10000**(126/128)
Out[4]: 54410.14313077674
```

没有找到老师这部分内容的出处来源，可能是老师自己画的
+ [Transformer升级之路：1、Sinusoidal位置编码追根溯源](https://kexue.fm/archives/8231)
  + 我还是更喜欢知乎的排版: [Transformer升级之路：1、Sinusoidal位置编码追根溯源](https://zhuanlan.zhihu.com/p/359500899)
+ 网上可以看到的关于旋转的解释，基本都是和`RoPE`或者`相对位置嵌入`相关的

---

<img src="img/20261218132204.png" width="60%">

+ 所以对于每个维度，随着$k$位置/pos的变化
  + 维度小的，转一圈的速度就快，如上图的左图, dim=0,1
  + 维度中间的，转一圈的速度也还比较快，如上图的中间， dim=10,11
  + 维度太大的，转一圈的速度就很慢，如上图右边， dim=100，101
+ 所以这就很像一个时钟，小的就是秒针，中间的是分针，大的是时针

每两个数值构成一个指针，那么**原始的transformer有128维度，就是64个指针，随机排列，就能够唯一确定一个pos在空间中的位置**！

---

### 4.2.2 Sinusoidal Positional Embedding为什么可以体现相对位置[体现为“固定旋转”（线性变换）]
![](img/20261218132226.png)

为什么`transformer`要选择`Sinusoidal Positional Embedding`作为编码方案呢
+ 虽然上面那个旋转的指针系统看着不错，确实可以通过使用向量的方式唯一定位一个位置
+ 但是真正重要的是这种编码可以体现`相对位置`

关于`relative position`, 如上图所示：
+ 左半图， 不管输入是`猫吃了鱼`，还是`.....(一大坨文字)猫吃了鱼`，都希望`鱼`能够关注相对位置，尽可能的找到`猫`，即: `attend`到`猫`的时候更关注相对位置
+ 右半图，以及如果说`鱼`和`猫`的相对位置太远了，注意力就要变小一些，这样才符合常理

---

原始的`Transformer`论文中，关于`position embedding`, 有以下内容：
>[!NOTE]
> We chose this function because we hypothesized it would allow the model to easily learn to attend by relative positions, since for any fixed offset $k$, $PE_{pos+k}$ can be represented as a linear function of $PE_{pos}$.
+ 这部分的意思就是: **将`位置偏移`理解为`向量空间中“固定线性变换（旋转）`**

参考：
+ [Transformers 中，词向量的排列本身就包含了位置信息，为什么还需要位置编码？ - 巧睿奇AI的回答 - 知乎](https://www.zhihu.com/question/647150549/answer/3520531981)
  + 虽然是写死的绝对位置编码，但却巧妙的捕捉到了相对位置关系
+ [我在哪里？位置编码，从正弦到 RoPE](https://gangliao.ai/books/attention-from-scratch/zh/positions/?spm=a2ty_o01.29997173.0.0.e3e3c921Zj9TD1)
  + 这里有个时钟的动图，画的挺好的

---

<img src="img/20261218132253.png" width="60%">

+ $p_k$表示位置$k$的位置向量，
+ $M_r$是一个矩阵
+ $p_{k+r}$就是和$p_k$相对距离为$r$的另一个位置向量
+ 所以$M_r$就是`matrix relation`的意思，目的就是要找出一个矩阵，可以建立$p_k$和$p_{k+r}$的相对位置关系
  + 上面列的三个公式:
  + $p_4 = M_3p_1$
  + $p_14 = M_3p_11$
  + $p_104 = M_3p_101$
  + 是想说明，这个相对位置矩阵，和$p_k$以及$p_{k+r}$都没关系，只和$r$这个相对位置有关系
+ 为了简化表示，这里用$z$代替$10000^{2i/d}$
+ 直接反向推理两个位置($p_k$和$p_{k+r}$)之间的关系，看看这个$M_r$长什么样
  + 这里还复习了一下`cos`和`sin`的计算公式~（三角函数合角公式）
  + 具体推理过程见下图——其实和[Transformers 中，词向量的排列本身就包含了位置信息，为什么还需要位置编码？ - 巧睿奇AI的回答 - 知乎](https://www.zhihu.com/question/647150549/answer/3520531981)这个人说的是一个东西，但是这个人的证明过程写法有点繁琐
  + 建议自己手写一遍，其实很简单，就是个简单的代入替换~ 然后搞清楚乘法加法把$M_r$矩阵构建好就行

---

![](img/20261218132308.png)
![](img/20261218132325.png)
+ 推理截止到左半图的$M_{r,i}$矩阵就够了,从这个矩阵就可以看出:
  + 这个矩阵只和$r$有关，即: 只和两个要计算 相对位置 的关系的向量的 相对位置 有关
  + 这个$r$的取值其实很简单~
  + 因为`Sinusoidal Positional Embedding`
+ 之后右半图就是扩展一下
  + $i$取不同的值，构建出一个很大的 表示相对位置 的矩阵~
  + 右图表示的就是`两个完整的位置向量`，通过一个矩阵表示 相对位置关系~
+ 所以要表达的就是:
  + **通过`Sinusoidal Positional Embedding`编码的位置向量，天然可以表示相对位置关系**

>[!TIP]
>那么问题来了<br/>
>**构建的位置向量里隐含了对相对位置关系的建模，模型就一定能解读/学习利用到这层意思吗**
><br/>详见： [X.1 Sinusoidal Positional Embedding真的能让网络得到相对位置关系吗？](#x1-sinusoidal-positional-embedding真的能让网络得到相对位置关系吗)

---

### 4.2.3 SPE中的相对位置建模对注意力分数的影响？

![](img/20261218132338.png)
+ `Sinusoidal Positional Embedding`中隐含的对`相对位置关系`的建模，理论上会对后续`self-attention`的建模有什么影响？

这里先不考虑`位置向量`是如何编码的，单纯考虑如果还是使用`加`的方式把位置向量加到嵌入中去，则：
+ 基本的符号定义，目的是观察这样的位置向量引入对计算出的`attn`会有什么影响
+ 这里$q_B \cdot k_A = (q_B)^T k_A$依然是说明这里用来计算的都是一维向量，两个一维向量的点乘结果 = 对应进行矩阵乘法的计算结果
+ 根据 加法分配律‌：矩阵加法的转置等于转置后相加，即 $(A+B)^T = A^T + B^T$
+ 从上图可以看出：
  + 结果的第一行：$x_B^TW_q^TW_kx_A$ 这部分内容只和词嵌入部分有关，只和$x_B$和$x_A$有关
  + 结果的第二行: 有位置也有内容
  + 结果的第三行: $p_m^TW_q^TW_kp_n$只有位置，不过这里只能体现绝对位置，看不出$p_m$和$p_n$的相对位置关系，因此需要在位置嵌入里包含/建模相对位置关系
+ 这里**假设用一个矩阵表示相对位置关系**(`Sinusoidal Positional Embedding`符合这个特征，也有很多其他方式也符合这个特征)
  + $p_{k+r} = M_rp_k$
  + 对应到: $p_m$和$p_n$, 则可以表示为: $p_m = M_{m-n}p_n$
  + 代入$p_m^TW_q^TW_kp_n$, 得到 $(M_{m-n}p_n)^TW_q^TW_kp_n$
+ 继续化简，和 右半图 一样
  + 根据 ‌乘法逆序律‌：矩阵乘积的转置等于转置后的逆序乘积，即 $(AB)^T = B^TA^T$
  + 就得到了和相对位置有关的结果:  $p_n^TM_{m-n}^TW_q^TW_kp_n$中的$M_{m-n}^T$
+ 所以**从整体的三行结果来看： 这个相对位置关系的影响非常有限**。。。
+ 即： `Sinusoidal Positional Embedding`这种绝对位置编码，**虽然包含一些相对位置关系的建模，但是这种相对位置关系的建模，对最后的自注意力机制的影响十分有限~**
 

## 4.3 Relative Positional Embedding

既然觉得相对位置重要，那就直接建模相对位置就好了，不需要再让绝对位置隐含相对位置~

### 4.3.1 ALiBi
<img src="img/20261218132349.png" width="60%">

+ [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409)
+ [知乎文章： 大模型位置编码-ALiBi位置编码](https://zhuanlan.zhihu.com/p/656684326)
+ `ALiBi`的思想非常简单，
  + 不在输入网络的嵌入上叠加位置向量
  + 而是在正常计算完 注意力权重 之后，直接从里面减去$b(m-n)$, 这里的$m-n$就是相对位置，$b$是手动设置的常量
  + 这样的话，距离越远，则`attn_weight`就越小
  + 可以给不同的`attn head`设置不同的`b`

不过，这个方法存在一些很显然的问题：
+ [当注意力机制悄悄失明：ALiBi位置编码里藏了三年的数字陷阱](https://baijiahao.baidu.com/s?id=1874053287849332271&wfr=spider&for=pc)
+ [When Attention Goes Blind: Numerical Failure in ALiBi Positional Encodings](https://arxiv.org/abs/2608.03994)

|论文图示|结果图示|
|---|---|
|![](img/20261221155335.png)|![](img/20261221160059.png)|
|当给每个`head`计算`attention scores`时，<br/>`Linear Biases`(ALiBi)这个方法就是给每个`attention scores`(左, 即: qk算出来的注意力权重)加一个常数偏置(constant bias,右)<br/>使用`ALiBi`方法的时候，不会在网络底部添加位置嵌入|实验结果：<br/>横轴表示输入长度<br/>纵轴是困惑度`perplexity`, 越低表示模型效果越好<br/>marker是方形的，就是`Sinusoidal`,其他表示就是`ALiBi`的<br/>可以看出：<br/>1. 哪怕`ALiBi`是在512的长度训练，但是推理也由于任何一个用`Sinusoidal`训练的长度<br/>2.`ALiBi`在 1536和2048训练的结果差不多~，两条线看着差不多要重合了 |

### 4.3.2 以T5为例(learn相对位置的bias)

如果说上面 ALiBi这么简单的用线性偏置描述相对位置的方法就可以取得这么好的效果，那么把上面的手动设定的$b$改成可学习的参数会不会更好？

其实在`ALiBi`之前，就有很多工作是`learn`相对位置的`bias`的

<img src="img/20261218132451.png" width="60%">

+ [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683)
+ 其实`T5`里就是可学习的参数，但是还没有`ALiBi`效果好
+ 所以给人们的启示就是:
  + 绝对位置没那么重要，相对位置最重要！
  + 要去研究相对位置，效果杠杠的~ 分分钟SOTA

## 4.4 RoPE
### 4.4.1 基本概念说明
`RoPE`是比`ALiBi`还早出现的，同时在一些指标上，`ALiBi`比`RoPE`还好，但是最终得以广泛应用的是`RoPE`
+ [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)

<img src="img/20261221150739.png" width="60%">

+ 左上图示： `Sinusoidal Positional Embedding`这种绝对位置编码
+ 左下图示： `ALiBi`这种相对位置编码
+ 右侧图示： `RoPE`的基本方法
  + 在计算`attn_weight`(也就是: `attention scores`)之前，把对应的$q_B$和$k_A$都加入位置信息
  + 这里加入的方式比较特别，不是像之前那样直接加减一个常量/向量
  + 而是通过矩阵旋转的方式内嵌进去位置信息，得到$q_B^m$和$k_A^n$
  + 靠这种方式得到的$q_B^m$和$k_A^n$进行计算，可以等价于计算$(k_A)TR_{m-n}q_B$， 其中$R_{m-n}$也是只和$q_B$和$k_A$的位置$m$和$n$有关的一个矩阵
+ `RoPE`的方法不影响`attn_weight`的计算过程
  + 所以不会影响`FlashAttention`的优化操作，也不会影响`kv-cache`(这时候存的就不是$k_A$了，而是$k_A^n$了)
  + 相比于`ALiBi`,对工程更友好，不需要修改很多东西~

---

![](img/20261221150801.png)
+ 可以回忆一下之前在`Sinusoidal Positional Embedding`里的内容，最后推理出的两个位置向量的相对关系表示的矩阵，其实每组都是一个顺时针旋转矩阵
+ 因此，其实`相对位置关系`可以描述成`旋转角度`
+ 这里分析的方式也是类似的，也是两个两个一组进行分析
  + 关于为什么是两两一组进行旋转，而不是整个向量一起旋转，见[Transformers 中，词向量的排列本身就包含了位置信息，为什么还需要位置编码？ - 巧睿奇AI的回答 - 知乎](https://www.zhihu.com/question/647150549/answer/3520531981)的评论
  + 详见: [X.2 为什么是两两一组进行旋转，而不是整个向量一起旋转](#x2-为什么是两两一组进行旋转而不是整个向量一起旋转)

左半图：
+ 这里的操作就是只对前两维进行旋转
+ 右侧的$n\theta$其实是弧度，不是角度；$m\theta$同理

右半图：
+ 也是每两维，每两维进行旋转
+ 但是旋转的角度不同

---

### 4.4.2 旋转角度如何设置
![](img/20261221150829.png)
左半图：
+ 关于旋转角度的设定，这里直接沿用了`Sinusoidal Positional Embedding`里的内容
+ 还记得之前推导`Sinusoidal Positional Embedding`通过旋转矩阵实现相对位置的建模~


右半图
+ 可以看一下之前: [4.2.3 SPE中的相对位置建模对注意力分数的影响？](#423-spe中的相对位置建模对注意力分数的影响) 这部分内容的公式
  + 右半图和下面的公式推导作用  和 4.2.3 附近的内容是类似的
+ 注意: 右半图中的$k_A^n$表示 词嵌入$x_A$对应的`key`被嵌入了位置为$n$的信息，$q_B^m$也是类似的意思（**这里的位置嵌入/加入是通过旋转实现的**）
+ 如果希望建模相对位置，即：更看重相对位置的作用，那么可知:
  $$k_A^n \cdot q_B^m = k_A^{n+r} \cdot q_B^{m+r}$$
+ 只要相对位置一样，那么注意力分数就应该一样，和绝对位置无关~ 
  + 图示里 1和3位置算出来的`a` = 101和103位置算出来的`a`

接下来就是基于这个公式来进行说明

$$k_A^n \cdot q_B^m = k_A^{n+r} \cdot q_B^{m+r}$$

---

### 4.4.3 旋转矩阵相对位置公式推导

![](img/20261221150944.png)
**关于为什么RoPE可以达到上面那个公式的效果**

左半图：
+ 对于一个`k`向量，转$n\theta$可以得到一个向量，转$(n+r)\theta$可以得到另一个向量
+ 这两个向量可以通过转$r\theta$来得到
  
右半图：
+ 对于一个`q`向量，也是一样，
+ 关键在于：$q^m$转了$r\theta$之后得到的$q^{m+r}$, 与 $k^m$转了$r\theta$之后得到的$k^{m+r}$
  + $q^m$和$k^m$的内积(dot product)的结果 = $q^{m+r}$和$k^{m+r}$的内积
+ 这个操作成立的原因/背后的数学理论，如下：
  + $q$ 和 $k$ 是**没有**加位置信息的原始 Query 和 Key 向量
  + $R_m$ 是位置 $m$ 对应的旋转矩阵，$R_n$ 是位置 $n$ 对应的旋转矩阵
  + 加了位置信息的向量：$q_B^m = R_m q$，$k_A^n = R_n k$
  + 要证明:  $k_A^n \cdot q_B^m = k_A^{n+r} \cdot q_B^{m+r}$
  + 两边同时展开

$$
\begin{aligned}
k_A^n \cdot q_B^m &= k_A^{n+r} \cdot q_B^{m+r} \\
(k_A^n)^Tq_B^m &= (k_A^{n+r})^Tq_B^{m+r}  &\text{1.从向量变成矩阵格式}\\
(R_nk_A)^T(R_mq_B) &= (R_{n+r}k_A)^T(R_{m+r}q_B)  &\text{2.代入旋转矩阵}\\
k_A^TR_n^TR_mq_B &= k_A^TR_{n+r}^TR_{m+r}q_B   &\text{3.展开化简}\\
&= k_A^T(R_nR_r)^T(R_mR_r)q_B  &\text{4. 旋转矩阵相乘就等于角度相加}\\
&= k_A^TR_r^TR_n^TR_mR_rq_B &\text{5.展开化简}\\
&= k_A^TR_r^TR_mR_n^TR_rq_B &R_n^T 和 R_m交换\text{, 6.二维旋转矩阵乘法满足交换律}\\
&= k_A^TR_r^TR_mR_rR_n^Tq_B &R_n^T 和 R_r交换\text{, 6.二维旋转矩阵乘法满足交换律}\\
&= k_A^TR_r^TR_rR_mR_n^Tq_B &R_m 和 R_r交换\text{, 6.二维旋转矩阵乘法满足交换律}\\
&= k_A^TR_mR_n^Tq_B & QQ^T=I\text{, 7.旋转矩阵是正交阵}
\end{aligned}
$$
其中
+ 步骤4的原理详见: [X.2.4 二维中旋转矩阵就是角度相加](#x24-二维中旋转矩阵就是角度相加) 
+ 步骤6的原理详见: [X.2.5 旋转矩阵的转置还是个旋转矩阵](#x25-旋转矩阵的转置还是个旋转矩阵)
+ 步骤7的原理详见: [X.2.3 正交矩阵](#x23-正交矩阵)

![](img/20261221151001.png)
左半图：
+ 这个公式的意思是：$a = (k_A^n)^Tq_B^m = (k_A)^TR_{m-n}q_B$
+ 证明过程如下(等号左右换一下，好写)
  $$
  \begin{aligned}
  (k_A)^TR_{m-n}q_B &=(k_A^n)^Tq_B^m \\
  &=(R_{n}k_A)^TR_{m}q_B^m \\
  &=(k_A)^TR_n^TR_mq_B \\
  &=(k_A)^TR_{-n}R_mq_B &\text{，1. 旋转矩阵的转置就是一个反向旋转矩阵}\\
  &=(k_A)^TR_{m-n}q_B   &\text{，2. 二维中旋转矩阵相乘就是角度相加}
  \end{aligned}
  $$
+ 步骤1的原理详见: [X.2.5 旋转矩阵的转置还是个旋转矩阵](#x25-旋转矩阵的转置还是个旋转矩阵)，对于默认逆时针旋转$\theta$°的旋转矩阵，转置其实就是变成顺时针旋转$\theta$°
+ 步骤2的原理详见: [X.2.4 二维中旋转矩阵就是角度相加](#x24-二维中旋转矩阵就是角度相加) 
+ 老师给的证明过程，没有直接应用旋转矩阵的一些定理，是从旋转矩阵的原始矩阵形态开始推导的，讲了这么久，终于第一次在ppt里展示了**逆时针旋转矩阵**

右半图：
+ 老师的证明过程写的有点复杂了。。。
+ 右半图和左半图的下半部分一样，都是以 前两个维度，即: `q`和`k`的第一组向量，作为示例，来进行代入计算和证明
+ 其实这里也应用了一些 旋转矩阵 的性质，但是老师没有展开讲~

![](img/20261221151019.png)
左半图：
+ 进一步，上面是证明$(k_A^n)^Tq_B^m = (k_A)^TR_{m-n}q_B$
+ 这里是证明这两个向量，同时移动$r$个位置，但是相对位置不变之后的结果~
+ 反正目的都是为了说明: **只要相对位置不变，应用了`RoPE`编码的注意力分数就不会改变**
  
右半图：
+ 综合上面的两个论证，就可以得出下面这个公式： $(k_A^n)^Tq_B^m = (k_A^{n+r})^Tq_B^{m+r} = (k_A)^TR_{m-n}q_B$
+ $(k_A^n)^Tq_B^m = (k_A^{n+r})^Tq_B^{m+r}$ 
  + 说明可以描述相对位置，相对位置不变，注意力分数就不会变
+ $(k_A^n)^Tq_B^m = (k_A)^TR_{m-n}q_B$ 
  + 说明`RoPE`这种把相对位置嵌入`kq`向量中的做法，是完全可以建模相对位置关系的，而且只和相对位置的距离有关
  + 即：**直接对`k`和`q`向量按照每两维进行旋转，结果就相当于进行了一个 旋转矩阵的相对旋转角度 的建模**
  + 对`k`旋转`n`, 对`q`旋转`m`, 相当于直接对`qk`进行了一个旋转`m-n`(`q`和`k`的相对旋转角度)的操作
  + 这里我有个问题，详见： [X.3 个人对RoPE存在的一些疑问](#x3-个人对rope存在的一些疑问)
+ 另外，这里还有个问题：
  + $(k_A)^TR_{m-n}q_B$这个操作，其实在实操中有两种方法可以实现：
  + 方法1：对`q`和`k`分别进行旋转
  + 方法2: 只对`q`直接进行`m-n`的旋转
  + 实际工程上，采用方法一，而不是方法二，是因为：
    + 如果全都加在`q`上，那么在计算`q`对每个`k`的`attn_score`时，则每次$R_{m-n}$都会变化，每次$R_{m-n}q$都会发生改变，也不方便`FlashAttn`等的优化方法
    + 详见: [X.4 Rm q Rn k = q Rn-m k 为什么不用后者来计算RoPE的attn_weight](#x4-rm-q-rn-k--q-rn-m-k-为什么不用后者来计算rope的attn_weight)

---

### 4.4.4 RoPE不保证相对距离越远，attn_weight越小(RoPE实操)

![](img/20261221151041.png)
左半图：
+ [Round and Round We Go! What makes Rotary Positional Encodings useful?](https://arxiv.org/abs/2410.06205)
+ <https://colab.research.google.com/drive/1rWDtAkScrb2K3tcprSTzwuRQo5bGiyKJ?usp=sharing>
  + 这个代码里讲的很清楚，给的例子很好的说明了： **RoPE不保证相对距离越远，attn_weight越小**

右半图：
+ RoPE不保证相对距离越远，attn_weight越小的，这也不一定是坏事
  + 尤其是在当前长上下文的情况下~ 
  + 或者多轮对话的情况下，当前对话引用了历史对话中的内容，这时候就不希望注意力权重变小了
+ ALiBi是保证距离越远，attn_weight越小，但是也有自己的问题

## 4.5 Train short, test long

这里讲的比较简略，更详细的可以看：[How LLMs Scaled from 512 to 2M Context: A Technical Deep Dive](https://amaarora.github.io/posts/2025-09-21-rope-context-extension.html)

### 4.5.1 基本概念和性能比较

<img src="img/20261221151712.png" width="60%">

+ `Train short, test long`意思就是: **训练的时候用短的上下文长度，但是推理的时候可以推理很长~**
+ 这在实际应用的时候就很有帮助，
  + 因为训练的时候，很长的`sequences`会对硬件要求很高，同时这样的语料也不好找
  + 同时如果想用`agent`，就希望`transformer`永远运行下去，这就需要`context window`最好是无限大
  + 那么除了硬件的限制，就是`position embed`限制上下文长度了
+ 所以有没有一种`position embedding`方式可以实现`Train short, test long`?

<img src="img/20261221152942.png" width="60%">

+ [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409)
+ 假设`Train`的序列长度是`N`, 但是推理的时候输入的长度直接是`LN`(即: `N`的`L`倍)
  + 做法是: 直接把那个位置按照顺序，继续设置成`N+1`, `N+2`...
+ RoPE是否可以处理: 推理长度 超过 训练的最大长度 的情况呢？ 实测结果是不行

<img src="img/20261223104200.png" width="80%">

+ 根据[Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409)中的实验
+ 左图实验：是在512的长度上训练的，横轴表示推理长度，可以看到：
  + `Sinusoidal`在512长度之后直接崩溃了
  + `Rotary`(即: `RoPE`)也就比`Sinusoidal`好一丢丢
  + `T5(bias)`就是可学习的相对位置，也不太行
  + 只有`ALiBi`可以承受在推理时，超过训练的长度的情况
+ 右图实验同理，不过是在1024的长度上训练的，结果也是类似的

由于`ALiBi`没有什么可以改进/调整的空间，所以后续的研究都集中在了如何扩展RoPE使其可以`train short, test long`,就有了后来的`YaRn`等方案~

---

### 4.5.2 为什么RoPE不能train shot, test long

这个标题其实不太合适，这个**原因不仅是`RoPE`的，也是`Sinusoidal`的**，毕竟这两个本质是一个东西~

<img src="img/20261223141718.png" width="60%">

+ 简单图解的话，就是`RoPE`训练的时候只见过左边的旋转角度
+ 然后推理遇到右边这种没见过的旋转角度，就直接崩溃了~
+ 外推失败，没见过这种旋转角度/位置向量的周期模式

---

### 4.5.3  Position Interpolation, PI
![](img/20261223141835.png)

参考了：
+ arxiv：[Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595)
+ kaiokendev的github博客：[Extending Context is Hard…but not Impossible](https://kaiokendev.github.io/context#a-bigger-problem)
  
主要说明：
+ 由于`RoPE`不能直接外推，从`N`→`LN`
+ 因此不能通过外推的方式来进行，而需要通过插值的方式来进行，即：不`外推（Extrapolation）`，而是 `插值（Interpolation）`
+ 做法就是：
  + 位置编号可以不是整数！
  + 如果最大长度伸长`L`倍，则每个`position index`都乘上`1/L`
+ [Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595)
  + 是Meta AI团队于2023年提出的一篇论文，
  + 核心是 提出了位置插值（**Position Interpolation, PI**）方法‌，用于扩展基于RoPE的LLM（如LLaMA）的上下文窗口，最大可扩展至32768个token，且仅需不超过1000步微调。‌‌
+ 但是想要使用这种方法，还是需要对模型进行微调~（即：模型对于不是整数的pos仍然是不大好处理的~）
+ 论文里的图其实很清楚：

  <img src="img/20261223135349.png" width="50%">

---

### 4.5.4 Frequency-Based Approach(高频和低频分开修改)

<img src="img/20261223142223.png" width="60%">

+ 上面的`PI`方法对向量的所有维度进行的操作都是一样的，都是`1/L`这样改变旋转角度的，相当于是 $pos_{new} = f(L)*pos_{old}$
+ 那么是否可以对不同的维度进行不同的操作呢？
  + 之前都是 `i=0`每次影响两个维度
  + 那么可以考虑进行一个操作: $pos_{new} = f(L, i)*pos_{old}$ 使得在进行位置扩展的时候，不仅考虑上下文长度`N`的扩展倍数`L`, 同时考虑当前这个分量的维度`i`
+ 这就是`frequency-based approach`类的想法
+ 具体的设计原则：
  + `i`比较小的地方，就是之前在`Sinusoidal`里比较高频的分量，对应秒针，大概6个`i`就一个周期。这种高频的分量，一般不进行改动~
  + `i`比较大的地方，就是低频的分量，就需要压缩~(需要插值)

Positional Interpolation (PI) 之后，针对 RoPE（旋转位置编码）长上下文扩展的重要演进
1. **NTK-aware 缩放 (NTK-Aware Scaled RoPE)** 最初并非出自传统学术论文，而是由开源社区（Reddit r/LocalLLaMA 用户 bloc97 等）在 2023 年中提出的一种启发式方法，随后因其卓越的有效性被学术界广泛引用，并成为 YaRN 等后续论文的重要理论基线
2. **YaRN** 是对早期“纯线性插值”（PI）和“纯外推”的巧妙折中与优化。它发现：模型对短距离依赖（高频维度）非常敏感，强行插值会破坏局部语义；而对长距离依赖（低频维度）则具有一定的外推容忍度。因此，YaRN 采用了混合策略

<img src="img/20261223154604.png" width="60%">

+ 这里假设长度是`N=128`, 
  + 那么当`i=0`的时候，可能已经转过好几个周期了，因为高频，所以模型学习的时候，这一圈全都学过了，无非是重复转几圈~
  + 但是当`i=32`的时候，同样是 128 长度的向量，可能就只转了一个弧/扇形，所以一旦`N`变长，其他没学过的部分就会导致模型崩溃
    + 所以需要对低频的部分的`N`进行压缩，把它压到模型已经学过的范围里/周期里
  + 关于`N`，pos位置的绝对值，这个变量是如何在`RoPE`中发挥作用的，见下面公式（老师没有提前讲，所以这部分是混乱的~）
+ 这里注意：`Sinusoidal Positional Embedding`的公式，很明显，这里的计算公式$f(pos, i, d)$是和`pos`有关的
  $$
  \begin{aligned}
  PE_{(pos, 2i)} &= \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right) \\
  PE_{(pos, 2i+1)} &= \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
  \end{aligned}
  $$
+ 而`RoPE`的位置计算：
  + $\theta_i = \frac{1}{10000^{2i/d}}$ （通常写为 $10000^{-2i/d}$），在 RoPE 中被称为**基础旋转频率**（Base Frequency）或**角度步长**
  + RoPE 的核心操作是将位置 $pos$（或记为 $m$）的信息注入到向量中。对于位置 $m$ 的向量，它在第 $i$ 个二维平面上的**实际旋转角度**是：
  $$ \phi = m \cdot \theta_i $$
  + 也就是说，$\theta_i$ 只是决定了“每移动一个位置，向量旋转多少弧度”，而**最终旋转了多少，是由 $pos$ (即 $m$) 决定的**。$pos$ 越大，累积旋转的角度就越大。


### 4.5.5 Frequency-Based Approach——NTK-Aware Scaled RoPE

<img src="img/20261223154712.png" width="60%">

+ 基于上述`Frequency-Based Approach`的基本思想，就出现了`NTK-aware 缩放 (NTK-Aware Scaled RoPE)`方法
+ `NTK-aware 缩放 (NTK-Aware Scaled RoPE)`是由 由开源社区（Reddit r/LocalLLaMA 用户 bloc97 等）提出的一种优化方法
  + <https://www.reddit.com/r/LocalLLaMA/comments/14lz7j5/ntkaware_scaled_rope_allows_llama_models_to_have/>
  + 下面的左图就来自用户`bloc97`
+ 基本思想很简单，直接对每个`i`对应的分量乘上
  $$f(L, i) = (\frac{1}{L})^{\frac{2i}{d-2}}$$
  + `L`表示扩展原始训练的RoPE的最大长度`N`的倍数
  + 当$i=0$的时候，高频分量部分相当于乘以 $1$， 相当于不变~
  + 当$i=\frac{2}{d}-1$的时候( `i` 可以取的最大值)，低频分量部分相当于乘以 $\frac{1}{L}$, 就是原始的`PI`(Position Interpolation)用的公式了
+ 就满足了：
  + 高频基本不变，低频部分

---

其他表示方式，NTK-aware Scaled RoPE 的一些术语：

$$ \theta_i = m \cdot b^{-\frac{2i}{d}} $$
- $m$ 是 token 的位置索引（如 0, 1, 2, ...）。
- $b$ 就是 **`base`**（基础频率底数）。在 LLaMA 系列模型中，这个值默认被硬编码为 **10000**。
  - 所谓的放大`base`, 就是上面的`LN`,把原始的最大长度放大`L`倍
- $\omega_i = b^{-\frac{2i}{d}}$ 被称为该维度的**旋转频率**。   这里$i = 0,1,...,2/d$

---

![](img/20261221153248.png)
左半图：
+ 来自 <https://www.reddit.com/r/LocalLLaMA/comments/14lz7j5/ntkaware_scaled_rope_allows_llama_models_to_have/> 用户`bloc97`
+ 实验说明：
  + 横轴是`perplexity`(PPL)
  + 这里实验用的是`LlaMA 7B 2048`模型，不进行训练，
  + `scale=1`, 就是上面的`L=1`(其实就是原始的`RoPE`),可以看到，在上下文长度超过2048之后，灰色线，模型性能就下降了
  + `scale=4`, 就是`PI 位置插值`的方法(`LN`中的`L=4`)， 但是不训练的话，可以看到，整体性能都变差了（原始PI论文中，是需要微调的）
  + `α=8`，用这里的`NTK-Aware Scaled RoPE`的方法，同样不进行微调，**虽然在2048之后优于原始的`RoPE`, 但是在2048之前是比原始的`RoPE`要差的，所以最好还是微调一下~**

右半图：
+ [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071)
+ 图自：[Extending the Context of Pretrained LLMs by Dropping Their Positional Embeddings](https://arxiv.org/abs/2512.12167)
  + 这个文章使用的标记/公式:  define new RoPE frequencies $𝜔^′_𝑚 = 𝛾_𝑚𝜔_𝑚$ with `scaling factors`
  $$
  \gamma_m^{\text{PI}} = \frac{1}{s}, \quad \gamma_m^{\text{NTK}} = \left(\frac{1}{s}\right)^{\frac{2m}{d_k - 2}}, \quad \text{and} \quad \gamma_m^{\text{YaRN}} = (1 - \kappa_m)\frac{1}{s} + \kappa_m,
  $$
  + define the extension factor $𝑠 = 𝐶_{test}/𝐶_{train}$
  + `PI`中，每个 $R(\omega_m) \in \mathbb{R}^{2 \times 2}$ 代表一个二维平面旋转矩阵，其旋转角度为 $\omega_m = b^{-2(m-1)/d_k}$。该矩阵作用于向量 $q_i$ 和 $k_j$ 中由第 $2m$ 和 $2m+1$ 维构成的子空间。其中，基数 $b$ 通常设定为 10,000。
    + **$R(\omega_m)$**: 这是一个 $2 \times 2$ 的旋转矩阵，形式通常为 $\begin{pmatrix} \cos \omega_m & -\sin \omega_m \\ \sin \omega_m & \cos \omega_m \end{pmatrix}$。
    + **$\omega_m$**: 这是旋转的频率（或基础角度）。公式 $b^{-2(m-1)/d_k}$ 表明频率随着维度索引 $m$ 的增加而呈指数级衰减（波长变长）。
    + **$b=10,000$**: 这是 RoPE 论文中设定的标准基数（base），用于控制频率的衰减速度。
+ 原始的`RoPE`中，
  + $\omega_m = θ_i = 10000^{-2(i−1)/d}, i ∈ [1, 2, ..., d/2]$
+ 横轴表示原始的RoPE频率，指的是位置向量里的高频(靠前的位置分量)/低频(靠后的位置分量)
+ 纵轴表示缩放比例，在`LN`的`L=2`的情况下, $\omega_m = 10000^{-2(i−1)/d}$, 所以`original RoPE frequency`, 即：$\omega_m = 10^{4 \times {-2(i-1)/d_k}}$
+ `L=2`,
+ 对于`PI`来说，执行的操作就是: 每个`position index`都乘上`1/L`,也就是每个频率都缩小 0.5倍，对应上图的青色线
+ 对于`RoPE-NTK`来说，执行的操作就是: $f(L, i) = (\frac{1}{L})^{\frac{2i}{d-2}}, i = 0,1,...,2/d-1$, 用这个乘以原始的$\omega_m$
  + 所以可以看到，对于 `i=0`(横轴$10^0$)的地方，缩放是1，即: $\frac{1}{2}^0$
  + 对于$\omega_m = 10^{-1}$, 即$10^{4 \times {-2(i-1)/d_k}} =10^{-8(i-1)/d_k}, → -8(i-1)/d_k = -1$ → $i = \frac{d_k}{8}+1$，也勉强还是算高频部分，整个位置向量分量的八分位数~
    + 代入$f(L, i) = (\frac{1}{L})^{\frac{2i}{d-2}}, i = 0,1,...,2/d-1$，可得: $\frac{1}{2}^{\frac{\frac{1}{4}d_k +2}{d_k-2}} ≈ \frac{1}{2}^\frac{1}{4}$
    ```bash
      In [1]: 0.5**0.25
      Out[1]: 0.8408964152537145
    ```
    + 和上图横轴为 $10^{-1}$得到的缩放因子的结果是类似的
  + 类似的，对于$\omega_m = 10^{-4}$,代入可得$i = \frac{d_k}{2}+1$，代入缩放公式可得$f(L, i) = (\frac{1}{L})^{\frac{2i}{d-2}} =(\frac{1}{2})^{\frac{d_k +2}{d_k-2}}≈ \frac{1}{2}$ = 0.5, 和上图横轴为 $10^{-4}$得到的缩放因子的结果是类似的
  + 没仔细看论文里$d_k$的取值，所以近似了一下~
+ 老师没讲`YaRn`，所以这个曲线暂时不看~

---

### 4.5.6 Dynamic Scaling

![](img/20261221153348.png)
左半图：
+ <https://www.reddit.com/r/LocalLLaMA/comments/14mrgpr/dynamically_scaled_rope_further_increases/>
+ 之前的那些 位置插值 的方法(`PI`/`NTK-aware`/`Yarn`)带来的问题是： 
  + 可以解析长文本，达到`Train short, test Long`的效果，
  + 但是会导致短文本上的效果变差~
+ 所以可以看到: [X.8 Yarn的使用(Qwen3 vs Qwen4)](#x8-yarn的使用qwen3-vs-qwen4)里，`Qwen3`还支持`Yarn`, 到了`Qwen4`就变成了原生支持百万长度的上下文了~

右半图：
+ `Dynamic Scaling`的意思就是：如果没有超过原始训练的窗口长度，就用原始的，超过了，再用`Frequency-Based Approach`类的方法去插值处理
+ 有很多做法：
  + 左半边，直接超过了就全部位置都进行`RoPE Scaling`
  + 右半边，超过某个阈值之后，一部分位置进行`RoPE Scaling`
  + 还有很多其他设计方式，但是都有统一的问题。。。
+ 直觉上来说， `Dynamic Scaling`就应该是这样做的，超出了再插值，不超出就用原始的，这样肯定是效果最好的
+ 但是实际上，`Dynamic Scaling`会破坏`kv-cache`， 所以实际上不太好操作~
  + 举个例子，比如：在一长串对话的开始，还位于`N`的范围里，那肯定就是不用`RoPE Scaling`，一般都是存储旋转后的`kv`
  + 聊着聊着，历史对话导致对话长度超过了`N`, 那就需要进行插值，不管是全部插，还是一部分超过某个部分后一部分插值
  + 都会导致原先`N`里的内容的存储的`kv`发生变化，反而会导致计算变慢，影响速度优化~
+ 所以从优化角度讲，确实不建议使用
+ 改进/工业界使用详见: [X.9 Dynamic Scaling的缺陷和改进](#x9-dynamic-scaling的缺陷和改进)

### 4.5.7 Frequency-Based+Dynamic

![](img/20261224150421.png)
+ `Dynamic Sampling`的来源也是`reddit`: <https://www.reddit.com/r/LocalLLaMA/comments/14mrgpr/dynamically_scaled_rope_further_increases/>
+ 关于`Dynamic Sampling`的效果，如上图所示
  + 很明显，原始的RoPE，带有`ntk`的`RoPE`都在长度超过一部分之后直接起飞了
  + 而`Dynamic Sampling`不仅保证了 2048前效果和原始的`RoPE`一致，超出2048的部分，性能离谱的没那么快~
  + `dynamic linear`表示`Dynamic Sampling`+`PI`, 就是N以内原始，N以外再插值
  + `dynamic ntk`表示`Dynamic Sampling`+`NTK`, 也是N以内原始，N以外再用分频率插值的办法
+ 其实就是 `Dynamic Sampling`的方法结合`Frequency-Based`的方法

---

![](img/20261224150513.png)
左半图：
+ PPT的标题动态的英语拼写错误~
+ `Dynamic Sampling`的方法结合`Frequency-Based`存在一个问题， `Dynamic Sampling`该从输入长度的哪里开始介入呢？？？
+ [LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens](https://arxiv.org/abs/2402.13753)
+ 所以`LongRoPE`使用了`evolutionary search`进化搜索，搜出来一个策略~

右半图：
+ [LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens](https://arxiv.org/abs/2402.13753)
+ 实验结果发现用了这个方法之后，上下文可以扩展到 200万的级别
+ 这个论文有点复杂，先微调了一次，然后延长了两次~


## 4.6 No Positional Embedding?!

![](img/20261221153610.png)
+ `self-attention`真的没有位置吗？
+ 之前在[4.1 为什么需要位置信息(原始的self-attention没有位置信息？)](#41-为什么需要位置信息原始的self-attention没有位置信息)中其实只考虑了第一个`self-attention`层的位置情况，但是如果考虑多层，情况就会有所不同
+ 考虑到`Transformer`中用的`self-attention`是`causal attention`(`casual`： 休闲的)，即：每个`q`只能看见它前面的`k`

左半图：
+ 就是之前在[4.1 为什么需要位置信息(原始的self-attention没有位置信息？)](#41-为什么需要位置信息原始的self-attention没有位置信息)中说的
  + 但是实际上，除了$o_D$之外，对于$o_A, o_B, o_C$，如果交换A和C的顺序，就算没有位置信息$o_A, o_B$也不同，因为包含的内容不同
  + 假设  猫吃鱼吗 分别对应ABCD

右半图：
+ 这里老师给的例子其实不大好，
+ 本意是想表明，第一层`self-attention`里会**存在受位置影响$o_A, o_B$，也存在不受位置影响的$o_C, o_D$**
  + `受位置影响`,即：交换顺序后，`o`的值会不同
  + `不受位置影响`,即：交换顺序后，`o`的值不会不同
+ 但是这种差异会在之后的层中慢慢变化
  + 比如这里： 
    + 第一层：是第1和第2个位置(从0开始)会因为位置变化不同，第3和第4个位置不会因为位置变化不同
    + 那么到了第二层，
      + 第二层的第1和第2个位置依然保持因为位置变化不同(因为上一层的输入本来就同)，
      + 而第3和第4个位置受到 第一次输入的第1和第2个位置的不同，所以也变的不同了
      + 至此，四个位置都会因为 输入顺序 不同，产生值的差异~
+ 所以其实哪怕没有`pos embed`,其实`transformer`网络内部只要足够深，也是可以分辨出输入顺序/位置信息的

---

![](img/20261221153626.png)
左半图：
+ [The Impact of Positional Encoding on Length Generalization in Transformers](https://arxiv.org/abs/2305.19466)
  + 这是个23年时候的文章，也比较老了
  + 这个比较图里，
    + 绿色的`Absolute Position Embedding`就是之前的`Sinusoidal Positional Embedding`,其他的也基本都见过
    + 横轴表示测试的上下文长度，这里比较短，基本都是40以内
    + 纵轴表示准确率，越高越好
    + 在多个下游任务上进行了微调，可以看到，大部分任务上，`NoPE`都是最好的

右半图：
+ 如果说`NoPE`表现还比有`PE`的好，那为什么现在大部分的LLM都加了`PE`呢
+ 2025年12月的这个文章对此进行了一些讨论：
  + [Extending the Context of Pretrained LLMs by Dropping Their Positional Embeddings](https://arxiv.org/abs/2512.12167)
  + 这个文章就是上面`PI, RoPE-NTK, YaRN`三者比较，我根据$\omega_m$计算缩放因子的那个ppt的文章
+ 两个图都是训练期间的loss图
  + 第一个图可以看出，`NoPE`其实是在训练期间就不如`RoPE`的，所以需要`positional embedding`是因为训练的时候需要
  + 那能不能训练的时候先把`positional embedding`加上，然后训练后期再去掉？从第二个图可以看出，可以这样，虽然loss会在去掉`pos embed`的那会短暂上升，但是训练了一会就可以回到和`RoPE`一样的loss了，这就是文章提出的`DroPE`
  + 所以这点说明: **模型确实是可以没有位置信息的，但是有了位置信息可以帮助模型训练！**

---

<img src="img/20261224161401.png" width="50%">

+ 最后实验结果发现，按照上面`DroPE`的方法，在`Train short, test long`上的效果是要优于`RoPE + Yarn`的

# X. 其他
## X.1 Sinusoidal Positional Embedding真的能让网络得到相对位置关系吗？

**prompt**: 
```bash
原始的Attention is all you need论文中使用的位置向量的表示方法Sinusoidal Positional Embedding，确实可以证明 这样构造的位置向量隐含了一个相对位置的关系，但是这个关系是三角函数表示的

但是我以前看过时序建模相关的论文，比如说天气预报领域，对于带有周期性的表现出sin，cos类关系的情况，神经网络无法很好的建模sin/cos这类的三角函数

我的疑问是:
虽然按照Sinusoidal Positional Embedding构造的位置向量确实隐含了一个相对位置的关系，但是Transformer类网络真的可以在训练过程中学到这样的关系吗？

有这方面研究的论文吗？比如观察某层里是否两个位置的向量真的满足上面建模的相对位置关系
```

时序建模（如天气预报）中观察到的“神经网络难以拟合 sin/cos 关系”的现象，在 NLP 的 Transformer 中同样存在。以下是具体的原理解释及相关研究论文的支撑。

**理论上 Sinusoidal Positional Embedding (正弦位置编码) 具备完美的相对位置线性变换性质，但大量的实证研究（Empirical Studies）和探测分析（Probing Analysis）表明，Transformer 实际上很难在训练过程中真正“学到”或“利用”这种复杂的三角函数相对关系。**
1.**为什么 Transformer 很难学到 Sinusoidal 的相对位置关系**？
  1. **频谱偏差（Spectral Bias）**  
     正如在时序任务中的观察，神经网络（包括 MLP 和注意力机制中的权重矩阵）在梯度下降优化时，存在强烈的“频谱偏差”：它们倾向于优先学习低频、平滑的函数，而极难精确拟合高频的 sin/cos 波动 [[40]]。要让注意力权重矩阵 $W$ 去精确解码出 $PE_{pos+k} = M_k \cdot PE_{pos}$ 中的变换矩阵 $M_k$，需要网络跨越复杂的优化景观，这在实际训练中往往无法完美收敛。
  2. **捷径学习（Shortcut Learning）**  
     Transformer 的自注意力机制非常强大。当面对复杂的正弦相对位置信号时，模型往往会“走捷径”：它更倾向于依赖 Token 的**内容语义（Content-based）** 或学习到的**绝对位置特征**来进行匹配，而不是费力去解码底层的三角函数相对规律。
  3. **长度外推（Extrapolation）失败的实证反证**  
     如果模型真的学到了 Sinusoidal PE 完美的相对位置数学规律，它应该能无缝泛化到比训练序列更长的长度（因为三角函数是无限延伸的）。但实证表明，原始 Sinusoidal PE 的 Transformer 在长度外推时性能会断崖式下跌。这反证了模型只是“死记硬背”了训练长度内的绝对位置模式，而没有掌握相对位置的解析规律。
2. **关于网络能否学到三角函数表示的相对位置关系的论文**
  + [RoFormer: Enhanced Transformer with Rotary Position Embedding (Su et al., 2021)](https://arxiv.org/abs/2104.09864)
    + 传统方法（包括 Sinusoidal PE）是将位置信息“加”到上下文表示中（"add the position information to the context representation"），这导致相对位置依赖无法在自注意力公式中显式体现 
    + RoPE 的动机正是为了解决这个问题。它通过旋转矩阵，使得 Query 和 Key 的内积结果天然且显式地只依赖于它们的相对距离（"incorporates the explicit relative position dependency in self-attention formulation"）。
    + 这反证了：如果不用 RoPE 这种显式方法，模型就必须依靠注意力权重矩阵去“隐式”解码 Sinusoidal 的三角函数线性变换关系，这在优化上是低效且不稳定的。
  + [On Position Embeddings in BERT (Wang et al., ICLR 2021)](https://scispace.com/pdf/on-position-embeddings-in-bert-3awyynhs9z.pdf)
    + 还有个ICLR演讲的ppt: [On Position Embeddings in BERT](https://iclr.cc/media/Slides/iclr/2021/virtual(06-16-00)-06-16-00UTC-3249-on_position_emb.pdf)
    + 该论文明确提出了三个用于 Probing 位置编码的属性：单调性（Monotonicity）、平移不变性（Translation Invariance）和对称性（Symmetry）
    + 论文通过“相同词探测（Identical Word Probing）”等实证方法发现，即使模型使用了带有正弦参数化的位置编码（learnable sinusoidal APEs/RPEs），其在实际注意力矩阵中展现出的衰减模式，也往往偏离完美的理论平移不变性, 模型在实际训练中，往往会“走捷径”，更依赖于 Token 的绝对位置索引或语义内容，而不是去严格遵守底层的三角函数相对规律。
    + 知乎博客：[Bert 中的position embedding](https://zhuanlan.zhihu.com/p/358609522)
  + [On the Spectral Bias of Neural Networks (Rahaman et al., ICML 2019)](https://arxiv.org/abs/1806.08734)
    + 论文严格证明了多层感知机（MLP）在梯度下降优化时存在“频谱偏差（Spectral Bias）”，即网络会优先拟合目标函数的低频分量，而极难精确拟合高频的波动（如 sin/cos 的高频部分）。这从优化动力学的底层数学原理上，完美解释了在时序建模（天气预报）中观察到的现象，并且这一原理同样适用于 Transformer 中试图解码 Sinusoidal PE 线性变换关系的注意力权重矩阵。
  + [Absolute Position Embedding Learns Sinusoid-like Waves for Attention Based on Relative Position](https://aclanthology.org/2023.emnlp-main.2.pdf)
    + 研究发现，当使用完全可学习的绝对位置编码（Learnable Absolute PE） 训练 Transformer 时，模型在训练过程中会自发地学习并收敛到类似正弦波（Sinusoid-like waves）的表示。
    + 这恰恰说明，固定的 Sinusoidal PE 并不是模型理解位置关系的“唯一真理”或“最优解”。模型如果认为某种正弦模式有用，它完全可以通过可学习参数自己拟合出来；而固定死 Sinusoidal PE 反而可能因为频谱偏差和优化捷径，导致模型无法充分利用其理论上的相对位置性质。


**总结：**
1. **理论性质≠优化可行性**：
   1. Vaswani (2017) 证明了 Sinusoidal PE 具备表示相对位置的数学潜力，但 Rahaman (2019) 和 Wang (2021) 的实证表明，神经网络很难在优化过程中真正利用这种复杂的隐式关系。
   2. **Sinusoidal PE** 是一种“理论上优美，但优化上反直觉”的设计。它把相对位置的数学性质交给了神经网络去“隐式学习”，而神经网络偏偏不擅长学这个。
2. **现代 LLM 的终极选择**：
   1. 包括 LLaMA、Qwen、Baichuan 在内的所有现代主流大模型，都彻底抛弃了原始的 Sinusoidal PE，转而全面采用 RoPE (Rotary Position Embedding)。RoPE 的伟大之处在于，它利用了三角恒等式，但不让神经网络去拟合三角函数，而是通过确定性的几何旋转，将相对位置关系“硬编码”进注意力分数的计算中，对优化器完全透明。
   2. **RoPE** 则是一种“工程与数学结合”的设计。它利用了 sin/cos 的三角恒等式，但**不让神经网络去拟合 sin/cos**，而是直接在计算注意力分数前，对 Q 和 K 向量进行确定性的几何旋转。这样，相对位置关系在数学上被严格保证，且对优化器完全透明，极大地提升了模型的训练稳定性和长度外推能力。


## X.2 为什么是两两一组进行旋转，而不是整个向量一起旋转

**prompt**:
```bash
为什么在ROPE和Sinusoidal Positional Embedding中，都是两两一组进行旋转的呢

是因为 维旋转矩阵是正交矩阵，具有保持向量长度不变的特性。 吗

可以详细说明一下吗？我不理解为什么要这样

----

二维旋转群 SO(2) 是交换群（核心原因）

说人话，通俗点解释，我只学过高等数学，概率论与数理统计，线性代数，离散数学，没学过什么高等代数啥的
```

**必须“两两一组（二维）”的数学本质，在于一维标量位置到向量空间映射的天然载体（复数）、二维旋转的交换性（阿贝尔群），以及多尺度频率的分解需求。**

[Transformers 中，词向量的排列本身就包含了位置信息，为什么还需要位置编码？ - 巧睿奇AI的回答 - 知乎](https://www.zhihu.com/question/647150549/answer/3520531981)

### X.2.1 从 Sinusoidal Positional Embedding (SPE) 看“两两一组”的起源

在 Transformer 原始论文中，位置编码公式为：
$$ PE_{(pos, 2i)} = \sin(pos / 10000^{2i/d}) $$
$$ PE_{(pos, 2i+1)} = \cos(pos / 10000^{2i/d}) $$

为什么是 $\sin$ 和 $\cos$ 成对出现？
1. 一维标量位置的最自然映射：复平面
  位置 $pos$ 是一个一维实数标量。
      + 在数学中，将一维实数标量映射到向量空间，最自然、最优雅的载体是**复数域**（即二维实向量空间）。
      + 根据欧拉公式 $e^{i\theta} = \cos\theta + i\sin\theta$，一维的位置 $pos$ 被映射为复平面上的一个相位角 $\theta = pos / 10000^{2i/d}$。$i$是虚数单位。 可以看下百度百科: [欧拉公式](https://baike.baidu.com/item/%E6%AC%A7%E6%8B%89%E5%85%AC%E5%BC%8F/92066)
      + 复数的实部和虚部，正好对应了 $\cos$ 和 $\sin$。
      + 如果是三维一组，就需要引入四元数，但四元数过于复杂且对于一维标量来说属于“杀鸡用牛刀”。
1. 线性平移不变性（相对位置的线性表达）
  SPE 被设计出来的一个重要初衷是：**对于任意固定的偏移量 $k$，$PE_{pos+k}$ 可以表示为 $PE_{pos}$ 的线性函数。**, 利用三角函数的和差化积公式：
    $$ \sin(\alpha + \beta) = \sin\alpha \cos\beta + \cos\alpha \sin\beta $$
    $$ \cos(\alpha + \beta) = \cos\alpha \cos\beta - \sin\alpha \sin\beta $$
    如果我们把 $\sin$ 和 $\cos$ 看作一个二维向量，那么加上偏移量 $k$（即角度增加 $\beta$），等价于左乘一个 $2 \times 2$ 的旋转矩阵（顺时针旋转矩阵）：
    $$ \begin{bmatrix} PE_{(pos+k, 2i)} \\ PE_{(pos+k, 2i+1)} \end{bmatrix} = \begin{bmatrix} \cos\beta & \sin\beta \\ -\sin\beta & \cos\beta \end{bmatrix} \begin{bmatrix} PE_{(pos, 2i)} \\ PE_{(pos, 2i+1)} \end{bmatrix} $$
    这个性质使得模型可以通过简单的线性变换来学习相对位置关系。

    这里的$\beta$其实就是$\frac{r}{10000^{2i/d}}$, $r$表示相对位置结果,即$p_{k+r}$和$p_{k}$中间隔了多少个位置

    同时和上面说的  复平面上的一个相位角 $\theta = pos / 10000^{2i/d}$ 一致~


---

### X.2.2 为什么必须是“二维一组”

这里以`RoPE`为例，其实`Sinusoidal Positional Embedding`分析也是两两一组的~

RoPE (Rotary Position Embedding) 的核心诉求是：
+ 让 Query 和 Key 的内积**只依赖于它们的相对位置**。
+ 即： $\langle f(q, m), f(k, m+n) \rangle = g(q, k, n)$
+ 这里的$g$函数就是只和相对位置$n$有关~

---

1. 二维旋转群 SO(2) 是交换群（核心原因）
   + 在二维实向量空间中，旋转操作等价于复数乘法。
   + 假设二维向量 $(x_1, x_2)$ 对应复数 $z = x_1 + i x_2$。将其旋转角度 $\theta$，等价于乘以 $e^{i\theta}$：
    $$ z' = z \cdot e^{i\theta} $$
   + 复数乘法是**满足交换律**的。这意味着，如果 $q$ 在位置 $m$，$k$ 在位置 $m+n$，它们分别旋转了 $m\theta$ 和 $(m+n)\theta$。
   + 当计算内积时（内积在复数域对应实部）：
    $$ \text{Re}( (z_q e^{im\theta})^* (z_k e^{i(m+n)\theta}) ) = \text{Re}( z_q^* z_k e^{in\theta} ) $$
   + **绝对位置 $m$ 被完美消去了，只剩下相对位置 $n$！** 这完全得益于二维旋转（复数乘法）的角度相加特性。
   + **如果是三维一组会怎样？**
     + 三维旋转群 SO(3) **不是交换群**（即绕 X 轴转再绕 Y 轴，和绕 Y 轴转再绕 X 轴，结果不同）。如果使用三维或更高维的旋转，旋转的顺序会影响最终结果，角度无法简单相加，也就无法通过简单的“角度相减”来提取相对位置 $n$。

2. 多尺度频率分解的需求
   + 如果 RoPE 只在单个二维平面内旋转，那么它只能捕捉一种“波长”的相对位置信息（类似于只有一个频率的正弦波）。
   + 为了同时捕捉**短距离的局部依赖**和**长距离的全局依赖**，RoPE 借鉴了 SPE 的多尺度思想：
   + 将 $d$ 维空间拆分为 $d/2$ 个二维子空间，并给每个子空间分配不同的旋转频率（波长）：
      $$ \theta_i = 1 / 10000^{2i/d} $$
     - 低维度的二维子空间：频率高（波长短），旋转快，对相邻位置的差异敏感（捕捉局部信息）。
     - 高维度的二维子空间：频率低（波长长），旋转慢，对远距离位置的差异敏感（捕捉全局信息）。
     - 这种“分而治之”的策略，只有在二维子空间下才能最简洁地实现。
3. 正交矩阵的作用： **“旋转矩阵是正交矩阵，具有保持向量长度不变的特性”**，它是**必要条件（约束），而非“两两一组”的原因**
   1. **保持模长不变**：Attention 的计算本质上是 Softmax 后的加权求和。如果位置编码改变了向量的模长（例如直接加上一个位置向量），会导致不同位置的 Attention 分数分布发生不可控的缩放。正交旋转严格保证了 $\| R q \| = \| q \|$，使得位置注入不会破坏原始词向量的能量分布。
   2. **保持内积结构**：正交变换保持向量间的夹角不变。RoPE 通过正交旋转，在注入相对位置信息的同时，最大程度保留了原始语义空间的几何结构。
   3. $AA^T=I$, 则$A$就是正交矩阵， 详见： [X.2.3 正交矩阵](#x23-正交矩阵)

**总结来说：**
- **为什么是正交矩阵？** 为了保持向量长度和内积结构不变
- **为什么是两两一组（二维）？** 因为一维标量位置映射到向量空间的最自然载体是复数（二维）；且二维旋转群是交换群，满足角度相加，从而完美实现“内积仅依赖相对位置”的数学推导；同时，拆分为多个二维子空间可以优雅地引入多尺度频率。如果是三维及以上，旋转不可交换，数学性质将变得极其复杂且无法直接相减得到相对位置。

----

“交换群”，翻译成大白话就是：**操作满足“乘法交换律”**。也就是先做操作 A 再做操作 B，和先做 B 再做 A，结果是一样的（$A \times B = B \times A$）。

**什么是“交换”，什么是“不交换”**
1. 二维旋转（在桌面上转纸）：满足交换律
   + 想象你在桌面上放了一张纸。
   + 动作 A：顺时针转 30 度。
   + 动作 B：顺时针转 60 度。
   + 你先 A 后 B（转了 90 度），和先 B 后 A（也是转了 90 度），纸的最终朝向**完全一样**。
   + **结论：二维平面内的旋转，顺序无所谓，满足交换律。**
2. 三维旋转（在空中转手机）：不满足交换律
   + 想象你手里拿着一部手机。
   + 动作 A：绕着横轴（X轴）向上翻转 90 度。
   + 动作 B：绕着竖轴（Y轴）向左翻转 90 度。
   + **顺序 1（先 A 后 B）**：手机先屏幕朝上变成竖立，然后再向左转，最后手机屏幕是**朝向左侧**的。
   + **顺序 2（先 B 后 A）**：手机先向左转（屏幕还是朝上），然后再向上翻转，最后手机屏幕是**朝向正前方**的。
   + **结论：三维空间里绕不同轴的旋转，顺序不同结果完全不同，不满足交换律！**

---

**“交换律”是怎么起作用的**
+ RoPE 的目标：**在计算 Query 和 Key 的内积（Attention 分数）时，把“绝对位置”消掉，只留下“相对位置”。**
+ 假设 Query 向量 $q$ 在位置 $m$，Key 向量 $k$ 在位置 $m+n$（$n$ 是相对位置）。
  + 它们分别被旋转矩阵 $R_m$ 和 $R_{m+n}$ 旋转。要计算内积：
  $$ \text{Score} = (R_m q)^T (R_{m+n} k) $$
  + 利用矩阵转置的性质 $(AB)^T = B^T A^T$，上式变成：
  $$ \text{Score} = q^T R_m^T R_{m+n} k $$
+ $R_m^T R_{m+n}$ 怎么化简？
+ 情况 A：如果是“两两一组”的二维旋转（满足交换律）
  + 在二维里，旋转矩阵其实就是角度相加。$R_{m+n}$ 就等于 $R_m$ 乘上相对旋转 $R_n$。
  + 二维旋转满足**交换律**，所以 $R_{m+n} = R_m R_n = R_n R_m$。
  + 代入上面的公式：
  $$ \text{Score} = q^T R_m^T (R_m R_n) k $$
  $$ \text{Score} = q^T (R_m^T R_m) R_n k $$
  + **“正交矩阵”** 吗？正交矩阵的性质就是 $R^T R = I$（单位矩阵）。所以：
  $$ \text{Score} = q^T I R_n k = q^T R_n k $$
  + **绝对位置 $m$ 被完美消掉了！公式里只剩下相对位置 $n$**
+ 情况 B：如果是强行搞个“三维一组”（不满足交换律）
  + 在三维里，因为旋转**不满足交换律**，$R_{m+n}$ 不能简单地拆成 $R_m R_n$（或者说拆了也没法跟前面的 $R_m^T$ 结合）。
  + $R_m^T$ 和 $R_{m+n}$ 夹在中间，就像两个咬合错误的齿轮，**根本化简不掉**。
  + 最后算出来的 Score 里，会残留着绝对位置 $m$ 的项。
  + **结果：绝对位置没消掉**

---

1. **为什么要消去绝对位置？** 因为 Attention 机制天生适合处理“相对关系”，如果带着绝对位置，模型就很难泛化到没见过的长文本。
2. **怎么消去绝对位置？** 在矩阵乘法里，必须让代表绝对位置的矩阵 $R_m^T$ 和 $R_m$ 挨在一起，变成单位矩阵 $I$ 抵消掉。
3. **怎么才能挨在一起？** 必须要求旋转操作满足**乘法交换律**（先转绝对位置，再转相对位置 = 先转相对位置，再转绝对位置）。
4. **什么旋转满足交换律？** 只有**二维平面内的旋转**（就像在桌面上转纸）。三维及以上的旋转（就像在空中转手机）都不满足。

所以，为了在数学上完美实现“内积只看相对位置”，就**必须**把高维向量切成一个个独立的二维平面，在二维平面里做旋转。

这就是为什么它只能“两两一组”的根本原因。


### X.2.3 正交矩阵

1. 定义式：计算 $Q^TQ$ 或 $QQ^T$，若等于单位矩阵 $I$ 即为正交矩阵 。
2. 向量组检验：列（行）向量两两正交且长度均为 1，即构成标准正交基 。
3. 逆矩阵关系：若 $Q^T = Q^{-1}$，则 $Q$ 为正交矩阵 。

📌 正交矩阵有哪些关键性质：
1. 行列式取值：行列式只能为 $+1$ 或 $-1$，
$|\det(Q)| = 1$ 。
1. 运算封闭性：正交矩阵的乘积、逆矩阵仍为正交矩阵，所有 $n$ 阶正交矩阵构成正交群 $O(n)$ 。
2. 几何意义：作为线性变换，正交矩阵保向量长度和内积，对应旋转、反射等刚体变换 。

⚖️ 正交矩阵与正定矩阵有什么区别
1. 定义不同：正交矩阵满足 $Q^TQ=I$，正定矩阵满足 $A=A^T$ 且对任意非零向量 $x$ 有 $x^TAx>0$ 。
2. 特征值不同：正交矩阵特征值模长为 1，正定矩阵特征值均为正实数。
3. 应用场景不同：正交矩阵用于描述旋转等保距变换，正定矩阵常用于能量度量、协方差矩阵等 。

### X.2.4 二维中旋转矩阵就是角度相加
prompt:
```bash
详细解释：

在二维里，旋转矩阵其实就是角度相加。$R_{m+n}$ 就等于 $R_m$ 乘上相对旋转 $R_n$

这句话的意思，给我具体的例子和计算公式
```

这句话的本质是：**在二维平面里，两个旋转矩阵相乘，其数学结果等价于把它们的“旋转角度”直接相加。**

一个二维向量 $(x, y)$ 逆时针旋转角度 $\alpha$，对应的旋转矩阵 $R(\alpha)$ 是：
$$ R(\alpha) = \begin{bmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{bmatrix} $$

在 RoPE 的设定中：
*   假设基础旋转角是 $\theta$。
*   位置 $m$ 对应的旋转角是 $m\theta$。它的矩阵是 $R_m = R(m\theta)$。
*   相对位置 $n$ 对应的旋转角是 $n\theta$。它的矩阵是 $R_n = R(n\theta)$。
*   位置 $m+n$ 对应的旋转角是 $(m+n)\theta$。它的矩阵是 $R_{m+n} = R((m+n)\theta)$。

要证明的等式是：**$R(m\theta) \times R(n\theta) = R((m+n)\theta)$**

把 $R(m\theta)$ 和 $R(n\theta)$ 写开，进行**矩阵乘法**。

$$ R(m\theta) \times R(n\theta) = \begin{bmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{bmatrix} \begin{bmatrix} \cos(n\theta) & -\sin(n\theta) \\ \sin(n\theta) & \cos(n\theta) \end{bmatrix} $$

根据矩阵乘法“行乘列”的规则，我们计算新矩阵的四个元素：

**1. 左上角元素（第一行 $\times$ 第一列）：**
$$ \cos(m\theta)\cos(n\theta) - \sin(m\theta)\sin(n\theta) $$
> **高数知识唤醒**：这正是余弦的**和角公式** $\cos(A+B) = \cos A \cos B - \sin A \sin B$！
> 所以，左上角化简为：**$\cos(m\theta + n\theta) = \cos((m+n)\theta)$**

**2. 右上角元素（第一行 $\times$ 第二列）：**
$$ -\cos(m\theta)\sin(n\theta) - \sin(m\theta)\cos(n\theta) $$
提取一个负号：$- [ \sin(m\theta)\cos(n\theta) + \cos(m\theta)\sin(n\theta) ]$
> **高数知识唤醒**：括号里是正弦的**和角公式** $\sin(A+B) = \sin A \cos B + \cos A \sin B$！
> 所以，右上角化简为：**$-\sin((m+n)\theta)$**

**3. 左下角元素（第二行 $\times$ 第一列）：**
$$ \sin(m\theta)\cos(n\theta) + \cos(m\theta)\sin(n\theta) $$
> 同理，利用正弦和角公式，化简为：**$\sin((m+n)\theta)$**

**4. 右下角元素（第二行 $\times$ 第二列）：**
$$ -\sin(m\theta)\sin(n\theta) + \cos(m\theta)\cos(n\theta) $$
> 调整一下顺序，利用余弦和角公式，化简为：**$\cos((m+n)\theta)$**

**拼起来看最终结果：**
$$ R(m\theta) \times R(n\theta) = \begin{bmatrix} \cos((m+n)\theta) & -\sin((m+n)\theta) \\ \sin((m+n)\theta) & \cos((m+n)\theta) \end{bmatrix} = R((m+n)\theta)$$

即： $R(m\theta) \times R(n\theta) = R((m+n)\theta)$

**证明完毕：矩阵相乘，真的就等于角度相加。**

---

从代入具体的角度算一遍。假设基础角度 $\theta = 30^\circ$。设定绝对位置 $m = 1$，相对位置 $n = 2$。那么：
*   $m$ 的角度 = $30^\circ$
*   $n$ 的角度 = $60^\circ$
*   $m+n$ 的角度 = $90^\circ$

**1. 写出这三个角度的旋转矩阵：**
*   $R(30^\circ) = \begin{bmatrix} \frac{\sqrt{3}}{2} & -\frac{1}{2} \\ \frac{1}{2} & \frac{\sqrt{3}}{2} \end{bmatrix}$
*   $R(60^\circ) = \begin{bmatrix} \frac{1}{2} & -\frac{\sqrt{3}}{2} \\ \frac{\sqrt{3}}{2} & \frac{1}{2} \end{bmatrix}$
*   $R(90^\circ) = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}$  *(因为 $\cos 90^\circ=0, \sin 90^\circ=1$)*

**2. 实际做一下矩阵乘法 $R(30^\circ) \times R(60^\circ)$：**

*   **左上角**：$(\frac{\sqrt{3}}{2} \times \frac{1}{2}) + (-\frac{1}{2} \times \frac{\sqrt{3}}{2}) = \frac{\sqrt{3}}{4} - \frac{\sqrt{3}}{4} = \mathbf{0}$
*   **右上角**：$(\frac{\sqrt{3}}{2} \times -\frac{\sqrt{3}}{2}) + (-\frac{1}{2} \times \frac{1}{2}) = -\frac{3}{4} - \frac{1}{4} = \mathbf{-1}$
*   **左下角**：$(\frac{1}{2} \times \frac{1}{2}) + (\frac{\sqrt{3}}{2} \times \frac{\sqrt{3}}{2}) = \frac{1}{4} + \frac{3}{4} = \mathbf{1}$
*   **右下角**：$(\frac{1}{2} \times -\frac{\sqrt{3}}{2}) + (\frac{\sqrt{3}}{2} \times \frac{1}{2}) = -\frac{\sqrt{3}}{4} + \frac{\sqrt{3}}{4} = \mathbf{0}$

**3. 对比结果：**
算出来的矩阵是 $\begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}$。
这**完全等于** $R(90^\circ)$！

---

总结：
+ 在二维旋转中，**“先旋转 $m\theta$ 角度，再旋转 $n\theta$ 角度”的矩阵乘法操作，在数学上完全等价于“直接旋转 $(m+n)\theta$ 角度”。**

**回到 RoPE 为什么能消去绝对位置 $m$：**
当计算 Attention 时，我们需要计算 $q^T R_m^T R_{m+n} k$。
因为 $R_{m+n} = R_m R_n$ （角度相加），所以式子变成：
$$ q^T R_m^T (R_m R_n) k $$
$$ = q^T (R_m^T R_m) R_n k $$
因为旋转矩阵是正交矩阵，$R_m^T R_m = I$（单位矩阵），所以 $R_m$ 被**完美抵消**了！
最后只剩下：
$$ = q^T R_n k $$
**绝对位置 $m$ 没了，只剩下相对位置 $n$！** 

这就是 RoPE 能够在数学上如此优雅地提取相对位置信息的底层逻辑。


### X.2.5 旋转矩阵的转置还是个旋转矩阵

**旋转矩阵的转置，本质上依然是一个旋转矩阵**

角度为 $\theta$ 的二维旋转矩阵 $R(\theta)$， 逆时针旋转$\theta$度：
$$ R(\theta) = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix} $$

对它求**转置**（行列互换），得到 $R(\theta)^T$：
$$ R(\theta)^T = \begin{bmatrix} \cos\theta & \sin\theta \\ -\sin\theta & \cos\theta \end{bmatrix} $$

写出角度为 **$-\theta$** （也就是反向旋转/顺时针旋转$\theta$度）的矩阵 $R(-\theta)$。

根据高数里的诱导公式：$\cos(-\theta) = \cos\theta$，$\sin(-\theta) = -\sin\theta$。
代入旋转矩阵的通用公式：
$$ R(-\theta) = \begin{bmatrix} \cos(-\theta) & -\sin(-\theta) \\ \sin(-\theta) & \cos(-\theta) \end{bmatrix} = \begin{bmatrix} \cos\theta & \sin\theta \\ -\sin\theta & \cos\theta \end{bmatrix} $$

$$ R(\theta)^T = R(-\theta) $$

**结论：旋转矩阵的转置，完全等价于“旋转角度取负”的旋转矩阵！**
+ 逆时针旋转的旋转矩阵的转置  等于 顺时针旋转的旋转矩阵

---

这个代数结果在几何上非常直观：
*   $R(\theta)$：把向量**逆时针**旋转 $\theta$ 度。
*   $R(\theta)^T$：也就是 $R(-\theta)$，把向量**顺时针**旋转 $\theta$ 度（或者说逆时针旋转 $-\theta$ 度）。

这也完美解释了为什么正交矩阵满足 $R^T R = I$（单位矩阵）：
+ **先逆时针转 $\theta$ 度 ($R$)，再顺时针转 $\theta$ 度 ($R^T$)，向量不就回到原点了吗？** 
+ 所以相当于没转，就是单位矩阵 $I$。

在二维平面里，**不管你的旋转角度是正数还是负数，所有的二维旋转矩阵之间，都满足乘法交换律**。
所以：
$$ R_n^T \times R_m = R(-n\theta) \times R(m\theta) $$
根据角度相加原则：
$$ = R(-n\theta + m\theta) = R((m-n)\theta) $$

反过来交换一下顺序：
$$ R_m \times R_n^T = R(m\theta) \times R(-n\theta) $$
$$ = R(m\theta - n\theta) = R((m-n)\theta) $$

所以 $R_n^T$ 和 $R_m$ 当然可以随便交换位置。

---

**总结**

在 RoPE 的推导中：
1.  **$R$ 是旋转矩阵**（往前走）。
2.  **$R^T$ 也是旋转矩阵**（往后退，角度取负）。
3.  因为**所有的二维旋转矩阵（不管往前走还是往后退）都满足交换律**，所以我们在推导时，可以把 $R$ 和 $R^T$ 像积木一样随意挪动位置，直到把 $R^T$ 和 $R$ 凑到一起抵消掉（变成单位矩阵 $I$）。
4.  


## X.3 个人对RoPE存在的一些疑问

### 问题 1：通过“角度（旋转）”描述相对位置，相比于 ALiBi 的“线性偏差”，是不是太间接了？

**你的直觉很准：从“操作表象”上看，RoPE 确实比 ALiBi 绕了个大弯。**
*   **ALiBi 是“直球”**：算完内积后，距离多远，就直接扣多少分。简单粗暴，所见即所得。
*   **RoPE 是“太极”**：它不直接改分数，而是去改变 $q$ 和 $k$ 向量的**方向（角度）**。算分数时，还是老老实实算内积，只是两个向量因为被旋转了，夹角变了，内积自然就变了。

**但是，从“模型学习能力”的深层视角来看，RoPE 的“间接”恰恰是它战胜 ALiBi 的关键！**

1.  **ALiBi 的“直接”是一种“死规则”（强归纳偏置）：**
    ALiBi 强行规定了“距离越远，Attention 必须越弱”。这在处理局部语法时很好，但在处理**长距离依赖**时就是灾难。比如在“大海捞针”任务中，关键信息在文章开头，当前词在结尾，它们距离极远，但 ALiBi 会强行给它们打极低的分数，模型想关注都关注不到。
2.  **RoPE 的“间接”是一种“软约束”（保留学习自由度）：**
    RoPE 只是改变了向量的几何空间，它**并没有锁死** Attention 的分数。
    如果模型在训练中发现，某个远距离的词对当前预测极其重要，它完全可以通过调整 $W_q$ 和 $W_k$ 的权重，去“迎合”那个特定的旋转角度，从而把 Attention 分数提上来。RoPE 提供了位置的**线索**，但把**最终决定权**交给了模型自己。

**总结：** 
+ ALiBi 像是一个严苛的教导主任，直接规定“不准看远处”；
+ RoPE 像是给每个人发了一副特制的眼镜（旋转角度），远处看起来有点模糊，但如果远处真的有老虎，你依然可以努力看清。**“间接”保留了模型的上限。**

---

### 问题 2：模型拿到的直接是旋转后的 k 和 v，Wq 和 Wk 会不会偷偷学成一个“反向旋转矩阵”，把位置信息抵消掉？

在学术界，这被称为 **“位置盲（Position Blindness）”** 问题。

**理论上，如果 $W_k$ 和 $W_q$ 是任意矩阵，它们确实“想”这么干；但在实际的 Transformer 架构中，它们“做不到”。**

原因有以下三个致命的物理/数学限制：

1. 最核心的原因：全连接层的“跨维度混合” vs RoPE 的“二维独立旋转”，这是 RoPE 设计中最精妙的防御机制。
   - $W_k$ 和 $W_q$ 是**全连接矩阵（Dense Layer）**。它们的作用是把输入的所有维度**混合**起来。
   - 但是，RoPE 是**两两一组（在独立的二维子空间内）** 进行旋转的。
   - 假设 $W_k$ 想要抵消第 1 个二维平面（维度 0 和 1）的旋转，它必须只从维度 0 和 1 提取信息。但 $W_k$ 的每一行都会把维度 0,1,2,3... 所有维度的信息**搅拌**在一起。
   - **通俗比喻：** 就像你把红、蓝、绿三种颜料，分别在不同方向上旋转了角度，然后倒进一个大池子里用棍子疯狂搅拌（$W_k$ 的作用）。搅拌之后，你根本无法再单独把红颜料“反转”回它原来的旋转角度，因为它已经和蓝绿颜料混在一起了。
   - 因为这种**跨维度的混合**，$W_k$ 在数学上极难（几乎不可能）完美地“解开”RoPE 注入的旋转。
2. 全局权重无法同时抵消所有位置
   - $W_k$ 是一个**全局共享**的矩阵，它对序列中**所有**位置 $n$ 都要起作用。
   - 假设 $W_k$ 真的学成了一个魔法矩阵，刚好把位置 $n=5$ 的旋转 $R_5$ 抵消了（即 $W_k R_5 \approx I$）。
   - 那么对于位置 $m=10$ 的词，$W_k$ 作用后变成了 $W_k R_{10} \approx R_5$。
   - **结果：** 它确实抵消了位置 5 的绝对旋转，但它**把位置 10 变成了带有 $R_5$ 旋转的状态**！它永远无法同时完美抵消所有位置的旋转，最终 $q$ 和 $k$ 之间依然会残留着相对旋转角度 $R_{m-n}$。 
3. 任务倒逼（Loss 的惩罚）
   - 退一万步讲，假设模型在训练初期，真的“偷懒”把位置信息抵消了大部分，变成了“位置盲”。
   - 当它做语言建模（预测下一个词）时，遇到简单的句子没问题。但一旦遇到**必须依赖位置信息**的任务（比如：代码里的缩进、长文本里的指代消解、或者“把第一个词和最后一个词相加”），它就会算错，**Loss 就会疯狂飙升**。
   - 在反向传播时，巨大的梯度会“逼迫” $W_q$ 和 $W_k$ 放弃抵消，转而**利用** RoPE 留下的相对角度差异来降低 Loss。

**总结**
这两个问题，其实正好对应了位置编码设计的两个核心矛盾：
1.  **直接 vs 灵活：** ALiBi 选择了直接，牺牲了长文本的灵活性；RoPE 选择了间接（旋转），换来了模型学习的自由度。
2.  **注入 vs 抵消：** 位置编码注入后，模型会不会把它洗掉？RoPE 通过 **“二维独立旋转 + 全连接层跨维度混合”** 的巧妙设计，让模型“洗不掉”位置信息，只能乖乖学习相对位置关系。


### 问题3：想通过loss倒逼模型学习位置是否需要额外的位置数据集

术语科普：
+ `Positional Reasoning (位置推理)`: 当研究者想要测试或微调模型对“谁在谁前面”、“相对距离是多少”的理解时，统一使用这个词。
+ `Order-aware"（顺序感知）`或 `Sequence-aware`: 当任务强依赖于元素的先后顺序（例如你的“分离纯化实验步骤”先后），学术界通常使用 "Order-aware"（顺序感知）或 "Sequence-aware"。
+ `Mitigating Positional Bias via Data` (通过数据缓解位置偏差): 是长文本（Long-Context）领域最主流的说法。
  + 因为模型默认有“首因效应”和“近因效应”（只关注开头和结尾，即 Lost in the Middle），研究者通过构造特定数据来“倒逼”模型关注中间位置的相对关系。
  + 来自论文: [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)
    + [lost in the middle论文笔记](https://zhuanlan.zhihu.com/p/718405040)
---

相关论文：
+ [Data Foundations of Long-Context Language Models: A Survey](https://aclanthology.org/2026.tacl-1.81/)
  + 研究表明，位置感知和显式结构化的数据可以有效缓解“迷失在中间”等注意力偏差。
  + 论文明确提出了 "Position-Aware Data Design"（位置感知数据设计）策略。它指出，仅仅依靠模型自身的 RoPE 架构是不够的，必须通过在训练数据中刻意构造“强制模型在整个序列上均匀分配注意力”的任务，才能打破模型默认只关注开头和结尾的“位置偏见”。
  + 架构（RoPE）提供了可能性，但数据分布决定了上限。它建议在设计长文本训练数据时，刻意将关键信息（如你的“分离纯化实验步骤”）随机放置在文本的开头、中间和结尾，并强制模型进行问答，以此“倒逼”模型真正学会利用相对位置编码，而不是偷懒依赖语义共现。
+ [Counting-Stars: A Multi-evidence, Position-aware, and Scalable Benchmark for Evaluating Long-Context Large Language Models](https://arxiv.org/abs/2403.11802)
  + [“大海捞针”out！“数星星”成测长文本能力更精准方法，来自鹅厂](https://zhuanlan.zhihu.com/p/690327216)
  + 专门构建了一个包含“位置感知”（Position-aware）属性的数据集。它不仅仅测试模型能否找到信息，还刻意追踪信息在文本中的“相对位置”，并以此作为评估和微调的核心指标。

## X.4 Rm q Rn k = q Rn-m k 为什么不用后者来计算RoPE的attn_weight

**在数学上，方法1和方法2是 100% 等价的。**  

$(R_m q)^T (R_n k) = q^T R_{n-m} k$

但是在工程实操中，**绝对不可能使用方法2，只能使用方法1**。这纯粹是一个**极致的工程优化问题**。

如果强行使用方法2，大模型的训练和推理速度会慢到让人无法接受，甚至直接撑爆显存。

---

**原因一：方法2破坏了“矩阵乘法（GEMM）”，吃不到 GPU 的算力红利**

这是最致命的原因。深度学习之所以快，全靠 GPU 里的 Tensor Core 疯狂执行**标准矩阵乘法（GEMM）**。
+ **方法1：打包计算，完美契合 GPU**
  + 在方法1中，$q$ 只和自己的位置 $m$ 有关，$k$ 只和自己的位置 $n$ 有关。
  + 可以把整个序列的 $Q$（大小 $L \times d$）和 $K$（大小 $L \times d$）分别**一次性**旋转完，得到 $Q_{rot}$ 和 $K_{rot}$。
  + 接下来计算 Attention 分数，就是极其标准的一步矩阵乘法：$S = Q_{rot} \times K_{rot}^T$。
  + **GPU 最喜欢这种规整的矩阵乘法，算力利用率直接拉满。**
+ **方法2：逐个单挑，GPU 直接罢工**
  + 在方法2中，需要计算相对位置 $m-n$。这意味着，对于序列中的**每一对** $(q_m, k_n)$，它们的相对位置都不一样，旋转矩阵 $R_{m-n}$ 也都不一样。
  + **无法**把 $Q$ 和 $K$ 提前旋转好，也**无法**写出一个统一的矩阵乘法公式。只能写一个极其低效的 `for` 循环：
    ```python
    # 方法2的伪代码（灾难级低效）
    for m in range(L):
        for n in range(L):
            # 每一对都要单独算一次相对旋转矩阵，再单独算一次内积
            score[m, n] = dot(q[m], rotate(k[n], m-n)) 
    ```
    这种操作把原本可以并行计算的 $L \times L$ 个内积，拆成了无法并行的碎片。GPU 的并行计算单元会大量闲置，**计算速度可能会慢几十倍甚至上百倍**。

---

**原因二：方法1的“旋转操作”本身可以优化到极致（甚至不需要矩阵乘法）**

方法1不是要对 $Q$ 和 $K$ 分别做旋转吗？构造 $L \times L$ 的旋转矩阵不是也很费显存吗？

**这就是 RoPE 设计最精妙的工程细节：它根本不需要构造真正的旋转矩阵！**

因为 RoPE 是“两两一组”在二维平面旋转的，在代码实操中，它被转化为了极其简单的**逐元素乘法和加法（Element-wise operations）**。

假设 $q$ 的某两个维度是 $(q_1, q_2)$，位置是 $m$，基础频率是 $\theta$：
实操代码根本不会去算 $\begin{bmatrix} \cos & -\sin \\ \sin & \cos \end{bmatrix}$ 然后做矩阵乘法，而是直接这样写：
```python
# 实操中的 RoPE 核心代码（极其轻量）
cos_m = cos(m * theta)
sin_m = sin(m * theta)

# 只需要两次乘法和一次加法！
q1_rot = q1 * cos_m - q2 * sin_m
q2_rot = q1 * sin_m + q2 * cos_m
```
这种操作在 GPU 上属于**访存密集型（Memory-bound）但计算极简**的操作，可以通过 CUDA 核心极其高效地并行处理，几乎不增加额外的计算负担。

而方法2因为要动态计算 $m-n$，连这种极简的优化都做不了。

---

**原因三：推理阶段的“KV Cache”机制，方法2会直接导致逻辑死锁**

大模型在生成文本时（自回归推理），是一个字一个字往外蹦的。为了不重复计算，我们会把之前算过的 Key 和 Value 存起来，这就是 **KV Cache**。
+ **方法1的完美适配**：
  + 在方法1中，$k_n$ 旋转后变成 $k_n^{rot}$，这个值**只和它自己的绝对位置 $n$ 有关，是固定不变的**。
  + 所以，可以直接把旋转后的 $k_n^{rot}$ 存进 KV Cache。
  + 当生成第 $m$ 个 token 时，只需要把新的 $q_m$ 旋转一次，然后直接和 Cache 里所有的 $k^{rot}$ 做矩阵乘法。**极其高效，没有冗余计算。**
+ **方法2的灾难**：
  + 在方法2中，Attention 分数依赖的是相对位置 $m-n$。
  + 如果 Cache 里存的是**没旋转**的 $k_n$，那么每次生成新的第 $m$ 个 token 时，你都要把 Cache 里所有的 $k_n$ 拿出来，重新乘以 $R_{m-n}$。随着序列变长，这个重复计算量会呈 $O(L^2)$ 爆炸。
  + 如果 Cache 里存的是**旋转后**的 $k_n$，那对不起，方法2在逻辑上就退化成了方法1（因为你存的已经是带有绝对位置信息的 $k$ 了）。

---

**总结：数学的优雅 vs 工程的妥协**
+ 深度学习框架设计的核心哲学：**数学上的等价，绝不等于工程上的可行。**
+ **方法2（直接旋转相对位置）**：在数学公式上极其优美，直接表达了“相对位置”的物理意义。但在工程上，它破坏了矩阵结构，无法使用 GPU 加速，无法复用 KV Cache。
+ **方法1（分别旋转绝对位置）**：在数学上绕了个弯（通过 $R_m^T R_n$ 抵消绝对位置），但在工程上，它把**位置注入（旋转）** 和**注意力计算（内积）** 完美解耦了。

## X.5 鉴别是否AI生成
+ 科普中国：[如何鉴别一句话是不是 AI 写的？有人给 AI 文字加了“水印”](https://mp.weixin.qq.com/s?__biz=MzA5NTk1MDMxMg==&mid=2653142968&idx=1&sn=8686cff872d0f2899b2b03eafa438a12&scene=27&chksm=048c70103a288c5c5049203ed098051c1a94bfb326c75e70405c8b785cff98c5c92a0e9d3185&scene=27)
+ 机器之心：[给ChatGPT打水印的人，是「统计学诺奖」得主苏炜杰](https://zhuanlan.zhihu.com/p/2090959080252821947)


## X.6 插值Interpolation vs 外推Extrapolation

<img src="img/20261223110051.png" width="40%">

图自： [Interpolation and Extrapolation: ACT® Science Review](https://www.albert.io/blog/interpolation-and-extrapolation-act-science-review/)
+ `Interpolation` vs `Extrapolation`
+ 上图:
  + 假设现有观测值是 蓝色圆点连成的曲线
  + 插值(`Interpolation`)，就是在已有的样本中间插入，即图中绿色的圆点
  + 外推(`Extrapolation`)，就是在观测值之外，预测新的趋势，即：图中红色虚线中红色的点
  
## X.7 傅里叶变换/频域/离散
感觉这个傅里叶变换可以作为 RoPE的进一步优化方向，把那个破旋转角度改成实数？映射一下？
参考：
+ [附录、DFT,DTFT,DFS,FT,FS-草稿](https://www.jianshu.com/p/d514dc331ca9?utm_campaign=maleskine&utm_content=note&utm_medium=seo_notes&utm_source=recommendation)
+ [一文读懂FS、FT、DTFT、DFT、FFT](https://zhuanlan.zhihu.com/p/632160038)
+ [【信号与系统|吴大正】5：离散信号的傅里叶变换](https://blog.csdn.net/kodoshinichi/article/details/120202860)

## X.8 Yarn的使用(Qwen3 vs Qwen4)
### X.8.1 Qwen3.8
2026年8月3日发布的: [Qwen/Qwen3.8-27B](https://modelscope.cn/models/Qwen/Qwen3.8-27B)
+ **Processing Ultra-Long Texts**: Qwen3.8-27B natively supports context lengths of up to 262,144 tokens. For long-horizon tasks where the total length (including both input and output) exceeds this limit, we recommend using RoPE scaling techniques to handle long texts effectively, e.g., YaRN.
+ `Qwen3.8-27B`原生支持的长度是 256k(262,144), 如果想要更长的上下文，可以使用`RoPE scaling`类的技术，比如: `YaRN`
+ 需要
  1. 修改模型配置文件
      ```bash
        {
          "mrope_interleaved": true,
          "mrope_section": [
              11,
              11,
              10
          ],
          "rope_type": "yarn",
          "rope_theta": 10000000,
          "partial_rotary_factor": 0.25,
          "factor": 4.0,
          "original_max_position_embeddings": 262144,
      }
      # "factor": 4.0, 所以可以扩展的最大长度是 从 256k → 1024k
      ```
  2. 用vllm框架或者sglang等框架, [vllm: Home->User Guide->Features->Context Extension](https://docs.vllm.ai/en/stable/features/context_extension/)
    ```bash
      VLLM_USE_MODELSCOPE=true VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 vllm serve ... --hf-overrides '{"text_config": {"rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "rope_type": "yarn", "rope_theta": 10000000, "partial_rotary_factor": 0.25, "factor": 4.0, "original_max_position_embeddings": 262144}}}' --max-model-len 1000000  
    ```

### X.8.2 Qwen4
2026年12月4日，[Qwen/Qwen4-35B-A3B](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B)开源了
+ 这个模型没有用到`Yarn`类的技术
+ `Context Length`: 1,048,576 natively. 原生支持的上下文长度就是: 1024k, 百万上下文
  ```bash
    In [1]: 1048576/1024
    Out[1]: 1024.0
  ```

## X.9 Dynamic Scaling的缺陷和改进

`Dynamic Scaling`（特别是 Dynamic NTK 等动态插值方法）在实际大模型部署（如 vLLM、TensorRT-LLM 等推理框架）中的致命痛点：**KV-cache 失效导致的计算回退**。
1. 数学本质：全局频率基底的改变导致历史 Cache 失效
   + RoPE（旋转位置编码）的核心是通过旋转矩阵将位置信息注入到 Query ($Q$) 和 Key ($K$) 中。旋转的角度取决于位置索引 $m$ 和**全局频率基底 $b$**（通常 $b=10000$）。
   + 在 `Dynamic NTK` 中，当当前序列长度 $L$ 超过预训练长度 $N$ 时，模型会动态放大频率基底（例如 $b' = b \cdot (L/N)^{d/(d-2)}$）。
     - **关键点**：这个基底 $b$ 的改变是**全局性**的。它不仅改变了新 token 的旋转角度，也改变了**所有历史 token** 的旋转角度。
     - **结果**：原本缓存在显存中的历史 $K$ 向量（已经应用了旧基底 $b$ 的旋转），在数学上不再与新的 $Q$ 向量（应用了新基底 $b'$）兼容。原有的 KV-cache 彻底失效（即“被破坏”）。
2. 性能灾难：从 $O(1)$ 退化为 $O(N)$
   + 在正常的自回归推理（Decode 阶段）中，每生成一个 token，计算量是 $O(1)$ 的（只需计算新 token 的 QKV，并与历史 KV-cache 做注意力）。
   + 但是，一旦对话长度突破阈值 $N$ 触发了 Dynamic Scaling：
     - 系统无法继续使用旧的 KV-cache。
     - 必须将**整个历史上下文**（包括之前已经算过的几千上万个 token）重新进行 Prefill（预填充），重新计算所有位置的 Q、K、V 并应用新的旋转角度。
     - **用户体验**：模型在生成到第 $N$ 个 token 时，会突然发生严重的“卡顿”（延迟激增），因为计算量瞬间从单步计算变成了全量重算。这在追求低延迟的线上服务中是不可接受的。


**工业界如何解决这个问题**
1. 采用 Static Scaling（静态缩放）/ YaRN, 这是目前最主流的工业界做法。
   - **做法**：在模型部署或微调阶段，**直接固定**一个较大的目标长度（比如 32K 或 128K），并计算出对应的固定缩放比例（如使用 YaRN 算法）。在整个推理过程中，无论输入是 10 个 token 还是 30000 个 token，**始终使用这个固定的缩放比例**。
   - **优点**：KV-cache 从头到尾是稳定的，绝对不会失效，推理速度平滑。
   - **代价**：在极短文本（如 1K 以内）时，由于强行使用了为长文本设计的频率基底，可能会导致微小的精度下降（但现代模型如 `Qwen2.5` 通过 `n-gram` 等技术已极大缓解了这个问题）。
2. 直接修改 RoPE 频率参数（如 Llama 3 的做法）
   - **做法**：Llama 3 在预训练时，直接将 RoPE 的 $\theta$ 参数从 $10,000$ 修改为 $500,000$。这相当于在模型底层直接“拓宽”了位置编码的周期。
   - **优点**：原生支持 8K/128K，完全不需要任何 Scaling 插值操作，KV-cache 绝对纯净、稳定。
3. 架构层面的限制：滑动窗口注意力 (Sliding Window Attention)
   - **做法**：如 Mistral 模型，不追求无限长的全局注意力，而是限制 KV-cache 的最大长度（例如只保留最近 4096 个 token 的 KV）。
   - **优点**：彻底解决了 KV-cache 无限增长导致的显存爆炸和计算变慢问题，虽然牺牲了极长距离的全局记忆，但换来了极致的推理速度和稳定性。

**总结**：

Dynamic Scaling 的真正定位
- **学术与评测利器**：`Dynamic Scaling`（如 Dynamic NTK）非常适合用于**离线测试**。比如想测试一个只训练了 4K 的模型在 32K 的“大海捞针（Needle In A Haystack）”任务中表现如何，用 Dynamic Scaling 可以“强行”让模型看到长文本，而不需要花钱去重新微调模型。
- **工程部署毒药**：在**线上推理服务、高并发 API、实时对话**等对延迟和吞吐量要求极高的场景下，Dynamic Scaling 导致的 KV-cache 失效和重算惩罚是灾难性的。

**结论**：从系统优化和工程落地的角度讲，**确实不建议在生产环境中使用 Dynamic Scaling**。

现代大模型的长文本能力，都是通过 **Static Scaling (YaRN)** 或 **预训练阶段直接调整 RoPE 频率** 来实现的。