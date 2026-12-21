- [4. 处理超长输入-positional embedding](#4-处理超长输入-positional-embedding)
  - [4.1 为什么需要位置信息(原始的self-attention没有位置信息？)](#41-为什么需要位置信息原始的self-attention没有位置信息)
  - [4.2 Absolute Positional Embedding](#42-absolute-positional-embedding)
    - [4.2.1 Sinusoidal Positional Embedding基本概念](#421-sinusoidal-positional-embedding基本概念)
    - [4.2.2 Sinusoidal Positional Embedding为什么可以体现相对位置\[体现为“固定旋转”（线性变换）\]](#422-sinusoidal-positional-embedding为什么可以体现相对位置体现为固定旋转线性变换)
  - [4.3 Relative Positional Embedding](#43-relative-positional-embedding)
    - [4.3.1 ALiBi](#431-alibi)
    - [4.3.2 以T5为例(learn相对位置的bias)](#432-以t5为例learn相对位置的bias)
  - [4.4 RoPE](#44-rope)
  - [4.5 Train short, test long](#45-train-short-test-long)
  - [4.6 No Positional Embedding?!](#46-no-positional-embedding)
- [X. 其他](#x-其他)
  - [X.1 Sinusoidal Positional Embedding真的能让网络得到相对位置关系吗？](#x1-sinusoidal-positional-embedding真的能让网络得到相对位置关系吗)


以下内容来自: 
+ [深入模型內部架構：模型如處理超長輸入](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/pos.pdf)
+ [如何让 Transformer 知道输入 Token 的顺序？Absolute、Relative、RoPE、到没有 Positional Embedding](https://www.bilibili.com/video/BV1iqVm68EwW/?spm_id_from=333.788.videopod.episodes&vd_source=1019ffdc843339404e9df6ae52ff9e77&p=11)


# 4. 处理超长输入-positional embedding
## 4.1 为什么需要位置信息(原始的self-attention没有位置信息？)
<img src="img/20261218094429.png" width="60%">

这个关于attention的计算图过程画的不错，留着

<img src="img/20261218125551.png" width="60%">

对于`self-attention`来说，如果把输入的位置交换了，对输出$o_D$也不会有任何影响
+ 比如把`A`和`C`顺序交换了
+ 不会影响权重计算(`qk`内积)，也不会影响softmax加权求和，也不会影响结果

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
\begin{align}
PE_{(pos, 2i)} &= \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right) \\
PE_{(pos, 2i+1)} &= \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
\end{align}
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
  \begin{align}
    k &= 2\pi * 10000^{2i/d}\\
    d &= 128\\
    i &=0, 1, ..., \frac{d}{2}-1 = 0，..., 63\\
  \end{align}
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
  + 答：

左半图：
+ 这里的操作就是只对前两维进行旋转
  + 右侧的$n\theta$其实是弧度，不是角度；$m\theta$同理

右半图：
+ 也是每两维，每两维进行旋转

![](img/20261221150829.png)

![](img/20261221150944.png)

![](img/20261221151001.png)

![](img/20261221151019.png)

![](img/20261221151041.png)

## 4.5 Train short, test long
参考： [How LLMs Scaled from 512 to 2M Context: A Technical Deep Dive](https://amaarora.github.io/posts/2025-09-21-rope-context-extension.html)

![](img/20261221151712.png)

![](img/20261221152942.png)

+ [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409)

![](img/20261221153032.png)

+ [Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595)
+ [Extending Context is Hard…but not Impossible](https://kaiokendev.github.io/context#a-bigger-problem)

![](img/20261221153152.png)

![](img/20261221153207.png)

![](img/20261221153248.png)
+ <https://www.reddit.com/r/LocalLLaMA/comments/14lz7j5/ntkaware_scaled_rope_allows_llama_models_to_have/>
+ [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071)
+ [Extending the Context of Pretrained LLMs by Dropping Their Positional Embeddings](https://arxiv.org/abs/2512.12167)


![](img/20261221153348.png)
+ <https://www.reddit.com/r/LocalLLaMA/comments/14mrgpr/dynamically_scaled_rope_further_increases/>

![](img/20261221153518.png)

![](img/20261221153533.png)
+ [LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens](https://arxiv.org/abs/2402.13753)


## 4.6 No Positional Embedding?!

![](img/20261221153610.png)

![](img/20261221153626.png)
+ [The Impact of Positional Encoding on Length Generalization in Transformers](https://arxiv.org/abs/2305.19466)
+ [Extending the Context of Pretrained LLMs by Dropping Their Positional Embeddings](https://arxiv.org/abs/2512.12167)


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