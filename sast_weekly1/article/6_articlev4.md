# 单眼看世界：单目相机能不能通过Apriltag准确定位？

> **本文是什么。** 这是按 `article/1_outline.md` 的五节提纲，把工作区现有材料（`讲义/` 的 `part0`–`part4` 与附录、`讲义/main.pdf`、`apriltag-ipple-ambiguity/04-数学推导.pdf`、`02-原理性详解.md` 等）重新组合而成的初稿（v1）。凡是文中出现的"实测"数字，都来自这些材料记录的脚本输出（Python 3.13 + NumPy + OpenCV 5.0，见附录 B）；第二章里"多个离散点"的投影矩阵分解、P3P 多解、单应分解等数字，则由本目录的 `check_multipoint.py` 现场验算（附录 B 最后一节）。尚未补强的地方列在附录 E。
>
> **本文想回答什么。** 机器人要靠一张照片里的一块 AprilTag 反推自己的位置和朝向。为什么有时解出来的位姿会"翻面"——位置几乎没动、朝向却突然差了几十度？为什么有时位置会"乱飘"，甚至飘到场地之外？一张照片里到底有多少信息可以用来确定位姿？这篇文章用一个很朴素的问题把这件事从头讲清楚。

## 0 引言：定位抽风的机器人

在大一的小学期中，我和搭档@Tjz一起，参加了“信步杯”人工智能挑战赛。我们设计的关卡叫做“机器人直角转弯”，需要配备单目相机的机器人通过目视墙上有限的tag以定位自身，逐步行进到终点。

按理来说，这个过程并不会非常复杂：只需要识别出图像中的tag角点位置，然后和预设的地图信息一股脑输入求解函数，全程调库即可求出自己的位置和朝向。可日志里的定位结果时不时"抽风"：

- **有时是稳定地跳到另一个姿态**：位置几乎没变（差几毫米到几厘米），朝向却突然差了一个大角度（几十度），下一帧又跳回来；
- **有时则毫无规律地乱飘**：深度和姿态的估计随噪声明显偏移，远处的帧甚至能把机器人解算到场地之外。

角点检测没问题，标定也没问题，于是很自然地怀疑："是不是求解器收敛到了错误的分支上？"
顺着这条线索查下去，会撞进一个单目视觉里相当经典的几何结构，它有**两副面孔**：

1. **离散的位姿歧义（翻面）**：同一个平面标签，存在两个不同的三维位姿，投到图像上几乎重合；在把透视近似成"正交投影"的极限下，它们**恰好**给出同一幅图像。
2. **连续的简并（漂移）**：在一个解的附近，误差曲面沿着某个方向被拉成一条"平坦山谷"——姿态改一点、深度改一点，图像几乎不变。噪声落进这条山谷，估计值就沿着它漂。

这两副面孔由同一个无量纲比值 $\varepsilon=L/d$（标签半边长与距离之比）控制：$\varepsilon$ 大时，位姿由图像唯一确定；$\varepsilon$ 变小时，两个候选的"深浅差"按 $1/d^2$ 衰减、极小附近的曲率也一起变小，最后都塌到噪声量级以下。**离散与连续，是同一片误差地形在不同距离下的两个状态。**


### 0.2 统一数值设定

全文数值实验使用同一套设定，方便交叉核对：

| 项 | 取值 |
| --- | --- |
| 相机 | $640\times480$，$f=800$ px，主点 $(320,240)$，无畸变 |
| 标签 | 正方形，边长 5 cm（半边长 $L=0.025$ m），四个角点 $(\pm L,\pm L,0)$ |
| 深度范围 | 标签中心到相机的距离 $d=0.1$–$1.2$ m |
| 噪声 | 角点像素加独立高斯噪声，标准差 $\sigma$（典型 $0.3$–$0.5$ px） |
| 坐标系 | 相机系 $x$ 右、$y$ 下、$z$ 前（OpenCV 约定）；标签系 $x$ 右、$y$ 上、$z$ 朝外 |
| 视场角 | $2\arctan(320/800)\approx43.6^\circ$（水平），$2\arctan(240/800)\approx33.4^\circ$（竖直） |

一个贯穿全文的算例：标签中心在相机前方 $d=0.40$ m，绕相机 $x$ 轴倾斜 $25^\circ$，即

$$
R=R_x(25^\circ)=
\begin{pmatrix}
1&0&0\\
0&\cos25^\circ&-\sin25^\circ\\
0&\sin25^\circ&\cos25^\circ
\end{pmatrix},
\qquad
\mathbf{t}=(0,0,0.40)^{\mathsf T}\ \text{m}.
\qquad (0.1)
$$

把四个角点投到图像上得到（像素）：

$$
(u_1,v_1)=(271.29,\ 284.15),\quad
(u_2,v_2)=(368.71,\ 284.15),\quad
(u_3,v_3)=(371.36,\ 193.46),\quad
(u_4,v_4)=(268.64,\ 193.46).
\qquad (0.2)
$$

这四组像素是后面所有故事的起点：它们由一个**完全准确**的位姿正向投影得到。第二、三、四章会反复假装"只知道这四组像素"，从这里往回解位姿。

> **阅读建议。** 只想弄清“为什么会翻、为什么会飘、工程上怎么办”，读第 0 节、第 3.5 节和第四章即可；想核对推导和数值，再翻附录 G。

## 一、相机基础

为了将问题形式化，我们需要知道从**空间中的点**到**图片中的像素**的映射。对可见点，记它在相机系中的深度为 $Z_c>0$；全文最核心的公式是

$$
Z_c
\begin{bmatrix}u\\v\\1\end{bmatrix}
=
K\begin{bmatrix}R&\mathbf{t}\end{bmatrix}
\begin{bmatrix}X\\Y\\Z\\1\end{bmatrix}.
\qquad (1.1)
$$

这里的 $Z_c$ 就是后文相机系坐标的第三个分量。

### 1.1 坐标系

我们定义四个坐标系：

1. **世界坐标系**：固连在地面，描述物体绝对位置的**右手系**。<!--原点放在标签中心，$x$ 轴沿标签一条边向右，$y$ 轴沿另一条边向上，$z$ 轴垂直标签表面、指向观察者。这样四个角点的坐标固定为 $(\pm L,\pm L,0)$，跟相机摆在哪里毫无关系。它回答：*标签长什么样、点与点的相对位置是什么。*（本文里就取标签坐标系）-->
2. **相机坐标系**。以相机光心为原点，$x$ 轴向右，$y$ 轴向下，$z$ 轴向前的**右手系**。它描述了相机视角的世界。
3. **归一化像平面**。把虚拟屏幕放在相机前方 $z=1$ 处，把三维点沿光线投上去，落点记作 $(x_n,y_n)=(X_c/Z_c,\ Y_c/Z_c)$，形成的**平面系**。它的坐标没有长度单位，只表示方向。
4. **像素坐标系**。图片里读出来的 $(u,v)$：$u$ 是列号（向右增大），$v$ 是行号（向下增大）。

我们需要得到的，就是世界系和像素系的对应关系。接下来，我们将逐个环节进行推导。

### 1.2 成像公式

#### 1.2.1 世界系到相机系：刚体变换

同一个点，在世界系里是 $\mathbf{p}=(X,Y,Z)^{\mathsf T}$，在相机系里是 $\mathbf{q}=(X_c,Y_c,Z_c)^{\mathsf T}$。两者之间是**刚体变换**：

$$
\mathbf{q}=R\,\mathbf{p}+\mathbf{t},
\qquad R\in\mathrm{SO}(3),\ \mathbf{t}\in\mathbb{R}^3 .
\qquad (1.2)
$$

式中$R$是旋转矩阵，$\mathbf{t}$是平移向量。**我们的最终目的就是为了解出它们**。
> 关于旋转矩阵：
>
> 旋转矩阵描述了旋转变换。因为三维空间的旋向有三个（绕x/y/z轴），所以它有3个自由度（尽管有9个元素）。记：
>
> $$
R=\begin{bmatrix}\mathbf{c}_1&\mathbf{c}_2&\mathbf{c}_3\end{bmatrix},
\qquad (1.3)
> $$
> 则 $\mathbf{c}_1$、$\mathbf{c}_2$、$\mathbf{c}_3$分别对应世界系x、y、z轴在相机系的方向，它们构成一组标准正交基，因此 $R^{\mathsf T}R=I$。

#### 1.2.2 相机系到归一化像平面

现在把相机系里的点 $\mathbf{q}=(X_c,Y_c,Z_c)^{\mathsf T}$ 变成归一化像平面上的位置。模型是最简单的**针孔模型**：一个不透光的盒子，前面开一个足够小的孔（光心），光线沿直线穿过小孔，落到像平面上。

取光心前方 $z=1$ 处的平面作为像平面，称为**归一化像平面**。建立这个中间平面的目的是，将相机外部的事情标准化，隔离相机内部参数和外部场景这两步处理。

![图 1-1　归一化像平面的立体示意：相机系中的点 $P=(X_c,Y_c,Z_c)$ 与光心 $O$ 的连线，交 $z=1$ 平面于 $Q=(x_n,y_n,1)$。](figures/fig1_1_normalized_plane.svg)

由相似三角形：

$$
\begin{bmatrix}x_n\\y_n\\1\end{bmatrix}
=\frac1{Z_c}\begin{bmatrix}X_c\\Y_c\\Z_c\end{bmatrix}.
$$

于是建立了从相机系到归一化像平面的映射。一对 $(x_n,y_n)$ 的原像是一整条过光心的射线。由于从整个$R^3$映射到了$R^2$，这一步显然是不可逆的。

#### 1.2.3 从归一化坐标到像素：内参矩阵

![图 1-2　内参的立体示意：归一化像平面上的方向 $(x_n,y_n)$ 投到传感器的像素网格上。像素宽、高分别为 $s_x,s_y$，光轴穿过主点 $(c_x,c_y)$，$O$ 到主点 $C$ 的距离为 $f_{\mathrm{mm}}$。](figures/fig1_2_intrinsics_mapping.svg)

从归一化坐标 $(x_n,y_n)$到像素坐标$(u,v)$的映射，只靠相机内部参数，简称**内参**（intrinsics）。

设传感器上每个像素的宽度、高度分别是 $s_x,s_y$（毫米/像素）。图 1-2 画出了这一步的立体示意：沿 $x$ 方向，归一化坐标 $x_n$ 所代表的方向，在距离光心 $f_{\text{mm}}$ 的传感器上对应横向位移 $x_s=f_{\text{mm}}x_n$（毫米）；除以每个像素的宽度 $s_x$，就得到相对光轴跨过的像素数，再加上主点的列号 $c_x$，就是像素列号 $u=c_x+x_s/s_x$。$y$ 方向同理。把这两个比值定义为“以像素度量的焦距”：

$$
f_x=\frac{f_{\text{mm}}}{s_x},
\qquad
f_y=\frac{f_{\text{mm}}}{s_y},
\qquad (1.4)
$$

其中 $f_{\text{mm}}$ 是镜头的物理焦距（毫米），$s_x,s_y$ 是单个像素的物理宽度、高度(一般地$s_x\approx s_y$)。于是 $f_x$ 的单位是像素：沿 $x$ 方向，归一化坐标每增加 1，像素坐标增加 $f_x$。这样物理焦距只以像素焦距 $f_x,f_y$ 的形式进入内参。

另外，光轴打到传感器上的那一点通常不在像素阵列的左上角，记作 $(c_x,c_y)$，叫**主点**（principal point）。以图像左上角为原点、$u$ 向右、$v$ 向下，则

$$
\begin{bmatrix}u\\v\\1\end{bmatrix}
=
\begin{bmatrix}
f_x&0&c_x\\
0&f_y&c_y\\
0&0&1
\end{bmatrix}
\begin{bmatrix}x_n\\y_n\\1\end{bmatrix}.
\qquad (1.5)
$$

> **解释：** 像素坐标 = "按焦距缩放的归一化坐标" + "主点偏移"。$f_x,f_y$ 决定放大率（焦距越大，同样的物体在图像上越大，视野越窄），$c_x,c_y$ 决定光轴打在图像的哪个位置。四个数 $(f_x,f_y,c_x,c_y)$ 就是相机最重要的四个内部参数。

这个 $3\times3$ 矩阵就是**内参矩阵** $K$。$K$ 是上三角矩阵、对角元非零，所以可逆，

$$
K^{-1}=\begin{bmatrix}
\dfrac{1}{f_x}&0&-\dfrac{c_x}{f_x}\\[6pt]
0&\dfrac{1}{f_y}&-\dfrac{c_y}{f_y}\\[6pt]
0&0&1
\end{bmatrix}.
\qquad (1.6)
$$

#### 1.2.4 完整投影公式

现在组合上述步骤。

$$
\text{世界坐标 }\mathbf{p}
\ \xrightarrow{\ R,\mathbf{t}\ }\
\text{相机坐标 }\mathbf{q}
\ \xrightarrow{\ \div Z_c\ }\
\text{归一化坐标 }(x_n,y_n)
\ \xrightarrow{\ K\ }\
\text{像素 }(u,v).
$$

式 (1.2) 和式 (1.5) 分别给出

$$
\mathbf q=R\mathbf p+\mathbf t
=\begin{bmatrix}R&\mathbf t\end{bmatrix}\begin{bmatrix}\mathbf p\\1\end{bmatrix},
\qquad
\begin{bmatrix}u\\v\\1\end{bmatrix}
=K\begin{bmatrix}x_n\\y_n\\1\end{bmatrix}.
$$

由 1.2.2 节的归一化投影式，

$$
\begin{bmatrix}x_n\\y_n\\1\end{bmatrix}
=\frac1{Z_c}\begin{bmatrix}X_c\\Y_c\\Z_c\end{bmatrix}
=\frac1{Z_c}\mathbf q.
$$

把它代入上面的矩阵式：

$$
\begin{bmatrix}u\\v\\1\end{bmatrix}
=K\begin{bmatrix}x_n\\y_n\\1\end{bmatrix}
=K\,\frac1{Z_c}\mathbf q
=\frac1{Z_c}K[R\,|\,\mathbf t]\begin{bmatrix}\mathbf p\\1\end{bmatrix}.
$$

记 $P=K[R\,|\,\mathbf{t}]$。接下来简要介绍$P$的几点性质。

1. $P$ 是 $3\times4$，不是方阵，**不满秩**。

在推导成像公式的过程中，显然只有从相机系坐标到像平面坐标这一步不可逆。直觉上来说，这一步丢失了深度信息，一个像素对应它和光心连线上所有的点。

> 下面是相对严谨的数学推导。因为$\det K = f_xf_y\neq0$，所以 $K$ 可逆；左乘可逆矩阵不改变秩，也不改变零空间。因此
>
> $$
> \operatorname{rank}P=\operatorname{rank}([R\,|\,\mathbf{t}])=3,
> \qquad
> \ker P=\ker([R\,|\,\mathbf{t}]).
> $$
>
> 而 $[R\,|\,\mathbf{t}]$ 的左侧 $3\times3$ 块是 $R$，可逆，所以它的三行线性无关，秩为 3。解零空间：
>
> $$
> [R\,|\,\mathbf{t}]\begin{bmatrix}X\\Y\\Z\\w\end{bmatrix}=0
> \quad\Longrightarrow\quad
> R\begin{bmatrix}X\\Y\\Z\end{bmatrix}+w\mathbf t=0,
> $$
>
> 得 $(X,Y,Z,w)^{\mathsf T}=w(\mathbf C,1)^{\mathsf T}$，其中 $\mathbf C=-R^{\mathsf T}\mathbf t$。因此 $P$ 的零空间由齐次光心 $(\mathbf C,1)$ 生成，对 4 列来说秩亏恰好是 1。几何上就是：一个像素的原像是一条过光心的射线。这 1 维的信息损失全部来自投影到归一面的那次除法。

2. 上式也给出了由空间点求像素的标准流程：用 $P$ 左乘点的齐次坐标 $\tilde{\mathbf p}=(X,Y,Z,1)^{\mathsf T}$，得到 $\tilde{\mathbf x}=(\tilde u,\tilde v,\tilde w)^{\mathsf T}$，再对结果归一化：

$$
\tilde{\mathbf x}=P\begin{bmatrix}X\\Y\\Z\\1\end{bmatrix},\qquad
u=\frac{\tilde u}{\tilde w},\quad v=\frac{\tilde v}{\tilde w}.
$$

对可见点，$\tilde w=Z_c>0$；若 $\tilde w=0$，该点没有有限的像素坐标。

3. $P$ 和"相机内参 + 相机位姿"有关。内参是一台相机的固有属性，预先标定即可获知。位姿是拍这一张照片时的状态，是我们需要求解的对象。

4. 前面推导都基于理想针孔假设：镜头无畸变。虽然实际工况中畸变是不可避免的，但是畸变与去畸变是可逆的过程，畸变参数在标定中也可以轻松获得。因此完全可以先去畸变再作求解，所以“略过上述内容不会对我们的学习产生影响”。

### 1.3 总结

1. **四个坐标系**。我们定义了世界系、相机系、归一化像平面系和像素系。它们由以下的链条关联：

$$
\text{世界坐标 }\mathbf{p}
\ \xrightarrow{\ R,\mathbf{t}\ }\
\text{相机坐标 }\mathbf{q}
\ \xrightarrow{\ \div Z_c\ }\
\text{归一化坐标 }(x_n,y_n)
\ \xrightarrow{\ K\ }\
\text{像素 }(u,v).
$$

2. **成像公式**。

$$
Z_c\begin{bmatrix}u\\v\\1\end{bmatrix}
=K\underbrace{\begin{bmatrix}R&\mathbf{t}\end{bmatrix}}_{\text{世界}\to\text{相机}}
\begin{bmatrix}X\\Y\\Z\\1\end{bmatrix}.
$$

其中 $Z_c$ 是相机系深度（可见点 $Z_c>0$），$K$ 是内参矩阵，$R$ 和 $\mathbf t$ 是相机位姿。记 $P=K[R\,|\,\mathbf t]$。

## 二、理想情形的分析：多个离散点

让我们回顾一下问题。我们：

- **有**标签上 $x$ 个点的世界坐标，每个点 3 个数，共 $3x$ 个。
- **有**这 $x$ 个点在图像上的像素坐标，每个点 2 个数，共 $2x$ 个。它们由检测算法给出，有噪声。
- **求**旋转 $R$（3 个自由度）与平移 $\mathbf{t}$（3 个自由度）。

于是问题可以写成一句很朴素的话：

> **已知 $3x$ 个世界坐标与 $2x$ 个像素坐标，能不能唯一地反推出 6 个位姿数？**

这类问题的标准名字是 **PnP**（Perspective-n-Point）：已知 $n$ 个点的三维坐标与二维投影，求物体的旋转与平移。这一章我们将会讨论数据完全准确、相机内参已知的理想情形，要回答的是：需要几个点？解有几个？

### 2.1 列写方程

设任意 $x$ 个点 $\mathbf{p}_1,\dots,\mathbf{p}_x$ 的世界坐标已知。直接对第 $i$ 个点写出成像公式 (1.1)，其中 $Z_{c,i}>0$ 是该点的相机系深度：

$$
Z_{c,i}
\begin{pmatrix}u_i\\v_i\\1\end{pmatrix}
=
K\begin{bmatrix}R&\mathbf{t}\end{bmatrix}
\begin{pmatrix}X_i\\Y_i\\Z_i\\1\end{pmatrix},
\qquad i=1,\dots,x .
\qquad (2.1)
$$

求解，并记 $R$ 的三行为 $\mathbf{r}_1^{\mathsf T},\mathbf{r}_2^{\mathsf T},\mathbf{r}_3^{\mathsf T}$、$\mathbf{t}=(t_x,t_y,t_z)^{\mathsf T}$：

$$
u_i=f\,\frac{\mathbf{r}_1^{\mathsf T}\mathbf{p}_i+t_x}{\mathbf{r}_3^{\mathsf T}\mathbf{p}_i+t_z}+c_u,
\qquad
v_i=f\,\frac{\mathbf{r}_2^{\mathsf T}\mathbf{p}_i+t_y}{\mathbf{r}_3^{\mathsf T}\mathbf{p}_i+t_z}+c_v,
\qquad i=1,\dots,x .
\qquad (2.2)
$$

未知的 $R$ 和 $\mathbf t$ 既在分子里，也在分母里，所以方程是非线性的。$x$ 个点共给出 $2x$ 个方程，未知数 6 个。只看方程个数，$2x\ge6$ 即 $x\ge3$；但"方程数 ≥ 未知数"既不保证有解，也不保证唯一。下面我们试图求解（2.2）。

### 2.2 非共面一般情形的分析路线

#### 2.2.1 线性化的尝试

直接求解式 (2.2) 有两个困难：一是方程对 $R,\mathbf t$ 是非线性的；二是投影关系是齐次的，有一个未知的尺度要处理。下面从投影公式出发，把方程写成齐次形式，再用叉积消去这个尺度。

把式 (2.1) 中的深度记作 $\lambda_i=Z_{c,i}$，并把 $K[R\,|\,\mathbf t]$ 记作 $P$：

$$
\lambda_i\begin{pmatrix}u_i\\v_i\\1\end{pmatrix}
=P\begin{pmatrix}X_i\\Y_i\\Z_i\\1\end{pmatrix},
\qquad
P=K\begin{bmatrix}R&\mathbf{t}\end{bmatrix},
\qquad \lambda_i\neq0 .
\qquad (2.3)
$$

两边同时与 $(u_i,v_i,1)^{\mathsf T}$ 做叉积：两个平行向量的叉积为零，

$$
\begin{pmatrix}u_i\\v_i\\1\end{pmatrix}
\times
\left(P\begin{pmatrix}X_i\\Y_i\\Z_i\\1\end{pmatrix}\right)=\mathbf{0}.
\qquad (2.4)
$$

这个向量方程有三个分量，但只有两个独立（第三个是前两个的线性组合）。把这两个独立分量展开，得到

$$
\begin{aligned}
X_i\,P_{11}+Y_i\,P_{12}+Z_i\,P_{13}+P_{14}
&-u_i\bigl(X_i\,P_{31}+Y_i\,P_{32}+Z_i\,P_{33}+P_{34}\bigr)=0,\\
X_i\,P_{21}+Y_i\,P_{22}+Z_i\,P_{23}+P_{24}
&-v_i\bigl(X_i\,P_{31}+Y_i\,P_{32}+Z_i\,P_{33}+P_{34}\bigr)=0.
\end{aligned}
\qquad (2.5)
$$

这样就得到了关于 $P$ 的 12 个元素的线性方程组：$X_i,Y_i,Z_i,u_i,v_i$ 都是已知数，$P$ 的元素是未知数。把 $x$ 个点的方程摞起来，得到

$$
A\,\mathbf{h}=\mathbf{0},
\qquad
A\in\mathbb{R}^{2x\times12},
\qquad
\mathbf{h}=\operatorname{vec}(P)\in\mathbb{R}^{12}.
\qquad (2.6)
$$

这是标准的 **DLT**（Direct Linear Transform）形式。

#### 2.2.2 几个点能唯一确认？

> 回忆齐次方程的性质：1.齐次方程一定有零解。2.如果 $\mathbf h\ne0$ 是齐次方程的一个解，那么对任意 $c\ne0$，$c\mathbf h$ 也是解。

因此，我们希望的“唯一解”的含义：

1. 至少有一个非零解。观测来自真实位姿 $(R_0,\mathbf t_0)$、像素无噪声时， $A\mathbf h_0=\mathbf 0$一定成立。于是 $\dim\ker A\ge1$，等价地 $\operatorname{rank}A\le11$。
2. 所有非零解之间只差一个系数。这意味着解空间是一维的，即 $\dim\ker A=1$，等价地 $\operatorname{rank}A\ge11$。
3. 综上，$\operatorname{rank}A = 11$。

从方程数量上来看，每个已知的点对确定2个方程，因此使用DLT路线求解需要至少6个已知点对。尽管可以找到多于6个点仍无法确定位姿的反例（很好找啊，让这6个点和光心共线就好了），但事实上，对大多数构型，6个点是足够的。而且一个apriltag可以提供4个点，让机器人同时看到两个标签，还是相对容易做到的。

......总之，我们不太严谨地，证明了大多数情况下，使用不少于6个点就可以用DLT路线确定“唯一”的$P$。解出 $\mathbf h_0$ 的 12 个分量摆回 $3\times4$，就得到了 $\hat P$（只差一个非零尺度）。

#### 2.2.3 从 $P$ 解出 $R$、$\mathbf t$

得到 $P$ 之后，就可以尝试分离出位姿的解。记

$$
\hat P=\mu\,K\begin{bmatrix}R&\mathbf{t}\end{bmatrix},
\qquad \mu\neq0 .
\qquad (2.9)
$$

记 $N=K^{-1}\hat P$，它的四列依次为 $\mathbf n_1,\mathbf n_2,\mathbf n_3,\mathbf n_4$。由式 (2.9)，

$$
N=K^{-1}\hat P
=\mu\begin{bmatrix}R&\mathbf t\end{bmatrix}
=\begin{bmatrix}\mathbf n_1&\mathbf n_2&\mathbf n_3&\mathbf n_4\end{bmatrix}.
\qquad (2.10)
$$

因为 $R$ 的三列都是单位向量，$\|\mathbf n_1\|=|\mu|$；$\mu$ 只有 $\pm\|\mathbf n_1\|$ 两个符号。取使 $\det[\mathbf n_1\ \mathbf n_2\ \mathbf n_3]/\mu=+1$ 的那个符号（另一符号给出 $\det R=-1$ 的反射，不属于 $SO(3)$），然后

$$
\mathbf r_1=\frac{\mathbf n_1}{\mu},\quad
\mathbf r_2=\frac{\mathbf n_2}{\mu},\quad
\mathbf r_3=\mathbf r_1\times\mathbf r_2,\quad
\mathbf t=\frac{\mathbf n_4}{\mu}.
\qquad (2.11)
$$

到这里，DLT 路线里「理想、精确、点够多」的位姿就被完全确定了。

> **结论 2.1（DLT 路线）** 设 $K$ 已知、观测无噪声且来自真实位姿，$x\ge6$ 个点处于一般位置（$\operatorname{rank}A=11$）。则 $P$ 由 $A\mathbf h=0$ 唯一确定到非零尺度，进而得到唯一的 $(R,\mathbf t)$。

### 2.3 共面情形的分析路线

实际标签的四个角点恰好共面。我们比较关心在所有点共面条件的下，是否还能确定位姿。下面先看 $P$ 为什么失效，再换成适用于平面的 $H$。

#### 2.3.1 点共面时 $P$ 定不出来

我们举个例子，假设所有的已知点都位于$z=0$这个平面上。

把 $\mathbf{p}=(X,Y,0)^{\mathsf T}$ 代入式 (2.3)：

$$
\lambda\begin{pmatrix}u\\v\\1\end{pmatrix}
=P\begin{pmatrix}X\\Y\\0\\1\end{pmatrix}
=
K\Bigl(X\,\mathbf{c}_1+Y\,\mathbf{c}_2+\mathbf{t}\Bigr)
=
\underbrace{K\begin{bmatrix}\mathbf{c}_1&\mathbf{c}_2&\mathbf{t}\end{bmatrix}}_{H}
\begin{pmatrix}X\\Y\\1\end{pmatrix}.
\qquad (2.12)
$$

$P$ 的第三列被乘上 0 消掉，这就是为什么共面时无论加多少个点，$P$ 的第三列都定不出来。这个例子说明DLT在所有点共面时会失效。

但共面也不是死路：虽然 $P$ 定不出来，**平面上点到像素的映射**（单应矩阵 $H$）是能定出来的，而 $H$ 恰好包含了位姿的全部信息（除了那个正负号）。下面就从它出发。

> **单应矩阵** ：一个从平面到像素平面的射影变换，把平面点的齐次坐标 $(X,Y,1)^{\mathsf T}$ 直接映到像素的齐次坐标 $(u,v,1)^{\mathsf T}$，即 $(u,v,1)^{\mathsf T}\sim H(X,Y,1)^{\mathsf T}$。

#### 2.3.2 四个点、八个方程、八个自由度

> 以下分析方法和上文DLT基本一致，读者可以速通。

现在仿照 2.2.1 的 DLT 路线，把未知量从 $P$ 换成 $H$。对第 $i$ 个点，式 (2.12) 两边的齐次向量平行，叉积为零：

$$
\begin{pmatrix}u_i\\v_i\\1\end{pmatrix}\times\left(H\begin{pmatrix}X_i\\Y_i\\1\end{pmatrix}\right)=\mathbf{0}.
\qquad (2.13)
$$

和式 (2.4) 一样，这个向量方程只有两个独立分量。把这两个分量展开，得到

$$
\begin{aligned}
X_i\,H_{11}+Y_i\,H_{12}+H_{13}
&-u_i\bigl(X_i\,H_{31}+Y_i\,H_{32}+H_{33}\bigr)=0,\\
X_i\,H_{21}+Y_i\,H_{22}+H_{23}
&-v_i\bigl(X_i\,H_{31}+Y_i\,H_{32}+H_{33}\bigr)=0.
\end{aligned}
\qquad (2.14)
$$

把 $x$ 个点摞起来，记系数矩阵为 $A_H$，并记 $\operatorname{vec}(H)$ 为把 $H$ 的 9 个元素按行摞成的列向量，就有

$$
A_H\operatorname{vec}(H)=\mathbf{0},
\qquad
A_H\in\mathbb{R}^{2x\times9},
\qquad
\operatorname{vec}(H)\in\mathbb{R}^{9}.
\qquad (2.15)
$$

这和 2.2.2 的计数完全同型：真实位姿给出一个非零的 $H$，故 $\dim\ker A_H\ge1$；要“唯一”，就要求所有非零解只差一个系数，即 $\dim\ker A_H=1$，也就是 $\operatorname{rank}A_H=8$。每个点给 2 个方程，4 个点给 8 个方程，正好对上 $H$ 的 8 个自由度。并且对任意三点不共线、光心不在标签平面内的四个点，确实有 $\operatorname{rank}A_H=8$，于是 $H$ 唯一确定到非零尺度。

#### 2.3.3 从 $H$ 解出 $R$、$\mathbf t$

得到 $H$ 之后，就可以仿照 2.2.3 尝试分离出位姿的解。记求解得到的代表元为 $\hat H$，两边左乘 $K^{-1}$，并记

$$
M=K^{-1}\hat H
=\mu\begin{bmatrix}\mathbf c_1&\mathbf c_2&\mathbf t\end{bmatrix}
=\begin{bmatrix}\mathbf m_1&\mathbf m_2&\mathbf m_3\end{bmatrix},
\qquad \mu\ne0 .
\qquad (2.16)
$$

这里 $\mathbf m_1,\mathbf m_2,\mathbf m_3$ 是 $M$ 的三列。由于 $\mathbf c_1,\mathbf c_2$ 是旋转矩阵的前两列，它们都是单位向量且互相正交。于是

$$
\|\mathbf m_1\|=\|\mathbf m_2\|=|\mu|,
\qquad
\mathbf m_1^{\mathsf T}\mathbf m_2=0.
\qquad (2.17)
$$

由第一式，$\mu$ 只有 $\pm\|\mathbf m_1\|$ 两个候选。对每个候选，都可以按

$$
\mathbf c_1=\frac{\mathbf m_1}{\mu},\qquad
\mathbf c_2=\frac{\mathbf m_2}{\mu},\qquad
\mathbf c_3=\mathbf c_1\times\mathbf c_2,\qquad
\mathbf t=\frac{\mathbf m_3}{\mu}
\qquad (2.18)
$$

定出 $\mathbf c_1,\mathbf c_2,\mathbf c_3,\mathbf t$，把三列排成 $R=[\mathbf c_1\ \mathbf c_2\ \mathbf c_3]$，就得到一组 $(R,\mathbf t)$。

接下来考虑$\mu$的正负。先前的DLT中另一个尺度符号使 $\det R=-1$，被 $SO(3)$ 排除；现在 $H$ 里没有第三列，令 $\mu_+=\|\mathbf m_1\|$，把它代回式 (2.18) 得一组 $(\mathbf c_1,\mathbf c_2,\mathbf c_3,\mathbf t)$。令 $\mu_-=-\|\mathbf m_1\|$，代回式 (2.18) 得另一组

$$
\mathbf c_1'=-\mathbf c_1,\qquad
\mathbf c_2'=-\mathbf c_2,\qquad
\mathbf c_3'=\mathbf c_3,\qquad
\mathbf t'=-\mathbf t.
$$

两个符号都满足 $\det R=+1$。对位于 $z=0$ 平面上的点 $\mathbf p_i=(X_i,Y_i,0)^{\mathsf T}$，两组候选给出的相机坐标分别是

$$
\mathbf q_i=X_i\mathbf c_1+Y_i\mathbf c_2+\mathbf t,
\qquad
\mathbf q_i'=X_i\mathbf c_1'+Y_i\mathbf c_2'+\mathbf t'=-\mathbf q_i.
\qquad (2.19)
$$

到这里，所有代数解都找齐了：固定一个 $\hat H$ 后，单应关系恰有**两组**位姿解。这两组解的四个深度处处异号，因此至多一组在相机前方。另一方面，观测来自真实位姿，真实那一组四个深度全为正，另一组全为负。所以如果把“所有点在相机前方”（$q_{z,i}>0$）作为物理解的条件加上去以后，两组候选里**恰有一组**留下。

> **结论 2.2（共面H路线）.** 设$K$已知，不少于四个角点位于平面 $z=0$的一般位置。像素观测无噪声且来自真实位姿。则位姿解共有两组：
>$
\mathbf c_1'=-\mathbf c_1,\qquad
\mathbf c_2'=-\mathbf c_2,\qquad
\mathbf c_3'=\mathbf c_3,\qquad
\mathbf t'=-\mathbf t.
$
> 其中满足 $q_{z,i}>0$ 的恰有一组。因此，共面四点的物理解唯一。

### 2.4 几种实际工况

我们当时发现定位不准时，曾经怀疑标签太少导致多解，使得机器人的定位收敛到错误的分支。现在让我们用上面两种工具来考察tag最少的几种情况，验证下我们的猜想。

**工况一：4 点共面（1 个 AprilTag）**。这就是上述共面的例子，有一个正确解和一个镜像解。正确解可以被深度判别得到。

**工况二：8 点共面（2 个 AprilTag 同面）**。同上。8 点相对 4 点并没有增加「唯一性」的信息，只把方程多余出来。

**工况三：8 点，每4点共面（2 个 AprilTag 异面）**。两个 tag 异面时，8 个角点处于一般位置（$\operatorname{rank}A=11$）下，DLT 将 $P$ 唯一确定到尺度，位姿唯一，解数为 1。

| 工况 | 点数 | $A$ 的秩 / 零空间 | $A_H$ 的秩 | 解数 | 路线 |
| --- | ---: | --- | --- | ---: | --- |
| 4 点共面（1 tag） | 4 | 8 / 4 | 8 | 1 | $H$ 分解 |
| 8 点共面（2 tag 同面） | 8 | 8 / 4 | 8 | 1 | $H$ 分解（超定） |
| 8 点不共面（2 tag 异面） | 8 | 11 / 1 | — | 1 | DLT |

由上可知，tag过少导致并不会导致多解，也不是我们定位抽风的罪魁祸首。我们怀疑错了！

### 2.5 其它边界

略过以下内容不会对我们的学习产生任何影响，**可以跳过**。

科学家们也讨论了其他工况下的PnP解。

| 类别 | 情形 | 正深度精确解 | 说明 |
| --- | --- | --- | --- |
| 少数点 | 3 点：P3P | 最多 4 个 | 最小问题，有限 $\ne$ 唯一；4 解可达（附录 F） |
| 少数点 | 4 点，非共面 | generic 1；特殊最多 4（Hu & Wu 2002） | 反例 A 有 2 解；「不共面 + 无三点共线」仍不够 |
| 少数点 | 5 点，无三点共线 | generic 1；特殊最多 2（吴福朝、胡占义 2001） |  |
| 临界 | 4 点共面，其中三点共线 | 2（反例 B） | $A_H$ 秩 7，不能省「任意三点不共线」 |
| 临界 | 6 点，$\operatorname{rank}A<11$ | 可 2 解（如秩 10） | 必须 $\operatorname{rank}A=11$ 才唯一；反例 A 的 6 点扩展 |
| 边界 | 光心在标签平面内 | — | $A_H$ 秩 7，像点共线；本文不证唯一 |
| 整族 | 全部点共线 | 1 维连续解族 | 光心也在线上时 2 维 |
| 病态 | 近共线、近共面、近危险圆柱 | — | 条件数大，不是新的精确解 |
| 特殊 | 3 点 P3P 危险圆柱 | 重根 / 多解 | 对扰动敏感 |

反例 A/B、P3P 四解例与复算见附录 F。

### 2.6 总结

#### 2.6.1 结论表

以下表格列出了方程的解情况，说明了理想情况下，凭借单个tag即可准确实现定位。

| 点数 $x$ | 已知 $K$：方程 / 未知 | 已知 $K$ 的精确解（无噪、正深度） | DLT：$2x$ / 11 | DLT 的 $P$ 唯一？ |
| --- | --- | --- | --- | --- |
| 1 | 2 / 6 | 4 维连续族 | 2 < 11 | 否 |
| 2 | 4 / 6 | 2 维连续族 | 4 < 11 | 否 |
| 3 | 6 / 6 | 有限，≤4（P3P） | 6 < 11 | 否 |
| 4（共面：任意三点不共线，光心不在平面） | 8 / 6 | **1**（$H$；另一符号分支全负深度） | 8 < 11 | 否；改用 $H$ |
| 4（非共面，generic） | 8 / 6 | **1**（特殊 2–4） | 8 < 11 | 否 |
| 5（generic） | 10 / 6 | **1**（特殊 ≤2） | 10 < 11 | 否（零空间 2 维） |
| 6（generic） | 12 / 6 | **1** | 12 ≥ 11，rank 11 | **是**（唯一到尺度） |
| >6（generic） | 2x / 6 | **1** | 超定 | 是 |
| 任意多个，全共线 | — | 1 维族（光心在线上：2 维族） | rank 不足 | 否 |

#### 2.6.2 本章小结

本章我们得到了：

1. $x$ 个点给 $2x$ 个方程、6 个未知数；方程是**非线性**的（除以深度），所以"数方程"只能给出行/不行的初步印象。
2. 6 个以上一般位置点，可以将方程线性化求解$P$，位姿唯一。
3. 4 个以上一般位置共面点，可以将方程线性化求解$H$，位姿唯一。
4. 点数要求是既不充分也不必要条件，“一般位置”是不严谨的表述，但除精心构造的反例外，几乎都成立。

......**所以，在「数据精确 + 点数够 + 一般位置（非临界）」的世界里，位姿是被唯一确定的，不存在「错误解」。** 那么，机器人日志里那种"两个都说得通的答案"是从哪来的？

只能来自两个地方：**（i）图像里关于位姿的信息本来就不够**——不是点数不够，而是透视被"关掉"了，这是第三章；（ii）**图像有噪声**——精确解不存在了，问题变成"找误差最小点"，而误差地形可能有两个坑、还有平坦山谷，这是第四章。

## 三、错误解的原因之一：透视信息的消失

第二章的结论是：只要点够多、不共面、数据精确，位姿就是唯一的。但机器人看到的是**一块 5 cm 的平面标签**，而且常常在 0.5 米以外——点共面，尺寸小。这一章说明：在这种情形下，图像里关于"深度方向"的信息会大幅度消失；把透视近似成"正交投影"之后，位姿**恰好有两个**。

这一章的关键词是**透视的强弱**，度量它的量是无量纲比值

$$
\varepsilon=\frac{L}{d}.
\qquad (3.1)
$$

$\varepsilon$ 越小，透视越弱，图像里能用来分辨远近的信息就越少。

### 3.1 透视强度

我们如何看出物体离我们的远近（深度）？大家都知道，“近大远小”啊！tag的对边是两根长度相等的线段，放在不同的距离，在图像上的长度是不同的。而如果这个长度的差距变得难以分辨，那就可以认为透视强度太小，深度信息丢失了。

易得长为$Length$，距离为$Distance$的线段，在画面中的占的像素是

$$
\ell:=\frac{f*Length}{distance} \quad(\text{像素}).
\qquad (3.3)
$$

其中f是以像素为单位的焦距。设标签中心在 $(0,0,d)$，绕相机 $x$ 轴倾斜 $\theta$，四角为 $(x_i,y_i,0)$、$x_i,y_i=\pm L$，其中 $0\le\theta\le\pi/2$、$d>L\sin\theta$。

对于与倾斜轴平行的两条边：近边 $y_i=-L$ 和远边 $y_i=+L$ 在图像上的宽度分别为

$$
\ell_-=\frac{2fL}{d-L\sin\theta},\qquad
\ell_+=\frac{2fL}{d+L\sin\theta}.
$$

两者之差就是体现深度信息的尺度：

$$
\Delta\ell:=\ell_--\ell_+
=\frac{4fL^2\sin\theta}{d^2-L^2\sin^2\theta}
=\frac{2\ell\,\varepsilon\sin\theta}{1-\varepsilon^2\sin^2\theta}.
\qquad (3.4)
$$

倾斜越大、距离越远，它越小。本文参数下（$L=0.025$ m，$f=800$），把式 (3.4) 代入可得：

| 距离 $d$ | $\varepsilon=L/d$ | 参考宽度 $\ell$ (px) | 最大 $\Delta\ell$ (px，$\sin\theta=1$) |
| --- | --- | --- | --- |
| 0.10 m | 0.250 | 400.0 | 213.33 |
| 0.20 m | 0.125 | 200.0 | 50.79 |
| 0.30 m | 0.083 | 133.3 | 22.38 |
| 0.50 m | 0.050 | 80.0 | 8.02 |
| 0.80 m | 0.031 | 50.0 | 3.13 |
| 1.00 m | 0.025 | 40.0 | 2.00 |
| 1.20 m | 0.021 | 33.3 | 1.39 |

可见，到 1 米处最大差仅 2 像素，如果噪声比较大，深度信息就丢失了。

为了简单起见，我们先不考虑噪声，单纯来看深度信息丢失本身的影响。

### 3.2 透视消失问题求解

#### 3.2.1 列写方程

把式 (2.2) 分母里的 $q_{z,i}$ 用常数 $d$ 代替，即假设标签范围内深度恒定，得到**正交投影**模型：

$$
u_i=s\,(r_{11}x_i+r_{12}y_i+t_x)+c_u,
\qquad
v_i=s\,(r_{21}x_i+r_{22}y_i+t_y)+c_v,
\qquad s=\frac{f}{d},
\qquad (3.5)
$$

式 (3.5) 里出现七个未知量：

$$
s,\ r_{11},\ r_{12},\ r_{21},\ r_{22},\ t_x,\ t_y .
$$

$s$ 与 $d$ 由 $s=f/d$ 相连，二者只有一个是独立的；四个 $r_{jk}$ 也只是 $R$ 的一部分，不是任意四个数。暂且不管这些约束，式 (3.5) 本身对未知量是**非线性**的：每个 $r_{jk}$ 和 $t_x,t_y$ 都乘着同一个未知的 $s$。

#### 3.2.2 线性化并解出六个系数

把乘积当成新的未知量。令

$$
a_{11}=s r_{11},\quad a_{12}=s r_{12},\quad \tau_x=s t_x,
\qquad
a_{21}=s r_{21},\quad a_{22}=s r_{22},\quad \tau_y=s t_y,
\qquad (3.6)
$$

并记 $\hat u_i=u_i-c_u$、$\hat v_i=v_i-c_v$。式 (3.5) 就化为

$$
\hat u_i=a_{11}x_i+a_{12}y_i+\tau_x,
\qquad
\hat v_i=a_{21}x_i+a_{22}y_i+\tau_y,
\qquad i=1,\dots,4.
\qquad (3.7)
$$

这是关于 $a_{11},a_{12},\tau_x$ 和 $a_{21},a_{22},\tau_y$ 的**线性**方程组。四个角点给出 8 个方程，可以唯一解出这六个量。

#### 3.2.3 恢复 $s$、$B$ 和 $\mathbf t$

$$
C=\begin{pmatrix}a_{11}&a_{12}\\a_{21}&a_{22}\end{pmatrix}=sB,
\qquad
\tau_x=s t_x,\quad \tau_y=s t_y,
\qquad
B=\begin{pmatrix}r_{11}&r_{12}\\r_{21}&r_{22}\end{pmatrix}.
$$

因为 $B$ 是旋转矩阵左上角的 $2\times2$ 块，它的最大奇异值为 $1$（两个奇异值分别是 $1$ 和 $|r_{33}|$）。而 $C=sB$，所以 $C$ 的最大奇异值就是 $s$：

$$
s=\sigma_{\max}(C)
=\sqrt{\lambda_{\max}(C^{\mathsf T}C)}.
\qquad (3.8)
$$

这里 $\sigma_{\max}(C)$ 就是 $C$ 把单位向量拉长的最大倍数。求出 $s$ 后，把缩放除回去：

$$
B=\frac{C}{s},\qquad
t_x=\frac{\tau_x}{s},\qquad
t_y=\frac{\tau_y}{s},\qquad
t_z=d=\frac{f}{s}.
\qquad (3.9)
$$

于是 $s$、$B$、$t_x,t_y,d$ 都已求出。还剩的是：利用 $B$ 是旋转矩阵的一部分，把其余元素补出来。

#### 3.2.4 补全旋转矩阵

给定 $B$，希望把 $R$ 补成完整的旋转矩阵。记 $R$ 的前两行为

$$
\mathbf{r}_1=\begin{pmatrix}b_{11}\\b_{12}\\r_{13}\end{pmatrix},
\qquad
\mathbf{r}_2=\begin{pmatrix}b_{21}\\b_{22}\\r_{23}\end{pmatrix},
\qquad (3.10)
$$

其中 $r_{13},r_{23}$ 是待补的第三个分量。$R$ 是旋转矩阵，等价于它的三行是标准正交的。对前两行写出三个条件：

$$
b_{11}^2+b_{12}^2+r_{13}^2=1,
\qquad
b_{21}^2+b_{22}^2+r_{23}^2=1,
\qquad
b_{11}b_{21}+b_{12}b_{22}+r_{13}r_{23}=0 .
\qquad (3.11)
$$

令

$$
\alpha=\sqrt{1-b_{11}^2-b_{12}^2},
\qquad
\beta=b_{11}b_{21}+b_{12}b_{22}.
\qquad (3.12)
$$

第一式给出 $r_{13}=\pm\alpha$；第三式给出 $r_{23}=-\beta/r_{13}$；第二式是一个相容性条件（精确数据下自动成立）。于是 $r_{13}$ 的两个符号给出两组解：

$$
(r_{13},r_{23})=\Bigl(\alpha,\,-\frac{\beta}{\alpha}\Bigr)
\quad\text{或}\quad
(r_{13},r_{23})=\Bigl(-\alpha,\,\frac{\beta}{\alpha}\Bigr).
\qquad (3.13)
$$

则第三行由叉积 $\mathbf{r}_3=\mathbf{r}_1\times\mathbf{r}_2$ 唯一补出。

> **结论 3.1（补全引理）.** 设 $B$ 来自某个真实旋转矩阵的左上 $2\times2$ 块。记 $\mathbf{b}_1=(b_{11},b_{12})$、$\mathbf{b}_2=(b_{21},b_{22})$，则能补成完整旋转矩阵的 $(r_{13},r_{23})$ 一般有**两组**，分别是$
(r_{13},r_{23})=\Bigl(\alpha,\,-\frac{\beta}{\alpha}\Bigr)\text{和}(r_{13},r_{23})=\Bigl(-\alpha,\,\frac{\beta}{\alpha}\Bigr).
$。两组解只差把前两行的第三分量取相反数，第三行由叉积唯一补出。



### 3.3 真实透视下，第二个候选差多少

真实相机不是正交投影。对真实透视数据，正交模型对应的两个候选不能精确吻合图像；其中 IPPE 显式返回的第二个候选的 RMS 记为 $G_{\rm cand}(d)$。注意：它是**候选**的误差，不是 $E$ 的局部极小值（§4.3）；真实位姿的误差为零。

#### 3.3.1 量级估计

正交模型与透视模型的差别，来自分母中"深度的变化"被忽略了。真实透视的归一化横坐标是 $f x_i/(d+y_i\sin\theta)$，正交模型用的是 $f x_i/d$；把 $1/(d+y_i\sin\theta)$ 在 $d$ 处作一阶展开，首阶残差的最大尺度为

$$
\text{残差}\sim\frac{\ell}{2}\cdot\varepsilon\sin\theta
=\frac{fL}{d}\cdot\frac{L\sin\theta}{d}
=\frac{fL^2\sin\theta}{d^2}.
\qquad (3.14)
$$

把与倾角有关的常数吸收进系数 $c(\theta)$，得到

$$
G_{\rm cand}(d)\approx c(\theta)\,\frac{fL^2}{d^2}.
\qquad (3.15)
$$

这里 $G_{\rm cand}(d)$ 是 IPPE 返回的第二个候选的重投影 RMS（8 个像素残差的均方根）。本文参数下 $fL^2=0.5$；在无噪声数据上实测（倾斜 $20^\circ$）：

| 距离 $d$ | 第二候选的 $G_{\rm cand}$ (px) | $G_{\rm cand}\cdot d^2$ (px·m²) | $0.48\,fL^2/d^2$ (px) |
| --- | --- | --- | --- |
| 0.20 m | 6.11 | 0.244 | 6.00 |
| 0.30 m | 2.70 | 0.243 | 2.67 |
| 0.50 m | 0.969 | 0.242 | 0.960 |
| 0.70 m | 0.494 | 0.242 | 0.490 |
| 1.00 m | 0.242 | 0.242 | 0.240 |
| 1.20 m | 0.168 | 0.242 | 0.167 |

$G_{\rm cand}\cdot d^2$ 几乎是一个常数 $0.242$，说明式 (3.15) 的 $1/d^2$ 规律成立；在本参数下 $c(20^\circ)\approx0.48$，于是

$$
G_{\rm cand}(d)\approx\frac{0.242}{d^2}\ \text{像素}
\qquad (\text{倾斜 }20^\circ).
\qquad (3.16)
$$

**这个式子在说什么？** IPPE 的第二个候选位姿与图像不符的程度，随距离**平方反比**衰减。标签推远一倍，候选误差就差四倍。这就是"远处更容易翻面"的候选层面定量版本。

#### 3.3.2 两个候选的位置关系

两个候选位姿的位置几乎相同，姿态相差约 $2\theta$。用式 (0.1) 的例子（$d=0.40$ m、倾斜 $25^\circ$）实测：

| IPPE 候选 | 重投影误差 | 旋转向量 | 平移 (m) | 与真值的姿态差 |
| --- | --- | --- | --- | --- |
| 1（真解） | 0.000 px | $(25.0^\circ,\ 0,\ 0)$ | $(0,\ 0,\ 0.4000)$ | $0^\circ$ |
| 2（第二候选） | 1.875 px | $(-25.0^\circ,\ 0,\ 0)$ | $(0,\ -0.0012,\ 0.3991)$ | $50.0^\circ$ |

上表是 IPPE 在无噪数据上**返回的候选**，不是 $E$ 的驻点：从第二候选出发做 LM，会落到另一个正深度局部极小——RMS 1.8171 px、姿态差 47.6°、位置差 3.82 mm（§4.3）。候选的 1.875 px / 50° 是「起点」的量，不是极小值的量。

候选之间位置只差约 $1.5$ 毫米，姿态差 $50^\circ$——正好是 $2\theta$。**"选错分支"毁的是姿态，几乎不毁位置。** 这一点在第四章会再强调一次，因为它直接决定了工程上的症状鉴别。

图 1 用侧视图画出了这两个候选位姿和同一组视线。

![图 1　两个候选位姿（实线与虚线）与同一组视线：位置几乎相同，倾斜方向相反。这是"两个位姿都能解释同一张图像"的直观图像。](../apriltag-ipple-ambiguity/figures_5cm/fig1_dual_solution.png)

### 3.4 为什么它是"错误解"而不是"另一个正确解"

这里要说清一个容易混淆的点。第二章的定理 2.2 说：精确透视、无噪声时，位姿唯一。现在第三章又说"有两个候选"。两者矛盾吗？不矛盾。

- **正交模型**里，两个候选都精确吻合（式 3.13 逐点相同）——这是"模型内的真歧义"。
- **真实透视**里，精确解只有一个（定理 2.2），它就是真值；IPPE 的第二个候选**不是**精确解，其误差是 $G_{\rm cand}(d)$（式 3.16），$G_{\rm cand}>0$。

那为什么它还会造成麻烦？因为现实中的数据总有噪声，而 $G_{\rm cand}$ 会随距离迅速变小。当它小于噪声时，"第二个候选是错的"这件事在数值上就**分辨不出来**了——求解器会认为两个位姿一样好。更准确地说（§4.3 会验证）：**在某些 $(\theta,d)$ 区域**，第二个候选附近存在重投影误差函数 $E(R,\mathbf{t})$ 的**另一个局部极小**；第二候选本身并不是这个极小（它连驻点都不是，§4.3）；两个极小的深浅差记为 $G_{\min}(d)$，与 $G_{\rm cand}$ 略有差别，而且这个第二极小在近距离会经鞍结分岔消失。

> **一句话：** 正交近似让两个位姿在图像上完全等价；真实透视只把它们拉开一个候选误差 $G_{\rm cand}$；噪声再把这点差距抹平。三步走完，"错误解"就变成了"看起来一样好的解"。

### 3.5 什么时候最危险：两个效应的拉锯

式 (3.16) 的两个因素在往相反方向拉：

1. **误差间隙 $G_{\rm cand}(d)\propto\sin\theta$**：倾角越小，两个候选越接近，越难区分。严格正对（$\theta=0$）时两者合并。
2. **选错的代价 $\approx2\theta$**：倾角越小，两个候选的姿态差也越小，选错越"不疼"。

于是存在一个**危险区**：倾角已经大到"选错会疼"（姿态差几十度），但重投影误差间隙还小到"分不清"（小于噪声）。在 2 m / 20 cm 标签（与 0.5 m / 5 cm 标签在 $\varepsilon$ 与 $\ell$ 上等价：$\varepsilon=0.05$、$\ell=80$ px）的实测扫描中（$\sigma=0.3$ px，每个角度 40 次取中位数；歧义度、姿态差都按 IPPE 候选算）：

| 真实倾角 | 2° | 8° | 14° | 20° | 32° | 56° |
| --- | --- | --- | --- | --- | --- | --- |
| 歧义度（两候选误差之比，见 4.3） | 0.579 | 0.321 | 0.170 | 0.126 | 0.089 | 0.055 |
| 两候选姿态差 | 13.7° | 18.3° | 29.2° | 40.8° | 64.5° | 112.4° |

读法：歧义度随倾角**单调下降**（在 8°–14° 之间跌破 0.2 的工程拒绝线），但两候选姿态差**单调上升**。也就是说：越是正对，越分不清；而一旦倾角稍大，分得清了，选错的代价也大了。危险区大约在正对 $\pm10^\circ$–$15^\circ$。

图 2 把这件事画了出来（5 cm 标签、0.6 m、$\sigma=0.4$ px）：(a) 中蓝线是歧义度、橙线是两候选姿态差，红线是 0.2 拒绝线；(b)(c) 是倾角 $8^\circ$ 与 $30^\circ$ 时两个候选位姿的投影——$8^\circ$ 时两个投影几乎重合，$30^\circ$ 时立刻分开。

![图 2　歧义度与两候选姿态差随倾角的变化（(a)，5 cm 标签、0.6 m、$\sigma=0.4$ px），以及倾角 8°（(b)，两候选投影几乎重合）与 30°（(c)，立刻分开）时的投影对比。](../apriltag-ipple-ambiguity/figures_5cm/fig2_ambiguity_vs_tilt.png)

还有两点必须记住：

- **斜视只能弱化候选层面的歧义，不能保证消灭它。** Schweighofer 与 Pinz（TPAMI 2006）在广角、近距离设置下也报告了两个局部极小；但 §4.3 的数值说明，第二局部极小只在部分 $(\theta,d)$ 存在（有鞍结阈值）——太近或太小倾角时只剩真解一个极小。斜视会拉开候选的误差差，有利于区分。
- **距离与噪声的作用方向一致。** 标签越远、图像越小，同样的角点噪声越能"以假乱真"。例如在倾角 $8^\circ$、$\sigma=0.3$ px 时，距离从 2 m 增到 4 m，歧义度从 0.32 升到 0.56。

### 3.6 本章要点

- 透视的强弱由 $\varepsilon=L/d$ 度量；相对平均深度的单侧偏移为 $\varepsilon\sin\theta$，两端宽度的相对对比度（差除以和）也恰为 $\varepsilon\sin\theta$；正交模型首阶残差的最大尺度为 $fL^2\sin\theta/d^2$。
- 把透视近似掉（弱透视/正交投影），图像只依赖旋转矩阵的左上 $2\times2$ 块和 $t_x,t_y$；深度方向完全不可观。
- 补全引理给出**恰好两个**候选旋转：共享 $2\times2$ 块，法向一个朝里、一个朝外；严格正对时合并。
- 真实透视下第二个候选的误差 $G_{\rm cand}(d)\approx c(\theta)fL^2/d^2$，本文参数下 $\approx0.242/d^2$ 像素（倾斜 $20^\circ$）；第二局部极小的 $G_{\min}$ 与它不同，且不是处处存在。
- 两个候选位置相差毫米级、姿态相差 $2\theta$；"翻面"是姿态病，不是位置病。
- 最危险的是"正对附近 + 远 + 小 + 噪声大"；斜视能弱化歧义，但并非所有 $(\theta,d)$ 都有第二极小（§4.3）。

## 四、错误解的原因之二：图像噪声的影响

### 4.1 有噪声时，问题变成了最小化误差

前面两章都假设角点的像素坐标完全准确。真实相机并非如此：亚像素细化、标定和检测误差、轻微运动模糊，都会让角点位置在真值附近抖动。下面用最简单的模型——每个像素坐标各加一个独立、均值为零、标准差为 $\sigma$ 的高斯噪声——来看这件事。数值上取 $\sigma=0.3$–$0.5$ 像素，内参当作已知。

有噪声以后，$2x$ 个投影方程一般不再相容：没有任何位姿能让它们同时精确成立，所以「解方程」不再是正确的问题。应当改为找一个位姿，使总的平方重投影误差最小：

$$
E(R,\mathbf t)=\sum_{i=1}^{x}\left\|\pi(R\mathbf p_i+\mathbf t)-\begin{pmatrix}u_i\\v_i\end{pmatrix}\right\|^2 .
\qquad(4.1)
$$

这是非线性最小二乘，通常用 Levenberg–Marquardt（LM）一类迭代法来解。定义**重投影 RMS** 为 $\mathrm{RMS}=\sqrt{E/(2x)}$（单位像素），后文都用这个量。**我们希望它小。**

假设将位姿作为自变量，将RMS作为因变量，画一张图，就可以看出起伏的峰谷。迭代就是寻找谷底的过程。几个概念：**全局最小**是所有谷底里 $E$ 最低的那个。**局部极小**是从某个初值出发最小化 $E$ 后停下的位置，梯度为零。**IPPE 候选**是求解器直接返回的位姿：来自于算法内部的求解，是后续LM迭代的起点，一般不等于 $E$ 的局部极小。

于是问题分成两问。**在一个谷里**，假如谷底太过平缓，轻微的噪声就会把结果推地很远。**在整张误差地形上**，假如不慎落入了其它谷中，那就是根本性地选错了答案。

### 4.2 一个谷底里：姿态和深度会一起漂

直观地，可以考虑两个过程：一个是向右旋转一点，一个是向右平移一点。对于离视觉中心比较近的点来说，二者的作用效果是相近的，都是向左平移了一点。这样求解时，二者的残差就会很接近，在噪声的影响下，也就难以将它们分开来。我称之为“平移-旋转简并”。

严谨地，AI给出了如下的思路。考虑「把倾角改小 $\delta$，同时沿光轴推远 $w$」这一种变化。在真解附近把投影函数局部线性化，可以计算，一阶最小二乘给出的最优推远量是

$$
w^*=\frac{d\,\delta\,\sin\theta\cos\theta}{1+\cos^2\theta},
\qquad (4.2)
$$

其中 $d$ 是标签中心深度，$\theta$ 是倾角，$w^*>0$ 表示推远。以 $d=1.2$ m、$\theta=20^\circ$、$\delta=10^\circ$ 为例：一阶式给 $w^*\approx3.6$ cm，数值最优约 2.8 cm；此时重投影 RMS 只有 0.38 px，已经落在 0.3–0.5 px 的典型角点噪声里。换句话说，把倾角故意改错 $10^\circ$，只需把标签挪约 3 cm，图像就几乎一样了。倾斜造成的是「一边大、一边小」的梯形形变，改变深度造成的是整体缩放；二者在一阶上抵消了。

### 4.3 另一个谷底：存在，但不一定能选对

上一节只问了真解附近的地形。现在问第二个问题：$E$ 有没有另一个局部极小？

第三章的 **IPPE 第二候选**不能直接当作第二极小。以 $d=0.4$ m、$\theta=25^\circ$ 为例：第二候选的 RMS 是 1.8748 px，但它的梯度不为零，连驻点都不是；从它出发做 LM，会落到 RMS $=1.8171$ px 的局部极小，姿态与真值差 $47.6^\circ$、位置差 3.82 mm。**候选是初值，极小是迭代后的落点；下文的 $G_{\min}$ 都指后者。**

第二极小也不是处处都有。固定 5 cm 标签、无噪声，多初值数值二分给出：$\theta=20^\circ$ 时，临界距离 $d_c\approx0.279$ m；$d=0.20$、0.25 m 只有真解谷底，$d\ge0.30$ m 才出现第二极小。$d=0.4$ m 时，临界倾角 $\theta_c\approx14.1^\circ$。这些阈值是数值结果，不是解析定理；换标签尺寸时按 $L/d$ 缩放。**太近、太正对时只有一个谷底，谈不上「两个极小」或「选错分支」。**

越过阈值后，第二极小的深浅和隔着它的坎如下（$\theta=20^\circ$，无噪声）：

| $d$ (m) | 第二极小 RMS $G_{\min}$ (px) | 坎 (px) |
| --- | --- | --- |
| 0.30 | 2.48 | 2.52 |
| 0.60 | 0.66 | 1.06 |
| 1.20 | 0.17 | 0.51 |

「坎」是沿「真解谷底 → 第二极小」的旋转插值、每步重新优化平移后，重投影 RMS 的最大值；它是一条数值路径上的障碍，不是严格鞍点的高度。距离越远，第二极小越浅、坎越矮。到 1.2 m 时，坎只有 0.51 px，与典型角点噪声同量级，噪声足以把估计推过这道坎。

![图 3　第二极小存在后的代价剖面（$\theta=20^\circ$，无噪声，5 cm 标签）：横轴从真解谷底（0）旋转插值到第二极小（1），每步重新优化平移。$d=0.30$ m 时坎仅略高于第二极小值（2.52 对 2.48 px）；$d=1.20$ m 时坎降到 0.51 px。灰带是典型角点噪声 0.3–0.5 px。$d<d_c\approx0.279$ m 时没有第二极小，不能这样画。](figures/ch4_noise_landscape.png)

拿两个 IPPE 候选的误差来比，谁的误差更小也会逐帧改变（$\theta=10^\circ$、$\sigma=0.4$ px、每个距离 300 次）：$d=0.3$ m 时误差较小的从不是错误候选，到 $d=0.8$ m 已有 26%，$d=1.2$ m 达到 38%。刻画这种接近程度的常用指标是**歧义度**

$$
\mathrm{amb}=\frac{\min(\mathrm{err}_1,\mathrm{err}_2)}{\max(\mathrm{err}_1,\mathrm{err}_2)}\in[0,1].
\qquad(4.3)
$$

越接近 1 越难分。PhotonVision 等工程实践用 0.2 作为「丢弃这一帧」的经验阈值；它不是定理，只是方便的闸门。本文数据下，中位歧义度从 $d=0.3$ m 的 0.14 升到 $d=1.2$ m 的 0.69，0.5 m 起已经超过 0.2。这里的比较是 **IPPE 候选误差的排序**，不是上面经 LM 得到的两个局部极小的排序。

最后看一个可用来辨认「选错分支」的签名：第二极小与真值的姿态差约 $2\theta$，位置却只差毫米到厘米级；本节开头的例子是姿态差 $47.6^\circ$、位置差 3.82 mm。**所以选错分支主要表现为姿态突然跳，位置几乎不动。** 如果看到的是米级位置漂移，不应简单归因于「翻面」，还要查角点外点、标定误差和求解器在平坦地形上的漂移。

### 4.4 工程处理与本章要点

把本章变成可执行的顺序，大致有四步：

1. **拿全候选。** 共面方形标签用 `cv2.solvePnPGeneric(..., flags=cv2.SOLVEPNP_IPPE_SQUARE)`，取得两个 IPPE 候选及各自的重投影误差；默认 `cv2.solvePnP` 只返回一个解。IPPE_SQUARE 对角点顺序有硬性要求，详见附录 G.5。
2. **必要时精化。** 如果关心的是 $E$ 的局部极小，就从候选出发再用 LM（如 `solvePnPRefineLM`）最小化 $E$。候选的误差大小不是局部极小的误差大小。
3. **单帧筛选。** 计算歧义度，超过经验阈值（如 0.2）就丢弃或降权；再用机器人位置限制、标签朝向先验、运动连续性排除错误分支。歧义度低不等于答案一定对，阈值也不是定理。
4. **改几何或补信息。** 让相机斜着看、让标签更大或更近；多个非共面的标签、第二台相机、IMU 与里程计，都能补上单目相机缺少的信息。小范围内共面的多标签通常帮不上忙。

最后把两个现象放在一起：

- **翻面**（离散双解）：估计换到另一个谷底。姿态可能突然差几十度，位置基本不动；它只在第二极小确实存在、且坎不比噪声高时常见。
- **漂移**（同一谷底内的连续偏移）：噪声沿很平的方向推着估计走。深度和姿态一起偏，距离越远越明显。

两者来自同一件事——平面小标签的深度信息本来就很弱——也可能同时出现：先在正确的谷底附近漂，噪声一大就跳过坎换到另一支。工程上不是二选一，而是先看当前 $(\theta,d)$ 有没有第二极小，再看噪声是否足以让它与真解混淆。

> **本章一句话：** 噪声本身不会制造新的精确解；它让重投影误差的地形显出两件事：同一谷底很平，所以会漂；若另一个谷底存在且很浅，就会翻。


## 附录

### 附录 A　公式速查

本文统一参数：$f=800$ 像素，主点 $(320,240)$，标签 5 cm × 5 cm（$L=0.025$ m），深度 0.1–1.2 m，像素噪声标准差 $\sigma$。

| 主题 | 公式 |
| --- | --- |
| 针孔投影 | $u=f\dfrac{q_x}{q_z}+c_u,\quad v=f\dfrac{q_y}{q_z}+c_v$ |
| 位姿与相机坐标 | $\mathbf{q}=R\mathbf{p}+\mathbf{t}$ |
| 内参 | $K=\begin{pmatrix}f_x&0&c_x\\0&f_y&c_y\\0&0&1\end{pmatrix}$ |
| 反投影射线 | $\mathbf{d}=K^{-1}(u,v,1)^{\mathsf T}$，$\mathbf{q}=\lambda\mathbf{d}$ |
| 单应矩阵 | $H=K[\mathbf{c}_1\ \mathbf{c}_2\ \mathbf{t}]$，$\lambda(u,v,1)^{\mathsf T}=H(X,Y,1)^{\mathsf T}$，$\lambda\neq0$ |
| 从单应恢复位姿 | $K^{-1}H=\lambda[\mathbf{c}_1\ \mathbf{c}_2\ \mathbf{t}]$，$\lambda=\pm\lVert M_{:1}\rVert$，$\mathbf{c}_3=\mathbf{c}_1\times\mathbf{c}_2$ |
| 投影矩阵线性化 | $\lambda(u,v,1)^{\mathsf T}=P(X,Y,Z,1)^{\mathsf T}$，$P=K[R\,\vert\,\mathbf{t}]$ |
| 已知 $K$ 的计数 | 6 个未知量（$R$ 3 + $\mathbf t$ 3），每点 2 个方程；3 点有限（P3P ≤4），4 点一般位置 / 4 共面者唯一 |
| DLT 计数 | $P$ 有 11 个自由度，每点 2 个方程 → DLT 路线至少 6 个一般位置点（不是 PnP 的最小点数） |
| 正交投影近似 | $u=s(r_{11}x+r_{12}y+t_x)+c_u$，$v=s(r_{21}x+r_{22}y+t_y)+c_v$，$s=f/d$ |
| 补全引理 | $(r_{13},r_{23})=\bigl(\alpha,-\beta/\alpha\bigr)$ 或 $\bigl(-\alpha,\beta/\alpha\bigr)$，$\alpha=\sqrt{1-b_{11}^2-b_{12}^2}$，$\beta=b_{11}b_{21}+b_{12}b_{22}$ |
| IPPE 第二候选的误差 | $G_{\rm cand}(d)\approx0.48\,fL^2/d^2\approx0.242/d^2$（倾斜 $20^\circ$） |
| 第二极小的 RMS | $G_{\min}(d)\approx0.238/d^2$（仅第二极小存在时；阈值见 §4.3） |
| 歧义度 | $\mathrm{amb}=\min(\mathrm{err}_1,\mathrm{err}_2)/\max(\mathrm{err}_1,\mathrm{err}_2)$；$>0.2$ 建议丢弃 |
| 临界距离 | $d^*\approx\sqrt{0.238/\sigma}$（m），$G_{\min}$ 口径 |
| 横向灵敏度 | $\approx f/d$ 像素/米 |
| 深度灵敏度 | $\approx fL/d^2$ 像素/米 |
| 倾斜灵敏度 | $\approx fL\sin\theta/d$ 像素/弧度 |
| 一阶代偿量 | $\lvert w^*\rvert=\dfrac{d\,\delta\,\sin\theta_0\cos\theta_0}{1+\cos^2\theta_0}$ |
| 代偿残差 | $\mathrm{RMS}^*=\dfrac{fL\,\delta\,\sin\theta_0}{d\sqrt{2(1+\cos^2\theta_0)}}$（像素） |
| 误差标度（量级） | $\sigma_x\sim\dfrac{\sigma d}{2f}$，$\sigma_\theta\sim\dfrac{\sigma d}{2fL\sin\theta_0}$，$\sigma_z\sim\dfrac{\sigma d^2}{4fL}$（量级估算，$\theta\to0$ 时 $\sigma_\theta$ 式失效） |

注：一阶代偿量 $w^*>0$ 表示把标签推远（$\delta>0$ 时）；$\sigma$ 三式是量级估算，与数值 Fisher 的系数差别见 附录 G.2。

### 附录 B　数值实验与脚本

多数脚本在 `apriltag-ipple-ambiguity/` 目录下；本目录的 `check_multipoint.py`、`check_knownk.py`、`check_local_minima.py` 也在文中引用。环境为 Python 3.13 + NumPy + SciPy + OpenCV 5.0（`pip install numpy scipy opencv-python`）。本文使用的两套参数：

| 参数集 | 标签 | 距离 | 用在哪里 |
| --- | --- | --- | --- |
| 主参数集 | 5 cm（$L=0.025$ m） | 0.1–1.2 m | 第一、二、三、四章的主要数字 |
| 补充参数集 | 20 cm（$L=0.1$ m） | 1–8 m | 3.5 节的倾角扫描、附录 G.4 的候选路径表（2–8 m） |

两套参数在 $\varepsilon$ 与 $\ell$ 上可以等价换算：例如 20 cm / 2 m 与 5 cm / 0.5 m 都对应 $\varepsilon=0.05$、$\ell=80$ px，几何上完全等价。

| 脚本 | 作用 |
| --- | --- |
| `study_5cm.py` | 图像宽度与 $\varepsilon$ 随距离的变化；无噪声下第二个候选的误差 $G_{\rm cand}(d)$；噪声下选错频率与歧义度；临界距离 |
| `study_5cm_tables.py` | 一阶代偿表、蒙特卡洛误差表、代价函数剖面表、第二个候选的位置误差 |
| `example_numbers.py` | 正文算例（$d=0.4$ m、倾斜 $25^\circ$）的像素、单应矩阵 $H$、两个候选位姿 |
| `make_figures_5cm.py` | 图 1（两个候选位姿侧视图）、图 2（歧义度与姿态差随倾角、8°/30° 投影对比） |
| `make_figures_5cm_2.py` | 第4章旧版配图：旧图3（代偿曲线与散点，现为附录图 G.1）、旧图4、5（已撤下） |
| `check_knownk.py`（本目录） | 已知 $K$ 的低点数秩；4 共面 / 8 共面 / 8 不共面三种工况；P3P 4 解例；反例 A/B |
| `check_local_minima.py`（本目录） | IPPE 第二候选的梯度；LM 后的第二极小；鞍结阈值；附录 G.3 的 $G_{\min}$ 表与拟合；图 3 的剖面数据 |
| `plot_ch4_landscape.py`（本目录） | 用 `check_local_minima.py` 的新口径数据画正文图 3（三个距离的代价剖面） |
| `demo_ippe_ambiguity.py` | 20 cm 标签的 IPPE 双解演示（参数集不同，仅供方法参考） |
| `experiments_coupling.py` | 翻转解位置误差、代偿、蒙特卡洛、双相机、剖面（20 cm 参数集） |
| `check_multipoint.py`（本目录） | 第二、三章的多点验算（见下表） |

`check_multipoint.py` 的验算结果（位姿统一取 $R=R_x(25^\circ)$、$\mathbf{t}=(0,0,0.4)^{\mathsf T}$）：

| 情形 | 点的构成 | $A$ 的规模 | 秩 | 零空间维数 | 结论 |
| --- | --- | --- | --- | --- | --- |
| 6 点非共面 | 标签四角 + $(0,0,\pm0.06)$ | $12\times12$ | 11 | 1 | $P$ 唯一；RQ 分解还原 $K,R,\mathbf{t}$（误差 $10^{-6}$ 度量级） |
| 4 点共面 | 标签四角 | $8\times12$ | 8 | 4 | $P$ 定不出来（第三列 + 尺度） |
| 6 点共面 | 四角 + $(2L,\mp L,0)$ | $12\times12$ | 8 | 4 | 加平面内的点也没用 |
| 5 点非共面 | 四角 + $(0,0,0.06)$ | $10\times12$ | 10 | 2 | 线性上还差一点 |
| 2D 单应 | 标签四角 | $8\times9$ | 8 | 1 | $H$ 唯一到尺度；$\lambda=2.5$，位姿精确还原 |
| P3P | 3 个点 | — | — | — | 返回 2 个精确解，姿态差 $106.8^\circ$ |
| IPPE | 标签四角（无噪声） | — | — | — | 返回 2 个候选：误差 0 与 1.875 px，姿态差 $50^\circ$；候选 2 非驻点，LM 后第二极小 RMS 1.8171 px、姿态差 47.6°、位置差 3.82 mm |

**`check_knownk.py` 的已知 $K$ 验算**（`python article/check_knownk.py`；与上文同一基准或附录 F 的坐标）：

| 检查 | 结果 |
| --- | --- |
| 4 共面（标签四角） | $A$ 为 $8\times12$、rank 8、null 4；$A_H$ 为 $8\times9$、rank 8 |
| 8 共面（两个平移正方形） | $A$ 为 $16\times12$、rank 8、null 4；$A_H$ 为 $16\times9$、rank 8 |
| 8 不共面（两个垂直 tag） | $A$ 为 $16\times12$、rank 11、null 1 |
| 4 点 P3P 子集枚举 | 4 个子集各返回 2 个候选，只有真值通过第 4 点 → 1 个解；随机 4 共面、4 非共面各 200 组都是 1 个解 |
| 反例 A / 反例 B / 全共线 | 2 个正深度解 / 2 个正深度解（$A_H$ 秩 7）/ Jacobian 秩 5、1 维族 |

**`check_local_minima.py` 的主要结果**：IPPE 第二候选 RMS 1.8748 px、$\|\nabla E\|\approx289$（非驻点）；LM 后第二极小 RMS 1.8171 px、rvec $x=-22.599^\circ$、$\mathbf t=(0,-1.158\ \text{mm},403.644\ \text{mm})$、姿态差 47.6°、位置差 3.82 mm；阈值 $\theta=20^\circ\ d_c\approx0.279$ m、$\theta=25^\circ\ d_c\approx0.220$ m、$d=.4\ \theta_c\approx14.1^\circ$；$\theta=20^\circ$ 的 $G_{\min}$ 表与 $c\approx0.238$ 也由该脚本打印。

### 附录 C　与既有材料的关系

本文是按 `1_outline.md` 重组旧材料而成，对应关系如下：

| 本文 | 旧材料 | 处理方式 |
| --- | --- | --- |
| §0 引言 | `讲义/part0.tex`、`02-原理性详解.md` §1–2 | 压缩成"一个机器人 + 五种问题 + 路线图" |
| §1 相机基础 | `讲义/part2.tex`（四个坐标系、针孔、内参、投影、反投影、单应、标定与畸变） | 基本保留，改用统一算例（$d=0.4$ m、$25^\circ$）串起来 |
| §2 理想情形（多点） | 提纲第二、三节；`讲义/part3.tex` 的"问题性质判断"框架 | 合成一章：问题形式化只保留已知、未知与投影方程；**新增**：投影矩阵 DLT、RQ 分解、P3P 多解、点数与解数总表（讲义只讲单标签共面情形） |
| §3 透视信息的消失 | `讲义/part3.tex` §3–5、`04-数学推导.tex` 定理 3.3、命题 3.4、命题 3.7/推论 3.8、`02-原理性详解.md` §2.2–2.6 | 重排为"模型—补全—残差—何时危险"四步 |
| §4 噪声的影响 | `讲义/part4.tex`、`04-数学推导.tex` 命题 3.10、`02-原理性详解.md` §2.5–2.6 | 正文压成“一个谷底 / 第二个谷底”四节；详细推导与数值表移入附录 G |
| 附录 A | `讲义/appendix.tex` 附录 A | 公式编号与本文对齐 |
| 附录 B | `讲义/appendix.tex` 附录 B | 补 `check_multipoint.py` |
| 附录 D | `02-原理性详解.md` 附录、`讲义/appendix.tex` 附录 D | 合并去重 |

两点说明：

1. `04-数学推导.pdf` 的原始结构是"问题形式化 → 平面约束与单应 → 弱透视两解 → 透视误差塌陷 → 一阶代偿 → 结论"，其中 3.3–3.5 节的研究对象在"无噪声的方程"与"有噪声的代价函数"之间来回切换，读起来会以为在自相矛盾。本文按提纲把它拆开：第二章讲"无噪声时解有几个"，第三章讲"弱透视模型下的两个候选"，第四章讲"有噪声时代价函数的极小结构"。原文档的定理 3.1（单应唯一）、引理 2.6（块补全）、命题 3.4（深度不可观）、命题 3.10（一阶代偿），分别落在本文的定理 2.2、定理 3.1、命题 3.2、命题 4.1。
2. `讲义/` 的第一部分（线性代数）没有在正文里单列成节。读者若想看完整的线性代数补课，回 `讲义/main.pdf` 第一部分即可。

### 附录 D　参考文献与延伸阅读

**平面位姿与二义性**

1. T. Collins, A. Bartoli. Infinitesimal Plane-Based Pose Estimation. *International Journal of Computer Vision*, 109(3):252–286, 2014. DOI: 10.1007/s11263-014-0725-5.（IPPE；代码：https://github.com/tobycollins/IPPE ）
2. G. Schweighofer, A. Pinz. Robust Pose Estimation from a Planar Target. *IEEE TPAMI*, 28(12):2024–2030, 2006. DOI: 10.1109/TPAMI.2006.252.
3. D. Oberkampf, D. F. DeMenthon, L. S. Davis. Iterative Pose Estimation Using Coplanar Feature Points. *CVIU*, 63(3):495–511, 1996. DOI: 10.1006/cviu.1996.0037.
4. C.-P. Lu, G. D. Hager, E. Mjolsness. Fast and Globally Convergent Pose Estimation from Video Images. *IEEE TPAMI*, 22(6):610–622, 2000. DOI: 10.1109/34.862199.
5. O. Faugeras, F. Lustman. Motion and Structure from Motion in a Piecewise Planar Environment. *IJPRAI*, 2(3):485–508, 1988.

**PnP 与多视图几何**

6. M. A. Fischler, R. C. Bolles. Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography. *Communications of the ACM*, 24(6):381–395, 1981.（P3P；最多 4 解）
7. R. M. Haralick, C.-N. Lee, K. Ottenberg, M. Nölle. Review and Analysis of Solutions of the Three Point Perspective Pose Estimation Problem. *IJCV*, 13(3):331–356, 1994.
8. R. Hartley, A. Zisserman. *Multiple View Geometry in Computer Vision*, 2nd ed. Cambridge University Press, 2004.（DLT、RQ 分解）
9. V. Lepetit, F. Moreno-Noguer, P. Fua. EPnP: An Accurate O(n) Solution to the PnP Problem. *IJCV*, 81(2):155–166, 2009.

**简并结构（"漂移"的理论背景）**

10. C. Tomasi, T. Kanade. Shape and Motion from Image Streams under Orthography: a Factorization Method. *IJCV*, 9(2):137–154, 1992.
11. P. N. Belhumeur, D. J. Kriegman, A. L. Yuille. The Bas-Relief Ambiguity. *IJCV*, 35(1):33–44, 1999.

**AprilTag 与工程实践**

12. E. Olson. AprilTag: A Robust and Flexible Visual Fiducial System. *ICRA* 2011, pp. 3400–3407.
13. J. Wang, E. Olson. AprilTag 2: Efficient and Robust Fiducial Detection. *IROS* 2016. DOI: 10.1109/IROS.2016.7759617.
14. M. Krogius, A. Haggenmiller, E. Olson. Flexible Layouts for Fiducial Tags. *IROS* 2019. DOI: 10.1109/IROS40897.2019.8967787.
15. OpenCV `solvePnP` / `solvePnPGeneric` 文档：https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html
16. AprilTag 官方库（位姿部分源码 `apriltag_pose.c`）：https://github.com/AprilRobotics/apriltag
17. PhotonVision 3D Tracking（歧义度指标与 0.2 阈值）：https://docs.photonvision.org/en/latest/docs/apriltag-pipelines/3D-tracking.html
18. WPILib AprilTag 介绍（"2D to 3D Ambiguity" 小节）：https://docs.wpilib.org/en/stable/docs/software/vision-processing/apriltag/apriltag-intro.html
19. opencv/opencv#8813（ArUco 位姿歧义讨论）：https://github.com/opencv/opencv/issues/8813
20. Chief Delphi 排障帖：https://www.chiefdelphi.com/t/pose-estimation-degrades-when-the-camera-is-normal-to-the-apriltag-plane/514907

**已知 K 的点数、解数与临界构型（补充）**

21. Z. Y. Hu, F. C. Wu. A Note on the Number of Solutions of the Noncoplanar P4P Problem. *IEEE TPAMI*, 24(4):550–555, 2002. DOI: 10.1109/34.993561.（transformation-based 位姿解上界 4；distance-based 上界 5）
22. X.-S. Gao, J. Tang. On the Probability of the Number of Solutions for the P4P Problem. *Journal of Mathematical Imaging and Vision*, 25(1):79–86, 2006. DOI: 10.1007/s10851-006-5149-6.（P4P 以概率 1 唯一）
23. 吴福朝, 胡占义. 关于 P5P 问题的研究. 软件学报, 12(5):768–775, 2001.（无三点共线时 P5P 最多 2 解且可达）
24. X.-S. Gao, X.-R. Hou, J. Tang, H.-F. Cheng. Complete Solution Classification for the P3P Problem. *IEEE TPAMI*, 25(8):930–943, 2003. DOI: 10.1109/TPAMI.2003.1217599.

### 附录 E　初稿说明与待完善之处

这是初稿（v4），以下几处还需要在定稿时补强：

1. **P3P 解数**：本文引用「最多 4 组」并给了一组三点的实测（2 解）与一个 4 解可达例；完整的四次方程推导（以及「何时恰好 4 个」的判别式）适合放在附录，正文点到为止。
2. **临界构型**：4/5 点及 6 点临界的显式反例 A/B 已补（附录 F）；完整的代数几何分类仍未展开。
3. **一阶代偿的数值偏差**：见附录 G.1；一阶结果与数值最优在 0.2 m 处偏差较大（$O(\varepsilon)$ 截断）。若要更准，可把展开保留到 $1/d^3$。
4. **真实数据验证**：全文都是仿真。用打印的 tag36h11 实拍一组「从斜视转到正对」的序列，画歧义度与姿态随倾角的变化，会比仿真更有说服力。
5. **鞍结阈值**：§4.3 的 $d_c$、$\theta_c$ 是 5 cm 基线下的数值二分结果，不是解析定理；换算到别的 $L$ 需按 $L/d$ 缩放。

### 附录 F　已知 $K$ 的反例与复算

**反例 A：4 个非共面点、无三点共线，却有 2 个正深度精确解。** 取 $f=800$、$c=(320,240)$，
$P_1=(1,0,0)$，$P_2=(-1/2,\sqrt3/2,0)$，$P_3=(-1/2,-\sqrt3/2,0)$，$P_4=(27/10,0,17/10)$。
两个位姿为
$R_1=\mathrm{diag}(1,-1,-1)$、$\mathbf t_1=(0,0,5)$，以及
$R_2=\begin{pmatrix}12/13&0&-5/13\\0&-1&0\\-5/13&0&-12/13\end{pmatrix}$、$\mathbf t_2=(-1/26,0,125/26)$。
两者都把 4 点投到同样的像素
$(480,240)$、$(240,240-80\sqrt3)$、$(240,240+80\sqrt3)$、$(10720/11,240)$；
深度分别为 $[5,5,5,3.3]$ 与 $[4.423,5,5,2.2]$（全正）；重投影残差 $<10^{-13}$ px；
$\det[P_2-P_1,P_3-P_1,P_4-P_1]=4.417\ne0$（不共面），最小三角形面积 $1.299>0$（无三点共线）。
两旋转相差 $22.62^\circ$。等投影点集是一条曲线（本例为柱面 $10x^2-5x+10z^2-49z-5=0$）；在曲线上再取
$D_1=(2.7,0,1.7)$、$D_2=(44/25,0,19/50)$、$D_3=(133/50,0,83/25)$ 与 $P_1,P_2,P_3$ 组成 6 点：
仍非共面（点齐次矩阵 rank 4）、无三点共线（最小面积 $0.323>0$），但 $\operatorname{rank}A=10$，两个位姿仍精确投影（RMS $0$ 与 $2.6\times10^{-13}$ px）。

**反例 B：4 个共面点、其中三点共线，有 2 个正深度精确解。** $L=.025$，
$P_1=(-L,0,0)$、$P_2=(0,0,0)$、$P_3=(L,0,0)$、$P_4=(0,L,0)$；
$R_x(25^\circ)$、$\mathbf t=(0,0,.4)$ 与 $R_x(-31.3175^\circ)$、$\mathbf t=(0,0,.4)$ 给出同一组像素
$(270,240)$、$(320,240)$、$(370,240)$、$(320,284.149)$（差 $2.4\times10^{-6}$ px 来自舍入），深度全正；$A_H$ 的秩为 7。

**P3P 的几何与两解实测（进阶材料）。**

在已知 $K$ 的 6 参数账本里，3 点给出 6 个方程、6 个未知数，是**最小问题**。方程数与未知数相等只说明「有限」，不保证「唯一」：这是一个非线性方程组，解由**四次方程**给出，最多 **4 组**（Fischler & Bolles, 1981；系统的综述见 Haralick et al., 1994）。

几何上的解释很直观：每个像素确定一条从光心出发的射线；三个点之间的距离是已知的（来自世界坐标）。问题于是变成：**在一个顶点固定的三面角里，放一个边长已知的三角形，使其三个顶点分别落在三条射线上。** 这样的三角形一般有不止一个摆法——绕三条射线各"翻"一下，就得到不同的解。

**实测：** 取三个点 $(0,0.02,0)$、$(0.03,0,0)$、$(0,0,0.05)$，位姿仍为式 (0.1)，用 OpenCV 的 `solveP3P` 求解，返回 **2 个**解：

| 解 | 重投影 RMS (px) | 旋转向量 (°) | 平移 (m) | 与真值的姿态差 |
| --- | --- | --- | --- | --- |
| 1 | $2.2\times10^{-12}$ | $(25.0,\ 0,\ 0)$ | $(0,\ 0,\ 0.400)$ | $0^\circ$ |
| 2 | $2.5\times10^{-12}$ | $(104.35,\ -71.11,\ 11.91)$ | $(0.0163,\ 0.0199,\ 0.3929)$ | $106.8^\circ$ |

两个解**都精确重投影**（残差在机器精度量级），姿态相差 $106.8^\circ$，位置相差 $2.67$ cm。仅凭这三个点，无法判断哪个是"真的"——除非再加一个点、或者加一条先验（例如运动连续性）。

「最多 4 组」是可以达到的：一个随机抽到的三点构型（见下文与 check_knownk.py）用 solveP3P 给出 4 组正深度解，重投影 RMS 均小于 $5.2\times10^{-9}$ px；随机 300 组里也出现过 4 解。

> **这个例子在说什么？** "欠定/超定"是按方程个数算的；"解有几个"是方程组的代数性质。两者不是一回事。**点太少时，即使数据完全准确，也会出现多个精确解。** 这是第一种"多解"，它的解药很简单：加点。

**文献口径小注。** 正文表中“4 点特殊最多 4”是 Hu & Wu (2002) 的 transformation-based 位姿解上界；“最多 5”是 Gao & Tang (2006) 的 distance-based 计数（先解 4 个控制点到光心的距离），两种口径不要混。P4P 的 generic 唯一性亦见 Gao & Tang (2006)。

**4 解可达的 P3P 例子。** 取 $f=800$、$c=(320,240)$，
$P_1=(-0.06716,0.01353,0.55403)$、$P_2=(0.02959,0.05249,0.53752)$、$P_3=(-0.01596,0.03736,0.54619)$，
像素 $(405.127,64.406)$、$(447.758,121.971)$、$(426.813,96.532)$。
solveP3P 返回 4 组正深度解，RMS 均 $<5.2\times10^{-9}$ px（见 check_knownk.py）。

**全共线。** 4 点 $(-.03,0,0)$、$(-.01,0,0)$、$(.01,0,0)$、$(.03,0,0)$ 的 6 参数 Jacobian 秩为 5（零空间 1 维）；
把姿态 $R_x(25^\circ)$ 换成 $R_x(\phi)R_x(25^\circ)$（$\phi=10^\circ,30^\circ,45^\circ$）得到完全相同像素——1 维连续族。

全部数值可用 article/check_knownk.py 与 article/check_local_minima.py 复算。

### 附录 G　第四章：推导、数值细节与复算

本附录保留正文第四章移出的推导、数值表和复算步骤，供核对；正文的阅读顺序不受影响。公式编号用 (G.x)，与正文式号分开。

#### G.1 局部灵敏度与一阶代偿

**逐参数灵敏度。** 在极小附近把投影函数线性化。取标签中心在相机前方深度 $d$ 处、相对相机倾斜 $\theta$，四个角点在标签系里是 $(\pm L,\pm L,0)$，相机坐标是

$$
\mathbf{q}_i=\begin{pmatrix}x_i\\ y_i\cos\theta\\ y_i\sin\theta+d\end{pmatrix},
\qquad x_i,y_i=\pm L,
\qquad (G.1)
$$

归一化像素坐标（先忽略主点和焦距，最后乘 $f$ 换算成像素）是

$$
X_i=\frac{x_i}{y_i\sin\theta+d},
\qquad
Y_i=\frac{y_i\cos\theta}{y_i\sin\theta+d}.
\qquad (G.2)
$$

**（1）横向平移。** 对 $t_x$ 求偏导：

$$
\frac{\partial X_i}{\partial t_x}=\frac{1}{y_i\sin\theta+d}\approx\frac{1}{d},
\qquad (G.3)
$$

换算成像素，灵敏度约为 $f/d$ 像素每米：$d=0.20$ m 时约 $4000$ 像素/米，$d=0.80$ m 时约 $1000$ 像素/米。

**（2）沿光轴的平移（深度）。** 对 $t_z=w$ 求偏导：

$$
\frac{\partial X_i}{\partial w}=-\frac{x_i}{(y_i\sin\theta+d)^2},
\qquad
\frac{\partial Y_i}{\partial w}=-\frac{y_i\cos\theta}{(y_i\sin\theta+d)^2}.
\qquad (G.4)
$$

偏导里含 $x_i,y_i$，说明深度变化造成的图像变化是**以主点为中心的缩放**：中心不动，离中心越远的点动得越多。像素尺度下，最大位移约为

$$
\Delta u_{\max}\approx f\cdot\frac{L}{d^2}\,w,
\qquad (G.5)
$$

即灵敏度约为 $fL/d^2$ 像素每米：$d=0.20$ m 时约 $500$ 像素/米，$d=0.80$ m 时约 $31$ 像素/米。注意它比横向灵敏度多除了一个 $d$：**深度是比横向位置"难测"得多的量。**

**（3）倾斜。** 对 $\theta$ 求偏导：

$$
\frac{\partial Y_i}{\partial\theta}
=-\frac{y_i\,(y_i+d\sin\theta)}{(y_i\sin\theta+d)^2}
\approx-\frac{y_i\sin\theta}{d}-\frac{y_i^2\cos2\theta}{d^2}.
\qquad (G.6)
$$

第一项是主导项。换成像素，$|\Delta v|\approx f|y_i|\sin\theta\,\delta\theta/d$，最大约为 $fL\sin\theta/d$ 像素每弧度：$d=0.20$ m、$\theta=20^\circ$ 时约 $34$ 像素/弧度，$d=0.80$ m 时约 $8.6$ 像素/弧度。

**三者的比较。** 横向平移的灵敏度是 $f/d$；倾斜的灵敏度是 $fL\sin\theta/d$；深度的灵敏度是 $fL/d^2$。三者都随距离下降，但深度的指数最高，倾斜次之，横向最慢。倾斜的灵敏度还正比于 $\sin\theta$：**越正对相机，倾斜越难从图像中看出来**（这个一阶式要求 $\theta$ 不接近 $0$；$\theta\to0$ 时首项消失，灵敏度由 $y_i^2$ 的二阶项给出，见 G.2）。

| 参数 | 灵敏度 | $d=0.20$ m | $d=0.80$ m | 随距离 |
| --- | --- | --- | --- | --- |
| 横向平移 | $f/d$（px/m） | 4000 | 1000 | $1/d$ |
| 倾斜 | $fL\sin\theta/d$（px/rad） | 34（$\theta=20^\circ$） | 8.6 | $1/d$ |
| 深度 | $fL/d^2$（px/m） | 500 | 31 | $1/d^2$ |

比较上面第（2）（3）两段：倾斜 $\delta\theta$ 与深度平移 $w$ 对图像的作用都是"整体的上下伸缩/缩放"，只是前者是一边大一边小（梯形变化），后者是整体缩放。在一阶近似下，二者可以有相当大程度的重叠：让

$$
\frac{fL\sin\theta}{d}\,\delta\theta\approx\frac{fL}{d^2}\,w,
\qquad (G.7)
$$

得到

$$
w\approx d\sin\theta\,\delta\theta .
\qquad (G.8)
$$

一句话解释：在距离 $d$ 处、倾角 $\theta$ 时，把倾斜改变 $\delta\theta$（弧度），与把标签沿光轴平移 $d\sin\theta\,\delta\theta$，在一阶意义下对图像的作用相近。以 $d=0.5$ m、$\theta=20^\circ$、$\delta\theta=10^\circ=0.175$ 弧度为例：$w\approx0.5\times0.342\times0.175\approx0.03$ m，即 3 厘米。这个粗估只用了单一灵敏度比值，没做最小二乘平均；严格一阶代偿约为它的一半（下表）。

但这是近似，不是精确：倾斜造成的是一边近一边远的非均匀形变，深度平移是均匀缩放，二者只能在一阶上抵消。把四个角点、两个坐标方向全部放进最小二乘，可以算出最优的代偿量和代偿后的残余误差。

**严格的一阶代偿。** 设真实倾角为 $\theta_0$、深度为 $d$，把倾角改小 $\delta$，同时只调整沿光轴的平移 $w$，让四个角点的重投影误差最小。归一化像素坐标是

$$
X_i(\delta,w)=\frac{x_i}{y_i\sin(\theta_0-\delta)+d+w},
\qquad
Y_i(\delta,w)=\frac{y_i\cos(\theta_0-\delta)}{y_i\sin(\theta_0-\delta)+d+w}.
\qquad (G.9)
$$

在 $(\delta,w)=(0,0)$ 处求偏导（记 $c_0=\cos\theta_0$、$s_0=\sin\theta_0$）：

$$
\frac{\partial X_i}{\partial w}=-\frac{x_i}{(y_is_0+d)^2},\quad
\frac{\partial Y_i}{\partial w}=-\frac{y_ic_0}{(y_is_0+d)^2},\quad
\frac{\partial X_i}{\partial\delta}=\frac{x_iy_ic_0}{(y_is_0+d)^2},\quad
\frac{\partial Y_i}{\partial\delta}=\frac{y_i(y_i+ds_0)}{(y_is_0+d)^2}.
\qquad (G.10)
$$

按 $1/d$ 与 $1/d^2$ 展开：

$$
\frac{\partial X_i}{\partial w}\approx-\frac{x_i}{d^2},
\qquad
\frac{\partial Y_i}{\partial w}\approx-\frac{y_ic_0}{d^2},
\qquad
\frac{\partial X_i}{\partial\delta}\approx\frac{x_iy_ic_0}{d^2},
\qquad
\frac{\partial Y_i}{\partial\delta}\approx\frac{y_is_0}{d}+\frac{y_i^2\cos2\theta_0}{d^2}.
\qquad (G.11)
$$

每个角点的残差（相对于原来的像素）近似为

$$
\Delta X_i\approx\frac{\partial X_i}{\partial\delta}\delta+\frac{\partial X_i}{\partial w}w,
\qquad
\Delta Y_i\approx\frac{\partial Y_i}{\partial\delta}\delta+\frac{\partial Y_i}{\partial w}w .
\qquad (G.12)
$$

把这些残差平方求和（利用正方形角点的对称性：$\sum x_iy_i=0$，$\sum y_i^3=0$，$\sum x_i^2=\sum y_i^2=4L^2$，$\sum x_i^2y_i^2=\sum y_i^4=4L^4$）：

$$
\mathrm{SSE}(\delta,w)
=\sum_{i=1}^{4}\bigl[(\Delta X_i)^2+(\Delta Y_i)^2\bigr]
=\frac{4L^2}{d^4}\Bigl[w^2(1+c_0^2)-2\delta w\,d\,s_0c_0+\delta^2d^2s_0^2\Bigr]
+\frac{4L^4\delta^2(\cos^2 2\theta_0+\cos^2\theta_0)}{d^4}.
\qquad (G.13)
$$

最后一项与 $w$ 无关，不影响最优的 $w$。对 $w$ 求导并令其为零：

$$
2w(1+c_0^2)-2\delta\,d\,s_0c_0=0
\quad\Longrightarrow\quad
w^*=+\frac{d\,\delta\,s_0c_0}{1+c_0^2}.
\qquad (G.14)
$$

把 $w^*$ 代回并舍去相对量 $O(L^2/d^2)$ 的末项，得到残余的重投影误差（按 8 个坐标分量取均方根，单位像素）：

$$
\mathrm{RMS}^*=\frac{fL\,\delta\,s_0}{d\sqrt{2(1+c_0^2)}} .
\qquad (G.15)
$$

**命题 4.1（一阶代偿）.** 在倾角 $\theta_0$、深度 $d$ 的位姿附近，把倾角改小 $\delta$ 所引起的图像变化，可以用沿光轴的平移 $w^*$（式 (G.14)）代偿到只剩 $\mathrm{RMS}^*$（式 (G.15)）。$|w^*|\propto d\,\delta$，$\mathrm{RMS}^*\propto\delta\sin\theta_0/d$。符号约定：$w^*>0$ 表示把标签**推远**（$d$ 增大），它抵消的是倾角改小造成的图像放大。

| $d$ (m) | $\delta$ | $\lvert w^*\rvert$ 一阶 (cm) | $\lvert w^*\rvert$ 数值最优 (cm) | $\mathrm{RMS}^*$ 一阶 (px) | $\mathrm{RMS}^*$ 数值 (px) |
| --- | --- | --- | --- | --- | --- |
| 0.20 | 5° | 0.3 | 0.2 | 1.54 | 1.70 |
| 0.20 | 10° | 0.6 | 0.4 | 3.08 | 3.09 |
| 0.50 | 5° | 0.7 | 0.7 | 0.62 | 0.56 |
| 0.50 | 10° | 1.5 | 1.1 | 1.23 | 0.97 |
| 0.80 | 5° | 1.2 | 1.1 | 0.39 | 0.34 |
| 0.80 | 10° | 2.4 | 1.8 | 0.77 | 0.58 |
| 1.20 | 5° | 1.8 | 1.6 | 0.26 | 0.22 |
| 1.20 | 10° | 3.6 | 2.8 | 0.51 | 0.38 |

读法：一阶公式给出的代偿量随距离线性增长（$d$ 从 0.5 到 1.2 米，$|w^*|$ 从约 1 厘米到约 3 厘米），残余误差随距离反比下降。在 $d=0.20$ 米处公式与数值偏差较大，是因为那里 $\varepsilon=L/d=0.125$ 已经不算很小，一阶展开的适用条件变差；在 0.5–1.2 米范围内两者吻合得很好（偏差 10%–30%）。

> **这张表在说什么？** 在 1.2 米处，把姿态**故意改错 10°**，只需要把标签沿光轴挪 2.8 厘米，重投影误差就只有 0.38 像素——低于典型角点噪声（0.3–0.5 px）。**换句话说，在重投影误差眼里，"歪 10° + 错 3 厘米"与"完全正确"几乎无法区分。** 这就是"旋转和平移分不清"的严格版本：不是两者相等，而是存在一条两者可以互换的低洼谷。

![图 G.1　左：把倾角改小、只优化平移之后的重投影误差，距离越远曲线越低（越容易被噪声掩盖）。右：单次估计中倾斜角误差与深度误差同时出现（$\sigma=0.5$ px，$d=0.2$ 与 1.2 米对比）。](../apriltag-ipple-ambiguity/figures_5cm/fig3_coupling.png)

#### G.2 误差传播、蒙特卡洛与线性化的边界

上面的代偿说明"图像对某个参数组合不敏感"，现在把它换算成"噪声会让估计值偏离多远"。设线性化后的观测模型为

$$
\mathbf{y}\approx\mathbf{y}_0+J\,\Delta\mathbf{p}+\mathbf{n},
\qquad (G.16)
$$

其中 $\Delta\mathbf{p}$ 是参数误差，$J$ 是观测对参数的雅可比矩阵，$\mathbf{n}$ 是噪声向量。最小二乘解满足 $J^{\mathsf T}(\mathbf{y}-\mathbf{y}_0-J\Delta\mathbf{p})=0$，解出

$$
\Delta\mathbf{p}=(J^{\mathsf T}J)^{-1}J^{\mathsf T}(\mathbf{y}-\mathbf{y}_0).
\qquad (G.17)
$$

若噪声各分量独立、方差为 $\sigma^2$，参数误差的协方差是

$$
\operatorname{Cov}(\Delta\mathbf{p})=\sigma^2\,(J^{\mathsf T}J)^{-1}.
\qquad (G.18)
$$

$J^{\mathsf T}J$ 的特征值越小（对应方向越不敏感），该方向的方差越大。这正是"旋转与深度可以互相补偿"这一事实在统计上的后果：$J$ 在这个混合方向上接近线性相关，$(J^{\mathsf T}J)^{-1}$ 在这个方向上很大。

数值上（$d=.4$、$\theta=25^\circ$）有**两条**几乎同样弱的方向：6 参数 Jacobian 的两个最小奇异值为 30.70、32.04（一条是 tilt–depth 混合，另一条偏 yaw–roll）；$\theta=0$ 时两条都是 6.25。条件数还强烈依赖参数缩放：混合单位（rad, m）时 130.4，把平移按 $d$ 无量纲化后 52.2，列归一化后约 2.3。固定 $\theta=25^\circ$ 时，混合单位的 cond 随 $d=.2$–$1.2$ 从 129.6 变到 131.6（几乎不变）；真正随 $d$ 增长的是灵敏度倒数换算出的参数误差。

用前面的灵敏度公式可以估算三个量的误差量级（$\sigma$ 为角点噪声，四个角点独立平均会再降低约 $\sqrt{4}=2$ 倍）：

| 参数 | 误差量级 | 随距离的标度 |
| --- | --- | --- |
| 横向位置 | $\sigma_x\sim\dfrac{\sigma d}{2f}$ | $\propto d$ |
| 姿态（倾斜） | $\sigma_\theta\sim\dfrac{\sigma d}{2fL\sin\theta_0}$ | $\propto\dfrac{d}{\sin\theta_0}$ |
| 深度 | $\sigma_z\sim\dfrac{\sigma d^2}{4fL}$ | $\propto d^2$ |

这三条只是量级估算（$\sim$），系数并不精确：用真值处的 $(J^{\mathsf T}J)^{-1}$ 算（$\sigma=1$ px，$d=.4$ m，$\theta=20^\circ$），倾斜约 $2.2^\circ$（上式约 $1.7^\circ$），深度约 $3.9$ mm（上式约 $2.0$ mm，差约 2 倍）。$\sigma_\theta\propto1/\sin\theta_0$ 也只在 $\theta_0\gtrsim5^\circ$ 时成立：$\theta=0$ 时仍有来自 $y_i^2$ 项的有限灵敏度（$\sigma_\theta\approx9.2^\circ$/px，不是无穷）。

用蒙特卡洛（每个工况 200 次，$\sigma=0.5$ 像素）检验：

| 距离 $d$ | 真实倾角 | 姿态误差标准差 | 深度误差标准差 | 横向位移 P95 | 误差预测（姿态） | 误差预测（深度） |
| --- | --- | --- | --- | --- | --- | --- |
| 0.20 m | 10° | 0.73° | 0.03 cm | 0.1 cm | 0.84° | 0.025 cm |
| 0.20 m | 20° | 0.36° | 0.03 cm | 0.1 cm | 0.43° | 0.025 cm |
| 0.50 m | 10° | 2.00° | 0.17 cm | 0.5 cm | 2.1° | 0.16 cm |
| 0.50 m | 20° | 0.90° | 0.17 cm | 0.5 cm | 1.1° | 0.16 cm |
| 1.20 m | 10° | 3.53° | 1.03 cm | 3.3 cm | 5.0° | 0.90 cm |
| 1.20 m | 20° | 2.24° | 0.98 cm | 3.1 cm | 2.6° | 0.90 cm |

预测与实测在量级上一致（多数在 1.5 倍以内）。三条规律：

1. **深度误差随距离增长得最快（约 $d^2$）**，在 1.2 米处约 1 厘米；
2. **姿态误差随距离增长（约 $d/\sin\theta$）**，1.2 米处可达几度，越正对越严重；
3. **横向位置的误差增长最慢**，1.2 米处 P95 约 3 厘米。

误差传播公式以“代价函数在极小附近是一个碗”为前提。当第二极小存在、且它与真解之间的坎低于噪声时，估计值会在两个极小之间跳，或者沿接近平坦的方向滑很远，这时线性化失效。表中 $d=1.2$ m、$10^\circ$ 的姿态误差就是一例：预测 $5^\circ$、实测分布的标准差 $3.5^\circ$，且分布已经明显不是单峰；两者大小接近，不代表公式仍然适用。所以这些公式适合用来判断“误差的量级”，不适合当作精确的误差预测。

#### G.3 第二极小：阈值、完整表与临界距离

第三章说过：正交模型下两个候选都精确吻合；真实透视下第二个候选的 RMS 是 $G_{\rm cand}$。那重投影误差函数 $E(R,\mathbf t)$ 有没有第二个**局部极小**？先用无噪声数据做数值实验（LM）。

**结果不是「以第二候选为初值，局部优化停在原处」。** 在 $d=0.40$ m、倾斜 $25^\circ$ 的例子：

- 第一候选就是真解，RMS $=0$，$\nabla E=0$。
- 第二候选 RMS $=1.8748$ px，但**不是 $E$ 的驻点**：用左扰动 $(\delta\boldsymbol\omega,\delta\mathbf t)$ 算梯度（$E$ 取残差平方和），$\|\nabla E\|\approx289$。
- 以它为初值做 LM，会滑到另一个正深度局部极小：RMS $=1.8171$ px，旋转向量 $x\approx-22.599^\circ$，$\mathbf t=(0,-1.158\ \text{mm},403.644\ \text{mm})$；与真值姿态差 $47.6^\circ$、位置差 $3.82$ mm。该点 $J^{\mathsf T}J$ 正定（数值 Hessian 也正定）。

所以，候选的 $1.875$ px / $50^\circ$ 是「起点」的量，极小处是 $1.8171$ px / $47.6^\circ$。

**第二极小不是处处存在。** 用多初值 + 局部优化做数值二分，得到鞍结阈值（5 cm 基线，无噪声）：

- $\theta=20^\circ$：$d_c\approx0.279$ m。$d=0.20,0.25$ 时只有真值一个极小（IPPE 第二候选的 LM 直接回真值）；$d\ge0.30$ 才有第二极小。
- $\theta=25^\circ$：$d_c\approx0.220$ m。
- $d=0.40$ m：$\theta_c\approx14.1^\circ$（$14^\circ$ 没有，$15^\circ$ 有）。

这些阈值是数值二分的结果（见 check_local_minima.py），不是解析定理。

记第二极小的 RMS 为 $G_{\min}(d)$（只在该极小存在时有定义）；它比 $G_{\rm cand}$ 略小。实测（倾斜 $20^\circ$）：

| 距离 $d$ (m) | IPPE 第二候选 $G_{\rm cand}$ (px) | 第二极小存在？ | 第二极小 RMS $G_{\min}$ (px) | 坎 (px) | 中点平移 (cm) |
| --- | --- | --- | --- | --- | --- |
| 0.20 | 6.106 | 否 | — | — | — |
| 0.25 | 3.894 | 否 | — | — | — |
| 0.30 | 2.699 | 是 | 2.479 | 2.52 | 0.88 |
| 0.40 | 1.515 | 是 | 1.450 | 1.71 | 1.22 |
| 0.60 | 0.6725 | 是 | 0.660 | 1.06 | 1.85 |
| 0.80 | 0.3781 | 是 | 0.374 | 0.78 | 2.48 |
| 1.00 | 0.2419 | 是 | 0.240 | 0.62 | 3.10 |
| 1.20 | 0.1680 | 是 | 0.167 | 0.51 | 3.72 |

「坎」是沿「真解 → 第二极小」的旋转插值路径、每一步重新优化平移之后，重投影 RMS 的最大值；「中点平移」是路径中点处 $\mathbf t$ 相对真值的偏移。0.20/0.25 m 两行只有 IPPE 候选，没有第二极小：从这两个候选出发做 LM，都回到真值。

读法：从 $0.30$ m 起才有第二极小；距离越远，第二极小越浅、坎越矮。到 1.2 米时坎只有 0.51 像素，和典型角点噪声（0.3–0.5 像素）同量级。**一个被噪声推动的估计值，可以几乎不付代价地跨过这道坎。** 但在 $d\le0.25$ m 时，「两个极小」根本不存在，不能再这么讲。

当两个候选的误差差不多时，哪个先哪个后取决于噪声的具体取值；不同帧的噪声不同，「误差较小的那个是不是真解」就可能来回改变。用模拟测量（倾斜 $10^\circ$、$\sigma=0.4$ 像素、每个距离 300 次随机噪声；这里统计的是 **IPPE 候选**的误差排序，不涉及局部极小）：

| 距离 $d$ (m) | 歧义度（中位数） | 误差较小者不是真解的比例 | 两个候选姿态之差 |
| --- | --- | --- | --- |
| 0.30 | 0.14 | 0.00 | 20.8° |
| 0.50 | 0.33 | 0.06 | 21.6° |
| 0.70 | 0.49 | 0.20 | 22.6° |
| 0.80 | 0.55 | 0.26 | 23.1° |
| 1.00 | 0.63 | 0.34 | 24.4° |
| 1.20 | 0.69 | 0.38 | 25.8° |

**歧义度**的定义见正文式 (4.3)，取值在 $[0,1]$，越接近 1 越分不清。PhotonVision 建议歧义度超过 0.2 时直接丢弃这一帧的位姿。按这个标准，上表中 0.5 m 以后的数据都应当被丢弃或另作处理。

两个极小能被区分，前提是它们存在，且深浅差大于噪声造成的起伏。用 G.3 表中 $d=0.4$–$1.2$ m 的 $G_{\min}$ 拟合 $G_{\min}\approx c/d^2$，得 $c\approx0.238$ px·m²。粗略地令 $G_{\min}(d)\approx\sigma$：

$$
d^*\approx\sqrt{\frac{0.238}{\sigma}}\quad(\text{m}).
\qquad (G.19)
$$

代入不同噪声水平：$\sigma=0.2$ 像素时 $d^*\approx1.09$ m；$\sigma=0.3$ 时 0.89 m；$\sigma=0.4$ 时 0.77 m；$\sigma=0.5$ 时 0.69 m。也就是说，在这套相机和标签下，大约 **0.69–1.09 米以外**，两个极小在统计上已经分不清。 （这些 $d^*$ 都大于 $\theta=20^\circ$ 的存在阈值 $d_c\approx0.279$ m，用 $G_{\min}$ 才自洽。）

#### G.4 姿态差、双现象对照与长距离候选路径

第二个候选位姿与第一个的姿态相差约 $2\theta$，但位置只差毫米级。用无噪声数据验证（候选层面）：倾斜 $15^\circ$/$30^\circ$/$45^\circ$ 时，第二个候选位姿的位置误差分别是 0.2/0.4/0.6 厘米（$d=0.20$ m）、0.1/0.1/0.2 厘米（$d=0.50$ m）、0.0/0.1/0.1 厘米（$d=1.20$ m）。所以：

> **"选错分支"主要表现为姿态突然差 $2\theta$，位置几乎不动。**

如果实际系统里观察到的是**位置大幅漂移（米级）**，那就不能简单归因于"选错分支"，而要考虑角点检测外点、标定误差、以及迭代求解器在平坦代价函数上的逐帧漂移。

把第三章和第四章的分析整理成一张表。两类现象都来自同一个几何事实：平面标签在单目相机下能提供的"远近信息"很少；这个"少"的程度由 $\varepsilon=L/d$ 度量。

| | 第二局部极小存在（翻面） | 极小附近存在平坦方向（漂移） |
| --- | --- | --- |
| 表现 | 位姿在两个稳定值之间跳，姿态差约 $2\theta$ | 深度、姿态的估计随噪声偏移，位置可能偏差较大 |
| 何时出现 | 第二极小存在，且 $G_{\min}(d)$ 小于噪声 | 平坦方向的曲率小到噪声能推动估计值 |
| 随距离的变化 | $G_{\min}(d)\approx0.48fL^2/d^2$，随距离迅速减小 | 曲率随距离减小，误差随 $d$（姿态）或 $d^2$（深度）增长 |
| 如何判断 | 歧义度（两候选误差之比）、临界距离 $d^*$ | 重投影误差、残差分布、与运动先验的一致性 |

在真实数据里，两类现象常常同时存在：某一帧先因为噪声选错了分支（姿态跳变），然后在选中的分支附近又因为平坦方向而偏移（深度误差）。注意第二极小只在阈值内存在（§4.3）；太近、太正对时只剩一个极小，谈不上「选错分支」。由于二者由同一个比值控制，任何让 $\varepsilon$ 变小的操作（推远、换更小的标签、降低分辨率）都会同时加重两者。

**更远距离的候选路径剖面（候选层面，不是局部极小剖面）。** 用 20 cm 标签、2–8 m 距离（$\varepsilon$ 从 0.05 降到 0.0125；按 $\varepsilon$ 等价于 5 cm 标签的 0.5–2 m）做「沿真解 → 翻转**候选**插值、每步重拟合平移」的剖面实验（真实倾斜 $20^\circ$、无噪声；**仍是候选口径**）：

| 距离 | 真解 RMS | 翻转候选 RMS | 路径中点 RMS | 中点平移被牵动 |
| --- | --- | --- | --- | --- |
| 2 m | 0 | 0.97 px | 1.30 px | 6.2 cm |
| 4 m | 0 | 0.24 px | 0.62 px | 12.4 cm |
| 8 m | 0 | 0.06 px | **0.30 px** | 24.9 cm |

| | 翻面（离散双解） | 漂移（连续简并 + 噪声/外点） |
| --- | --- | --- |
| 位置 | 基本不动（毫米到厘米级） | 大幅乱飘，远距离可达分米级以上 |
| 姿态 | 在两个稳定值间反复跳（差约 $2\theta$） | 无固定第二值，整体发散 |
| 触发条件 | 正对 / 远距离时高频 | 随距离单调恶化 |
| 诊断指标 | 两解重投影误差比（歧义度 > 0.2 拒绝） | 距离/尺寸门控、角点质量、外点检查 |

#### G.5 工程接口、完整代码与复现步骤

OpenCV 里 `solvePnP` 默认用 `SOLVEPNP_ITERATIVE`（单应分解初始化 + Levenberg–Marquardt），**只返回一个候选**，在歧义区等于替你掷了一次硬币且不告诉你。要拿到两个候选，用 `solvePnPGeneric` 配合 `SOLVEPNP_IPPE`（共面点）或 `SOLVEPNP_IPPE_SQUARE`（方形标签特例）：

```python
# 标签边长 s = 0.05 m；IPPE_SQUARE 对四角点顺序有硬性约定：
# [-s/2, +s/2, 0] -> [+s/2, +s/2, 0] -> [+s/2, -s/2, 0] -> [-s/2, -s/2, 0]
obj = np.array([[-.025, .025, 0], [.025, .025, 0],
                [.025, -.025, 0], [-.025, -.025, 0]], dtype=np.float64)
ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(
    obj, corners_2d, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
print(errs)   # 两个候选的重投影误差，升序排列——但歧义区两者几乎一样低
```

角点顺序错则结果全错，这是新人最常踩的坑（OpenCV 与 AprilTag 原生库的角点顺序并不一致）。注意：IPPE 返回的第二候选**不是** $E$ 的驻点（§4.3）；要得到第二局部极小，还必须从候选出发再做 LM（G.5 的「最小闭环」第 4 步）。

IPPE 是解析解法：不迭代、直接算，摘要里说"因为 IPPE 是解析的，它既极快，又让我们能完整刻画该方法在退化、返回解个数、以及这些解的几何关系方面的性质"。它显式返回两个候选位姿、各自附重投影误差、按误差升序排序。作者 README 称方形特例比 OpenCV 默认 PnP 求解器快约 50–80 倍（"approximately 50 to 80 times faster"）。

顺带说一句：**AprilTag 官方库其实不用 IPPE。** 它的流程是"单应分解出初值 → 正交迭代精化 → `fix_pose_ambiguities` 显式构造第二个候选 → 返回误差较小者"（`apriltag_pose.c`）。殊途同归：两条路线不同（解析 vs 迭代），但都打算把第二个候选找出来——在部分 $(\theta,d)$ 区域它附近确实有第二个局部极小（§4.3），有资格谈"挑选"才成立。

要复现本章的数字，最小闭环是：

1. 给定真值位姿与内参，把四个角点投影成像素；
2. 给像素加独立高斯噪声（$\sigma$）；
3. 用 IPPE 解出两个候选；
4. 分别从两个候选出发，用 Levenberg–Marquardt 最小化式 (4.1)；若两条都回到同一极小，说明这个 $(\theta,d)$ 没有第二极小；
5. 记录（若存在的）两个极小值、候选误差、歧义度、以及"选中的解与真值的姿态差/位置差"；
6. 对每个距离重复几百次，统计选错频率与误差分布。

脚本与参数见附录 B。
