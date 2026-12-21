# 机器人定位老不好？快试试这个

> **写在前面**
>
> - 本文希望从比赛apriltag定位场景切入，从数学原理和数值计算出发，探究机器人定位漂移的原因。
> - 阅读本文几乎没有门槛，只需要了解矩阵的乘法和秩即可。超出它们的公式不重要。
> - 本文的关键语句是人工手打的，AI生成的部分也进行了尽量深入的沟通调整。祝您阅读愉快！
>
> **主要结论**
>
> 1. PnP问题：已知 $3x$ 个世界坐标与 $2x$ 个像素坐标，能不能唯一地反推出 6 个位姿数？
> 2. 从数学上讲，PnP问题在6个点以上（一般位置）可以通过DLT路线求解，在4点共面（一般位置）可以通过共面H路线求解。二者都可以得到唯一的合理解。
> 3. OpenCV 提供了PnP问题的求解函数`cv2.solvePnP()`。它先通过上述两条路径获取唯一合理解，再通过迭代器对解进行精化。
> 4. 实际问题中方程不一定相容，我们称重投影残差较小的位姿构成的连续区域为谷/分支。
> 5. 定位漂移的原因大概率出自迭代的过程。在同一个谷中，谷底梯度可能被噪声淹没。在不同的谷间，迭代器可能会选择错误的那个。二者都会带来定位漂移。

## 0 引言：定位抽风的机器人

在大一的小学期中，我和搭档@Tjz一起，参加了“信步杯”人工智能挑战赛。我们设计的关卡叫做“机器人直角转弯”，需要配备单目相机的机器人通过目视墙上有限的tag以定位自身，逐步行进到终点。

![图 0-1　“机器人直角转弯”关卡的手绘示意图：标有场地与通道尺寸、入口和出口、AprilTag、高墙、障碍块以及振动传感器等。](figures/v5/ch0_level_map.png)

（赞美伟大的关卡设计师！）

按理来说，这个过程并不会非常复杂：只需要识别出图像中的tag角点位置，然后和预设的地图信息一股脑输入求解函数，全程调库即可求出自己的位置和朝向。可日志里的定位结果时不时"抽风"。有时是跳到另一个姿态，有时则毫无规律地乱飘。那究竟是为啥呢？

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

1. **世界坐标系**：固连在地面，描述物体绝对位置的**右手系**。<!--原点放在标签中心，$x$ 轴沿标签一条边向右，$y$ 轴沿另一条边向上，$z$ 轴垂直标签表面、指向观察者。这样四个角点的坐标固定为 $(\pm L,\pm L,0)$，跟相机摆在哪里毫无关系。它回答：*标签长什么样、点与点的相对位置是什么。*（本文的世界系就取在标签处：原点在标签中心）-->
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

3. $P$ 和"相机内参 + 相机外参"有关。内参是一台相机的固有属性，预先标定即可获知；外参描述拍摄这张照片时的位姿，是我们需要求解的对象。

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

其中 $Z_c$ 是相机系深度（可见点 $Z_c>0$），$K$ 是内参矩阵，$R$ 和 $\mathbf t$ 是相机外参（世界系→相机系）：$\mathbf t$ 是世界原点在相机系中的坐标，相机光心在世界系中的位置是 $-R^{\mathsf T}\mathbf t$。记 $P=K[R\,|\,\mathbf t]$。

## 二、理想情形的分析：多个离散点

让我们回顾一下问题。我们：

- **有**标签上 $x$ 个点的世界坐标，每个点 3 个数，共 $3x$ 个。
- **有**这 $x$ 个点在图像上的像素坐标，每个点 2 个数，共 $2x$ 个。它们由检测算法给出，有噪声。
- **求**旋转 $R$（3 个自由度）与平移 $\mathbf{t}$（3 个自由度）。

于是问题可以写成一句很朴素的话：

> **已知 $3x$ 个世界坐标与 $2x$ 个像素坐标，能不能唯一地反推出 6 个位姿数？**

这类问题的标准名字是 **PnP**（Perspective-n-Point）：已知 $n$ 个点的三维坐标与二维投影，求物体的旋转与平移。这一章我们将会讨论**数据完全准确、相机内参已知**的理想情形，要回答的是：需要几个点？解有几个？

![图 2-1　PnP 问题示意：世界坐标系中的 3D 点及其像素投影；求把世界系变换到相机系的旋转 $R$ 与平移 $\mathbf t$。](figures/v5/ch2_pnp.jpg)

（本图只用来描绘场景，具体符号约定以我们的为准！！！）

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

回忆齐次方程的性质：1.齐次方程一定有零解。2.如果 $\mathbf h\ne0$ 是齐次方程的一个解，那么对任意 $c\ne0$，$c\mathbf h$ 也是解。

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
\qquad (2.7)
$$

记 $N=K^{-1}\hat P$，它的四列依次为 $\mathbf n_1,\mathbf n_2,\mathbf n_3,\mathbf n_4$。由式 (2.7)，

$$
N=K^{-1}\hat P
=\mu\begin{bmatrix}R&\mathbf t\end{bmatrix}
=\begin{bmatrix}\mathbf n_1&\mathbf n_2&\mathbf n_3&\mathbf n_4\end{bmatrix}.
\qquad (2.8)
$$

因为 $R$ 的三列都是单位向量，$\|\mathbf n_1\|=|\mu|$；$\mu$ 只有 $\pm\|\mathbf n_1\|$ 两个符号。取使 $\det[\mathbf n_1\ \mathbf n_2\ \mathbf n_3]/\mu=+1$ 的那个符号（另一符号给出 $\det R=-1$ 的反射，不属于 $SO(3)$），然后

$$
\mathbf r_1=\frac{\mathbf n_1}{\mu},\quad
\mathbf r_2=\frac{\mathbf n_2}{\mu},\quad
\mathbf r_3=\mathbf r_1\times\mathbf r_2,\quad
\mathbf t=\frac{\mathbf n_4}{\mu}.
\qquad (2.9)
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
\qquad (2.10)
$$

$P$ 的第三列被乘上 0 消掉，这就是为什么共面时无论加多少个点，$P$ 的第三列都定不出来。这个例子说明DLT在所有点共面时会失效。

但共面也不是死路：虽然 $P$ 定不出来，**平面上点到像素的映射**（单应矩阵 $H$）是能定出来的，而 $H$ 恰好包含了位姿的全部信息（除了那个正负号）。下面就从它出发。

> **单应矩阵** ：一个从平面到像素平面的射影变换，把平面点的齐次坐标 $(X,Y,1)^{\mathsf T}$ 直接映到像素的齐次坐标 $(u,v,1)^{\mathsf T}$，即 $(u,v,1)^{\mathsf T}\sim H(X,Y,1)^{\mathsf T}$。

#### 2.3.2 四个点、八个方程、八个自由度

> 以下分析方法和上文DLT基本一致，读者可以速通。

现在仿照 2.2.1 的 DLT 路线，把未知量从 $P$ 换成 $H$。对第 $i$ 个点，式 (2.10) 两边的齐次向量平行，叉积为零：

$$
\begin{pmatrix}u_i\\v_i\\1\end{pmatrix}\times\left(H\begin{pmatrix}X_i\\Y_i\\1\end{pmatrix}\right)=\mathbf{0}.
\qquad (2.11)
$$

和式 (2.4) 一样，这个向量方程只有两个独立分量。把这两个分量展开，得到

$$
\begin{aligned}
X_i\,H_{11}+Y_i\,H_{12}+H_{13}
&-u_i\bigl(X_i\,H_{31}+Y_i\,H_{32}+H_{33}\bigr)=0,\\
X_i\,H_{21}+Y_i\,H_{22}+H_{23}
&-v_i\bigl(X_i\,H_{31}+Y_i\,H_{32}+H_{33}\bigr)=0.
\end{aligned}
\qquad (2.12)
$$

把 $x$ 个点摞起来，记系数矩阵为 $A_H$，并记 $\operatorname{vec}(H)$ 为把 $H$ 的 9 个元素按行摞成的列向量，就有

$$
A_H\operatorname{vec}(H)=\mathbf{0},
\qquad
A_H\in\mathbb{R}^{2x\times9},
\qquad
\operatorname{vec}(H)\in\mathbb{R}^{9}.
\qquad (2.13)
$$

这和 2.2.2 的计数完全同型：真实位姿给出一个非零的 $H$，故 $\dim\ker A_H\ge1$；要“唯一”，就要求所有非零解只差一个系数，即 $\dim\ker A_H=1$，也就是 $\operatorname{rank}A_H=8$。每个点给 2 个方程，4 个点给 8 个方程，正好对上 $H$ 的 8 个自由度。并且对任意三点不共线、光心不在标签平面内的四个点，确实有 $\operatorname{rank}A_H=8$，于是 $H$ 唯一确定到非零尺度。

#### 2.3.3 从 $H$ 解出 $R$、$\mathbf t$

得到 $H$ 之后，就可以仿照 2.2.3 尝试分离出位姿的解。记求解得到的代表元为 $\hat H$，两边左乘 $K^{-1}$，并记

$$
M=K^{-1}\hat H
=\mu\begin{bmatrix}\mathbf c_1&\mathbf c_2&\mathbf t\end{bmatrix}
=\begin{bmatrix}\mathbf m_1&\mathbf m_2&\mathbf m_3\end{bmatrix},
\qquad \mu\ne0 .
\qquad (2.14)
$$

这里 $\mathbf m_1,\mathbf m_2,\mathbf m_3$ 是 $M$ 的三列。由于 $\mathbf c_1,\mathbf c_2$ 是旋转矩阵的前两列，它们都是单位向量且互相正交。于是

$$
\|\mathbf m_1\|=\|\mathbf m_2\|=|\mu|,
\qquad
\mathbf m_1^{\mathsf T}\mathbf m_2=0.
\qquad (2.15)
$$

由第一式，$\mu$ 只有 $\pm\|\mathbf m_1\|$ 两个候选。对每个候选，都可以按

$$
\mathbf c_1=\frac{\mathbf m_1}{\mu},\qquad
\mathbf c_2=\frac{\mathbf m_2}{\mu},\qquad
\mathbf c_3=\mathbf c_1\times\mathbf c_2,\qquad
\mathbf t=\frac{\mathbf m_3}{\mu}
\qquad (2.16)
$$

定出 $\mathbf c_1,\mathbf c_2,\mathbf c_3,\mathbf t$，把三列排成 $R=[\mathbf c_1\ \mathbf c_2\ \mathbf c_3]$，就得到一组 $(R,\mathbf t)$。

接下来考虑$\mu$的正负。先前的DLT中另一个尺度符号使 $\det R=-1$，被 $SO(3)$ 排除；现在 $H$ 里没有第三列，令 $\mu_+=\|\mathbf m_1\|$，把它代回式 (2.16) 得一组 $(\mathbf c_1,\mathbf c_2,\mathbf c_3,\mathbf t)$。令 $\mu_-=-\|\mathbf m_1\|$，代回式 (2.16) 得另一组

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
\qquad (2.17)
$$

到这里，所有代数解都找齐了：固定一个 $\hat H$ 后，单应关系恰有**两组**位姿解。这两组解的四个深度处处异号，因此至多一组在相机前方。另一方面，观测来自真实位姿，真实那一组四个深度全为正，另一组全为负。所以只需要按照“所有点在相机前方”（$q_{z,i}>0$）作为物理解的条件进行筛选，两组候选里**恰有一组**留下。

> **结论 2.2（共面H路线）.** 设$K$已知，不少于四个角点位于平面 $z=0$的一般位置。像素观测无噪声且来自真实位姿。则位姿解共有两组：
>
> $$
> \mathbf c_1'=-\mathbf c_1,\qquad
> \mathbf c_2'=-\mathbf c_2,\qquad
> \mathbf c_3'=\mathbf c_3,\qquad
> \mathbf t'=-\mathbf t.
> $$
>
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

由上可知，tag过少并不会导致多解，也不是我们定位抽风的罪魁祸首。我们怀疑错了！

### 2.5 其它边界

略过以下内容不会对我们的学习产生任何影响，**可以跳过**。

科学家们也讨论了其他工况下的PnP解。

| 类别 | 情形 | 正深度精确解 | 说明 |
| --- | --- | --- | --- |
| 少数点 | 3 点：P3P | 最多 4 个 | 最小问题，有限 $\ne$ 唯一；4 解可达 |
| 少数点 | 4 点，非共面 | generic 1；特殊最多 4（Hu & Wu 2002） | 反例 A 有 2 解；「不共面 + 无三点共线」仍不够 |
| 少数点 | 5 点，无三点共线 | generic 1；特殊最多 2（吴福朝、胡占义 2001） |  |
| 临界 | 4 点共面，其中三点共线 | 2（反例 B） | $A_H$ 秩 7，不能省「任意三点不共线」 |
| 临界 | 6 点，$\operatorname{rank}A<11$ | 可 2 解（如秩 10） | 必须 $\operatorname{rank}A=11$ 才唯一；反例 A 的 6 点扩展 |
| 边界 | 光心在标签平面内 | — | $A_H$ 秩 7，像点共线；本文不证唯一 |
| 整族 | 全部点共线 | 1 维连续解族 | 光心也在线上时 2 维 |
| 病态 | 近共线、近共面、近危险圆柱 | — | 条件数大，不是新的精确解 |
| 特殊 | 3 点 P3P 危险圆柱 | 重根 / 多解 | 对扰动敏感 |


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

## 三、错解基础：solvePnP() 的默认流程

之前讨论的是“这个问题能不能求”时的数学问题。现在我们要开始真正分析错解了。我们会先了解一点数学，随后学习`cv2.solvePnP()`的求解方法。 `cv2.solvePnP()`是实际工作的求解函数。我们必须了解它的行为，才能知道错解哪里来。

### 3.1 重投影误差、最小二乘与 RMS

前面两章都假设角点的像素坐标完全准确。真实相机并非如此：亚像素细化、标定和检测误差、轻微运动模糊，都会让角点位置在真值附近抖动。

有噪声以后，$2x$ 个投影方程一般不再相容：没有任何位姿能让它们同时精确成立，所以「解方程」不再是正确的问题。应当改为找一个位姿，使总的平方重投影误差最小。定义重投影误差为：每轮用当前位姿把全部 3D 点按内参和畸变模型投影到图像，与原始像素比较，计算得到的：

$$
E(R,\mathbf t)=\sum_{i=1}^{x}\left\|\pi(R\mathbf p_i+\mathbf t)-\begin{pmatrix}u_i\\v_i\end{pmatrix}\right\|^2 .
\qquad(3.1)
$$

这是非线性最小二乘，通常用 Levenberg–Marquardt（LM）一类迭代法来解。再定义**重投影 RMS** 为 $\mathrm{RMS}=\sqrt{E/(2x)}$（单位像素），后文数值计算会用。**我们希望它们小。**

### 3.2 局部极小、谷和分支

把 6 个位姿参数看成一个点，把重投影误差 $E$ 看成这个点上的“高度”，就得到一张误差地形图。我们称 $E$ 较小的连续区域为“谷”。定义下面几个词：

- **全局最小**：所有谷底里 $E$ 最低的那一个。
- **局部极小**：它的一个邻域内 $E$ 最低的位姿。
- **谷 / 分支**：从一个局部极小出发，沿着使 $E$ 不升高的连续路径走，能连成一片的区域。同一个谷/分支里的位姿是连续的，不是若干个离散候选。
- **同一分支内的其他点**：同一个谷里的其他点。它仍属于这条分支，只是不在谷底。
- **错误分支**：与真解所在谷不同的另一个谷；默认求解落到那里，称为“落入错误分支”。

### 3.3 `cv2.solvePnP()`的默认行为级流程

```Python
cv2.solvePnP(objectPoints, imagePoints, cameraMatrix,
distCoeffs[, rvec[, tvec[, useExtrinsicGuess[, flags]]]]
) ->
retval , rvec , tvec
```

默认流程可以概括为：

1. **去畸变与归一化。** `solvePnP`拿到点的*像素系坐标*`imagePoints`和*相机内参*`cameraMatrix`后，先把像素按内参和畸变系数去畸变，转换到归一化像平面。
2. **判断是否共面。** `solvePnP`拿到点的*世界系坐标*后，使用SVD，判断各点是否近似落在同一个平面上。
3. **共面路径：单应初值。** 假如各点近似共面，就按照2.3的路线，拿到唯一位姿解。
4. **非共面路径：DLT 初值。** 假如各点不近似共面，就按照2.2的路线，拿到唯一合理位姿解。
5. **局部迭代精化。** 把得到的位姿（旋转＋平移）交给迭代器，通过迭代降低总平方重投影误差。
6. **返回。** 把这一组解放进解列表并返回。

错解来自哪里呢？去畸变是无损的；无论共面还是非共面，（合理）位姿解也是唯一的。那么错解的主要原因，大概只能来自迭代了。直观地讲，迭代从起点开始寻找谷底。于是问题分成两问：**在一个谷里**，如果谷底太缓，噪声会把结果推得很远；**在整张误差地形上**，迭代在下降过程中，可能直接落进另一个谷。接下来两章分别讨论。

## 四、错解原因一：迭代可能收敛到同一分支内的其他点

### 4.1 直观理解平移-旋转简并

我们做个实验：眼睛目视前方，只关注你视线中央的附近。然后让我们来考虑两个过程：1.把你的头向右旋转一点，2.把你的头向右平移一点。

你可能会发现，二者的作用效果是相近的，都是感觉画面中的物体向左平移了一点。那我们还如何区分二者呢！对于机器人来说也是这样：求解时，二者的残差就会很接近，在噪声的影响下，也就难以将它们分开来。我称之为“平移-旋转简并”。

严谨地，AI给出了如下的思路。考虑「把倾角改小 $\delta$，同时沿光轴推远 $w$」这一种变化。在真解附近把投影函数局部线性化，可以计算，一阶最小二乘给出的最优推远量是（~~这个公式不重要~~）

$$
w^*=\frac{d\,\delta\,\sin\theta\cos\theta}{1+\cos^2\theta},
\qquad (4.1)
$$

其中 $d$ 是标签中心深度，$\theta$ 是倾角，$w^*>0$ 表示推远。以 $d=1.2$ m、$\theta=20^\circ$、$\delta=10^\circ$ 为例：$w^*\approx3.6$ cm，数值最优约 2.8 cm；此时重投影 RMS 只有 0.38 px，和典型噪声一个量级。换句话说，把倾角故意改错 $10^\circ$，只需把标签挪约 3 cm，图像就几乎一样了。倾斜造成的是「一边大、一边小」的梯形形变，改变深度造成的是整体缩放；二者在一阶上抵消了。

### 4.2 单谷的残差地形图

“平移–旋转简并”说明：在真解附近，可以小幅改变倾角并沿光轴推远，使重投影误差一阶上几乎不变（即使不考虑噪声）。我们接下来通过数值计算，看看谷的形状。

我们关心机器人的位置：**把相机光心放到某个位置、但允许自由调整朝向，能达到的最小重投影 RMS 是多少？** 把光心位置作为横纵坐标、该最小 RMS 作为颜色，就是一张“剖面残差”热力图；每个格点的最优朝向也一并求得，可以用小箭头表示。

> （这里取 $d=0.25$ m、$\theta=10^\circ$（这个参数下只有一个谷）。截面取世界系 $x_w=0$ 的竖直侧视平面：横轴 $z_w$、纵轴 $y_w$；标签中心和真值光心（约 $(0,-0.043,-0.246)$ m）都在该面内。）

![图 4-1　同一分支内的“其他点”：$d=0.25$ m、$\theta=10^\circ$，无噪声。横轴为世界系 $z_w$、纵轴为 $y_w$（$x_w=0$ 的竖直侧视截面）。每格颜色是固定该光心后、对朝向取最小得到的重投影 RMS；同时标出标签中心、真值光心的位置以及若干格点的最优朝向。低残差区连成一条与真值相连的谷。这是对朝向取最小的剖面残差，不是完整六维误差曲面的局部极小图；点上的光心位置是二维截面，不是完整三维位置。橙色小箭头为每格最优朝向的光轴。](figures/v5/ch4_within_basin_profile.png)

可以看到：低残差区是与真值相连的连续谷，谷底比较平坦。带噪声时，最小二乘的极小点可以沿着这条谷滑到“同一分支内的其他点”，**这就是定位漂移的第一个成因**。

> **结论4.1** 谷底的梯度被噪声淹没时，迭代可能会沿着谷偏移。这就是定位漂移的第一个成因。

## 五、错解原因二：迭代有概率收敛到错误分支

迭代从起点开始寻找谷底，迭代最怕的事故之一，就是收敛到局部最优而非全局最优。

其实我担心的就是这个啊！第四章的局部偏差，差得再多也是在一个连续的区域内，偏不到哪里去；可一旦收敛到错误分支，那就是一次大跳，跳到场外都是有可能的。（事实上当时确实飘到场外了，我看到直接瘫坐眩晕）

下面 5.1 以透视消失为例，在无噪声下通过数学推导证明透视消失时双解的存在，以此说明两个低RMS区是有可能的。5.2 同样在无噪声下，通过数值计算说明错误分支如何出现、如何随条件变化。在5.3中，我们通过有噪声的数值计算，看看迭代器是否有概率收敛到错误分支，已经选错的后果严重不严重。

> **关于“有概率”**：对同一组输入，默认 `solvePnP` 是确定性的：只有一个初值、一次局部 LM，没有随机重启。这里说“有概率”是指不同输入（不同噪声样本）之间：有的输入会让初值或误差面落入另一个局部极小。

### 5.1 错误分支来源举例：透视消失下的双解

第二章的结论是：只要点够多、不共面、数据精确，位姿就是唯一的。但机器人看到的是一块 5 cm 的平面标签，而且常常在 0.5 米以外——点共面，尺寸小。这一节说明：在这种情形下，图像里关于"深度方向"的信息会大幅度消失；把透视近似成"正交投影"之后，位姿**恰好有两个**。

在这一节，我们仍保持**数据完全准确、相机内参已知**，只是深度信息由于距离原因，出现了缺失。

这一节的关键词是**透视的强弱**，度量它的量是无量纲比值

$$
\varepsilon=\frac{L}{d}.
\qquad (5.1)
$$

$\varepsilon$ 越小，透视越弱，图像里能用来分辨远近的信息就越少。

#### 5.1.1 透视强度

我们如何看出物体离我们的远近（深度）？大家都知道，“近大远小”啊！tag的对边是两根长度相等的线段，放在不同的距离，在图像上的长度是不同的。而如果这个长度的差距变得难以分辨，那就可以认为透视强度太小，深度信息丢失了。

易得长为 $Length$、距离为 $Distance$ 的线段，在画面中占的像素是

$$
\ell:=\frac{f\,Length}{Distance}\quad(\text{像素}).
\qquad (5.2)
$$

其中 $f$ 是以像素为单位的焦距。下面取 $Length=2L$，设标签中心在 $(0,0,d)$，绕相机 $x$ 轴倾斜 $\theta$，四角为 $(x_i,y_i,0)$、$x_i,y_i=\pm L$，其中 $0\le\theta\le\pi/2$、$d>L\sin\theta$。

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
\qquad (5.3)
$$

倾斜越大、距离越远，它越小。本文参数下（$L=0.025$ m，$f=800$），把式 (5.3) 代入可得：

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

#### 5.1.2 透视消失问题求解

在 5.1.2 中，我们暂时丢掉噪声。希望求解的是：数据完全精确，只考虑深度信息丢失的影响，解是什么样的？

##### 5.1.2.1 列写方程

把式 (2.2) 分母里的 $q_{z,i}$ 用常数 $d$ 代替，即假设标签范围内深度恒定，得到**正交投影**模型：

$$
u_i=s\,(r_{11}x_i+r_{12}y_i+t_x)+c_u,
\qquad
v_i=s\,(r_{21}x_i+r_{22}y_i+t_y)+c_v,
\qquad s=\frac{f}{d},
\qquad (5.4)
$$

式 (5.4) 里出现七个未知量：

$$
s,\ r_{11},\ r_{12},\ r_{21},\ r_{22},\ t_x,\ t_y .
$$

$s$ 与 $d$ 由 $s=f/d$ 相连，二者只有一个是独立的；四个 $r_{jk}$ 也只是 $R$ 的一部分，不是任意四个数。暂且不管这些约束，式 (5.4) 本身对未知量是**非线性**的：每个 $r_{jk}$ 和 $t_x,t_y$ 都乘着同一个未知的 $s$。

##### 5.1.2.2 线性化并解出六个系数

把乘积当成新的未知量。令

$$
a_{11}=s r_{11},\quad a_{12}=s r_{12},\quad \tau_x=s t_x,
\qquad
a_{21}=s r_{21},\quad a_{22}=s r_{22},\quad \tau_y=s t_y,
\qquad (5.5)
$$

并记 $\hat u_i=u_i-c_u$、$\hat v_i=v_i-c_v$。式 (5.4) 就化为

$$
\hat u_i=a_{11}x_i+a_{12}y_i+\tau_x,
\qquad
\hat v_i=a_{21}x_i+a_{22}y_i+\tau_y,
\qquad i=1,\dots,4.
\qquad (5.6)
$$

这是关于 $a_{11},a_{12},\tau_x$ 和 $a_{21},a_{22},\tau_y$ 的**线性**方程组。四个角点给出 8 个方程，但系数矩阵的秩只有 6，所以这是一个超定方程组。由于使用了近似，即使无噪声，8 个方程一般也不相容；可以做最小二乘拟合，得到这 6 个系数的近似值。

##### 5.1.2.3 恢复 $s$、$B$ 和 $\mathbf t$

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
\qquad (5.7)
$$

这里 $\sigma_{\max}(C)$ 就是 $C$ 把单位向量拉长的最大倍数。求出 $s$ 后，把缩放除回去：

$$
B=\frac{C}{s},\qquad
t_x=\frac{\tau_x}{s},\qquad
t_y=\frac{\tau_y}{s},\qquad
t_z=d=\frac{f}{s}.
\qquad (5.8)
$$

于是 $s$、$B$、$t_x,t_y,d$ 都已求出。还剩的是：利用 $B$ 是旋转矩阵的一部分，把其余元素补出来。

##### 5.1.2.4 补全旋转矩阵

给定 $B$，希望把 $R$ 补成完整的旋转矩阵。记 $R$ 的前两行为

$$
\mathbf{r}_1=\begin{pmatrix}b_{11}\\b_{12}\\r_{13}\end{pmatrix},
\qquad
\mathbf{r}_2=\begin{pmatrix}b_{21}\\b_{22}\\r_{23}\end{pmatrix},
\qquad (5.9)
$$

其中 $r_{13},r_{23}$ 是待补的第三个分量。$R$ 是旋转矩阵，等价于它的三行是标准正交的。对前两行写出三个条件：

$$
b_{11}^2+b_{12}^2+r_{13}^2=1,
\qquad
b_{21}^2+b_{22}^2+r_{23}^2=1,
\qquad
b_{11}b_{21}+b_{12}b_{22}+r_{13}r_{23}=0 .
\qquad (5.10)
$$

令

$$
\alpha=\sqrt{1-b_{11}^2-b_{12}^2},
\qquad
\beta=b_{11}b_{21}+b_{12}b_{22}.
\qquad (5.11)
$$

当 $\alpha>0$ 时，第一式给出 $r_{13}=\pm\alpha$；第三式给出 $r_{23}=-\beta/r_{13}$；第二式是一个相容性条件（当 $B$ 确实来自某个旋转块时自动成立）。于是 $r_{13}$ 的两个符号给出两组解：

$$
(r_{13},r_{23})=\Bigl(\alpha,\,-\frac{\beta}{\alpha}\Bigr)
\quad\text{或}\quad
(r_{13},r_{23})=\Bigl(-\alpha,\,\frac{\beta}{\alpha}\Bigr).
\qquad (5.12)
$$

当 $\alpha=0$（即 $r_{13}=0$，例如绕 $x$ 轴倾斜的 $R_x(\theta)$）时，第一、三式只给出 $r_{13}=0$，第二式给出 $r_{23}=\pm\sqrt{1-b_{21}^2-b_{22}^2}$，一般仍是两组；只有 $B$ 本身正交（严格正对）时两支才合并。

则第三行由叉积 $\mathbf{r}_3=\mathbf{r}_1\times\mathbf{r}_2$ 唯一补出。

> **引理 5.1（补全引理）.** 设 $B$ 来自某个真实旋转矩阵的左上 $2\times2$ 块。记 $\mathbf{b}_1=(b_{11},b_{12})$、$\mathbf{b}_2=(b_{21},b_{22})$，则能补成完整旋转矩阵的 $(r_{13},r_{23})$ 一般有**两组**，分别是
>
> $$
> (r_{13},r_{23})=\Bigl(\alpha,\,-\frac{\beta}{\alpha}\Bigr)
> \quad\text{和}\quad
> (r_{13},r_{23})=\Bigl(-\alpha,\,\frac{\beta}{\alpha}\Bigr).
> $$
>
> 两组解只差把前两行的第三分量取相反数，第三行由叉积唯一补出。

##### 5.1.2.5 总结

深度信息丢失的影响，会带来双解，即两个候选位姿。透视消失是对远距离小标签的近似，是图像信息被噪声淹没情形的一种。**透视消失时双解的存在，说明了两个甚至更多低RMS区的存在是有可能的**。当然也要注意，深度信息丢失很可能并不是双谷的全部原因，这里的两个候选位姿也不一定是对应谷的最低点。

下面两图用 5.1 的数值示例展示这两个候选位姿：图 5-1 在相机系中看同一标签的两个候选朝向；图 5-2 把世界系固定，看同一台相机的两个候选位置和朝向。

![图 5-1　相机系中的侧视图（沿 $x_c$ 轴看）：对 5.1 的数值示例（$d=0.25$ m，$\theta=30^\circ$，$L=0.025$ m）的同一组像素角点，同一标签有两个候选朝向。蓝实线为候选 1（$R_x(+30^\circ)$），橙虚线为候选 2（$R_x(-30^\circ)$）；灰线是四个角点的视线，在这个视角下两两重合。方形标签被侧看成一条线段，不是两块标签。](figures/v5/ch5_dual_solution_camera.png)

![图 5-2　固定世界系：世界系原点在标签中心，标签（黑色粗线）不动；同一台相机有两个候选位姿。候选 $i$ 的光心为 $\mathbf o_i=-R_i^{\mathsf T}\mathbf t_i$、朝向为 $R_i^{\mathsf T}$（$i=1,2$，颜色与图 5-1 一致）。粗箭头为光轴 $z_{c,i}$，细箭头为相机 $y_{c,i}$ 轴；$x_{c,i}$ 与 $x_w$ 同向、垂直纸面向内。两候选光心相距 $0.249$ m，两候选光轴相差 $60^\circ$；半透明方块为相机示意。](figures/v5/ch5_dual_camera_world.png)

> **数值示例。** 取 $d=0.25$ m、$\theta=30^\circ$、$L=0.025$ m。按上述线性化与补全步骤，两个正交近似候选的旋转同为绕 $x$ 轴的 $\pm30^\circ$，平移都为 $(0,-1.083,249.375)$ mm；代回真实透视的逐坐标 RMS 分别约为 $2.49$ 与 $6.20$ px（都不是精确解）。图 5-1、5-2 画的也是这两个候选：蓝线是 $R_x(+30^\circ)$ 的候选，橙虚线是 $R_x(-30^\circ)$ 的候选。第二支（$R_x(-30^\circ)$）把初始位姿送进 LM 时，会滑到约 $R_x(-24.5^\circ)$、$\mathbf t=(0,-2.05,255.96)$ mm 的另一个局部极小；这个局部极小才是 5.2 要看的“错误分支”的落点。

### 5.2 错误分支的演化：单一条件变化下的残差（无噪声）

上一节我们举了个例子，证明了双谷甚至多谷存在的可能性。我们接下来通过数值计算，看看谷的形状。

还是和5.1一样的问题。

> 我们关心机器人的位置：**把相机光心放到某个位置、但允许自由调整朝向，能达到的最小重投影 RMS 是多少？** 把光心位置作为横纵坐标、该最小 RMS 作为颜色，就是一张“剖面残差”热力图；每个格点的最优朝向也一并求得，可以用小箭头表示。
>
> 下面固定 $d=0.25$ m，其余参数与 4.2 相同，**只改变倾角 $\theta$**，仍用“固定光心、对朝向取最小”的剖面残差热力图观察分支的出现。

![图 5-3　错误分支随倾角的出现（$d=0.25$ m，无噪声，$x_w=0$ 侧视截面）：(a) $\theta=10^\circ$，(b) $\theta=25^\circ$，(c) $\theta=30^\circ$。每格颜色是固定该处光心后、对朝向取最小得到的重投影 RMS；三张图共用色标。图内标出标签中心、真值光心，以及无噪声地形中的局部极小与最优朝向。$\theta=10^\circ$ 只有真解附近的一谷；$\theta=25^\circ$ 刚越过阈值（约 $22^\circ$），另一侧出现第二极小；$\theta=30^\circ$ 时两谷更明显。分支数按完整六维误差函数的局部极小计，不是按正交近似的两个形式解计；本图只说明谷底存在，不表示默认求解能到达它。](figures/v5/ch5_branch_evolution.png)

随着$\theta$的增大，两个分支开始显现。$\theta=10^\circ$ 时，低残差区只有真解附近的一谷；到了 $\theta=25^\circ$，真解一侧之外出现第二个局部极小；$\theta=30^\circ$ 时第二个极小与真解之间的姿态差更大。这么一看，双分支真的存在！

### 5.3 带噪声时落入错误分支的概率和后果

证明了有两个分支之后，还要看迭代有没有概率落入错误的分支。万一我们只是危言耸听，万一solvePnP()真的是好算法呢！具体的算法我们就不展开了（字面意义），总之我们计算了有多大的概率会落入错误分支，以及万一选错了定位会偏多远。

> 下面的 Monte Carlo 对**默认 `solvePnP`** 本身统计。取单标签四角点、统一参数；在每个 $(d,\theta)$ 格点，对每个像素坐标加独立高斯噪声（$\sigma=0.4$ px），做 $N=400$ 次独立试验并运行默认 `solvePnP`。对每个带噪样本，另用多初值在同一个误差面上找局部极小并聚类：若存在与真解所在谷明显分开（旋转差 $>10^\circ$）的另一极小，就把离真值较近的一谷认作正确支；默认结果若落在另一谷，记为“落入错误分支”。下文把满足这一“存在明确第二分支”判据的试验称为 clear 试验。**没有这种明确第二分支的格点留空（不适用），不把它记作 0 概率，也不把同谷内的漂移算成错支。** 有第二分支的格子里，颜色是落入错误分支的条件频率；颜色越亮，风险越高。
>
> 图 5-5 使用与图 5-4 相同的网格、噪声样本和错支判据：只看那些默认 solvePnP 落入错误分支的试验，计算默认解的光心到真值光心的欧氏距离，并取该格的中位数。为了不让少数样本决定结果，仍只给 clear 样本数 ≥40 的格子上色，且其中错支样本只有 1–19 次的格子用白点标出、不着色。
>
> 例如，$d=1.2$ m、$\theta=30^\circ$ 的 clear 样本中有 24% 落入错误分支，这些错支试验的光心位置偏移中位数约 120 cm；$d=0.8$ m、$\theta=10^\circ$ 则是 30%、约 29 cm。可见“多大概率错”与“错了偏多远”是两件事，不能互相替代。

![图 5-4　默认 `solvePnP` 在带噪数据上落入错误分支的概率（单标签，5 cm 标签，$f=800$，$\sigma=0.4$ px；$d=0.3$–$1.2$ m，$\theta=2^\circ$–$40^\circ$；每格 400 次，seed 由 $20261221+\mathrm{round}(1000d)+\mathrm{round}(\theta)$ 给出）。颜色为“存在明确第二局部极小（两极小旋转差 $>10^\circ$）”的试验中，默认结果落入离真值较远的那个极小的频率；浅灰格表示该格没有可区分的第二分支，不适用。它统计的是换到另一个谷，不包含同一谷内的漂移。白点表示该格 clear 样本少于 40/400，未着色，不应当作可靠概率。](figures/v5/ch5_wrong_branch_probability.png)



![图 5-5　选错分支带来的位置偏移：横纵坐标、网格、噪声和 Monte Carlo 样本均同图 5-4。对每个格点，在默认 solvePnP 落入错误分支的试验中，计算默认解的光心到真值光心的欧氏距离并取中位数；格内数字和色条单位为 cm。浅灰格表示无足够数据（clear 样本不足 40 或没有错支样本）；白点表示 clear≥40 但错支样本仅 1–19/400，未着色。它表示“选错后偏多远”，不是同一谷内漂移的大小。](figures/v5/ch5_wrong_branch_position_offset.png)

妈呀，原来有这么大概率落入错误分支！偏离的后果这么严重！总体上，距离越大、倾角越小、越靠近右下，落入错误分支的概率越大。距离越大、倾角越大、越靠近右上，搞错的后果就越严重。**迭代时选错分支，是定位漂移的第二个成因，后果更加严重。**

> **结论5.1** 多谷的情形是存在的。迭代器有概率收敛到错误分支。迭代时选错分支，是定位漂移的第二个成因，后果更加严重。

## 6 后日谈

### 6.1 总结

1. PnP问题：已知 $3x$ 个世界坐标与 $2x$ 个像素坐标，能不能唯一地反推出 6 个位姿数？
2. 从数学上讲，PnP问题在6个点以上（一般位置）可以通过DLT路线求解，在4点共面（一般位置）可以通过共面H路线求解。二者都可以得到唯一的合理解。
3. OpenCV 提供了PnP问题的求解函数`cv2.solvePnP()`。它先通过上述两条路径获取唯一合理解，再通过迭代器对解进行精化。
4. 实际问题中方程不一定相容，我们称重投影残差较小的位姿构成的连续区域为谷/分支。
5. 定位漂移的原因大概率出自迭代的过程。在同一个谷中，谷底梯度可能被噪声淹没。在不同的谷间，迭代器可能会选择错误的那个。二者都会带来定位漂移。

### 6.2 解决方案

经过一通努力，钉小呆终于和搭档找到了原因！那如何解决呢...？

#### 6.2.1 预防收敛到错误分支

我们使用了 `cv2.solvePnPGeneric(..., flags=cv2.SOLVEPNP_IPPE_SQUARE)`（一般共面点用 `cv2.SOLVEPNP_IPPE`）。它返回两个未经迭代精化的候选解，并按其内部重投影误差排序。尽管**未经证明**，大多数多谷情况下，在我们的场景中，其中一个落在并可以迭代到正确分支，一个落在并可以迭代到错误分支。

我们对这两个分支进行筛选。根据以下标准：1.标签一定要落在机器人相机朝向的前方。2.标签一定要在场地内部。3.我们持有机器人上次行动前的位置，可以计算两个候选解相比于上次位置的位移，这个位移必须是合理的（即符合标定数值）。

这样几乎就可以排除错误分支了。只需要从它开始稍作迭代，即可得到较为可信的位姿。

#### 6.2.2 多贴tag

多给tag，机器人用来定位的点就更多，计算重投影误差来精化位姿、削弱噪声影响的路径就更加可靠。

#### 6.2.3 自标定

标签的世界系坐标由手工测量给出，难免有偏差。可以通过拍摄实际照片进行自标定，以期减小偏差。具体的原理我们不展开，我也不会。

#### 6.2.4 多帧联合定位

我们上面都是单张图片定位。如果能够得到多张图片，并且知道这些图片之间比较精确的关系，那么就可以综合这些信息进行求解。

比如，机器人的头部旋转由舵机控制，是比较精确的。这样转头前后各拍一张，角度关系就是已知的。再如，对于更加高级的机器人，似乎也可以考虑在位移前后拍照，通过惯性导航等得到位移。

#### 6.2.5 帧剔除

假如多帧联合时各个帧对不上，也可以剔除离群的。

### 6.3 后记

我们的文章到这里就结束啦！感谢大家的阅读，敬请批评指正！

关于本文的更多内容，请见 https://github.com/Danieltoraji/eesast.

### 6.4 致谢

感谢为本文的撰写和发布提供支持的各位老师学长！

感谢比赛前老师和助教的指点和帮助，为本关卡的建设提出了宝贵的指导和建议。有时候我们开发到很晚，助教也经常会守在实验室，非常辛苦。

特别感谢搭档！在比赛中给出了各种有用有趣的解决方案，总是能把文档写得井井有条，总是把PPT做的非常出色。她承担了赛道搭建开发的大部分工作，在最后的比赛中也攻克了数个困难关卡。让我们把掌声送给她~

---

## 附录 参考文献与延伸阅读

### 平面位姿与二义性

1. T. Collins, A. Bartoli. Infinitesimal Plane-Based Pose Estimation. *International Journal of Computer Vision*, 109(3):252–286, 2014. DOI: 10.1007/s11263-014-0725-5.（IPPE；代码：https://github.com/tobycollins/IPPE ）
2. G. Schweighofer, A. Pinz. Robust Pose Estimation from a Planar Target. *IEEE TPAMI*, 28(12):2024–2030, 2006. DOI: 10.1109/TPAMI.2006.252.
3. D. Oberkampf, D. F. DeMenthon, L. S. Davis. Iterative Pose Estimation Using Coplanar Feature Points. *CVIU*, 63(3):495–511, 1996. DOI: 10.1006/cviu.1996.0037.
4. C.-P. Lu, G. D. Hager, E. Mjolsness. Fast and Globally Convergent Pose Estimation from Video Images. *IEEE TPAMI*, 22(6):610–622, 2000. DOI: 10.1109/34.862199.
5. O. Faugeras, F. Lustman. Motion and Structure from Motion in a Piecewise Planar Environment. *IJPRAI*, 2(3):485–508, 1988.

### PnP 与多视图几何

6. M. A. Fischler, R. C. Bolles. Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography. *Communications of the ACM*, 24(6):381–395, 1981.（P3P；最多 4 解）
7. R. M. Haralick, C.-N. Lee, K. Ottenberg, M. Nölle. Review and Analysis of Solutions of the Three Point Perspective Pose Estimation Problem. *IJCV*, 13(3):331–356, 1994.
8. R. Hartley, A. Zisserman. *Multiple View Geometry in Computer Vision*, 2nd ed. Cambridge University Press, 2004.（DLT、RQ 分解）
9. V. Lepetit, F. Moreno-Noguer, P. Fua. EPnP: An Accurate O(n) Solution to the PnP Problem. *IJCV*, 81(2):155–166, 2009.

###  简并结构（"漂移"的理论背景）

10. C. Tomasi, T. Kanade. Shape and Motion from Image Streams under Orthography: a Factorization Method. *IJCV*, 9(2):137–154, 1992.
11. P. N. Belhumeur, D. J. Kriegman, A. L. Yuille. The Bas-Relief Ambiguity. *IJCV*, 35(1):33–44, 1999.

### AprilTag 与工程实践

12. E. Olson. AprilTag: A Robust and Flexible Visual Fiducial System. *ICRA* 2011, pp. 3400–3407.
13. J. Wang, E. Olson. AprilTag 2: Efficient and Robust Fiducial Detection. *IROS* 2016. DOI: 10.1109/IROS.2016.7759617.
14. M. Krogius, A. Haggenmiller, E. Olson. Flexible Layouts for Fiducial Tags. *IROS* 2019. DOI: 10.1109/IROS40897.2019.8967787.
15. OpenCV `solvePnP` / `solvePnPGeneric` 文档：https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html
16. AprilTag 官方库（位姿部分源码 `apriltag_pose.c`）：https://github.com/AprilRobotics/apriltag
17. PhotonVision 3D Tracking（歧义度指标与 0.2 阈值）：https://docs.photonvision.org/en/latest/docs/apriltag-pipelines/3D-tracking.html
18. WPILib AprilTag 介绍（"2D to 3D Ambiguity" 小节）：https://docs.wpilib.org/en/stable/docs/software/vision-processing/apriltag/apriltag-intro.html
19. opencv/opencv#8813（ArUco 位姿歧义讨论）：https://github.com/opencv/opencv/issues/8813
20. Chief Delphi 排障帖：https://www.chiefdelphi.com/t/pose-estimation-degrades-when-the-camera-is-normal-to-the-apriltag-plane/514907

### 已知 K 的点数、解数与临界构型（补充）

21. Z. Y. Hu, F. C. Wu. A Note on the Number of Solutions of the Noncoplanar P4P Problem. *IEEE TPAMI*, 24(4):550–555, 2002. DOI: 10.1109/34.993561.（transformation-based 位姿解上界 4；distance-based 上界 5）
22. X.-S. Gao, J. Tang. On the Probability of the Number of Solutions for the P4P Problem. *Journal of Mathematical Imaging and Vision*, 25(1):79–86, 2006. DOI: 10.1007/s10851-006-5149-6.（P4P 以概率 1 唯一）
23. 吴福朝, 胡占义. 关于 P5P 问题的研究. 软件学报, 12(5):768–775, 2001.（无三点共线时 P5P 最多 2 解且可达）
24. X.-S. Gao, X.-R. Hou, J. Tang, H.-F. Cheng. Complete Solution Classification for the P3P Problem. *IEEE TPAMI*, 25(8):930–943, 2003. DOI: 10.1109/TPAMI.2003.1217599.
25. OpenCV 5.0.0 源码（本文按该标签核对 `solvePnP` 的返回与分支）：[solvepnp.cpp](https://github.com/opencv/opencv/blob/5.0.0/modules/geometry/src/solvepnp.cpp)、[calibration_base.cpp](https://github.com/opencv/opencv/blob/5.0.0/modules/geometry/src/calibration_base.cpp)、[ippe.cpp](https://github.com/opencv/opencv/blob/5.0.0/modules/geometry/src/ippe.cpp)、[fundam.cpp](https://github.com/opencv/opencv/blob/5.0.0/modules/geometry/src/fundam.cpp)、[pinhole.cpp](https://github.com/opencv/opencv/blob/5.0.0/modules/geometry/src/pinhole.cpp)、[levmarq.cpp](https://github.com/opencv/opencv/blob/5.0.0/modules/geometry/src/levmarq.cpp)、[3d.hpp](https://github.com/opencv/opencv/blob/5.0.0/modules/geometry/include/opencv2/geometry/3d.hpp)。
