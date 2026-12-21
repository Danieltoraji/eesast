# OpenCV 5.0.0 `cv::solvePnP` 默认模式：行为级源码审计

> task-1 · source-auditor · 2026-12-21
> 仓库：`research/opencv-5.0.0`（`git describe --tags --exact-match HEAD` = `5.0.0`；HEAD = `40738fb16ceddb5fb3fea747585f7ce6abb0605b`）
> 证据：`path:line` 相对仓库根，并附 GitHub 5.0.0 链接。**只审计，不改 article/**。
> 注：本报告引用的 article 行号为**修订前** v4（1479 行）；主线修订已写入 `article/6_articlev4.md`，见 `../solvePnP_default_mode_review.md`。
> 三分法：**源码事实**（直接读代码）/ **推论**（从源码公式在精确数据上可推，给复现）/ **待实验**（源码不能决定，须数值验证）。
> 复现脚本：`research/flow/branch_probe.py`（输出 `research/flow/branch_probe_output.txt`）。

## 0. 结论速览

1. C++ `cv::solvePnP` 默认 `useExtrinsicGuess=false, flags=SOLVEPNP_ITERATIVE(=0)`；Python `cv2.solvePnP` 同默认。它调用 `solvePnPGeneric`，只把返回的 `rvecs[0], tvecs[0]` 拷出；**不请求、不读取 `reprojectionError`**。默认 ITERATIVE 分支只生成 **1** 个解，所以“第 0 个”就是唯一解。
2. 默认路径：`solvePnP → solvePnPGeneric → findExtrinsicCameraParams2 → (undistortPoints) → (中心化+SVD 判平面) → findHomography → 由 H 构造 R,t → LevMarq（projectPoints 残差）`。**不调用 IPPE，不生成、不比较两个候选**。
3. 平面/非平面不是按点数分：对中心化点集的 scatter 矩阵做 SVD，`W[2]/W[1] < 1e-3` 走平面支；否则走非平面 DLT 支（该支 `CV_CheckGE(count,6,...)`）。`useExtrinsicGuess=true` 时两者都跳过，直接用给定 `rvec,tvec` 作 LM 初值，且此时允许 3 点。
4. 平面四点初值：`undistortPoints` → 中心化 + SVD 把平面转到 z≈0 → `findHomography`（method=0 的 DLT，固定 `h33=1`）→ 列范数归一 `h1,h2`、`t=2h3/(‖h1‖+‖h2‖)`、`h3=h1×h2` → `Rodrigues`（3×3→旋转向量；内部先 SVD 投影 `U·Vᵀ`）→ 回乘平面变换得 `R,t`。
5. t 的符号/尺度：列范数取正，加上 `H(2,2)=1`，使对齐系里平面中心深度 `t_z=2/(‖h1‖+‖h2‖)>0` → **隐含选中“质心正深度”那个单应分解支**。这不是按重投影误差比较，也不是“选 IPPE C1”。另一支（−H）是绕平面法向 180° 翻（`R'·diag(−1,−1,1), −t'`），**不是** IPPE 的 C2。无噪声、正深度的本文算例里，该初值数值上等于 IPPE C1（也等于真值）；带噪声时与 C1/C2 的对应关系源码不能决定（待实验）。
6. LevMarq 优化 6 元 `(rvec,tvec)`，残差 = **`projectPoints(..., cameraMatrix, distCoeffs)` − 原始（带畸变）图像点** 的 2N 个分量（能量 = SSE），**带畸变**；`max_iter=20`；参数更新是加法（`currentX+delta`），`setGeodesic(true)` 是 geodesic *acceleration* 二阶修正，**不是** SO(3) 流形参数化。
7. IPPE / IPPE_SQUARE：成功时返回 **2** 个候选；排序误差 `evalReprojError` 是 **RMS**（`sqrt(SSE/(2n))`，不是 SSE），但算在**去畸变归一化坐标**（`K=I`、无畸变）上；**不做 LM**、**不过滤负深度**、**不去重**；IPPE 内部 `CV_Error` 被 `solvePnPGeneric` 的 `catch (...)` 吞掉 → **0 个解**（`solvePnP` 返回 false）。
8. `solvePnPGeneric` 末尾的 `reprojectionError` 在**像素域**（带 `cameraMatrix`、`distCoeffs`）算 `norm(proj−img)/sqrt(2n)`；与 IPPE 内部分排序指标**同一代数定义、不同度量空间**。一般（fx≠fy 或有畸变）不保证两者排序一致。

## 1. 入口、默认参数与调用链

### 1.1 默认参数（C++ / Python）

C++ 声明（`modules/geometry/include/opencv2/geometry/3d.hpp:1040-1043`，[链接](https://github.com/opencv/opencv/blob/5.0.0/modules/geometry/include/opencv2/geometry/3d.hpp#L1040-L1043)）：

```cpp
CV_EXPORTS_W bool solvePnP( InputArray objectPoints, InputArray imagePoints,
                            InputArray cameraMatrix, InputArray distCoeffs,
                            OutputArray rvec, OutputArray tvec,
                            bool useExtrinsicGuess = false, int flags = SOLVEPNP_ITERATIVE );
```

`enum SolvePnPMethod`：`SOLVEPNP_ITERATIVE = 0`、`SOLVEPNP_EPNP = 1`、`SOLVEPNP_P3P = 2`、`SOLVEPNP_AP3P = 3`、`SOLVEPNP_IPPE = 4`、`SOLVEPNP_IPPE_SQUARE = 5`、`SOLVEPNP_SQPNP = 6`（`3d.hpp:384-404`，[链接](https://github.com/opencv/opencv/blob/5.0.0/modules/geometry/include/opencv2/geometry/3d.hpp#L384-L404)）。
`solvePnPGeneric` 的默认同样为 `useExtrinsicGuess=false, flags=SOLVEPNP_ITERATIVE`，且 `rvec,tvec` 是可选初值、`reprojectionError` 是可选输出（`3d.hpp:1275-1281`，[链接](https://github.com/opencv/opencv/blob/5.0.0/modules/geometry/include/opencv2/geometry/3d.hpp#L1275-L1281)）。

Python（本机 `cv2.__version__ == '5.0.0'` 的 docstring）：

```
solvePnP(objectPoints, imagePoints, cameraMatrix, distCoeffs[, rvec[, tvec[, useExtrinsicGuess[, flags]]]]) -> retval, rvec, tvec
solvePnPGeneric(objectPoints, imagePoints, cameraMatrix, distCoeffs[, rvecs[, tvecs[, useExtrinsicGuess[, flags[, rvec[, tvec[, reprojectionError]]]]]]]) -> retval, rvecs, tvecs, reprojectionError
```

即“自然默认调用” `cv2.solvePnP(obj, img, K, dist)` 走的就是 C++ 默认：`useExtrinsicGuess=false, flags=0`，输出 `(retval, rvec, tvec)`；`cv2.solvePnPGeneric` 的 Python 绑定**总是**把第 4 个 `reprojectionError` 一并返回（C++ 里才是可选的 `noArray()`）。

### 1.2 调用链（默认路径，全部为 5.0.0 源码）

```
cv::solvePnP                                              solvepnp.cpp:90-108
└─ cv::solvePnPGeneric                                    solvepnp.cpp:774-1068
   └─ flags == SOLVEPNP_ITERATIVE, useExtrinsicGuess=false
      └─ findExtrinsicCameraParams2                        calibration_base.cpp:1218-1429
         ├─ cv::undistortPoints                            pinhole.cpp:321-344 → 106-319
         ├─ mean / mulTransposed / SVDecomp                calibration_base.cpp:1270-1277
         ├─ cv::findHomography                             fundam.cpp:296-447
         │   └─ HomographyEstimatorCallback::runKernel     fundam.cpp:124-188
         │        ├─ 按轴归一化 → DLT 法方程 → cv::eigen     fundam.cpp:139-183
         │        └─ 反归一化 → h33=1                       fundam.cpp:184-186
         ├─ cv::Rodrigues  ×3                             calibration_base.cpp:121-370（调用在 1325,1326,1336）
         └─ cv::LevMarq::optimize                          levmarq.cpp:110-372
              └─ 回调 (lambda)                             calibration_base.cpp:1391-1422
                   └─ cv::projectPoints                    calibration_base.cpp:505-…
                        └─ 内部 Rodrigues + 畸变模型
   └─ [仅当 reprojectionError.needed()] projectPoints → RMSE   solvepnp.cpp:1020-1065
└─ 若 solutions>0：复制 rvecs[0], tvecs[0]                 solvepnp.cpp:99-105
```

### 1.3 `solvePnP` 包装层（`solvepnp.cpp:90-108`）

- 96-97：`int solutions = solvePnPGeneric(opoints, ipoints, cameraMatrix, distCoeffs, rvecs, tvecs, useExtrinsicGuess, (SolvePnPMethod)flags, rvec, tvec);` — 注意 `solvePnP` 的**输出** `rvec,tvec` 同时被当作 `solvePnPGeneric` 的初值形参传入；默认 `useExtrinsicGuess=false` 时它们被忽略，只有 `useExtrinsicGuess=true` 时才作为初值使用。且这里**没有**传 `reprojectionError` → 末尾 RMSE 块不执行。
- 99-105：`if (solutions > 0)` 时 `rdepth = rvec.empty() ? CV_64F : rvec.depth()`，把 `rvecs[0]`、`tvecs[0]` `convertTo` 到输出；**没有排序、没有重投影比较、没有重试**。默认调用输出深度 CV_64F。
- 107：`return solutions > 0;`。若 `solutions==0` 则输出未被拷贝并返回 false（默认 ITERATIVE 分支不会返回 0；只有非 ITERATIVE 的 IPPE 异常路径才可能）。

### 1.4 `solvePnPGeneric` 对默认 flags 的处理（`solvepnp.cpp:774-1068`）

- 783-786：`npoints = max(checkVector(3,...))`；断言：`npoints>=4`，或 `npoints==3 && flags==SOLVEPNP_ITERATIVE && useExtrinsicGuess`，或 `npoints>=3 && flags==SOLVEPNP_SQPNP`。
- 788-789：`opoints.reshape(3,npoints)`、`ipoints.reshape(2,npoints)`。
- **791-792**：`if( flags != SOLVEPNP_ITERATIVE ) useExtrinsicGuess = false;` → 非 ITERATIVE 的 flags 下，用户传的 `rvec,tvec` 初值一律被忽略。
- 794-805：`useExtrinsicGuess` 时检查 `_rvec,_tvec` 非空、3×1/1×3、CV_32F/CV_64F。
- 807-810：`cameraMatrix0`、`distCoeffs0` 转成 `Mat_<double>` 的 `cameraMatrix`、`distCoeffs`。
- 分支阶梯：813 EPNP；826 P3P/AP3P；**833 ITERATIVE**；852 IPPE；884 IPPE_SQUARE；956 SQPNP；964-966 其他 flags `CV_Error`。
- **833-851（默认进入）**：若 `useExtrinsicGuess` 取 `_rvec.getMat()/_tvec.getMat()`，否则 `rvec.create(3,1,CV_64FC1); tvec.create(3,1,CV_64FC1)`；调 `findExtrinsicCameraParams2(opoints, ipoints, cameraMatrix, distCoeffs, rvec, tvec, useExtrinsicGuess)`；然后 `vec_rvecs.push_back(rvec); vec_tvecs.push_back(tvec);` —— 只 push **一次**。
- 968-970：`solutions = (int)vec_rvecs.size()`（ITERATIVE 恒为 1）；972-1018：创建并填充 `_rvecs/_tvecs` 输出。
- 1020-1065：若 `reprojectionError.needed()`，对每个解用 `projectPoints(..., cameraMatrix, distCoeffs, ...)` 算像素 RMSE（§5.6）。`solvePnP` 调用时该 `needed()` 为 false → 不算。
- 1067：`return solutions;`。

## 2. 默认 ITERATIVE 分支：平面/非平面分流与 useExtrinsicGuess

### 2.1 前置断言与点数

- `solvePnPGeneric` 784-786 的断言（见 §1.4）：默认 `useExtrinsicGuess=false` 时 `npoints >= 4`；3 点只允许 `ITERATIVE + useExtrinsicGuess`；SQPNP 允许 3 点；其他 flags ≥4。
- `findExtrinsicCameraParams2` 1253：`CV_Assert((count >= 4) || (count == 3 && useExtrinsicGuess));` 注释说明 3 点无初值做 LM 不安全。
- 非平面支 1341：`CV_CheckGE(count, 6, "DLT algorithm needs at least 6 points ...")` → **非平面结构且 4、5 点，默认求解会抛异常**。

### 2.2 `useExtrinsicGuess` 分支的行为差别

| | `useExtrinsicGuess=false`（默认） | `useExtrinsicGuess=true` |
| --- | --- | --- |
| 初值来源 | `findExtrinsicCameraParams2` 内部：undistort → 判平面 → 单应分解 / 非平面 DLT | **直接用用户给的 `rvec,tvec`**（1263-1266 拷入 `param[0..5]`）；**不**做中心化/SVD/findHomography/DLT |
| 允许点数 | ≥4 | ≥3（1253；784） |
| 是否仍调 undistortPoints | 是（1257） | 是（1257，结果不再用于初值） |
| 之后 | 同样进入 LevMarq | 同样进入 LevMarq |
| 生效 flags | `iterative` | 仅 `iterative`；其他 flags 被 791-792 强置 false |

补充：`solvePnPGeneric` 在 `useExtrinsicGuess=true` 时要求 `_rvec/_tvec` 非空、3 元素、CV_32F/64F（794-805）；`solvePnP` 里用户把 `rvec,tvec` 当输入并作为输出接收。`findExtrinsicCameraParams2` 形参 `int useExtrinsicGuess`（`precomp.hpp:166`、`calibration_base.cpp:1221`）语义为 bool。

### 2.3 平面判据（只有 `useExtrinsicGuess=false` 才执行）

`calibration_base.cpp:1270-1280`：

```cpp
Scalar Mc = mean(matM);                       // 3D 质心
Mat _Mc( 1, 3, CV_64F, Mc.val );
matM = matM.reshape(1, count);
mulTransposed(matM, _MM, true, _Mc);          // _MM = Σ (M_i−Mc)(M_i−Mc)^T  (3×3)
SVDecomp(_MM, matW, noArray(), matV, SVD::MODIFY_A);
if( W[2]/W[1] < 1e-3 ) { /* planar */ } else { /* non-planar DLT */ }
```

- `_MM` 是 **未除以 count** 的 scatter 矩阵（`mulTransposed` 的 delta=`_Mc`，scale=1）。`W` 是它的 3 个奇异值（对称 PSD ⇒ 特征值）。**不是**“绝对残差”，而是 **W[2]/W[1] 的比值**（尺度不变）。(`1270-1280`, [链接](https://github.com/opencv/opencv/blob/5.0.0/modules/geometry/src/calibration_base.cpp#L1270-L1280))
- 本文算例（边长 0.05 m、z=0 的方角点）：`W = [2.5e-3, 2.5e-3, 0]`，比值 0 → 平面支。
- 同阈值的另一个判据 `isPlanarObjectPoints(…,1e-3)`（`solvepnp.cpp:58-82`）只在**调试构建**的 `CV_DbgAssert`（`solvepnp.cpp:854`，IPPE 分支）里用到；默认 ITERATIVE 分支用的是上面那段。

### 2.4 非平面支（简述，供分流完整性）

`1338-1384`：构造 `2·count × 12` 的 DLT 设计矩阵（由去畸变归一化点 `_mn` 与 3D 点 `M` 组成；`1352-1369`）→ `mulTransposed(matL, _LL, true)` → `SVDecomp(_LL)` 取最后一列 `LV + 11*12` 当 `[R|t]`（`1373`）→ `det(R)<0` 翻转（`1376-1377`）→ `sc=norm(R)`（`1378`）→ SVD `U Vᵀ` 投影回旋转（`1380-1381`）→ `t` 按 `norm(matR)/sc` 缩放（`1382`）→ `Rodrigues(matR,_r)`（`1383`）。然后同样进 LevMarq。

### 2.5 分流表（默认 `flags=ITERATIVE`）

| 条件 | 走向 |
| --- | --- |
| `useExtrinsicGuess=true` | 跳过全部初值计算：给定 `rvec,tvec` 直接进 LevMarq；允许 3 点 |
| `useExtrinsicGuess=false`, `W[2]/W[1] < 1e-3`, `count≥4` | 平面：SVD 对齐 → findHomography → 分解 → LevMarq |
| `useExtrinsicGuess=false`, `W[2]/W[1] >= 1e-3`, `count≥6` | 非平面 DLT → 投影 R → LevMarq |
| 非平面且 `count<6` | `CV_CheckGE` 抛异常（1341） |

## 3. 平面四点初值怎样产生（逐行）

### 3.1 去畸变、归一化（1257）

`undistortPoints(_m, _mn, matA, distCoeffs, Mat(), _Ar)`。

- `_m` 是原图像点转 CV_64F（1247-1250）；`_Ar` 在 1227/1231 初始化成 **单位阵**，整个函数里未再改 → 第 6 个实参（`P`，新相机矩阵）就是单位阵，**不给归一化坐标加任何额外线性变换**。
- `undistortPoints`（`pinhole.cpp:321-344` → `106-319`）：先 `x=(u−cx)/fx, y=(v−cy)/fy`（`198-200`）；有 `distCoeffs` 时做固定点去畸变，默认 `TermCriteria(MAX_ITER, 5, 0.01)`（`3d.hpp:2362`）→ **最多 5 次迭代**（`pinhole.cpp:222-296`）；无畸变时直接是归一化坐标。
- 结果 `_mn` 为去畸变、归一化的图像坐标，**只用于初值**；后面 LM 的残差用原始 `_m`（见 §3.6）。

### 3.2 中心化 + SVD 定平面（1270-1293、1298-1306）

`1270-1277` 已见：`Mc=mean(M)`、`_MM=Σ(M−Mc)(M−Mc)ᵀ`、`SVDecomp(_MM, W, …, matV)`；`matV` 是 **Vᵀ**（`SVDecomp` 第 4 参），其**行**是特征向量。`1280` 判平面。平面支内：

- `1284-1288`：`R_transform = matV`；若 `V[2]²+V[5]² < 1e-10`（前两个主轴已无 z 分量）→ `R_transform = I`。
- `1290-1291`：`det(R_transform)<0` → 整体乘 −1，保证 proper rotation。
- `1293`：`T_transform = −R_transform·Mc`（`gemm(..., GEMM_2_T)`）。
- `1298-1306`：`_Mxy = (R_transform·M + T_transform)` 的**前两维**（`dst[0],dst[1]`）→ `count×1 CV_64FC2`。

即：把点**中心化**、旋转到**主轴坐标系**，平面变 z≈0；后续只用其 (x,y)。（本文对称方形的 `W1=W2` 退化，SVD 数值上给 `R_transform=I`；这不影响最终位姿，因为最后 `R=matH·R_transform` 会乘回去。）

### 3.3 `findHomography` 得到什么（1308）

`Mat matH = findHomography(_Mxy, _mn);` 两参调用 → 默认 `method=0, ransacReprojThreshold=3, mask=noArray()`（`3d.hpp:793-796`，[链接](https://github.com/opencv/opencv/blob/5.0.0/modules/geometry/include/opencv2/geometry/3d.hpp#L793-L796)）。

- 在 `fundam.cpp:337-341`：`method==0 || npoints==4` → 直接 `HomographyEstimatorCallback::runKernel`：**4 点（且 method=0）不做 RANSAC，用全部点做 DLT**（对 npoints>4 的 method=0 也是全点 DLT）。
- `runKernel`（`fundam.cpp:124-188`）：x、y 分别按平均绝对偏差做 Hartley 式归一化（`139-167`）；构造 `9×9` 法方程 `LᵀL` 并 `eigen`（`169-183`，eigen 特征值降序，`_H0` 取第 9 行 `V[8]` = 最小特征值特征向量）；反归一化 `_H0 = invHnorm·H0·Hnorm2`（`184-185`）；`_H0.convertTo(_model, …, scaleFor(_H0(2,2)))` → **`h33=1`**（`186`；`scaleFor` 51-56：`|x|>FLT_EPSILON ? 1/x : 1`）。3d.hpp:786 文档亦说 h33 非零则归一为 1。
- 输入点在 findHomography 里被 `convertTo(m, CV_32F)`（`fundam.cpp:327`）→ 用 float 表示的坐标做 DLT；输出 H 为 CV_64F。
- **若 npoints>4 且 method=0**：DLT 后还会跑一轮 `LevMarq`（`fundam.cpp:351-430`，10 次迭代，H 的 9 个元素），并再次 `h33=1`；**本文 4 点不触发**。
- 失败（`result==false`）时 `H` 为空（`432-446`）；此时下一行 `checkRange(matH,true)` 对空 Mat 的行为未核对（可能直接走到 `matH.col(0)` 的前置断言）。当 H 非空但 `checkRange` 为 false（NaN/Inf 等）时，走 1330-1334 `setIdentity(matR); _t.setZero()` 的兜底（再 `Rodrigues`）→ LM 从 R=I,t=0 起步。

### 3.4 由 H 构造 R,t（1310-1336）——逐行

```cpp
double h1_norm = sqrt(h[0]^2 + h[3]^2 + h[6]^2);
double h2_norm = sqrt(h[1]^2 + h[4]^2 + h[7]^2);
_h1 *= 1./MAX(h1_norm, DBL_EPSILON);
_h2 *= 1./MAX(h2_norm, DBL_EPSILON);
_t = _h3 * (2./MAX(h1_norm + h2_norm, DBL_EPSILON));
_h1.cross(_h2).copyTo(_h3);
Rodrigues( matH, _r );  Rodrigues( _r, matH );
_t += matH*T_transform;
matR = matH * R_transform;
Rodrigues( matR, _r );
```

- `_h1,_h2,_h3` 是 `matH.col(0/1/2)` 的**视图**（`1312-1314`）；`h1_norm,h2_norm` 是原列的三维范数（`1317-1318`）；`_t` 是指向 `param[3..5]` 的 Mat 视图（1234）。
- 尺度：`t = h3·2/(‖h1‖+‖h2‖)`。精确数据 `‖h1‖=‖h2‖=s` ⇒ `t=h3/s`，即经典 H 分解的尺度。带噪 `n1≠n2` 时取两列范数的算术平均作尺度。
- 旋转：`h1,h2` 各自按正范数正常化 → 与 `h1×h2` 组成 3×3 矩阵 → `Rodrigues`。
- **`Rodrigues` 在这里做了什么**：第一次是 **3×3 矩阵 → 旋转向量**；其 3×3 分支先 `SVD::compute(R,W,U,Vt); R=U*Vt`（`calibration_base.cpp:239-240`）→ 这就是对非正交 `[h1,h2,h1×h2]` 的**最近旋转投影（SVD 正交化）**，然后 `acos` 提旋转向量；紧接着 `Rodrigues(_r,matH)` 是 **旋转向量 → 矩阵** 的往返，把 `matH` 变成严格正交的 R；最后 `Rodrigues(matR,_r)` 再把 `R·R_transform` 变成写入 `param[0..2]` 的初始 `rvec`。
- 之后 `_t += matH*T_transform`、`matR=matH*R_transform`（`1327-1328`）把平面对齐坐标系中的解并回原坐标：`R = R'·R_transform`，`t = t' + R'·T_transform`。
- **无任何深度符号检查 / 重投影误差比较 / 第二支生成**。`checkRange(matH,true)` 只查数值有限性（1310）。

### 3.5 这一选择的含义：正深度支（推论，附复现）

- 若精确数据 `H ∝ [r1 r2 t']`（平面对齐系），则 `H` 的归一化 `h33=1` 把整体尺度定为 `1/t'_z`；代码按正列范数归一会取 `λ>0` 的支 ⇒ **`t'_z=2/(h1_norm+h2_norm)>0`**。源码事实是“列范数取正 + h33=1”；“即正深度支”是代数推论。
- 另一支是 `−H` 的分解：`(R'·diag(−1,−1,1), −t')`（对齐系内绕 z 转 180°）。**它不是 IPPE 的 C2**：本文算例下它与初值旋转差 180°、平移差 0.800 m（=2d），而 IPPE C2 与初值差 50°、t 差 1.476 mm。复现见 `branch_probe.py` 输出。
- 无噪声、正深度的本文算例（θ=10°…40°）：初值与 IPPE C1 的 rvec 分量差 ≤2.5e-5°、平移差 ≤5e-8 m；与 C2 差 2θ、≤2.61e-3 m。**这是数值事实，不是源码保证**：两者同为精确解的同一真值。
- 带噪声时初值会落在哪里、是否总在 C1 一侧：**待实验**（task-3）。源码只保证该确定性公式，不保证“等价于 IPPE C1”。

### 3.6 LevMarq 做什么（1390-1428）

**参数**：`param[6] = [rvec(3); tvec(3)]`（1229-1239；`_r` 指 param[0..2]，`_t` 指 param[3..5]）。初值即 §3.4 的 `(rvec,tvec)`（或 `useExtrinsicGuess` 给的）。

**残差（lambda 1391-1422）**：

```cpp
err.create(errCount*2, 1);  err = err.reshape(2, errCount);
projectPoints(objpt, rv, tv, cameraMatrix, distCoeffs, err, dpdr, dpdt, ...);
err = err - imgpt;   err = err.reshape(1, 2*errCount);
```

- `imgpt = _m`：**原始图像点（含畸变）**；`objpt = matM` 原 3D 点；`cameraMatrix=matA`；`distCoeffs` 原样传入。
- 所以残差是：**`projectPoints(objectPoints, rvec, tvec, K, distCoeffs)` 的像素投影 − 原始图像点**，2N 个标量（逐点 (u,v) 交错）；用 `projectPoints` 的解析雅可比 `dpdr,dpdt`。**带畸变**（`projectPoints` 的 `k[0..]` 畸变模型，`calibration_base.cpp:599-613`、`782-…`），不是对去畸变点做残差。
- 能量：`energy = norm(bLong, NORM_L2SQR)`（`levmarq.cpp:623-633`）= SSE；与 RMS 只差 `sqrt(2N)` 常数 → 最小化同一目标。**未加权、无鲁棒核、无外点剔除**。

**求解器设置与终止**：

- 1223 `const int max_iter = 20;`；1424 `LevMarq solver(_param, callback, LevMarq::Settings().setMaxIterations(20).setGeodesic(true));`；1425 `solver.optimize();`。
- 其他设置取 `levmarq.cpp:48-68` 默认：`initialLambda=1e-4`、`stepNormTolerance=1e-6`、`relEnergyDeltaTolerance=1e-6`、`minGradientTolerance=1e-6`、`jacobiScaling=false`、`hGeo=1e-4`、`geoScale=0.5`。
- 循环里 `iter++` 在每次尝试（无论成功/λ 上调）后发生，`tooLong = iter >= maxIterations`（`levmarq.cpp:318-327`）→ **最多 20 次迭代尝试**（不是“一次迭代”）；成功下降时还要求满足四个收敛检查之一（`304-307`, `324-327`），或 λ 过大退出。
- **`setGeodesic(true)` 的含义**：它开启的是 geodesic **加速度**（`levmarq.cpp:229-256`：`currentOplusX(x*hGeo, geo=true)` 做二阶校正；`hGeo=1e-4, geoScale=0.5`），**不是** SO(3) 流形更新。`currentOplusX` 只是 `currentX + delta`（`levmarq.cpp:523-552`），参数就是 `rvec,tvec` 的欧氏向量；旋转由 `projectPoints` 里 `Rodrigues(rvec)` 转到 R。
- `solver.optimize()` 的返回 `Report` **不被使用**；`1427-1428` 无论成功与否都把 `_param[0..3)`、`[3..6)` 拷到 `rvec,tvec` 作为结果。**没有**边界约束、**没有**正深度/翻转检查。

之后 `solvePnPGeneric` 把这一组 push 一次（849-850）→ 默认 ITERATIVE **永远 1 个解**。

## 4. 默认路径是否调用 IPPE？是否比较候选？隐含选中哪个分解支？

### 4.1 源码事实：没有 IPPE 调用、没有候选枚举

- 默认 `flags==SOLVEPNP_ITERATIVE` 只进入 `solvepnp.cpp:833-851`：`findExtrinsicCameraParams2` + 两次 `push_back`。该块内**没有**任何 IPPE 调用、没有第二个解、没有误差比较、没有循环。
- `SOLVEPNP_IPPE` / `IPPE_SQUARE` 的调用在 `else if` 的 852-883、884-955 两个**不会进入**的分支里。
- 因而“默认路径会生成/比较两个候选”在源码层面**不成立**；`solvePnP` 的 `rvecs[0]` 是唯一的那一个。

### 4.2 隐含的单应分解支：规则与可证明程度

**可证明（直接读源码）**：

1. `findHomography` 返回 `h33=1` 的 H（`fundam.cpp:186`；`3d.hpp:786`）。
2. `1317-1322`：`h1,h2` 各除以**正**的列范数；`t=2h3/(‖h1‖+‖h2‖)`；`_h3=h1×h2`（`1323`）。
3. 因为此时 `h3=(h30,h31,1)`，所以**加平面变换前的 `t_z=2/(‖h1‖+‖h2‖)>0`**。
4. 没有任何重投影比较、深度检查、或对 `−H` 那支的尝试。

**推论**：精确数据下 H 的两个因子分解支为 `(R',t')` 与 `(R'·diag(−1,−1,1), −t')`；源码公式取的是 **两者中 `t'_z>0`（对齐系平面中心在相机前方）的一支**。更一般地，该规则是“**列范数取正 ⇒ 尺度 λ 取正**”的确定性闭式选择；当 n1≠n2 时 R 由 SVD 投影，谈不上严格两支，仍是唯一确定性结果。

**源码不能证明（待实验）**：

- 这个初值是否等于 IPPE 的 C1 或 C2（带噪时）；它只是“单应分解的正深度支”，与 IPPE 的“infinitesimal”两个候选**不是同一对**；
- 从它出发的 LM 是否落入由 C1 精化得到的同一局部极小；
- 噪声下它对应的分支何时翻向 C2 的盆地。

**数值复现（本审计，`branch_probe.py`）**：θ=0,10,20,25,30,40°，d=0.4，f=800，无畸变：初值 vs C1 rvec 差 ≤2.5e-5°；vs C2 = 2θ（20°…80°）；−H 支 = 180°、平移差 0.8 m（不是 C2）。

## 5. IPPE 与 IPPE_SQUARE 分支

### 5.1 入口、条件、点数

- **IPPE**：`solvepnp.cpp:852-883`。`CV_DbgAssert(isPlanarObjectPoints(opoints, 1e-3));`（854；`isPlanarObjectPoints` 58-82，仅调试构建/静态分析构建有效）→ `undistortPoints(ipoints, undistortedPoints, cameraMatrix, distCoeffs)`（856）→ `IPPE::PoseSolver poseSolver;` → `try { poseSolver.solveGeneric(opoints, undistortedPoints, rvec1,tvec1,reprojErr1, rvec2,tvec2,reprojErr2); if (reprojErr1<reprojErr2) push 1 then 2 else push 2 then 1; } catch (...) {}`。npoints≥4 由 784 的全局断言保证。
- **IPPE_SQUARE**：`solvepnp.cpp:884-955`。`CV_Assert(npoints == 4);`（886）→ 调试构建的角点关系检查（888-926，`#if !defined(NDEBUG) || defined(CV_STATIC_ANALYSIS)`：Z=0、Y0=Y1、Y2=Y3、X0=X3、X1=X2、X1=Y1、X3=Y3；**release 构建不检查**）→ `undistortPoints`（929）→ `poseSolver.solveSquare(...)`（936）→ 同上的 err 排序 push + `catch (...)`。
- 这两支里 `useExtrinsicGuess` 已被 791-792 强制为 false（传入的初值被忽略）。
- 文档承诺：IPPE（n≥4，共面）返回 2 解；IPPE_SQUARE（n=4）返回 2 解（`3d.hpp:1212-1214`）。
- 统一的角点/方形约定见 `3d.hpp:393-399` 与 `ippe.cpp:244-262`：`[−s/2,+s/2,0]`、`[+s/2,+s/2,0]`、`[+s/2,−s/2,0]`、`[−s/2,−s/2,0]`。

### 5.2 `solveGeneric` 的行为（`ippe.cpp:45-134`）

1. 输入：`_objectPoints`（3D，n≥4）与**已去畸变归一化的** `_imagePoints`（由外层 `undistortPoints` 得）；类型规范到 CV_64F。
2. `makeCanonicalObjectPoints`（117；实现 572-681）：点**质心平移到原点**，若不在 z=0 平面则用 3 点法/SVD 求旋转 R 把平面转到 z=0（649-666；不能转则 `CV_Error(StsNoConv)`，664-665）；得到 2D 规范化点与 4×4 `MmodelPoints2Canonical`。
3. `HomographyHO::homographyHO(canonicalObjPoints, _normalizedInputPoints, H)`（121；实现 983-1098）：带各向同性归一化的线性 homography 估计（`HomographyHO`；先 `normalizeDataIsotropic` 再线性求解），末尾 `H *= 1/H(2,2)`（1096-1097）。
4. `solveCanonicalForm`（125；实现 136-171）：由 H 在 (0,0) 的 Jacobian（j00,j01,j10,j11）与 v0=H(0,2),v1=H(1,2) → `computeRotations(...)`（164；实现 411-509）产生**两个旋转** R1,R2；`computeTranslation(...)`（169-170；实现 324-409）分别为每个旋转求平移（线性最小二乘 At=b）。
5. 把 canonical pose 乘回 `MmodelPoints2Canonical`（128-129），得到两个 4×4 `Ma,Mb`。
6. `solveGeneric` 顶层（45-74）：`sortPosesByReprojError(...)`（66）→ `rot2vec` 两 R（69-70）→ 拷两 t（72-73）→ 返回两个 rvec/tvec 与 err1,err2。

### 5.3 `solveSquare` 的行为（`ippe.cpp:173-242`）

1. 取前 4 个点的 (x,y)；`squareLength = ‖p1−p0‖`（188-211，来自点 0→1 的距离）。
2. `homographyFromSquarePoints(normalizedInputPoints, squareLength/2, H)`（226；实现 511-560）——用**解析式**直接从方形四角到归一化像点的 H（`det≈0` 时 `CV_Error`，553-555）。
3. `solveCanonicalForm(...)`（230）→ 两旋转、两平移（同上）。
4. `sortPosesByReprojError`（234）→ `rot2vec` → 填输出（237-241）。返回 **2 个**候选。

### 5.4 排序指标：RMS 还是 SSE？在哪一域？

- 计算函数 `PoseSolver::evalReprojError`（`ippe.cpp:683-715`）：
  - `rot2vec` 把 4×4 的 R 转 rvec；`Mat K = Mat::eye(3,3,CV_64F); Mat dist;`（690-691）
  - `projectPoints(_objectPoints, r, t, K, dist, projectedPoints)`（692）——**K=I、无畸变**；
  - 对 i=1..n：`err += dx*dx + dy*dy`（float 累加，712）；
  - **`err = sqrt(err / (2.0f * n))`**（714）。
  → 是 **RMS（每标量）**，不是 SSE。但输入 `_imagePoints` 是**去畸变归一化坐标**（`solvePnPGeneric` 在 856/929 已 `undistortPoints`），所以是“归一化平面坐标的 RMS”，不是像素 RMS。
- `sortPosesByReprojError`（717-739）：`erra<errb` 则 M1=Ma、err1=erra，否则 M1=Mb、err1=errb（**相等时 Mb 在前**）。
- `solvePnPGeneric` 在拿到 err1,err2 后又用 `if (reprojErr1 < reprojErr2)` 决定 push 顺序（IPPE: 865-880；SQUARE: 938-953）。由于 solveSquare/solveGeneric 返回的 err1≤err2，通常顺序一致；**若两者完全相等，solvePnPGeneric 的 else 支会先 push rvec2**（平局顺序与 sortPoses 相反，属源码的 tie 细节）。
- 内部 `reprojErr` **从不返回给调用者**；Python 的 `cv2.solvePnPGeneric` 第 4 个返回值是最终的 `reprojectionError`（像素域），不是这个归一化 err。

### 5.5 是否做 LM？是否过滤负深度/失败解？

- **不做 LM**：`ippe.cpp` 里没有 LevMarq / solvePnPRefine 调用；`solvePnPGeneric` 的 IPPE 两支也不做任何精化（只在 1020-1065 算末段 reprojectionError，不自适应）。要 LM 必须另调 `solvePnPRefineLM`（`solvepnp.cpp:621-773`）。
- **不过滤负深度**：`computeTranslation`（324-409）是线性最小二乘求 t，无 `t_z>0` 检查；`computeRotations` 对两个旋转都返回（411-509）；`sortPosesByReprojError` 只比 err。整个 IPPE 分支与 `solvePnPGeneric` 后段也没有 depth / cheirality 检查。**若某候选深度为负仍会返回并可因 err 小排第 0**。
- **不去重**：两个候选即使数值相同（如正对 θ=0 时）也返回 2 行（`branch_probe.py` 的 θ=0 行为 C2−C1≈0）。
- **失败路径**：`computeRotations` 的 `gamma2<0` / `gamma≈0`（458-464）、`homographyFromSquarePoints` 的 `det≈0`（553-555）、`makeCanonicalObjectPoints` 的“无法转到 z=0”（664-665）等都会 `CV_Error`；这些调用在 862-882 / 933-954 的 **`try {...} catch (...) {}`** 内 → 异常被吞，`vec_rvecs` 保持为空 → **solutions = 0** → `solvePnP` 返回 false（无 fallback）。`CV_Assert(npoints==4)`（886）在 try 外，会直接抛给调用者。

### 5.6 与 `solvePnPGeneric` 末尾 `reprojectionError` 的对比

`solvepnp.cpp:1048-1064`：

```cpp
for (size_t i = 0; i < vec_rvecs.size(); i++) {
    Mat projectedPoints;
    projectPoints(objectPoints, vec_rvecs[i], vec_tvecs[i], cameraMatrix, distCoeffs, projectedPoints);
    int nprojectedPoints = (int)projectedPoints.total();
    double rmse = norm(projectedPoints, imagePoints, NORM_L2) / sqrt(2*nprojectedPoints);
    ...
}
```

（`objectPoints`、`imagePoints` 均转换为 CV_64F；`cameraMatrix`、`distCoeffs` 为原输入。）

| | IPPE 内部 `evalReprojError`（排序用） | `solvePnPGeneric` 的 `reprojectionError` |
| --- | --- | --- |
| 点域 | **去畸变归一化**像点（undistortPoints 输出） | **原始像素**像点 |
| 投影 | `projectPoints` 用 **K=I**、**无畸变** | `projectPoints` 用 **cameraMatrix**、**distCoeffs** |
| 公式 | `sqrt(SSE/(2n))`，float 累加 | `norm(...NORM_L2)/sqrt(2n)` = 同一 RMS 定义，double |
| 用途 | 候选排序 | 可选输出；**不参与** solvePnP 选择，也不重排 |
| 是否同一口径 | **同一 RMS 公式、不同度量空间**；一般 K/dist 下数值不同，排序也不必一致 | |

- 本文设定（f=800 各向同性、无畸变）：像素 RMS = 800 × 归一化 RMS → 排序一致（这也是为何 `errs` 看似就是排序用的 err：候选 2 两者都约 1.8748）。但严格说 `errs` 是像素域值，不是 IPPE 内部 err。
- 若 fx≠fy 或有畸变，按内部归一化 err 排序得到的顺序**不保证**按返回 `reprojectionError` 升序；不能把二者当同一数。
- `solvePnP` 不请求 `reprojectionError`（见 §1.3）；即使调用 `solvePnPGeneric` 并请求它，也**不会**用它重新排序或在该输出上做筛选。

### 5.7 各分支汇总

| flags | 成功时解数 | 排序指标 | 分支内 LM | 负深度过滤 |
| --- | --- | --- | --- | --- |
| `SOLVEPNP_ITERATIVE`（默认） | 1（唯一） | 无（无比较） | 是（最多 20 次尝试） | 无 |
| `SOLVEPNP_IPPE` | 2（异常→0） | 归一化坐标 RMS | 否 | 无 |
| `SOLVEPNP_IPPE_SQUARE` | 2（异常→0） | 归一化坐标 RMS | 否 | 无 |

---

## 6. 6_articlev4.md §4.3.1 表述逐条核对（只列事实，不改文章）

审计文本：`article/6_articlev4.md:835-848` 的 §4.3.1；并顺带检查 `894-896`、`1452-1462` 的重复表述。

| # | 原文 / 行号 | 判定 | 事实与依据 |
| --- | --- | --- | --- |
| A1 | 839：`cv2.solvePnP` 是 `solvePnPGeneric` 的包装；只把第 0 个拷出来；一次调用只返回一组 R,t | ✅ 准确 | `solvepnp.cpp:96-107`：`solvePnP` 调 `solvePnPGeneric` 后 `if(solutions>0)` 只 `convertTo` `rvecs[0]/tvecs[0]`。默认 ITERATIVE 分支 `solutions==1`，故“第0个”是唯一解。 |
| A2 | 839：`solvePnP` 默认 `flags=SOLVEPNP_ITERATIVE` | ✅ 准确 | `3d.hpp:1040-1043` 默认实参；`SOLVEPNP_ITERATIVE=0`（`384-404`）；Python docstring 同（本机 cv2 5.0.0 复核）。同时默认 `useExtrinsicGuess=false`。 |
| A3 | 839：平面四点情形，`findExtrinsicCameraParams2` 先用一次单应分解得初值 | ✅ 准确但不完整 | 实际是：undistortPoints → 中心化+scatter SVD（`W2/W1<1e-3` 判平面）→ 主轴对齐 → `findHomography`（method=0 DLT、h33=1）→ 列范数归一/叉积/Rodrigues 投影 → 并回平面变换。省略了“先做中心化/SVD 对齐”和“按正列范数**隐含取正深度支**”这两点（不构成错误，但读者会低估“初值如何选支”）。依据：`calibration_base.cpp:1257-1336`。 |
| A4 | 839：再做一次 LM | ⚠️ 措辞需限定 | 是一轮 `LevMarq::optimize()`，`max_iter=20`（最多 20 次迭代尝试，含 λ 上调重试；`1223`、`1424-1425`、`levmarq.cpp:318-327`），不是“一次迭代”。残差 = 含 K、distCoeffs 的 projectPoints − 原始图像点；能量 SSE。 |
| A5 | 839：最后只压入这一个解；不调用 IPPE、不会尝试两个候选 | ✅ 准确 | ITERATIVE 分支 833-851 只 `push_back` 一次。无 IPPE 调用；无第二候选。补充：单应分解本身有一个**隐含**正深度符号支（§4.2），不是“比较后选”。 |
| A6 | 841：IPPE_SQUARE 分支调用 `solveSquare`，算出两个位姿 | ⚠️ 成功时 2 个；异常→0 | `ippe.cpp:173-242` 正常输出 2 个；求解内部 `CV_Error`（458-464、553-555、664-665）被 933-954 `catch(...)` 吞掉 → 0 个解；无去重、无负深度过滤。 |
| A7 | 841：按重投影 RMS 从小到大排序后返回 | ⚠️ 口径需限定（“是 RMS 不是 SSE”正确） | `ippe.cpp:714` 是 `sqrt(SSE/(2n))`；但算在**去畸变归一化坐标**（K=I，无畸变；692）；sort 在 717-739，且 938-953 又按 err1<err2 排。见 §5.4、§5.6。**不是**最终返回的 pixel `reprojectionError` 的排序（一般 K/dist 下可能不同）。 |
| A8 | 841：这里不做 LM 精化 | ✅ 准确 | IPPE 分支无 LM/Refine 调用；solvePnPGeneric 返回前也不精化。 |
| A9 | 841：`solvePnPGeneric` 末尾用 RMS 作为可选 `reprojectionError` 返回 | ✅ 准确（C++ 可选；Python 总是第 4 个输出） | `solvepnp.cpp:1020-1065`；`rmse = norm(proj, img, NORM_L2)/sqrt(2*n)`，**像素域**（用 cameraMatrix、distCoeffs）。`solvePnP` 从不请求。 |
| A10 | 843：`cv2.solvePnP` 即使传 `SOLVEPNP_IPPE_SQUARE` 仍只取第 0 个候选 | ✅ 准确 | `solvepnp.cpp:99-105`；第 0 个 = solvePnPGeneric 按 IPPE 归一化 err 排出的第一个（938-953）。 |
| A11 | 844：要两个局部极小需分别以两候选为初值再 LM（如 `solvePnPRefineLM`）；不在 IPPE 分支内 | ✅ 准确 | `solvepnp.cpp:621-773`；IPPE 分支无 LM。注：第二极小是否存在是另一回事（文中已述）。 |
| A12 | 894 / 1452：`solvePnPGeneric` 返回“两个候选及各自的重投影 RMS”、“按重投影 RMS 排好序” | ⚠️ 需区分两个 RMS | 返回的 `reprojectionError` 是像素域 RMS；IPPE 内部用于排序的是归一化域 RMS。本文无畸变、各向同性 f 时两者只差 800 倍、排序一致；一般情形不保证。 |
| A13 | 1461 注释：`errs` 两候选重投影误差，升序排列 | ✅ 本文设定成立 | 同上：只在 K=fI 无畸变时“按 errs 升序”与内部排序一致；本文确为 f=800 无畸变。 |
| A14 | 894：IPPE_SQUARE 对角点顺序有硬性要求 | ✅ 要求为真；但 5.0.0 只在 debug 校验 | `CV_DbgCheck` 在 888-926 的 `#if !defined(NDEBUG) || defined(CV_STATIC_ANALYSIS)` 内；release 不检查，错误顺序只会得到错误结果（`ippe.cpp:244-262` 的规范方形是硬约定）。 |
| A15 | 848 / 附录 D.25 引用（solvepnp.cpp、calibration_base.cpp、ippe.cpp） | ⚠️ 引用不全 | 初值还依赖 `fundam.cpp`（findHomography 及 h33=1）、`pinhole.cpp`（undistortPoints）、`levmarq.cpp`（LevMarq 20 次、geodesic 加速度）、`3d.hpp`（默认参数）。建议补。 |

### 6.1 判定小结

- **没有发现 §4.3.1 有“事实性错误”的句子**；它对默认 ITERATIVE 分支“单应分解→LM→只压入一个解、不调用 IPPE、不尝试两候选”的描述与源码一致，对 IPPE_SQUARE “两候选、按 RMS 降序、无 LM、wrapper 只取第 0 个”的描述也一致。
- **需限定的三处（“不准确/口径不清”）**：
  1. “按重投影 RMS 排序”——需写明是**去畸变归一化坐标（K=I、无畸变）的 RMS**；它不等于 `solvePnPGeneric` 返回的**像素域** `reprojectionError`（同公式，不同度量空间；本文 f=800 无畸变只是恰好差常数 800）。若读者把它当作同一个数，一般 K/畸变下会错。
  2. “再做一次 LM”——是“**一轮** LevMarq（max_iter=20，最多 20 次迭代尝试，含 λ 上调重试）”；不是一次迭代；残差**带畸变**，能量是 SSE。
  3. “算出两个位姿”——成功时 2；IPPE 内部异常被 catch → **0 个解**；不保证非负深度；不去重。
- **遗漏（不是错误，但影响理解）**：
  - 默认初值其实**隐含选了一个单应分解支**（正深度/正列范数支，由 `h33=1` + 列范数归一确定）；不是“任意初值”，也不是“选 IPPE C1”。
  - 默认 ITERATIVE 分支不考虑负深度、也不比较任何误差；`solvePnP` 不请求 `reprojectionError`。
  - `useExtrinsicGuess` 默认 false；true 时跳过全部初值（且只有 ITERATIVE 才可 true；允许 3 点）。
  - 非平面支需要 ≥6 点（`CV_CheckGE`）；平面/非平面由 `W[2]/W[1]<1e-3` 决定，而不是点数。
  - IPPE_SQUARE 的角点顺序校验只在 debug 构建（A14）。
  - “reprojectionError 可选”仅 C++ 成立；Python 的 `solvePnPGeneric` 总是返回第 4 个输出。
- **可直接保留**：A1、A2、A5、A8、A10、A11（以及本文设定下的 A13）。

### 6.2 若 lead 要最小改写 §4.3.1（建议措辞，未改文章）

- 839 的“先用一次单应分解得到一个初值”可补：“（先做 undistortPoints、中心化与 SVD 平面判定，`findHomography` 取 h33=1；列范数归一 + 叉积补第三列，经 Rodrigues 的 SVD 投影成旋转；该符号约定隐含取正深度支）”；“再做一次 LM”可写“再跑一轮 LevMarq（max_iter=20）；残差是带 K 与畸变的 projectPoints 重投影”。
- 841 的“按重投影 RMS 排序”可写“按去畸变归一化坐标下的重投影 RMS（`sqrt(SSE/(2n))`，K=I、无畸变）升序；`solvePnPGeneric` 末尾另用像素域（K、distCoeffs）的同一 RMS 公式给出可选的 `reprojectionError`，两者不是同一个数（本文 f=800 无畸变时只差常数倍）”。
- 841 的“算出两个位姿”可加“成功时；调用若 IPPE 内部求解抛错，异常被 catch，返回 0 个解”。
- 894/L1452 的“按重投影 RMS 排好序”与“各自的重投影 RMS”沿用上一条限定。

---

## 7. 仍需实验验证 / 源码不能决定

1. **带噪时默认初值对应 C1 还是 C2、还是都不是**：初值是“单应分解正深度支”，与 IPPE 的 infinitesimal 两候选不是同一对。无噪声、正深度、本文算例下与 C1 一致（rvec 分量差 ≤2.5e-5°）；带噪下需数值统计（task-3）。
2. **默认 `solvePnP` 的最终解是否等于 `solvePnPRefineLM(C1)`**：源码只显示默认走“初值→LevMarq”；是否落在 C1 的局部极小、与 M1 是否一致，需比较。
3. **噪声下“默认 solvePnP 选错率”是否等于“IPPE e1/e2 排序误选率”**：二者输入不同（单应初值 vs IPPE 两候选）、精化不同，不能由源码等同；task-3。
4. **畸变/各向异性 K 下，IPPE 内部分排序与最终 pixel reprojectionError 排序是否相同**：源码显示同一公式、不同域；预期可能不同，需构造反例确认。
5. **`−H` 分解支与 IPPE C2 的定量关系**：本文算例二者明显不同（180° vs 2θ）；源码无关联依据。
6. **退化/失败边界**：`W[1]=0` 时 `W[2]/W[1]` 的 NaN 比较（1280）→ 可能落到非平面（count<6 时 `CV_CheckGE` 抛错）；`findHomography` 失败（H 为空）、SVD 退化等极端输入的实际行为；IPPE tie 的排序细节（938 vs 723）。可做边界单测。
7. **默认分支在 ≥5 个共面点时 findHomography 的 10 次 LM 精化**（fundam.cpp:351-430）是否影响初值/结果（本文 4 点不触发）——只提示，正文未涉及。

---

## 8. 行为节点清单（供主代理画流程图；只写行为/条件，不写公式推导）

### 8.1 默认路径（`flags=SOLVEPNP_ITERATIVE`，`useExtrinsicGuess=false`）

- **D01** 入口：`cv::solvePnP` 默认参数（`useExtrinsicGuess=false`，`flags=SOLVEPNP_ITERATIVE=0`）。
- **D02** 转调 `solvePnPGeneric`：检查点数（默认需 n≥4），整形点列；`flags` 为 ITERATIVE 所以 `useExtrinsicGuess` 不变（仍 false）。
- **D03** 进入 ITERATIVE 分支：分配空 `rvec/tvec`，调 `findExtrinsicCameraParams2`。
- **D04** 图像点预处理：`undistortPoints` 去 K 并去畸变 → 归一化点（默认固定点迭代 ≤5 次）；原图像点保留给后面的残差。
- **D05** 中心化 + scatter 矩阵 SVD，得 W。
- **D06** 分支：`W[2]/W[1] < 1e-3`？
  - 是 → **D07 平面初值**：SVD 主轴对齐 → `findHomography`（DLT，h33=1）→ 列范数归一/叉积补全 → Rodrigues 正交投影 → 按正深度支合并回原坐标 → `rvec`（`matR → rvec`）
  - 否 → **D08 非平面初值**：n≥6？否→抛异常；是→DLT → SVD 投影 R → t → rvec
- **D09** LevMarq：6 参数 `(rvec,tvec)`；残差 = 带 K 和 distCoeffs 的 `projectPoints` − 原始图像点；能量 SSE；最多 20 次迭代尝试。
- **D10** 回写 `rvec,tvec` → `solvePnPGeneric` 压入唯一解并返回 `solutions=1`（未请求 reprojectionError → 不算）。
- **D11** `solvePnP` 复制 `rvecs[0], tvecs[0]` → 返回 true。
- 旁路 **D12**：`useExtrinsicGuess=true` → 跳过 D04-D08 的初值部分，直接用给定 `rvec,tvec`，允许 n≥3（仍进 D09）。
- 旁路 **D13**：`flags != ITERATIVE` → 其他分支；`useExtrinsicGuess` 被强制 false；`solvePnP` 仍只取第 0 个。

### 8.2 IPPE / IPPE_SQUARE 路径（非默认 flags）

- **I01** `flags==SOLVEPNP_IPPE`（n≥4，共面；仅 debug 断言）或 `flags==SOLVEPNP_IPPE_SQUARE`（必须 n==4）。
- **I02** `undistortPoints` → 去畸变归一化像点。
- **I03** `solveGeneric`：规范化对象点 → H → 规范化解（两旋转 + 两平移）。
- **I04** `solveSquare`：方形解析 H → 同上的两旋转/两平移。
- **I05** 对两候选 `evalReprojError`（K=I、无畸变、归一化坐标、RMS）升序排序。
- **I06** solvePnPGeneric 再按内部 err 比较决定 push 顺序 → 成功 2 个解。
- **I07** 异常路径：IPPE 内部 `CV_Error` 被 catch → 0 个解 → `solvePnP` 返回 false。
- **I08** 若请求：solvePnPGeneric 末尾按像素域（K+dist）RMSE 填 `reprojectionError`（不参与排序）。
- **I09** `solvePnP` 只取第 0 个候选（不比较两个、不曝光 reprojectionError）。

### 8.3 Mermaid 草稿（默认路径；另见 `flow_default.mmd`）

```mermaid
flowchart TD
    A["cv::solvePnP 默认参数<br/>useExtrinsicGuess=false, flags=SOLVEPNP_ITERATIVE"] --> B["solvePnPGeneric<br/>断言 n≥4；flags 非 ITERATIVE 才强置 guess=false"]
    B --> C{"flags == SOLVEPNP_ITERATIVE ?"}
    C -- 是 --> D["findExtrinsicCameraParams2<br/>undistortPoints → 归一化去畸变点"]
    D --> E{"useExtrinsicGuess ?"}
    E -- true --> F["用给定 rvec,tvec 作初值<br/>跳过初始化；允许 n≥3"]
    E -- false（默认） --> G{"W2/W1 < 1e-3 ?"}
    G -- 是（平面） --> H["中心化+SVD 主轴对齐 → findHomography DLT h33=1<br/>列范数取正 → 正深度支 → Rodrigues 投影"]
    G -- 否（非平面） --> I{"count ≥ 6 ?"}
    I -- 否 --> X["抛异常 CV_CheckGE"]
    I -- 是 --> J["DLT → SVD 投影 R → t"]
    H --> K["LevMarq：6 参数；带 K 与畸变的 projectPoints 残差；≤20 次尝试"]
    F --> K
    J --> K
    K --> L["唯一解 → solvePnPGeneric 返回 1<br/>（未请求 reprojectionError）"]
    L --> M["solvePnP 复制 rvecs[0], tvecs[0] → 返回 true"]
    C -- 否 --> N["其他 flags：EPNP/P3P/AP3P/IPPE/IPPE_SQUARE/SQPNP"]
    N --> O["solvePnP 仍只取第 0 个"]
```

（行号证据见正文 §1–§5；节点只描述行为/分支，不写数学。）





