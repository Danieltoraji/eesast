# 第四章 / 附录 G.5 中 OpenCV 相关论断的独立审查

- 任务：task-2（claim-auditor，独立审稿）
- 审查对象：`article/6_articlev4.md`（SHA-256 `ec439860107071b3a3f87390d2b0fc5614441ad7bc077babc6c68bfb1a076382`，97,002 B，2026-12-21 20:30:49）。**只把它当文章**；未改 `article/`。
- 源码：`research/opencv-5.0.0`，`git log -1` = `40738fb16ceddb5fb3fea747585f7ce6abb0605b`（tag `5.0.0`，grafted）；文中提到的 `solvepnp.cpp`、`calibration_base.cpp`、`ippe.cpp` 在 5.0.0 里位于 `modules/geometry/src/`。
- 运行环境：Windows；Python 3.13.14；NumPy 2.5.2；`cv2.__version__ == '5.0.0'`（opencv-python，官方 build）。
- 行号约定：`6_articlev4.md` 的行号；源码一律写 `文件:行`（文件均在 `research/opencv-5.0.0/modules/geometry/` 下）。
- 注：本报告行号与哈希均为**修订前快照**（97,002 B，1479 行）；lead 已按建议修订 `article/6_articlev4.md`，逐项见 `../solvePnP_default_mode_review.md`。
- 所有自做实验的脚本/数据在 `research/audit/`（`probe_*.py`、`mc_th*.npz`、`probe_default_mc3.json`），可重跑。

**判定用语**：正确 / 部分正确 / 错误 / 证据不足。部分正确包括：结论方向对但机制说错、scope 内成立但一般化过头、或者漏了会影响结论的边界条件。

> **Lead 校正（源核对）**：4 点平面时 `findHomography` 只走 `runKernel`（`fundam.cpp:337-341`），**没有**内部 H 的 LM；该 LM 的条件是 `result && npoints>4 && method!=RHO`（`fundam.cpp:351-430`）。本文件中凡旧写“findHomography 内部 LM”者已按此校正为 `npoints>4` 才触发。

---

## 0. 一句话结论与最重要的发现

1. **默认 `cv2.solvePnP` 不按两个 IPPE 候选的 RMS 排序来选。** 默认 `flags=SOLVEPNP_ITERATIVE` 只走 `findExtrinsicCameraParams2`：它自己算一个单应初值（不是 IPPE 的候选），做一次 LevMarq，然后压入一个解（`solvepnp.cpp:833-851`；`calibration_base.cpp:1218-1429`）。没有候选列表、没有 RMS 比较。RMS 排序只发生在显式 `flags=SOLVEPNP_IPPE / IPPE_SQUARE` 的分支里（`ippe.cpp:66,234`；`solvepnp.cpp:938-953`）。
2. **4.3.2 / 图 4-4 / G.3 / G.4 的“翻转率 / 误选率”是 IPPE 候选口径的统计，不是默认 solvePnP 的出错率。** 定义写在 `article/plot_ch4_risk_map.py:114-135`：`good = argmin(rot_angle(R_i, R_true))`，若 `es[good] - es[bad] > 0` 记一次 flip。它只用 `solvePnPGeneric(IPPE_SQUARE)` 的 `errs`；整个脚本没有调用 `cv2.solvePnP`。
3. **不能把两者等同。** 默认 solvePnP 没有“两候选 → 按 RMS 选第 0 个”这一步；它从单应初值出发 LM，落到哪个谷就是哪个谷。数值上二者在本文采样点上又**很接近**（因为默认初值几乎总与 IPPE 的 C1 同支）：N=1500/点的 MC 里，在“两条明确分得开的极小”子样本上，IPPE flip 与“默认落错谷”一致率 99.65%，但仍有 20/5648 次不一致。**而且“候选差”不是“极小差”**：θ=2°,d=1.2 的无噪声候选只差 4°/0.084 m（正文引的 47% 翻转就是这个口径），但带噪 N=1000 时两候选中位差 22.9°/0.472 m，LM 后两极小中位差 22.1°/0.455 m；此时默认旋转误差中位 11.7°，aD>15° 只有 16.9% 而 flip=47.3%。**IPPE flip 可以当“默认落错谷”的近似代理，不能当“默认 solvePnP 的选错概率”的定义或直接引用；4°/0.084 m 也不能拿来论证“翻得多但损失小”。**
4. **默认路径的初值不来自 IPPE。** 它来自 `findExtrinsicCameraParams2` 自己的平面初值：点集 SVD 平面化 → `findHomography`（method=0 全点；npoints>4 时内部还会对 H 做 LM，本文 4 点不触发）→ 列归一化 + `h3 = h1×h2` → `Rodrigues` 投影成旋转 → LevMarq（max_iter=20, geodesic）。无噪声时这个初值就是真解（= IPPE 的 C1）；带噪 1400 次试验里 1395 次（99.6%）它离 C1 更近，且默认落点约 99.6% 跟随 C1 的极小。**这是数值对应，不是源码里的“选 C1”。**
5. **默认路径漏写了其它正常/错误分支**：非平面 DLT（`W[2]/W[1] >= 1e-3`，≥6 点，5 点会抛异常）、`useExtrinsicGuess=true`（跳过初值、允许 3 点、对非 ITERATIVE flag 被强制忽略）、`findHomography` 在 >4 点时的内部 LM、`checkRange` 失败退路（R=I, t=0，不报错）、IPPE 分支 `try{...}catch(...){}` 吞异常 → 0 解。
6. **“IPPE 显式返回两个候选位姿”不总成立（OpenCV 5.0.0 实测）**：本文 740 格（37 距离 × 20 倾角）无噪声网格上，`IPPE_SQUARE` 有 30 格返回两个 NaN 候选（errs 全 NaN），`IPPE` 有 27 格；e.g. θ=2°, d=0.95。`solvePnPGeneric` 只 catch 异常、不查 NaN，排序比较对 NaN 为 false，最终 `solvePnP` 会返回 True + NaN 位姿。文章自己的图脚本靠 `solve_candidates()` 的重试/缩放兜底（`plot_ch4_risk_map.py:48-83`）才避开，正文与 G.5 的代码没交待。
7. **其它**：`有噪声时…两个候选也各自重新拟合了数据`（L873）是错的——IPPE 用一个 H 解析地给出两候选，没有逐候选重拟合；`G_cand<σ 的格点翻转率最低也有 5%` 与 CSV 不符（实际最低 6.5%；5.25% 那格 θ=10°,d=.5 的 G_cand=0.491>0.4）；`G_cand>σ…没有一个超过 20%` 的实测上限是 14.5%。

---

## 1. 特别回答：默认 solvePnP 与 IPPE 候选是什么关系

### 1.1 默认 solvePnP 的源码执行链（planar, 4 pts, useExtrinsicGuess=false）

1. `cv2.solvePnP(...)` 的 C++ 声明默认 `useExtrinsicGuess=false, flags=SOLVEPNP_ITERATIVE`（`3d.hpp:1040-1043`）。
2. `solvePnP` 调 `solvePnPGeneric`（`solvepnp.cpp:97`）；有解时只把 `rvecs[0], tvecs[0]` 拷出（`solvepnp.cpp:99-105`），返回 `solutions > 0`（107）。`solvePnP` 没有 `reprojectionError` 出口，也不返回解的个数。
3. `solvePnPGeneric` 的 `SOLVEPNP_ITERATIVE` 分支（`solvepnp.cpp:833-851`）：分配 1 个 rvec/tvec，调 `findExtrinsicCameraParams2(...)`（847-848），`push_back` 一次（849-850）。**没有 IPPE 调用、没有第二个候选、没有 RMS 比较。**
4. `findExtrinsicCameraParams2`（`calibration_base.cpp:1218-1429`）在 `useExtrinsicGuess=false` 时：
   - 先 `undistortPoints(..., _Ar=identity)` 得归一化像点（1257）；
   - 用点集协方差 SVD 判断平面：`W[2]/W[1] < 1e-3` 走平面分支（1270-1280）；把点旋转/平移到 z=0 的规范位置（1283-1296）；
   - `findHomography(_Mxy, _mn)`（1308，默认 method=0 = 用全部点的最小二乘；其内部 H 的 LM 只在 `npoints>4` 时触发（`fundam.cpp:351-430`），本文 4 点不触发）；
   - 取 H 三列：`h1,h2` 归一化、`h3=h1×h2`、`t = h3 * 2/(‖h1‖+‖h2‖)`（1317-1323）；用 `Rodrigues(H→rvec→H)` 把 H 投影成旋转（1325-1326）；再与平面变换复合（1327-1328）；
   - `LevMarq(...setMaxIterations(20).setGeodesic(true))` 在**像素**重投影误差上精化 6 参数（1390-1425）；写出 rvec/tvec（1427-1428）。
   - 非平面时走 DLT（1338-1384，`CV_CheckGE(count, 6, ...)` 1341）；`useExtrinsicGuess=true` 时完全跳过上述初始化，把用户 rvec/tvec 当 LM 初值（1259-1267）。
5. 所以：**“默认按两个候选的 RMS 排序来选”在源码里不存在**。只有当调用者显式 `flags=SOLVEPNP_IPPE_SQUARE` 或 `SOLVEPNP_IPPE` 时，`solvePnPGeneric` 才向 IPPE 要两个候选并按 errs 排好序（`solvepnp.cpp:852-955`；`ippe.cpp:66,234`）；此时 `solvePnP` 取第 0 个。

### 1.2 默认初值来自哪里、对应 IPPE 哪一个候选？

- **源码层面没有“对应哪个 IPPE 候选”这回事**：初值由 `findExtrinsicCameraParams2` 独立计算，没调用 IPPE。它选的是单应分解里 `h1,h2` 归一化 + `h1×h2` 得到的那个正深度支（`calibration_base.cpp:1317-1336`），另一支（−H → 180° 翻转、t_z<0）在源码里根本不构造。
- **数值层面**（`probe_init.py`，按 1270-1336 逐行复刻初值）：
  - 无噪声的 5 个算例（25°/.4、20°/.6、10°/.8、10°/1.2、2°/1.2）：初值与真解、与 IPPE 的 C1 **完全一致**（旋转差 0.000°，`|Δt|≈0`）；与 C2 差 2θ。
  - 带噪 7 个工况 ×200 次（N=1400）：初值更接近 IPPE 按 RMS 排序后的 C1 有 **1395/1400 = 99.6%**；更接近 C2 只有 5 次。`probe_default_mc.py`。
  - 默认 `solvePnP` 的最终落点（LM 后）在 400×6 次试验中，与“从 C1 出发的 LM 落点”为同一极小（两极小可分辨时）占 ~99.2%（N=1500 重跑为 7521/7552 = 99.6%，`probe_default_mc3.py`）。
- 因此可以说：**“默认初值与 IPPE 的 C1（RMS 较小者）同支，所以默认的落点通常与 C1 的极小相同”**；但它是同支相关，不是“默认实现了按 RMS 选择第 0 个候选”。两者**有实测反例**（`probe_examples.py`，seed=20261222，θ=20°, d=1.2 m, σ=.4）：
  - trial 15：IPPE e=(0.1407, 0.1420)，候选旋转误差 (42.06°, 3.37°) → IPPE flip=True（较低 RMS 的 C1 是较远者）；默认 solvePnP 旋转误差 2.93°，**落在真值侧**（跟了 RMS 较大的 C2）。
  - trial 70：e=(0.3069, 0.3082)，候选旋转误差 (1.78°, 38.5°) → flip=False；默认旋转误差 38.3°，**落在错谷**（跟了 C2）。
  - 所以“默认 = 较小 RMS 候选”只是高频近似，不是规则，更不是保证。

### 1.3 “选错 / 翻转率”是哪个口径？

`article/plot_ch4_risk_map.py:105-135` 的定义（也是图 4-4(b)、4.3.2、G.3/G.4 的全部来源）：

```text
cands = sorted(two IPPE candidates, key=rot_angle(R_i, R_true))   # 谁离真值旋转近
R1,t1,_ = cands[0]; R2,t2,_ = cands[1]                           # 无噪声时 C1=真支
gcand = rms_Rt(R2,t2,uv)                                          # 图(a)
for each noisy trial:
    Rs,ts,es = solvePnPGeneric(IPPE_SQUARE)(noisy)                 # 按 IPPE errs 已升序
    ang = [rot_angle(R, R_true) for R in Rs]
    good = argmin(ang); bad = 1-good
    if es[good] - es[bad] > 0: wrong += 1                      # 图(b) 的 pwrong
```

- 它是**显式 IPPE_SQUARE 调用的两个候选**之间的排序统计：**“IPPE 的 RMS 较小者不是离真值旋转更近者”的频率**。
- 它**不是**默认 `cv2.solvePnP` 的出错率：该脚本没有调用 `solvePnP`（全文搜 `cv2.solvePnP(` 可确认）。它也不是“LM 后两个局部极小的排序”（4.3.2 L880 已经说明这点），更不是“默认 solvePnP 选 C1 还是 C2”。
- 名称上是“翻转率 / 误选率”，但**没有**任何默认 solvePnP 的实测与之对应。文章需要把口径限定写出来。

### 1.4 能不能等同？——实测对照（N=1500/点，σ=0.4，`probe_default_mc3.py`）

“默认落错谷”的判定：只在**有意义的双谷**试次里判（两个由 C1/C2 出发的 LM 极小，一个离真值 <8°、另一个比它远 >10°；此时“哪个谷”是明确的），默认若更靠近“离真值较远的那个极小”就记 wrong。

（注：判“两极小是否分开”必须用两极小**互相之间**的距离 `rot_angle(Ma,Mb)` 或 `|o_a−o_b|`，**不能**用 `|aMa−aMb|`——那是两个极小各自到真值的误差之差。本轮按 lead 的提醒已改用前者；`probe_lead_numeric.py` 里的 `minima gap` 也是直接算 `rot_angle(M0,M1)` 与两光心距离。）

| (θ, d) | IPPE flip | 默认旋转误差 > θ | 有意义双谷试次 | flip（其中有意义） | 默认落错谷（同） | 两者不一致 |
| --- | --- | --- | --- | --- | --- | --- |
| 25°, 0.4 m | 0.0% | 0.0% | 1500 | 0.0% | 0.0% | 0 |
| 20°, 1.2 m | 29.0% | 29.1% | 1460 | 28.5% | 28.6% | 10 |
| 10°, 0.5 m | 5.9% | 5.7% | 667 | 9.0% | 8.8% | 3 |
| 10°, 0.8 m | 28.3% | 30.6% | 1092 | 29.9% | 30.1% | 4 |
| 10°, 1.2 m | 40.3% | 48.9% | 929 | 41.2% | 40.9% | 3 |
| 2°, 1.2 m | 47.5% | 99.9% | 1 | — | — | — |

补充（N=1000，`probe_lead_numeric.py`，seed 9002/9003/9001；与 lead/numeric-verifier 的 core N=1000 同量级；aD 指默认 solvePnP 结果的旋转误差）：

| (θ, d) | IPPE flip | 默认旋转误差 >15° | 默认旋转误差 > θ | 默认旋转误差中位 | p90 |
| --- | --- | --- | --- | --- | --- |
| 10°, 1.2 m | 39.4% | 38.3% | 46.9% | 9.23° | 24.4° |
| 20°, 1.2 m | 29.0% | 29.2% | 29.1% | 4.21° | 40.9° |
| 2°, 1.2 m | 47.3% | 16.9% | 100% | 11.67° | 16.1° |

lead 的 core N=1000：θ10,d1.2 flip=40.2%, aD>15=37.6%；θ20,d1.2 flip=30.2%, aD>15=29.9%；θ2,d1.2 flip=47.1% vs aD>15=15.7%。同量级；`aD>15` 只是粗阈值，本文“选错”更严谨的口径仍是“落错谷”。

- 一致率：有意义双谷子样本 n=5648 中，flip 1186/5648=21.0%，默认落错谷 1186/5648=21.0%，一致 5628/5648=99.65%（20 次不一致：flip 独有 10、wrong 独有 10）。**数值上很接近**（因为默认初值 ~99.6% 在 C1 同支，见 1.2）。
- 但**不是同一个事件**：(20°,1.2) 的 400 次 seed=20261222 里就各有 4 次“flip 但默认未错”和 6 次“未 flip 但默认落错谷”（见 1.2 的 trial 15/70）。
- **θ=2° 时三组数字分得很开**：IPPE flip=47.3%、默认旋转误差 >15° 只有 16.9%、默认旋转误差中位 11.7°。此时两个候选/两个极小离真值都约 11–12°（都“近似对”，只是分居真值两侧），flip 只反映两者误差差 ~2–3° 的排序。**“47% 翻转”不能读成“47% 翻面 / 47% 大错”。**
- 若用“默认旋转误差 > θ”当粗口径，(10°,1.2) 得到 46.9%（N=1000；N=1500 为 48.9%），比 IPPE flip 39.4–40.3% 高约 7–8 个百分点；改用 15° 阈值则 38.3%。可见“默认的错”没有唯一数字，取决于阈值与定义。
- 结论：**不能把 IPPE flip 当默认 solvePnP 的选错概率**。若文中要谈默认，必须直接测默认（`solvePnP`）并写明口径；若只谈 IPPE 候选，就把标题、首句、图注、总结都限定为 IPPE_SQUARE 候选口径。

### 1.5 候选差 ≠ 局部极小差：θ=2° 的 4°/0.084 m 不能当“损失小”

- 4.3.2 L884 写：“固定 d=1.2 m，θ=2° 时有 47% 的排序翻转，但光心只差 0.084 m、旋转只差 4°”；L886 又说图 (c)“提醒‘翻得多’不等于‘损失大’”。这里的 0.084 m / 4° 是 **无噪声 IPPE 候选**的差（CSV 的 `delta_o_m`/`delta_rot_deg` 列，θ=2°,d=1.2 正是 0.0838 m / 4.00°）。
- 带噪（σ=0.4，N=1000，`probe_lead_numeric.py`）：

| 量 | θ=2°, d=1.2 | θ=10°, d=1.2 | θ=20°, d=1.2 |
| --- | --- | --- | --- |
| 无噪声候选差 (rot / abs Δo) | 4.00° / 0.0838 m | 20° / 0.417 m | 40° / 0.821 m |
| 带噪候选差中位 | 22.86° / 0.472 m | 25.14° / 0.520 m | 40.37° / 0.829 m |
| LM 后两极小差中位 | 22.08° / 0.455 m | 24.52° / 0.507 m | 40.09° / 0.824 m |
| 两极小可分辨（>1°）比例 | 87% | 90% | 100% |

- 也就是说：**θ=2° 时“无噪声候选只差 4°”不等于“极小只差 4°”**。带噪下两候选已经散开到 ~22.9°，LM 后两极小互距 ~22.1°、光心差 ~0.455 m（lead 的独立 N=150：22.66° / 0.461 m，一致）。无噪声时 θ=2°,d=1.2 没有第二极小（两候选 LM 同回真值）；带噪 87% 的试次出现两个可分辨的极小。
- 因此：**候选→极小两套口径的差别不是脚注**。若用“局部极小 / 默认选错”的口径讨论损失，θ=2° 的两极小互距比正文写的 4°/0.084 m 大 5 倍以上；若只想说“无噪声候选只差 4°”，必须写明是**无噪声、候选口径**，不能顺手拿它论证“翻得多不等于损失大”。建议在 4.3.2 / 图 4-4(c) 补一句或一列“极小口径”的数，至少把 4°/0.084 m 标成“无噪声候选差”。
- 另：θ=2° 时 flip=47.3%，但“默认落在离真值 >15°”只有 16.9%：默认旋转误差中位 11.67°、p90 16.1°、max 20.6°——它常落在离真值 10–20° 的平谷/第二极小；两个候选/极小离真值都 ~11–12°，所以排序翻转的“损失”要看与真值的距离，不能只看 flip 数。

### 1.6 需要改的句子（最小集）

| 行 | 现在 | 建议 |
| --- | --- | --- |
| 833 | 标题 `4.3 两个候选差多少，什么时候会选错` | 或加副标题：“（IPPE 候选口径；默认 solvePnP 另见 4.3.1）” |
| 852 | “上一小节只说明了输出解怎样从两个候选中得到。” | “上一小节说明：默认 `solvePnP` 不走 IPPE、不做候选排序；下面统计的‘翻转率’是显式 `solvePnPGeneric(..., SOLVEPNP_IPPE_SQUARE)` 的候选口径，不是默认 solvePnP 的出错率。” |
| 850 | 小标题 `何时会选错` | `IPPE 候选何时会排错序（默认 solvePnP 另说）` |
| 880 | “这里的比较始终是 IPPE 候选误差的排序，不是 LM 后两个局部极小的排序。” | 其后补：“**也不是默认 `cv2.solvePnP` 的行为**：默认从单应初值出发做一次 LM，没有候选排序这一步；它的出错率要另行实测（见 §1.4）。” |
| 884 | “θ=2° 时…但光心只差 0.084 m、旋转只差 4°” | 标成“无噪声 IPPE **候选**差”；若讲局部极小/默认损失，应补“带噪 N=1000：两极小互距中位 22.1°/0.455 m”（§1.5）。 |
| 888 | “一句话：…选错也不只是姿态跳…” | 前加“在 IPPE 候选口径下”；或句尾补“（默认 solvePnP 的翻支率需直接测，不能拿这个数代替）”。 |
| 894 / 896 | 4.4 第 1 步与第 3 步 | 第 3 步前加：“以下歧义度/阈值只对显式 IPPE 候选口径成立；默认 `solvePnP` 不给候选，也不给歧义度。” |
| 1384 / 1433 | “统计的是 IPPE 候选…” / “某一帧先因为噪声选错了分支” | 前者补“也不涉及默认 solvePnP”；后者改成“在 IPPE 候选口径下…”或注明默认的对应行为未测。 |

---

## 2. 逐条审查表

### 2.1 §4.3.1（L835-848）

| # | 行 | 原文引述 | 判定 | 理由 / 源码行号 / 实验结果 | 建议改写 |
| --- | --- | --- | --- | --- | --- |
| A1 | 839 | “`cv2.solvePnP` 是对 `solvePnPGeneric` 的包装：…只把第 0 个拷出来，所以一次调用只返回一组 $R,t$。” | 正确 | `solvepnp.cpp:90-108`：97 调 Generic，103-104 拷 `rvecs[0]/tvecs[0]`，107 `return solutions>0`。Python 返回 `(retval, rvec, tvec)`。 | 可补：“`solvePnP` 不返回解的个数，也不返回 `reprojectionError`。” |
| A2 | 839 | “`solvePnP` 默认 `flags=SOLVEPNP_ITERATIVE`” | 正确 | `3d.hpp:1040-1043`；`solvePnPGeneric` 默认同为 ITERATIVE（`3d.hpp:1275-1281`）。 | — |
| A3 | 839 | “在本文的平面四点情形，这条分支由 `findExtrinsicCameraParams2` 先用一次单应分解得到一个初值，再做一次 LM，最后只压入这一个解。” | 部分正确 | 主链对：`solvepnp.cpp:833-851` → `calibration_base.cpp:1218-1429`。但（i）初值不是“一次单应分解”那么简单：先 SVD 平面化（1270-1296），`findHomography` 默认 method=0（4 点只做 DLT；其内部 H 的 LM 只在 npoints>4 时触发，`fundam.cpp:351`），再列归一化+Rodrigues 投影（1317-1336）；（ii）LM 是 `LevMarq` 20 次、geodesic（1424），不是 `solvePnPRefineLM`；（iii）还有非平面 DLT / useExtrinsicGuess / checkRange 失败等分支没写（§3）。 | 改写见 §3 开头。 |
| A4 | 839 | “它不调用 IPPE，也不会尝试两个候选。” | 正确 | `solvepnp.cpp:833-851` 全程只有 `findExtrinsicCameraParams2`，无 IPPE；没有候选列表、没有 RMS 比较。 | 可加一句：“只有显式 `flags=SOLVEPNP_IPPE*` 时才会有候选与排序。” |
| A5 | 841 | “要把两条分支都拿出来，需要显式调用 `cv2.solvePnPGeneric(..., flags=cv2.SOLVEPNP_IPPE_SQUARE)`。” | 部分正确（措辞） | 没有“两条分支”要拿：是一条 IPPE 分支给两个**候选**。且 `SOLVEPNP_IPPE` 也可用于一般共面点集（`solvepnp.cpp:852-883`）。 | “要拿到两个候选，须显式调用 `solvePnPGeneric(..., flags=SOLVEPNP_IPPE_SQUARE)`（方形特例）或 `SOLVEPNP_IPPE`（一般共面）。” |
| A6 | 841 | “源码中这条分支调用 `IPPE::PoseSolver::solveSquare`：它算出两个位姿，按重投影 RMS 从小到大排序后返回，而且这里不做 LM 精化。” | 正确（需补两点精确化） | `ippe.cpp:173-242` solveSquare；`sortPosesByReprojError` 234 → 717-739 → `evalReprojError` 683-715：`err = sqrt(Σ(dx²+dy²)/(2n))`，在 `undistortPoints` 后的**归一化像面**、K=I 上算（不是像素）；`solvepnp.cpp:938-953` 再按同一 `reprojErr1<reprojErr2` push 序（排好序的是 err，不保证是几何上“真分支”）；无 LM。边界：并列时 `else` 支把 rvec2 放前（938-953）；NaN 见 §3.3。 | 补：“排序键是 IPPE 在归一化像面的内部 RMS（`evalReprojError`），并非随后返回的像素口径 `reprojectionError`。” |
| A7 | 841 | “`solvePnPGeneric` 末尾也用 RMS 作为可选的 `reprojectionError` 返回。” | 正确 | `solvepnp.cpp:1020-1065`，1053 `norm(projected,image,NORM_L2)/sqrt(2n)`（cameraMatrix+distCoeffs 的像素重投影），与文中 RMS=√(E/2x) 定义一致。 | — |
| A8 | 843 | “`cv2.solvePnP` 即使传入 `SOLVEPNP_IPPE_SQUARE`，包装层仍只取第 0 个候选” | 正确 | `solvepnp.cpp:96-105`；实测 `solvePnP(...IPPE_SQUARE)` 与 `solvePnPGeneric(...)[0]` 的 rvec/tvec 全等（`probe_examples.py`）。 | 可加“第 0 个= errs 升序的第一个（并列/NaN 除外）”。 |
| A9 | 844 | “若要得到两个局部极小，需要把两个 IPPE 候选分别作为初值，再调用 LM（例如 `solvePnPRefineLM`）；这一步不在上述 IPPE 分支内部。” | 部分正确 | `solvePnPRefineLM` 是独立函数（`solvepnp.cpp:756-763`），IPPE 分支确实不调；但“需要”过强：别的初值也能到 M2（作者自己的 `has_second` 就多初值），两候选也可能回同一极小（后文也承认）；`solvePnPRefineLM` 默认 `TermCriteria(EPS+COUNT, 20, FLT_EPSILON)`（`3d.hpp:1167-1168`）、rvec/tvec 6 参数 LM，与内部 LevMarq 的 geodesic 不同。 | “可以把两个候选分别作初值再调 LM（如 `solvePnPRefineLM`）；这不保证得到两个不同极小。” |
| A10 | 846 | “下文把 IPPE 直接返回的两个候选记作 $C_1,C_2$…” | 正确（定义） | — | — |
| A11 | 848 | “以上分支按 OpenCV 5.0.0 源码核对：…见附录 D 第 25 条。” | 正确 | 文件在 5.0.0 里确实位于 `modules/geometry/src/`；附录 D 25 的链接路径一致。 | — |

### 2.2 §4.3.2（L850-888）

| # | 行 | 原文引述 | 判定 | 理由 / 源码行号 / 实验结果 | 建议改写 |
| --- | --- | --- | --- | --- | --- |
| B1 | 852 | “上一小节只说明了输出解怎样从两个候选中得到。” | 错误（与 4.3.1 矛盾） | 4.3.1 自己说默认不调 IPPE、不试两候选；只有显式 IPPE 分支有“两个候选”。“从两个候选中得到”只适用于显式 `solvePnP(..., flags=IPPE_SQUARE)` 的“取第 0 个”。 | 见 §1.6。 |
| B2 | 852 | “现在回到误差：两个候选到底差多少，噪声又会不会改变排序。” | 部分正确（口径须写死） | “排序”只在显式 IPPE 分支存在；默认没有排序。 | 加“（IPPE 候选口径）”。 |
| B3 | 861 | “从 $C_2$ 出发做 LM 只会让 RMS 下降，所以只要停在 $M_2$，必有 $G_{min}\le G_{cand}$。” | 正确 | LM 是下降法；数值 C2 RMS=1.874817 → M2=1.817077（`probe_basic.py`）。 | — |
| B4 | 865 | “文中算例的 IPPE 两候选光心差是 0.339 m，$M_2$ 与真值的光心差是 0.325 m；而 $\mathbf t$ 只差 3.82 mm。” | 正确 | 复算：0.338816 m、0.325383 m、3.8218 mm（`probe_examples.py`）；50.00°/47.6009°。 | — |
| B5 | 867 | “太近、太正对时只有一个谷底，这时 IPPE 的 $C_2$ 仍然存在，却没有第二个可选的局部极小。” | 基本正确（NaN 例外） | θ=10°,d=.5：两候选 LM 都回真值（无第二极小），IPPE 仍给两候选；但 740 格有 30 格两候选皆 NaN（§3.3）。 | 加“（数值上偶尔两候选皆 NaN，须查 isfinite）”。 |
| B6 | 871 | “即使 $M_2$ 不存在，IPPE 的 $C_2$ 仍在，两个候选的 RMS 排序同样可能被噪声改变。” | 基本正确 | flip 实测确实发生（θ=10°,d=.5: 5.9%）。 | 加 NaN 例外；并声明这是 IPPE 口径。 |
| B7 | 873 | “有噪声时，求解器拿到的是带噪角点，返回的两个候选也各自重新拟合了数据。” | 错误（机制说错） | IPPE 不是分别拟合：它用一个 H（`ippe.cpp:121` homographyHO 或 226 homographyFromSquarePoints），由 H 的局部导数解析得两旋转/平移（164,169-170），**没有逐候选重拟合、没有迭代**。且“求解器”默认只返回 1 解。 | “有噪声时，IPPE 用带噪角点先解出一个单应 H，再由 H 解析地给出两个候选；它们不是各自最小二乘拟合出来的。” |
| B8 | 873 | “记它们的重投影 RMS 为 $e_1,e_2$；此时比较的是这两个数…” | 部分正确 | 只有显式 `solvePnPGeneric(IPPE*)` 才按 e1,e2 排序；默认 `solvePnP` 不比较任何两个数。并且排的是归一化像面 RMS，返回的 `reprojectionError` 是像素口径（`solvepnp.cpp:1053`）。 | 加“（仅显式 IPPE 调用）”并点明排序键。 |
| B9 | 880 | “这里的比较始终是 IPPE 候选误差的排序，不是 LM 后两个局部极小的排序。” | 正确但不完整 | 与 `plot_ch4_risk_map.py:114-135` 一致；但没有说“也不是默认 solvePnP”。 | 补“也不是默认 `cv2.solvePnP` 的选支/出错率，默认没有候选排序这一步”。 |
| B10 | 882 | 图 4-4 图注“三图均为 IPPE 候选口径，不是经 LM 所得的 $M_2$” | 正确 | 同 B9；三图都来自 `plot_ch4_risk_map.py` 的 IPPE 候选计算。 | 可加“也不是默认 solvePnP 的出错率”。 |
| B11 | 884 | “…$G_{cand}$ 从 0.49 降到 0.19、0.085 px，翻转率从 5% 升到 27%、38%…θ=2° 时 47%…θ=20° 时 27%…” | 正确 | 与 CSV 逐格相符：0.4913/0.1919/0.0853，0.0525/0.2675/0.3825；0.465/0.0838m/4°，0.2675/0.8211m/40°。 | — |
| B12 | 884 | “在本文网格的有限样本里，$G_{cand}<\sigma$ 的格点翻转率最低也有 5%，而 $G_{cand}>\sigma$ 的格点没有一个超过 20%。” | 部分正确（数值不精确） | CSV：$G_{cand}<0.4$ 的 367 格 min p_wrong=0.065（θ=18°,d=.75），不是 5%；5.25% 的格子在 θ=10°,d=.5 且其 $G_{cand}=0.491>0.4$。$G_{cand}>0.4$ 的 373 格 max=0.145（θ=4°,d=.35），也不是“20%”。 | “$G_{cand}<0.4$ 的格点翻转率最低 6.5%；$G_{cand}>0.4$ 的格点最高 14.5%（本网格 400 次/格）。” |
| B13 | 886 | “所以‘RMS 低容易误判’的主方向是对的…” | 正确（定性） | 与图 4-4/CSV 趋势一致。 | — |
| B14 | 888 | “一句话：…选错也不只是姿态跳：旋转差约 $2\theta$，相机光心差约 $2d\sin\theta$。” | 部分正确 | 几何量对（见 B4）；“选错”需限定 IPPE 候选口径。 | 前加“在 IPPE 候选口径下”。 |
| B15 | 865 | “两个候选的旋转相差约 $2\theta$…光心相差约 $2d\sin\theta$” | 正确 | 实测 50°/0.3388 m（25°,.4），20°/.278 m（10°,.8）等，与 2θ、2d sinθ 相符。 | — |
| B16 | 884 | “固定 $d=1.2$ m，$\theta=2^\circ$ 时有 47% 的排序翻转，但光心只差 0.084 m、旋转只差 $4^\circ$” | 部分正确（口径混用，易误读） | 0.084 m / 4° 是**无噪声 IPPE 候选**差（CSV 的 delta_o_m/delta_rot_deg 列）。带噪 N=1000：两候选差中位 22.86°/0.472 m；LM 后两极小中位 22.08°/0.455 m（87% 试次可分辨）。无噪声时 θ=2°,d=1.2 没有第二极小。 | 标“无噪声候选差”；若讲局部极小/默认损失，补 ~22°/~0.46 m（§1.5）。 |
| B17 | 886 | “图 (c) 提醒‘翻得多’不等于‘损失大’” | 部分正确 | 图 (c) 的 delta_o 是无噪声候选的 $\lVert\mathbf o_2-\mathbf o_1\rVert$（来自 CSV delta_o_m），不是极小间光心差；θ=2° 的极小口径光心差 ~0.455 m，是它的 5 倍多。 | 说明图 (c) 是候选口径；或另给极小口径的数。 |
| B18 | 884 | “θ=2° 时有 47% 的排序翻转” | 正确（数字）但对“选错”含义 | flip=47.3%，但 aD>15° 仅 16.9%，默认中位 11.7°；两个候选/极小离真值都 ~11°。该 flip 不是默认误差率，也不是“大错率”。 | 明确注明。 |

### 2.3 §4.4（L890-906）

| # | 行 | 原文引述 | 判定 | 理由 / 源码行号 / 实验结果 | 建议改写 |
| --- | --- | --- | --- | --- | --- |
| C1 | 894 | “1. 拿全候选。…默认 `cv2.solvePnP` 只返回一个解。IPPE_SQUARE 对角点顺序有硬性要求，详见附录 G.5。” | 正确（+边界） | 默认 1 解 ✓（`solvepnp.cpp:849-850`）。顺序要求见 `3d.hpp:986-990`、`ippe.hpp:71-75`；但检查只在 debug：`#if !defined(NDEBUG)` 的 `CV_DbgCheck`（`solvepnp.cpp:888-926`）。实测错序不抛异常，返回 2 个残差 551.8/563.1 px 的垃圾候选。z=0 的检查也只是 DbgCheck。 | 补：“顺序/共面在 release 构建不报错，错序静默给错解。” |
| C2 | 895 | “2. 必要时精化。…候选的误差大小不是局部极小的误差大小。” | 正确 | — | — |
| C3 | 896 | “3. 单帧筛选。计算 IPPE 两个候选的歧义度，超过经验阈值（如 0.2）就丢弃或降权…” | 正确（作为建议） | 式 (4.12) 定义与 `amb=min/max` 一致；“经验阈值/不是定理”已说明；PhotonVision 0.2 未核（外部）。 | 补：“这一条只在显式走 IPPE 拿候选时有；默认 solvePnP 不产生歧义度。” |
| C4 | 904 | “工程上不是二选一，而是先看当前 $(\theta,d)$ 有没有第二极小，再看噪声是否足以让它与真解混淆。” | 建议性，可接受 | — | 可加“默认 solvePnP 的实际表现需实测”。 |
| C5 | 906 | “噪声本身不会制造新的精确解；它让重投影误差的地形显出两件事…” | 部分正确（表述） | “不会制造新的精确解”对；但噪声**可以**制造新的局部极小：θ=10°,d=.5 无噪声时两候选 LM 同回真值，带噪 400 次里 198 次两 LM 落点旋转差 >1°（`probe_default_mc2.py`）。 | “噪声不会制造新的精确解，但可以造出新的浅局部极小/搬动谷底”。 |

### 2.4 §G.5（L1450-1479）

| # | 行 | 原文引述 | 判定 | 理由 / 源码行号 / 实验结果 | 建议改写 |
| --- | --- | --- | --- | --- | --- |
| D1 | 1452 | “OpenCV 里 `solvePnP` 的默认 `flags` 是 `SOLVEPNP_ITERATIVE`。对本文的平面四点，`findExtrinsicCameraParams2` 先用一次单应分解给初值，再做 LM，只返回一个解；`solvePnP` 本身只是 `solvePnPGeneric` 的包装…” | 正确（同 A2-A4） | 同上。 | 补 §3 的分支边界。 |
| D2 | 1452 | “要拿到两个候选，用 `solvePnPGeneric` 配合 `SOLVEPNP_IPPE`（共面点）或 `SOLVEPNP_IPPE_SQUARE`（方形标签特例）；这条 IPPE 分支按重投影 RMS 排好序返回两个候选，但不在分支内做 LM 精化” | 正确（同 A6） | 同上；IPPE_SQUARE 必须恰 4 点（`solvepnp.cpp:886`）、顺序固定；IPPE 要求共面（`ippe.cpp:854-855` DbgAssert / `makeCanonicalObjectPoints` 664-665 对非共面 CV_Error → 被 catch 成 0 解）。 | 另加“正常 2 个，但可能 0 个（异常）或 2 个 NaN（§3.3）”。 |
| D3 | 1461 | “`print(errs)` # 两个候选的重投影误差，升序排列——但歧义区两者几乎一样低” | 基本正确 | 正常时升序；NaN 时不是；`errs` 是 `reprojectionError`（像素 RMS），而排序键是归一化 RMS。 | 先 `np.isfinite(errs).all()`；说明 errs 口径。 |
| D4 | 1464 | “`solvePnP` 即使传入 `SOLVEPNP_IPPE_SQUARE`，包装层也只取第 0 个；要两个候选必须调用 `solvePnPGeneric`。” | 正确 | 实测（A8）。 | — |
| D5 | 1464 | “角点顺序错则结果全错，这是新人最常踩的坑” | 正确（但不会报错） | 实测错序 errs 551.8/563.1 px、无异常（`solvepnp.cpp:888-926` 只在 debug 检查）。 | 加“release 下不报错，静默给错解”。 |
| D6 | 1464 | “IPPE 返回的第二候选不是 $E$ 的驻点（§4.3）；要得到第二局部极小，还必须从候选出发再做 LM” | 部分正确 | 算例正确（$\lVert\nabla E\rVert\approx289$、M2 1.8171 px/47.6°）；“必须”过强：只是“本文做法”。 | “…可以从候选出发再做 LM；不是唯一办法，也不是保证。” |
| D7 | 1466 | “IPPE 是解析解法：不迭代、直接算…它显式返回两个候选位姿、各自附重投影误差、按误差升序排序。” | 基本正确 | `ippe.cpp` solveGeneric/solveSquare 无迭代/LM；返回两候选+errs（NaN 例外）。 | 加 NaN/异常边界（§3.3）。 |
| D8 | 1466 | “作者 README 称方形特例比 OpenCV 默认 PnP 求解器快约 50–80 倍” | 正确（外部） | 拉取 `tobycollins/IPPE` README：原文“approximately 50 to 80 times faster than OpenCV's default PnP solver”；并称“always returns *two* candidate pose solutions … sorted with the first pose having the lowest reprojection error”（README 的“always”也被 5.0.0 实现的 NaN 打破）。 | — |
| D9 | 1466 | “摘要里说‘因为 IPPE 是解析的，它既极快，又让我们能完整刻画…’” | 正确（外部摘要） | 搜索到的摘要原文：“Because IPPE is analytic it is both extremely fast and allows us to fully characterise the method in terms of degeneracies, … and the geometric relationship of these solutions.” | — |
| D10 | 1468 | “AprilTag 官方库其实不用 IPPE…（`apriltag_pose.c`）” | 证据不足（本轮未审） | 未核 `apriltag_pose.c`，不属 OpenCV 5.0.0 源码范围。 | 若不核，可标“未在本文范围核对”。 |
| D11 | 1475 | “若两条都回到同一极小，说明这个 $(\theta,d)$ 没有第二极小” | 错误（逻辑过强） | 两个初值都回同一极小只说明这两个初值没找到第二极小；作者自己的阈值用了多初值+二分（`check_local_minima.py:103-143`）。 | “只说明这两个候选的 LM 都回到同一支；判不存在需多初值扫描（§G.3 的做法）。” |
| D12 | 1470-1477 | “最小闭环”步骤 1-6 | 基本正确 | — | 第 4 步补 isfinite 检查；第 3 步注明要处理 NaN 回退。 |

### 2.5 其它相关句

| # | 行 | 原文引述 | 判定 | 理由 | 建议 |
| --- | --- | --- | --- | --- | --- |
| E1 | 623 | “**IPPE 候选**是求解器直接返回的位姿…” | 部分正确（措辞） | 默认 solvePnP 不返回 IPPE 候选；只有 IPPE flags 才返回。 | “IPPE 分支直接返回的候选…” |
| E2 | 1384 | “这里统计的是 **IPPE 候选**的误差排序，不涉及局部极小” | 正确 | 与 plot 脚本一致。 | 补“也不涉及默认 solvePnP”。 |
| E3 | 1433 | “某一帧先因为噪声选错了分支（旋转差约 $2\theta$…）” | 需限定口径 | 这是把 IPPE 候选口径的统计当默认行为讲。 | 明确“在 IPPE 候选口径下”；默认对应行为未测。 |
| E4 | 880 | “PhotonVision 等工程实践用 0.2 作为‘丢弃这一帧’的经验阈值” | 证据不足（外部） | 未核 PhotonVision 文档。 | 附链接或标“未核”。 |
| E5 | 1468 | “AprilTag 官方库…流程…” | 证据不足 | 同 D10。 | — |

---

## 3. 源码里被漏掉的正常/错误分支（默认路径与 IPPE 接口）

本章 4.3.1 说的是“本文的平面四点情形”，在这一 scope 里 A3 的描述可用；但 4.4/G.5 把它当“工程接口一般说明”时，以下重要分支全文没有出现。

### 3.1 默认 `SOLVEPNP_ITERATIVE` 的两个主分支

| 条件 | 实际行为 | 源码 |
| --- | --- | --- |
| `useExtrinsicGuess=false` 且 `W[2]/W[1] < 1e-3`（平面/近似平面；W 为去中心点集协方差 SVD 的奇异值） | SVD 对齐 → `findHomography` → 列归一化/Rodrigues → LevMarq(20, geodesic) | `calibration_base.cpp:1270-1337, 1390-1425` |
| `useExtrinsicGuess=false` 且 `W[2]/W[1] >= 1e-3`（非平面） | **DLT**；要求 ≥6 点（`CV_CheckGE(count, 6, ...)`），5 个非共面点直接抛异常 | `calibration_base.cpp:1338-1384`, 1341 |
| `useExtrinsicGuess=true` 且 flags=ITERATIVE | **跳过全部初值**，直接用用户给的 rvec/tvec 作 LM 起点；允许 3 点；不检查平面性；“结果依赖 guess” | `calibration_base.cpp:1259-1267`, 1253；`solvepnp.cpp:784,836-840`；`3d.hpp:1027-1030` |
| `useExtrinsicGuess=true` 但 flags != ITERATIVE | 被强制改成 false（用户给的 rvec/tvec 被忽略） | `solvepnp.cpp:791-792`；实测 `probe_branches.py` |
| 平面初值里 `checkRange(H)` 失败 | 置 R=I, t=0，**不报错**，仍进 LM | `calibration_base.cpp:1310,1330-1334` |
| 3 点 + ITERATIVE + useExtrinsicGuess=false | 断言失败（抛出） | `solvepnp.cpp:784`；`3d.hpp:1027` |
| flags=SOLVEPNP_SQPNP | 3 点即可（另一分支） | `solvepnp.cpp:784-785,956-963` |

另外 `findHomography` 默认 method=0（全点最小二乘）；其内部 H 的 LM 只在 `npoints>4` 时触发（`fundam.cpp:351`），本文 4 点不触发——所以 L839 的“一次单应分解 + 一次 LM”就是“SVD 对齐 + findHomography（4 点 DLT）+ 列归一化/Rodrigues + findExtrinsicCameraParams2 内部的 LevMarq 20 次”。

### 3.2 异常/返回值的错误分支

- `solvePnPGeneric` 的 IPPE 分支把 `solveGeneric`/`solveSquare` 包在 `try { ... } catch (...) { }` 里（`solvepnp.cpp:861-882`、934-954）：任何异常 → 0 个解 → `solvePnP` 返回 `False`（99-107），**不抛错**。实测：非共面 4 点 + `SOLVEPNP_IPPE` → 2 个输入被 `CV_Error`（`ippe.cpp:664-665`）→ 返回 0 解。
- `SOLVEPNP_IPPE_SQUARE` 的 `CV_Assert(npoints == 4)` 在 try 之外（`solvepnp.cpp:886`），点不是 4 个会抛异常。
- `solvePnP` 成功只表示 `solutions > 0`；它不检查 errs，也不检查 NaN。
- 题外：`solvePnPGeneric` 的 `reprojectionError` 若给了输出就一定会被算（`solvepnp.cpp:1020-1065`），Python 绑定固定返回 4 元组；C++ 的“可选”指可不传。

### 3.3 实测 NaN：`IPPE_SQUARE` 不总是“显式返回两个候选”（OpenCV 5.0.0）

- 取文章网格的精确 `np.linspace(0.30,1.20,37) × np.linspace(2,40,20)`，无噪声：**IPPE_SQUARE 30/740 格**、**IPPE 27/740 格** 返回 2 个候选但 rvec/tvec/errs 全 NaN（交集 3 格）。例：θ=2°, d=0.95（`probe_grid_nan2.py`）。
- 对浮点极敏感：`d=0.65`（字面量）有限，`d=ds[14]=0.6499999999999999` 就两个 NaN（θ=20°）。这说明它是数值临界/退化，不是输入不合法。
- 用物体点缩放（×10/×100/×0.1/×1000）再试，或换 `SOLVEPNP_IPPE`，通常能得到正常候选（`probe_nan_detail.py`）。文章 `plot_ch4_risk_map.py:48-83` 的 `solve_candidates` 正是这样重试的；**正文没有披露**，G.5 的示例代码也没有 `isfinite` 检查。
- 每格 400 次带噪试验没有出现 NaN（如 θ=10°,d=1.2 的 5000 次也 0 个），所以图 4-4 的统计本身有兜底；问题在“接口行为”的表述与 G.5 的工程建议。

### 3.4 角点顺序 / 共面性检查只在 debug 构建

`solvepnp.cpp:888-926` 的“Z 必须为 0、Y0=Y1、X0=X3、X1=Y1、X3=Y3”全部在 `#if !defined(NDEBUG) || defined(CV_STATIC_ANALYSIS)` 里，且是 `CV_DbgCheck`。release 下：
- 交换角点顺序：不抛错，返回 2 个候选，`errs=[551.8, 563.1] px`（`probe_branches.py`）；另一 permutation 得到 70.8/70.9 px。
- 给 IPPE_SQUARE 传 z≠0 的“非共面”点（x,y 仍是方形）：不抛错，仍返回 2 个候选（把 z 当 0 用）。
- 所以“硬性要求”是算法约定；“违反时会报错”并不成立（release）。

### 3.5 两套 LM 不同

`findExtrinsicCameraParams2` 内部是 `LevMarq(...setMaxIterations(20).setGeodesic(true))`（`calibration_base.cpp:1424`）；`solvePnPRefineLM` 是 `solvePnPRefine(..., SOLVEPNP_REFINE_LM, ...)`，用 rvec/tvec 6 参数直接 LM、默认 `TermCriteria(EPS+COUNT, 20, FLT_EPSILON)`（`solvepnp.cpp:650-710`；`3d.hpp:1164-1168`）。两者目标都是像素重投影误差，但参数化/停止条件不同，数值落点只在收敛后大致一致（本文例子两者给出同一 M2 1.817077/47.601°）。

---

## 4. 数值实验记录（均为本轮自做，脚本在 `research/audit/`）

### 4.1 文章算例复算（`probe_basic.py`，d=0.4, θ=25°, 无噪）

| 量 | 数值 |
| --- | --- |
| 默认 `cv2.solvePnP` | RMS≈1e-6 px，旋转误差 0.000°，t=(0,0,0.4) |
| IPPE_SQUARE errs | [1.42e-14, 1.87481672] |
| C1 | RMS 0，旋转误差 0° |
| C2 | RMS 1.874817，旋转误差 50.000°，t=(0,-0.001196,0.399136)，abs Δt=1.476 mm |
| LM(C2)=M2 | RMS 1.817077，旋转误差 47.601°，t=(0,-0.001158,0.403642)，abs Δt=3.8218 mm |
| 光心差 C1-C2 / M2-真值 | 0.338816 m / 0.325383 m |
| 复刻的 `findExtrinsicCameraParams2` 初值（`probe_init.py`） | 与真值完全一致（0°, 0 mm）；与 C1 差 0°，与 C2 差 2θ |

### 4.2 默认初值 vs IPPE 候选（带噪）

- `probe_default_mc.py`：7 个工况 ×200 次（seed=20261221, σ=.4）。初值更接近 C1（RMS 较小者）1395/1400 = 99.6%。
- `probe_default_mc3.py`：6 个工况 ×1500 次（seed=424242, σ=.4）。默认落点与 LM(C1) 同一极小：7521/7552 = 99.59%（仅计两极小旋转差>1° 的试次）。
- 反例（seed=20261222，θ=20°,d=1.2）：trial 15 / trial 70，见 §1.2。

### 4.3 翻转率 vs 默认落错谷（`probe_default_mc3.py`，N=1500/点）

见 §1.4 表。补充：
- “两极小是否分开”用 `rot_angle(Ma,Mb)` / `|o_a−o_b|` 直接量（不要用 `|aMa−aMb|`）；带噪 N=1000 的极小互距中位：θ2,d1.2 22.08°/0.455 m、θ10,d1.2 24.52°/0.507 m、θ20,d1.2 40.09°/0.824 m——与 lead 的 N=150（22.66°/0.461 m）一致。
- 该表“默认旋转误差 > θ”一列只是粗口径（θ=2° 时 99.9%，因为阈值只有 2°）；改用 15° 阈值更直观（N=1000，`probe_lead_numeric.py`）：θ10,d1.2 flip=39.4% vs aD>15=38.3%；θ20,d1.2 flip=29.0% vs aD>15=29.2%；θ2,d1.2 flip=47.3% vs aD>15=16.9%。见 §1.4 第二张表。
- **候选差 vs 极小差**（`probe_lead_numeric.py`，N=1000，σ=.4）：θ2,d1.2 的无噪声候选差 4°/0.0838 m，但带噪候选差中位 22.86°/0.472 m、LM 后两极小差中位 22.08°/0.455 m（87% 试次可分）；θ10,d1.2：20°/0.417 → 25.14°/0.520 → 24.52°/0.507；θ20,d1.2：40°/0.821 → 40.37°/0.829 → 40.09°/0.824。→ 4°/0.084 m 只是无噪声候选口径（§1.5）。
- 按有意义双谷子样本（n=5648）合并：flip 1186/5648=21.0%，default-wrong 1186/5648=21.0%，一致 5628/5648=99.65%（20 次不一致：flip 独有 10、wrong 独有 10）。
- 与文章 CSV 的翻转率对拍（独立采样）：20°/1.2: 29.0% vs 26.75%；10°/1.2: 40.3% vs 38.25%；10°/.8: 28.3% vs 26.75%；10°/.5: 5.9% vs 5.25%；25°/.4: 0 vs 0。都在 2.3pp 内。
- 提醒：400 次/格的单格估计在 (10°,1.2) 波动大（我 400 次 seed 20261222 曾得 47.5%，1500 次得 40.3%，5000 次得 41.4%；文章 CSV 是 38.25%）——正文的“有限样本”说法是必要的。

### 4.4 CSV 数值核对（`probe_csv.py`, `probe_csv2.py`, `probe_csv3.py`）

- 740 行，ties=0，skipped=0。
- 逐格核对：θ=10°, d=.5/.8/1.2 的 G_cand、p_wrong；θ=2°,20° 的 p_wrong、delta_o、delta_rot 全部与正文相符（数值见 2.2 B11）。
- `G_cand<0.4`: n=367，min p_wrong=0.065（θ=18°,d=.75），max=0.515。`G_cand>0.4`: n=373，max p_wrong=0.145（θ=4°,d=.35），min=0。→ 正文“最低 5% / 没有一个超过 20%”两句的精确版是“最低 6.5% / 最高 14.5%”（§2.2 B12）。

### 4.5 其它接口实验（`probe_branches.py`, `probe_theta0.py`, `probe_grid_nan*.py`）

- `useExtrinsicGuess=true` + ITERATIVE：3 点可用（给真值 guess 成功）；坏 guess 也收敛回真值（本例）。`useExtrinsicGuess=true` + IPPE_SQUARE：被忽略（结果=generic[0]）。
- 非共面 4 点 + IPPE：0 解（异常被 catch）；4 点 + IPPE_SQUARE 的 z≠0：不报错，2 候选。
- 5 个非共面点 + ITERATIVE：`calibration_base.cpp:1341` 抛异常。
- θ=0：IPPE_SQUARE errs=[0,0]，两候选完全相同（rvec 全 0，t 相同）。排序 `if (reprojErr1 < reprojErr2)` 的并列分支不产生实际差异。
- 同一带噪输入重复 5 次，IPPE 两候选完全一致（确定性，无随机性）。

---

## 5. 按严重度排序的修改建议（给 lead）

1. **【高】给“什么时候会选错”补口径：IPPE 候选 ≠ 默认 solvePnP。** 4.3.2 开头（L852）的“上一小节只说明了输出解怎样从两个候选中得到”与 4.3.1（L839）的“默认不调 IPPE、不试两候选”直接冲突。把 4.3.2 的“翻转率”明确为“显式 `solvePnPGeneric(..., SOLVEPNP_IPPE_SQUARE)` 的两个 IPPE 候选的排序统计”，并在 L880 / 图注 / 4.4 第 3 步 / G.3 / G.4 都加同一限定；标题改为“IPPE 候选何时会排错序（默认 solvePnP 另说）”。建议插入：“默认 `cv2.solvePnP` 没有候选排序这一步；其选支/出错率须直接实测，不能拿本节的翻转率代替。”（实测 N=1000：θ10,d1.2 flip 39.4% vs 默认 aD>15 38.3%；θ20,d1.2 29.0% vs 29.2%；θ2,d1.2 47.3% vs 16.9%。）
2. **【高】把“候选差”与“局部极小差”分开写；θ=2° 的 4°/0.084 m 不能当“损失小”。** 4.3.2 L884 的 4°/0.084 m 是无噪声 **IPPE 候选**差（CSV 的 delta_rot/delta_o）；带噪 N=1000 时 θ=2°,d=1.2 两候选差中位 22.86°/0.472 m，LM 后两极小差中位 22.08°/0.455 m（87% 试次可分辨；无噪声时该点没有第二极小）。若讲局部极小或默认选错损失，要比 4°/0.084 m 大 5 倍以上（lead 独立 N=150：22.66°/0.461 m）。建议把 L884 的 4°/0.084 m 标成“无噪声候选差”，并给图 4-4(c) 加一句“这是候选口径的光心差，不是两极小/默认错支的光心差”。
3. **【高】补“默认 solvePnP 到底怎么给出答案”：初值来源与对应候选。** L839 之后加一段：`findExtrinsicCameraParams2` 的平面初值（SVD 对齐 → findHomography → 列归一化/Rodrigues → LevMarq 20 次 geodesic），不是 IPPE；无噪时=真解=C1，带噪 1395/1400 更接近 C1、默认落点 99.6% 与 C1 的极小同支；**但源码没有“按 RMS 选 C1”这一规则，也有反例**（20°,1.2° 的 trial 15/70：一例 flip 而默认跟了 C2 回真值，一例未 flip 而默认落错谷）。这样读者才知道“默认≈走 C1 的谷”是经验事实，不是算法定义。
4. **【中高】补默认路径漏掉的正常分支（4.3.1 / 4.4 / G.5）。** 非平面 DLT（`W[2]/W[1]>=1e-3`，≥6 点，5 点抛异常）、`useExtrinsicGuess=true`（跳过初值，允许 3 点；对 flags≠ITERATIVE 被忽略）、`findHomography` 在 >4 点时的内部 LM、`checkRange` 失败退化为 R=I/t=0、IPPE 的 `try/catch(...)→0 解`。这些是“正常/错误行为分支”，目前只有“平面四点”一条。
5. **【中】改 L873“两个候选也各自重新拟合了数据”。** 错。IPPE 用一个 H 解析得两候选（`ippe.cpp:121/226, 164, 169-170`），没有逐候选重拟合。建议：“IPPE 用带噪角点先算一个单应 H，再解析地给出两个候选；没有逐候选最小二乘拟合”。同时把“此时比较的是这两个数”限定“仅显式 IPPE 调用”。
6. **【中】披露 IPPE 的 NaN / 异常边界与排序键细节（G.5 / 4.3.1 / 4.4）。** 740 格无噪网格上 `IPPE_SQUARE` 30 格（`IPPE` 27 格）返回两个 NaN 候选；`solvePnPGeneric` 只 catch 异常，不查 NaN，`solvePnP` 仍返回 True。文章自己的 `plot_ch4_risk_map.py:48-83` 已用缩放/换 flag 重试，正文与 G.5 代码没有 `isfinite`。另外“按重投影 RMS 排序”的排序键是 `evalReprojError` 的**归一化像面** RMS（`ippe.cpp:683-715`），不是返回的像素 `reprojectionError`（`solvepnp.cpp:1048-1064`）。
7. **【中低】把“需要/必须从两个 IPPE 候选分别 LM”改成“可以”。** 两候选可能回到同一极小、其它初值也能找到 M2；`solvePnPRefineLM` 的默认 20 次 LM 与内部 LevMarq 也不是同一实现（`solvepnp.cpp:650-710`）。G.5 第 4 步“两条都回同一极小 ⇒ 没有第二极小”逻辑不成立，只能说明这两个初值没找到。
8. **【低】修数值表述。** L884：“G_cand<σ 的格点翻转率最低也有 5%”应为“最低 6.5%”（5.25% 的格子 G_cand=0.491>0.4）；“G_cand>σ…没有一个超过 20%”最好写实测最高 14.5%。另可把 L906 的“噪声本身不会制造新的精确解”与“能造出浅局部极小”分开（θ=10°,d=.5 带噪 198/400 次两 LM 落点差 >1°）。


---

## 6. 复现命令

```powershell
cd F:\working\eesast\sast_weekly1
python research/audit/probe_basic.py        # 算例：default vs IPPE vs LM
python research/audit/probe_init.py          # 复刻 findExtrinsicCameraParams2 初值
python research/audit/probe_default_mc3.py    # N=1500 的 default-vs-flip 对照（主证据，写 probe_default_mc3.json）
python research/audit/probe_default_mc2.py    # N=400 明细，写 mc_th*.npz
python research/audit/probe_examples.py       # 算例几何量 + 反例 trial 15/70
python research/audit/probe_lead_numeric.py   # 候选差 vs 极小差；aD>15；N=1000
python research/audit/probe_grid_nan2.py      # 740 格 NaN 扫描
python research/audit/probe_branches.py       # useExtrinsicGuess / DLT / catch / 错序
python research/audit/probe_csv.py            # CSV 数字核对
```

## 7. 局限

- 数值实验只做了文章的无畸变 pinhole 设置（f=800, 640×480）；没有测带畸变时“排序键（归一化）与返回 reprojectionError（含畸变）”是否可能反序。
- “默认落错谷”需要定义（我用了“有意义双谷”筛子：一极小离真值 <8°、两极小相距 >10°）；换阈值会改变具体数字，但不改变结论方向。
- 只抽了 6 个 (θ,d) 工况做 Monte Carlo；没有做全 740 格默认 solvePnP 的逐格“错谷率”图。
- “aD>15°”只是与 lead/numeric-verifier 对齐的一个粗阈值，不是本文“选错”的严谨定义；严谨定义仍是“落错谷”（见 §1.4 表头）。
- “候选差 vs 极小差”的带噪数字来自 N=1000 的单次抽样（seed 9001/9002/9003）；lead 的独立 N=150 复核为 22.66°/0.461 m，一致。
- 外部断言（PhotonVision 0.2、AprilTag 官方实现、IPPE 论文摘要/README）只做了轻量核对：README 与摘要文字已核；AprilTag 与 PhotonVision 未核。
- 所有判断以本地 `research/opencv-5.0.0` 快照（tag 5.0.0）与 pip 的 opencv-python 5.0.0 为准；不同 build/commit 的行号或行为可能不同。