# 附录：智能家居多用户冲突调控建模与算法细节（可投稿版）

> 本附录为正文方法部分的技术展开，给出可复现实验所需的建模定义、目标函数与算法计算细节。文中符号、参数和公式均与项目实现一致。

---

## 附录 A 符号与集合定义

### A.1 集合与索引

- 场景集合：$\mathcal{S}$，场景索引 $s\in\mathcal{S}$。
- 设备集合：$\mathcal{D}$，设备索引 $d\in\mathcal{D}$。
- 活跃用户集合：$\mathcal{U}$，用户索引 $u\in\mathcal{U}$。
- 指标集合：$\mathcal{K}$，指标索引 $k\in\mathcal{K}$。
- 指标对应设备子集：$\mathcal{D}_k\subseteq\mathcal{D}$。

### A.2 变量与参数

- 设备控制向量：$\mathbf{x}=(x_d)_{d\in\mathcal{D}}$。
- 用户与设备位置：$\mathbf{p}_u=(x_u,y_u,z_u)$，$\mathbf{p}_d=(x_d,y_d,z_d)$。
- 用户偏好：$p_{u,k}$ 或设备映射偏好 $p_{u,d}$。
- 设备边界：$x_d\in[l_d,h_d]$。
- 设备效能：$q_d$（effect strength）。
- 环境基线：$a_k$（ambient state）。
- 距离衰减参数：$\sigma_k, p_k$。
- 融合参数：$\eta_k^{min},\eta_k^{max},\lambda_k$。
- 数值稳定项：$\varepsilon>0$。

### A.3 评价量

- 用户满意度：$s_u\in[0,1]$。
- 场景平均满意度：$\bar{s}$。
- 场景最差满意度：$s_{min}$。
- 场景几何平均满意度：$s_{geo}$。
- 加权平均满意度：$\bar{s}_w$。

---

## 附录 B 场景感知建模

### B.1 三维距离

$$
r_{u,d}=\sqrt{(x_u-x_d)^2+(y_u-y_d)^2+(z_u-z_d)^2}. \tag{B-1}
$$

### B.2 距离衰减权重

$$
\tilde{w}_{u,d}^{(k)}=q_d\exp\left[-\left(\frac{r_{u,d}}{\sigma_k}\right)^{p_k}\right]. \tag{B-2}
$$

### B.3 设备有效输出

$$
v_d=\operatorname{clip}(x_d;l_d,h_d)\cdot\max(0.1,q_d). \tag{B-3}
$$

### B.4 同指标多设备聚合

$$
\hat{z}_{u,k}^{local}=
\frac{\sum_{d\in\mathcal{D}_k}\tilde{w}_{u,d}^{(k)}v_d}
{\sum_{d\in\mathcal{D}_k}\tilde{w}_{u,d}^{(k)}+\varepsilon}. \tag{B-4}
$$

### B.5 温湿度环境融合

最近设备距离：

$$
r_{u,k}^{min}=\min_{d\in\mathcal{D}_k}r_{u,d}. \tag{B-5}
$$

混合系数：

$$
\eta_{u,k}=\eta_k^{min}+(\eta_k^{max}-\eta_k^{min})\exp\left(-\frac{r_{u,k}^{min}}{\lambda_k}\right). \tag{B-6}
$$

最终指标感知值：

$$
\hat{z}_{u,k}=(1-\eta_{u,k})a_k+\eta_{u,k}\hat{z}_{u,k}^{local}. \tag{B-7}
$$

说明：光照与声音采用距离敏感模式，直接令 $\hat{z}_{u,k}=\hat{z}_{u,k}^{local}$。

---

## 附录 C 满意度建模

### C.1 偏差归一化

$$
\delta_{u,k}=\frac{|\hat{z}_{u,k}-p_{u,k}|}{R_k}. \tag{C-1}
$$

### C.2 原始满意度

$$
k_u=0.6(\text{sensitivity}_u+1), \tag{C-2}
$$

$$
s_{u,k}^{raw}=\max\left(0,\ 1-k_u\delta_{u,k},\ 0.3-0.1\cdot\text{sensitivity}_u\right). \tag{C-3}
$$

### C.3 舒适-后悔融合

$$
\text{comfort}_{u,k}=\max(0,s_{u,k}^{raw}),\quad
\text{regret}_{u,k}=\max(0,1-s_{u,k}^{raw}). \tag{C-4}
$$

$$
\text{bias}_u=\frac{\text{sensitivity}_u}{4},\quad
\alpha_u=0.7-0.3\cdot\text{bias}_u. \tag{C-5}
$$

$$
\text{WNC}_{u,k}=\alpha_u\text{comfort}_{u,k}-(1-\alpha_u)\text{regret}_{u,k}. \tag{C-6}
$$

$$
s_{u,k}^{base}=s_{u,k}^{raw}(1-\alpha_u)+\alpha_u\text{comfort}_{u,k}+\alpha_u^2\text{WNC}_{u,k}. \tag{C-7}
$$

### C.4 S 形与损失厌恶映射

$$
m_{u,k}=2(s_{u,k}^{base}-0.5),\quad
\gamma_u=0.88+\left(0.03+0.01\cdot\text{sensitivity}_u\right). \tag{C-8}
$$

$$
T(m)=
\begin{cases}
 m^{\gamma_u}, & m\ge 0,\\
-\lambda|m|^{\gamma_u}, & m<0,
\end{cases}\quad \lambda=2.25. \tag{C-9}
$$

$$
s_{u,k}=0.5+0.5\tanh(2T(m_{u,k})),\quad s_{u,k}\leftarrow\operatorname{clip}(s_{u,k},0,1). \tag{C-10}
$$

### C.5 单用户跨指标聚合（几何平均）

$$
s_u=\exp\left(\frac{1}{|\mathcal{K}_u|}\sum_{k\in\mathcal{K}_u}\log\left(\operatorname{clip}(s_{u,k},10^{-10},1)\right)\right). \tag{C-11}
$$

---

## 附录 D 目标函数与综合评分

### D.1 算法内部标量评分

$$
\bar{s}=\frac{1}{|\mathcal{U}|}\sum_u s_u,\quad
s_{min}=\min_u s_u,\quad
s_{geo}=\exp\left(\frac{1}{|\mathcal{U}|}\sum_u\log s_u\right). \tag{D-1}
$$

$$
J_{scalar}=0.55\bar{s}+0.30s_{min}+0.15s_{geo}. \tag{D-2}
$$

### D.2 NSGA v2/v3 前沿择优评分

$$
\bar{s}_w=\frac{\sum_u w_us_u}{\sum_u w_u}, \tag{D-3}
$$

$$
J_{select}=0.7\bar{s}+0.1\bar{s}_w+0.1s_{min}+0.1s_{geo}. \tag{D-4}
$$

### D.3 跨场景统计指标

$$
\text{AvgSat}_m=\frac{1}{|\mathcal{S}|}\sum_s\bar{s}_m^{(s)},\quad
\text{Worst}_m=\frac{1}{|\mathcal{S}|}\sum_s s_{min,m}^{(s)}. \tag{D-5}
$$

$$
\text{Stability}_m=1-\operatorname{std}\left(\{\bar{s}_m^{(s)}\}_{s\in\mathcal{S}}\right). \tag{D-6}
$$

### D.4 质量分、慢速惩罚与最终分

$$
Q_m=0.50\cdot\text{AvgSat}_m+0.25\cdot\text{Stability}_m+0.25\cdot\text{Worst}_m. \tag{D-7}
$$

$$
t_{thr}=2\cdot t_{med}. \tag{D-8}
$$

$$
P_m=
\begin{cases}
0, & \bar{t}_m\le t_{thr},\\
\min\left(0.08,\ 0.04\left(\frac{\bar{t}_m}{t_{thr}}-1\right)\right), & \bar{t}_m>t_{thr}.
\end{cases} \tag{D-9}
$$

$$
F_m=Q_m-P_m. \tag{D-10}
$$

---

## 附录 E 各算法计算过程

### E.1 简单取平均

$$
x_d=\operatorname{clip}\left(\frac{1}{|\mathcal{U}|}\sum_{u\in\mathcal{U}}p_{u,d},\ l_d,h_d\right), \tag{E-1}
$$

无偏好时 $x_d=(l_d+h_d)/2$。

### E.2 优先级法

$$
u^*=\arg\max_{u\in\mathcal{U}}w_u,\quad
x_d=\operatorname{clip}(p_{u^*,d},l_d,h_d). \tag{E-2}
$$

### E.3 NSGA-II 基础版

- 目标向量：$\mathbf{f}(\mathbf{x})=-\mathbf{s}(\mathbf{x})$。
- 支配判定：
$$
\mathbf{a}\prec\mathbf{b}\iff\forall j\ a_j\le b_j\ \land\ \exists j\ a_j<b_j. \tag{E-3}
$$

拥挤距离更新：

$$
CD_i\leftarrow CD_i+\frac{f_{i+1}^{(m)}-f_{i-1}^{(m)}}{f_{max}^{(m)}-f_{min}^{(m)}}. \tag{E-4}
$$

SBX：

$$
\beta=
\begin{cases}
(2u)^{\frac{1}{\eta_c+1}}, & u\le 0.5,\\
\left(\frac{1}{2(1-u)}\right)^{\frac{1}{\eta_c+1}}, & u>0.5,
\end{cases} \tag{E-5}
$$

$$
\mathbf{c}_1=\frac{(1+\beta)\mathbf{p}_1+(1-\beta)\mathbf{p}_2}{2},\quad
\mathbf{c}_2=\frac{(1-\beta)\mathbf{p}_1+(1+\beta)\mathbf{p}_2}{2}. \tag{E-6}
$$

多项式变异：

$$
\delta=
\begin{cases}
(2u)^{\frac{1}{\eta_m+1}}-1, & u<0.5,\\
1-(2(1-u))^{\frac{1}{\eta_m+1}}, & u\ge 0.5,
\end{cases} \tag{E-7}
$$

$$
x'_j=\operatorname{clip}(x_j+\delta(h_j-l_j),l_j,h_j). \tag{E-8}
$$

### E.4 NSGA-II v2

扩展目标向量：

$$
\mathbf{f}(\mathbf{x})=[-\mathbf{s},-\bar{s},-\bar{s}_w,-s_{min},-s_{geo}]. \tag{E-9}
$$

第一前沿最终部署解按 $J_{select}$ 选取。

### E.5 NSGA-II v3

- 复杂度：$C=|\mathcal{U}|\cdot|\mathcal{D}|$。
- 按 $C$ 自适应调整种群与迭代预算。
- 使用向量化非支配排序。
- 若连续 patience 代改进小于 $\delta$，提前停止。

### E.6 PSO

$$
\mathbf{v}_i^{t+1}=w\mathbf{v}_i^t+c_1\mathbf{r}_1\odot(\mathbf{p}_i-\mathbf{x}_i^t)+c_2\mathbf{r}_2\odot(\mathbf{g}-\mathbf{x}_i^t), \tag{E-10}
$$

$$
\mathbf{x}_i^{t+1}=\operatorname{clip}(\mathbf{x}_i^t+\mathbf{v}_i^{t+1};\mathbf{l},\mathbf{h}). \tag{E-11}
$$

### E.7 PSO + NSGA-II v3 Hybrid

- 阶段 1：PSO 生成精英种子集合 $\mathcal{E}$。
- 阶段 2：按注入比例 $\rho\in[\rho_{min},\rho_{max}]$ 注入 NSGA 初始种群。
- 阶段 3：NSGA v3 精修并择优。

平台期（精英分差与方差较小）时降低注入比例并增加 NSGA 代数预算。

### E.8 HHO（2019）

$$
E=E_1E_0,\quad E_1=2\left(1-\frac{t}{T}\right),\quad E_0\sim U(-1,1). \tag{E-12}
$$

探索阶段（$|E|\ge1$）：

$$
\mathbf{x}_i^{t+1}=\mathbf{x}_{rand}^t-q\left|\mathbf{x}_{rand}^t-2r\mathbf{x}_i^t\right|. \tag{E-13}
$$

开发阶段（$|E|<1$）：

$$
\mathbf{x}_i^{t+1}=\mathbf{x}_{rabbit}^t-E\left|\mathbf{x}_{rabbit}^t-\mathbf{x}_i^t\right|, \tag{E-14}
$$

或

$$
\mathbf{x}_i^{t+1}=(\mathbf{x}_{rabbit}^t-\bar{\mathbf{x}}^t)-E\left|2r\mathbf{x}_{rabbit}^t-\mathbf{x}_i^t\right|. \tag{E-15}
$$

### E.9 SMA（2020）

$$
p_i=\tanh\left(|f_i-f_{best}|\right). \tag{E-16}
$$

$$
w_i=1+\xi_i\log_{10}\left(\frac{f_{best}-f_i}{f_{best}-f_{worst}+10^{-12}}+1\right). \tag{E-17}
$$

更新：

$$
\mathbf{x}_i^{t+1}=\mathbf{x}_{best}^t+\mathbf{v}_b\odot(w_i\mathbf{x}_j^t-\mathbf{x}_k^t), \quad \text{if rand}<p_i, \tag{E-18}
$$

$$
\mathbf{x}_i^{t+1}=\mathbf{v}_c\odot\mathbf{x}_i^t, \quad \text{otherwise}. \tag{E-19}
$$

其中

$$
\mathbf{v}_b\sim U(-a,a),\ \mathbf{v}_c\sim U(-b,b),\ a=\operatorname{arctanh}\left(1-\frac{t}{T}\right),\ b=1-\frac{t}{T}. \tag{E-20}
$$

### E.10 AO（2021）

设 $\pi=t/T$。

探索阶段（$\pi<0.5$）：

$$
\mathbf{x}_i^{t+1}=\mathbf{x}_{best}^t(1-\pi)+\bar{\mathbf{x}}^t(r_2-\pi), \tag{E-21}
$$

或

$$
\mathbf{x}_i^{t+1}=\mathbf{x}_{rand}^t+r_2(\bar{\mathbf{x}}^t-\mathbf{x}_{rand}^t). \tag{E-22}
$$

开发阶段（$\pi\ge0.5$）：

$$
\mathbf{x}_i^{t+1}=\mathbf{x}_{best}^t+r_2(\mathbf{x}_{best}^t-\mathbf{x}_i^t), \tag{E-23}
$$

或

$$
\mathbf{x}_i^{t+1}=\mathbf{x}_{best}^t+(\mathbf{c}-\mathbf{x}_i^t)(1-\pi)(2r_2-1). \tag{E-24}
$$

---

## 附录 F 结果指标对应关系

- 平均满意度：$\text{AvgSat}$。
- 最差保障：$\text{Worst}$。
- 稳定性：$\text{Stability}$。
- 质量得分：$Q$。
- 综合得分：$F=Q-P$。

---

## 附录 G 复现清单

1. 固定随机种子（默认 2026）。
2. 固定数据集与抽样规则（generated_1000 口径）。
3. 统一跨算法评分口径（式 D-7 到 D-10）。
4. 保存场景级原始结果用于复核稳定性与尾部保障。

---

## 附录 H 实现位置索引

- 场景与感知：core/scenario.py
- 满意度：core/user.py
- 综合评分与惩罚：visual/visual.py
- 简单平均：solvers/average_solver.py
- 优先级：solvers/priority_solver.py
- NSGA-II 基础：solvers/nsga2_quantity_first_solver.py
- NSGA-II v2：solvers/nsga2_v2_solver.py
- NSGA-II v3：solvers/nsga2_v3_solver.py
- PSO：solvers/pso_solver.py
- PSO-NSGA 混合：solvers/pso_nsga2_v3_hybrid_solver.py
- HHO/SMA/AO：solvers/hho_solver.py、solvers/sma_solver.py、solvers/ao_solver.py
