# 智能家居多用户冲突调控项目建模说明（论文风格）

## 0. 记号约定

- 场景集合：$\mathcal{S}$，单个场景记为 $s\in\mathcal{S}$。
- 设备集合：$\mathcal{D}$，设备 $d\in\mathcal{D}$。
- 活跃用户集合：$\mathcal{U}$，用户 $u\in\mathcal{U}$。
- 设备控制向量：$\mathbf{x}=(x_d)_{d\in\mathcal{D}}$。
- 用户坐标与设备坐标：$\mathbf{p}_u=(x_u,y_u,z_u)$，$\mathbf{p}_d=(x_d,y_d,z_d)$。
- 用户对指标/设备偏好值：$p_{u,k}$ 或 $p_{u,d}$。
- 用户满意度：$s_u\in[0,1]$。

---

## 1. 场景建模（含距离计算与参数含义）

### 1.1 设备-用户三维距离

代码中采用三维欧氏距离：

$$
r_{u,d}=\|\mathbf{p}_u-\mathbf{p}_d\|_2
=\sqrt{(x_u-x_d)^2+(y_u-y_d)^2+(z_u-z_d)^2}.
$$

### 1.2 距离衰减权重

对指标 $k$（如 light/sound/temperature/humidity），设备 $d$ 对用户 $u$ 的影响权重：

$$
\tilde{w}_{u,d}^{(k)} = q_d\exp\left[-\left(\frac{r_{u,d}}{\sigma_k}\right)^{p_k}\right],
$$

其中：
- $q_d$：设备效能系数（effect_strength）。
- $\sigma_k$：衰减尺度参数，越大表示影响范围越广。
- $p_k$：衰减形状参数，越大表示近距离优势更明显。

### 1.3 设备输出的效能映射

设备原始控制值先经边界裁剪，再按效能缩放：

$$
v_d = \operatorname{clip}(x_d; l_d,h_d)\cdot \max(0.1,q_d).
$$

### 1.4 同指标多设备局部感知聚合

对指标 $k$，用户局部感知值为加权均值：

$$
\hat{z}_{u,k}^{\text{local}}
=\frac{\sum_{d\in\mathcal{D}_k}\tilde{w}_{u,d}^{(k)}v_d}
{\sum_{d\in\mathcal{D}_k}\tilde{w}_{u,d}^{(k)}+\varepsilon},
$$

其中 $\mathcal{D}_k$ 为指标 $k$ 对应设备集合，$\varepsilon$ 为数值稳定项。

### 1.5 与环境基线融合（温湿度）

- 对光照/声音（distance_sensitive=True）：直接取局部感知值。
- 对温湿度：采用“环境基线 + 局部设备影响”融合。

先定义最近设备距离：

$$
r^{\min}_{u,k}=\min_{d\in\mathcal{D}_k} r_{u,d}.
$$

再定义混合系数：

$$
\eta_{u,k}=\eta_k^{\min}+\left(\eta_k^{\max}-\eta_k^{\min}\right)
\exp\left(-\frac{r^{\min}_{u,k}}{\lambda_k}\right).
$$

最终感知指标值：

$$
\hat{z}_{u,k}=(1-\eta_{u,k})\,a_k+\eta_{u,k}\,\hat{z}_{u,k}^{\text{local}},
$$

其中 $a_k$ 为环境基线（ambient_state）。

### 1.6 参数语义

- $\sigma_k$：感知扩散半径。
- $p_k$：衰减陡峭度。
- $\eta_k^{\min},\eta_k^{\max}$：设备影响下限/上限。
- $\lambda_k$：随距离衰减速度。
- $q_d$：设备效能强弱。
- $\varepsilon$：防除零稳定参数。

---

## 2. 满意度建模

### 2.1 偏差归一化

设用户理想偏好为 $p_{u,k}$（或映射到设备维度），实际感知为 $\hat{z}_{u,k}$，设备/指标范围长度为 $R_k$：

$$
\delta_{u,k}=\frac{|\hat{z}_{u,k}-p_{u,k}|}{R_k}.
$$

### 2.2 原始满意度（线性衰减 + 下限）

代码中定义：

$$
k_u=0.6\,(\text{sensitivity}_u+1),
$$

$$
s^{\text{raw}}_{u,k}=\max\left(0,\;1-k_u\delta_{u,k},\;0.3-0.1\,\text{sensitivity}_u\right).
$$

### 2.3 舒适-后悔组合（Prospect 风格）

定义：

$$
\text{comfort}_{u,k}=\max(0,s^{\text{raw}}_{u,k}),
\qquad
\text{regret}_{u,k}=\max(0,1-s^{\text{raw}}_{u,k}).
$$

偏置项与权重：

$$
\text{bias}_u=\frac{\text{sensitivity}_u}{4},
\qquad
\alpha_u=0.7-0.3\,\text{bias}_u.
$$

净舒适度：

$$
\text{WNC}_{u,k}=\alpha_u\,\text{comfort}_{u,k}-(1-\alpha_u)\,\text{regret}_{u,k}.
$$

基础满意度：

$$
s^{\text{base}}_{u,k}
=s^{\text{raw}}_{u,k}(1-\alpha_u)
+\alpha_u\,\text{comfort}_{u,k}
+\alpha_u^2\,\text{WNC}_{u,k}.
$$

### 2.4 S 形映射（含损失厌恶）

先映射到中心化变量：

$$
m_{u,k}=2\left(s^{\text{base}}_{u,k}-0.5\right),
\qquad
\gamma_u=0.88+\left(0.03+0.01\,\text{sensitivity}_u\right).
$$

设损失厌恶系数 $\lambda=2.25$，分段：

$$
T(m)=
\begin{cases}
 m^{\gamma_u}, & m\ge 0,\\
-\lambda\,|m|^{\gamma_u}, & m<0.
\end{cases}
$$

最终单指标满意度：

$$
s_{u,k}=0.5+0.5\tanh\left(2\,T(m_{u,k})\right),
\qquad s_{u,k}\leftarrow \operatorname{clip}(s_{u,k},0,1).
$$

### 2.5 单用户跨指标综合满意度（几何平均）

若用户 $u$ 在场景中涉及指标集合 $\mathcal{K}_u$，则：

$$
s_u=
\exp\left(
\frac{1}{|\mathcal{K}_u|}
\sum_{k\in\mathcal{K}_u}
\log\left(\operatorname{clip}(s_{u,k},10^{-10},1)\right)
\right).
$$

说明：几何平均能抑制“短板指标”，体现多指标一致性要求。

---

## 3. 目标函数建模（最终得分、加权满意度、最差保障）

本项目存在两层目标：

1) 算法内部搜索评分（不同算法可不同）。
2) 跨算法实验评估最终得分（统一用于排名）。

### 3.1 算法内部标量评分（单目标元启发式基类）

对满意度向量 $\mathbf{s}=(s_u)_{u\in\mathcal{U}}$：

$$
\bar{s}=\frac{1}{|\mathcal{U}|}\sum_u s_u,
\qquad
s_{\min}=\min_u s_u,
\qquad
s_{\text{geo}}=\exp\left(\frac{1}{|\mathcal{U}|}\sum_u\log s_u\right).
$$

基类评分函数：

$$
J_{\text{scalar}}=0.55\bar{s}+0.30s_{\min}+0.15s_{\text{geo}}.
$$

### 3.2 NSGA-II v2/v3 前沿择优评分（部署解选择）

引入用户权重 $w_u$ 的加权均值：

$$
\bar{s}_w=\frac{\sum_u w_u s_u}{\sum_u w_u}.
$$

前沿解选择分：

$$
J_{\text{select}}=0.7\bar{s}+0.1\bar{s}_w+0.1s_{\min}+0.1s_{\text{geo}}.
$$

### 3.3 跨场景统计量

设方法 $m$ 在场景级平均满意度序列为 $\{\bar{s}^{(s)}_m\}_{s\in\mathcal{S}}$，最差满意度序列为 $\{s_{\min,m}^{(s)}\}_{s\in\mathcal{S}}$：

$$
\text{AvgSat}_m=\frac{1}{|\mathcal{S}|}\sum_s \bar{s}^{(s)}_m,
$$

$$
\text{Worst}_m=\frac{1}{|\mathcal{S}|}\sum_s s_{\min,m}^{(s)},
$$

$$
\text{Stability}_m=1-\operatorname{std}\left(\{\bar{s}^{(s)}_m\}_s\right).
$$

### 3.4 质量分与最终分

质量分：

$$
Q_m=0.50\,\text{AvgSat}_m+0.25\,\text{Stability}_m+0.25\,\text{Worst}_m.
$$

设方法平均耗时为 $\bar{t}_m$，各方法平均耗时中位数为 $t_{\text{med}}$，阈值：

$$
t_{\text{thr}}=2t_{\text{med}}.
$$

慢速惩罚（分段）：

$$
P_m=
\begin{cases}
0, & \bar{t}_m\le t_{\text{thr}},\\
\min\left(0.08,\;0.04\left(\frac{\bar{t}_m}{t_{\text{thr}}}-1\right)\right), & \bar{t}_m> t_{\text{thr}}.
\end{cases}
$$

最终得分：

$$
F_m=Q_m-P_m.
$$

这就是实验输出中的“综合得分”。

---

## 4. 各算法计算方法

以下按项目中启用/常用方法说明。

### 4.1 简单取平均（Simple Average）

对每个设备 $d$：

$$
x_d=\operatorname{clip}\left(\frac{1}{|\mathcal{U}|}\sum_{u\in\mathcal{U}}p_{u,d},\;l_d,h_d\right),
$$

若无偏好则取中点 $\frac{l_d+h_d}{2}$。

### 4.2 优先级法（Priority）

选权重最大用户：

$$
u^*=\arg\max_{u\in\mathcal{U}} w_u,
$$

然后：

$$
x_d=\operatorname{clip}(p_{u^*,d},l_d,h_d),
$$

缺失时取中点。

### 4.3 NSGA-II（quantity-first 基础版）

- 目标向量：$\mathbf{f}(\mathbf{x})=-\mathbf{s}(\mathbf{x})$（逐用户满意度取负，转最小化）。
- 非支配排序：
  $$
  \mathbf{a}\prec\mathbf{b}
  \iff
  \forall j,\;a_j\le b_j\;\land\;\exists j,\;a_j<b_j.
  $$
- 拥挤距离：在每个前沿上按各目标归一化间隔求和。
- 选择：低 rank 优先；同 rank 下拥挤距离大者优先。
- 交叉：SBX（模拟二进制交叉）。
- 变异：多项式变异。

对同一前沿中的个体 $i$，其拥挤距离（第 $m$ 个目标）实现为：

$$
CD_i \leftarrow CD_i +
\frac{f_{i+1}^{(m)}-f_{i-1}^{(m)}}{f_{\max}^{(m)}-f_{\min}^{(m)}},
$$

边界个体拥挤距离记为 $+\infty$。

SBX（代码口径）中，若 $u\sim U(0,1)$，则

$$
\beta=
\begin{cases}
(2u)^{\frac{1}{\eta_c+1}}, & u\le 0.5,\\
\left(\frac{1}{2(1-u)}\right)^{\frac{1}{\eta_c+1}}, & u>0.5,
\end{cases}
$$

$$
\mathbf{c}_1=\tfrac12\big((1+\beta)\mathbf{p}_1+(1-\beta)\mathbf{p}_2\big),\quad
\mathbf{c}_2=\tfrac12\big((1-\beta)\mathbf{p}_1+(1+\beta)\mathbf{p}_2\big).
$$

多项式变异（代码口径）中：

$$
\delta=
\begin{cases}
(2u)^{\frac{1}{\eta_m+1}}-1, & u<0.5,\\
1-\big(2(1-u)\big)^{\frac{1}{\eta_m+1}}, & u\ge 0.5,
\end{cases}
$$

$$
x'_j=\operatorname{clip}\big(x_j+\delta(h_j-l_j),\,l_j,h_j\big).
$$

### 4.4 NSGA-II v2（热启动 + 联合目标）

在 NSGA-II 基础上扩展目标：

$$
\mathbf{f}(\mathbf{x})=
\big[-\mathbf{s}(\mathbf{x}),-\bar{s},-\bar{s}_w,-s_{\min},-s_{\text{geo}}\big].
$$

并在第一前沿按 $J_{\text{select}}$ 选部署解。

### 4.5 NSGA-II v3（效率增强）

1) 自适应预算：按复杂度 $C=|\mathcal{U}|\cdot|\mathcal{D}|$ 调整 $(\text{pop},\text{gen})$。  
2) 向量化非支配排序，降低 Python 循环开销。  
3) 早停：若连续 patience 代最优前沿分提升小于 $\delta$，提前终止。

### 4.6 PSO（粒子群）

第 $t$ 轮对第 $i$ 个粒子：

$$
\mathbf{v}_i^{t+1}=w\mathbf{v}_i^t+c_1\mathbf{r}_1\odot(\mathbf{p}_i-\mathbf{x}_i^t)+c_2\mathbf{r}_2\odot(\mathbf{g}-\mathbf{x}_i^t),
$$

$$
\mathbf{x}_i^{t+1}=\operatorname{clip}(\mathbf{x}_i^t+\mathbf{v}_i^{t+1};\mathbf{l},\mathbf{h}).
$$

其中 $\mathbf{p}_i$ 为个体历史最优，$\mathbf{g}$ 为群体最优，$\odot$ 为逐元素乘。

### 4.7 PSO + NSGA-II v3 Hybrid

两阶段：

1) PSO 阶段：产生精英种子集合 $\mathcal{E}$。  
2) 注入阶段：以比例 $\rho\in[\rho_{\min},\rho_{\max}]$ 将 $\mathcal{E}$ 注入 NSGA 初始种群。  
3) NSGA-v3 阶段：执行多目标精修 + 早停。

注入策略受 PSO 精英分差/方差控制；平台期（分差小）时降低注入比并增加 NSGA 代数预算。

### 4.8 HHO（2019）

核心变量：逃逸能量

$$
E=E_1E_0,
\quad
E_1=2\left(1-\frac{t}{T}\right),
\quad
E_0\sim U(-1,1).
$$

- $|E|\ge 1$：探索更新（围绕随机鹰扩散）。
- $|E|<1$：开发更新（围绕兔子解围捕收缩）。

按代码中的两类更新写为：

探索阶段（$|E|\ge 1$）：

$$
\mathbf{x}_i^{t+1}=\mathbf{x}_{\text{rand}}^t-q\left|\mathbf{x}_{\text{rand}}^t-2r\mathbf{x}_i^t\right|.
$$

开发阶段（$|E|<1$）有两种：

$$
\mathbf{x}_i^{t+1}=\mathbf{x}_{\text{rabbit}}^t-E\left|\mathbf{x}_{\text{rabbit}}^t-\mathbf{x}_i^t\right|,
$$

或

$$
\mathbf{x}_i^{t+1}=
\big(\mathbf{x}_{\text{rabbit}}^t-\bar{\mathbf{x}}^t\big)
-E\left|2r\mathbf{x}_{\text{rabbit}}^t-\mathbf{x}_i^t\right|.
$$

其中 $q,r\sim U(0,1)$，$\bar{\mathbf{x}}^t$ 为群体均值。

### 4.9 SMA（2020）

- 依据当前最优/最差适应度差构造权重 $w_i$。
- 接近概率：

$$
p_i=\tanh\left(|f_i-f_{\text{best}}|\right).
$$

- 以概率 $p_i$ 在“向最优靠拢”与“收缩漂移”之间切换更新。

代码中权重构造（设当前最优/最差适应度分别为 $f_{\text{best}},f_{\text{worst}}$）：

$$
w_i = 1 + \xi_i\log_{10}\left(\frac{f_{\text{best}}-f_i}{f_{\text{best}}-f_{\text{worst}}+10^{-12}}+1\right),
\quad \xi_i\sim U(0,1).
$$

更新式（概率切换）：

$$
\mathbf{x}_i^{t+1}=
\mathbf{x}_{\text{best}}^t+\mathbf{v}_b\odot\big(w_i\mathbf{x}_j^t-\mathbf{x}_k^t\big),
\quad \text{if } \operatorname{rand}<p_i,
$$

$$
\mathbf{x}_i^{t+1}=\mathbf{v}_c\odot\mathbf{x}_i^t,
\quad \text{otherwise},
$$

其中 $\mathbf{v}_b\sim U(-a,a)$，$\mathbf{v}_c\sim U(-b,b)$，

$$
a=\operatorname{arctanh}\left(1-\frac{t}{T}\right),\qquad b=1-\frac{t}{T}.
$$

### 4.10 AO（2021）

- 前半程（探索）与后半程（开发）双阶段策略切换。  
- 探索：围绕随机个体和群体均值大步搜索。  
- 开发：围绕当前最优和中心点局部强化。

令进度 $\pi=t/T$，群体均值 $\bar{\mathbf{x}}^t$，中心点 $\mathbf{c}=\frac{\mathbf{l}+\mathbf{h}}{2}$。

探索阶段（$\pi<0.5$）代码对应两种更新：

$$
\mathbf{x}_i^{t+1}=\mathbf{x}_{\text{best}}^t(1-\pi)+\bar{\mathbf{x}}^t(r_2-\pi),
$$

或

$$
\mathbf{x}_i^{t+1}=\mathbf{x}_{\text{rand}}^t+r_2\big(\bar{\mathbf{x}}^t-\mathbf{x}_{\text{rand}}^t\big).
$$

开发阶段（$\pi\ge 0.5$）代码对应两种更新：

$$
\mathbf{x}_i^{t+1}=\mathbf{x}_{\text{best}}^t+r_2\big(\mathbf{x}_{\text{best}}^t-\mathbf{x}_i^t\big),
$$

或

$$
\mathbf{x}_i^{t+1}=\mathbf{x}_{\text{best}}^t+(\mathbf{c}-\mathbf{x}_i^t)(1-\pi)(2r_2-1),
$$

其中 $r_2\sim U(0,1)$。

---

## 5. 与实验输出指标的一一对应

- 平均满意度：对应上文 $\text{AvgSat}_m$。  
- 最差保障：对应上文 $\text{Worst}_m$。  
- 稳定性：对应上文 $\text{Stability}_m$。  
- 质量得分：对应上文 $Q_m$。  
- 综合得分：对应上文 $F_m=Q_m-P_m$。  

---

## 6. 复现建议（简版）

1. 固定随机种子（项目默认 2026）。  
2. 固定数据集（generated_1000）与场景抽样规则。  
3. 对每算法保留相同评价口径：$Q_m$ 与 $F_m$。  
4. 输出并保存场景级结果，便于复核稳定性与尾部保障。

---

## 7. 代码来源（主要）

- core/scenario.py：场景感知建模、距离与融合。  
- core/user.py：满意度函数与 S 形映射。  
- visual/visual.py：跨场景质量分、慢速惩罚、最终综合得分。  
- solvers/average_solver.py：简单平均法。  
- solvers/priority_solver.py：优先级法。  
- solvers/nsga2_quantity_first_solver.py：NSGA-II 基础版。  
- solvers/nsga2_v2_solver.py：NSGA-II v2。  
- solvers/nsga2_v3_solver.py：NSGA-II v3。  
- solvers/pso_solver.py：PSO。  
- solvers/pso_nsga2_v3_hybrid_solver.py：PSO-NSGA 混合。  
- solvers/hho_solver.py、solvers/sma_solver.py、solvers/ao_solver.py：三种高级算法。
