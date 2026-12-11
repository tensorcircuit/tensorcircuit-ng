<h1 align="center"> TENSORCIRCUIT-NG </h1>

<p align="center">
  <!-- tests (GitHub actions) -->
  <a href="https://github.com/tensorcircuit/tensorcircuit-ng/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/tensorcircuit/tensorcircuit-ng/ci.yml?branch=master" />
  </a>
  <!-- docs -->
  <a href="https://tensorcircuit-ng.readthedocs.io/">
    <img src="https://img.shields.io/badge/docs-link-green.svg?logo=read-the-docs"/>
  </a>
  <!-- arXiv 2205.10091 -->
  <a href="https://arxiv.org/abs/2205.10091">
    <img src="https://img.shields.io/badge/arXiv-2205.10091-teal.svg"/>
  </a>
  <!-- Quantum Sci. Technol. 11, 0450h4 (2026) -->
  <a href="https://doi.org/10.1088/2058-9565/aec6d4">
    <img src="https://img.shields.io/badge/DOI-10.1088%2F2058--9565%2Faec6d4-teal.svg"/>
  </a>
  <!-- PyPI -->
  <a href="https://pypi.org/project/tensorcircuit-ng/">
    <img src="https://img.shields.io/pypi/v/tensorcircuit-ng.svg?logo=pypi"/>
  </a>
  <!-- License -->
  <a href="https://github.com/tensorcircuit/tensorcircuit-ng/blob/master/LICENSE">
    <img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg?logo=apache"/>
  </a>
</p>

<p align="center"> <a href="https://github.com/tensorcircuit/tensorcircuit-ng/blob/master/README.md">English</a> |  简体中文 </p>

TensorCircuit-NG 是[下一代开源高性能量子软件框架](https://tensorcircuit-ng.readthedocs.io/en/latest/platform/index.html)，也是面向智能体量子科研的[AI 原生运行时](https://tensorcircuit-ng.readthedocs.io/en/latest/agent_landing/index.html)。

TensorCircuit-NG 基于张量网络引擎构建，完美支持自动微分、即时编译、硬件加速、向量并行化和分布式训练，为量子编程提供统一的基础设施和接口。它可以无缝编织量子线路、神经网络和张量网络，具备极高的模拟效率和灵活性。

TensorCircuit-NG 建立在现代机器学习框架 Jax, TensorFlow, PyTorch 之上，支持机器学习后端无关的统一界面。 其特别适用于理想情况、含噪声情况、稳定子情况、可控近似情况、连续动力学情况及费米子情况下，大规模量子经典混合范式和变分量子算法的高效模拟。其可以高效地编织和模拟量子线路、张量网络和神经网络组成的混合计算图。

TensorCircuit-NG 现在支持真实量子硬件连接和实验，并提供优雅的 CPU/GPU/QPU 硬件混合部署训练方案。

TensorCircuit-NG 是 TensorCircuit 在技术与架构上的演进版本，由原核心开发团队领导并持续维护。本仓库填补了旧有镜像在维护上的空白（如对 numpy > 2.0 和 qiskit > 1.0 的支持）并实现了大幅的功能增强。作为[完全兼容](https://tensorcircuit-ng.readthedocs.io/en/latest/faq.html#what-is-the-relation-between-tensorcircuit-and-tensorcircuit-ng)的无缝替代方案，TensorCircuit-NG 提供了下一代量子计算模拟能力，包括稳定子（stabilizer）、量子多能级（qudit）、模拟（analog）及对称性（symmetric）线路模拟，以及支持多节点、多 GPU 的分布式大规模模拟。

> **新的配套项目：** 我们最近发布了 [TenCirPauli](https://github.com/tensorcircuit/TenCirPauli)。这是一个 Python-first、Rust-native 的配套项目，为 TensorCircuit-NG 提供原生 Pauli propagation 和固定粒子数的 U(1) 量子线路执行能力。

## 入门

请从 [完整文档](https://tensorcircuit-ng.readthedocs.io/) 中的 [快速上手](https://tensorcircuit-ng.readthedocs.io/en/latest/quickstart.html) 开始。

有关软件用法，算法实现和工程范式演示的更多信息和介绍，请参阅 200+ [示例脚本](https://github.com/tensorcircuit/tensorcircuit-ng/tree/master/examples) 和 40+ [案例教程](https://tensorcircuit-ng.readthedocs.io/en/latest/#tutorials)。 [测试](https://github.com/tensorcircuit/tensorcircuit-ng/tree/master/tests) 用例和 API docstring 也提供了丰富的使用信息。

### 智能体量子科研 (推荐)

TensorCircuit-NG 不只是用于生成代码，也为 AI Agent 提供开展量子科研所需的上下文、规则、技能和执行后端。若使用 AI 编程助手（如 Claude Code, Cursor, CodeX）编写 TC-NG 应用，我们强烈建议**直接在克隆的本地代码库中进行开发**，以便为 AI 提供更丰富的上下文。

在 [ORBIT-Q 基准](https://sxzgroup.github.io/ORBIT-Q/)中，TensorCircuit-NG 在被评估的量子软件框架中取得了领先的 Agent 解题成功率和运行效率。

1.  **丰富上下文：** `examples/` 中的 100 多个脚本和 `tests/` 中的大量测试用例提供了至关重要的参考，能显著减少 AI 幻觉。
2.  **内置规则：** 我们提供了专门的 [AGENTS.md](https://github.com/tensorcircuit/tensorcircuit-ng/blob/master/AGENTS.md) 文件。它是 AI 助手的“开发手册”（类似 `CLAUDE.md`），定义了编码标准和最佳实践，确保生成的代码符合 TC-NG 调用范式。
3.  **专用智能体技能 (Agentic Skills)：** `.agents/skills/` 目录包含了一系列工作流，引导 AI 助手完成复杂的跨步骤任务.


**建议工作流：**

1.  克隆仓库：`git clone https://github.com/tensorcircuit/tensorcircuit-ng.git`
2.  切换到本地实验分支：`git checkout -b my-playground`，以防弄乱原始仓库。
3.  在 AI IDE 中打开仓库文件夹，即可开始开始基于 TC-NG 的应用和研究。

现在，快来体验通过自然语言开展量子科研吧！通过将极致性能与意图驱动的智能体工作流（`.agents/skills/`）无缝集成，TC-NG 帮助研究人员从科研问题出发，完成实现、探索、优化、验证和可复用科研产物的生成。

您可以参考相关的 AI 原生文档：[Devin Deepwiki](https://deepwiki.com/tensorcircuit/tensorcircuit-ng), [Google Code Wiki](https://codewiki.google/github.com/tensorcircuit/tensorcircuit-ng) 和 [Context7 MCP](https://context7.com/tensorcircuit/tensorcircuit-ng).

初学者也可以参考[量子计算教程](https://github.com/sxzgroup/qc_lecture)学习量子计算基础和 TensorCircuit-NG 的典型用法.

以下是一些最简易的演示。

- 电路操作:

```python
import tensorcircuit as tc
c = tc.Circuit(2)
c.H(0)
c.CNOT(0,1)
c.rx(1, theta=0.2)
print(c.wavefunction())
print(c.expectation_ps(z=[0, 1]))
print(c.sample(allow_state=True, batch=1024, format="count_dict_bin"))
```

- 运行时特性设置:

```python
tc.set_backend("jax")
tc.set_dtype("complex128")
tc.set_contractor("cotengra")
```

- 使用即时编译 + 自动微分:

```python
def forward(theta):
    c = tc.Circuit(2)
    c.R(0, theta=theta, alpha=0.5, phi=0.8)
    return tc.backend.real(c.expectation((tc.gates.z(), [0])))

g = tc.backend.grad(forward)
g = tc.backend.jit(g)
theta = tc.array_to_tensor(1.0)
print(g(theta))
```

## 安装

该包是用纯 Python 编写的，可以通过 pip 直接获取：

```python
pip install tensorcircuit-ng
```

我们推荐安装时同时安装 JAX，这可以通过以下安装可选项实现：

```python
pip install tensorcircuit-ng[jax]
```

其他安装选项包括： `[torch]`, `[tensorflow]`, `[qiskit]` 和 `[cloud]`。

此外我们有每日发布的最新版本 pip package，可以尝鲜开发的最新功能，请通过以下方式安装:

```python
pip uninstall tensorcircuit-ng
pip install tensorcircuit-nightly
```

## 优势

- 基于张量网络模拟引擎

- 即时编译、自动微分、向量并行化兼容

- GPU 支持、量子硬件支持、混合部署方案支持

- 高性能原生，分布式多卡多节点支持

- 效率
  - 时间：与 TFQ, Pennylane, CuQuantum, TorchQuantum 或 Qiskit 相比，加速 10 到 10^6+ 倍

  - 空间：[1000+ qubits 1D VQE 工作流](https://re-ra.xyz/%E5%9F%BA%E4%BA%8E-TensorCircuit-NG-%E7%9A%84%E5%8D%83%E6%AF%94%E7%89%B9%E4%B8%87%E5%8F%82%E6%95%B0%E5%85%A8%E6%A2%AF%E5%BA%A6%E9%87%8F%E5%AD%90%E7%AE%97%E6%B3%95%E8%AE%AD%E7%BB%83/)（收敛能量误差：< 0.5%）

- 优雅
  - 灵活性：自定义张量收缩、多种 ML 后端/接口选择、多种数值精度、多种量子硬件

  - API 设计：人类可理解的量子，更少的代码，更多的可能

## 可执行科研 Hub

[可执行科研 Hub](https://tensorcircuit-ng.readthedocs.io/en/latest/reproduce/index.html) 是 TensorCircuit-NG 智能体科研技术栈中的“文献到科研产物”层。每篇论文都被整理为包含实现代码、目标图表、后端、规模化策略和验证上下文的可运行、带元数据、可检查的科研资产。

**[浏览可执行科研 Hub](https://tensorcircuit-ng.readthedocs.io/en/latest/reproduce/index.html)**，或查看 [examples/reproduce_papers](https://github.com/tensorcircuit/tensorcircuit-ng/tree/master/examples/reproduce_papers) 中的源代码。这里的复现是一段约 300 行以内的自包含脚本；更重的复现、或需要沉淀可复用组件的，属于下游的 [TenCirLab](https://github.com/tensorcircuit/TenCirLab)。更完整的智能体科研工作流请参阅[智能体量子科研文档](https://tensorcircuit-ng.readthedocs.io/en/latest/agentic.html)。

## 贡献

### 现况

该项目由 [Shi-Xin Zhang](https://github.com/refraction-ray) 创造并维护。当前核心作者包括 [Shi-Xin Zhang](https://github.com/refraction-ray) 和 [Yu-Qin Chen](https://github.com/yutuer21)。我们也感谢来自开源社区的[贡献](https://github.com/tensorcircuit/tensorcircuit-ng/graphs/contributors)。

### 引用

如果该软件对您的研究有帮助, 请引用我们发表的两版白皮书文章来支持我们的研发付出和学术贡献。

* [TensorCircuit: a Quantum Software Framework for the NISQ Era](https://quantum-journal.org/papers/q-2023-02-02-912/) (Quantum 期刊).

* [TensorCircuit-NG: A Universal, Composable, and Scalable Platform for Quantum Computing and Quantum Simulation](https://iopscience.iop.org/article/10.1088/2058-9565/aec6d4) (Quantum Science and Technology 期刊).

### 说明

有关贡献指南和说明，请参阅 [贡献](https://github.com/tensorcircuit/tensorcircuit-ng/blob/master/CONTRIBUTING.md)。

我们欢迎大家提出 [issues](https://github.com/tensorcircuit/tensorcircuit-ng/issues), [PR](https://github.com/tensorcircuit/tensorcircuit-ng/pulls), 和 [讨论](https://github.com/tensorcircuit/tensorcircuit-ng/discussions)，这些都托管在 GitHub 上。

### 协议

TensorCircuit-NG 是基于 Apache License 2.0 的开源软件。

## 研究和应用

### DQAS

可微量子架构搜索的应用见 [应用](https://github.com/tensorcircuit/tensorcircuit-ng/tree/master/tensorcircuit/applications)。

参考论文：https://arxiv.org/abs/2010.08561 (QST)。

### VQNHE

关于变分量子神经混合本征求解器的应用，请参见 [应用](https://github.com/tensorcircuit/tensorcircuit-ng/tree/master/tensorcircuit/applications)。

参考论文：https://arxiv.org/abs/2106.05105 (PRL) 和 https://arxiv.org/abs/2112.10380 。

### VQEX-MBL

VQEX 在 MBL 相位识别上的应用见 [教程](https://github.com/tensorcircuit/tensorcircuit-ng/blob/master/docs/source/tutorials/vqex_mbl.ipynb)。

参考论文: https://arxiv.org/abs/2111.13719 (PRB)。

### Stark-DTC

数值验证 Stark 多体局域化稳定的离散时间晶体，类似的 Floquet 系统模拟请参考 [例子](https://github.com/tensorcircuit/tensorcircuit-ng/blob/master/examples/timeevolution_trotter.py)。

参考论文: https://arxiv.org/abs/2208.02866 (PRL)。

### RA-Training

利用我们提出的随机量子门激活策略训练优化变分量子算法的实现请参考 [项目](https://github.com/ls-iastu/RAtraining).

参考论文: https://arxiv.org/abs/2303.08154 (PRR)。

### TenCirChem

[TenCirChem](https://github.com/tencent-quantum-lab/TenCirChem) 是高效的，专注于处理和计算分子性质的量子计算软件。其基于 TensorCircuit 并为量子化学任务进行了专门的优化。

参考论文: https://arxiv.org/abs/2303.10825 (JCTC)。

### TenCirPauli

关于围绕 TensorCircuit-NG 的 Rust-native Pauli propagation、固定粒子数 U(1) 量子线路执行、Pauli 代数、结构化 Hamiltonian、测量规划、对称性约化、受限子空间和后端矩阵-向量乘法接口，请参见 [TenCirPauli](https://github.com/tensorcircuit/TenCirPauli)。该项目还支持费米子、玻色子、qudit、Majorana 和混合系统的结构化算符代数，以及费米子到量子比特的映射和化学计算互操作。

### EMQAOA-DARBO

数值模拟和带错误消除的真实量子硬件实验验证 QAOA 优化的代码请参考 [项目](https://github.com/sherrylixuecheng/EMQAOA-DARBO)。

参考论文: https://arxiv.org/abs/2303.14877 (Communications Physics)。

### NN-VQA

关于神经网络编码的变分量子算法的实现和工作流, 见 [教程](https://github.com/tensorcircuit/tensorcircuit-ng/blob/master/docs/source/tutorials/nnvqe.ipynb)。

参考论文: https://arxiv.org/abs/2308.01068 (PRApplied)。

### 变分多体态的等效温度

关于基于神经网络、张量网络和量子线路的变分量子态的模拟优化和分析，见 [项目](https://github.com/sxzgroup/et).

参考论文: https://arxiv.org/abs/2411.18921 (PRR).

### 量子潜意识学习

关于量子神经网络中潜意识学习（信息隐藏与传递）的模拟和分析代码，见 [项目](https://github.com/sxzgroup/quantum-subliminal-learning)。

参考论文: https://arxiv.org/abs/2605.29557。

### ORBIT-Q

关于量子软件与智能体的双轴科研编程基准测试，请查看 [ORBIT-Q](https://sxzgroup.github.io/ORBIT-Q/)。在其报告的 framework-axis comparison 中，TensorCircuit-NG 在被评估框架中取得最高的 Agent 解题成功率和最低的科研产物运行时 slowdown。进一步参见[基准代码仓库](https://github.com/sxzgroup/ORBIT-Q)和[配套论文](https://arxiv.org/abs/2607.03105)。

参考论文: https://arxiv.org/abs/2607.03105。

### 扩散流体力学中的纠缠借贷

关于电荷守恒的纠缠借贷的模拟代码和源数据，包括精确固定电荷谱、U(1) 随机线路动力学以及双副本 MPS 演化，见 [项目仓库](https://github.com/sxzgroup/charge_conserving_entanglement_embezzlement)。

参考论文: https://arxiv.org/abs/2609.26362。

### Schmidt 尺度上的纠缠增长与输运

关于随机场 XXZ 动力学中 Schmidt 尺度集中和主 Schmidt 尺度输运的模拟代码和源数据，见 [项目仓库](https://github.com/sxzgroup/schmidt-scales)。

参考论文: https://arxiv.org/abs/2609.06643。

## 用户

我们的用户，开发者和合作伙伴：

<p align="center">
    <img width=90% src="https://raw.githubusercontent.com/tensorcircuit/tensorcircuit-ng/master/docs/source/statics/user_logo.png">
</p>


*关于版权和免责信息，请参阅 [NOTICE](https://github.com/tensorcircuit/tensorcircuit-ng/blob/master/NOTICE) 文件。*
