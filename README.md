# Multi-Echelon Inventory Control
### A Simulation Testbed for Classical Inventory Policies and Reinforcement Learning

<p align="center">

**Phase 04 of 05, the Supply Chain Optimization Research Initiative**

A multi-echelon inventory simulation framework for studying replenishment decisions, service-level performance, inventory costs, and learning-based supply-chain control.

</p>

<p align="center">

[Portfolio Overview](https://github.com/theshashi001/Supply-Chain-Optimization) •
[Problem Formulation](#problem-formulation) •
[Simulation Architecture](#simulation-architecture) •
[Experimental Results](#experimental-results) •
[Reproducibility](#reproducibility)

</p>


## Part of the Supply Chain Optimization Research Portfolio

This project is one of five interconnected research modules within the **Supply Chain Optimization: Benchmarks and Testbeds for Classical and Learning-Based Methods** initiative.

Explore all five research modules in the central repository:

**[← Back to the Central Supply Chain Optimization Repository](https://github.com/theshashi001/Supply-Chain-Optimization-Benchmarks-and-Testbeds-for-Classical-and-Learning-Based-Methods)**

---


---

## Abstract

Multi-echelon inventory management is a central problem in supply-chain optimization. Inventory decisions at one stage influence product availability, replenishment delays, holding costs, and service performance throughout the network. Poor coordination can increase inventory accumulation, generate upstream shortages, and amplify order variability—a phenomenon commonly associated with the bullwhip effect.

This project develops a simulation-based research testbed for investigating inventory control across a four-echelon supply chain consisting of a supplier, warehouse, distributor, and retailer.

The framework models stochastic customer demand, replenishment lead times, inventory pipelines, holding costs, backlog costs, and ordering decisions. It provides a common simulation environment for evaluating classical inventory-control policies and reinforcement-learning approaches.

The implemented methods include constant-order replenishment, demand tracking, base-stock control, \((s,S)\) policies, Economic Order Quantity (EOQ), Proximal Policy Optimization (PPO), Advantage Actor-Critic (A2C), Deep Deterministic Policy Gradient (DDPG), Transformer-based PPO, independently trained echelon agents, and curriculum-based reinforcement learning.

The project also explores disruption-oriented experiments involving demand surges, supplier delays, demand reductions, and warehouse stockouts.

The saved experiments demonstrate the trade-off between customer service and inventory cost. In the classical-policy experiment, the hand-configured base-stock policy achieves a 99.17% service level at a total simulated cost of approximately 20,701, while constant-order and demand-tracking policies achieve full service at higher costs.

The resulting framework provides an experimental foundation for studying coordinated inventory decisions and the application of learning-based control to multi-echelon supply chains.

---

## Project Overview

| Component | Implementation |
|---|---|
| Research domain | Supply Chain Optimization |
| Problem | Multi-Echelon Inventory Control |
| Network structure | Four-echelon supply chain |
| Simulation horizon | 365 days |
| Demand model | Synthetic stochastic demand |
| Classical policies | Constant Order, Demand Tracking, Base Stock, \((s,S)\), EOQ |
| RL algorithms | PPO, A2C, DDPG |
| Neural architecture | Transformer-based PPO |
| Multi-agent experiment | Independent PPO agents by echelon |
| Advanced training | Curriculum-based PPO |
| Disruption scenarios | Demand spike, supplier delay, demand drop, warehouse stockout |
| Evaluation metrics | Service level, fill rate, total cost, inventory, backlog, bullwhip ratio |

## Research Objectives

The project investigates the following questions:

1. How do different inventory-control policies perform across a multi-echelon supply chain?
2. What trade-offs emerge between service level, inventory holding cost, backlog cost, and ordering cost?
3. How effectively can reinforcement-learning algorithms learn continuous replenishment decisions?
4. Can attention-based feature extraction improve the representation of inter-echelon inventory states?
5. How can decentralized decision-making be explored through independently trained echelon-level agents?
6. How can simulation environments be extended to investigate supply-chain disruptions and progressively more difficult operating conditions?
7. How can the bullwhip effect be incorporated into the evaluation of inventory-control policies?

---

## Problem Formulation

Consider a serial supply chain consisting of four interconnected echelons:

\[
E = \{S,W,D,R\}
\]

where:

- \(S\): Supplier
- \(W\): Warehouse
- \(D\): Distributor
- \(R\): Retailer

At each simulation period, every echelon determines an order quantity from its upstream source. The retailer additionally serves stochastic customer demand.

The inventory-control problem seeks to balance:

- Customer demand fulfillment.
- Inventory holding costs.
- Backlog accumulation.
- Replenishment and ordering costs.
- Order variability across supply-chain stages.

### Inventory state

For echelon \(i\), define:

- \(I_{i,t}\): On-hand inventory.
- \(B_{i,t}\): Backlog.
- \(P_{i,t}\): Inventory in the replenishment pipeline.
- \(Q_{i,t}\): Order quantity.
- \(L_i\): Replenishment lead time.

The environment tracks these variables throughout the simulation.

### Cost objective

The daily inventory cost is represented by:

\[
C_t =
C_t^{holding}
+
C_t^{backlog}
+
C_t^{ordering}
\]

The cumulative objective over a horizon of \(T\) periods is:

\[
\min \sum_{t=1}^{T} C_t
\]

subject to inventory-flow, replenishment, capacity, and order-quantity rules implemented by the simulator.

The individual cost components are:

\[
C_t^{holding}
=
\sum_{i=1}^{4} h_i I_{i,t}
\]

\[
C_t^{backlog}
=
\sum_{i=1}^{4} b_i B_{i,t}
\]

where \(h_i\) and \(b_i\) represent echelon-specific holding and backlog cost coefficients.

### Service-level objective

The customer service level is measured as:

\[
SL =
\frac{\text{Total fulfilled demand}}
{\text{Total customer demand}}
\]

A higher service level indicates that a larger proportion of customer demand has been fulfilled.

### Bullwhip measurement

The simulator also records an order-variability measure:

\[
BWE_i =
\frac{\operatorname{Var}(Q_i)}
{\operatorname{Var}(D)}
\]

where \(Q_i\) is the order sequence at echelon \(i\), and \(D\) is the customer-demand sequence.

The reported aggregate bullwhip ratio is the average across the four echelons.

---

## Simulation Architecture

### Four-echelon supply-chain network

The simulator models a serial supply chain in which replenishment decisions propagate upstream while customer demand originates at the retailer.

```mermaid
flowchart LR
    S["Supplier"] --> W["Warehouse"]
    W --> D["Distributor"]
    D --> R["Retailer"]
    R --> C["Customer Demand"]

    C -. "Demand signal" .-> R
    R -. "Replenishment order" .-> D
    D -. "Replenishment order" .-> W
    W -. "Replenishment order" .-> S
```

Each echelon has its own:

- Initial and maximum inventory.
- Replenishment lead time.
- Holding-cost coefficient.
- Backlog-cost coefficient.
- Ordering-cost coefficient.
- Maximum daily order quantity.

### Default simulation configuration

| Parameter | Supplier | Warehouse | Distributor | Retailer |
|---|---:|---:|---:|---:|
| Initial inventory | 200 | 150 | 100 | 80 |
| Maximum inventory | 500 | 400 | 300 | 200 |
| Lead time (days) | 2 | 2 | 1 | 1 |
| Holding cost | 0.1 | 0.2 | 0.4 | 0.8 |
| Backlog cost | 0.5 | 1.0 | 2.0 | 5.0 |
| Ordering cost | 5 | 4 | 3 | 2 |
| Maximum daily order | 100 | 80 | 60 | 50 |

The default simulation horizon is 365 days.

### Demand generation

The main environment generates synthetic customer demand using:

- Weekly seasonality.
- Annual seasonality.
- Gaussian random noise.
- Demand clipping to maintain positive bounded values.

The demand process is represented as:

\[
D_t =
\operatorname{clip}
\left[
\mu S_t A_t+\epsilon_t,\,
1,\,
4\mu
\right]
\]

where:

- \(\mu\) is the configured mean demand.
- \(S_t\) represents weekly seasonality.
- \(A_t\) represents annual seasonality.
- \(\epsilon_t\) represents stochastic noise.

Default demand parameters:

| Parameter | Value |
|---|---:|
| Mean demand | 15 units/day |
| Noise standard deviation | 4 |
| Weekly seasonal amplitude | 30% |
| Annual seasonal amplitude | 20% |
| Simulation horizon | 365 days |

A separate demand-model module also explores product-level and store-level demand heterogeneity, promotional effects, trends, and intermittent demand patterns. It is maintained as a separate modeling component rather than being presented as the demand source used in the main simulator.

---

## Methodological Framework

The project combines classical inventory theory, deep reinforcement learning, neural feature extraction, and simulation-based experimentation.

### 1. Classical Inventory-Control Policies

Five classical policies provide reference strategies for replenishment decisions.

| Policy | Description |
|---|---|
| Constant Order | Places a fixed replenishment quantity at each echelon |
| Demand Tracking | Uses recent demand history and echelon-dependent safety stock |
| Base Stock | Orders toward a configured target inventory level |
| \((s,S)\) Policy | Places replenishment orders when inventory falls below a reorder threshold |
| EOQ | Uses the Economic Order Quantity formula to determine replenishment quantities |

#### Base-stock policy

The policy estimates inventory position using on-hand inventory and pipeline inventory:

\[
IP_{i,t}=I_{i,t}+P_{i,t}
\]

The replenishment quantity is:

\[
Q_{i,t} =
\max(0,B_i-IP_{i,t})
\]

where \(B_i\) is the configured base-stock target.

#### \((s,S)\) policy

The policy follows a threshold-based replenishment rule:

\[
Q_{i,t} =
\begin{cases}
S_i-I_{i,t}, & I_{i,t}\leq s_i\\
0, & I_{i,t}>s_i
\end{cases}
\]

#### Economic Order Quantity

The EOQ policy uses:

\[
EOQ_i =
\sqrt{\frac{2DK_i}{h_i}}
\]

where:

- \(D\) is demand.
- \(K_i\) is the ordering cost.
- \(h_i\) is the holding cost.

The implementation places EOQ-based orders at fixed intervals derived from the estimated quantity and configured mean demand.

### 2. Reinforcement Learning

The project develops a Gymnasium-compatible environment for learning continuous replenishment decisions.

The environment exposes:

- A continuous action space for order quantities.
- A normalized inventory-state observation.
- A reward based on service performance and daily cost.
- Episode termination after the configured simulation horizon.

The reward function is:

\[
R_t =
10 \times FillRate_t
-
\frac{C_t}{200}
\]

The reward combines customer fulfillment and inventory cost into a single learning objective.

### State representation

The observation includes:

- Normalized inventory at each echelon.
- Normalized backlog at each echelon.
- Replenishment pipeline quantities.
- Recent demand history.
- A forecast feature.
- Weekly and annual time features.

The configured observation dimension is 20.

### Action representation

The action is a continuous vector:

\[
a_t =
[Q_{S,t},Q_{W,t},Q_{D,t},Q_{R,t}]
\]

Each action component is bounded by the corresponding echelon's maximum order quantity.

### 3. PPO — Proximal Policy Optimization

PPO is implemented using Stable-Baselines3 with an MLP policy.

| Parameter | Configuration |
|---|---:|
| Learning rate | 0.0003 |
| Rollout steps | 512 |
| Batch size | 64 |
| Epochs | 10 |
| Discount factor | 0.99 |
| GAE lambda | 0.95 |
| Entropy coefficient | 0.01 |
| Clipping range | 0.2 |
| Hidden layers | 256, 256 |
| Training steps | 50,000 |

The implementation includes reward monitoring, policy saving, and multi-episode evaluation.

### 4. A2C — Advantage Actor-Critic

A2C provides an alternative policy-gradient approach.

Its implementation uses:

- An MLP policy.
- Advantage-based policy updates.
- Configurable rollout length.
- Entropy regularization.
- Episode reward tracking.

The saved training configuration uses 50,000 timesteps.

### 5. DDPG — Deep Deterministic Policy Gradient

DDPG is implemented for the continuous replenishment-action space.

The implementation includes:

- A deterministic actor-critic policy.
- Experience replay.
- Gaussian action noise.
- Continuous action prediction.
- Episode-based evaluation.

The saved experiment uses a 50,000-timestep training budget and records the training duration and evaluation metrics.

### 6. Transformer-Based PPO

The project explores an attention-based feature extractor for inventory-state representation.

The Transformer extractor includes:

- Echelon feature embeddings.
- Multi-head self-attention.
- Transformer encoder layers.
- Global feature encoding.
- Feature fusion.
- Final projection into a PPO-compatible representation.

The implemented configuration uses:

| Parameter | Value |
|---|---:|
| Embedding dimension | 32 |
| Attention heads | 4 |
| Transformer layers | 2 |
| Feed-forward dimension | 64 |
| Output feature dimension | 128 |
| Training timesteps | 100,000 |

The purpose of this component is to investigate attention-based representations of interconnected inventory states.

### 7. Independent Echelon-Level Agents

A separate multi-agent experiment assigns one PPO agent to each supply-chain echelon.

Each agent controls its own replenishment quantity while the shared simulator tracks the overall supply-chain state.

The implementation explores decentralized action selection and echelon-level policy learning.

The agents are trained independently and combined during evaluation; this is an independent-agent baseline rather than a jointly trained cooperative multi-agent architecture.

### 8. Curriculum-Based Reinforcement Learning

The curriculum module progressively increases the difficulty of the training environment.

The implemented training stages are:

| Stage | Environment |
|---|---|
| Stage 1 | Normal demand |
| Stage 2 | Increased demand variability |
| Stage 3 | Disruption scenarios |
| Stage 4 | Combined training scenario |

The PPO policy is transferred between stages, allowing the experiment to investigate learning under progressively changing operating conditions.

### 9. Supply-Chain Disruption Experiments

The disruption module introduces controlled changes to the supply-chain environment.

| Scenario | Configured disruption |
|---|---|
| Demand spike | Threefold demand increase |
| Supplier delay | Replenishment lead times doubled |
| Demand drop | Demand reduced by 70% |
| Warehouse stockout | Warehouse inventory forced to zero |

These scenarios provide a framework for studying inventory response under changing supply and demand conditions.

---

## Experimental Results

The project evaluates policies using several complementary performance indicators.

The most important are:

1. Service level.
2. Average fill rate.
3. Total inventory cost.
4. Holding cost.
5. Backlog cost.
6. Ordering cost.
7. Bullwhip ratio.

### 1. Classical Policy Comparison

The following results are taken from the saved classical-policy experiment.

| Policy | Service level | Total cost |
|---|---:|---:|
| Constant Order | 100.00% | 111,910.46 |
| Demand Tracking | 100.00% | 137,500.79 |
| **Base Stock** | **99.17%** | **20,700.91** |
| \((s,S)\) Policy | 88.87% | 949,925.17 |
| EOQ | 57.08% | 2,498,936.22 |

The base-stock policy provides the strongest service-cost trade-off among the saved classical-policy experiments.

Constant-order and demand-tracking policies achieve full service, but their total simulated costs are substantially higher.

The \((s,S)\) and EOQ implementations exhibit substantial backlog costs in the saved experiment, illustrating how replenishment decisions and upstream inventory availability influence system-wide performance.

### 2. Reinforcement-Learning Results

The following values are taken from the saved RL evaluation CSV.

| Algorithm | Service level | Total cost | Training time |
|---|---:|---:|---:|
| PPO | 1.45% | 5,270,037.19 | 112.37 s |
| A2C | 5.18% | 5,780,512.32 | 123.48 s |
| DDPG | 66.98% | 4,790,847.52 | 587.82 s |

DDPG achieves a higher service level than the saved PPO and A2C runs, although its total simulated cost remains high.

These outcomes demonstrate that learning performance depends on the interaction between the state representation, action parameterization, reward design, and supply-chain transition dynamics.

### 3. Transformer-Based PPO

The saved Transformer PPO evaluation reports:

| Metric | Result |
|---|---:|
| Service level | 1.45% |
| Mean fill rate | 1.30% |
| Total cost | 5,256,430.78 |
| Bullwhip ratio | 0.0000 |
| Training time | 447.44 s |

The experiment provides an implementation of attention-based state encoding for multi-echelon inventory control. Its saved evaluation does not demonstrate an improvement over the classical policies.

### 4. Curriculum PPO

The saved normal-scenario evaluation reports:

| Metric | Result |
|---|---:|
| Service level | 4.44% |
| Mean fill rate | 4.42% |
| Total cost | 5,151,713.07 |

The curriculum module also records results for its configured disruption scenarios. These results are retained as exploratory simulation outputs rather than evidence of improved disruption resilience.

### 5. Inventory and Demand Visualization

The following figure illustrates the simulator's demand fulfillment, fill-rate behavior, inventory levels, and backlog dynamics during a 365-day run.

![Supply-chain simulation dashboard showing demand, fulfillment, fill rate, inventory, and backlog](results/figs/environment_baseline.png)

### 6. Reinforcement-Learning Training Curves

The training visualization compares the recorded PPO, A2C, and DDPG episode-reward trajectories.

![PPO, A2C, and DDPG training curves](results/figs/rl_training_curves.png)

The curves provide a view of the optimization behavior during training. Training reward and final service-cost performance are reported separately because an improving reward trajectory does not, by itself, establish better inventory-control performance.

### 7. Bullwhip Effect Analysis

The simulator also records the variance ratio between replenishment orders and customer demand.

![Bullwhip effect comparison across inventory policies](results/figs/bullwhip_comparison.png)

The bullwhip ratio is interpreted alongside service level and total cost. A low order-variance ratio alone does not indicate an effective inventory policy: a policy that places almost no orders can also produce a low ratio while failing to satisfy demand.

---

## Experimental Interpretation and Modeling Scope

The results are generated using the original tracked simulation implementation and its synthetic demand process.

The classical-policy runs use a fixed demand seed, while the RL evaluation scripts average results over multiple seeds. The two result groups therefore should not be treated as a fully controlled head-to-head experiment on identical demand realizations.

Two implementation details are particularly relevant when interpreting the saved results:

- The current simulator records upstream shortages as backlog, but the original transition implementation does not subsequently ship previously unfilled upstream orders from that backlog.
- The observation's forecast feature is calculated from future demand values in the generated demand sequence. It therefore represents an oracle-information feature rather than a forecast available from historical observations alone.

These details define important boundaries on the interpretation of the original experiments. In particular, the saved results should be understood as outcomes within this simulator configuration, not as evidence of validated real-world inventory performance.

The project also contains a separate demand-model prototype, but the main inventory simulator uses its own synthetic demand generator.

---

## Technical Contributions

The project brings together several components in one simulation-oriented inventory-control framework:

**1. Multi-echelon simulation**

A configurable four-stage supply-chain environment that tracks inventory, backlog, replenishment pipelines, and customer demand.

**2. Classical inventory policy implementation**

A collection of replenishment policies based on established inventory-control concepts, providing reference strategies for simulation experiments.

**3. Reinforcement-learning integration**

A Gymnasium-compatible environment supporting continuous replenishment decisions and Stable-Baselines3 algorithms.

**4. Attention-based state representation**

A Transformer feature extractor designed to encode echelon-level inventory information and global supply-chain context.

**5. Echelon-level agent experimentation**

An independent PPO-agent architecture for investigating decentralized replenishment decisions.

**6. Disruption-oriented simulation**

Configurable demand and supply disruptions that provide a basis for studying changing supply-chain conditions.

**7. Multi-metric performance evaluation**

A reporting framework that records service level, fill rate, inventory costs, backlog costs, ordering costs, and order variability.

---

## Repository Structure

```text
Multi-Echelon-Inventory-Control/
│
├── src/
│   ├── sc_environment.py
│   ├── sc_rl_env.py
│   ├── sc_baselines.py
│   ├── sc_rl_agents.py
│   ├── sc_transformer_policy.py
│   ├── sc_marl.py
│   ├── sc_disruption.py
│   ├── sc_curriculum.py
│   ├── sc_demand_model.py
│   └── sc_compare.py
│
├── results/
│   ├── figs/
│   │   ├── environment_baseline.png
│   │   ├── rl_training_curves.png
│   │   ├── bullwhip_comparison.png
│   │   └── disruption_supplier_delay.png
│   │
│   └── model_scores/
│       ├── baseline_results.csv
│       ├── rl_results.csv
│       ├── transformer_results.csv
│       ├── curriculum_results.csv
│       ├── phase4_final_results.csv
│       └── baseline_history.csv
│
├── .gitignore
├── LICENSE
└── README.md
```

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python |
| Numerical computation | NumPy |
| Data processing | Pandas |
| Visualization | Matplotlib |
| Simulation interface | Gymnasium |
| Reinforcement learning | Stable-Baselines3 |
| Policy optimization | PPO, A2C, DDPG |
| Deep learning | PyTorch |
| Neural architecture | Transformer encoder |
| Experiment outputs | CSV and PNG |

---

## Reproducibility

### 1. Clone the repository

```bash
git clone https://github.com/theshashi001/Multi-Echelon-Inventory-Control-A-Simulation-Testbed-for-Classical-and-RL-Policies.git

cd Multi-Echelon-Inventory-Control-A-Simulation-Testbed-for-Classical-and-RL-Policies
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment.

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install numpy pandas matplotlib gymnasium stable-baselines3 torch
```

### 4. Configure output directories

The original scripts contain machine-specific Windows directory constants. Update the output directory variables in the relevant `__main__` sections to use paths from your local repository checkout.

### 5. Run the simulator

```bash
python src/sc_environment.py
```

### 6. Run classical inventory policies

```bash
python src/sc_baselines.py
```

### 7. Train reinforcement-learning agents

```bash
python src/sc_rl_agents.py
```

### 8. Run advanced experiments

```bash
python src/sc_transformer_policy.py
python src/sc_marl.py
python src/sc_disruption.py
python src/sc_curriculum.py
```

### 9. Generate comparison results

```bash
python src/sc_compare.py
```

The scripts generate simulation metrics and visualizations under the `results/` directory.

---

## Future Research Directions

The framework provides several opportunities for further investigation:

1. **Coordinated multi-agent learning:** Explore centralized training with decentralized execution and compare it with independently trained echelon policies.
2. **Action normalization:** Investigate bounded, normalized replenishment actions and alternative action parameterizations.
3. **Forecast-informed inventory control:** Integrate historical-data-based demand forecasts into the simulation without future-information leakage.
4. **Robust inventory optimization:** Evaluate replenishment policies under stochastic lead times, supplier uncertainty, and demand volatility.
5. **Real-data validation:** Connect the separate demand-model component to an actual retail dataset and evaluate how well the simulator represents observed demand.
6. **Multi-objective inventory control:** Study the trade-off between service level, total cost, and bullwhip amplification.
7. **Reproducible policy comparison:** Use identical demand seeds, multiple training runs, confidence intervals, and consistent evaluation protocols.

---

## References

1. Clark, A. J., & Scarf, H. (1960). Optimal policies for a multi-echelon inventory problem. *Management Science*, 6(4).
2. Lee, H. L., Padmanabhan, V., & Whang, S. (1997). The bullwhip effect in supply chains. *Sloan Management Review*.
3. Silver, E. A., Pyke, D. F., & Thomas, D. J. (2016). *Inventory and Production Management in Supply Chains*. CRC Press.
4. Oroojlooyjadid, A., Nazari, M., Snyder, L. V., & Takáč, M. (2022). A deep Q-network for the beer game: Deep reinforcement learning for inventory optimization. *Manufacturing & Service Operations Management*, 24(1).
5. Gijsbrechts, J., Boute, R. N., Van Mieghem, J. A., & Zhang, D. J. (2022). Can deep reinforcement learning improve inventory management? *Manufacturing & Service Operations Management*, 24(3).
6. Hubbs, C. D., et al. (2020). OR-Gym: A reinforcement learning library for operations research problems. arXiv:2008.06319.
7. Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347).
8. [Gymnasium Documentation](https://gymnasium.farama.org/).
9. [Stable-Baselines3 Documentation](https://stable-baselines3.readthedocs.io/).

---

## Part of the Supply Chain Optimization Research Initiative

This repository is **Phase 04 of 05** in a broader research portfolio investigating optimization and AI-driven decision-making across interconnected supply-chain operations.

| Phase | Research Project |
|---|---|
| 01 | Demand Forecasting and Inventory Planning |
| 02 | Vehicle Routing and Transportation Optimization |
| 03 | Job-Shop Scheduling and Production Optimization |
| **04** | **Multi-Echelon Inventory Control** |
| 05 | Supplier Selection and Supply-Risk Analytics |

**Complete research portfolio:** [Supply Chain Optimization](https://github.com/theshashi001/Supply-Chain-Optimization-Benchmarks-and-Testbeds-for-Classical-and-Learning-Based-Methods)

---

## Author

**Shashi Tiwari**

Research interests: Supply Chain Optimization, Operations Research, Reinforcement Learning, Inventory Management, and AI-driven Decision Systems.

[GitHub Profile](https://github.com/theshashi001)
