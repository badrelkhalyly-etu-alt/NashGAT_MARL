# AI Patterns and System Architecture

We distinguish three kinds of element:

* **Architectural patterns**: how the components are organised.
* **Learning algorithms**: PPO, MAPPO, GAE, best-response PPO.
* **Communication protocols**: what is sent, when, and to whom.

A pattern is included only if it has a concrete role in the code. File references point to the implementation.

## Pattern catalogue

| # | Pattern | Kind | Used? | Where |
|---|---|---|---|---|
| 1 | Perception–Decision–Action | architectural | yes | `TrafficMAEnv._obs` → `Actor` → `TrafficMAEnv.step` |
| 2 | Centralised Training / Decentralised Execution | architectural | yes | critics in `models.py` (training only); `Actor` uses only $h_i$ |
| 3 | Actor–Critic | learning architecture | yes | `MAPPOTrainer.update` |
| 4 | Message Passing | architectural / protocol | yes | `GATEncoder`, `MeanAggEncoder` |
| 5 | Graph Attention | learning component | yes | `GATv2Conv` with edge features |
| 6 | Local Observation Aggregation | architectural | yes | 1-hop neighbourhood $E_t$ |
| 7 | Best-Response Learning | algorithmic pattern | yes (evaluation) | `algos/best_response.py` |
| 8 | Strategic Conflict Resolution | design pattern | partially | welfare/individual reward mixing via $\lambda$ (Prop. 4) |
| 9 | Adaptive Communication | protocol | yes | Bernoulli gates + `DynamicGraphBuilder` |
| 10 | Experience Replay | learning | **no** | PPO is on-policy; replay would need importance correction |
| 11 | Policy Evaluation | learning | yes | GAE value critic; TD(λ) individual Q-critic |
| 12 | MAPE-K | operational | design only | monitoring loop described below; no deployment |
| 13 | BDI | MAS conceptual | **no** | agents have no explicit beliefs, desires or intentions; using BDI terms would only relabel the policy |
| 14 | Contract Net Protocol | MAS protocol | **no** | signal control involves no task allocation or bidding |
| 15 | MQTT event bus | deployment | optional, not implemented | possible transport for gated messages in a field deployment |

## Selected patterns

### 1. Perception–Decision–Action (PDA)
* **Problem:** a controller has to turn sensor counts into a phase decision every 10 s.
* **Context:** each intersection has loop or camera counts per movement.
* **Forces:** low latency; fixed observation semantics shared across methods.
* **Solution:** perception computes $o_i$, which the encoder turns into $h_i$; the decision step samples $a_i\sim\pi$; the action step applies the phase, with yellow insertion.
* **Mathematical form:** $a_i=\pi_\theta(\cdot\mid \mathrm{GNN}_\phi(o_i,\cdot))$.
* **Benefit:** separate stages make it possible to inject noise into perception (robustness tests) without touching the decision code.
* **Limitation:** policies are memoryless, so they have no temporal state; this is a stated limitation.

### 2. Centralised Training, Decentralised Execution (CTDE)
* **Problem:** the welfare and individual critics need global information, but execution must stay local.
* **Solution:** the critics (`CentralCritic`, `GraphCritic`) see all observations, edge features and time. The actor sees only $h_i$. Checkpoints contain both, but only the actor is needed at execution; the transfer tests to Hangzhou and New York load only actor weights.
* **Limitation:** the MLP central critic's input grows with $n$. The graph critic avoids this.

### 3. Actor–Critic
* **Solution:** PPO clipped surrogate (actor) with a value critic (GAE, λ = 0.95). An extra head $\hat Q_i(s,\cdot)$ feeds the gap regulariser and diagnostics.
* **Mathematical form:** $\nabla_\theta\approx\mathbb{E}[\nabla\log\pi\,\hat A]+\lambda\nabla\hat G$ (Prop. 4 discusses what the second term does).

### 4–6. Message passing, graph attention, local aggregation
* **Problem:** an intersection's best phase depends on its neighbours' queues and on downstream storage.
* **Forces:** bandwidth (messages per step), partial observability, and permutation invariance so that one actor can be reused on other networks.
* **Solution:** one GATv2 round over the active edges $E_t$. Messages are neighbour embeddings $z_j$, and the attention is conditioned on the traffic edge features $x_{ji}$. The `mean` ablation replaces attention with uniform weights.
* **Benefit:** the same parameters run on 12, 16 or 196 agents.
* **Limitation:** one hop only, so effects two hops away arrive only through the dynamics.

### 7. Best-response learning
* **Problem:** exploitability cannot be computed exactly in the traffic game.
* **Solution:** clone $\pi_k$, then fine-tune it with PPO on $r_k$ while $\pi_{-k}$ is frozen. Compare $\hat J_k$ before and after. This is used **only for evaluation**, so the test cannot overfit to the training procedure.

### 8. Strategic conflict resolution
* **Problem:** individual rewards conflict (upstream discharge versus downstream spill-back).
* **Solution:** a $\lambda$-weighted combination of the welfare and selfish directions. This interpretation follows from Prop. 4. Explicit negotiation, bidding or Stackelberg leader-follower schemes were **not** implemented.

### 9. Adaptive communication
* **Solution:** each agent samples $g_i\sim\mathrm{Bernoulli}(\sigma(f_g(h_i)))$. Its out-edges are active at $t+1$ only if $g_i=1$. The cost $c_i=g_i\,\mathrm{outdeg}(i)/\max\mathrm{outdeg}$ is penalised with weight $\mu$. Link failures are injected with probability $p_{\text{fail}}$.
* **Limitation:** the gate is all-or-nothing per sender. Targeted per-edge gates, as in TarMAC, would be finer-grained.

### 12. MAPE-K (operational design, not implemented as running code)
* **Monitor:** per-step queues, message counts, gate rate and $\hat G$, all already logged in `history.csv`.
* **Analyse:** alarms such as $\hat G$ above a threshold or a falling gate rate.
* **Plan:** raise $\lambda$, or fall back to MaxPressure or fixed time.
* **Execute:** switch the controller.
* **Knowledge:** checkpoints and evaluation tables.
* **Fallback precedent:** the `agent_fail_2` scenario already exercises a fixed-time fallback.

## Diagrams

### UML class diagram
```mermaid
classDiagram
    class TrafficMAEnv {+reset() +step(actions) +edge_features() +metrics()}
    class QueueSim {+step_second() +set_phases() +queue_lengths()}
    class CityFlowBackend {+step_second() +set_phases() +queue_lengths()}
    class DynamicGraphBuilder {+active_mask() +update(gates) +comm_cost(mask)}
    class Actor {+encoder +pi +gate +forward(x, edge_index, edge_attr)}
    class GATEncoder
    class MeanAggEncoder
    class MLPEncoder
    class GraphCritic
    class CentralCritic
    class LocalCritic
    class MAPPOTrainer {+rollout() +update(buf) +train() +evaluate()}
    class BestResponse {+approximate_best_response(tr, k)}
    TrafficMAEnv o-- QueueSim
    TrafficMAEnv o-- CityFlowBackend
    MAPPOTrainer --> TrafficMAEnv
    MAPPOTrainer *-- Actor
    MAPPOTrainer *-- DynamicGraphBuilder
    MAPPOTrainer *-- GraphCritic
    MAPPOTrainer *-- CentralCritic
    MAPPOTrainer *-- LocalCritic
    Actor *-- GATEncoder
    Actor *-- MeanAggEncoder
    Actor *-- MLPEncoder
    BestResponse --> MAPPOTrainer
```

### UML sequence diagram (one decision step)
```mermaid
sequenceDiagram
    participant Env as TrafficMAEnv
    participant G as DynamicGraphBuilder
    participant Ai as Agent i (Actor)
    participant Nj as Neighbour j
    Env->>Ai: o_i(t)
    Env->>Nj: o_j(t)
    G->>G: E_t from gates g(t-1) and link failures
    Nj-->>Ai: message z_j, edge feature x_ji (if j->i in E_t)
    Ai->>Ai: h_i = GATv2(z_i, {z_j, x_ji})
    Ai->>Env: phase a_i(t)
    Ai->>G: gate g_i(t)
    Env->>Env: 10 s of dynamics (+3 s yellow on change)
    Env-->>Ai: r_i(t)
```

### Architecture component diagram
```mermaid
flowchart LR
    subgraph Data
      RN[roadnet.json] --> P[roadnet.py parser/validator]
      FL[flow.json] --> P
    end
    P --> SIM[QueueSim | CityFlow]
    SIM --> ENV[TrafficMAEnv]
    ENV --> ROLL[Rollout]
    GB[DynamicGraphBuilder] --> ROLL
    ROLL --> ACT[Actor: encoder + policy + gate]
    ROLL --> BUF[(On-policy buffer)]
    BUF --> UPD[PPO update + gap regulariser]
    UPD --> ACT
    UPD --> CRIT[Critic: V and Q_i heads]
    ACT --> EVAL[Evaluation suite + BR exploitability]
    EVAL --> CSV[(results/*.csv, figures)]
```

### Agent interaction graph (Jinan 3×4, $E_0$)
```mermaid
flowchart LR
    a11((1_1)) <--> a12((1_2)) <--> a13((1_3)) <--> a14((1_4))
    a21((2_1)) <--> a22((2_2)) <--> a23((2_3)) <--> a24((2_4))
    a31((3_1)) <--> a32((3_2)) <--> a33((3_3)) <--> a34((3_4))
    a11 <--> a21 <--> a31
    a12 <--> a22 <--> a32
    a13 <--> a23 <--> a33
    a14 <--> a24 <--> a34
```
The grid shows 17 undirected links, which make up the 34 directed edges of $E_0$. The figure `paper/figures/attention_graph.png` is generated from real rollouts.

### Learning pipeline
```mermaid
flowchart TD
    A[Rollout 1 episode = 360 steps] --> B[Critic forward on all T+1 states]
    B --> C[GAE on team or individual reward]
    B --> D[TD-lambda targets for Q_i on individual reward]
    C --> E[4 epochs x 4 minibatches]
    D --> E
    E --> F[Actor: PPO clip - entropy + lambda * gap / std(A)]
    E --> G[Critic: MSE(V) + MSE(Q_i)]
    F --> A
```

### Decision execution flow
```mermaid
flowchart TD
    S[Sensors: queues, approaching counts, phase] --> O[o_i]
    O --> M{received messages?}
    M -- yes --> GAT[GATv2 over active neighbours]
    M -- no --> SELF[self-loop only]
    GAT --> PI[phase distribution]
    SELF --> PI
    PI --> PH[apply phase / insert yellow]
    PI --> GATE[gate: transmit next step?]
```
