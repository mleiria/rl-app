# TaxiDriver Environment (`TaxiEnvironment`)

The `TaxiEnvironment` is a discrete, deterministic reinforcement learning environment inspired by OpenAI Gym / Gymnasium's classic **Taxi-v3** problem (Dietterich, 2000), scaled up to a **10×10 grid city** with four designated pickup/drop-off landmarks. It is designed to test tabular RL algorithms on a larger composite state space (`2,000` states) and a multi-stage (hierarchical) task.

---

## Goals & Core Task

The taxi agent must complete a two-phase episodic task:

1. **Pickup Phase:** Navigate from the taxi's starting position to the passenger's landmark and execute the **Pickup** action.
2. **Drop-off Phase:** Drive the passenger to their designated destination landmark and execute the **Dropoff** action.

The agent's objective is to **maximize cumulative episode reward**, which means completing both phases in the **fewest possible steps** while avoiding illegal pickup/drop-off penalties.

---

## Environment Setup & Grid Layout

* **Grid Size:** 10 rows × 10 columns (`100` cells total, zero-indexed as `(row, col)` with `row ∈ [0, 9]` from North to South and `col ∈ [0, 9]` from West to East).
* **No Internal Walls:** Unlike standard Gymnasium `Taxi-v3`, this implementation has **no internal barriers**—the taxi can move freely between any adjacent cells within the outer 10×10 boundary.
* **Designated Landmarks (`LOCATIONS`):** Four special cells serve as valid passenger pickup and destination points:

| Index | Code | Color  | Coordinates `(row, col)` | 1D Grid Index (`row * 10 + col`) |
| :---: | :--: | :----- | :----------------------: | :------------------------------: |
| `0`   | `R`  | Red    | `(0, 0)`                 | `0`                              |
| `1`   | `G`  | Green  | `(0, 9)`                 | `9`                              |
| `2`   | `Y`  | Yellow | `(9, 0)`                 | `90`                             |
| `3`   | `B`  | Blue   | `(9, 8)`                 | `98`                             |

```text
      0   1   2   3   4   5   6   7   8   9
    +---+---+---+---+---+---+---+---+---+---+
  0 | R | . | . | . | . | . | . | . | . | G |
  1 | . | . | . | . | . | . | . | . | . | . |
  2 | . | . | . | . | . | . | . | . | . | . |
  3 | . | . | . | . | . | . | . | . | . | . |
  4 | . | . | . | . | . | . | . | . | . | . |
  5 | . | . | . | . | . | . | . | . | . | . |
  6 | . | . | . | . | . | . | . | . | . | . |
  7 | . | . | . | . | . | . | . | . | . | . |
  8 | . | . | . | . | . | . | . | . | . | . |
  9 | Y | . | . | . | . | . | . | . | B | . |
    +---+---+---+---+---+---+---+---+---+---+
```

---

## State Space

Because the optimal action depends not only on where the taxi is, but also on where the passenger is and where they want to go, the state encodes four discrete variables into a single integer:

| Variable               | Range     | Cardinality | Meaning                                                          |
| :--------------------- | :-------: | :---------: | :--------------------------------------------------------------- |
| `taxiRow`              | `0 .. 9`  | `10`        | Taxi's current row                                               |
| `taxiCol`              | `0 .. 9`  | `10`        | Taxi's current column                                            |
| `passengerLocationIdx` | `0 .. 4`  | `5`         | `0`: R, `1`: G, `2`: Y, `3`: B, **`4`: inside the taxi**         |
| `destinationIdx`       | `0 .. 3`  | `4`         | `0`: R, `1`: G, `2`: Y, `3`: B                                   |

* **Total Number of States:** `10 × 10 × 5 × 4 = 2,000` discrete states (`0` through `1999`).
* **Reachable States:** Because `reset()` guarantees `destinationIdx != passengerLocationIdx`, the `400` states where the passenger is waiting at their own destination are never reached in standard episodes (`1,600` reachable states: `1,200` before pickup + `400` with the passenger inside the taxi).

### State Encoding & Decoding

In `TaxiEnvironment.encodeState(int taxiRow, int taxiCol, int passengerLocationIdx, int destinationIdx)`, the 4-tuple is encoded as:

```java
state = destinationIdx
      + 4   * passengerLocationIdx
      + 20  * taxiCol
      + 200 * taxiRow;
```

To decode an integer `state ∈ [0, 1999]` back into its components:

```java
int destinationIdx       = state % 4;
int passengerLocationIdx = (state / 4) % 5;
int taxiCol              = (state / 20) % 10;
int taxiRow              = state / 200;
```

For deterministic testing, debugging, or benchmarking, `TaxiEnvironment.setState(int taxiRow, int taxiCol, int passIdx, int destIdx)` validates bounds, sets the four internal variables directly, and returns the encoded state index.

---

## Action Space

There are **`6` discrete actions** (`0` through `5`; any other value throws `IllegalArgumentException`):

| Action ID | Name       | Effect on State                                                                                                                               |
| :-------: | :--------- | :-------------------------------------------------------------------------------------------------------------------------------------------- |
| `0`       | **South**  | Moves the taxi down one row: `taxiRow = Math.min(taxiRow + 1, 9)`                                                                             |
| `1`       | **North**  | Moves the taxi up one row: `taxiRow = Math.max(taxiRow - 1, 0)`                                                                               |
| `2`       | **East**   | Moves the taxi right one column: `taxiCol = Math.min(taxiCol + 1, 9)`                                                                         |
| `3`       | **West**   | Moves the taxi left one column: `taxiCol = Math.max(taxiCol - 1, 0)`                                                                          |
| `4`       | **Pickup** | If the passenger is not yet in the taxi (`passengerLocationIdx != 4`) **and** the taxi is at `LOCATIONS[passengerLocationIdx]`, sets `passengerLocationIdx = 4` (in taxi). Otherwise, illegal (no state change). |
| `5`       | **Dropoff**| If the passenger is in the taxi (`passengerLocationIdx == 4`) **and** the taxi is at `LOCATIONS[destinationIdx]`, completes the episode (`done = true`). Otherwise, illegal (no state change). |

---

## Transition Dynamics

* **Deterministic:** Every action transitions deterministically to a single next state; there is no movement noise or slipping.
* **Boundary Conditions:** Attempting to move outside the 10×10 grid keeps the taxi in its current cell (and still incurs the `-1.0` step penalty).
* **Illegal Pickup / Dropoff:** Leaves the taxi's position and passenger status unchanged, incurs a `-10.0` penalty, and **does not** terminate the episode.
* **Valid Pickup:** Transitions `passengerLocationIdx` to `4` (in taxi), incurs the standard `-1.0` step cost, and continues the episode.
* **Valid Dropoff:** Awards `+20.0` and sets `done = true`, terminating the episode.

---

## Rewards

| Event                                    | Reward   | Episode Ends? | Rationale                                                                 |
| :--------------------------------------- | :------: | :-----------: | :------------------------------------------------------------------------ |
| Any movement step (including into edge)  | `-1.0`   | No            | Step cost that incentivizes finding the shortest route.                   |
| Valid **Pickup**                         | `-1.0`   | No            | Counts as a normal action step; transitions the agent to the drop-off phase. |
| Illegal **Pickup** or **Dropoff**        | `-10.0`  | No            | Strong rule-violation penalty discouraging invalid passenger actions.     |
| Valid **Dropoff** at destination         | `+20.0`  | **Yes**       | Primary goal-completion signal rewarding successful delivery.             |

### Optimal Episode Return

Because there are no internal walls, the shortest path between any two grid cells is their Manhattan distance. If $d_1$ is the Manhattan distance from the taxi's start cell to the passenger and $d_2$ is the Manhattan distance from the passenger to the destination:

* **Optimal step count:** $d_1 + d_2 + 2$ (includes 1 step for pickup and 1 step for dropoff)
* **Optimal cumulative reward:** $20 - (d_1 + d_2 + 1) = 19 - d_1 - d_2$

*(Note: On a 10×10 grid, long cross-grid trips can have optimal cumulative rewards below `0.0` because $d_1 + d_2$ can exceed `19`, while the final drop-off step still awards `+20.0` and shorter routes always remain strictly higher-valued.)*

---

## Episode Lifecycle (Reset & Termination)

* **Initialization / `reset()`:**
  * Places the taxi at a uniformly random cell `(taxiRow, taxiCol)` with `row, col ∈ [0, 9]`.
  * Places the passenger at a uniformly random landmark `passengerLocationIdx ∈ {0, 1, 2, 3}`.
  * Chooses a uniformly random destination `destinationIdx ∈ {0, 1, 2, 3}` such that `destinationIdx != passengerLocationIdx`.
  * Returns the encoded initial state in `[0, 1999]`.
* **Termination:** An episode ends (`done = true`) **only** when the agent executes a valid **Dropoff** (`action == 5`) with the passenger inside the taxi at the correct destination.
* **Step Limit Safeguard:** `TaxiEnvironment` itself does not enforce a maximum step limit. During greedy evaluation and benchmarks, `MainEvaluator` caps episodes at `999` steps to prevent infinite loops if an agent has not converged.

---

## Training, Evaluation & Benchmarks in This Project

### Entry Point (`RunnerTaxiDriver`)

`pt.runner.RunnerTaxiDriver` orchestrates the full lifecycle:

1. Starts a WebSocket `VisualizerServer` on port `8887`.
2. Creates a `TaxiEnvironment` (`2,000` states, `6` actions) and a `QLearningAgent` (a `SARSAAgent` instance is also prepared in the runner and can be enabled by uncommenting its training/summary lines).
3. Trains `QLearningAgent` for **`1,000,000` episodes** via `MainEvaluator.trainAgent(...)` (without live streaming during training for speed):
   * Default `QLearningAgent` / `BaseAgent` hyperparameters: `alpha = 0.5`, `gamma = 0.99`, initial `epsilon = 0.1`, multiplicative decay `epsilonDecay = 0.995` per episode down to `epsilonMin = 0.01`, zero-initialized `2,000 × 6` Q-table (`12,000` entries).
   * For off-policy agents (`Q_LEARNING`), `MainEvaluator.trainAgent(...)` picks the first action of each episode uniformly at random and uses ε-greedy selection thereafter.
4. Evaluates the learned Q-table greedily (`epsilon = 0`) over **`1,000` episodes** via `MainEvaluator.evaluateAgent(...)`, streaming each step to the WebSocket visualizer (with a `100 ms` delay per step) and reporting:
   * **Success Rate** (percentage of episodes ending with final-step reward `> 0.0`)
   * **Average Steps per Success**
   * **Average Reward per Episode**
5. Runs deterministic Taxi benchmark scenarios (`MainEvaluator.runBenchmarkTestTaxiDriver(...)`).
6. Prints the overall and last-100-episodes training reward averages via `PrintUtils.printRewardSummary(...)`.
   * *Note:* `PrintUtils.printGridPolicy(...)` is intentionally not used for `TaxiEnvironment`, since a single 2D grid cannot display a 2,000-state policy whose optimal actions depend on passenger and destination status.
7. Stops the WebSocket server.

### Built-in Benchmark Scenarios

At the end of `evaluateAgent(...)`, `MainEvaluator.runBenchmarkTestTaxiDriver(double[][] qTable)` runs two fixed greedy episodes:

| Benchmark   | Initial Configuration (`setState`)                       | Optimal Path Breakdown                                         | Optimal Steps | Optimal Reward |
| :---------- | :------------------------------------------------------- | :------------------------------------------------------------- | :-----------: | :------------: |
| Benchmark 1 | Taxi `(5, 5)`, Passenger `Y (9, 0)`, Dest `G (0, 9)` (`setState(5, 5, 2, 1)`) | 9 moves to `Y` + 1 Pickup + 18 moves to `G` + 1 Dropoff        | `29`          | `-8.0`         |
| Benchmark 2 | Taxi `(0, 1)`, Passenger `R (0, 0)`, Dest `G (0, 9)` (`setState(0, 1, 0, 1)`) | 1 move to `R` + 1 Pickup + 9 moves to `G` + 1 Dropoff          | `12`          | `+9.0`         |

---

## Live WebSocket Visualization

During evaluation (or training when a `VisualizerServer` is passed), `MainEvaluator.handleVisualization(...)` broadcasts a JSON-serialized `TaxiDriverAgentStatus` object over `ws://localhost:8887/taxidriver` after each step:

```json
{
  "agentStatus": {
    "agentPosition": 55,
    "epoch": 0,
    "stepCount": 4,
    "totalReward": -4.0
  },
  "passengerLocation": 2,
  "destinationLocation": 1
}
```

* `agentStatus.agentPosition`: 1D grid index `taxiRow * 10 + taxiCol` (`0..99`).
* `passengerLocation`: `0` (`R`), `1` (`G`), `2` (`Y`), `3` (`B`), or `4` (`T` — inside the taxi).
* `destinationLocation`: `0` (`R`), `1` (`G`), `2` (`Y`), or `3` (`B`).

Opening `frontend/taxidriver.html` in a browser connects to `ws://localhost:8887/taxidriver` and displays:

* The 10×10 grid with colored landmark cells (`R` at `0`, `G` at `9`, `Y` at `90`, `B` at `98`) and the taxi's live position highlighted.
* A **Live Data** panel showing the current Episode, Step count, Reward, Passenger Location (`R`, `G`, `Y`, `B`, or `T`), and Drop-Off Location (`R`, `G`, `Y`, or `B`).

---

## Challenges for RL Agents

1. **Larger Composite State Space:** With `2,000` states (4× larger than the 5×5 version, with `2,000 × 6 = 12,000` Q-table entries), agents require substantially more exploration and episodes to visit and accurately estimate all `(state, action)` pairs.
2. **Hierarchical / Multi-Stage Structure:** The agent must implicitly learn two distinct sub-policies—one for approaching the passenger before pickup and another for approaching the destination after pickup—conditioned on `passengerLocationIdx`.
3. **Longer Horizons & Delayed Credit Assignment:** Trips across a 10×10 grid can take up to 38 steps optimally; the only positive reward (`+20.0`) occurs on the final step, requiring backward value propagation across much longer trajectories.
4. **Opaque Tabular State IDs:** Tabular agents only observe an integer state ID (`0..1999`) and cannot generalize spatially across coordinates, so each `(passengerLocationIdx, destinationIdx)` combination must be learned separately.

---

## Key Project Files

| File | Role |
| :--- | :--- |
| `src/main/java/pt/rl/mdp/env/TaxiEnvironment.java` | Core 10×10 Taxi MDP environment (`reset`, `step`, `setState`, state encoding, landmarks) |
| `src/main/java/pt/rl/mdp/vo/TaxiDriverAgentStatus.java` | WebSocket JSON status record pairing `AgentStatus` with passenger and destination indices |
| `src/main/java/pt/runner/RunnerTaxiDriver.java` | Executable entry point for training, evaluating, and visualizing the Taxi agent |
| `src/main/java/pt/runner/MainEvaluator.java` | Shared training loop, greedy evaluator, Taxi visualization dispatch, and deterministic benchmarks |
| `src/main/java/pt/server/VisualizerServer.java` | WebSocket broadcast server streaming live state updates on port `8887` |
| `frontend/taxidriver.html` | Browser-based 10×10 grid and live telemetry visualizer for Taxi episodes |
| `src/test/java/pt/rl/TaxiEnvironmentTest.java` | JUnit 5 tests for 10×10 geometry, bijective state encoding, dynamics, and Q-learning convergence |
