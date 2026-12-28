package pt.rl.mdp.env.marl;

import pt.rl.mdp.vo.MultiAgentStepResult;

import java.util.HashMap;
import java.util.Map;
import java.util.Random;

/**
 * Two-agent 10&times;10 Mouse Maze environment with resource-contention conflict resolution.
 *
 * <p>Extends {@link pt.rl.mdp.env.MouseEnvironment} to two simultaneous agents operating on a
 * shared 10&times;10 grid with fixed start ({@code 0}), exit ({@code 99}), food ({@code 27}), and
 * water ({@code 72}) tiles. Because the step signature accepts a joint action array, this class
 * does not implement the single-agent {@link pt.rl.mdp.env.Environment} interface.</p>
 *
 * <p><b>Joint State Space ({@code 160,000} states):</b> Encodes both agents' positions and
 * food/water collection flags in mixed-radix order:
 * {@code ((((pos1 * 100 + pos2) * 2 + e1) * 2 + d1) * 2 + e2) * 2 + d2}.</p>
 *
 * <p><b>Conflict Rule &amp; Rewards:</b></p>
 * <ul>
 *     <li>Each agent incurs a {@code -1.0} step penalty every turn.</li>
 *     <li>If both agents attempt to step onto the food or water tile on the same turn, both suffer
 *         a lethal conflict ({@code -100.0} additional penalty each), neither moves, and the
 *         episode terminates immediately.</li>
 *     <li>Otherwise, each agent earns {@code +20.0} upon first reaching food or water, and
 *         {@code +50.0} (if both eaten and drunk) or {@code -50.0} (otherwise) upon reaching the
 *         exit, which ends the episode.</li>
 * </ul>
 *
 * @see pt.rl.mdp.env.MouseEnvironment
 * @see MultiAgentStepResult
 */
public class MultiMouseEnvironment { // Can't implement the single-agent Environment interface directly

    // --- Grid and Action Constants ---
    private static final int GRID_ROWS = 10;
    private static final int GRID_COLS = 10;
    private static final int NUM_AGENTS = 2;
    private static final int NUM_ACTIONS = 4; // 0:N, 1:S, 2:E, 3:W

    // --- State Space Calculation ---
    // State: (pos1 * pos2 * eaten1 * drunk1 * eaten2 * drunk2)
    private static final int NUM_STATES = (GRID_ROWS * GRID_COLS) * (GRID_ROWS * GRID_COLS) * 2 * 2 * 2 * 2;

    // --- Special Locations ---
    private final int startState1D = 0;
    private final int exitState1D = (GRID_ROWS * GRID_COLS) - 1;
    private int foodState1D;
    private int waterState1D;

    // --- Internal State Variables for BOTH agents ---
    private int agent1Row, agent1Col;
    private boolean agent1HasEaten, agent1HasDrunk;

    private int agent2Row, agent2Col;
    private boolean agent2HasEaten, agent2HasDrunk;

    private final Random random = new Random();

    /**
     * Constructs a new {@code MultiMouseEnvironment} and initializes it via {@link #reset()}.
     */
    public MultiMouseEnvironment() {
        reset();
    }

    /**
     * Returns the total number of joint states in the two-agent state space.
     *
     * @return {@code 160000} ({@code 100 * 100 * 2^4})
     */
    public int getNumStates() {
        return NUM_STATES;
    }

    /**
     * Returns the number of movement actions available to each agent.
     *
     * @return {@code 4} ({@code 0: North, 1: South, 2: East, 3: West})
     */
    public int getNumActions() {
        return NUM_ACTIONS;
    }

    /**
     * Resets both agents to the start tile {@code (0, 0)} with cleared food/water status and
     * sets the fixed resource locations ({@code foodState1D = 27}, {@code waterState1D = 72}).
     *
     * @return the encoded initial joint state ({@code 0})
     */
    public int reset() {
        // Reset agent 1
        this.agent1Row = 0;
        this.agent1Col = 0;
        this.agent1HasEaten = false;
        this.agent1HasDrunk = false;

        // Reset agent 2
        this.agent2Row = 0;
        this.agent2Col = 0;
        this.agent2HasEaten = false;
        this.agent2HasDrunk = false;

        // Randomize food/water (can be fixed for easier learning)
        // For this example, let's fix them to make the problem solvable.
        this.foodState1D = 27;
        this.waterState1D = 72;

        return encodeState();
    }

    /**
     * Encodes the complete two-agent world state ({@code pos1, pos2, e1, d1, e2, d2}) into a
     * single integer index in {@code [0, 159999]}.
     *
     * @return the mixed-radix encoded joint state
     */
    private int encodeState() {
        int pos1 = agent1Row * GRID_COLS + agent1Col;
        int pos2 = agent2Row * GRID_COLS + agent2Col;
        int e1 = agent1HasEaten ? 1 : 0;
        int d1 = agent1HasDrunk ? 1 : 0;
        int e2 = agent2HasEaten ? 1 : 0;
        int d2 = agent2HasDrunk ? 1 : 0;

        // Use a base-N encoding system where N is the size of each state variable
        int state = pos1;
        state = state * 100 + pos2;
        state = state * 2 + e1;
        state = state * 2 + d1;
        state = state * 2 + e2;
        state = state * 2 + d2;
        return state;
    }

    /**
     * Executes one simultaneous joint step for both agents, resolving resource collisions and
     * computing per-agent rewards.
     *
     * <p>The returned {@link MultiAgentStepResult} carries the shared encoded joint state in
     * {@link MultiAgentStepResult#nextState1()} and {@code 0} in
     * {@link MultiAgentStepResult#nextState2()}.</p>
     *
     * @param actions a 2-element array where {@code actions[0]} is agent 1's action and
     *                {@code actions[1]} is agent 2's action ({@code 0: N, 1: S, 2: E, 3: W})
     * @return a {@link MultiAgentStepResult} containing the encoded joint next state, per-agent
     *         rewards array {@code [reward1, reward2]}, and episode termination flag
     */
    public MultiAgentStepResult step(int[] actions) {
        // --- 1. Calculate potential next positions ---
        int[] nextRow = {agent1Row, agent2Row};
        int[] nextCol = {agent1Col, agent2Col};
        for (int i = 0; i < NUM_AGENTS; i++) {
            switch (actions[i]) {
                case 0:
                    nextRow[i] = Math.max(0, nextRow[i] - 1);
                    break; // N
                case 1:
                    nextRow[i] = Math.min(GRID_ROWS - 1, nextRow[i] + 1);
                    break; // S
                case 2:
                    nextCol[i] = Math.min(GRID_COLS - 1, nextCol[i] + 1);
                    break; // E
                case 3:
                    nextCol[i] = Math.max(0, nextCol[i] - 1);
                    break; // W
            }
        }
        int nextPos1 = nextRow[0] * GRID_COLS + nextCol[0];
        int nextPos2 = nextRow[1] * GRID_COLS + nextCol[1];

        double[] rewards = {-1.0, -1.0}; // Default step penalty for each agent
        boolean done = false;

        // --- 2. Check for the new "death" rule (Conflict Resolution) ---
        boolean agent1Dies = false;
        boolean agent2Dies = false;

        // If they try to move to the exact same resource square on the same turn, they both die.
        if (nextPos1 == nextPos2 && (nextPos1 == foodState1D || nextPos1 == waterState1D)) {
            agent1Dies = true;
            agent2Dies = true;
        }

        if (agent1Dies || agent2Dies) {
            if (agent1Dies) rewards[0] -= 100.0; // Strong penalty for dying
            if (agent2Dies) rewards[1] -= 100.0;
            done = true;
            // No need to update positions or check other rewards, the episode is over.
            return new MultiAgentStepResult(encodeState(), 0, rewards, true);
        }

        // --- 3. If no conflict, update positions ---
        agent1Row = nextRow[0];
        agent1Col = nextCol[0];
        agent2Row = nextRow[1];
        agent2Col = nextCol[1];

        // --- 4. Check for rewards and status changes for each agent ---
        // Agent 1
        if (nextPos1 == foodState1D && !agent1HasEaten) {
            agent1HasEaten = true;
            rewards[0] += 20.0;
        }
        if (nextPos1 == waterState1D && !agent1HasDrunk) {
            agent1HasDrunk = true;
            rewards[0] += 20.0;
        }
        if (nextPos1 == exitState1D) {
            rewards[0] += (agent1HasEaten && agent1HasDrunk) ? 50.0 : -50.0;
            done = true;
        }

        // Agent 2
        if (nextPos2 == foodState1D && !agent2HasEaten) {
            agent2HasEaten = true;
            rewards[1] += 20.0;
        }
        if (nextPos2 == waterState1D && !agent2HasDrunk) {
            agent2HasDrunk = true;
            rewards[1] += 20.0;
        }
        if (nextPos2 == exitState1D) {
            rewards[1] += (agent2HasEaten && agent2HasDrunk) ? 50.0 : -50.0;
            done = true;
        }

        int nextState = encodeState();
        return new MultiAgentStepResult(nextState, 0, rewards, done);
    }

    /**
     * Returns markers for the start ({@code "S"}), exit ({@code "E"}), food ({@code "F"}), and
     * water ({@code "W"}) tiles for visualization or debugging.
     *
     * @return a map from 1D row-major tile indices to their single-character labels
     */
    public Map<Integer, String> getSpecialStates() {
        final Map<Integer, String> special = new HashMap<>();
        special.put(startState1D, "S");
        special.put(exitState1D, "E");
        special.put(foodState1D, "F");
        special.put(waterState1D, "W");
        return special;
    }
}
