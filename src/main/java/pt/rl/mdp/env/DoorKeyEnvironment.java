package pt.rl.mdp.env;

import pt.rl.mdp.vo.StepResult;

import java.util.HashMap;
import java.util.Map;
import java.util.Set;

/**
 * MiniGrid-style Door &amp; Key 6&times;6 deterministic grid-world {@link Environment} testing
 * non-spatial state features and multi-step sub-goal planning.
 *
 * <p>A vertical wall along column {@code 3} divides the 6&times;6 grid into two rooms connected by
 * a single locked door at {@code (2, 3)}. The agent starts in the first room at {@code (0, 0)},
 * cannot enter the door tile until it acquires the key at {@code (4, 1)}, and must then pass
 * through the unlocked door to reach the goal in the second room at {@code (5, 5)}:</p>
 * <pre>{@code
 * col: 0  1  2  3  4  5
 * r=0: S  .  .  #  .  .
 * r=1: .  .  .  #  .  .
 * r=2: .  .  .  D  .  .
 * r=3: .  .  .  #  .  .
 * r=4: .  K  .  #  .  .
 * r=5: .  .  .  #  .  G
 * }</pre>
 *
 * <p><b>State Space ({@code 72} states):</b> Encodes {@code (row, col, hasKey)} by doubling the
 * 36-cell spatial grid:</p>
 * <pre>{@code
 * state = (row * N_COLS + col) * 2 + (hasKey ? 1 : 0)
 * }</pre>
 *
 * <p><b>Actions:</b></p>
 * <ul>
 *     <li>{@code 0} — Up (North)</li>
 *     <li>{@code 1} — Right (East)</li>
 *     <li>{@code 2} — Down (South)</li>
 *     <li>{@code 3} — Left (West)</li>
 *     <li>{@code 4} — Pickup (only when constructed with {@code requireExplicitPickup = true})</li>
 * </ul>
 * <p>In the default 4-action mode ({@code requireExplicitPickup = false}), stepping onto the key
 * tile automatically sets {@code hasKey = true}. Moves into grid boundaries, wall cells, or the
 * locked door (while {@code hasKey == false}) leave the agent in its current cell.</p>
 *
 * <p><b>Rewards &amp; Termination:</b> {@code -1.0} per step; {@code +10.0} and
 * {@code done = true} upon reaching the goal cell {@code (5, 5)}. Optimal path length is 14 steps
 * in 4-action mode (15 steps with explicit pickup).</p>
 *
 * @see Environment
 * @see pt.rl.mdp.vo.DoorKeyAgentStatus
 * @see pt.runner.RunnerDoorKey
 */
public class DoorKeyEnvironment implements Environment {

    /** Action index for moving one cell up (north). */
    public static final int ACTION_UP = 0;
    /** Action index for moving one cell right (east). */
    public static final int ACTION_RIGHT = 1;
    /** Action index for moving one cell down (south). */
    public static final int ACTION_DOWN = 2;
    /** Action index for moving one cell left (west). */
    public static final int ACTION_LEFT = 3;
    /** Action index for explicitly picking up the key (enabled only when {@code requireExplicitPickup} is {@code true}). */
    public static final int ACTION_PICKUP = 4;

    private static final int N_ROWS = 6;
    private static final int N_COLS = 6;
    private static final int NUM_STATES = N_ROWS * N_COLS * 2;

    private static final int START_ROW = 0;
    private static final int START_COL = 0;
    private static final int START_POS_1D = START_ROW * N_COLS + START_COL; // 0

    private static final int KEY_ROW = 4;
    private static final int KEY_COL = 1;
    private static final int KEY_POS_1D = KEY_ROW * N_COLS + KEY_COL; // 25

    private static final int DOOR_ROW = 2;
    private static final int DOOR_COL = 3;
    private static final int DOOR_POS_1D = DOOR_ROW * N_COLS + DOOR_COL; // 15

    private static final int GOAL_ROW = 5;
    private static final int GOAL_COL = 5;
    private static final int GOAL_POS_1D = GOAL_ROW * N_COLS + GOAL_COL; // 35

    private static final Set<Integer> WALL_POSITIONS = Set.of(
            0 * N_COLS + 3, // (0, 3) -> 3
            1 * N_COLS + 3, // (1, 3) -> 9
            3 * N_COLS + 3, // (3, 3) -> 21
            4 * N_COLS + 3, // (4, 3) -> 27
            5 * N_COLS + 3  // (5, 3) -> 33
    );

    private static final double STEP_REWARD = -1.0;
    private static final double GOAL_REWARD = 10.0;

    private final boolean requireExplicitPickup;
    private final int numActions;

    private int agentRow;
    private int agentCol;
    private boolean hasKey;

    /**
     * Constructs a 4-action {@code DoorKeyEnvironment} where stepping onto the key tile
     * automatically picks up the key.
     */
    public DoorKeyEnvironment() {
        this(false);
    }

    /**
     * Constructs a {@code DoorKeyEnvironment} with configurable key-pickup mechanics.
     *
     * @param requireExplicitPickup {@code false} for the standard 4-action mode (automatic pickup
     *                              upon stepping onto the key tile); {@code true} for 5-action
     *                              mode requiring {@link #ACTION_PICKUP} ({@code 4}) while standing
     *                              on the key tile
     */
    public DoorKeyEnvironment(boolean requireExplicitPickup) {
        this.requireExplicitPickup = requireExplicitPickup;
        this.numActions = requireExplicitPickup ? 5 : 4;
        reset();
    }

    /**
     * Encodes a {@code (row, col, hasKey)} state tuple into its unique flat state index using
     * {@code (row * N_COLS + col) * 2 + (hasKey ? 1 : 0)}.
     *
     * @param row    zero-based grid row in {@code [0, 5]}
     * @param col    zero-based grid column in {@code [0, 5]}
     * @param hasKey whether the agent currently holds the key
     * @return the encoded state index in {@code [0, 71]}
     */
    public static int encodeState(int row, int col, boolean hasKey) {
        return (row * N_COLS + col) * 2 + (hasKey ? 1 : 0);
    }

    /**
     * {@inheritDoc}
     *
     * @return {@code 72} ({@code 6 * 6 * 2})
     */
    @Override
    public int getNumStates() {
        return NUM_STATES;
    }

    /**
     * {@inheritDoc}
     *
     * @return {@code 4} in auto-pickup mode, or {@code 5} when explicit pickup is required
     */
    @Override
    public int getNumActions() {
        return numActions;
    }

    /**
     * Resets the agent to the start tile {@code (0, 0)} without the key ({@code hasKey = false}).
     *
     * @return the encoded initial state ({@code 0})
     */
    @Override
    public int reset() {
        this.agentRow = START_ROW;
        this.agentCol = START_COL;
        this.hasKey = false;
        return encodeState(agentRow, agentCol, hasKey);
    }

    /**
     * Executes one deterministic step in the Door &amp; Key gridworld.
     *
     * <p>Movement actions ({@code 0..3}) attempt to move one tile in the chosen cardinal direction.
     * The move is blocked (leaving the agent in place) if the target cell is a wall or is the door
     * while {@code hasKey} is {@code false}. Stepping onto the key tile automatically sets
     * {@code hasKey = true} when {@code requireExplicitPickup} is {@code false}; otherwise,
     * {@link #ACTION_PICKUP} ({@code 4}) must be executed while standing on the key tile.</p>
     *
     * @param action the action index ({@code 0}: Up, {@code 1}: Right, {@code 2}: Down,
     *               {@code 3}: Left, and {@code 4}: Pickup when explicit pickup is enabled)
     * @return a {@link StepResult} with the encoded next state, reward ({@code +10.0} on reaching
     *         the goal, {@code -1.0} otherwise), and {@code done = true} when the goal is reached
     * @throws IllegalArgumentException if {@code action} is outside {@code [0, getNumActions() - 1]}
     */
    @Override
    public StepResult step(int action) {
        if (action < 0 || action >= numActions) {
            throw new IllegalArgumentException("Invalid action: " + action);
        }

        int nextRow = agentRow;
        int nextCol = agentCol;

        switch (action) {
            case ACTION_UP -> nextRow = Math.max(0, agentRow - 1);
            case ACTION_RIGHT -> nextCol = Math.min(N_COLS - 1, agentCol + 1);
            case ACTION_DOWN -> nextRow = Math.min(N_ROWS - 1, agentRow + 1);
            case ACTION_LEFT -> nextCol = Math.max(0, agentCol - 1);
            case ACTION_PICKUP -> {
                if (getAgentPosition1D() == KEY_POS_1D && !hasKey) {
                    hasKey = true;
                }
            }
            default -> throw new IllegalArgumentException("Invalid action: " + action);
        }

        int candidatePos = nextRow * N_COLS + nextCol;
        boolean blockedByWall = WALL_POSITIONS.contains(candidatePos);
        boolean blockedByLockedDoor = (candidatePos == DOOR_POS_1D && !hasKey);

        if (!blockedByWall && !blockedByLockedDoor) {
            agentRow = nextRow;
            agentCol = nextCol;
        }

        int currentPos = getAgentPosition1D();
        if (!requireExplicitPickup && currentPos == KEY_POS_1D && !hasKey) {
            hasKey = true;
        }

        boolean reachedGoal = (currentPos == GOAL_POS_1D);
        double reward = reachedGoal ? GOAL_REWARD : STEP_REWARD;
        return new StepResult(encodeState(agentRow, agentCol, hasKey), reward, reachedGoal);
    }

    /**
     * {@inheritDoc}
     *
     * @return {@code 6}
     */
    @Override
    public int getGridRows() {
        return N_ROWS;
    }

    /**
     * {@inheritDoc}
     *
     * @return {@code 6}
     */
    @Override
    public int getGridCols() {
        return N_COLS;
    }

    /**
     * Returns markers for the start ({@code "S"}), key ({@code "K"}), door ({@code "D"}),
     * goal ({@code "G"}), and wall ({@code "#"}) tiles.
     *
     * @return a map from 1D row-major grid indices to their single-character symbols
     */
    @Override
    public Map<Integer, String> getSpecialStates() {
        final Map<Integer, String> special = new HashMap<>();
        special.put(START_POS_1D, "S");
        special.put(KEY_POS_1D, "K");
        special.put(DOOR_POS_1D, "D");
        special.put(GOAL_POS_1D, "G");
        WALL_POSITIONS.forEach(w -> special.put(w, "#"));
        return special;
    }

    /**
     * Returns the agent's current zero-based row coordinate.
     *
     * @return row index in {@code [0, 5]}
     */
    public int getAgentRow() {
        return agentRow;
    }

    /**
     * Returns the agent's current zero-based column coordinate.
     *
     * @return column index in {@code [0, 5]}
     */
    public int getAgentCol() {
        return agentCol;
    }

    /**
     * Returns the agent's current 1D row-major grid position ({@code row * 6 + col}).
     *
     * @return 1D grid index in {@code [0, 35]}
     */
    public int getAgentPosition1D() {
        return agentRow * N_COLS + agentCol;
    }

    /**
     * Reports whether the agent currently holds the key in the active episode.
     *
     * @return {@code true} if the key has been acquired; {@code false} otherwise
     */
    public boolean hasKey() {
        return hasKey;
    }

    /**
     * Reports whether this environment requires an explicit {@link #ACTION_PICKUP} action to
     * collect the key.
     *
     * @return {@code true} for 5-action explicit-pickup mode; {@code false} for 4-action auto-pickup mode
     */
    public boolean isRequireExplicitPickup() {
        return requireExplicitPickup;
    }

    /**
     * Returns the 1D row-major grid index of the key tile.
     *
     * @return {@code 25} ({@code row 4, col 1})
     */
    public int getKeyPosition1D() {
        return KEY_POS_1D;
    }

    /**
     * Returns the 1D row-major grid index of the door tile.
     *
     * @return {@code 15} ({@code row 2, col 3})
     */
    public int getDoorPosition1D() {
        return DOOR_POS_1D;
    }

    /**
     * Returns the 1D row-major grid index of the goal tile.
     *
     * @return {@code 35} ({@code row 5, col 5})
     */
    public int getGoalPosition1D() {
        return GOAL_POS_1D;
    }

    /**
     * Returns the unmodifiable set of 1D row-major indices occupied by impassable wall tiles.
     *
     * @return set of wall tile indices ({@code {3, 9, 21, 27, 33}})
     */
    public Set<Integer> getWallPositions1D() {
        return WALL_POSITIONS;
    }
}
