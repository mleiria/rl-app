package pt.rl.mdp.env;

import pt.rl.mdp.vo.StepResult;

import java.util.HashMap;
import java.util.Map;
import java.util.Set;

/**
 * Classic Sutton, Precup &amp; Singh (1999) 11&times;11 Four Rooms deterministic grid-world
 * {@link Environment} for studying exploration bottlenecks.
 *
 * <p>The 11&times;11 grid ({@code 121} total tiles: {@code 17} interior wall tiles and
 * {@code 104} navigable floor tiles) is partitioned into four rooms connected exclusively by
 * four single-tile doorways (hallways):</p>
 * <pre>{@code
 * col:  0  1  2  3  4  5  6  7  8  9 10
 * r=0:  S  .  .  .  .  #  .  .  .  .  .
 * r=1:  .  .  .  .  .  #  .  .  .  .  .
 * r=2:  .  .  .  .  .  .  .  .  .  .  .   (doorway at (2, 5))
 * r=3:  .  .  .  .  .  #  .  .  .  .  .
 * r=4:  .  .  .  .  .  #  .  .  .  .  .
 * r=5:  #  .  #  #  #  #  .  .  .  .  .   (doorway at (5, 1))
 * r=6:  .  .  .  .  .  #  #  #  .  #  #   (doorway at (6, 8))
 * r=7:  .  .  .  .  .  #  .  .  .  .  .
 * r=8:  .  .  .  .  .  #  .  .  .  .  .
 * r=9:  .  .  .  .  .  .  .  .  .  .  .   (doorway at (9, 5))
 * r=10: .  .  .  .  .  #  .  .  .  .  G
 * }</pre>
 *
 * <p><b>State Space ({@code 121} flat grid indices; {@code 104} reachable states):</b>
 * Indexed in row-major order as {@code state = row * 11 + col}. Start {@code S} is at
 * {@code (0, 0)} (state {@code 0}) and Goal {@code G} is at {@code (10, 10)} (state {@code 120}).
 * Both shortest paths from {@code S} to {@code G} (via the top-right room or the bottom-left room)
 * have optimal length {@code 20} steps.</p>
 *
 * <p><b>Actions ({@code 4}):</b> {@code 0} = Up, {@code 1} = Right, {@code 2} = Down,
 * {@code 3} = Left. Moves into outer boundaries or interior wall tiles leave the agent in place.</p>
 *
 * <p><b>Reward Modes ({@link RewardMode}):</b></p>
 * <ul>
 *     <li>{@link RewardMode#SPARSE} (default): {@code 0.0} per non-terminal step and {@code +1.0}
 *         upon reaching the goal.</li>
 *     <li>{@link RewardMode#STEP_PENALTY}: {@code -1.0} on every step until the goal is reached.</li>
 * </ul>
 *
 * @see Environment
 * @see pt.runner.RunnerFourRooms
 */
public class FourRoomsEnvironment implements Environment {

    /**
     * Reward shaping mode for {@link FourRoomsEnvironment}.
     */
    public enum RewardMode {
        /** Sparse goal reward: {@code 0.0} per step and {@code +1.0} upon entering the goal tile. */
        SPARSE,
        /** Dense step penalty: {@code -1.0} on every step (including the step entering the goal). */
        STEP_PENALTY
    }

    /** Action index for moving one tile up (north). */
    public static final int ACTION_UP = 0;
    /** Action index for moving one tile right (east). */
    public static final int ACTION_RIGHT = 1;
    /** Action index for moving one tile down (south). */
    public static final int ACTION_DOWN = 2;
    /** Action index for moving one tile left (west). */
    public static final int ACTION_LEFT = 3;

    private static final int N_ROWS = 11;
    private static final int N_COLS = 11;
    private static final int NUM_STATES = N_ROWS * N_COLS; // 121 grid cells (104 navigable)
    private static final int NUM_ACTIONS = 4;

    private static final int START_STATE = 0;                     // (0, 0)
    private static final int GOAL_STATE = N_ROWS * N_COLS - 1;    // (10, 10) -> 120

    private static final Set<Integer> DOORWAY_STATES = Set.of(
            2 * N_COLS + 5, // (2, 5)  -> 27  (Top-Left <-> Top-Right)
            5 * N_COLS + 1, // (5, 1)  -> 56  (Top-Left <-> Bottom-Left)
            6 * N_COLS + 8, // (6, 8)  -> 74  (Top-Right <-> Bottom-Right)
            9 * N_COLS + 5  // (9, 5)  -> 104 (Bottom-Left <-> Bottom-Right)
    );

    private static final Set<Integer> WALL_STATES = Set.of(
            // Vertical dividing wall at col 5 (doorways at rows 2 and 9)
            0 * N_COLS + 5,  // 5
            1 * N_COLS + 5,  // 16
            3 * N_COLS + 5,  // 38
            4 * N_COLS + 5,  // 49
            5 * N_COLS + 5,  // 60
            6 * N_COLS + 5,  // 71
            7 * N_COLS + 5,  // 82
            8 * N_COLS + 5,  // 93
            10 * N_COLS + 5, // 115
            // Left horizontal wall at row 5 (doorway at col 1)
            5 * N_COLS + 0,  // 55
            5 * N_COLS + 2,  // 57
            5 * N_COLS + 3,  // 58
            5 * N_COLS + 4,  // 59
            // Right horizontal wall at row 6 (doorway at col 8)
            6 * N_COLS + 6,  // 72
            6 * N_COLS + 7,  // 73
            6 * N_COLS + 9,  // 75
            6 * N_COLS + 10  // 76
    );

    private final RewardMode rewardMode;
    private int currentState;

    /**
     * Constructs a Four Rooms environment using the default {@link RewardMode#SPARSE} reward
     * scheme ({@code 0.0} per step, {@code +1.0} at the goal).
     */
    public FourRoomsEnvironment() {
        this(RewardMode.SPARSE);
    }

    /**
     * Constructs a Four Rooms environment with the specified {@link RewardMode}.
     *
     * @param rewardMode reward scheme to emit on each transition ({@link RewardMode#SPARSE} or
     *                   {@link RewardMode#STEP_PENALTY})
     * @throws IllegalArgumentException if {@code rewardMode} is {@code null}
     */
    public FourRoomsEnvironment(RewardMode rewardMode) {
        if (rewardMode == null) {
            throw new IllegalArgumentException("RewardMode must not be null.");
        }
        this.rewardMode = rewardMode;
        this.currentState = START_STATE;
    }

    /**
     * {@inheritDoc}
     *
     * @return {@code 121} ({@code 11 * 11} grid indices, of which {@code 104} are navigable floor cells)
     */
    @Override
    public int getNumStates() {
        return NUM_STATES;
    }

    /**
     * {@inheritDoc}
     *
     * @return {@code 4} ({@code 0: Up, 1: Right, 2: Down, 3: Left})
     */
    @Override
    public int getNumActions() {
        return NUM_ACTIONS;
    }

    /**
     * Resets the agent to the top-left start cell {@code (0, 0)} (state {@code 0}).
     *
     * @return {@code 0}
     */
    @Override
    public int reset() {
        this.currentState = START_STATE;
        return this.currentState;
    }

    /**
     * Executes one deterministic movement step in the 11&times;11 Four Rooms grid.
     *
     * <p>Moves against the outer grid boundary or into an interior wall tile leave the agent in
     * its current state. Entering the goal tile {@code (10, 10)} terminates the episode.</p>
     *
     * @param action the movement direction ({@code 0}: Up, {@code 1}: Right, {@code 2}: Down, {@code 3}: Left)
     * @return a {@link StepResult} with the resulting state, immediate reward according to
     *         {@link #getRewardMode()}, and {@code done = true} when the goal is reached
     * @throws IllegalArgumentException if {@code action} is outside {@code [0, 3]}
     */
    @Override
    public StepResult step(int action) {
        int row = currentState / N_COLS;
        int col = currentState % N_COLS;

        switch (action) {
            case ACTION_UP -> row = Math.max(0, row - 1);
            case ACTION_RIGHT -> col = Math.min(N_COLS - 1, col + 1);
            case ACTION_DOWN -> row = Math.min(N_ROWS - 1, row + 1);
            case ACTION_LEFT -> col = Math.max(0, col - 1);
            default -> throw new IllegalArgumentException("Invalid action: " + action);
        }

        int candidateState = row * N_COLS + col;
        if (!WALL_STATES.contains(candidateState)) {
            this.currentState = candidateState;
        }

        boolean reachedGoal = (this.currentState == GOAL_STATE);
        double reward = switch (rewardMode) {
            case SPARSE -> reachedGoal ? 1.0 : 0.0;
            case STEP_PENALTY -> -1.0;
        };

        return new StepResult(this.currentState, reward, reachedGoal);
    }

    /**
     * {@inheritDoc}
     *
     * @return {@code 11}
     */
    @Override
    public int getGridRows() {
        return N_ROWS;
    }

    /**
     * {@inheritDoc}
     *
     * @return {@code 11}
     */
    @Override
    public int getGridCols() {
        return N_COLS;
    }

    /**
     * Returns symbolic markers for the start ({@code "S"}), goal ({@code "G"}), and interior wall
     * ({@code "#"}) tiles. Doorway cells are intentionally omitted so policy grids display the
     * learned directional arrows passing through each bottleneck.
     *
     * @return a map from 1D row-major grid indices to single-character symbols
     */
    @Override
    public Map<Integer, String> getSpecialStates() {
        final Map<Integer, String> special = new HashMap<>();
        special.put(START_STATE, "S");
        special.put(GOAL_STATE, "G");
        WALL_STATES.forEach(w -> special.put(w, "#"));
        return special;
    }

    /**
     * Returns the active {@link RewardMode} configured for this environment.
     *
     * @return {@link RewardMode#SPARSE} or {@link RewardMode#STEP_PENALTY}
     */
    public RewardMode getRewardMode() {
        return rewardMode;
    }

    /**
     * Returns the number of navigable (non-wall) floor states in the Four Rooms grid.
     *
     * @return {@code 104} ({@code 121 - 17})
     */
    public int getNumNavigableStates() {
        return NUM_STATES - WALL_STATES.size();
    }

    /**
     * Returns the unmodifiable set of 1D row-major indices representing interior wall tiles.
     *
     * @return set of 17 wall state indices
     */
    public Set<Integer> getWallStates() {
        return WALL_STATES;
    }

    /**
     * Returns the unmodifiable set of 1D row-major indices representing the four single-tile
     * doorways connecting adjacent rooms: {@code (2, 5)}, {@code (5, 1)}, {@code (6, 8)}, and
     * {@code (9, 5)}.
     *
     * @return set of 4 doorway state indices
     */
    public Set<Integer> getDoorwayStates() {
        return DOORWAY_STATES;
    }

    /**
     * Returns the 1D row-major index of the goal tile.
     *
     * @return {@code 120} ({@code row 10, col 10})
     */
    public int getGoalState() {
        return GOAL_STATE;
    }
}
