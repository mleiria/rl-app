package pt.rl.mdp.env;

import pt.rl.mdp.vo.StepResult;

import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;

/**
 * Classic Sutton &amp; Barto Cliff Walking 4&times;12 deterministic grid-world {@link Environment}.
 *
 * <p>The grid contains 48 states indexed in row-major order ({@code state = row * 12 + col}):</p>
 * <ul>
 *     <li><b>Start ({@code S}):</b> state {@code 36} (bottom-left corner, row 3, col 0)</li>
 *     <li><b>Goal ({@code G}):</b> state {@code 47} (bottom-right corner, row 3, col 11)</li>
 *     <li><b>Cliff ({@code C}):</b> states {@code 37} through {@code 46} (bottom row between start and goal)</li>
 * </ul>
 *
 * <p><b>Actions:</b> {@code 0} = Up, {@code 1} = Right, {@code 2} = Down, {@code 3} = Left.
 * Moves against the outer grid boundary leave the agent in place.</p>
 *
 * <p><b>Rewards and Termination:</b></p>
 * <ul>
 *     <li>Stepping onto a cliff cell returns the agent to state {@code 36}, yields a reward of
 *         {@code -100.0}, and terminates the episode ({@code done = true}).</li>
 *     <li>Reaching the goal state ({@code 47}) yields a reward of {@code -1.0} and terminates the
 *         episode ({@code done = true}).</li>
 *     <li>Every other step yields a reward of {@code -1.0} and continues the episode ({@code done = false}).</li>
 * </ul>
 *
 * @see Environment
 * @see pt.runner.RunnerCliffWalking
 */
public class CliffWalkingEnvironment implements Environment {
    private static final int N_ROWS = 4; // Number of rows in the grid
    private static final int N_COLS = 12; // Number of columns in the grid
    private static final int NUM_STATES = N_ROWS * N_COLS; // Total number of states in the grid
    private static final int NUM_ACTIONS = 4; // Number of actions (up, down, left, right)
    private static final int START_STATE = 36; // Starting state (row 3, column 0)
    private static final int GOAL_STATE = 47; // Goal state (row 3, column 11)
    private static final Set<Integer> CLIFF_STATES = new HashSet<>();

    static {
        for (int i = 37; i < 47; i++) {
            CLIFF_STATES.add(i);
        }
    }

    private int currentState;

    /**
     * Constructs a new {@code CliffWalkingEnvironment} positioned at the start state ({@code 36}).
     */
    public CliffWalkingEnvironment() {
        this.currentState = START_STATE; // Initialize to the starting state
    }


    /**
     * {@inheritDoc}
     *
     * @return {@code 48} ({@code 4 * 12})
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
     * Resets the agent back to the bottom-left start state ({@code 36}).
     *
     * @return {@code 36}
     */
    @Override
    public int reset() {
        this.currentState = START_STATE;
        return this.currentState;
    }

    /**
     * Executes one deterministic move on the 4&times;12 cliff-walking grid.
     *
     * @param action the direction to move ({@code 0}: Up, {@code 1}: Right, {@code 2}: Down, {@code 3}: Left)
     * @return a {@link StepResult} with the new state (reset to {@code 36} on a cliff fall),
     *         reward ({@code -100.0} on cliff, {@code -1.0} otherwise), and {@code done = true}
     *         when either a cliff cell or the goal state ({@code 47}) is entered
     */
    @Override
    public StepResult step(int action) {
        int row = currentState / N_COLS;
        int col = currentState % N_COLS;

        if (action == 0) row = Math.max(0, row - 1);
        else if (action == 1) col = Math.min(N_COLS - 1, col + 1);
        else if (action == 2) row = Math.min(N_ROWS - 1, row + 1);
        else if (action == 3) col = Math.max(0, col - 1);

        this.currentState = row * N_COLS + col;

        if (CLIFF_STATES.contains(this.currentState)) {
            // Fell off the cliff, send back to start
            this.currentState = START_STATE;
            return new StepResult(this.currentState, -100.0, true);
        }

        if (this.currentState == GOAL_STATE) {
            return new StepResult(this.currentState, -1.0, true);
        }

        return new StepResult(this.currentState, -1.0, false);
    }

    /**
     * {@inheritDoc}
     *
     * @return {@code 4}
     */
    @Override
    public int getGridRows() {
        return N_ROWS;
    }

    /**
     * {@inheritDoc}
     *
     * @return {@code 12}
     */
    @Override
    public int getGridCols() {
        return N_COLS;
    }

    /**
     * Returns markers for the start ({@code "S"}), goal ({@code "G"}), and cliff ({@code "C"}) states.
     *
     * @return a map from special state indices to their single-character labels
     */
    @Override
    public Map<Integer, String> getSpecialStates() {
        final Map<Integer, String> special = new HashMap<>();
        special.put(START_STATE, "S");
        special.put(GOAL_STATE, "G");
        CLIFF_STATES.forEach(c -> special.put(c, "C"));
        return special;
    }
}
