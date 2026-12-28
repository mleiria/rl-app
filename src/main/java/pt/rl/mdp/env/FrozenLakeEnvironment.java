package pt.rl.mdp.env;

import pt.rl.mdp.vo.StepResult;

import java.util.HashMap;
import java.util.Map;
import java.util.Set;
import java.util.Random; // Added import for Random

/**
 * 4&times;4 Frozen Lake grid-world {@link Environment} supporting both deterministic and
 * stochastic ("slippery") transition dynamics.
 *
 * <p>States are indexed in row-major order ({@code 0..15}) on the standard 4&times;4 layout:</p>
 * <pre>{@code
 * S(0)  F(1)  F(2)  F(3)
 * F(4)  H(5)  F(6)  H(7)
 * F(8)  F(9)  F(10) H(11)
 * H(12) F(13) F(14) G(15)
 * }</pre>
 * <ul>
 *     <li><b>Start ({@code S}):</b> state {@code 0}</li>
 *     <li><b>Holes ({@code H}):</b> states {@code 5, 7, 11, 12} (terminal, reward {@code 0.0})</li>
 *     <li><b>Goal ({@code G}):</b> state {@code 15} (terminal, reward {@code 1.0})</li>
 *     <li><b>Frozen ({@code F}):</b> all remaining states (non-terminal, reward {@code 0.0})</li>
 * </ul>
 *
 * <p><b>Actions:</b> {@code 0} = Up, {@code 1} = Right, {@code 2} = Down, {@code 3} = Left.
 * When {@code isSlippery} is {@code true}, the agent executes the intended direction with 80%
 * probability, slips 90&deg; clockwise with 10% probability, and slips 90&deg; counter-clockwise
 * with 10% probability.</p>
 *
 * @see Environment
 * @see pt.runner.QLearningRunnerFrozenLake
 */
public class FrozenLakeEnvironment implements Environment {

    private static final int NUM_STATES = 16; // Example number of states
    private static final int NUM_ACTIONS = 4; // Example number of actions (up, down, left, right)
    private static final int GRID_SIZE = 4; // Example grid size (4x4)
    private static final Set<Integer> HOLES = Set.of(5, 7, 11, 12); // Example hole positions
    private static final int GOAL_STATE = 15; // Example goal state (bottom-right corner)

    private int currentState;
    // New variable for stochasticity
    private final boolean isSlippery;
    private final Random random; // Added Random instance

    /**
     * Constructs a deterministic ({@code isSlippery = false}) 4&times;4 Frozen Lake environment
     * starting at state {@code 0}.
     */
    public FrozenLakeEnvironment() {
        this.currentState = 0; // Start at the initial state
        this.random = new Random(); // Initialize Random
        isSlippery = false;
    }

    /**
     * Constructs a 4&times;4 Frozen Lake environment with configurable transition stochasticity.
     *
     * @param isSlippery {@code true} to enable slippery ice dynamics (80% intended direction,
     *                   10% slip clockwise, 10% slip counter-clockwise); {@code false} for
     *                   deterministic movement
     */
    public FrozenLakeEnvironment(final boolean isSlippery) {
        this.currentState = 0; // Start at the initial state
        this.random = new Random(); // Initialize Random
        this.isSlippery = isSlippery;
    }

    /**
     * {@inheritDoc}
     *
     * @return {@code 16} ({@code 4 * 4})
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
     * Resets the agent to the top-left start tile (state {@code 0}).
     *
     * @return {@code 0}
     */
    @Override
    public int reset() {
        this.currentState = 0; // Reset to the initial state
        return this.currentState;
    }

    /**
     * Executes one step in the Frozen Lake environment for the given intended action.
     *
     * <p><b>Step Mechanics:</b></p>
     * <ol>
     *     <li><b>Stochastic Slip (when {@code isSlippery == true}):</b> With probability {@code 0.1},
     *         the actual action rotates 90&deg; clockwise ({@code (intendedAction + 1) % 4});
     *         with probability {@code 0.1}, it rotates 90&deg; counter-clockwise
     *         ({@code (intendedAction + 3) % 4}); with probability {@code 0.8}, the intended
     *         action is executed unchanged. When {@code isSlippery == false}, the move is
     *         deterministic.</li>
     *     <li><b>Grid Transition:</b> Moves one cell in the actual direction, clamping to the
     *         4&times;4 boundaries so off-grid moves keep the agent on its current tile.</li>
     *     <li><b>Reward and Termination:</b>
     *         <ul>
     *             <li><b>Hole ({@code 5, 7, 11, 12}):</b> reward {@code 0.0}, {@code done = true}.</li>
     *             <li><b>Goal ({@code 15}):</b> reward {@code 1.0}, {@code done = true}.</li>
     *             <li><b>Frozen or Start tile:</b> reward {@code 0.0}, {@code done = false}.</li>
     *         </ul>
     *     </li>
     * </ol>
     *
     * @param intendedAction the intended movement direction ({@code 0}: Up, {@code 1}: Right,
     *                       {@code 2}: Down, {@code 3}: Left)
     * @return a {@link StepResult} containing the resulting state index, immediate reward, and
     *         episode termination flag
     */
    @Override
    public StepResult step(int intendedAction) {
        int actualAction = intendedAction;

        if(isSlippery){
            // 0.0 to 1.0
            final double roll = random.nextDouble();
            // Let's define 80% for Success, 10% slip right, 10% slip left
            if (roll < 0.1) {
                // Slip 90 degrees clockwise (Right relative to action)
                // If Up(0) -> Right(1). If Right(1) -> Down(2).
                actualAction = (intendedAction + 1) % 4;
            } else if (roll < 0.2) {
                // Slip 90 degrees counter-clockwise (Left relative to action)
                // If Up(0) -> Left(3).
                actualAction = (intendedAction + 3) % 4;
            }
            // else (0.2 to 1.0): actualAction remains intendedAction
        }



        int row = currentState / GRID_SIZE;
        int col = currentState % GRID_SIZE;
        //printMatrixState(row, col, action);

        if (actualAction == 0) row = Math.max(0, row - 1);         // Up
        else if (actualAction == 1) col = Math.min(GRID_SIZE - 1, col + 1); // Right
        else if (actualAction == 2) row = Math.min(GRID_SIZE - 1, row + 1); // Down
        else if (actualAction == 3) col = Math.max(0, col - 1);         // Left

        this.currentState = row * GRID_SIZE + col;

        if (HOLES.contains(this.currentState)) {
            return new StepResult(this.currentState, 0.0, true);
        }
        if (this.currentState == GOAL_STATE) {
            return new StepResult(this.currentState, 1.0, true);
        }

        return new StepResult(this.currentState, 0.0, false);
    }

    /**
     * Prints an ASCII snapshot of the 4&times;4 grid highlighting the agent's position and action
     * for debugging.
     *
     * @param row    the agent's current row
     * @param col    the agent's current column
     * @param action the action index being taken
     */
    private void printMatrixState(final int row, final int col, final int action) {

        for (int r = 0; r < GRID_SIZE; r++) {
            for (int c = 0; c < GRID_SIZE; c++) {
                int idx = r * GRID_SIZE + c;
                if (r == row && c == col) {
                    System.out.print(" A ");
                } else if (idx == GOAL_STATE) {
                    System.out.print(" G ");
                } else if (HOLES.contains(idx)) {
                    System.out.print(" H ");
                } else if (idx == 0) {
                    System.out.print(" S ");
                } else {
                    System.out.print(" - ");
                }
            }
            System.out.println();
        }
        System.out.println();
        switch (action) {
            case 0 -> System.out.println("Action: UP");
            case 1 -> System.out.println("Action: RIGHT");
            case 2 -> System.out.println("Action: DOWN");
            case 3 -> System.out.println("Action: LEFT");
            default -> System.out.println("Action: UNKNOWN");
        }
    }


    /**
     * {@inheritDoc}
     *
     * @return {@code 4}
     */
    @Override
    public int getGridRows() {
        return GRID_SIZE;
    }

    /**
     * {@inheritDoc}
     *
     * @return {@code 4}
     */
    @Override
    public int getGridCols() {
        return GRID_SIZE;
    }

    /**
     * Returns markers for the start ({@code "S"}), goal ({@code "G"}), and hole ({@code "H"}) tiles.
     *
     * @return a map from special state indices to their single-character labels
     */
    @Override
    public Map<Integer, String> getSpecialStates() {
        final Map<Integer, String> special = new HashMap<>();
        special.put(0, "S");
        special.put(GOAL_STATE, "G");
        HOLES.forEach(h -> special.put(h, "H"));
        return special;
    }
}
