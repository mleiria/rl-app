package pt.rl.mdp.env;

import pt.rl.mdp.vo.StepResult;

import java.util.HashMap;
import java.util.Map;
import java.util.Random;

/**
 * 10&times;10 single-agent Mouse Maze {@link Environment} with sequential sub-goals (food and water).
 *
 * <p>The mouse starts at the top-left corner ({@code 0}) and must locate both food ({@code F}) and
 * water ({@code W}) before reaching the exit ({@code E}) at the bottom-right corner ({@code 99}).
 * Food and water tiles are randomly placed on distinct interior cells at the start of every episode.</p>
 *
 * <p><b>State Space ({@code 400} states):</b> Encodes {@code (position, hasEaten, hasDrunk)} as:</p>
 * <pre>{@code
 * state = (row * 10 + col) + 100 * (hasEaten ? 1 : 0) + 200 * (hasDrunk ? 1 : 0)
 * }</pre>
 *
 * <p><b>Actions:</b> {@code 0} = North, {@code 1} = South, {@code 2} = East, {@code 3} = West.</p>
 *
 * <p><b>Reward Structure:</b></p>
 * <ul>
 *     <li>{@code -1.0} base step penalty on every move</li>
 *     <li>{@code +20.0} bonus upon reaching the food tile for the first time in the episode</li>
 *     <li>{@code +20.0} bonus upon reaching the water tile for the first time in the episode</li>
 *     <li>{@code +50.0} bonus upon reaching the exit after having both eaten and drunk, or
 *         {@code -50.0} penalty if arriving unprepared; reaching the exit always ends the episode</li>
 * </ul>
 *
 * @see Environment
 * @see pt.rl.mdp.env.marl.MultiMouseEnvironment
 * @see pt.runner.MouseRunner
 */
public class MouseEnvironment implements Environment{

    // --- Grid and Action Constants ---
    private static final int GRID_ROWS = 10;
    private static final int GRID_COLS = 10;
    private static final int NUM_ACTIONS = 4; // 0:N, 1:S, 2:E, 3:W

    // --- State Space Calculation ---
    // State is a combination of: agent_pos (100) * has_eaten (2) * has_drunk (2)
    private static final int NUM_STATES = GRID_ROWS * GRID_COLS * 2 * 2;

    // --- Special Locations ---
    private final int startState1D = 0; // Top-left corner
    private final int exitState1D = (GRID_ROWS * GRID_COLS) - 1; // Bottom-right corner
    private int foodState1D;
    private int waterState1D;

    // --- Internal State Variables ---
    private int agentRow;
    private int agentCol;
    private boolean hasEaten;
    private boolean hasDrunk;

    private final Random random = new Random();

    /**
     * Constructs a new {@code MouseEnvironment} and immediately initializes an episode via {@link #reset()}.
     */
    public MouseEnvironment() {
        reset();
    }

    /**
     * {@inheritDoc}
     *
     * @return {@code 400} ({@code 10 * 10 * 2 * 2})
     */
    @Override
    public int getNumStates() {
        return NUM_STATES;
    }

    /**
     * {@inheritDoc}
     *
     * @return {@code 4} ({@code 0: North, 1: South, 2: East, 3: West})
     */
    @Override
    public int getNumActions() {
        return NUM_ACTIONS;
    }

    /**
     * {@inheritDoc}
     *
     * @return {@code 10}
     */
    @Override
    public int getGridRows() {
        return GRID_ROWS;
    }

    /**
     * {@inheritDoc}
     *
     * @return {@code 10}
     */
    @Override
    public int getGridCols() {
        return GRID_COLS;
    }

    /**
     * Resets the environment for a new episode by returning the mouse to {@code (0, 0)}, clearing
     * its {@code hasEaten} and {@code hasDrunk} flags, and placing food and water on two distinct
     * random cells other than the start ({@code 0}) and exit ({@code 99}).
     *
     * @return the encoded initial state ({@code 0})
     */
    @Override
    public int reset() {
        // Reset agent position and status
        this.agentRow = 0;
        this.agentCol = 0;
        this.hasEaten = false;
        this.hasDrunk = false;
        //this.foodState1D = 13; // Fixed position for food
        //this.waterState1D = 76; // Fixed position for water

        // Choose new random locations for food and water
        // Ensure they are not on the start or exit squares

        do {
            this.foodState1D = random.nextInt(GRID_ROWS * GRID_COLS);
        } while (this.foodState1D == startState1D || this.foodState1D == exitState1D);

        do {
            this.waterState1D = random.nextInt(GRID_ROWS * GRID_COLS);
        } while (this.waterState1D == startState1D || this.waterState1D == exitState1D || this.waterState1D == this.foodState1D);

        return encodeState();
    }

    /**
     * Encodes the current tuple {@code (agentRow, agentCol, hasEaten, hasDrunk)} into a unique
     * state index in {@code [0, 399]}.
     *
     * @return the encoded integer state
     */
    private int encodeState() {
        // The formula for encoding is like a multi-digit number system.
        // agent_pos is the least significant "digit", then hasEaten, then hasDrunk.
        int agentPos1D = this.agentRow * GRID_COLS + this.agentCol;
        int eatenBit = this.hasEaten ? 1 : 0;
        int drunkBit = this.hasDrunk ? 1 : 0;

        // Formula: pos + (100 * eaten_status) + (100 * 2 * drunk_status)
        int state = agentPos1D;
        state += (GRID_ROWS * GRID_COLS) * eatenBit;      // Offset by 100 if eaten
        state += (GRID_ROWS * GRID_COLS * 2) * drunkBit;  // Offset by 200 if drunk
        return state;
    }

    /**
     * Executes one movement step in the maze, updating resource collection flags and checking
     * for episode termination at the exit tile.
     *
     * @param action the movement direction ({@code 0}: North, {@code 1}: South, {@code 2}: East, {@code 3}: West)
     * @return a {@link StepResult} containing the encoded next state, cumulative step reward,
     *         and {@code done = true} if the exit tile ({@code 99}) was reached
     */
    @Override
    public StepResult step(int action) {
        // Move the agent
        switch (action) {
            case 0: // North
                this.agentRow = Math.max(0, this.agentRow - 1);
                break;
            case 1: // South
                this.agentRow = Math.min(GRID_ROWS - 1, this.agentRow + 1);
                break;
            case 2: // East
                this.agentCol = Math.min(GRID_COLS - 1, this.agentCol + 1);
                break;
            case 3: // West
                this.agentCol = Math.max(0, this.agentCol - 1);
                break;
        }

        int currentPos1D = this.agentRow * GRID_COLS + this.agentCol;
        double reward = -1.0; // Small penalty for each step to encourage efficiency
        boolean done = false;

        // --- Check for rewards and state changes ---

        // 1. Check if agent is at the Food location
        if (currentPos1D == this.foodState1D && !this.hasEaten) {
            this.hasEaten = true;
            reward += 20.0; // Intermediate reward for finding food
        }

        // 2. Check if agent is at the Water location
        if (currentPos1D == this.waterState1D && !this.hasDrunk) {
            this.hasDrunk = true;
            reward += 20.0; // Intermediate reward for finding water
        }

        // 3. Check if agent is at the Exit
        if (currentPos1D == this.exitState1D) {
            if (this.hasEaten && this.hasDrunk) {
                reward += 50.0; // BIG reward for succeeding correctly
            } else {
                reward -= 50.0; // BIG penalty for reaching the exit unprepared
            }
            done = true; // Episode ends when the exit is reached, regardless of outcome
        }

        int nextState = encodeState();
        return new StepResult(nextState, reward, done);
    }

    // --- Helper methods for visualization or debugging ---

    /**
     * Returns markers for the start ({@code "S"}), exit ({@code "E"}), food ({@code "F"}), and
     * water ({@code "W"}) tiles for the current episode.
     *
     * @return a map from 1D row-major tile indices to their single-character labels
     */
    @Override
    public Map<Integer, String> getSpecialStates() {
        final Map<Integer, String> special = new HashMap<>();
        special.put(startState1D, "S");
        special.put(exitState1D, "E");
        special.put(foodState1D, "F");
        special.put(waterState1D, "W");
        return special;
    }

    /**
     * Returns the mouse's current row index on the 10&times;10 grid.
     *
     * @return row index in {@code [0, 9]}
     */
    public int getAgentRow() {
        return agentRow;
    }

    /**
     * Returns the mouse's current column index on the 10&times;10 grid.
     *
     * @return column index in {@code [0, 9]}
     */
    public int getAgentCol() {
        return agentCol;
    }

    /**
     * Reports whether the mouse has collected food during the current episode.
     *
     * @return {@code true} if food has been collected; {@code false} otherwise
     */
    public boolean hasEaten() {
        return hasEaten;
    }

    /**
     * Reports whether the mouse has collected water during the current episode.
     *
     * @return {@code true} if water has been collected; {@code false} otherwise
     */
    public boolean hasDrunk() {
        return hasDrunk;
    }

    /**
     * Returns the 1D row-major grid index of the food tile for the current episode.
     *
     * @return food cell index in {@code [1, 98]}
     */
    public int getFoodState1D() {
        return foodState1D;
    }

    /**
     * Returns the 1D row-major grid index of the water tile for the current episode.
     *
     * @return water cell index in {@code [1, 98]}
     */
    public int getWaterState1D() {
        return waterState1D;
    }
}
