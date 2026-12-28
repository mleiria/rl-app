package pt.rl.mdp.env;

import pt.rl.mdp.vo.StepResult;

import java.util.HashMap;
import java.util.Map;
import java.util.Random;

/**
 * 10&times;10 Taxi-v3–inspired {@link Environment} (without internal barriers) for tabular
 * reinforcement learning.
 *
 * <p>A taxi navigates a 10&times;10 grid to pick up a passenger from one of four designated landmarks
 * and drop them off at another:</p>
 * <ul>
 *     <li>{@code 0} — Red ({@code R}) at {@code (0, 0)}</li>
 *     <li>{@code 1} — Green ({@code G}) at {@code (0, 9)}</li>
 *     <li>{@code 2} — Yellow ({@code Y}) at {@code (9, 0)}</li>
 *     <li>{@code 3} — Blue ({@code B}) at {@code (9, 8)}</li>
 * </ul>
 *
 * <p><b>State Space ({@code 2000} states):</b> Encodes
 * {@code (taxiRow, taxiCol, passengerLocationIdx, destinationIdx)} where {@code passengerLocationIdx}
 * is {@code 0..3} for landmarks or {@code 4} when the passenger is inside the taxi:</p>
 * <pre>{@code
 * state = destinationIdx + 4 * passengerLocationIdx + 20 * taxiCol + 200 * taxiRow
 * }</pre>
 *
 * <p><b>Actions ({@code 6}):</b> {@code 0} = South, {@code 1} = North, {@code 2} = East,
 * {@code 3} = West, {@code 4} = Pickup, {@code 5} = Dropoff.</p>
 *
 * <p><b>Rewards:</b> {@code -1.0} per step (including valid pickup), {@code -10.0} for an illegal
 * pickup or dropoff, and {@code +20.0} (with {@code done = true}) for a valid dropoff at the
 * passenger's destination.</p>
 *
 * @see Environment
 * @see pt.runner.RunnerTaxiDriver
 */
public class TaxiEnvironment implements Environment {

    private static final int GRID_ROWS = 10; // Number of rows in the grid
    private static final int GRID_COLS = 10; // Number of columns in the grid

    // Coordinates for the 4 special locations R, G, Y, B
    private static final int[][] LOCATIONS = {
            {0, 0},                         // 0: Red location
            {0, GRID_COLS - 1},             // 1: Green location
            {GRID_ROWS - 1, 0},             // 2: Yellow location
            {GRID_ROWS - 1, GRID_COLS - 2}  // 3: Blue location
    };

    private static final int NUM_DESTINATIONS = LOCATIONS.length; // 4 possible destinations
    private static final int PASSENGER_IN_TAXI = LOCATIONS.length; // 4 means "in taxi"
    private static final int NUM_PASSENGER_LOCATIONS = LOCATIONS.length + 1; // 4 landmarks + in taxi = 5
    private static final int NUM_STATES =
            GRID_ROWS * GRID_COLS * NUM_PASSENGER_LOCATIONS * NUM_DESTINATIONS; // 10 * 10 * 5 * 4 = 2000
    private static final int NUM_ACTIONS = 6; // Number of actions (south, north, east, west, pickup, dropoff)

    // Internal state variables
    private int taxiRow; // Taxi's current row
    private int taxiCol; // Taxi's current column
    private int passengerLocationIdx; // Location of the passenger (0-3 for R, G, Y, B); 4 for "in taxi"
    private int destinationIdx;

    private final Random random = new Random();

    /**
     * Constructs a new {@code TaxiEnvironment} and randomizes its initial episode state via {@link #reset()}.
     */
    public TaxiEnvironment() {
        reset();
    }

    /**
     * {@inheritDoc}
     *
     * @return {@code 2000} ({@code 10 * 10 * 5 * 4})
     */
    @Override
    public int getNumStates() {
        return NUM_STATES;
    }

    /**
     * {@inheritDoc}
     *
     * @return {@code 6} ({@code 0: South, 1: North, 2: East, 3: West, 4: Pickup, 5: Dropoff})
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
     * Resets the environment to a random initial episode state, choosing a uniform random taxi
     * cell and distinct random passenger and destination landmarks from {@code {R, G, Y, B}}.
     *
     * @return the encoded initial state index in {@code [0, 1999]}
     */
    @Override
    public int reset() {
        this.taxiRow = random.nextInt(GRID_ROWS);
        this.taxiCol = random.nextInt(GRID_COLS);

        this.passengerLocationIdx = random.nextInt(LOCATIONS.length); // Randomly choose a passenger location
        // Ensure destination is different from passenger location
        do {
            this.destinationIdx = random.nextInt(LOCATIONS.length);
        } while (this.destinationIdx == this.passengerLocationIdx);

        return encodeState();
    }

    /**
     * Encodes a {@code (taxiRow, taxiCol, passengerLocationIdx, destinationIdx)} tuple into a
     * unique integer state index in {@code [0, 1999]}.
     *
     * @param taxiRow              the taxi's row coordinate in {@code [0, 9]}
     * @param taxiCol              the taxi's column coordinate in {@code [0, 9]}
     * @param passengerLocationIdx the passenger location index ({@code 0..3} for landmarks, {@code 4} for in taxi)
     * @param destinationIdx       the destination landmark index ({@code 0..3})
     * @return the encoded integer state in {@code [0, 1999]}
     */
    public static int encodeState(int taxiRow, int taxiCol, int passengerLocationIdx, int destinationIdx) {
        int state = destinationIdx;
        state += passengerLocationIdx * NUM_DESTINATIONS;
        state += taxiCol * NUM_DESTINATIONS * NUM_PASSENGER_LOCATIONS;
        state += taxiRow * NUM_DESTINATIONS * NUM_PASSENGER_LOCATIONS * GRID_COLS;
        return state;
    }

    /**
     * Encodes the current {@code (taxiRow, taxiCol, passengerLocationIdx, destinationIdx)} tuple
     * into a unique integer state index in {@code [0, 1999]}.
     *
     * @return the encoded integer state
     */
    private int encodeState() {
        return encodeState(this.taxiRow, this.taxiCol, this.passengerLocationIdx, this.destinationIdx);
    }

    /**
     * Manually sets the environment to a specific deterministic configuration for benchmarking,
     * testing, or debugging.
     *
     * @param taxiRow the taxi's row coordinate in {@code [0, 9]}
     * @param taxiCol the taxi's column coordinate in {@code [0, 9]}
     * @param passIdx the passenger location index ({@code 0..3} for {@code R, G, Y, B}, or {@code 4} for in taxi)
     * @param destIdx the destination landmark index ({@code 0..3} for {@code R, G, Y, B})
     * @return the encoded state index corresponding to the configured tuple
     * @throws IllegalArgumentException if any coordinate or index is out of valid bounds
     */
    public int setState(int taxiRow, int taxiCol, int passIdx, int destIdx) {
        if (taxiRow < 0 || taxiRow >= GRID_ROWS) {
            throw new IllegalArgumentException("taxiRow out of bounds [0, " + (GRID_ROWS - 1) + "]: " + taxiRow);
        }
        if (taxiCol < 0 || taxiCol >= GRID_COLS) {
            throw new IllegalArgumentException("taxiCol out of bounds [0, " + (GRID_COLS - 1) + "]: " + taxiCol);
        }
        if (passIdx < 0 || passIdx >= NUM_PASSENGER_LOCATIONS) {
            throw new IllegalArgumentException("passIdx out of bounds [0, " + (NUM_PASSENGER_LOCATIONS - 1) + "]: " + passIdx);
        }
        if (destIdx < 0 || destIdx >= NUM_DESTINATIONS) {
            throw new IllegalArgumentException("destIdx out of bounds [0, " + (NUM_DESTINATIONS - 1) + "]: " + destIdx);
        }
        this.taxiRow = taxiRow;
        this.taxiCol = taxiCol;
        this.passengerLocationIdx = passIdx;
        this.destinationIdx = destIdx;
        return encodeState();
    }

    /**
     * Executes a single taxi action, updating position or passenger state and computing reward.
     *
     * @param action the action index ({@code 0}: South, {@code 1}: North, {@code 2}: East,
     *               {@code 3}: West, {@code 4}: Pickup, {@code 5}: Dropoff)
     * @return a {@link StepResult} containing the encoded next state, immediate reward
     *         ({@code -1.0} default, {@code -10.0} illegal pickup/dropoff, {@code +20.0} successful
     *         dropoff), and {@code done = true} only upon a successful dropoff
     */
    @Override
    public StepResult step(final int action) {
        double reward = -1.0; // Default reward for each step
        boolean done = false;

        switch (action) {
            case 0: // South (Down)
                this.taxiRow = Math.min(this.taxiRow + 1, GRID_ROWS - 1);
                break;
            case 1: // North (Up)
                this.taxiRow = Math.max(this.taxiRow - 1, 0);
                break;
            case 2: // East (Right)
                this.taxiCol = Math.min(this.taxiCol + 1, GRID_COLS - 1);
                break;
            case 3: // West (Left)
                this.taxiCol = Math.max(this.taxiCol - 1, 0);
                break;
            case 4: // Pickup
                // Check for illegal pickup
                if (this.passengerLocationIdx == PASSENGER_IN_TAXI || // passenger already in taxi
                        this.taxiRow != LOCATIONS[this.passengerLocationIdx][0] || // taxi not at passenger location
                        this.taxiCol != LOCATIONS[this.passengerLocationIdx][1]) {
                    reward = -10.0; // Illegal action
                } else {
                    // Successful pickup
                    this.passengerLocationIdx = PASSENGER_IN_TAXI; // 4 means "in taxi"
                }
                break;
            case 5: // Dropoff
                // Check for illegal dropoff
                if (this.passengerLocationIdx != PASSENGER_IN_TAXI || // passenger not in taxi
                        this.taxiRow != LOCATIONS[this.destinationIdx][0] || // taxi not at destination
                        this.taxiCol != LOCATIONS[this.destinationIdx][1]) {
                    reward = -10.0;
                } else {
                    // Successful dropoff
                    reward = 20.0; // Reward for successful dropoff
                    done = true; // Episode ends after dropoff
                }
                break;
            default:
                throw new IllegalArgumentException("Invalid action: " + action);
        }
        // Encode the new state after taking the action
        int nextState = encodeState();

        return new StepResult(nextState, reward, done);
    }

    /**
     * Returns markers for the four landmark cells {@code R}, {@code G}, {@code Y}, and {@code B}.
     *
     * @return a map from 1D row-major grid indices to landmark labels
     */
    @Override
    public Map<Integer, String> getSpecialStates() {
        final Map<Integer, String> special = new HashMap<>();
        special.put(encodeLocation(0), "R"); // Red location
        special.put(encodeLocation(1), "G"); // Green location
        special.put(encodeLocation(2), "Y"); // Yellow location
        special.put(encodeLocation(3), "B"); // Blue location
        return special;
    }

    /**
     * Converts a landmark index ({@code 0..3}) into its 1D row-major grid cell index.
     *
     * @param locIdx the landmark index ({@code 0}: R, {@code 1}: G, {@code 2}: Y, {@code 3}: B)
     * @return the 1D grid index {@code row * 10 + col}
     */
    private Integer encodeLocation(int locIdx) {
        return LOCATIONS[locIdx][0] * GRID_COLS + LOCATIONS[locIdx][1];

    }

    /**
     * Returns the taxi's current row coordinate.
     *
     * @return row index in {@code [0, 9]}
     */
    public int getTaxiRow() {
        return taxiRow;
    }

    /**
     * Returns the taxi's current column coordinate.
     *
     * @return column index in {@code [0, 9]}
     */
    public int getTaxiCol() {
        return taxiCol;
    }

    /**
     * Returns the current episode's destination landmark index.
     *
     * @return destination index ({@code 0}: R, {@code 1}: G, {@code 2}: Y, {@code 3}: B)
     */
    public int getDestinationIdx() {
        return destinationIdx;
    }

    /**
     * Returns the passenger's current location index.
     *
     * @return {@code 0..3} for landmarks {@code R, G, Y, B}, or {@code 4} when inside the taxi
     */
    public int getPassengerLocationIdx() {
        return passengerLocationIdx;
    }
}
