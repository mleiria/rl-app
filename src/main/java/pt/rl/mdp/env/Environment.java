package pt.rl.mdp.env;

import pt.rl.mdp.vo.StepResult;

import java.util.Map;

/**
 * Contract for single-agent discrete Markov Decision Process (MDP) environments.
 *
 * <p>Defines the episodic interaction lifecycle ({@link #reset()} and {@link #step(int)}),
 * state/action space dimensions, and 2D grid metadata used by console and WebSocket visualizers.</p>
 *
 * @see StepResult
 * @see FrozenLakeEnvironment
 * @see CliffWalkingEnvironment
 * @see TaxiEnvironment
 * @see MouseEnvironment
 */
public interface Environment {

    /**
     * Returns the total number of discrete states in the environment.
     *
     * @return the state space size (valid state indices are {@code 0} through {@code getNumStates() - 1})
     */
    int getNumStates();

    /**
     * Returns the total number of discrete actions available to an agent.
     *
     * @return the action space size (valid action indices are {@code 0} through {@code getNumActions() - 1})
     */
    int getNumActions();

    /**
     * Resets the environment to an initial state to begin a new episode.
     *
     * @return the zero-based index of the initial state
     */
    int reset();

    /**
     * Advances the environment by one time step using the specified action.
     *
     * @param action the zero-based action index chosen by the agent
     * @return a {@link StepResult} containing the resulting next state, immediate reward, and terminal flag
     */
    StepResult step(int action);

    // Provides details for visualization or debugging

    /**
     * Returns the number of rows in the environment's 2D spatial grid representation.
     *
     * @return the grid height in rows
     */
    int getGridRows();

    /**
     * Returns the number of columns in the environment's 2D spatial grid representation.
     *
     * @return the grid width in columns
     */
    int getGridCols();

    /**
     * Returns symbolic labels for noteworthy grid cells (such as start, goal, hazards, or landmarks)
     * for console rendering and debugging.
     *
     * @return a map from 1D row-major grid indices ({@code row * getGridCols() + col}) to short
     *         display symbols (e.g., {@code "S"}, {@code "G"}, {@code "H"}, {@code "C"})
     */
    Map<Integer, String> getSpecialStates();


}
