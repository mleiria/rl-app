package pt.rl.mdp.env.marl;

import pt.rl.mdp.vo.MultiAgentStepResult;

/**
 * Contract for discrete multi-agent reinforcement learning environments where agents act
 * simultaneously at each time step.
 *
 * @see MultiAgentStepResult
 * @see pt.rl.mdp.env.PrisionersDilemmaEnvironment
 */
public interface MultiAgentEnvironment {

    /**
     * Returns the number of discrete states observable by each agent.
     *
     * @return the state space size per agent
     */
    int getNumStates();

    /**
     * Returns the number of discrete actions available to each agent.
     *
     * @return the action space size per agent
     */
    int getNumActions();

    /**
     * Resets the environment to its initial configuration for a new episode.
     */
    void reset();

    /**
     * Executes one simultaneous joint step for all agents in the environment.
     *
     * @param action an array containing the chosen action index for each agent
     * @return a {@link MultiAgentStepResult} containing the resulting next state(s), per-agent
     *         rewards, and episode termination flag
     */
    MultiAgentStepResult step(int[] action);
}
