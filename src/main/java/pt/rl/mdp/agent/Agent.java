package pt.rl.mdp.agent;

/**
 * Contract for tabular reinforcement learning agents operating in discrete Markov Decision Processes (MDPs).
 *
 * <p>Agents maintain an action-value function (Q-table) mapping discrete {@code (state, action)} pairs
 * to estimated expected returns, select actions according to an exploration policy, and update their
 * value estimates from observed transitions {@code (s, a, r, s', a')}.</p>
 *
 * @see BaseAgent
 * @see QLearningAgent
 * @see SARSAAgent
 * @see BoltzmannAgent
 */
public interface Agent {

    /**
     * Selects an action for the given environment state according to the agent's policy.
     *
     * @param state the zero-based index of the current environment state
     * @return the zero-based index of the chosen action
     */
    int chooseAction(int state);

    /**
     * Updates the agent's action-value estimates from an observed state transition.
     *
     * <p>On-policy algorithms (such as SARSA) use {@code nextAction} in the temporal-difference
     * target, whereas off-policy algorithms (such as Q-learning) maximize over all actions in
     * {@code nextState} and ignore {@code nextAction}.</p>
     *
     * @param state      the state prior to taking {@code action}
     * @param action     the action executed in {@code state}
     * @param reward     the immediate scalar reward returned by the environment
     * @param nextState  the resulting state after executing {@code action}
     * @param nextAction the action selected in {@code nextState} (used by on-policy updates)
     */
    void update(int state, int action, double reward, int nextState, int nextAction);

    /**
     * Returns the agent's Q-table storing estimated action values.
     *
     * @return a 2D array indexed as {@code qTable[state][action]}
     */
    double[][] getQTable();

    /**
     * Returns the identifier name of this agent (typically matching an {@link pt.rl.mdp.vo.AgentType} constant).
     *
     * @return the agent's name
     */
    String getName();

    /**
     * Decays the agent's exploration rate (&epsilon;) by one step, typically invoked once per episode.
     */
    void reduceEpsilon();
}
