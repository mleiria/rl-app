package pt.rl.mdp.vo;

/**
 * Enumeration of supported tabular MDP reinforcement learning algorithm types.
 *
 * @see pt.rl.mdp.agent.QLearningAgent
 * @see pt.rl.mdp.agent.SARSAAgent
 * @see pt.rl.mdp.agent.BoltzmannAgent
 */
public enum AgentType {
    /** Off-policy Q-learning with &epsilon;-greedy action selection. */
    Q_LEARNING,
    /** On-policy SARSA (State-Action-Reward-State-Action) with &epsilon;-greedy action selection. */
    SARSA,
    /** Off-policy Q-learning with Boltzmann (Softmax) probabilistic exploration. */
    BOLTZMANN;

    /**
     * Reports whether the specified agent type uses an on-policy temporal-difference update loop.
     *
     * @param agentType the agent algorithm type to classify
     * @return {@code true} if {@code agentType} is {@link #SARSA}; {@code false} otherwise
     */
    public static boolean isOnPolicy(AgentType agentType) {
        return agentType == SARSA;
    }
}
