package pt.rl.mdp.agent;

import pt.rl.mdp.vo.AgentType;

/**
 * Off-policy tabular Q-learning agent using &epsilon;-greedy action selection.
 *
 * <p>Uses default hyperparameters {@code alpha = 0.5}, {@code gamma = 0.99}, and initial
 * {@code epsilon = 0.1}, and bootstraps its temporal-difference target from the greedy maximum
 * Q-value in the next state regardless of the action actually taken next.</p>
 *
 * @see BaseAgent
 * @see SARSAAgent
 * @see BoltzmannAgent
 */
public class QLearningAgent extends BaseAgent {

    /**
     * Constructs a Q-learning agent with default hyperparameters
     * ({@code alpha = 0.5}, {@code gamma = 0.99}, {@code epsilon = 0.1}) and zero-initialized Q-values.
     *
     * @param numStates  the number of discrete states in the environment
     * @param numActions the number of discrete actions available in each state
     */
    public QLearningAgent(int numStates, int numActions){
        super(AgentType.Q_LEARNING, numStates, numActions, 0.5, 0.99, 0.1);
    }

    /**
     * Constructs a Q-learning agent with default hyperparameters
     * ({@code alpha = 0.5}, {@code gamma = 0.99}, {@code epsilon = 0.1}) and all Q-table entries
     * set to {@code optimisticInitialValue}.
     *
     * <p>Setting {@code optimisticInitialValue} above the true expected return encourages
     * systematic exploration in bottleneck environments such as
     * {@link pt.rl.mdp.env.FourRoomsEnvironment}.</p>
     *
     * @param numStates              the number of discrete states in the environment
     * @param numActions             the number of discrete actions available in each state
     * @param optimisticInitialValue the initial Q-value filled into every {@code (state, action)} cell
     */
    public QLearningAgent(int numStates, int numActions, double optimisticInitialValue) {
        super(AgentType.Q_LEARNING, numStates, numActions, 0.5, 0.99, 0.1, optimisticInitialValue);
    }

    /**
     * Updates the Q-value for {@code (state, action)} using the off-policy Q-learning rule
     * ({@link BaseAgent#updateQLearning(int, int, double, int, int)}).
     *
     * @param state      the current state
     * @param action     the action taken
     * @param reward     the immediate reward received
     * @param nextState  the next state after taking {@code action}
     * @param nextAction the action chosen in {@code nextState} (ignored by Q-learning)
     */
    @Override
    public void update(int state, int action, double reward, int nextState, int nextAction) {
        updateQLearning(state, action, reward, nextState, nextAction);
    }
}
