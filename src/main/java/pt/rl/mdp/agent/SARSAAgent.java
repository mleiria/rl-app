package pt.rl.mdp.agent;

import pt.rl.mdp.vo.AgentType;

/**
 * On-policy tabular SARSA (State-Action-Reward-State-Action) agent using &epsilon;-greedy
 * action selection.
 *
 * <p>Uses default hyperparameters {@code alpha = 0.5}, {@code gamma = 0.99}, and initial
 * {@code epsilon = 0.1}. Because updates bootstrap from the Q-value of the action actually
 * selected by the exploration policy in {@code nextState}, SARSA accounts for exploration risk
 * (for example, learning safer paths away from cliffs in {@link pt.rl.mdp.env.CliffWalkingEnvironment}).</p>
 *
 * @see BaseAgent
 * @see QLearningAgent
 * @see BoltzmannAgent
 */
public class SARSAAgent extends  BaseAgent {

    /**
     * Constructs a SARSA agent with default hyperparameters
     * ({@code alpha = 0.5}, {@code gamma = 0.99}, {@code epsilon = 0.1}).
     *
     * @param numStates  the number of discrete states in the environment
     * @param numActions the number of discrete actions available in each state
     */
    public SARSAAgent(final int numStates, final int numActions) {
        super(AgentType.SARSA, numStates, numActions, 0.5, 0.99, 0.1);
    }

    /**
     * Updates the Q-value for {@code (state, action)} using the on-policy SARSA update rule
     * ({@link BaseAgent#updateSARSA(int, int, double, int, int)}).
     *
     * @param state      the current state
     * @param action     the action taken
     * @param reward     the immediate reward received
     * @param nextState  the next state after taking {@code action}
     * @param nextAction the action actually chosen in {@code nextState} under the current policy
     */
    @Override
    public void update(int state, int action, double reward, int nextState, int nextAction) {
        updateSARSA(state, action, reward, nextState, nextAction);
    }


}
