package pt.rl.mdp.agent;

import pt.rl.mdp.vo.AgentType;

/**
 * Tabular Q-learning agent that uses Boltzmann (Softmax) exploration instead of &epsilon;-greedy
 * action selection.
 *
 * <p>Actions in state {@code s} are sampled from a Gibbs/Boltzmann distribution over the state's
 * Q-values, controlled by a temperature parameter {@code τ} (initially {@code 1.0}, annealed via
 * {@link #decayTemperature(int)} toward {@code 0.01}). Q-value updates follow the off-policy
 * Q-learning rule implemented in {@link BaseAgent#updateQLearning(int, int, double, int, int)}.</p>
 *
 * @see BaseAgent
 * @see QLearningAgent
 * @see SARSAAgent
 */
public class BoltzmannAgent extends BaseAgent {

    // New hyperparameter for Boltzmann
    private double temperature = 1.0; // Initial temperature (can be tuned)
    private double minTemperature = 0.01;
    private double temperatureDecayRate = 0.0005;


    /**
     * Constructs a {@code BoltzmannAgent} with the given state/action dimensions and learning
     * hyperparameters.
     *
     * <p>Note: the {@code name} parameter is accepted for signature compatibility; the agent's
     * reported type is always {@link AgentType#BOLTZMANN}. Likewise, {@code epsilon} is passed to
     * {@link BaseAgent} although {@link #chooseAction(int)} relies on softmax temperature rather
     * than &epsilon;-greedy exploration.</p>
     *
     * @param name       unused label parameter; {@link #getName()} always returns {@code "BOLTZMANN"}
     * @param numStates  the number of discrete states in the environment
     * @param numActions the number of discrete actions available in each state
     * @param alpha      the learning rate ({@code α})
     * @param gamma      the discount factor ({@code γ})
     * @param epsilon    the base exploration rate forwarded to {@link BaseAgent}
     */
    public BoltzmannAgent(String name, int numStates, int numActions, double alpha, double gamma, double epsilon) {
        super(AgentType.BOLTZMANN, numStates, numActions, alpha, gamma, epsilon);
    }

    /**
     * Updates the Q-value for {@code (state, action)} using the off-policy Q-learning update rule.
     *
     * @param state      the current state
     * @param action     the action taken
     * @param reward     the reward received
     * @param nextState  the subsequent state after taking {@code action}
     * @param nextAction the action chosen in {@code nextState} (unused by Q-learning)
     */
    @Override
    public void update(int state, int action, double reward, int nextState, int nextAction) {
        updateQLearning(state, action, reward, nextState, nextAction);
    }

    /**
     * Selects an action for the given state using numerically stabilized Boltzmann (Softmax)
     * exploration.
     *
     * <p>Computes {@code P(a | s) = exp((Q(s, a) - max_j Q(s, j)) / τ) / Z}, where subtracting
     * {@code max_j Q(s, j)} prevents overflow in {@link Math#exp(double)}, and samples an action
     * via inverse-CDF sampling.</p>
     *
     * @param state the current state index
     * @return the sampled action index in {@code [0, numActions - 1]}
     */
    @Override
    public int chooseAction(int state) {
        // 1. Get the Q-values for the current state.
        double[] qValues = qTable[state];

        // 2. Calculate the exponentiated Q-values, scaled by the temperature.
        // We add a numerical stability trick here by subtracting the max Q-value
        // to prevent large values from causing an overflow in Math.exp().
        double maxQ = Double.NEGATIVE_INFINITY;
        for (double q : qValues) {
            if (q > maxQ) {
                maxQ = q;
            }
        }

        double[] expValues = new double[numActions];
        double sumOfExpValues = 0.0;
        for (int i = 0; i < numActions; i++) {
            // Subtracting maxQ prevents overflow and doesn't change the final probabilities
            expValues[i] = Math.exp((qValues[i] - maxQ) / temperature);
            sumOfExpValues += expValues[i];
        }

        // 3. Convert the exponentiated values into a probability distribution.
        double[] probabilities = new double[numActions];
        for (int i = 0; i < numActions; i++) {
            probabilities[i] = expValues[i] / sumOfExpValues;
        }

        // 4. Sample an action from the calculated probability distribution.
        // This is done by checking where a random number falls in the cumulative distribution.
        double cumulativeProb = 0.0;
        double rand = random.nextDouble();

        for (int action = 0; action < numActions; action++) {
            cumulativeProb += probabilities[action];
            if (rand <= cumulativeProb) {
                return action;
            }
        }
        // Fallback in case of floating point errors, return the last action.
        return numActions - 1;
    }

    /**
     * Anneals the softmax temperature according to an exponential decay schedule:
     * {@code τ(episode) = minTemperature + (1.0 - minTemperature) * exp(-decayRate * episode)}.
     *
     * <p>Intended to be called once per training episode so action selection gradually shifts
     * from broad exploration toward greedy exploitation.</p>
     *
     * @param episode the zero-based (or monotonically increasing) episode index
     */
    public void decayTemperature(int episode) {
        temperature = minTemperature + (1.0 - minTemperature) * Math.exp(-temperatureDecayRate * episode);
    }
}
