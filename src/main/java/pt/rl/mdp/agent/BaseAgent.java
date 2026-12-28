package pt.rl.mdp.agent;

import pt.rl.mdp.vo.AgentType;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * Abstract base class implementing shared tabular reinforcement learning mechanics for {@link Agent}
 * subclasses.
 *
 * <p>Provides Q-table storage, &epsilon;-greedy action selection with random tie-breaking,
 * multiplicative &epsilon; decay (floor {@code 0.01}, decay factor {@code 0.995}), and reusable
 * temporal-difference update helpers for both on-policy SARSA and off-policy Q-learning.</p>
 *
 * @see QLearningAgent
 * @see SARSAAgent
 * @see BoltzmannAgent
 */
abstract class BaseAgent implements Agent {
    /** Algorithm type identifier used to report the agent's name. */
    protected final AgentType name;
    /** Tabular action-value function indexed as {@code qTable[state][action]}. */
    protected final double[][] qTable;
    /** Total number of discrete actions available in each state. */
    protected final int numActions;
    /** Learning rate ({@code α}) controlling the step size of TD updates. */
    protected final double alpha; // Learning rate
    /** Discount factor ({@code γ}) weighting future rewards relative to immediate rewards. */
    protected final double gamma; // Discount factor
    /** Current exploration probability ({@code ε}) for &epsilon;-greedy action selection. */
    protected double epsilon; // Exploration rate
    /** Minimum lower bound for {@code epsilon} during decay. */
    protected final double epsilonMin = 0.01;
    /** Multiplicative decay factor applied to {@code epsilon} on each call to {@link #reduceEpsilon()}. */
    protected final double epsilonDecay = 0.995;
    /** Random number generator used for exploration and tie-breaking. */
    protected final Random random = new Random();

    /**
     * Constructs a {@code BaseAgent} with a zero-initialized Q-table and the given hyperparameters.
     *
     * @param name       the {@link AgentType} identifying this agent's algorithm
     * @param numStates  the number of discrete states in the environment
     * @param numActions the number of discrete actions available in each state
     * @param alpha      the learning rate ({@code α}), typically in {@code (0, 1]}
     * @param gamma      the discount factor ({@code γ}), typically in {@code [0, 1]}
     * @param epsilon    the initial exploration rate ({@code ε}) in {@code [0, 1]}
     */
    public BaseAgent(AgentType name, int numStates, int numActions, double alpha, double gamma, double epsilon) {
        this(name, numStates, numActions, alpha, gamma, epsilon, 0.0);
    }

    /**
     * Constructs a {@code BaseAgent} with all Q-table entries initialized to
     * {@code initialQValue} (enabling optimistic initialization when set above expected returns).
     *
     * @param name          the {@link AgentType} identifying this agent's algorithm
     * @param numStates     the number of discrete states in the environment
     * @param numActions    the number of discrete actions available in each state
     * @param alpha         the learning rate ({@code α}), typically in {@code (0, 1]}
     * @param gamma         the discount factor ({@code γ}), typically in {@code [0, 1]}
     * @param epsilon       the initial exploration rate ({@code ε}) in {@code [0, 1]}
     * @param initialQValue the initial value assigned to every {@code (state, action)} entry in the Q-table
     */
    public BaseAgent(AgentType name, int numStates, int numActions, double alpha, double gamma,
                     double epsilon, double initialQValue) {
        this.name = name;
        this.numActions = numActions;
        this.alpha = alpha;
        this.gamma = gamma;
        this.epsilon = epsilon;
        this.qTable = new double[numStates][numActions];
        if (initialQValue != 0.0) {
            for (double[] row : this.qTable) {
                Arrays.fill(row, initialQValue);
            }
        }
    }

    /**
     * Returns the enum name of this agent's {@link AgentType}.
     *
     * @return the agent type name (e.g., {@code "Q_LEARNING"}, {@code "SARSA"}, or {@code "BOLTZMANN"})
     */
    @Override
    public String getName() {
        return name.name();
    }

    /**
     * Returns a direct reference to the internal Q-table.
     *
     * @return the 2D Q-table array indexed as {@code qTable[state][action]}
     */
    @Override
    public double[][] getQTable() {
        return qTable;
    }

    /**
     * Selects an action for the given state using an &epsilon;-greedy policy.
     *
     * <p>With probability {@code epsilon}, a uniformly random action is chosen to explore;
     * otherwise, {@code findBestAction(int)} exploits the highest-valued action in the Q-table.</p>
     *
     * @param state the current state index
     * @return the chosen action index in {@code [0, numActions - 1]}
     */
    @Override
    public int chooseAction(int state) {
        if (random.nextDouble() < epsilon) {
            // Explore: choose a random action
            return random.nextInt(numActions);
        } else {
            // Exploit: choose the action with the highest Q-value for the current state
            return findBestAction(state);
        }
    }

    /**
     * Finds the greedy action with the highest Q-value for the given state, breaking ties
     * uniformly at random among all actions sharing the maximum Q-value.
     *
     * @param state the state index to evaluate
     * @return an action index achieving the maximum Q-value for {@code state}
     */
    protected int findBestAction(int state) {
        double maxQ = Double.NEGATIVE_INFINITY;
        final List<Integer> ties = new ArrayList<>();
        for (int action = 0; action < numActions; action++) {
            if (qTable[state][action] > maxQ) {
                maxQ = qTable[state][action];
                ties.clear();
                ties.add(action);
            } else if (qTable[state][action] == maxQ) {
                // If we find a tie, we add the action to the list of ties
                ties.add(action);
            }
        }
        // If there are ties, randomly select one of them
        return ties.get(random.nextInt(ties.size()));
    }

    /**
     * Updates the Q-value for {@code (state, action)} using the on-policy SARSA temporal-difference rule:
     * <pre>{@code
     * Q(s, a) <- Q(s, a) + alpha * (reward + gamma * Q(s', a') - Q(s, a))
     * }</pre>
     *
     * @param state      the current state ({@code s})
     * @param action     the action taken ({@code a})
     * @param reward     the immediate reward received ({@code r})
     * @param nextState  the subsequent state ({@code s'})
     * @param nextAction the action actually selected by the policy in {@code nextState} ({@code a'})
     */
    public void updateSARSA(int state, int action, double reward, int nextState, int nextAction) {
        // Uses the Q-Value of the action that was actually chosen for the next state
        final double nextQ = qTable[nextState][nextAction];

        // Update the Q-value for the current state-action pair using the SARSA formula
        // qTable[state][action] += alpha * (reward + gamma * nextQ - qTable[state][action]);
        final double tdTarget = reward + gamma * nextQ;
        final double tdError = tdTarget - qTable[state][action];
        qTable[state][action] += alpha * tdError;
    }

    /**
     * Updates the Q-value for {@code (state, action)} using the off-policy Q-learning
     * temporal-difference rule:
     * <pre>{@code
     * Q(s, a) <- Q(s, a) + alpha * (reward + gamma * max_{a'} Q(s', a') - Q(s, a))
     * }</pre>
     *
     * @param state      the current state ({@code s})
     * @param action     the action taken ({@code a})
     * @param reward     the immediate reward received ({@code r})
     * @param nextState  the subsequent state ({@code s'})
     * @param nextAction the action selected in {@code nextState} (unused by off-policy Q-learning)
     */
    protected void updateQLearning(int state, int action, double reward, int nextState, int nextAction) {
        // Find the maximum Q-value for the next state (ignores the actual next action)
        double maxNextQ = Double.NEGATIVE_INFINITY;
        for (int a = 0; a < numActions; a++) {
            if (qTable[nextState][a] > maxNextQ) {
                maxNextQ = qTable[nextState][a];
            }
        }
        // Update the Q-value for the current state-action pair using the Q-learning formula
        // qTable[state][action] += alpha * (reward + gamma * maxNextQ - qTable[state][action]);
        final double tdTarget = reward + gamma * maxNextQ;
        final double tdError = tdTarget - qTable[state][action];
        qTable[state][action] += alpha * tdError;
    }

    /**
     * Multiplies {@code epsilon} by {@code epsilonDecay} while it remains strictly above
     * {@code epsilonMin}.
     */
    @Override
    public void reduceEpsilon() {
        if (epsilon > epsilonMin) {
            epsilon *= epsilonDecay;
        }
    }
}
