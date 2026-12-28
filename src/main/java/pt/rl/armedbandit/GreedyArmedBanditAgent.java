package pt.rl.armedbandit;

import java.util.Arrays;

/**
 * Multi-armed bandit agent that follows a purely greedy action-selection policy, optionally
 * using optimistic initial values to encourage early exploration.
 *
 * <p>At every step, the agent selects the arm with the highest current sample-average estimate
 * (breaking ties in favor of the lowest arm index). Setting {@code optimisticInitialValue} above
 * the true expected rewards forces the agent to try each arm before converging, as pulled arms
 * have their estimates pulled downward toward their true means.</p>
 *
 * @see ArmedBanditAgent
 * @see EpsilonGreedyArmedBanditAgent
 */
class GreedyArmedBanditAgent implements ArmedBanditAgent {
    private final int numArms;
    private final int[] armPullCounts;
    private final double[] estimatedValues;

    /**
     * Constructs a greedy bandit agent with all initial arm value estimates set to {@code 0.0}.
     *
     * @param numArms the number of arms available to the agent
     */
    public GreedyArmedBanditAgent(int numArms) {
        this(numArms, 0.0); // Default optimistic initial value is 0.0
    }

    /**
     * Constructs a greedy bandit agent with all arm value estimates initialized to a specified value.
     *
     * @param numArms                the number of arms available to the agent
     * @param optimisticInitialValue the initial estimated value assigned to every arm; values above
     *                               the maximum possible reward induce systematic initial exploration
     */
    public GreedyArmedBanditAgent(int numArms, final double optimisticInitialValue) {
        this.numArms = numArms;
        this.armPullCounts = new int[numArms];
        this.estimatedValues = new double[numArms];
        Arrays.fill(estimatedValues, optimisticInitialValue);
    }

    /**
     * Greedily selects the arm with the highest current estimated value.
     *
     * @return the zero-based index of the best-estimated arm (lowest index on ties)
     */
    @Override
    public int chooseArm() {
        // Exploit: choose the best-known arm
        return findBestArm();
    }

    /**
     * Updates the selected arm's estimated value using the incremental sample-average rule:
     * {@code Q_new = Q_old + (1 / N) * (reward - Q_old)}.
     *
     * @param armIndex the zero-based index of the arm that was pulled
     * @param reward   the reward received from pulling that arm
     */
    @Override
    public void update(int armIndex, double reward) {
        this.armPullCounts[armIndex]++;
        int n = this.armPullCounts[armIndex];
        double oldValue = this.estimatedValues[armIndex];
        // Incremental average formula: new_avg = old_avg + (1/n) * (new_value - old_avg)
        this.estimatedValues[armIndex] = oldValue + (1.0 / n) * (reward - oldValue);
    }

    /**
     * Finds the arm index with the maximum estimated value, preferring smaller indices on ties.
     *
     * @return the index of the arm with the greatest estimated value
     */
    private int findBestArm() {
        int bestArm = 0;
        double maxVal = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < this.numArms; i++) {
            if (this.estimatedValues[i] > maxVal) {
                maxVal = this.estimatedValues[i];
                bestArm = i;
            }
        }
        return bestArm;
    }

    /**
     * {@inheritDoc}
     *
     * <p>Note: returns a direct reference to the internal estimates array.</p>
     */
    @Override
    public double[] getEstimatedValues() {
        return this.estimatedValues;
    }

    /**
     * {@inheritDoc}
     *
     * <p>Note: returns a direct reference to the internal pull-counts array.</p>
     */
    @Override
    public int[] getArmPullCounts() {
        return this.armPullCounts;
    }
}
