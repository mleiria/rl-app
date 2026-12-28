package pt.rl.armedbandit;

import java.util.Random;

/**
 * Multi-armed bandit agent implementing the &epsilon;-greedy exploration strategy.
 *
 * <p>On each call to {@link #chooseArm()}, the agent explores by picking a uniformly random arm
 * with probability {@code epsilon}, and otherwise exploits by selecting the arm with the highest
 * current sample-average reward estimate.</p>
 *
 * @see ArmedBanditAgent
 * @see GreedyArmedBanditAgent
 * @see UCBArmedBanditAgent
 * @see BoltzmannArmedBanditAgent
 */
class EpsilonGreedyArmedBanditAgent implements ArmedBanditAgent {
    private final double epsilon;
    private final int numArms;
    private final int[] armPullCounts;
    private final double[] estimatedValues;
    private final Random random;

    /**
     * Constructs an &epsilon;-greedy bandit agent with zero-initialized value estimates.
     *
     * @param numArms the number of arms available in the environment
     * @param epsilon the exploration probability in {@code [0.0, 1.0]}; {@code 0.0} is purely greedy
     *                and {@code 1.0} selects uniformly at random
     */
    public EpsilonGreedyArmedBanditAgent(int numArms, double epsilon) {
        this.numArms = numArms;
        this.epsilon = epsilon;
        this.armPullCounts = new int[numArms];
        this.estimatedValues = new double[numArms];
        this.random = new Random();
    }

    /**
     * Selects a random arm with probability {@code epsilon} (exploration) or the arm with the
     * highest estimated value with probability {@code 1 - epsilon} (exploitation).
     *
     * @return the zero-based index of the chosen arm
     */
    @Override
    public int chooseArm() {
        if (random.nextDouble() < this.epsilon) {
            // Explore: choose a random arm
            return random.nextInt(this.numArms);
        } else {
            // Exploit: choose the best-known arm
            return findBestArm();
        }
    }

    /**
     * Updates the pulled arm's pull count and estimated expected reward using the incremental
     * sample-average rule: {@code Q_new = Q_old + (1 / N) * (reward - Q_old)}.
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
