package pt.rl.armedbandit;

/**
 * Multi-armed bandit agent implementing the Upper Confidence Bound (UCB) action-selection algorithm.
 *
 * <p>Each arm is first pulled once to initialize its estimate and prevent division by zero.
 * Thereafter, at total step {@code t}, the agent deterministically selects the arm maximizing:</p>
 * <pre>{@code
 * UCB(a) = Q(a) + c * sqrt(ln(t) / N(a))
 * }</pre>
 * <p>where {@code Q(a)} is the sample-average reward of arm {@code a}, {@code N(a)} is its pull
 * count, and {@code c} controls the degree of optimism under uncertainty.</p>
 *
 * @see ArmedBanditAgent
 * @see EpsilonGreedyArmedBanditAgent
 * @see BoltzmannArmedBanditAgent
 */
class UCBArmedBanditAgent implements ArmedBanditAgent {
    private final double c;
    private final int numArms;
    private int totalPulls;
    private final int[] armPullCounts;
    private final double[] estimatedValues;

    /**
     * Constructs a UCB bandit agent with the given number of arms and exploration weight.
     *
     * @param numArms the number of arms available in the environment
     * @param c       the exploration coefficient controlling the width of the confidence bonus
     *                (commonly {@code sqrt(2)} or {@code 2.0})
     */
    public UCBArmedBanditAgent(int numArms, double c) {
        this.numArms = numArms;
        this.c = c;
        this.totalPulls = 0;
        this.armPullCounts = new int[numArms];
        this.estimatedValues = new double[numArms];
    }

    /**
     * Selects the next arm to pull using the UCB criterion.
     *
     * <p>Any arm with zero pulls is selected first in index order before computing UCB scores
     * across all arms.</p>
     *
     * @return the zero-based index of the arm with the highest UCB score (or the first unpulled arm)
     */
    @Override
    public int chooseArm() {
        this.totalPulls++;

        // First, play each arm once to avoid division by zero
        for (int arm = 0; arm < this.numArms; arm++) {
            if (this.armPullCounts[arm] == 0) {
                return arm;
            }
        }

        // Calculate UCB values for each arm
        int bestArm = 0;
        double maxUcbValue = Double.NEGATIVE_INFINITY;
        for (int arm = 0; arm < this.numArms; arm++) {
            final double exploitationTerm = this.estimatedValues[arm];
            final double explorationTerm = this.c * Math.sqrt(Math.log(this.totalPulls) / this.armPullCounts[arm]);
            final double ucbValue = exploitationTerm + explorationTerm;

            if (ucbValue > maxUcbValue) {
                maxUcbValue = ucbValue;
                bestArm = arm;
            }
        }
        return bestArm;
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
        this.estimatedValues[armIndex] = oldValue + (1.0 / n) * (reward - oldValue);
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
