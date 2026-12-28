package pt.rl.armedbandit;

/**
 * Abstract base implementation of {@link ArmedBanditAgent} providing shared storage for
 * per-arm action-value estimates (Q-values) and pull counts (N-values).
 *
 * <p>Subclasses only need to implement {@link #chooseArm()} and {@link #update(int, double)}.
 * Both accessor methods return defensive copies to protect the agent's internal arrays.</p>
 *
 * @see ArmedBanditAgent
 */
public abstract class AbstractBanditAgent implements ArmedBanditAgent {

    /** Current estimated expected reward (Q-value) for each arm, indexed by arm index. */
    protected final double[] estimatedValues;

    /** Number of times each arm has been pulled, indexed by arm index. */
    protected final int[] armCounts;

    /** Total number of arms managed by this agent. */
    protected final int numArms;

    /**
     * Initializes zeroed value-estimate and pull-count arrays for the given number of arms.
     *
     * @param numArms the total number of arms available in the bandit environment
     */
    public AbstractBanditAgent(int numArms) {
        this.numArms = numArms;
        this.estimatedValues = new double[numArms];
        this.armCounts = new int[numArms];
    }

    /**
     * Returns a defensive copy of the current estimated values for each arm.
     *
     * @return a cloned array of estimated Q-values indexed by arm
     */
    @Override
    public double[] getEstimatedValues() {
        return estimatedValues.clone();
    }

    /**
     * Returns a defensive copy of the pull counts for each arm.
     *
     * @return a cloned array of pull counts indexed by arm
     */
    @Override
    public int[] getArmPullCounts() {
        return armCounts.clone();
    }

    // Subclasses (like EpsilonGreedyAgent) now only need to implement:
    // 1. chooseArm()
    // 2. update(int armIndex, double reward)
}