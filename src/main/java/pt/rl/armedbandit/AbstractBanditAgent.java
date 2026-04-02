package pt.rl.armedbandit;

/**
 * Abstract base class for Bandit Agents.
 * Handles the common storage and retrieval of estimated values (Q-values) and pull counts (N-values).
 */
public abstract class AbstractBanditAgent implements ArmedBanditAgent {

    protected final double[] estimatedValues;
    protected final int[] armCounts;
    protected final int numArms;

    public AbstractBanditAgent(int numArms) {
        this.numArms = numArms;
        this.estimatedValues = new double[numArms];
        this.armCounts = new int[numArms];
    }

    @Override
    public double[] getEstimatedValues() {
        return estimatedValues.clone();
    }

    @Override
    public int[] getArmPullCounts() {
        return armCounts.clone();
    }

    // Subclasses (like EpsilonGreedyAgent) now only need to implement:
    // 1. chooseArm()
    // 2. update(int armIndex, double reward)
}