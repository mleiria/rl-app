package pt.rl.armedbandit;

import java.util.Random;

/**
 * Multi-armed bandit agent implementing Boltzmann (Softmax) probabilistic exploration.
 *
 * <p>Rather than exploring uniformly like &epsilon;-greedy, this agent samples arm {@code a}
 * with probability proportional to its exponentiated Q-value scaled by a temperature
 * parameter {@code τ > 0}:</p>
 * <pre>{@code
 * P(a) = exp((Q(a) - max_j Q(j)) / τ) / sum_k exp((Q(k) - max_j Q(j)) / τ)
 * }</pre>
 * <p>Subtracting {@code max_j Q(j)} leaves the distribution unchanged while preventing
 * floating-point overflow in {@link Math#exp(double)}. Higher temperatures approach uniform
 * random exploration; lower temperatures approach greedy exploitation.</p>
 *
 * @see ArmedBanditAgent
 * @see EpsilonGreedyArmedBanditAgent
 * @see UCBArmedBanditAgent
 */
class BoltzmannArmedBanditAgent implements ArmedBanditAgent {
    private final double temperature;      // τ (controls exploration)
    private final int numArms;
    private final int[] armPullCounts;
    private final double[] estimatedValues;
    private final Random random;

    /**
     * Constructs a Boltzmann bandit agent with a fixed temperature parameter.
     *
     * @param numArms     the number of arms available in the environment
     * @param temperature the positive softmax temperature ({@code τ}); higher values increase
     *                    exploration and values approaching {@code 0} increase greediness
     */
    public BoltzmannArmedBanditAgent(int numArms, double temperature) {
        this.numArms = numArms;
        this.temperature = temperature;
        this.armPullCounts = new int[numArms];
        this.estimatedValues = new double[numArms];
        this.random = new Random();
    }

    /**
     * Samples an arm index according to the numerically stabilized Boltzmann (softmax)
     * probability distribution over the current estimated arm values.
     *
     * @return the zero-based index of the sampled arm
     */
    @Override
    public int chooseArm() {
        // Compute softmax probabilities
        double[] probabilities = new double[numArms];
        double sumExp = 0.0;

        // To improve numerical stability, subtract the max Q value
        double maxQ = Double.NEGATIVE_INFINITY;
        for (double q : estimatedValues) {
            if (q > maxQ) {
                maxQ = q;
            }
        }

        for (int i = 0; i < numArms; i++) {
            probabilities[i] = Math.exp((estimatedValues[i] - maxQ) / temperature);
            sumExp += probabilities[i];
        }

        // Normalize probabilities
        for (int i = 0; i < numArms; i++) {
            probabilities[i] /= sumExp;
        }

        // Select arm according to probabilities
        double r = random.nextDouble();
        double cumulative = 0.0;
        for (int i = 0; i < numArms; i++) {
            cumulative += probabilities[i];
            if (r < cumulative) {
                return i;
            }
        }

        // Fallback (numerical safety)
        return numArms - 1;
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
