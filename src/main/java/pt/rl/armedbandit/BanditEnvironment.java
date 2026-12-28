package pt.rl.armedbandit;

/**
 * Contract for a multi-armed bandit environment with a fixed number of discrete arms.
 *
 * <p>Decouples bandit agents from specific reward distributions (such as Bernoulli, Gaussian,
 * or contextual bandits) by exposing only the arm count and a reward-sampling operation.</p>
 *
 * @see MultiArmedBandit
 * @see ArmedBanditAgent
 */
public interface BanditEnvironment {

    /**
     * Returns the total number of arms available in this bandit environment.
     *
     * @return the number of arms (valid arm indices are {@code 0} through {@code getNumArms() - 1})
     */
    int getNumArms();

    /**
     * Pulls the specified arm and returns the resulting stochastic or deterministic reward.
     *
     * @param armIndex the zero-based index of the arm to pull
     * @return the reward observed from pulling {@code armIndex}
     * @throws IllegalArgumentException if {@code armIndex} is outside the valid range {@code [0, getNumArms() - 1]}
     */
    double pullArm(int armIndex);
}