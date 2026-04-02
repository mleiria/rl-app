package pt.rl.armedbandit;

/**
 * Interface representing a generic Bandit Environment.
 * This allows agents to interact with different types of bandits (Bernoulli, Gaussian, etc.)
 * without being coupled to a specific implementation.
 */
public interface BanditEnvironment {
    /**
     * @return the total number of arms.
     */
    int getNumArms();

    /**
     * @return the reward for pulling the specified arm.
     */
    double pullArm(int armIndex);
}