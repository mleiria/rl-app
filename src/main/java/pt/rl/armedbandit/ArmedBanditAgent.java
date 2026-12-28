package pt.rl.armedbandit;

/**
 * Contract for an agent solving a multi-armed bandit problem.
 *
 * <p>At each time step, a runner invokes {@link #chooseArm()} to select an arm, obtains a reward
 * from a {@link BanditEnvironment}, and passes the observed outcome back via
 * {@link #update(int, double)} so the agent can refine its action-value estimates.</p>
 *
 * @see BanditEnvironment
 * @see AbstractBanditAgent
 */
public interface ArmedBanditAgent {

    /**
     * Selects the next arm to pull according to the agent's exploration-exploitation policy.
     *
     * @return the zero-based index of the chosen arm
     */
    int chooseArm();

    /**
     * Updates the agent's internal value estimates and pull statistics after observing a reward.
     *
     * @param armIndex the zero-based index of the arm that was pulled
     * @param reward   the reward received from pulling that arm
     */
    void update(int armIndex, double reward);

    /**
     * Returns the agent's current estimated expected reward (Q-value) for each arm.
     *
     * @return an array of length equal to the number of arms containing each arm's estimated value
     */
    double[] getEstimatedValues();

    /**
     * Returns how many times each arm has been pulled so far.
     *
     * @return an array of length equal to the number of arms containing each arm's pull count
     */
    int[] getArmPullCounts();
}
