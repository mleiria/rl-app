package pt.rl.mdp.vo;

/**
 * Snapshot of an agent's generic simulation state broadcast to visualization clients (e.g., via
 * {@link pt.server.VisualizerServer}).
 *
 * @param agentPosition the 1D row-major grid index ({@code row * cols + col}) or encoded state
 *                      of the agent's current position
 * @param epoch         the current zero-based episode (epoch) index
 * @param stepCount     the number of steps taken so far in the current episode
 * @param totalReward   the cumulative reward accrued so far in the current episode (or evaluation)
 */
public record AgentStatus(int agentPosition, int epoch, int stepCount, double totalReward) {
}
