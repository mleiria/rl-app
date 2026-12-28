package pt.rl.mdp.vo;

import java.util.List;

/**
 * Value object capturing the outcome of training a tabular reinforcement learning agent.
 *
 * @param qTable         the learned 2D action-value table indexed as {@code qTable[state][action]}
 * @param episodeRewards the total cumulative reward obtained in each training episode, in order
 */
public record AgentResult(double[][] qTable, List<Double> episodeRewards) {
}
