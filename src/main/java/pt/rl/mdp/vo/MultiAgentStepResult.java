package pt.rl.mdp.vo;

/**
 * Outcome of executing a joint action step in a two-agent environment.
 *
 * @param nextState1 the resulting encoded state observed by agent 1 (or the shared global state
 *                   in fully observable environments such as {@link pt.rl.mdp.env.marl.MultiMouseEnvironment})
 * @param nextState2 the resulting encoded state observed by agent 2 (or {@code 0} when a single
 *                   joint state is carried in {@code nextState1})
 * @param rewards    an array containing the immediate reward for each agent ({@code rewards[0]}
 *                   for agent 1, {@code rewards[1]} for agent 2)
 * @param done       {@code true} if the episode has terminated; {@code false} otherwise
 */
public record MultiAgentStepResult(int nextState1, int nextState2, double[] rewards, boolean done) {
}
