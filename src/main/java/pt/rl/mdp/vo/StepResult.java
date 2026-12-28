package pt.rl.mdp.vo;

/**
 * Immutable outcome returned by {@link pt.rl.mdp.env.Environment#step(int)} after executing a
 * single action in an MDP environment.
 *
 * @param nextState the zero-based index of the state reached after the transition
 * @param reward    the immediate scalar reward emitted by the environment for this transition
 * @param done      {@code true} if the transition reached a terminal state and ended the episode;
 *                  {@code false} otherwise
 */
public record StepResult(int nextState, double reward, boolean done) {
}
