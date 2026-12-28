package pt.rl.mdp.vo;

/**
 * Extended visualization payload for the {@link pt.rl.mdp.env.MouseEnvironment}, pairing the
 * agent's generic {@link AgentStatus} with mouse-specific survival goals and item locations.
 *
 * @param agentStatus  generic agent position, episode, step count, and reward metrics
 * @param hasEaten     {@code 1} if the mouse has collected food in the current episode; {@code 0} otherwise
 * @param hasDrunk     {@code 1} if the mouse has collected water in the current episode; {@code 0} otherwise
 * @param foodState1D  the 1D row-major grid index of the food tile for the current episode
 * @param waterState1D the 1D row-major grid index of the water tile for the current episode
 */
public record MouseAgentStatus(AgentStatus agentStatus, int hasEaten, int hasDrunk,
                               int foodState1D, int waterState1D) {
}
