package pt.rl.mdp.vo;

/**
 * Extended visualization payload for {@link pt.rl.mdp.env.DoorKeyEnvironment}, pairing the
 * agent's generic {@link AgentStatus} with key possession and key/door tile locations.
 *
 * @param agentStatus    generic agent position, episode, step count, and reward metrics
 * @param hasKey         {@code 1} if the agent has picked up the key (unlocking the door); {@code 0} otherwise
 * @param keyPosition1D  the 1D row-major grid index of the key tile
 * @param doorPosition1D the 1D row-major grid index of the door tile
 * @see pt.rl.mdp.env.DoorKeyEnvironment
 * @see pt.server.VisualizerServer
 */
public record DoorKeyAgentStatus(AgentStatus agentStatus, int hasKey, int keyPosition1D, int doorPosition1D) {
}
