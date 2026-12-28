package pt.rl.mdp.vo;

/**
 * Extended visualization payload for the {@link pt.rl.mdp.env.TaxiEnvironment}, pairing the
 * taxi's generic {@link AgentStatus} with the passenger's current state and target destination.
 *
 * @param agentStatus         generic taxi position, episode, step count, and reward metrics
 * @param passengerLocation   passenger location index ({@code 0=R}, {@code 1=G}, {@code 2=Y},
 *                            {@code 3=B}, or {@code 4} when currently inside the taxi)
 * @param destinationLocation destination location index ({@code 0=R}, {@code 1=G}, {@code 2=Y}, {@code 3=B})
 */
public record TaxiDriverAgentStatus(AgentStatus agentStatus, int passengerLocation, int destinationLocation) {
}