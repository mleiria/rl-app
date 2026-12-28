package pt.wargame;

import java.util.List;

/**
 * Structured response deserialized from an LLM nation agent's JSON output for a single turn.
 *
 * @param reasoning the agent's strategic rationale explaining its chosen actions for the day
 * @param actions   the ordered list of one or more {@link Action}s the nation executes this turn
 * @see Action
 * @see WargameSimulation
 */
public record AgentResponse(String reasoning, List<Action> actions) {
}
