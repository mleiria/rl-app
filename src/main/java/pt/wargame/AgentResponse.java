package pt.wargame;

import java.util.List;

public record AgentResponse(String reasoning, List<Action> actions) {
}
