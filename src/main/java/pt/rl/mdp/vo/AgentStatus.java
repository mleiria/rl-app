package pt.rl.mdp.vo;

public record AgentStatus(int agentPosition, int epoch, int stepCount, double totalReward) {
}
