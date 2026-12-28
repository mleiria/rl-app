package pt.runner;

import pt.rl.mdp.agent.Agent;
import pt.rl.mdp.agent.QLearningAgent;
import pt.rl.mdp.env.Environment;
import pt.rl.mdp.env.FrozenLakeEnvironment;
import pt.rl.mdp.utils.PrintUtils;
import pt.rl.mdp.vo.AgentResult;
import pt.server.VisualizerServer;

import static pt.runner.MainEvaluator.evaluateAgent;
import static pt.runner.MainEvaluator.trainAgent;

/**
 * Entry point that trains a {@link QLearningAgent} for 100,000 episodes on a stochastic
 * ({@code isSlippery = true}) {@link FrozenLakeEnvironment} and visualizes greedy evaluation via
 * {@link VisualizerServer} on port {@code 8887}.
 *
 * @see FrozenLakeEnvironment
 * @see MainEvaluator
 * @see VisualizerServer
 */
public class QLearningRunnerFrozenLake {

    /**
     * Starts the WebSocket visualizer server, trains a Q-learning agent on slippery Frozen Lake,
     * evaluates the learned Q-table with live visualization, prints the grid policy and reward
     * summary, and stops the server.
     *
     * @param args command-line arguments (unused)
     * @throws InterruptedException if interrupted during training, evaluation, or server shutdown
     */
    public static void main(String[] args) throws InterruptedException {
        // Start the visualizer server on a specific port
        VisualizerServer server = new VisualizerServer(8887);
        server.start();
        int episodes = 100000; // Increased episodes for better learning in FrozenLake

        System.out.println("=================================================");
        System.out.println("  RUNNING Q-LEARNING ON FROZEN LAKE ENVIRONMENT  ");
        System.out.println("=================================================");


        Environment frozenEnv = new FrozenLakeEnvironment(true);

        Agent qLearningAgentFrozen = new QLearningAgent(frozenEnv.getNumStates(), frozenEnv.getNumActions());

        System.out.println("Training Q-Learning Agent on Frozen Lake for " + episodes + " episodes...");
        AgentResult qResultFrozen = trainAgent(qLearningAgentFrozen, frozenEnv, episodes);
        evaluateAgent(qResultFrozen.qTable(), frozenEnv, server);
        System.out.println("\nTraining Complete. Displaying Results:");
        PrintUtils.printGridPolicy(qLearningAgentFrozen, frozenEnv);
        PrintUtils.printRewardSummary(qResultFrozen, qLearningAgentFrozen.getName());
        // Stop the server (optional, but good practice)
        try {
            server.stop();
        } catch (InterruptedException e) {
            e.printStackTrace();
        }
    }
}
