package pt.runner;

import pt.rl.mdp.agent.Agent;
import pt.rl.mdp.agent.QLearningAgent;
import pt.rl.mdp.env.Environment;
import pt.rl.mdp.env.MouseEnvironment;
import pt.rl.mdp.utils.PrintUtils;
import pt.rl.mdp.vo.AgentResult;
import pt.server.VisualizerServer;

import java.util.List;

import static pt.runner.MainEvaluator.evaluateAgent;
import static pt.runner.MainEvaluator.trainAgent;

/**
 * Entry point that trains and evaluates a {@link QLearningAgent} on the {@link MouseEnvironment},
 * streaming live state updates to browser visualizers via {@link VisualizerServer} on port {@code 8887}.
 *
 * @see MouseEnvironment
 * @see MainEvaluator
 * @see VisualizerServer
 */
public class MouseRunner {

    /**
     * Starts the WebSocket visualizer server, trains a Q-learning agent for 1,000 episodes on
     * {@link MouseEnvironment}, evaluates the learned policy, prints policy and reward summaries,
     * and stops the server.
     *
     * @param args command-line arguments (unused)
     * @throws InterruptedException if interrupted while starting or stopping the server or training
     */
    public static void main(String[] args) throws InterruptedException {
        int episodes = 1000; // Number of episodes to train the agents

        // Start the visualizer server on a specific port
        VisualizerServer server = new VisualizerServer(8887);
        server.start();

        // --- Run on CliffWalking Environment ---
        System.out.println("    RUNNING ON MOUSE MAZE ENVIRONMENT         ");
        System.out.println("=================================================");
        Environment mouseEnv = new MouseEnvironment();
        System.out.printf("Environment: Mouse Maze | States: %d | Actions: %d%n", mouseEnv.getNumStates(), mouseEnv.getNumActions());
        System.out.printf("Training for %d episodes.%n", episodes);

        Agent qLearningAgentMouse = new QLearningAgent(mouseEnv.getNumStates(), mouseEnv.getNumActions());
        List<Agent> agents = List.of(qLearningAgentMouse);
        for (Agent agent : agents) {
            System.out.println("Initialized Agent: " + agent.getName());
            final AgentResult result = trainAgent(agent, mouseEnv, episodes, server);
            evaluateAgent(agent.getQTable(), mouseEnv, server);
            PrintUtils.printGridPolicy(agent, mouseEnv);
            PrintUtils.printRewardSummary(result, agent.getName());
        }

        // Stop the server (optional, but good practice)
        try {
            server.stop();
        } catch (InterruptedException e) {
            e.printStackTrace();
        }
    }
}
