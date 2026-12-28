package pt.runner;

import pt.rl.mdp.agent.Agent;
import pt.rl.mdp.agent.QLearningAgent;
import pt.rl.mdp.agent.SARSAAgent;
import pt.rl.mdp.env.CliffWalkingEnvironment;
import pt.rl.mdp.env.Environment;
import pt.rl.mdp.utils.PrintUtils;
import pt.rl.mdp.vo.AgentResult;
import pt.server.VisualizerServer;

import java.util.List;

import static pt.runner.MainEvaluator.evaluateAgent;
import static pt.runner.MainEvaluator.trainAgent;

/**
 * Entry point that trains a {@link QLearningAgent} for 100,000 episodes on the
 * {@link CliffWalkingEnvironment}, streams greedy evaluation to {@link VisualizerServer} on port
 * {@code 8887}, and prints the learned 4&times;12 grid policy and reward summary.
 *
 * @see CliffWalkingEnvironment
 * @see MainEvaluator
 * @see VisualizerServer
 */
public class RunnerCliffWalking {

    /**
     * Starts the WebSocket visualizer server, trains and evaluates the configured agent(s) on
     * {@link CliffWalkingEnvironment}, prints console summaries, and stops the server.
     *
     * @param args command-line arguments (unused)
     * @throws InterruptedException if interrupted during training, evaluation, or server shutdown
     */
    public static void main(String[] args) throws InterruptedException {
        int episodes = 100000; // Number of episodes to train the agents

        // Start the visualizer server on a specific port
        VisualizerServer server = new VisualizerServer(8887);
        server.start();

        // --- Run on CliffWalking Environment ---
        System.out.println("    RUNNING ON CLIFF WALKING ENVIRONMENT         ");
        System.out.println("=================================================");
        Environment cliffEnv = new CliffWalkingEnvironment();
        System.out.printf("Environment: Cliff Walking | States: %d | Actions: %d%n", cliffEnv.getNumStates(), cliffEnv.getNumActions());
        System.out.printf("Training for %d episodes.%n", episodes);

        Agent qLearningAgentCliff = new QLearningAgent(cliffEnv.getNumStates(), cliffEnv.getNumActions());
        //Agent sarsaAgentCliff = new SARSAAgent(cliffEnv.getNumStates(), cliffEnv.getNumActions());
        List<Agent> agents = List.of(qLearningAgentCliff);
        for (Agent agent : agents) {
            System.out.println("Initialized Agent: " + agent.getName());
            final AgentResult result = trainAgent(agent, cliffEnv, episodes);
            evaluateAgent(agent.getQTable(), cliffEnv, server);
            PrintUtils.printGridPolicy(agent, cliffEnv);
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
