package pt.runner;

import pt.rl.mdp.agent.Agent;
import pt.rl.mdp.agent.BoltzmannAgent;
import pt.rl.mdp.agent.QLearningAgent;
import pt.rl.mdp.env.FourRoomsEnvironment;
import pt.rl.mdp.utils.PrintUtils;
import pt.rl.mdp.vo.AgentResult;
import pt.server.VisualizerServer;

import java.util.LinkedHashMap;
import java.util.Map;

import static pt.runner.MainEvaluator.evaluateAgent;
import static pt.runner.MainEvaluator.trainAgent;

/**
 * Entry point that benchmarks exploration strategies on the 11&times;11
 * {@link FourRoomsEnvironment} (sparse {@code 0 / +1} reward by default):
 * <ol>
 *     <li>Standard &epsilon;-greedy {@link QLearningAgent} (zero-initialized Q-table)</li>
 *     <li>Optimistically initialized {@link QLearningAgent} ({@code Q_0 = 2.0})</li>
 *     <li>{@link BoltzmannAgent} (softmax exploration with exponential temperature decay)</li>
 * </ol>
 *
 * <p>Prints each agent's learned 11&times;11 grid policy and reward summary, then streams greedy
 * evaluation of the optimistically initialized Q-learning agent to {@code frontend/fourrooms.html}
 * via {@link VisualizerServer} on port {@code 8887}.</p>
 *
 * @see FourRoomsEnvironment
 * @see MainEvaluator
 * @see VisualizerServer
 */
public class RunnerFourRooms {

    /**
     * Starts the WebSocket visualizer server, trains and compares standard Q-learning, optimistic
     * Q-learning, and Boltzmann exploration on {@link FourRoomsEnvironment}, streams live greedy
     * evaluation, and stops the server.
     *
     * @param args command-line arguments (unused)
     * @throws InterruptedException if interrupted during training, evaluation, or server shutdown
     */
    public static void main(String[] args) throws InterruptedException {
        int episodes = 2000;

        VisualizerServer server = new VisualizerServer(8887);
        server.start();

        System.out.println("=================================================");
        System.out.println("       RUNNING ON FOUR ROOMS ENVIRONMENT         ");
        System.out.println("=================================================");

        FourRoomsEnvironment env = new FourRoomsEnvironment(FourRoomsEnvironment.RewardMode.SPARSE);
        System.out.printf("Environment: Four Rooms (%dx%d) | Grid States: %d (%d navigable) | Actions: %d | Rewards: %s%n",
                env.getGridRows(), env.getGridCols(),
                env.getNumStates(), env.getNumNavigableStates(),
                env.getNumActions(), env.getRewardMode());
        System.out.printf("Training for %d episodes.%n%n", episodes);

        Agent standardQ = new QLearningAgent(env.getNumStates(), env.getNumActions());
        Agent optimisticQ = new QLearningAgent(env.getNumStates(), env.getNumActions(), 2.0);
        Agent boltzmannQ = new BoltzmannAgent("BOLTZMANN", env.getNumStates(), env.getNumActions(), 0.5, 0.99, 0.1);

        Map<String, Agent> agents = new LinkedHashMap<>();
        agents.put("Q-Learning (Zero Init)", standardQ);
        agents.put("Q-Learning (Optimistic Init = 2.0)", optimisticQ);
        agents.put("Boltzmann Exploration", boltzmannQ);

        for (var entry : agents.entrySet()) {
            String label = entry.getKey();
            Agent agent = entry.getValue();
            System.out.println("Training Agent: " + label);
            AgentResult result = trainAgent(agent, env, episodes);
            PrintUtils.printGridPolicy(agent, env);
            PrintUtils.printRewardSummary(result, label);
        }

        // Visualize greedy evaluation of the optimistically initialized agent
        evaluateAgent(optimisticQ.getQTable(), env, server);

        try {
            server.stop();
        } catch (InterruptedException e) {
            e.printStackTrace();
        }
    }
}
