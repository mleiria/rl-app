package pt.runner;

import pt.rl.mdp.agent.Agent;
import pt.rl.mdp.agent.QLearningAgent;
import pt.rl.mdp.agent.SARSAAgent;
import pt.rl.mdp.env.DoorKeyEnvironment;
import pt.rl.mdp.utils.PrintUtils;
import pt.rl.mdp.vo.AgentResult;
import pt.server.VisualizerServer;

import java.util.List;

import static pt.runner.MainEvaluator.evaluateAgent;
import static pt.runner.MainEvaluator.trainAgent;

/**
 * Entry point that trains and evaluates {@link QLearningAgent} and {@link SARSAAgent} on the
 * MiniGrid-style {@link DoorKeyEnvironment}, prints both sub-goal policy phases ({@code hasKey = 0}
 * and {@code hasKey = 1}) along with reward summaries, and streams live evaluation to browser
 * visualizers ({@code frontend/doorkey.html}) via {@link VisualizerServer} on port {@code 8887}.
 *
 * @see DoorKeyEnvironment
 * @see MainEvaluator
 * @see PrintUtils#printDoorKeyPolicies(Agent, DoorKeyEnvironment)
 * @see VisualizerServer
 */
public class RunnerDoorKey {

    /**
     * Starts the WebSocket visualizer server, trains Q-learning and SARSA agents on
     * {@link DoorKeyEnvironment}, prints both policy phases and reward metrics, streams
     * evaluation of the trained Q-learning agent, and stops the server.
     *
     * @param args command-line arguments (unused)
     * @throws InterruptedException if interrupted during training, evaluation, or server shutdown
     */
    public static void main(String[] args) throws InterruptedException {
        int episodes = 2000;

        VisualizerServer server = new VisualizerServer(8887);
        server.start();

        System.out.println("=================================================");
        System.out.println("     RUNNING ON DOOR & KEY GRIDWORLD             ");
        System.out.println("=================================================");

        DoorKeyEnvironment doorKeyEnv = new DoorKeyEnvironment();
        System.out.printf("Environment: Door & Key (%dx%d) | States: %d | Actions: %d%n",
                doorKeyEnv.getGridRows(), doorKeyEnv.getGridCols(),
                doorKeyEnv.getNumStates(), doorKeyEnv.getNumActions());
        System.out.printf("Training for %d episodes.%n%n", episodes);

        Agent qLearningAgent = new QLearningAgent(doorKeyEnv.getNumStates(), doorKeyEnv.getNumActions());
        //Agent sarsaAgent = new SARSAAgent(doorKeyEnv.getNumStates(), doorKeyEnv.getNumActions());
        //List<Agent> agents = List.of(qLearningAgent, sarsaAgent);
        List<Agent> agents = List.of(qLearningAgent);

        for (Agent agent : agents) {
            System.out.println("Initialized Agent: " + agent.getName());
            final AgentResult result = trainAgent(agent, doorKeyEnv, episodes);
            PrintUtils.printDoorKeyPolicies(agent, doorKeyEnv);
            PrintUtils.printRewardSummary(result, agent.getName());
        }

        // Visualize greedy evaluation of the trained Q-learning policy
        evaluateAgent(qLearningAgent.getQTable(), doorKeyEnv, server);

        try {
            server.stop();
        } catch (InterruptedException e) {
            e.printStackTrace();
        }
    }
}
