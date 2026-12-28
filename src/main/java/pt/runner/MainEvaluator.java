package pt.runner;

import pt.rl.mdp.agent.Agent;
import pt.rl.mdp.agent.BoltzmannAgent;
import pt.rl.mdp.env.DoorKeyEnvironment;
import pt.rl.mdp.env.Environment;
import pt.rl.mdp.env.MouseEnvironment;
import pt.rl.mdp.env.TaxiEnvironment;
import pt.rl.mdp.vo.*;
import pt.server.VisualizerServer;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Shared training, greedy evaluation, and benchmarking harness for tabular MDP {@link Agent}
 * implementations across {@link Environment} instances.
 *
 * <p>Supports optional live WebSocket state streaming via {@link VisualizerServer}, automatically
 * adapting the serialized status payload for {@link TaxiEnvironment}, {@link MouseEnvironment},
 * and generic grid environments.</p>
 *
 * @see Agent
 * @see Environment
 * @see VisualizerServer
 */
public class MainEvaluator {


    /**
     * Logs a progress line to standard output every 100 episodes.
     *
     * @param episodeNum the zero-based episode index currently starting
     */
    private static void handleProgressLogging(int episodeNum) {
        if (episodeNum % 100 == 0) {
            System.out.println("Episode " + episodeNum + " started.");
        }
    }

    /**
     * Pauses the current thread for the specified duration to pace live visualization, logging
     * any {@link InterruptedException} if interrupted.
     *
     * @param milliseconds duration to sleep in milliseconds
     */
    private static void sleep(long milliseconds) {
        try {
            Thread.sleep(milliseconds);
        } catch (InterruptedException e) {
            System.out.println(e.getMessage());
            e.printStackTrace();
        }
    }

    /**
     * Broadcasts an environment-appropriate state snapshot to connected WebSocket clients.
     *
     * <p>Dispatches to {@link TaxiDriverAgentStatus} for {@link TaxiEnvironment},
     * {@link MouseAgentStatus} for {@link MouseEnvironment}, {@link DoorKeyAgentStatus} for
     * {@link DoorKeyEnvironment}, and basic {@link AgentStatus} fields for all other environments.</p>
     *
     * @param server  the active {@link VisualizerServer} instance
     * @param env     the environment currently being stepped
     * @param state   the current encoded state index
     * @param episode the current zero-based episode index
     * @param step    the current step count within the episode
     * @param reward  the cumulative reward accumulated so far
     */
    private static void handleVisualization(VisualizerServer server, Environment env, int state, int episode, int step, double reward) {
        switch (env) {
            case TaxiEnvironment taxiEnv -> {
                // Modern Java (16+) instanceof pattern matching
                final int passengerLocation = taxiEnv.getPassengerLocationIdx();
                final int destinationLocation = taxiEnv.getDestinationIdx();
                final int geoSpace = taxiEnv.getTaxiRow() * taxiEnv.getGridCols() + taxiEnv.getTaxiCol();
                final AgentStatus agentStatus = new AgentStatus(geoSpace, episode, step, reward);
                final TaxiDriverAgentStatus taxiStatus = new TaxiDriverAgentStatus(agentStatus, passengerLocation, destinationLocation);
                server.sendState(taxiStatus);
            }
            case MouseEnvironment mouseEnv -> {
                final int hasEaten = mouseEnv.hasEaten() ? 1 : 0;
                final int hasDrunk = mouseEnv.hasDrunk() ? 1 : 0;
                final int foodState1D = mouseEnv.getFoodState1D();
                final int waterState1D = mouseEnv.getWaterState1D();
                final int geoSpace = mouseEnv.getAgentRow() * mouseEnv.getGridCols() + mouseEnv.getAgentCol();
                final AgentStatus agentStatus = new AgentStatus(geoSpace, episode, step, reward);
                final MouseAgentStatus mouseAgentStatus = new MouseAgentStatus(agentStatus, hasEaten, hasDrunk, foodState1D, waterState1D);
                server.sendState(mouseAgentStatus);
            }
            case DoorKeyEnvironment doorKeyEnv -> {
                final int hasKey = doorKeyEnv.hasKey() ? 1 : 0;
                final int geoSpace = doorKeyEnv.getAgentPosition1D();
                final AgentStatus agentStatus = new AgentStatus(geoSpace, episode, step, reward);
                final DoorKeyAgentStatus doorKeyStatus = new DoorKeyAgentStatus(
                        agentStatus, hasKey, doorKeyEnv.getKeyPosition1D(), doorKeyEnv.getDoorPosition1D());
                server.sendState(doorKeyStatus);
            }
            case null, default -> server.sendState(state, episode, step, reward);
        }
    }


    /**
     * Trains the given agent on the specified environment without live WebSocket visualization.
     *
     * @param agent    the tabular agent to train
     * @param env      the environment in which the agent interacts
     * @param episodes the total number of training episodes to execute
     * @return an {@link AgentResult} containing the trained Q-table and per-episode total rewards
     * @throws InterruptedException declared for compatibility with callers coordinating threaded runners
     */
    public static AgentResult trainAgent(Agent agent, Environment env, int episodes) throws InterruptedException {
        return trainAgent(agent, env, episodes, null);
    }

    /**
     * Trains the given agent on the specified environment for a fixed number of episodes,
     * optionally streaming each step to a {@link VisualizerServer}.
     *
     * <p>At the start of each episode, {@link Agent#reduceEpsilon()} is called once (and
     * {@link BoltzmannAgent#decayTemperature(int)} is additionally invoked for
     * {@link BoltzmannAgent} instances). For on-policy agents (such as SARSA), the initial action
     * is chosen via {@link Agent#chooseAction(int)}; for off-policy agents, the initial action is
     * sampled uniformly at random. When {@code server} is non-{@code null}, each step broadcasts
     * the state and pauses 100 ms.</p>
     *
     * @param agent    the tabular agent to train
     * @param env      the environment in which the agent operates
     * @param episodes the total number of episodes to train
     * @param server   optional {@link VisualizerServer} for live broadcasting, or {@code null} to disable visualization
     * @return an {@link AgentResult} containing the agent's Q-table and cumulative reward per episode
     */
    public static AgentResult trainAgent(Agent agent, Environment env, int episodes, VisualizerServer server) {


        final List<Double> episodeRewards = new ArrayList<>();

        for (int episode = 0; episode < episodes; episode++) {


            int state = env.reset();
            if (null != server) {
                handleVisualization(server, env, state, episode, 0, 0);
            }

            boolean done = false;
            double totalReward = 0;

            // The on-policy loop requires choosing the first action before the loop
            int action =
                    AgentType.isOnPolicy(AgentType.valueOf(agent.getName()))
                            ? agent.chooseAction(state)
                            : List.of(0, 1, 2, 3, 4, 5).get(new Random().nextInt(env.getNumActions()));

            handleProgressLogging(episode);
            int stepCount = 0;
            agent.reduceEpsilon();
            if (agent instanceof BoltzmannAgent boltzmannAgent) {
                boltzmannAgent.decayTemperature(episode);
            }
            while (!done) {
                stepCount++;
                StepResult result = env.step(action);
                totalReward += result.reward();

                int nextAction = agent.chooseAction(result.nextState());

                agent.update(state, action, result.reward(), result.nextState(), nextAction);
                // Prepare for next step. The future becomes the present.
                state = result.nextState();
                action = nextAction;
                done = result.done();
                //PrintUtils.printGridPolicy(agent, env);
                if (null != server) {
                    handleVisualization(server, env, state, episode, stepCount, totalReward);
                    sleep(100);
                }
            }
            episodeRewards.add(totalReward);
            //PrintUtils.printGridPolicy(agent, env);
        }
        System.out.println("Episode finished. You can close the browser.");

        return new AgentResult(agent.getQTable(), episodeRewards);
    }
// Assume qTable is your trained Q-table from the training process
// double[][] qTable = your_trained_agent.getQTable();

    /**
     * Evaluates a trained Q-table greedily over 1,000 episodes without live visualization.
     *
     * @param qTable the trained 2D Q-table indexed as {@code qTable[state][action]}
     * @param env    the environment on which to evaluate the learned policy
     * @throws InterruptedException declared for compatibility with callers coordinating threaded runners
     * @see #evaluateAgent(double[][], Environment, VisualizerServer)
     */
    public static void evaluateAgent(double[][] qTable, Environment env) throws InterruptedException {
        evaluateAgent(qTable, env, null);
    }

    /**
     * Performs a quantitative greedy evaluation ({@code epsilon = 0}) of a trained Q-table across
     * 1,000 episodes (capped at 999 steps per episode) and prints success rate, average steps per
     * successful episode, and average reward per episode.
     *
     * <p>An episode is counted as a success when it terminates with a strictly positive final-step
     * reward. When {@code server} is non-{@code null}, each step broadcasts state and sleeps 100 ms
     * to pace visualization. When {@code env} is a {@link TaxiEnvironment}, this method also
     * invokes {@link #runBenchmarkTestTaxiDriver(double[][])}.</p>
     *
     * @param qTable the trained 2D Q-table indexed as {@code qTable[state][action]}
     * @param env    the environment on which to evaluate the policy
     * @param server optional {@link VisualizerServer} for streaming evaluation steps, or {@code null}
     */
    public static void evaluateAgent(double[][] qTable, Environment env, VisualizerServer server) {

        int totalEpisodes = 1000; // Run a large number of episodes for statistical significance
        int successes = 0;
        int totalStepsInSuccesses = 0;
        double totalReward = 0.0;

        System.out.println("--- Starting Quantitative Evaluation ---");

        for (int episode = 0; episode < totalEpisodes; episode++) {
            int state = env.reset();
            boolean done = false;
            int steps = 0;

            // Set a max step limit to prevent infinite loops if the agent learned a bad policy
            int maxStepsPerEpisode = 999;
            handleProgressLogging(episode);
            while (!done && steps < maxStepsPerEpisode) {
                // *** IMPORTANT: NO EXPLORATION (EPSILON = 0) ***
                // Choose the best action from the Q-table for the current state.
                int action = getBestAction(qTable, state);

                StepResult result = env.step(action);

                state = result.nextState();
                done = result.done();
                if (null != server) {
                    handleVisualization(server, env, state, episode, steps, totalReward);
                    // Slow down the simulation so we can watch it
                    sleep(100);
                }
                totalReward += result.reward();
                steps++;

                // If the episode ended and the reward is 1.0, it's a success
                if (done && result.reward() > 0.0) {
                    successes++;
                    totalStepsInSuccesses += steps;
                }
            }
        }

        // --- Calculate and Print the Metrics ---
        double successRate = (double) successes / totalEpisodes * 100.0;
        double avgSteps = (successes > 0) ? (double) totalStepsInSuccesses / successes : 0.0;
        double avgReward = totalReward / totalEpisodes;

        System.out.printf("Evaluation over %d episodes:\n", totalEpisodes);
        System.out.printf("  - Success Rate: %.2f%%\n", successRate);
        System.out.printf("  - Average Steps per Success: %.2f\n", avgSteps);
        System.out.printf("  - Average Reward per Episode: %.4f\n", avgReward);

        if (env instanceof TaxiEnvironment) {
            runBenchmarkTestTaxiDriver(qTable);
        }
    }

    /**
     * Returns the greedy action index with the highest Q-value for the given state.
     *
     * <p>If no action exceeds {@link Double#NEGATIVE_INFINITY} (e.g., all entries are {@code NaN}
     * or {@code -Infinity}), a random valid action is returned instead.</p>
     *
     * @param qTable the trained 2D Q-table indexed as {@code qTable[state][action]}
     * @param state  the current state index
     * @return the action index achieving the maximum Q-value in {@code state}
     */
    public static int getBestAction(double[][] qTable, int state) {
        double maxQValue = Double.NEGATIVE_INFINITY;
        int bestAction = -1;
        for (int action = 0; action < qTable[state].length; action++) {
            if (qTable[state][action] > maxQValue) {
                maxQValue = qTable[state][action];
                bestAction = action;
            }
        }
        // If all Q-values are the same (e.g., all zero), pick a random action to break ties.
        if (bestAction == -1) {
            return new Random().nextInt(qTable[state].length);
        }
        return bestAction;
    }

    /**
     * Executes two deterministic {@link TaxiEnvironment} benchmark scenarios against the provided
     * Q-table and prints the step count needed to complete each pickup-and-dropoff trip:
     * <ol>
     *     <li>Taxi at {@code (5, 5)}, passenger at Yellow {@code (9, 0)}, destination Green {@code (0, 9)}</li>
     *     <li>Taxi at {@code (0, 1)}, passenger at Red {@code (0, 0)}, destination Green {@code (0, 9)}</li>
     * </ol>
     *
     * @param qTable a trained 2000&times;6 Q-table compatible with {@link TaxiEnvironment}
     */
    public static void runBenchmarkTestTaxiDriver(double[][] qTable) {
        TaxiEnvironment env = new TaxiEnvironment();

        System.out.println("\n--- Starting Benchmark Test ---");

        // Benchmark 1: A difficult scenario (e.g., far pickup and dropoff)
        System.out.println("Benchmark 1: Pickup at Yellow (9,0), Dropoff at Green (0,9)");
        // Taxi starts at (5,5), Passenger at Y(2), Destination at G(1)
        int initialState = env.setState(5, 5, 2, 1);
        runSingleEpisode(env, qTable, initialState);

        // Benchmark 2: An easy scenario
        System.out.println("\nBenchmark 2: Pickup at Red (0,0), Dropoff at Green (0,9)");
        // Taxi starts near passenger
        initialState = env.setState(0, 1, 0, 1);
        runSingleEpisode(env, qTable, initialState);
    }

    /**
     * Runs a single greedy episode in {@link TaxiEnvironment} starting from {@code state} until
     * termination (capped at 999 steps) and prints the total number of steps taken.
     *
     * @param env    the pre-configured {@link TaxiEnvironment} instance
     * @param qTable the trained Q-table used to choose greedy actions
     * @param state  the initial encoded state of the episode
     */
    private static void runSingleEpisode(TaxiEnvironment env, double[][] qTable, int state) {
        boolean done = false;
        int steps = 0;
        int maxSteps = 999;
        while (!done && steps < maxSteps) {
            int action = getBestAction(qTable, state);
            StepResult result = env.step(action);
            state = result.nextState();
            done = result.done();
            steps++;
            // You can add visualization calls here if you want
        }
        if (done) {
            System.out.printf("  -> Episode completed in %d steps.\n", steps);
        } else {
            System.out.printf("  -> Episode did not complete within %d steps.\n", maxSteps);
        }
    }
}
