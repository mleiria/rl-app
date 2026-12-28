package pt.rl.armedbandit;


import java.util.Arrays;
import java.util.List;

/**
 * Simulation runner for evaluating {@link ArmedBanditAgent} implementations against a
 * three-arm Bernoulli {@link MultiArmedBandit} environment.
 *
 * <p>Each configured agent interacts with an independent bandit instance for a fixed horizon
 * of 10,000 steps, after which its learned arm-value estimates and pull counts are printed
 * alongside the true arm win probabilities.</p>
 *
 * @see MultiArmedBandit
 * @see ArmedBanditAgent
 */
public class BanditRunner {

    /**
     * Executes the multi-armed bandit simulation and prints each agent's final estimated
     * values and arm pull counts to standard output.
     *
     * @param args command-line arguments (unused)
     */
    public static void main(String[] args) {
        // --- Simulation Setup ---
        double[] trueProbabilities = {0.3, 0.6, 0.8};
        int numArms = trueProbabilities.length;
        int numSteps = 10000;

        // --- Agents Setup ---
        List<ArmedBanditAgent> agents = getAgents(numArms);
        List<String> agentNames = List.of("Greedy", "Epsilon-Greedy (ε=0.01)", "Epsilon-Greedy (ε=0.1)", "UCB (c=2)", "Boltzmann (τ=0.5)");

        // --- Run Simulation ---
        for (ArmedBanditAgent agent : agents) {
            MultiArmedBandit simulationBandit = new MultiArmedBandit(trueProbabilities); // Use a fresh bandit for each agent
            for (int step = 0; step < numSteps; step++) {
                int chosenArm = agent.chooseArm();
                double reward = simulationBandit.pullArm(chosenArm);
                agent.update(chosenArm, reward);
            }
        }

        // --- Print Final Results ---
        System.out.println("True Probabilities: " + Arrays.toString(trueProbabilities));
        System.out.println("------------------------------------------");

        for (int i = 0; i < agents.size(); i++) {
            String name = agentNames.get(i);
            ArmedBanditAgent agent = agents.get(i);

            // Format estimated values to 3 decimal places
            double[] estimatedValues = agent.getEstimatedValues();
            String[] formattedValues = new String[estimatedValues.length];
            for (int j = 0; j < estimatedValues.length; j++) {
                formattedValues[j] = String.format("%.3f", estimatedValues[j]);
            }

            System.out.println(name + " Final Estimated Values: " + Arrays.toString(formattedValues));
            System.out.println(name + " Arm Pull Counts: " + Arrays.toString(agent.getArmPullCounts()));
            System.out.println("------------------------------------------");
        }
    }

    /**
     * Instantiates the list of bandit agents to evaluate in the simulation.
     *
     * @param numArms the number of arms in the bandit environment
     * @return an unmodifiable list of configured {@link ArmedBanditAgent} instances
     */
    private static List<ArmedBanditAgent> getAgents(int numArms) {
        ArmedBanditAgent greedyAgent = new GreedyArmedBanditAgent(numArms, 5.0);
        /*
        ArmedBanditAgent epsilonGreedyAgent01 = new EpsilonGreedyArmedBanditAgent(numArms, 0.01);
        ArmedBanditAgent epsilonGreedyAgent1 = new EpsilonGreedyArmedBanditAgent(numArms, 0.1);
        ArmedBanditAgent ucbAgent = new UCBArmedBanditAgent(numArms, 2.0);
        ArmedBanditAgent boltzmannAgent = new BoltzmannArmedBanditAgent(numArms, 0.5);

        return List.of(greedyAgent, epsilonGreedyAgent01, epsilonGreedyAgent1, ucbAgent, boltzmannAgent);
         */
        return List.of(greedyAgent);
    }
}
