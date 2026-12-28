package pt.rl.mdp.utils;

import pt.rl.mdp.agent.Agent;
import pt.rl.mdp.env.DoorKeyEnvironment;
import pt.rl.mdp.env.Environment;
import pt.rl.mdp.vo.AgentResult;

import java.util.List;
import java.util.Map;

/**
 * Console formatting utilities for inspecting learned tabular MDP policies and episode reward
 * statistics.
 *
 * @see Agent
 * @see Environment
 * @see AgentResult
 */
public class PrintUtils {

    /**
     * Prints the greedy policy derived from the agent's Q-table on a 2D grid layout.
     *
     * <p>Cells present in {@link Environment#getSpecialStates()} are rendered using their symbolic
     * labels (e.g., {@code S}, {@code G}, {@code H}, {@code C}). All other cells display the
     * directional arrow corresponding to the highest-valued action in that state, assuming the
     * standard 4-action ordering {@code 0: ↑, 1: →, 2: ↓, 3: ←}.</p>
     *
     * @param agent the trained agent whose Q-table will be inspected
     * @param env   the grid environment providing dimensions and special-state annotations
     */
    public static void printGridPolicy(Agent agent, Environment env) {
        double[][] qTable = agent.getQTable();
        int rows = env.getGridRows();
        int cols = env.getGridCols();
        Map<Integer, String> specialStates = env.getSpecialStates();
        String[] actionSymbols = {"↑", "→", "↓", "←"};

        System.out.println("--- " + agent.getName() + " Policy ---");
        StringBuilder sb = new StringBuilder();
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                int stateIdx = r * cols + c;
                if (specialStates.containsKey(stateIdx)) {
                    sb.append(String.format(" %-2s", specialStates.get(stateIdx)));
                } else {
                    int bestAction = findBestAction(qTable, stateIdx);
                    sb.append(String.format(" %-2s", actionSymbols[bestAction]));
                }
            }
            sb.append("\n");
        }
        System.out.println(sb.toString());
    }

    /**
     * Finds the action index with the highest Q-value for the specified state, preferring lower
     * action indices on ties.
     *
     * @param qTable the 2D Q-table indexed as {@code qTable[state][action]}
     * @param state  the state index to inspect
     * @return the greedy action index for {@code state}
     */
    private static int findBestAction(double[][] qTable, int state) {
        int bestAction = 0;
        double maxQ = Double.NEGATIVE_INFINITY;
        for (int action = 0; action < qTable[state].length; action++) {
            if (qTable[state][action] > maxQ) {
                maxQ = qTable[state][action];
                bestAction = action;
            }
        }
        return bestAction;
    }

    /**
     * Prints summary reward metrics for a training run to standard output, including the mean
     * reward across all episodes and the mean reward over the final 100 episodes (or all episodes
     * if fewer than 100 were executed).
     *
     * @param result    the {@link AgentResult} containing per-episode cumulative rewards
     * @param agentName the display name printed in the summary header
     */
    public static void printRewardSummary(AgentResult result, String agentName) {
        List<Double> rewards = result.episodeRewards();
        double avgReward = rewards.stream().mapToDouble(d -> d).average().orElse(0.0);
        double last100Avg = rewards.subList(Math.max(0, rewards.size() - 100), rewards.size())
                .stream().mapToDouble(d -> d).average().orElse(0.0);

        System.out.printf("--- %s Performance ---\n", agentName);
        System.out.printf("Average reward over all episodes: %.2f\n", avgReward);
        System.out.printf("Average reward over last 100 episodes: %.2f\n\n", last100Avg);
    }

    /**
     * Prints both phases of a learned policy for {@link DoorKeyEnvironment}:
     * <ol>
     *     <li><b>Phase 1 ({@code hasKey = 0}):</b> navigation before acquiring the key (door locked)</li>
     *     <li><b>Phase 2 ({@code hasKey = 1}):</b> navigation after acquiring the key (door unlocked)</li>
     * </ol>
     *
     * <p>Walls ({@code #}) and the goal ({@code G}) are always displayed as landmarks; the key
     * ({@code K}) is marked in Phase 1 (unless explicit pickup requires showing the {@code P}
     * action) and the locked door ({@code D}) is marked in Phase 1 while showing the greedy pass-through
     * arrow in Phase 2.</p>
     *
     * @param agent the trained agent whose Q-table will be inspected
     * @param env   the {@link DoorKeyEnvironment} defining the grid layout and state encoding
     */
    public static void printDoorKeyPolicies(Agent agent, DoorKeyEnvironment env) {
        double[][] qTable = agent.getQTable();
        int rows = env.getGridRows();
        int cols = env.getGridCols();
        String[] actionSymbols = {"↑", "→", "↓", "←", "P"};

        for (int phase = 0; phase <= 1; phase++) {
            boolean hasKey = (phase == 1);
            System.out.printf("--- %s Policy (hasKey = %d: %s) ---%n",
                    agent.getName(), phase, hasKey ? "Door Unlocked -> Goal" : "Seek Key");
            StringBuilder sb = new StringBuilder();
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < cols; c++) {
                    int pos1D = r * cols + c;
                    int stateIdx = DoorKeyEnvironment.encodeState(r, c, hasKey);
                    if (env.getWallPositions1D().contains(pos1D)) {
                        sb.append(" # ");
                    } else if (pos1D == env.getGoalPosition1D()) {
                        sb.append(" G ");
                    } else if (!hasKey && pos1D == env.getDoorPosition1D()) {
                        sb.append(" D ");
                    } else if (!hasKey && pos1D == env.getKeyPosition1D() && !env.isRequireExplicitPickup()) {
                        sb.append(" K ");
                    } else {
                        int bestAction = findBestAction(qTable, stateIdx);
                        sb.append(String.format(" %-2s", actionSymbols[bestAction]));
                    }
                }
                sb.append("\n");
            }
            System.out.println(sb);
        }
    }
}
