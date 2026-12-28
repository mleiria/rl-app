package pt.rl;

import org.junit.jupiter.api.Test;
import pt.rl.mdp.agent.Agent;
import pt.rl.mdp.agent.BoltzmannAgent;
import pt.rl.mdp.agent.QLearningAgent;
import pt.rl.mdp.env.FourRoomsEnvironment;
import pt.rl.mdp.env.FourRoomsEnvironment.RewardMode;
import pt.rl.mdp.utils.PrintUtils;
import pt.rl.mdp.vo.StepResult;
import pt.runner.MainEvaluator;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Unit and exploration-convergence tests for {@link FourRoomsEnvironment}.
 */
public class FourRoomsEnvironmentTest {

    @Test
    public void gridGeometryMatchesClassicFourRooms() {
        FourRoomsEnvironment env = new FourRoomsEnvironment();
        assertEquals(11, env.getGridRows());
        assertEquals(11, env.getGridCols());
        assertEquals(121, env.getNumStates());
        assertEquals(4, env.getNumActions());
        assertEquals(17, env.getWallStates().size());
        assertEquals(104, env.getNumNavigableStates());
        assertEquals(4, env.getDoorwayStates().size());
        assertEquals(RewardMode.SPARSE, env.getRewardMode());

        // Doorways must never overlap walls
        for (int doorway : env.getDoorwayStates()) {
            assertFalse(env.getWallStates().contains(doorway));
        }
    }

    @Test
    public void wallsAndBoundariesBlockMovement() {
        FourRoomsEnvironment env = new FourRoomsEnvironment();
        assertEquals(0, env.reset());

        // Top and left boundaries clamp at (0, 0)
        assertEquals(0, env.step(FourRoomsEnvironment.ACTION_UP).nextState());
        assertEquals(0, env.step(FourRoomsEnvironment.ACTION_LEFT).nextState());

        // Move right to (0, 4) adjacent to vertical dividing wall at (0, 5)
        for (int i = 0; i < 4; i++) {
            env.step(FourRoomsEnvironment.ACTION_RIGHT);
        }
        StepResult wallHit = env.step(FourRoomsEnvironment.ACTION_RIGHT);
        assertEquals(4, wallHit.nextState(), "Agent should be blocked by wall at (0, 5)");
        assertEquals(0.0, wallHit.reward());
        assertFalse(wallHit.done());

        // Move down to (2, 4) and pass through the upper doorway at (2, 5)
        env.step(FourRoomsEnvironment.ACTION_DOWN);
        env.step(FourRoomsEnvironment.ACTION_DOWN);
        StepResult throughDoorway = env.step(FourRoomsEnvironment.ACTION_RIGHT);
        assertEquals(2 * 11 + 5, throughDoorway.nextState());
        assertFalse(throughDoorway.done());
    }

    @Test
    public void optimal20StepPathsWorkInBothRewardModes() {
        // Route A via Top-Right doorways (2,5) and (6,8):
        // (0,0) -2D-> (2,0) -5R-> (2,5) -3R-> (2,8) -4D-> (6,8) -4D-> (10,8) -2R-> (10,10) = 20 steps
        int[] routeTopRight = {
                2, 2,
                1, 1, 1, 1, 1,
                1, 1, 1,
                2, 2, 2, 2,
                2, 2, 2, 2,
                1, 1
        };
        // Route B via Bottom-Left doorways (5,1) and (9,5):
        // (0,0) -1R-> (0,1) -5D-> (5,1) -4D-> (9,1) -4R-> (9,5) -5R-> (9,10) -1D-> (10,10) = 20 steps
        int[] routeBottomLeft = {
                1,
                2, 2, 2, 2, 2,
                2, 2, 2, 2,
                1, 1, 1, 1,
                1, 1, 1, 1, 1,
                2
        };

        FourRoomsEnvironment sparseEnv = new FourRoomsEnvironment(RewardMode.SPARSE);
        double sparseTotal = executeTrajectory(sparseEnv, routeTopRight);
        assertEquals(1.0, sparseTotal, 1e-9);

        FourRoomsEnvironment penaltyEnv = new FourRoomsEnvironment(RewardMode.STEP_PENALTY);
        double penaltyTotal = executeTrajectory(penaltyEnv, routeBottomLeft);
        assertEquals(-20.0, penaltyTotal, 1e-9);
    }

    @Test
    public void invalidActionAndNullRewardModeThrow() {
        assertThrows(IllegalArgumentException.class, () -> new FourRoomsEnvironment(null));
        FourRoomsEnvironment env = new FourRoomsEnvironment();
        assertThrows(IllegalArgumentException.class, () -> env.step(-1));
        assertThrows(IllegalArgumentException.class, () -> env.step(4));
    }

    @Test
    public void optimisticInitializationAndBoltzmannSolveSparseFourRooms() throws InterruptedException {
        FourRoomsEnvironment env = new FourRoomsEnvironment(RewardMode.SPARSE);

        // 1. Optimistic Initialization Q-Learning (Q_0 = 2.0 > max return 1.0)
        Agent optimisticQ = new QLearningAgent(env.getNumStates(), env.getNumActions(), 2.0);
        MainEvaluator.trainAgent(optimisticQ, env, 1500);
        int optSteps = evaluateGreedySteps(env, optimisticQ.getQTable());
        assertEquals(20, optSteps, "Optimistic Q-Learning should find an optimal 20-step path");
        PrintUtils.printGridPolicy(optimisticQ, env);

        // 2. Boltzmann Exploration (softmax with temperature decay)
        Agent boltzmannQ = new BoltzmannAgent("BOLTZMANN", env.getNumStates(), env.getNumActions(), 0.5, 0.99, 0.1);
        MainEvaluator.trainAgent(boltzmannQ, env, 2000);
        int boltzSteps = evaluateGreedySteps(env, boltzmannQ.getQTable());
        assertEquals(20, boltzSteps, "Boltzmann Q-Learning should find an optimal 20-step path");

        // 3. Standard Q-Learning on STEP_PENALTY (-1 per step)
        FourRoomsEnvironment penaltyEnv = new FourRoomsEnvironment(RewardMode.STEP_PENALTY);
        Agent standardQ = new QLearningAgent(penaltyEnv.getNumStates(), penaltyEnv.getNumActions());
        MainEvaluator.trainAgent(standardQ, penaltyEnv, 1500);
        int penaltySteps = evaluateGreedySteps(penaltyEnv, standardQ.getQTable());
        assertEquals(20, penaltySteps, "Standard Q-Learning on step-penalty Four Rooms should find a 20-step path");
    }

    private static double executeTrajectory(FourRoomsEnvironment env, int[] actions) {
        env.reset();
        double total = 0.0;
        StepResult last = null;
        for (int i = 0; i < actions.length; i++) {
            last = env.step(actions[i]);
            total += last.reward();
            if (i < actions.length - 1) {
                assertFalse(last.done());
            }
        }
        assertNotNull(last);
        assertTrue(last.done());
        assertEquals(env.getGoalState(), last.nextState());
        return total;
    }

    private static int evaluateGreedySteps(FourRoomsEnvironment env, double[][] qTable) {
        int state = env.reset();
        boolean done = false;
        int steps = 0;
        while (!done && steps < 100) {
            int action = MainEvaluator.getBestAction(qTable, state);
            StepResult result = env.step(action);
            state = result.nextState();
            done = result.done();
            steps++;
        }
        assertTrue(done, "Greedy policy failed to reach Four Rooms goal within 100 steps");
        return steps;
    }
}
