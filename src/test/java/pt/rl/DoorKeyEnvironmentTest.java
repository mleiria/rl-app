package pt.rl;

import org.junit.jupiter.api.Test;
import pt.rl.mdp.agent.Agent;
import pt.rl.mdp.agent.QLearningAgent;
import pt.rl.mdp.agent.SARSAAgent;
import pt.rl.mdp.env.DoorKeyEnvironment;
import pt.rl.mdp.utils.PrintUtils;
import pt.rl.mdp.vo.AgentResult;
import pt.rl.mdp.vo.StepResult;
import pt.runner.MainEvaluator;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Unit and convergence tests for {@link DoorKeyEnvironment}.
 */
public class DoorKeyEnvironmentTest {

    @Test
    public void stateEncodingMatchesFormula() {
        DoorKeyEnvironment env = new DoorKeyEnvironment();
        assertEquals(72, env.getNumStates());
        assertEquals(4, env.getNumActions());
        assertEquals(0, env.reset());

        assertEquals(0, DoorKeyEnvironment.encodeState(0, 0, false));
        assertEquals(1, DoorKeyEnvironment.encodeState(0, 0, true));
        assertEquals((4 * 6 + 1) * 2, DoorKeyEnvironment.encodeState(4, 1, false));
        assertEquals((4 * 6 + 1) * 2 + 1, DoorKeyEnvironment.encodeState(4, 1, true));
        assertEquals((5 * 6 + 5) * 2 + 1, DoorKeyEnvironment.encodeState(5, 5, true));
    }

    @Test
    public void wallAndLockedDoorBlockMovementUntilKeyIsAcquired() {
        DoorKeyEnvironment env = new DoorKeyEnvironment();

        // Move right from (0,0) -> (0,1) -> (0,2), then attempt to enter wall at (0,3)
        env.step(DoorKeyEnvironment.ACTION_RIGHT);
        env.step(DoorKeyEnvironment.ACTION_RIGHT);
        StepResult wallHit = env.step(DoorKeyEnvironment.ACTION_RIGHT);
        assertEquals(0, env.getAgentRow());
        assertEquals(2, env.getAgentCol());
        assertEquals(-1.0, wallHit.reward());
        assertFalse(wallHit.done());

        // Move down to (2,2) adjacent to locked door at (2,3), then try to walk through door
        env.step(DoorKeyEnvironment.ACTION_DOWN);
        env.step(DoorKeyEnvironment.ACTION_DOWN);
        assertEquals(2, env.getAgentRow());
        assertEquals(2, env.getAgentCol());

        StepResult lockedDoorHit = env.step(DoorKeyEnvironment.ACTION_RIGHT);
        assertEquals(2, env.getAgentRow());
        assertEquals(2, env.getAgentCol());
        assertFalse(env.hasKey());
        assertEquals(DoorKeyEnvironment.encodeState(2, 2, false), lockedDoorHit.nextState());
        assertEquals(-1.0, lockedDoorHit.reward());
        assertFalse(lockedDoorHit.done());
    }

    @Test
    public void optimalPathAutoPickupModeSucceedsIn14Steps() {
        DoorKeyEnvironment env = new DoorKeyEnvironment();

        // Path: (0,0) -> (4,1) [5 steps: D,D,D,D,R] -> (2,3) [4 steps: U,U,R,R] -> (5,5) [5 steps: R,R,D,D,D]
        int[] actions = {
                DoorKeyEnvironment.ACTION_DOWN, DoorKeyEnvironment.ACTION_DOWN,
                DoorKeyEnvironment.ACTION_DOWN, DoorKeyEnvironment.ACTION_DOWN,
                DoorKeyEnvironment.ACTION_RIGHT, // steps onto key at (4,1) -> hasKey = true
                DoorKeyEnvironment.ACTION_UP, DoorKeyEnvironment.ACTION_UP,
                DoorKeyEnvironment.ACTION_RIGHT, DoorKeyEnvironment.ACTION_RIGHT, // passes through door at (2,3)
                DoorKeyEnvironment.ACTION_RIGHT, DoorKeyEnvironment.ACTION_RIGHT,
                DoorKeyEnvironment.ACTION_DOWN, DoorKeyEnvironment.ACTION_DOWN,
                DoorKeyEnvironment.ACTION_DOWN // reaches goal at (5,5)
        };

        double totalReward = 0.0;
        StepResult last = null;
        for (int i = 0; i < actions.length; i++) {
            last = env.step(actions[i]);
            totalReward += last.reward();
            if (i < actions.length - 1) {
                assertFalse(last.done());
                assertEquals(-1.0, last.reward());
            }
            if (i == 4) {
                assertTrue(env.hasKey(), "Key should be picked up automatically at (4,1)");
            }
        }

        assertNotNull(last);
        assertTrue(last.done());
        assertEquals(10.0, last.reward());
        assertEquals(-3.0, totalReward, 1e-9);
        assertEquals(DoorKeyEnvironment.encodeState(5, 5, true), last.nextState());
    }

    @Test
    public void explicitPickupModeRequiresPickupActionOnKeyTile() {
        DoorKeyEnvironment env = new DoorKeyEnvironment(true);
        assertEquals(5, env.getNumActions());

        // Move to key at (4,1)
        env.step(DoorKeyEnvironment.ACTION_DOWN);
        env.step(DoorKeyEnvironment.ACTION_DOWN);
        env.step(DoorKeyEnvironment.ACTION_DOWN);
        env.step(DoorKeyEnvironment.ACTION_DOWN);
        env.step(DoorKeyEnvironment.ACTION_RIGHT);

        // Standing on key should NOT auto-pick up in explicit mode
        assertFalse(env.hasKey());

        // Explicit pickup flips hasKey to true
        StepResult pickup = env.step(DoorKeyEnvironment.ACTION_PICKUP);
        assertTrue(env.hasKey());
        assertEquals(DoorKeyEnvironment.encodeState(4, 1, true), pickup.nextState());
        assertEquals(-1.0, pickup.reward());
        assertFalse(pickup.done());
    }

    @Test
    public void invalidActionThrowsIllegalArgumentException() {
        DoorKeyEnvironment autoEnv = new DoorKeyEnvironment(false);
        assertThrows(IllegalArgumentException.class, () -> autoEnv.step(-1));
        assertThrows(IllegalArgumentException.class, () -> autoEnv.step(4));
    }

    @Test
    public void qLearningAndSarsaConvergeToOptimalDoorKeyPolicy() throws InterruptedException {
        DoorKeyEnvironment env = new DoorKeyEnvironment();

        Agent qAgent = new QLearningAgent(env.getNumStates(), env.getNumActions());
        AgentResult qResult = MainEvaluator.trainAgent(qAgent, env, 1500);
        assertEquals(1500, qResult.episodeRewards().size());
        assertGreedySolvesOptimally(env, qAgent.getQTable(), 14);
        PrintUtils.printDoorKeyPolicies(qAgent, env);

        Agent sarsaAgent = new SARSAAgent(env.getNumStates(), env.getNumActions());
        AgentResult sarsaResult = MainEvaluator.trainAgent(sarsaAgent, env, 2000);
        assertEquals(2000, sarsaResult.episodeRewards().size());
        assertGreedySolvesOptimally(env, sarsaAgent.getQTable(), 14);
    }

    private static void assertGreedySolvesOptimally(DoorKeyEnvironment env, double[][] qTable, int expectedOptimalSteps) {
        int state = env.reset();
        boolean done = false;
        int steps = 0;
        double totalReward = 0.0;

        while (!done && steps < 50) {
            int action = MainEvaluator.getBestAction(qTable, state);
            StepResult result = env.step(action);
            state = result.nextState();
            totalReward += result.reward();
            done = result.done();
            steps++;
        }

        assertTrue(done, "Greedy policy failed to reach the goal within 50 steps");
        assertTrue(env.hasKey(), "Agent must have acquired the key to reach the goal");
        assertEquals(expectedOptimalSteps, steps, "Expected optimal 14-step path");
        assertEquals(-3.0, totalReward, 1e-9);
    }
}
