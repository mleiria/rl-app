package pt.server;

import org.java_websocket.WebSocket;
import org.java_websocket.handshake.ClientHandshake;
import org.java_websocket.server.WebSocketServer;
import pt.mleiria.core.JacksonUtils;
import pt.rl.mdp.vo.AgentStatus;

import java.io.IOException;
import java.net.InetSocketAddress;

/**
 * Lightweight WebSocket broadcast server that streams JSON-encoded reinforcement learning agent
 * status snapshots to browser-based frontend visualizers (e.g., {@code frontend/*.html}).
 *
 * <p>Operates as a one-way push channel: incoming client messages are ignored, and each call to
 * {@link #sendState(int, int, int, double)} or {@link #sendState(Object)} serializes the payload
 * via {@link JacksonUtils#encode(Object)} and broadcasts it to all connected clients.</p>
 *
 * @see AgentStatus
 * @see pt.runner.MainEvaluator
 */
public class VisualizerServer extends WebSocketServer {

    /**
     * Creates a WebSocket visualizer server bound to the specified local TCP port.
     *
     * @param port the TCP port number on which to listen for browser visualizer connections
     */
    public VisualizerServer(int port) {
        super(new InetSocketAddress(port));
    }

    /**
     * Logs newly connected visualizer clients to standard output.
     *
     * @param conn      the opened client WebSocket connection
     * @param handshake the client's HTTP upgrade handshake metadata
     */
    @Override
    public void onOpen(WebSocket conn, ClientHandshake handshake) {
        System.out.println("Visualizer connected: " + conn.getRemoteSocketAddress());
    }

    /**
     * Logs disconnected visualizer clients to standard output.
     *
     * @param conn   the closed client WebSocket connection
     * @param code   the WebSocket close status code
     * @param reason human-readable close reason, if any
     * @param remote {@code true} if the close was initiated by the remote client
     */
    @Override
    public void onClose(WebSocket conn, int code, String reason, boolean remote) {
        System.out.println("Visualizer disconnected: " + conn.getRemoteSocketAddress());
    }

    /**
     * Handles incoming text messages from clients (no-op; this server only pushes state updates).
     *
     * @param conn    the client WebSocket connection
     * @param message the received text message
     */
    @Override
    public void onMessage(WebSocket conn, String message) {
        // We don't need to receive messages for this simple case
    }

    /**
     * Logs WebSocket transport or server errors by printing their stack trace.
     *
     * @param conn the affected client connection, or {@code null} for server-level errors
     * @param ex   the exception that occurred
     */
    @Override
    public void onError(WebSocket conn, Exception ex) {
        ex.printStackTrace();
    }

    /**
     * Logs a startup confirmation message including the bound port once the server is ready.
     */
    @Override
    public void onStart() {
        System.out.println("Visualizer server started on port " + getPort());
    }

    /**
     * Wraps the given simulation metrics into an {@link AgentStatus} record, encodes it as JSON,
     * and broadcasts it to all connected visualizer clients.
     *
     * @param agentPosition the 1D index of the agent's current position or state
     * @param epoch         the current zero-based episode (epoch) index
     * @param stepCount     the number of steps elapsed in the current episode
     * @param totalReward   the cumulative reward accumulated so far
     */
    public void sendState(int agentPosition, final int epoch, final int stepCount, final double totalReward) {
        // We'll send a simple JSON-like string, e.g., {"agentPosition": 5}
        //String message = String.format("{\"agentPosition\": %d}", agentPosition);
        try {
            broadcast(JacksonUtils.encode(new AgentStatus(agentPosition, epoch, stepCount, totalReward)));
        } catch (IOException e) {
            e.printStackTrace();
        }
    }

    /**
     * Serializes an environment-specific status object (such as
     * {@link pt.rl.mdp.vo.TaxiDriverAgentStatus} or {@link pt.rl.mdp.vo.MouseAgentStatus}) to JSON
     * and broadcasts it to all connected visualizer clients.
     *
     * @param <T>                  the type of the status payload to serialize
     * @param augmentedAgentStatus the status payload object to encode and broadcast
     */
    public <T> void sendState(T augmentedAgentStatus) {
        // We'll send a simple JSON-like string, e.g., {"agentPosition": 5}
        //String message = String.format("{\"agentPosition\": %d}", agentPosition);
        try {
            broadcast(JacksonUtils.encode(augmentedAgentStatus));
        } catch (IOException e) {
            e.printStackTrace();
        }
    }
}
