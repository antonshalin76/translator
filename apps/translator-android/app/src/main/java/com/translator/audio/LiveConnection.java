package com.translator.audio;

import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;

import org.json.JSONException;
import org.json.JSONObject;

import java.net.ProtocolException;
import java.util.ArrayDeque;
import java.util.concurrent.ThreadLocalRandom;

import okhttp3.HttpUrl;
import okhttp3.Request;
import okhttp3.Response;
import okhttp3.WebSocket;
import okhttp3.WebSocketListener;
import okio.ByteString;

/** One direction owns the audio devices. Only its transport rotates. */
final class LiveConnection extends WebSocketListener {
    interface Listener {
        void ready();
        void content(JSONObject content) throws JSONException;
        void failed(int error);
        default void boundary() {}
    }

    // Retain the original sample count across retries without decoding on the send path.
    record Frame(String wire, int samples) {}
    static final Frame END = new Frame("{\"realtimeInput\":{\"audioStreamEnd\":true}}", 0);
    private static final int SOCKET_LIMIT = 32_768;
    // Three seconds of unsent 16 kHz PCM, including base64 and JSON framing.
    private static final int GAP_LIMIT = 150_000;
    private static final long IDLE_MS = 30_000;
    private final Handler main = new Handler(Looper.getMainLooper());
    private final WebSocket.Factory client;
    private final HttpUrl endpoint;
    private final String setup;
    private final String language;
    private final boolean echo;
    private final BrokerClient.Renewal renewal;
    private final Listener listener;
    private final VadObserver observer;
    private final ArrayDeque<Frame> pending = new ArrayDeque<>();
    private record Staged(JSONObject content, int bytes, boolean turnComplete) {}
    private final ArrayDeque<Staged> nextReply = new ArrayDeque<>();
    private final Runnable renew = this::mint;
    private final Runnable drain = this::checkDrain;
    private final Runnable rotate = this::rotateIfQuiet;
    private final Runnable pump = this::flush;
    private final Runnable timeout = this::timeout;
    private final Runnable handoff = this::handoff;
    private final Runnable stable = this::resetAttempts;
    private WebSocket active;
    private WebSocket opening;
    private WebSocket draining;
    private BrokerClient.PendingMint request;
    private boolean started;
    private boolean closed;
    private boolean scheduled;
    private boolean prepared;
    private boolean writeRejected;
    private boolean streamOpen;
    private boolean rotationDue;
    private boolean mintUncertain;
    private int terminalError = R.string.error_connection;
    private long standbyBy;
    private long lastTail;
    private long stagedAt;
    private int replyBytes;
    private long switchBy = Long.MAX_VALUE;
    private final Runnable missingClose = () -> {
        synchronized (this) {
            if (!closed && writeRejected) fail(R.string.error_connection);
        }
    };
    private int attempts;
    private int warmAttempts;
    private int buffered;
    private long connectedAt;
    private long lastInput;
    private long lastSpeech;

    LiveConnection(WebSocket.Factory client, HttpUrl endpoint, String setup, String language, boolean echo,
                   BrokerClient.Renewal renewal, Listener listener) {
        this(client, endpoint, setup, language, echo, renewal, listener, null);
    }

    LiveConnection(WebSocket.Factory client, HttpUrl endpoint, String setup, String language, boolean echo,
                   BrokerClient.Renewal renewal, Listener listener, VadObserver observer) {
        this.client = client;
        this.endpoint = endpoint;
        this.setup = setup;
        this.language = language;
        this.echo = echo;
        this.renewal = renewal;
        this.listener = listener;
        this.observer = observer;
    }

    synchronized void open(String token) {
        Request upgrade = new Request.Builder().url(endpoint).header("Authorization", "Token " + token).build();
        opening = client.newWebSocket(upgrade, this);
        main.postDelayed(timeout, 15_000);
    }

    @Override public synchronized void onOpen(WebSocket socket, Response response) {
        if (!closed && socket == opening) socket.send(setup); // Failure callback or setup timeout owns refusal.
    }

    @Override public void onMessage(WebSocket socket, ByteString bytes) {
        onMessage(socket, bytes.utf8());
    }

    @Override public synchronized void onMessage(WebSocket socket, String message) {
        if (closed || (socket != opening && socket != active && socket != draining)) return;
        try {
            JSONObject event = new JSONObject(message);
            if (socket == opening && event.has("goAway")) {
                // Even a prepared standby can be retired for maintenance.
                lost(socket, R.string.error_session_ended);
                return;
            }
            if (socket == opening && event.optJSONObject("setupComplete") != null && !prepared) {
                main.removeCallbacks(timeout);
                prepared = true;
                standbyBy = SystemClock.elapsedRealtime() + 15_000;
                handoff();
            }
            if (socket == active && event.has("goAway")) {
                if (renewal == null) fail(R.string.error_session_ended);
                else if (idle() && pending.isEmpty()) {
                    // An idle Zoom track has no turn to finish. Park until new PCM arrives.
                    lost(socket, R.string.error_session_ended);
                    return;
                } else {
                    long remaining = timeLeft(event.optJSONObject("goAway"));
                    switchBy = Math.min(switchBy, SystemClock.elapsedRealtime() + remaining);
                    if (prepared) handoff();
                    else schedule();
                }
            }
            JSONObject content = event.optJSONObject("serverContent");
            if (closed || content == null || socket == opening) return;
            if (observer != null && socket == active && hasInputTranscript(content)) {
                observer.onInputTranscript();
            }
            if (draining == null) listener.content(content);
            else overlap(socket, content, message.length());
        } catch (JSONException | IllegalArgumentException ex) {
            if (socket == draining) finishDrain();
            else fail(R.string.error_protocol);
        }
    }

    private static boolean hasInputTranscript(JSONObject content) {
        JSONObject transcription = content.optJSONObject("inputTranscription");
        return transcription != null && transcription.opt("text") instanceof String text && !text.trim().isEmpty();
    }

    // Both sockets emit 250 ms of PCM even during silence. Playing both clocks grows
    // the queue on every rotation. Keep the old clock until actual replacement speech.
    private void overlap(WebSocket socket, JSONObject content, int bytes) throws JSONException {
        long now = SystemClock.elapsedRealtime();
        JSONObject transcription = content.optJSONObject("outputTranscription");
        JSONObject turn = content.optJSONObject("modelTurn");
        boolean text = transcription != null && !transcription.optString("text").isEmpty();
        boolean interrupted = content.optBoolean("interrupted");
        boolean turnComplete = content.optBoolean("turnComplete");
        boolean complete = turnComplete || content.optBoolean("generationComplete")
                || transcription != null && transcription.optBoolean("finished");
        boolean padding = !interrupted && turn != null && LiveTranslation.padding(turn);
        // Padding and a transcript or completion may share one server event.
        if (padding && (socket != draining || !nextReply.isEmpty())) {
            content.remove("modelTurn");
            turn = null;
            if (!complete && !text) {
                if (socket == draining && now - lastTail >= 500) finishDrain();
                return;
            }
        }
        if (socket == draining) {
            listener.content(content);
            // Text may be final while the corresponding audio is still in flight.
            if (interrupted || turnComplete) {
                lastTail = connectedAt;
                if (!nextReply.isEmpty()) finishDrain();
            } else if (text || !padding && turn != null) {
                lastTail = now;
            }
            return;
        }
        if (interrupted) {
            // Only the unfinished replacement turn is cancelled. Completed turns and
            // the still-playing old voice belong to different utterances.
            while (!nextReply.isEmpty() && !nextReply.getLast().turnComplete()) {
                replyBytes -= nextReply.removeLast().bytes();
            }
            checkDrain();
            return;
        }
        if (nextReply.isEmpty()) {
            if (!text && turn == null) {
                // A completion on an empty replacement has no turn to end here.
                if (!complete) listener.content(content);
                return;
            }
            if (now - lastTail >= 500) finishDrain();
            else stagedAt = now;
        }
        // Keep at most one replacement PCM packet behind the old voice. Releasing
        // a full second of paced audio at once can exhaust the speaker queue.
        if ((turn != null && nextReply.stream().anyMatch(reply -> reply.content().has("modelTurn"))) || nextReply.size() >= 16
                || bytes > GAP_LIMIT - replyBytes) finishDrain();
        if (closed) return;
        if (draining == null) listener.content(content);
        else {
            nextReply.addLast(new Staged(content, bytes, turnComplete));
            replyBytes += bytes;
            if (nextReply.size() == 1) checkDrain();
        }
    }

    private synchronized void checkDrain() {
        if (closed || draining == null) return;
        main.removeCallbacks(drain);
        long deadline = nextReply.isEmpty() ? Math.max(connectedAt + 3000, lastTail + 500) : stagedAt + 1000;
        long wait = Math.min(deadline, connectedAt + 5000) - SystemClock.elapsedRealtime();
        if (wait <= 0) finishDrain();
        else main.postDelayed(drain, wait);
    }

    private static long timeLeft(JSONObject warning) {
        String duration = warning == null ? "" : warning.optString("timeLeft");
        if (!duration.endsWith("s")) return 3000;
        try {
            double seconds = Double.parseDouble(duration.substring(0, duration.length() - 1));
            return Math.max(0, (long) (Math.min(seconds, 15) * 1000) - 500);
        } catch (NumberFormatException ignored) {
            return 3000;
        }
    }

    private synchronized void handoff() {
        main.removeCallbacks(handoff);
        if (closed || !prepared || writeRejected) return;
        long now = SystemClock.elapsedRealtime();
        if (active != null && pending.peekFirst() != END) {
            // Speech may have started during token minting or WebSocket setup.
            // The pump sends queued PCM up to the turn boundary or the hard deadline.
            long pause = pending.isEmpty() ? (streamOpen ? lastSpeech + 1500 - now : 0) : 50;
            long wait = buffered >= GAP_LIMIT / 2 ? 0 : Math.min(Math.min(switchBy, standbyBy) - now, pause);
            if (wait > 0) {
                main.postDelayed(handoff, wait);
                return;
            }
        }
        promote();
    }

    private void promote() {
        prepared = false;
        switchBy = Long.MAX_VALUE;
        main.removeCallbacks(stable);
        main.removeCallbacks(rotate);
        finishDrain();
        if (closed) return;
        boolean switched = active != null;
        if (active != null) {
            draining = active;
            // Allow for a final response already in flight at promotion.
            lastTail = SystemClock.elapsedRealtime();
            if (streamOpen) draining.send(END.wire());
            main.postDelayed(drain, 3000);
        }
        active = opening;
        streamOpen = false;
        opening = null;
        if (switched && observer != null) observer.onBoundary();
        connectedAt = SystemClock.elapsedRealtime();
        main.postDelayed(stable, IDLE_MS);
        rotationDue = false;
        // The constrained connection on POCO has also closed at 599 s without a usable handoff.
        if (renewal != null) main.postDelayed(rotate, ThreadLocalRandom.current().nextInt(510_000, 540_000));
        if (!started) {
            started = true;
            // A successful on-demand setup leaves the full recovery budget.
            attempts = 0;
            listener.ready();
        }
        flush();
    }

    private synchronized void finishDrain() {
        main.removeCallbacks(drain);
        if (draining == null) return;
        draining.cancel();
        draining = null;
        lastTail = 0;
        replyBytes = 0;
        if (!closed) listener.boundary();
        try {
            while (!closed && !nextReply.isEmpty()) listener.content(nextReply.removeFirst().content());
        } catch (JSONException | IllegalArgumentException ex) {
            fail(R.string.error_protocol);
        }
        nextReply.clear();
    }

    private boolean idle() {
        return SystemClock.elapsedRealtime() - Math.max(connectedAt, lastInput) >= IDLE_MS;
    }

    private synchronized void resetAttempts() {
        // Time spent waiting for broker refill or an incomplete upgrade never buys another try.
        if (!closed && active != null && SystemClock.elapsedRealtime() - connectedAt >= IDLE_MS) {
            attempts = warmAttempts = 0;
        }
    }

    private synchronized void rotateIfQuiet() {
        if (closed || active == null) return;
        rotationDue = idle();
        if (rotationDue) return;
        long now = SystemClock.elapsedRealtime();
        if (now - lastSpeech < 2000 && now - connectedAt < 555_000) {
            main.postDelayed(rotate, 500);
        } else {
            schedule();
        }
    }

    private void schedule() {
        if (closed || mintUncertain || writeRejected || scheduled || opening != null || request != null) return;
        if (active != null && warmAttempts >= 3) return;
        if (active == null && attempts >= 3) {
            fail(R.string.error_connection);
            return;
        }
        scheduled = true;
        main.postDelayed(renew, active == null ? 250L * attempts++ : 500L * warmAttempts++);
    }

    private synchronized void mint() {
        scheduled = false;
        if (closed || writeRejected) return;
        request = renewal.mint(language, echo, (call, status, token) -> {
            synchronized (LiveConnection.this) {
                if (closed) return;
                request = null;
                if (status == 200 && token != null && token.startsWith("auth_tokens/")) {
                    open(token);
                } else if (status == BrokerClient.UNREACHABLE) {
                    schedule();
                } else if ((status == 0 || status >= 500) && active != null) {
                    // The broker may have issued a token. Use the working socket until it ends.
                    mintUncertain = true;
                } else {
                    // BrokerClient already handles refill delays. Explicit refusals
                    // end renewal even when the previous connection is still working.
                    fail(BrokerClient.translationError(status, R.string.error_broker));
                }
            }
        });
    }

    private synchronized void timeout() {
        if (opening != null && !prepared) lost(opening, R.string.error_timeout);
    }

    @Override public synchronized void onClosing(WebSocket socket, int code, String reason) {
        // New receiver audio may already have arrived while the idle close was in flight.
        boolean expiredIdle = code == 1008 && reason.contains("client inactivity");
        int error = switch (code) {
            case 1000, 1001, 1006, 1011, 1012, 1013 -> R.string.error_session_ended;
            case 1008 -> expiredIdle ? R.string.error_session_ended : R.string.error_auth;
            default -> R.string.error_protocol;
        };
        lost(socket, socket == opening && !prepared && !started ? R.string.error_auth : error);
    }

    @Override public synchronized void onFailure(WebSocket socket, Throwable error, Response response) {
        int code = response == null ? 0 : response.code();
        lost(socket, switch (code) {
            case 400, 401, 403 -> R.string.error_auth;
            case 429 -> R.string.error_quota;
            // OkHttp represents a non-101 HTTP upgrade (including a 503) as ProtocolException.
            default -> code == 408 || code >= 500 || code == 0 && !(error instanceof ProtocolException)
                    ? R.string.error_connection : R.string.error_protocol;
        });
    }

    private void lost(WebSocket socket, int error) {
        if (closed) return;
        if (socket == draining) {
            finishDrain();
            return;
        }
        if (socket == opening) {
            main.removeCallbacks(timeout);
            main.removeCallbacks(handoff);
            prepared = false;
            opening = null;
        } else if (socket == active) {
            main.removeCallbacks(stable);
            main.removeCallbacks(rotate);
            main.removeCallbacks(missingClose);
            writeRejected = false;
            active = null;
            switchBy = Long.MAX_VALUE;
            if (observer != null) observer.onBoundary();
            finishDrain();
            // finishDrain may just have delivered partial text from the failed socket.
            if (!closed) listener.boundary();
        } else return;
        socket.cancel();
        if (!started || renewal == null || error == R.string.error_auth || error == R.string.error_quota
                || error == R.string.error_protocol) {
            fail(error);
        } else if (mintUncertain) {
            fail(R.string.error_broker);
        } else if (prepared) {
            handoff();
        } else if (!idle() || !pending.isEmpty()) {
            schedule();
        } else if (active != null) {
            rotationDue = true;
        }
    }

    // External media keeps the newest unsent audio across setup and reconnects.
    // Only this stream owns a PCM-only queue, with no turn boundaries to evict.
    synchronized boolean sendPlayback(Frame frame, boolean speech) {
        if (active != null) return send(frame, speech);
        if (closed || frame.wire().length() > GAP_LIMIT) return false;
        while (buffered + frame.wire().length() > GAP_LIMIT) buffered -= pending.removeFirst().wire().length();
        pending.addLast(frame);
        buffered += frame.wire().length();
        lastInput = SystemClock.elapsedRealtime();
        if (speech) lastSpeech = lastInput;
        schedule();
        return !closed;
    }

    // Only frames that OkHttp has never accepted can cross a reconnect.
    boolean send(Frame frame, boolean speech) {
        return send(frame, speech, false);
    }

    synchronized void sourceGap() {
        if (observer != null) observer.onBoundary();
    }

    synchronized boolean send(Frame frame, boolean speech, boolean callerBuffers) {
        if (closed || !started) return false;
        if (frame != END) {
            lastInput = SystemClock.elapsedRealtime();
            if (rotationDue && active != null) {
                rotationDue = false;
                schedule();
            }
        }
        // Zoom keeps the original capture time and expiry policy in its own queue.
        if (callerBuffers) {
            if (active == null) schedule();
            if (active == null || writeRejected || !pending.isEmpty() || active.queueSize() > SOCKET_LIMIT) {
                return false;
            }
            if (!write(frame)) return false;
            if (speech) lastSpeech = lastInput;
            return true;
        }
        if (speech) lastSpeech = lastInput;
        if (prepared && !writeRejected && buffered + frame.wire().length() > GAP_LIMIT) promote();
        if (buffered + frame.wire().length() > GAP_LIMIT) return false;
        pending.addLast(frame);
        buffered += frame.wire().length();
        if (active == null) schedule();
        else if (prepared && !writeRejected && buffered >= GAP_LIMIT / 2) promote();
        else if (pending.size() == 1) flush();
        return !closed;
    }

    private boolean write(Frame frame) {
        boolean ending = frame == END;
        if (ending && !streamOpen) return true;
        if (active.send(frame.wire())) {
            streamOpen = !ending;
            if (observer != null) {
                if (ending) observer.onBoundary();
                else observer.onFrame(frame);
            }
            return true;
        }
        // OkHttp can reject a send just before delivering the close code. Keep socket
        // identity until that callback distinguishes a transport loss from a refusal.
        writeRejected = true;
        main.postDelayed(missingClose, 2000);
        return false;
    }

    private synchronized void flush() {
        main.removeCallbacks(pump);
        while (!closed && !writeRejected && active != null && !pending.isEmpty()) {
            if (prepared && pending.peekFirst() == END) {
                // promote() appends END after accepted PCM even on a backed-up writer.
                promote();
                return;
            }
            if (active.queueSize() > SOCKET_LIMIT) {
                main.postDelayed(pump, 10);
                return;
            }
            if (!write(pending.peekFirst())) return;
            buffered -= pending.removeFirst().wire().length();
        }
    }

    synchronized int sendError() {
        return terminalError;
    }

    // Failures are terminal for the capture. Do not rearm while the owner is
    // still waiting for a failure callback already posted to the main thread.
    synchronized int pausePlayback() {
        if (closed) return terminalError;
        close();
        return mintUncertain ? R.string.error_broker : 0;
    }

    private void fail(int error) {
        if (closed) return;
        terminalError = error;
        close();
        listener.failed(error);
    }

    synchronized void close() {
        if (closed) return;
        closed = true;
        main.removeCallbacksAndMessages(null);
        if (request != null) request.cancel();
        if (opening != null) opening.cancel();
        if (active != null) active.cancel();
        finishDrain();
        pending.clear();
        if (observer != null) observer.close();
    }
}
