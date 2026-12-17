(() => {
    "use strict";
    if (window !== window.top) return;

    if (location.hostname === "web.whatsapp.com") {
        // WhatsApp's desktop layout clips the phone pairing button with a phone-width viewport.
        document.addEventListener("DOMContentLoaded", () => {
            const viewport = document.querySelector('meta[name="viewport"]');
            if (viewport) viewport.content = "width=1024, user-scalable=yes";
        }, {once: true});
    }

    const port = window.translatorMicrophone;
    if (!port || !navigator.mediaDevices || !window.RTCPeerConnection || !window.AudioContext) {
        port?.postMessage("unsupported");
        return;
    }

    let source;
    let pending;
    let rate = 0;
    let nextTime = 0;
    let timer;
    let pulling = false;
    const scheduled = new Set();

    // Only WebRTC receivers enter this graph. The sender, local playback and microphone never do.
    const receivers = new Map();
    let speaker;

    // Some clients use a detached new Audio(). Respect their player controls on the
    // original sound only, even when several elements render the same remote track.
    const players = new Set();
    function syncPlayers() {
        if (!speaker) return;
        for (const entry of receivers.values()) entry.level = 0;
        for (const ref of players) {
            const player = ref.deref();
            if (!player) {
                players.delete(ref);
                continue;
            }
            const level = player.muted || player.paused || player.ended ? 0 : Math.fround(player.volume);
            for (const track of player.srcObject.getAudioTracks()) {
                const entry = receivers.get(track);
                if (!entry) continue;
                entry.hasPlayer = true;
                entry.level = Math.max(entry.level, level);
            }
        }
        for (const entry of receivers.values()) {
            if (entry.gain && entry.hasPlayer && entry.gain.gain.value !== entry.level)
                entry.gain.gain.value = entry.level;
        }
    }

    const media = HTMLMediaElement.prototype;
    const src = Object.getOwnPropertyDescriptor(media, "srcObject");
    Object.defineProperty(media, "srcObject", {
        ...src,
        set(stream) {
            src.set.call(this, stream);
            for (const ref of players) {
                if (!ref.deref() || ref.deref() === this) players.delete(ref);
            }
            if (stream instanceof MediaStream) players.add(new WeakRef(this));
            syncPlayers();
        }
    });

    // One independent credit per tap. A slow receiver cannot stall its neighbours.
    function sendNext(tap) {
        if (!tap.pending && tap.queue.length) {
            tap.pending = true;
            port.postMessage(tap.queue.shift());
            if (speaker.idleSince !== undefined) speaker.idleSince = performance.now();
        }
    }

    function makeTap(owner) {
        const active = speaker;
        const {context, epoch} = active;
        // A document-start script cannot rely on the site allowing a blob AudioWorklet.
        const tap = owner.tap = context.createScriptProcessor(512, 1, 1);
        tap.queue = [];
        tap.connect(context.destination); // Its output stays silent.
        tap.onaudioprocess = event => {
            if (active !== speaker || owner.tap !== tap) return;
            for (const [track, entry] of receivers) {
                if (track.readyState === "ended" || entry.peer.signalingState === "closed")
                    removeReceiver(track);
            }
            if (active !== speaker || owner.tap !== tap) return;
            syncPlayers();
            const samples = event.inputBuffer.getChannelData(0);
            if (epoch) {
                // A short reply can start and finish between two getStats polls.
                if (samples.some(sample => Math.abs(sample) >= 1 / 32768)) {
                    owner.lastPacket = active.lastPacket = performance.now();
                    if (tap.waiting) owner.checking = null;
                    tap.waiting = false;
                } else if (tap.waiting) return;
            }
            const buffer = new ArrayBuffer(samples.length * 2 + (epoch ? 8 : 0));
            if (epoch) {
                // Allocate on first emission, never reuse an ID inside this capture.
                if (!tap.id) tap.id = ++active.sequence;
                const header = new DataView(buffer);
                header.setInt32(0, epoch);
                header.setInt32(4, tap.id);
            }
            const pcm = new Int16Array(buffer, epoch ? 8 : 0);
            for (let i = 0; i < pcm.length; i++)
                pcm[i] = Math.max(-32768, Math.min(32767, Math.round(samples[i] * 32768)));
            if (tap.queue.length === 6) tap.queue.shift();
            tap.queue.push(buffer);
            sendNext(tap);
        };
        return tap;
    }

    function attach(track, entry) {
        if (!speaker || entry.copy) return;
        if (speaker.epoch && receivers.size > 3) {
            port.postMessage("receiver-limit:" + speaker.epoch);
            stopListening();
            return;
        }
        const copy = track.clone();
        entry.copy = copy;
        const stream = new MediaStream([copy]);
        entry.playback = speaker.playout.createMediaStreamSource(stream);
        entry.gain = speaker.playout.createGain();
        entry.playback.connect(entry.gain).connect(speaker.volume);
        syncPlayers();
        entry.input = speaker.context.createMediaStreamSource(stream);
        entry.lastPacket = performance.now();
        entry.packets = 0;
        entry.input.connect(speaker.epoch ? makeTap(entry) : speaker.tap);
        // The site still owns its track and can disable it. Play our scaled copy only once.
        track.enabled = false;
        Object.defineProperty(track, "enabled", {
            configurable: true,
            get: () => copy.enabled,
            set: value => { copy.enabled = value; }
        });
    }

    // Retire the session and its credits. Keep the local tap listening for the first returning frame.
    function retire(entry) {
        const tap = entry.tap;
        entry.checking = null;
        if (tap.id) {
            const end = new DataView(new ArrayBuffer(8));
            end.setInt32(0, speaker.epoch);
            end.setInt32(4, tap.id);
            port.postMessage(end.buffer);
        }
        tap.waiting = true;
        entry.packets = undefined;
        tap.queue.length = 0;
        tap.pending = false;
        tap.id = undefined;
    }

    function detach(track, entry, notify = false) {
        if (!entry.copy) return;
        entry.playback?.disconnect();
        entry.gain?.disconnect();
        entry.checking = null;
        entry.input?.disconnect();
        if (entry.tap) {
            if (notify) retire(entry);
            entry.tap.onaudioprocess = null;
            entry.tap.disconnect();
            entry.tap = null;
        }
        delete track.enabled;
        track.enabled = entry.copy.enabled;
        entry.copy.stop();
        entry.copy = entry.input = entry.playback = entry.gain = null;
    }

    function stopListening() {
        if (!speaker) return;
        clearInterval(speaker.watch);
        if (speaker.tap) speaker.tap.onaudioprocess = null;
        for (const [track, entry] of receivers) detach(track, entry);
        speaker.context?.close();
        speaker.playout.close();
        speaker = null;
    }

    function removeReceiver(track) {
        const entry = receivers.get(track);
        if (!entry) return;
        track.removeEventListener("ended", entry.ended);
        detach(track, entry, true);
        receivers.delete(track);
        if (!receivers.size) {
            stopListening();
            port.postMessage("remote-end");
        }
    }

    function remoteError() {
        stopListening();
        port.postMessage("remote-error");
    }

    // A stalled graph can keep rendering zeros. RTP also distinguishes live silence from a stall.
    function checkReceivers(active) {
        if (speaker !== active) return;
        const now = performance.now();
        const cutoff = now - 12000;
        if (active.lastPacket < cutoff) return remoteError();
        let wasWaiting = false, waiting = false;
        for (const entry of receivers.values()) {
            if (entry.tap?.waiting) wasWaiting = true;
            if (entry.tap && !entry.tap.waiting && entry.lastPacket < cutoff) retire(entry);
            if (entry.tap?.waiting) waiting = true;
            if (!entry.checking) checkPackets(active, entry);
        }
        // A retired tap suppresses silent PCM. Stats alone cannot keep a broken renderer alive.
        if (active.epoch && waiting) {
            if (!wasWaiting) active.idleSince = now;
            if (active.idleSince >= cutoff) port.postMessage("receiver-idle:" + active.epoch);
        } else active.idleSince = undefined;
    }

    async function checkPackets(active, entry) {
        const check = entry.checking = Symbol();
        try {
            const stats = await entry.receiver.getStats();
            if (entry.checking !== check) return;
            stats.forEach(report => {
                if (report.type !== "inbound-rtp" || !report.packetsReceived) return;
                // The first observation after a stalled read may predate retirement.
                if (entry.packets === undefined) {
                    entry.packets = report.packetsReceived;
                    return;
                }
                if (entry.packets !== report.packetsReceived) {
                    entry.packets = report.packetsReceived;
                    active.lastPacket = entry.lastPacket = performance.now();
                    if (entry.tap) entry.tap.waiting = false;
                }
            });
        } catch {
            // In separate mode the packet watchdog still covers the remaining tracks.
            if (entry.checking === check && !active.epoch) remoteError();
        } finally {
            if (entry.checking === check) entry.checking = null;
        }
    }

    function listen(percent, epoch = 0) {
        if (!receivers.size) return;
        try {
            if (speaker && speaker.epoch !== epoch) stopListening();
            if (!speaker) {
                const playout = new AudioContext();
                speaker = {playout, epoch, sequence: 0, lastPacket: performance.now()};
                // Keep local playback at the device rate. Only the Gemini tap resamples to 16 kHz.
                const context = speaker.context = new AudioContext({sampleRate: 16000});
                const volume = speaker.volume = playout.createGain();
                volume.gain.value = percent / 100;
                volume.connect(playout.destination);
                if (!epoch) makeTap(speaker);
                for (const [track, entry] of receivers) attach(track, entry);
                if (!speaker) return;
                speaker.watch = setInterval(checkReceivers, 2000, speaker);
                Promise.all([context.resume(), playout.resume()]).catch(() => {
                    if (speaker?.context === context) remoteError();
                });
            }
            speaker.volume.gain.value = percent / 100;
        } catch {
            remoteError();
        }
    }

    window.RTCPeerConnection = new Proxy(window.RTCPeerConnection, {
        construct(target, args, ctor) {
            const peer = Reflect.construct(target, args, ctor);
            const syncReceivers = () => {
                const closed = peer.signalingState === "closed" || peer.connectionState === "failed";
                if (!closed && peer.signalingState !== "stable") return;
                // A renegotiation can leave a live but inactive receiver. Conversely an
                // ICE restart can restore the same track without firing another track event.
                const active = new Set();
                for (const {receiver, currentDirection} of closed ? [] : peer.getTransceivers()) {
                    const track = receiver.track;
                    if (track.kind !== "audio" || track.readyState !== "live"
                            || (currentDirection !== "recvonly" && currentDirection !== "sendrecv")) continue;
                    active.add(track);
                    if (receivers.has(track)) continue;
                    const entry = {peer, receiver, ended: () => removeReceiver(track)};
                    receivers.set(track, entry);
                    track.addEventListener("ended", entry.ended);
                    if (receivers.size === 1) port.postMessage("remote-start");
                }
                for (const [track, entry] of receivers) {
                    if (entry.peer === peer && !active.has(track)) removeReceiver(track);
                }
                // Count the final set, including when renegotiation replaces one of three tracks.
                for (const track of active) {
                    try { attach(track, receivers.get(track)); } catch { remoteError(); }
                }
            };
            const closePeer = peer.close.bind(peer);
            peer.close = () => { closePeer(); syncReceivers(); };
            peer.addEventListener("signalingstatechange", syncReceivers);
            peer.addEventListener("connectionstatechange", syncReceivers);
            return peer;
        }
    });

    function flush(resetPull = true) {
        clearTimeout(timer);
        if (resetPull) pulling = false;
        for (const node of scheduled) node.stop();
        scheduled.clear();
        nextTime = 0;
        rate = 0;
    }

    function close() {
        flush();
        if (pending) {
            pending.reject(new DOMException("Microphone unavailable", "NotAllowedError"));
            pending = null;
        }
        if (source) {
            source.stopTrack();
            source.context.close();
            source = null;
        }
        port.postMessage("close");
    }

    function pull() {
        if (source && rate && source.track.enabled && !pulling) {
            pulling = true;
            port.postMessage("pull");
        }
    }

    function pullAfter(delay) {
        clearTimeout(timer);
        timer = setTimeout(pull, delay);
    }

    function schedule(bytes) {
        const {context, destination} = source;
        const samples = new Int16Array(bytes);
        const buffer = context.createBuffer(1, samples.length, rate);
        const floats = buffer.getChannelData(0);
        for (let i = 0; i < samples.length; i++) floats[i] = samples[i] / 32768;
        const node = context.createBufferSource();
        node.buffer = buffer;
        node.connect(destination);
        node.onended = () => scheduled.delete(node);
        scheduled.add(node);
        const now = context.currentTime;
        if (nextTime < now) nextTime = now + 0.04;
        node.start(nextTime);
        nextTime += buffer.duration;
        pullAfter(Math.max(0, (nextTime - now - 0.10) * 1000));
    }

    port.onmessage = ({data}) => {
        if (data === "listen-off") {
            stopListening();
        } else if (data === "listen-next") {
            if (speaker?.tap) {
                speaker.tap.pending = false;
                sendNext(speaker.tap);
            }
        } else if (typeof data === "string" && data.startsWith("listen-next:")) {
            const [, epoch, id] = data.split(":");
            if (speaker?.epoch !== Number(epoch)) return;
            for (const entry of receivers.values()) {
                if (entry.tap?.id !== Number(id)) continue;
                entry.tap.pending = false;
                sendNext(entry.tap);
            }
        } else if (typeof data === "string" && data.startsWith("receivers:")) {
            const [, epoch, percent] = data.split(":");
            listen(Number(percent), Number(epoch));
        } else if (typeof data === "string" && data.startsWith("listen:")) {
            listen(Number(data.slice(7)));
        } else if (data === "deny") {
            close();
        } else if (data === "accept" && pending) {
            pending.resolve(source.destination.stream);
            pending = null;
        } else if (data === "clear") {
            flush();
        } else if (source && (data === "original" || data === "translated")) {
            // An interrupted turn can already have a pending pull in the native queue.
            flush(false);
            rate = data === "original" ? 16000 : 24000;
            const {context, track} = source;
            if (context.state === "running") pull();
            else context.resume().then(pull, () => track.stop());
        } else if (source && rate && source.track.enabled) {
            pulling = false;
            if (data === "empty") pullAfter(12);
            else if (data instanceof ArrayBuffer) schedule(data);
        }
    };

    // Meet chooses its audio-only permission flow from the available input devices.
    const devices = navigator.mediaDevices;
    const enumerate = devices.enumerateDevices.bind(devices);
    devices.enumerateDevices = async () => (await enumerate()).filter(device => device.kind !== "videoinput");

    // Only the outgoing audio track is synthetic. Android owns the physical microphone.
    devices.getUserMedia = async constraints => {
        if (!constraints?.audio || constraints.video) {
            throw new DOMException("Audio only", "NotFoundError");
        }
        if (source) throw new DOMException("Microphone in use", "NotReadableError");
        const context = new AudioContext();
        const destination = context.createMediaStreamDestination();
        const [track] = destination.stream.getAudioTracks();
        const stopTrack = track.stop.bind(track);
        source = {context, destination, track, stopTrack};
        const enabled = Object.getOwnPropertyDescriptor(MediaStreamTrack.prototype, "enabled");
        Object.defineProperty(track, "enabled", {
            get: () => enabled.get.call(track),
            set(value) {
                const previous = track.enabled;
                enabled.set.call(track, value);
                if (track.enabled === previous || source?.track !== track) return;
                flush();
                port.postMessage(track.enabled ? "unmute" : "mute");
            }
        });
        track.stop = () => {
            if (source?.track === track) close();
        };
        track.addEventListener("ended", track.stop);
        try {
            await context.resume();
        } catch (error) {
            track.stop();
            throw error;
        }
        if (source?.track !== track) throw new DOMException("Capture ended", "AbortError");
        return new Promise((resolve, reject) => {
            pending = {resolve, reject};
            port.postMessage("open");
        });
    };
    window.addEventListener("pagehide", () => {
        for (const track of receivers.keys()) removeReceiver(track);
        close();
    });
    port.postMessage("ready");
})();
