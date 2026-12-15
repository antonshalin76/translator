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

    function attach(track, entry) {
        if (!speaker || entry.copy) return;
        const copy = track.clone();
        entry.copy = copy;
        const stream = new MediaStream([copy]);
        entry.playback = speaker.playout.createMediaStreamSource(stream);
        entry.gain = speaker.playout.createGain();
        entry.playback.connect(entry.gain).connect(speaker.volume);
        syncPlayers();
        entry.input = speaker.context.createMediaStreamSource(stream);
        entry.input.connect(speaker.tap);
        // The site still owns its track and can disable it. Play our scaled copy only once.
        track.enabled = false;
        Object.defineProperty(track, "enabled", {
            configurable: true,
            get: () => copy.enabled,
            set: value => { copy.enabled = value; }
        });
    }

    function detach(track, entry) {
        if (!entry.copy) return;
        entry.playback?.disconnect();
        entry.gain?.disconnect();
        entry.input?.disconnect();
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
        detach(track, entry);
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

    // A silent graph keeps rendering after an RTP stall. Count packets, not speech energy.
    async function checkReceivers(active) {
        if (speaker !== active) return;
        if (performance.now() - active.lastPacket > 12000) return remoteError();
        if (active.checking) return;
        active.checking = true;
        try {
            await Promise.all([...receivers.values()].map(async entry => {
                const stats = await entry.receiver.getStats();
                if (speaker !== active || !entry.copy) return;
                stats.forEach(report => {
                    if (report.type !== "inbound-rtp" || !report.packetsReceived) return;
                    if (entry.packets !== report.packetsReceived) {
                        entry.packets = report.packetsReceived;
                        active.lastPacket = performance.now();
                    }
                });
            }));
        } catch {
            if (speaker === active) remoteError();
        } finally {
            active.checking = false;
        }
    }

    function listen(percent) {
        if (!receivers.size) return;
        try {
            if (!speaker) {
                const playout = new AudioContext();
                speaker = {playout, pending: false, lastPacket: performance.now()};
                // Keep local playback at the device rate. Only the Gemini tap resamples to 16 kHz.
                const context = speaker.context = new AudioContext({sampleRate: 16000});
                const volume = speaker.volume = playout.createGain();
                volume.gain.value = percent / 100;
                // A document-start script cannot rely on the site allowing a blob AudioWorklet.
                const tap = speaker.tap = context.createScriptProcessor(512, 1, 1);
                volume.connect(playout.destination);
                tap.connect(context.destination); // The output buffer stays silent.
                tap.onaudioprocess = event => {
                    for (const [track, entry] of receivers) {
                        if (track.readyState === "ended" || entry.peer.signalingState === "closed")
                            removeReceiver(track);
                    }
                    if (speaker?.tap !== tap) return;
                    // Page-driven addTrack/removeTrack do not fire MediaStream events.
                    syncPlayers();
                    if (speaker.pending) return;
                    const samples = event.inputBuffer.getChannelData(0);
                    const pcm = new Int16Array(samples.length);
                    for (let i = 0; i < pcm.length; i++)
                        pcm[i] = Math.max(-32768, Math.min(32767, Math.round(samples[i] * 32768)));
                    speaker.pending = true;
                    port.postMessage(pcm.buffer);
                };
                for (const [track, entry] of receivers) attach(track, entry);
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
                    try { attach(track, entry); } catch { remoteError(); }
                }
                for (const [track, entry] of receivers) {
                    if (entry.peer === peer && !active.has(track)) removeReceiver(track);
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
            if (speaker) speaker.pending = false;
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
