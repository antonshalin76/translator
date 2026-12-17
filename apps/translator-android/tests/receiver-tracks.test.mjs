import assert from "node:assert/strict";
import {getEventListeners} from "node:events";
import {readFileSync} from "node:fs";
import test from "node:test";
import {runInNewContext} from "node:vm";

const script = readFileSync(new URL("../app/src/main/assets/call-microphone.js", import.meta.url), "utf8");

function call(mode, count = 2) {
    let now = 0, tick;
    const processors = [], sent = [], samples = [], idle = [];
    const port = {postMessage: data => {
        if (typeof data === "string" && data.startsWith("receiver-idle:")) return idle.push(data);
        if (typeof data === "string") sent.push(data);
        else {
            const header = new DataView(data);
            assert.equal(header.getInt32(0), 7);
            sent.push([data.byteLength, header.getInt32(4)]);
            if (data.byteLength > 8) samples.push(new Int16Array(data, 8)[0]);
        }
    }};
    class Track extends EventTarget {
        kind = "audio";
        readyState = "live";
        raw = true;
        get enabled() { return this.raw; }
        set enabled(value) { this.raw = value; }
        clone() { return new Track(); }
        stop() { this.readyState = "ended"; }
    }
    const receivers = Array.from({length: count}, () => ({
        track: new Track(), packets: 10,
        async getStats() { return [{type: "inbound-rtp", packetsReceived: this.packets}]; }
    }));
    class Node {
        gain = {};
        connect(target) { return target; }
        disconnect() {}
    }
    const sandbox = {
        translatorMicrophone: port, location: {}, addEventListener() {},
        navigator: {mediaDevices: {enumerateDevices() {}}},
        performance: {now: () => now},
        setInterval(fn, ms, active) {
            tick = async (elapsed = ms) => {
                now += elapsed;
                fn(active);
                await new Promise(setImmediate);
            };
        },
        clearInterval() {},
        HTMLMediaElement: class { set srcObject(value) {} }, MediaStream: class {},
        RTCPeerConnection: class extends EventTarget {
            signalingState = "stable";
            getTransceivers() { return receivers.map(receiver => ({receiver, currentDirection: "recvonly"})); }
            close() {}
        },
        AudioContext: class {
            createGain() { return new Node(); }
            createMediaStreamSource() { return new Node(); }
            createScriptProcessor() { const tap = new Node(); processors.push(tap); return tap; }
            resume() {}
            close() {}
        }
    };
    sandbox.window = sandbox.top = sandbox;
    runInNewContext(script, sandbox);
    new sandbox.RTCPeerConnection().dispatchEvent(new Event("signalingstatechange"));
    const command = data => port.onmessage({data});
    command(mode);
    sent.length = 0;
    const emit = (i, value = 0) => processors[i].onaudioprocess({
        inputBuffer: {getChannelData: () => new Float32Array(512).fill(value)}
    });
    return {receivers, processors, command, tick, sent, emit, samples, idle, advance: ms => { now += ms; }};
}

test("a stalled receiver ends once and resumes with fresh credit while its sibling continues", async () => {
    const {receivers: [a, b], processors, command, tick, sent, emit} = call("receivers:7:0");
    emit(0); emit(0); emit(1);
    for (let i = 0; i < 10; i++) { b.packets++; await tick(); }
    assert.deepEqual(sent, [[1032, 1], [1032, 2], [8, 1]]);
    assert.equal(a.track.raw, false);
    emit(0); // Silence alone cannot reactivate a stalled receiver.
    command("listen-next:7:2");
    emit(1);
    a.packets++;
    await tick();
    emit(0); emit(0);
    command("listen-next:7:1");
    assert.deepEqual(sent.slice(3), [[1032, 2], [1032, 3]]);
    command("listen-next:7:3");
    assert.deepEqual(sent.slice(5), [[1032, 3]]);
    assert.equal(a.track.raw, false);
    assert.equal(getEventListeners(a.track, "ended").length, 1);
});

test("a hung stats read cannot keep a tap alive or revive it with a stale report", async () => {
    const {receivers: [a, b], processors, tick, sent, emit} = call("receivers:7:0");
    emit(0);
    await tick();
    let resolve;
    const original = a.getStats;
    a.getStats = () => new Promise(done => { resolve = done; });
    await tick();
    a.getStats = original;
    for (let i = 0; i < 8; i++) { b.packets++; await tick(); }
    assert.deepEqual(sent, [[1032, 1], [8, 1]]);
    resolve([{type: "inbound-rtp", packetsReceived: 99}]);
    await tick();
    assert.equal(processors.length, 2);
    a.packets++;
    await tick();
    emit(0);
    assert.deepEqual(sent.at(-1), [1032, 2]);
});

test("first returning voice frame survives before the next stats tick even if getStats hangs", async () => {
    const {receivers: [a, b], tick, sent, emit, command, samples} = call("receivers:7:0");
    emit(0); emit(0);
    for (let i = 0; i < 8; i++) { b.packets++; await tick(); }
    assert.deepEqual(sent, [[1032, 1], [8, 1]]);
    a.getStats = () => new Promise(() => {});
    b.packets++;
    await tick();
    emit(0);
    assert.equal(sent.length, 2);
    emit(0, 0.1);
    emit(0, 0.2);
    command("listen-next:7:1");
    assert.deepEqual(sent.slice(2), [[1032, 2]]);
    assert.equal(samples.at(-1), 3277);
    command("listen-next:7:2");
    assert.deepEqual(sent.slice(2), [[1032, 2], [1032, 2]]);
    assert.equal(samples.at(-1), 6554);
});

test("a counter advance before retirement cannot reopen a silent tap", async () => {
    const {receivers: [a, b], tick, sent, samples, emit} = call("receivers:7:0");
    emit(0);
    await tick();
    const stats = a.getStats;
    a.getStats = () => new Promise(() => {});
    a.packets++;
    await tick();
    a.getStats = stats;
    for (let i = 0; i < 8; i++) { b.packets++; await tick(); }
    emit(0);
    assert.deepEqual(sent, [[1032, 1], [8, 1]]);
    emit(0, 0.1);
    assert.equal(samples.at(-1), 3277);
});

test("waiting taps keep the bridge alive without minting or masking a stalled call", async () => {
    for (const resume of [true, false]) {
        const {receivers: [, b], tick, sent, emit, samples, idle} = call("receivers:7:0");
        emit(0); emit(1);
        for (let i = 0; i < 8; i++) { b.packets++; await tick(); }
        const before = idle.length;
        emit(0); // A still renders silence but sends no PCM while retired.
        await tick(); await tick(); // B stops rendering, A has already retired.
        assert.equal(idle.length, before + 2);
        b.track.dispatchEvent(new Event("ended"));
        assert.deepEqual(sent, [[1032, 1], [1032, 2], [8, 1], [8, 2]]);
        await tick(); await tick();
        assert.equal(idle.length, before + 4);
        assert.equal(sent.length, 4);
        if (resume) {
            emit(0, 0.1);
            await tick();
            assert.deepEqual(sent.slice(4), [[1032, 3]]);
            assert.equal(idle.length, before + 4);
            assert.equal(idle.at(-1), "receiver-idle:7");
            assert.equal(samples.at(-1), 3277);
        } else {
            for (let i = 0; i < 5; i++) await tick();
            assert.equal(sent.at(-1), "remote-error");
        }
        const count = sent.length + idle.length;
        await tick();
        assert.equal(sent.length + idle.length, count);
    }
});

test("live packet counters cannot extend the grace beyond 12 seconds from the last render", async () => {
    const {receivers: [, b], tick, idle, emit, advance, command} = call("receivers:7:0");
    emit(0); emit(1);
    for (let i = 0; i < 9; i++) { b.packets++; await tick(); }
    command("listen-next:7:2");
    advance(500);
    emit(1);
    b.packets++;
    await tick(1500);
    const start = idle.length;
    for (let i = 0; i < 5; i++) { b.packets++; await tick(); }
    assert.equal(idle.length, start + 5);
    const count = idle.length;
    b.packets++;
    await tick(); // 13.5 s since last PCM, only 12 s since the next stats poll.
    assert.equal(idle.length, count);
});

test("silent rendering bridges a change of waiting tap on the same or adjacent poll", async () => {
    for (const samePoll of [true, false]) {
        const {receivers: [a, b, c], tick, idle, emit} = call("receivers:7:0", 3);
        emit(0); emit(1); emit(2);
        for (let i = 1; i <= 14; i++) {
            if (i <= 8) b.packets++;
            if (!samePoll && i === 14) a.packets++;
            c.packets++;
            emit(0);
            await tick();
        }
        c.track.dispatchEvent(new Event("ended"));
        if (samePoll) a.packets++;
        const count = idle.length;
        await tick(); // B retires before the next PCM callback.
        assert.equal(idle.length, count + 1);
    }
});

test("only a rendering WebView can renew the bridge across alternating RTP retirements", async () => {
    for (const render of [true, false]) {
        const {receivers, tick, idle, emit, command} = call("receivers:7:0");
        emit(0); emit(1);
        for (let i = 0; i < 8; i++) {
            receivers[1].packets++;
            await tick();
            command("listen-next:7:2");
            emit(1);
        }
        const start = idle.length;
        for (let i = 1; i <= 52; i++) {
            if (i % 6 === 0) receivers[i % 12 ? 0 : 1].packets++;
            if (render) { emit(0); emit(1); }
            await tick();
        }
        assert.equal(idle.length - start, render ? 52 : 6);
    }
});

test("mixed mode keeps one processor while any receiver is active", async () => {
    const {receivers: [, b], processors, tick, sent, idle} = call("listen:0");
    for (let i = 0; i < 10; i++) { b.packets++; await tick(); }
    assert.deepEqual(sent, []);
    assert.deepEqual(idle, []);
    assert.equal(processors.length, 1);
    assert.equal(typeof processors[0].onaudioprocess, "function");
});

for (const mode of ["listen:0", "receivers:7:0"]) {
    test(mode + " still reports an aggregate stall", async () => {
        const {tick, sent} = call(mode);
        for (let i = 0; i < 9; i++) await tick();
        assert.deepEqual(sent, ["remote-error"]);
    });
}
