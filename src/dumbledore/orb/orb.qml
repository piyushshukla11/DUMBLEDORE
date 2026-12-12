import QtQuick
import Quickshell
import Quickshell.Io
import Quickshell.Wayland

// A network of glowing points joined by lines. Each shape says what is happening:
//   ready      on screen, waiting for you: the points drift apart and flow, still joined
//   hearing    you are speaking: they pull together into a small ball beside the cursor
//   thinking   the ball spins faster
//   speaking   the ball pulses
//   denied     red ball (not the enrolled voice)
//   asking     a slow breathing ring: it is waiting for your yes or no
//   looking    the whole screen is being looked at: the points run out to the screen's
//              edges and frame it, a light sweeps down, then they come back
//   reading    the words around the pointer: the points frame that box, a light sweeps
//              across it
//   opening    a program or site is starting: the ball bursts outward and back
//   writing    a file or note is being written: the points fill lines, one at a time
//   searching  files, notes or git are being looked through: two rings turn like a radar
// Each kind of work has its own colour (purple while listening, thinking and speaking),
// fading from one to the next. For looking and reading the orb vanishes for a moment first, so it is not in the
// picture being taken. It only reads one small state file written by
// `dumbledore voice listen`, and the mouse position from the compositor. It never
// touches the microphone or the network.
ShellRoot {
    id: root

    readonly property var known: ["ready", "hearing", "thinking", "speaking", "denied", "asking", "looking", "reading", "opening", "writing", "searching"]
    property string mode: "idle"
    readonly property bool active: mode !== "idle"
    readonly property bool ball: mode === "hearing" || mode === "thinking" || mode === "speaking" || mode === "denied"
    // Every state but ready and looking is drawn next to the pointer.
    readonly property bool follows: active && mode !== "ready" && mode !== "looking"
    readonly property string statePath: (Quickshell.env("DUMBLEDORE_ORB_STATE") || ((Quickshell.env("XDG_RUNTIME_DIR") || "/tmp") + "/dumbledore/orb.state"))
    property real cursorX: 0
    property real cursorY: 0
    // A colour for each kind of work. Changes fade over 0.7 s rather than jump.
    readonly property var palette: ({
        ready: "#be82ff", hearing: "#be82ff", thinking: "#be82ff", speaking: "#be82ff",
        denied: "#ff5a5a",    // red: not the enrolled voice
        asking: "#ffc25a",    // amber: waiting for your yes or no
        looking: "#4fd6ff",   // cyan: looking at the screen
        reading: "#4ff0c0",   // teal: reading the words by the pointer
        opening: "#ff7ad1",   // pink: starting a program or site
        writing: "#7f9cff",   // blue: writing a file or note
        searching: "#8ff06a"  // green: searching files, notes or git
    })
    property color lineColor: palette[mode] || "#be82ff"
    Behavior on lineColor { ColorAnimation { duration: 700; easing.type: Easing.InOutQuad } }
    // The points themselves: nearly white, tinted with the same colour.
    readonly property color dotColor: Qt.tint("#ffffff", Qt.rgba(lineColor.r, lineColor.g, lineColor.b, 0.3))
    readonly property color glowSoft: Qt.rgba(lineColor.r, lineColor.g, lineColor.b, 0.33)
    readonly property color dotSoft: Qt.rgba(dotColor.r, dotColor.g, dotColor.b, 0.88)
    // Hidden for a moment while the screen is captured, so the orb is not in the picture.
    property bool shutter: false

    onModeChanged: {
        if (mode === "looking" || mode === "reading") {
            shutter = true
            shutterTimer.restart()
        }
    }
    Timer {
        id: shutterTimer
        interval: 600
        onTriggered: root.shutter = false
    }

    FileView {
        id: stateFile
        property bool missing: false
        path: root.statePath
        watchChanges: true
        onFileChanged: reload()
        onLoaded: {
            missing = false
            const word = text().trim()
            root.mode = root.known.indexOf(word) >= 0 ? word : "idle"
        }
        onLoadFailed: { missing = true; root.mode = "idle" }
    }
    // A file that does not exist yet cannot be watched, so look again until it does.
    Timer {
        interval: 1000
        repeat: true
        running: stateFile.missing
        onTriggered: stateFile.reload()
    }

    // Where the mouse is. Only asked for while a shape is following it.
    Process {
        id: cursorProc
        command: ["hyprctl", "cursorpos"]
        stdout: StdioCollector {
            onStreamFinished: {
                const parts = text.trim().split(",")
                if (parts.length === 2) {
                    root.cursorX = parseFloat(parts[0])
                    root.cursorY = parseFloat(parts[1])
                }
            }
        }
    }
    Timer {
        interval: 80
        repeat: true
        running: root.follows
        onTriggered: if (!cursorProc.running) cursorProc.running = true
    }

    PanelWindow {
        id: win
        visible: scene.opacity > 0.01
        color: "transparent"
        anchors { top: true; bottom: true; left: true; right: true }
        exclusionMode: ExclusionMode.Ignore
        WlrLayershell.layer: WlrLayer.Overlay
        WlrLayershell.namespace: "dumbledore-orb"
        mask: Region {}   // empty: clicks go through to whatever is underneath

        // Points and lines are ordinary scene items, so the graphics card draws them.
        // (A 2D canvas drawn by the processor cost about half a core.)
        Item {
            id: scene
            anchors.fill: parent
            opacity: root.active ? 1 : 0
            Behavior on opacity { NumberAnimation { duration: 450; easing.type: Easing.OutCubic } }

            readonly property int count: 46
            readonly property int maxLines: 260
            property var px: []
            property var py: []
            property var seedA: []
            property var seedB: []
            property var seedR: []
            // Steady "random" numbers by index, so items made before onCompleted can use them.
            function rnd(i, salt) {
                const x = Math.sin(i * 12.9898 + salt * 78.233) * 43758.5453
                return x - Math.floor(x)
            }
            function sizeOf(i) { return 2.0 + (0.25 + rnd(i, 3) * 0.75) * 1.6 }
            property var sphere: []
            property var adj: new Uint8Array(46 * 46)
            property real blend: 0      // 0 = spread and flowing, 1 = a shape
            property real clock: 0
            property real last: 0
            property int lastLines: 0

            Component.onCompleted: {
                const n = count
                for (let i = 0; i < n; i++) {
                    seedA.push(rnd(i, 1) * Math.PI * 2)
                    seedB.push(0.6 + rnd(i, 2) * 0.9)
                    seedR.push(0.25 + rnd(i, 3) * 0.75)
                    const y = 1 - (i / (n - 1)) * 2     // Fibonacci sphere
                    const r = Math.sqrt(1 - y * y)
                    const th = i * 2.399963
                    sphere.push([Math.cos(th) * r, y, Math.sin(th) * r])
                    px.push(width / 2 + (rnd(i, 4) - 0.5) * 400)
                    py.push(height - 220 + (rnd(i, 5) - 0.5) * 160)
                }
            }

            // The point at fraction u (0..1) of the way round a rectangle, clockwise from
            // its top-left corner.
            function onFrame(u, x, y, w, h) {
                let d = (u - Math.floor(u)) * 2 * (w + h)
                if (d < w) return [x + d, y]
                d -= w
                if (d < h) return [x + w, y + d]
                d -= h
                if (d < w) return [x + w - d, y + h]
                d -= w
                return [x, y + h - d]
            }

            Item {
                id: stage
                anchors.fill: parent
                opacity: root.shutter ? 0 : 1   // no fade: gone at once for the capture

                Repeater {
                    id: lines
                    model: scene.maxLines
                    Rectangle {
                        height: 1
                        color: root.lineColor
                        transformOrigin: Item.Left
                        visible: false
                        antialiasing: true
                    }
                }
                Repeater {
                    id: glows
                    model: scene.count
                    Rectangle {
                        required property int index
                        property real size: scene.sizeOf(index)
                        width: size * 6.4
                        height: width
                        radius: width / 2
                        color: root.lineColor
                        opacity: 0.16
                    }
                }
                Repeater {
                    id: dots
                    model: scene.count
                    Rectangle {
                        required property int index
                        property real size: scene.sizeOf(index)
                        width: size * 2
                        height: width
                        radius: size
                        color: root.dotColor
                        opacity: 0.95
                    }
                }
                Rectangle {   // a soft core, so the ball reads as one object
                    id: core
                    radius: width / 2
                    color: root.lineColor
                    opacity: 0
                }
                Rectangle {   // the light that sweeps the screen or the box being read
                    id: sweep
                    color: root.lineColor
                    opacity: 0
                    antialiasing: true
                    gradient: Gradient {
                        orientation: root.mode === "reading" ? Gradient.Horizontal : Gradient.Vertical
                        GradientStop { position: 0.0; color: "transparent" }
                        GradientStop { position: 0.8; color: root.glowSoft }
                        GradientStop { position: 1.0; color: root.dotSoft }
                    }
                }
                Repeater {   // the four edges of the frame round the screen or the box
                    id: edges
                    model: 4
                    Rectangle {
                        color: root.lineColor
                        opacity: 0
                        antialiasing: true
                    }
                }
                Rectangle {   // the radar arm while searching
                    id: arm
                    height: 2
                    color: root.dotColor
                    transformOrigin: Item.Left
                    opacity: 0
                    antialiasing: true
                }
            }

            function step() {
                const now = Date.now() / 1000
                const dt = last > 0 ? Math.min(0.06, now - last) : 0.033
                last = now
                clock += dt
                const mode = root.mode
                const shaped = mode !== "ready" && mode !== "idle"
                blend += ((shaped ? 1 : 0) - blend) * Math.min(1, dt * 3.2)

                const n = count
                const sx = win.screen ? win.screen.x : 0
                const sy = win.screen ? win.screen.y : 0
                const mx = root.cursorX - sx, my = root.cursorY - sy   // the pointer itself
                const cx = Math.max(60, Math.min(width - 60, mx + 56))   // beside it
                const cy = Math.max(60, Math.min(height - 60, my + 56))
                const spin = mode === "thinking" ? 3.2 : mode === "speaking" ? 1.6 : 0.9
                const pulse = mode === "speaking" ? Math.sin(clock * 9) * 5 : mode === "hearing" ? Math.sin(clock * 5) * 2 : 0
                const radius = 34 + pulse
                const cosS = Math.cos(clock * spin), sinS = Math.sin(clock * spin)
                const homeX = width / 2, homeY = height - 230

                // The box `dumbledore` reads around the pointer (desktop/focus.py BOX_W x BOX_H).
                const bw = Math.min(900, width), bh = 260
                const bx = Math.max(0, Math.min(width - bw, mx - bw / 2))
                const by = Math.max(0, Math.min(height - bh, my - bh / 2))
                const margin = 8
                // Writing: points fill lines of text one at a time, then start again.
                const cols = 12, rows = Math.ceil(n / cols)
                const typed = Math.floor(clock * 11) % (n + 12)
                // Opening: a burst out and back, about once a second.
                const burst = 0.5 - 0.5 * Math.cos(clock * 5.5)

                for (let i = 0; i < n; i++) {
                    // Where each point wants to be: a wide flowing cloud...
                    const a = seedA[i] + clock * 0.17 * seedB[i]
                    const b = seedA[i] * 1.7 + clock * 0.11 * seedB[i]
                    const fx = homeX + Math.cos(a) * 360 * seedR[i] + Math.sin(clock * 0.31 + i) * 34
                    const fy = homeY + Math.sin(b) * 150 * seedR[i] + Math.cos(clock * 0.27 + i * 1.3) * 22
                    // ...or the shape for what is happening now.
                    let tx = fx, ty = fy
                    if (mode === "looking") {
                        const p = onFrame(i / n + clock * 0.025, margin, margin, width - 2 * margin, height - 2 * margin)
                        tx = p[0]; ty = p[1]
                    } else if (mode === "reading") {
                        const p = onFrame(i / n + clock * 0.06, bx, by, bw, bh)
                        tx = p[0]; ty = p[1]
                    } else if (mode === "asking") {
                        const t = i / n * Math.PI * 2 + clock * 0.35
                        const r = 44 + Math.sin(clock * 2.2) * 6
                        tx = cx + Math.cos(t) * r; ty = cy + Math.sin(t) * r
                    } else if (mode === "opening") {
                        const t = i / n * Math.PI * 2 + clock * 0.6
                        const r = 26 + burst * (90 + 60 * seedR[i])
                        tx = cx + Math.cos(t) * r; ty = cy + Math.sin(t) * r
                    } else if (mode === "writing") {
                        const k = Math.min(i, typed)   // not yet written: waits at the caret
                        const row = Math.floor(k / cols), col = k % cols
                        tx = cx - 100 + col * 20
                        ty = cy - (rows - 1) * 14 + row * 28
                    } else if (mode === "searching") {
                        const inner = i % 2 === 0
                        const t = i / n * Math.PI * 2 + clock * (inner ? 1.6 : -0.9)
                        const r = inner ? 24 : 52
                        tx = cx + Math.cos(t) * r; ty = cy + Math.sin(t) * r
                    } else if (shaped) {   // the ball
                        const s = sphere[i]
                        const rx = s[0] * cosS + s[2] * sinS
                        const rz = -s[0] * sinS + s[2] * cosS
                        const depth = 0.8 + 0.2 * rz
                        tx = cx + rx * radius * depth
                        ty = cy + s[1] * radius * depth
                    }
                    const goX = fx + (tx - fx) * blend
                    const goY = fy + (ty - fy) * blend
                    const far = mode === "looking" ? 1.6 : 1
                    const k = Math.min(1, dt * (2.2 + 4.5 * blend) * far * (0.8 + 0.27 * seedB[i]))
                    px[i] += (goX - px[i]) * k
                    py[i] += (goY - py[i]) * k
                    const g = glows.itemAt(i), d = dots.itemAt(i)
                    g.x = px[i] - g.width / 2; g.y = py[i] - g.width / 2
                    d.x = px[i] - d.width / 2; d.y = py[i] - d.width / 2
                }

                const ballish = root.ball || mode === "asking" || mode === "opening"
                core.width = radius * 3
                core.height = radius * 3
                core.x = cx - radius * 1.5
                core.y = cy - radius * 1.5
                core.opacity = ballish ? 0.22 * Math.max(0, blend * 2 - 1) : 0

                if (mode === "looking") {   // a band of light moving down the screen
                    const band = 90
                    sweep.x = 0; sweep.width = width; sweep.height = band
                    sweep.y = ((clock * 0.35) % 1) * (height + band) - band
                    sweep.opacity = 0.55 * blend
                } else if (mode === "reading") {   // across the box, left to right
                    const band = 70
                    sweep.y = by; sweep.height = bh; sweep.width = band
                    sweep.x = bx - band + ((clock * 0.8) % 1) * (bw + band)
                    sweep.opacity = 0.5 * blend
                } else {
                    sweep.opacity = 0
                }
                const framing = mode === "looking" || mode === "reading"
                if (framing) {
                    const fx0 = mode === "looking" ? margin : bx
                    const fy0 = mode === "looking" ? margin : by
                    const fw = mode === "looking" ? width - 2 * margin : bw
                    const fh = mode === "looking" ? height - 2 * margin : bh
                    const t = 2
                    // Each edge grows from its middle as the points arrive.
                    const grow = Math.max(0, blend * 1.4 - 0.4)
                    const sides = [[fx0 + fw * (1 - grow) / 2, fy0 - t / 2, fw * grow, t],
                                   [fx0 + fw - t / 2, fy0 + fh * (1 - grow) / 2, t, fh * grow],
                                   [fx0 + fw * (1 - grow) / 2, fy0 + fh - t / 2, fw * grow, t],
                                   [fx0 - t / 2, fy0 + fh * (1 - grow) / 2, t, fh * grow]]
                    for (let e = 0; e < 4; e++) {
                        const r = edges.itemAt(e)
                        r.x = sides[e][0]; r.y = sides[e][1]
                        r.width = sides[e][2]; r.height = sides[e][3]
                        r.opacity = 0.7 * grow
                    }
                } else {
                    for (let e = 0; e < 4; e++) edges.itemAt(e).opacity = 0
                }
                if (mode === "searching") {
                    arm.x = cx; arm.y = cy; arm.width = 58
                    arm.rotation = (clock * 220) % 360
                    arm.opacity = 0.7 * blend
                } else {
                    arm.opacity = 0
                }

                // Lines: anything close, plus each point's two nearest neighbours so the
                // network never falls apart however far the points drift. (A frame has its
                // own straight edges, so its corners stay square.)
                const reach = mode === "writing" ? 22 : framing ? 0 : 150 - 95 * blend
                const reach2 = reach * reach
                const neighbour = 0.3
                adj.fill(0)
                let used = 0
                const thick = 1
                const put = (i, j, alpha) => {
                    if (used >= maxLines) return
                    const l = lines.itemAt(used++)
                    l.height = thick
                    const dx = px[j] - px[i], dy = py[j] - py[i]
                    l.x = px[i]; l.y = py[i]
                    l.width = Math.sqrt(dx * dx + dy * dy)
                    l.rotation = Math.atan2(dy, dx) * 57.29578
                    l.opacity = alpha
                    l.visible = true
                }
                for (let i = 0; i < n; i++) {
                    let m1 = -1, m2 = -1, d1 = 1e12, d2 = 1e12
                    for (let j = 0; j < n; j++) {
                        if (j === i) continue
                        const dx = px[i] - px[j], dy = py[i] - py[j]
                        const d = dx * dx + dy * dy
                        if (d < reach2 && j > i) {
                            put(i, j, (1 - Math.sqrt(d) / reach) * 0.8)
                            adj[i * n + j] = 1
                        }
                        if (d < d1) { d2 = d1; m2 = m1; d1 = d; m1 = j }
                        else if (d < d2) { d2 = d; m2 = j }
                    }
                    if (mode === "writing" || framing) continue   // text lines; the frame has edges
                    for (const m of [m1, m2]) {
                        if (m < 0) continue
                        const lo = Math.min(i, m), hi = Math.max(i, m)
                        if (adj[lo * n + hi]) continue
                        adj[lo * n + hi] = 1
                        put(lo, hi, neighbour)
                    }
                }
                for (let k = used; k < lastLines; k++) lines.itemAt(k).visible = false
                lastLines = used
            }

            Timer {
                interval: root.mode === "ready" ? 50 : 33
                repeat: true
                running: win.visible
                onTriggered: scene.step()
            }
        }
    }
}
