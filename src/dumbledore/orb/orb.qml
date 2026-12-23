import QtQuick
import Quickshell
import Quickshell.Io
import Quickshell.Wayland

// A network of glowing points joined by lines.
//   ready     on screen, waiting for you: the points drift apart and flow, still joined
//   hearing   you are speaking: they pull together into a small ball beside the cursor
//   thinking  the ball spins faster
//   speaking  the ball pulses
//   denied    red ball (not the enrolled voice)
// It only reads one small state file written by `dumbledore voice listen`, and the mouse
// position from the compositor. It never touches the microphone or the network.
ShellRoot {
    id: root

    property string mode: "idle"
    readonly property bool active: mode !== "idle"
    readonly property bool ball: mode === "hearing" || mode === "thinking" || mode === "speaking" || mode === "denied"
    readonly property string statePath: (Quickshell.env("DUMBLEDORE_ORB_STATE") || ((Quickshell.env("XDG_RUNTIME_DIR") || "/tmp") + "/dumbledore/orb.state"))
    property real cursorX: 0
    property real cursorY: 0
    readonly property color lineColor: mode === "denied" ? "#ff5a5a" : "#be82ff"

    FileView {
        id: stateFile
        property bool missing: false
        path: root.statePath
        watchChanges: true
        onFileChanged: reload()
        onLoaded: {
            missing = false
            const word = text().trim()
            root.mode = ["ready", "hearing", "thinking", "speaking", "denied"].indexOf(word) >= 0 ? word : "idle"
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

    // Where the mouse is. Only asked for while the ball is following it.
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
        running: root.ball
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
            property real blend: 0      // 0 = spread and flowing, 1 = small ball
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
                    color: "#f5e6ff"
                    opacity: 0.95
                }
            }
            Rectangle {   // a soft core, so the ball reads as one object
                id: core
                radius: width / 2
                color: root.lineColor
                opacity: 0.22 * Math.max(0, scene.blend * 2 - 1)
            }

            function step() {
                const now = Date.now() / 1000
                const dt = last > 0 ? Math.min(0.06, now - last) : 0.033
                last = now
                clock += dt
                blend += ((root.ball ? 1 : 0) - blend) * Math.min(1, dt * 3.2)

                const n = count
                const sx = win.screen ? win.screen.x : 0
                const sy = win.screen ? win.screen.y : 0
                const cx = Math.max(60, Math.min(width - 60, root.cursorX - sx + 56))
                const cy = Math.max(60, Math.min(height - 60, root.cursorY - sy + 56))
                const spin = root.mode === "thinking" ? 3.2 : root.mode === "speaking" ? 1.6 : 0.9
                const pulse = root.mode === "speaking" ? Math.sin(clock * 9) * 5 : root.mode === "hearing" ? Math.sin(clock * 5) * 2 : 0
                const radius = 34 + pulse
                const cosS = Math.cos(clock * spin), sinS = Math.sin(clock * spin)
                const homeX = width / 2, homeY = height - 230

                // Where each point wants to be: a wide flowing cloud, or a spinning ball.
                for (let i = 0; i < n; i++) {
                    const a = seedA[i] + clock * 0.17 * seedB[i]
                    const b = seedA[i] * 1.7 + clock * 0.11 * seedB[i]
                    const fx = homeX + Math.cos(a) * 360 * seedR[i] + Math.sin(clock * 0.31 + i) * 34
                    const fy = homeY + Math.sin(b) * 150 * seedR[i] + Math.cos(clock * 0.27 + i * 1.3) * 22
                    const s = sphere[i]
                    const rx = s[0] * cosS + s[2] * sinS
                    const rz = -s[0] * sinS + s[2] * cosS
                    const depth = 0.8 + 0.2 * rz
                    const tx = fx + (cx + rx * radius * depth - fx) * blend
                    const ty = fy + (cy + s[1] * radius * depth - fy) * blend
                    const k = Math.min(1, dt * (2.2 + 4.5 * blend) * (0.8 + 0.27 * seedB[i]))
                    px[i] += (tx - px[i]) * k
                    py[i] += (ty - py[i]) * k
                    const g = glows.itemAt(i), d = dots.itemAt(i)
                    g.x = px[i] - g.width / 2; g.y = py[i] - g.width / 2
                    d.x = px[i] - d.width / 2; d.y = py[i] - d.width / 2
                }
                core.width = radius * 3
                core.height = radius * 3
                core.x = cx - radius * 1.5
                core.y = cy - radius * 1.5

                // Lines: anything close, plus each point's two nearest neighbours so the
                // network never falls apart however far the points drift.
                const reach = 150 - 95 * blend
                const reach2 = reach * reach
                adj.fill(0)
                let used = 0
                const put = (i, j, alpha) => {
                    if (used >= maxLines) return
                    const l = lines.itemAt(used++)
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
                    for (const m of [m1, m2]) {
                        if (m < 0) continue
                        const lo = Math.min(i, m), hi = Math.max(i, m)
                        if (adj[lo * n + hi]) continue
                        adj[lo * n + hi] = 1
                        put(lo, hi, 0.3)
                    }
                }
                for (let k = used; k < lastLines; k++) lines.itemAt(k).visible = false
                lastLines = used
            }

            Timer {
                interval: root.ball ? 33 : 50
                repeat: true
                running: win.visible
                onTriggered: scene.step()
            }
        }
    }
}
