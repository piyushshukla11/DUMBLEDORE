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

    FileView {
        path: root.statePath
        watchChanges: true
        onFileChanged: reload()
        onLoaded: {
            const word = text().trim()
            root.mode = ["ready", "hearing", "thinking", "speaking", "denied"].indexOf(word) >= 0 ? word : "idle"
        }
        onLoadFailed: root.mode = "idle"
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
        visible: canvas.opacity > 0.01
        color: "transparent"
        anchors { top: true; bottom: true; left: true; right: true }
        exclusionMode: ExclusionMode.Ignore
        WlrLayershell.layer: WlrLayer.Overlay
        WlrLayershell.namespace: "dumbledore-orb"
        mask: Region {}   // empty: clicks go through to whatever is underneath

        Canvas {
            id: canvas
            anchors.fill: parent
            opacity: root.active ? 1 : 0
            Behavior on opacity { NumberAnimation { duration: 450; easing.type: Easing.OutCubic } }
            renderTarget: Canvas.FramebufferObject

            readonly property int count: 46
            property var px: []
            property var py: []
            property var seedA: []
            property var seedB: []
            property var seedR: []
            property var sphere: []   // points on a sphere, one per node
            property real blend: 0     // 0 = spread and flowing, 1 = small ball
            property real clock: 0
            property real last: 0

            Component.onCompleted: {
                const n = count
                for (let i = 0; i < n; i++) {
                    seedA.push(Math.random() * Math.PI * 2)
                    seedB.push(0.6 + Math.random() * 0.9)
                    seedR.push(0.25 + Math.random() * 0.75)
                    // Fibonacci sphere
                    const y = 1 - (i / (n - 1)) * 2
                    const r = Math.sqrt(1 - y * y)
                    const th = i * 2.399963
                    sphere.push([Math.cos(th) * r, y, Math.sin(th) * r])
                    px.push(width / 2 + (Math.random() - 0.5) * 400)
                    py.push(height - 220 + (Math.random() - 0.5) * 160)
                }
            }

            function palette() {
                return root.mode === "denied" ? [255, 90, 90] : [190, 130, 255]
            }

            onPaint: {
                const ctx = getContext("2d")
                ctx.clearRect(0, 0, width, height)
                if (!root.active && opacity < 0.02) return

                const now = Date.now() / 1000
                let dt = last > 0 ? Math.min(0.06, now - last) : 0.033
                last = now
                clock += dt

                // Ease toward the ball while someone is speaking, and back out afterwards.
                const goal = root.ball ? 1 : 0
                blend += (goal - blend) * Math.min(1, dt * 3.2)

                const n = count
                const sx = win.screen ? win.screen.x : 0
                const sy = win.screen ? win.screen.y : 0
                const cx = Math.max(60, Math.min(width - 60, root.cursorX - sx + 56))
                const cy = Math.max(60, Math.min(height - 60, root.cursorY - sy + 56))
                const spin = root.mode === "thinking" ? 3.2 : root.mode === "speaking" ? 1.6 : 0.9
                const pulse = root.mode === "speaking" ? Math.sin(clock * 9) * 5 : root.mode === "hearing" ? Math.sin(clock * 5) * 2 : 0
                const radius = 34 + pulse
                const cosS = Math.cos(clock * spin), sinS = Math.sin(clock * spin)

                // Where each point wants to be: a wide flowing cloud, or a spinning ball.
                const homeX = width / 2, homeY = height - 230
                for (let i = 0; i < n; i++) {
                    const a = seedA[i] + clock * 0.17 * seedB[i]
                    const b = seedA[i] * 1.7 + clock * 0.11 * seedB[i]
                    const fx = homeX + Math.cos(a) * 360 * seedR[i] + Math.sin(clock * 0.31 + i) * 34
                    const fy = homeY + Math.sin(b) * 150 * seedR[i] + Math.cos(clock * 0.27 + i * 1.3) * 22
                    const s = sphere[i]
                    const rx = s[0] * cosS + s[2] * sinS
                    const rz = -s[0] * sinS + s[2] * cosS
                    const depth = 0.8 + 0.2 * rz
                    const bx = cx + rx * radius * depth
                    const by = cy + s[1] * radius * depth
                    const tx = fx + (bx - fx) * blend
                    const ty = fy + (by - fy) * blend
                    const k = Math.min(1, dt * (2.2 + 4.5 * blend) * (0.8 + 0.4 * seedB[i] / 1.5))
                    px[i] += (tx - px[i]) * k
                    py[i] += (ty - py[i]) * k
                }

                const col = palette()
                const rgb = col[0] + "," + col[1] + "," + col[2]
                const reach = 190 - 135 * blend   // how far a line may stretch
                ctx.lineWidth = 1

                // Lines: anything close, plus each point's two nearest neighbours so the
                // network never falls apart however far the points drift.
                const linked = {}
                for (let i = 0; i < n; i++) {
                    let m1 = -1, m2 = -1, d1 = 1e9, d2 = 1e9
                    for (let j = 0; j < n; j++) {
                        if (j === i) continue
                        const dx = px[i] - px[j], dy = py[i] - py[j]
                        const d = Math.sqrt(dx * dx + dy * dy)
                        if (d < reach && j > i) {
                            ctx.strokeStyle = "rgba(" + rgb + "," + ((1 - d / reach) * 0.55).toFixed(3) + ")"
                            ctx.beginPath(); ctx.moveTo(px[i], py[i]); ctx.lineTo(px[j], py[j]); ctx.stroke()
                            linked[i + "-" + j] = true
                        }
                        if (d < d1) { d2 = d1; m2 = m1; d1 = d; m1 = j }
                        else if (d < d2) { d2 = d; m2 = j }
                    }
                    for (const m of [m1, m2]) {
                        if (m < 0) continue
                        const key = Math.min(i, m) + "-" + Math.max(i, m)
                        if (linked[key]) continue
                        linked[key] = true
                        ctx.strokeStyle = "rgba(" + rgb + ",0.16)"
                        ctx.beginPath(); ctx.moveTo(px[i], py[i]); ctx.lineTo(px[m], py[m]); ctx.stroke()
                    }
                }

                // Points, each with a faint glow.
                for (let i = 0; i < n; i++) {
                    const size = 2.0 + seedR[i] * 1.6
                    ctx.fillStyle = "rgba(" + rgb + ",0.16)"
                    ctx.beginPath(); ctx.arc(px[i], py[i], size * 3.2, 0, Math.PI * 2); ctx.fill()
                    ctx.fillStyle = "rgba(245,230,255,0.95)"
                    ctx.beginPath(); ctx.arc(px[i], py[i], size, 0, Math.PI * 2); ctx.fill()
                }
                if (blend > 0.5) {
                    // A soft core, so the ball reads as one object.
                    const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, radius * 1.5)
                    g.addColorStop(0, "rgba(" + rgb + "," + (0.30 * blend).toFixed(3) + ")")
                    g.addColorStop(1, "rgba(" + rgb + ",0)")
                    ctx.fillStyle = g
                    ctx.beginPath(); ctx.arc(cx, cy, radius * 1.5, 0, Math.PI * 2); ctx.fill()
                }
            }

            Timer {
                interval: 33
                repeat: true
                running: win.visible
                onTriggered: canvas.requestPaint()
            }
        }
    }
}
