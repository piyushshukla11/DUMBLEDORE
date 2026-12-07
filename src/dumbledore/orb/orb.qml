import QtQuick
import QtQuick.Shapes
import Quickshell
import Quickshell.Io
import Quickshell.Wayland

// A purple orb that appears while Dumbledore is listening, thinking or speaking and
// fades away when it is idle. It only reads one small state file written by
// `dumbledore voice listen`; it never touches the microphone or the network.
ShellRoot {
    id: root

    property string mode: "idle"
    readonly property bool active: mode !== "idle"
    readonly property string statePath: (Quickshell.env("DUMBLEDORE_ORB_STATE") || ((Quickshell.env("XDG_RUNTIME_DIR") || "/tmp") + "/dumbledore/orb.state"))

    FileView {
        path: root.statePath
        watchChanges: true
        onFileChanged: reload()
        onLoaded: {
            const word = text().trim()
            root.mode = ["listening", "thinking", "speaking", "denied"].indexOf(word) >= 0 ? word : "idle"
        }
        onLoadFailed: root.mode = "idle"
    }

    PanelWindow {
        id: win
        visible: orb.opacity > 0.01
        color: "transparent"
        anchors.bottom: true
        margins.bottom: 70
        implicitWidth: 380
        implicitHeight: 380
        exclusionMode: ExclusionMode.Ignore
        WlrLayershell.layer: WlrLayer.Overlay
        WlrLayershell.namespace: "dumbledore-orb"
        mask: Region {}   // empty: clicks go through to whatever is underneath

        Item {
            id: orb
            anchors.centerIn: parent
            width: 220
            height: 220
            opacity: root.active ? 1 : 0
            scale: root.active ? 1 : 0.55
            Behavior on opacity { NumberAnimation { duration: 380; easing.type: Easing.OutCubic } }
            Behavior on scale { NumberAnimation { duration: 520; easing.type: Easing.OutBack } }

            // Slow breathing; faster while thinking and speaking.
            property real pulse: 1
            SequentialAnimation on pulse {
                loops: Animation.Infinite
                running: root.active
                NumberAnimation {
                    to: root.mode === "speaking" ? 1.13 : root.mode === "thinking" ? 1.04 : 1.07
                    duration: root.mode === "speaking" ? 420 : root.mode === "thinking" ? 650 : 1700
                    easing.type: Easing.InOutSine
                }
                NumberAnimation {
                    to: 1
                    duration: root.mode === "speaking" ? 420 : root.mode === "thinking" ? 650 : 1700
                    easing.type: Easing.InOutSine
                }
            }

            // Soft outer glow: a wide circle that fades to nothing at its edge.
            Shape {
                anchors.centerIn: parent
                width: 380
                height: 380
                scale: orb.pulse
                preferredRendererType: Shape.CurveRenderer
                ShapePath {
                    strokeColor: "transparent"
                    fillGradient: RadialGradient {
                        centerX: 190; centerY: 190
                        centerRadius: 190
                        focalX: 190; focalY: 190
                        GradientStop { position: 0.0; color: root.mode === "denied" ? "#ccdc2626" : root.mode === "thinking" ? "#cc9d4edd" : "#cc7b2ff7" }
                        GradientStop { position: 0.5; color: root.mode === "denied" ? "#66dc2626" : "#667b2ff7" }
                        GradientStop { position: 1.0; color: "#007b2ff7" }
                    }
                    PathAngleArc {
                        centerX: 190; centerY: 190
                        radiusX: 190; radiusY: 190
                        startAngle: 0; sweepAngle: 360
                    }
                }
            }

            // Ripples while speaking.
            Repeater {
                model: 3
                Rectangle {
                    required property int index
                    anchors.centerIn: parent
                    width: 200
                    height: 200
                    radius: 100
                    color: "transparent"
                    border.width: 2
                    border.color: "#d8b4fe"
                    opacity: 0
                    scale: 1
                    SequentialAnimation on scale {
                        loops: Animation.Infinite
                        running: root.mode === "speaking"
                        PauseAnimation { duration: index * 450 }
                        NumberAnimation { from: 1; to: 1.7; duration: 1350; easing.type: Easing.OutQuad }
                    }
                    SequentialAnimation on opacity {
                        loops: Animation.Infinite
                        running: root.mode === "speaking"
                        PauseAnimation { duration: index * 450 }
                        NumberAnimation { from: 0.6; to: 0; duration: 1350 }
                    }
                }
            }

            // The orb itself: a sphere shaded from a bright lavender highlight to deep violet.
            Shape {
                id: sphere
                anchors.centerIn: parent
                width: 200
                height: 200
                scale: orb.pulse
                preferredRendererType: Shape.CurveRenderer
                ShapePath {
                    strokeColor: "transparent"
                    fillGradient: RadialGradient {
                        centerX: 78; centerY: 70
                        centerRadius: 120
                        focalX: 70; focalY: 56
                        GradientStop { position: 0.0; color: root.mode === "denied" ? "#fee2e2" : "#f3e8ff" }
                        GradientStop { position: 0.25; color: root.mode === "denied" ? "#f87171" : "#c084fc" }
                        GradientStop { position: 0.65; color: root.mode === "denied" ? "#b91c1c" : "#7e22ce" }
                        GradientStop { position: 1.0; color: root.mode === "denied" ? "#450a0a" : "#2e1065" }
                    }
                    PathAngleArc {
                        centerX: 100; centerY: 100
                        radiusX: 100; radiusY: 100
                        startAngle: 0; sweepAngle: 360
                    }
                }
            }

            // A thin light ring that spins while thinking and drifts slowly otherwise.
            Shape {
                id: ring
                anchors.centerIn: parent
                width: 200
                height: 200
                scale: orb.pulse * 1.03
                preferredRendererType: Shape.CurveRenderer
                RotationAnimation on rotation {
                    loops: Animation.Infinite
                    running: root.active
                    from: 0
                    to: 360
                    duration: root.mode === "thinking" ? 1100 : 9000
                }
                ShapePath {
                    strokeWidth: 3
                    fillColor: "transparent"
                    capStyle: ShapePath.RoundCap
                    strokeColor: "#f5d0fe"
                    PathAngleArc {
                        centerX: 100; centerY: 100
                        radiusX: 98; radiusY: 98
                        startAngle: 20
                        sweepAngle: root.mode === "thinking" ? 120 : 70
                    }
                }
            }
        }
    }
}
